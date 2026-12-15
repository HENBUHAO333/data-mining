#!/usr/bin/env python3
"""CPU-only risk-aware KEEP/REFINE/ASK_HUMAN replay from existing caches."""
import csv
import hashlib
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import train_binary_gate as base
from audit import ev

HELDOUT_CANDIDATES = ROOT / 'hw3_analysis/live_20261201/heldout300_sample_candidates.json'
HELDOUT_EVAL = HERE / 'heldout300_exploratory_results/offline_evaluation.csv'
STAGE_ROWS = HERE / 'results/offline_stage_rows.csv'
AUDIT_SUMMARY = HERE / 'results/summary.json'
OUT = HERE / 'risk_aware_controller_20261209a'
ALPHA = 10.0
ABSTENTION_QUANTILE = 0.75
BOOTSTRAP_DRAWS = 5000
RANDOM_DRAWS = 10000


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ratio(intersection, union):
    return float(intersection / union) if union else 1.0


def stage_table():
    table = {}
    with STAGE_ROWS.open(newline='') as f:
        for row in csv.DictReader(f):
            key = (int(row['index']), row['split'])
            stage = int(row['current_k'])
            if stage in table.setdefault(key, {}):
                raise ValueError(f'duplicate stage {key} K={stage}')
            table[key][stage] = row
    return table


def make_training_rows(records, stages):
    if len(records) != 200:
        raise ValueError(f'expected 200 training/development records, got {len(records)}')
    features, meta = [], []
    for index, rec in enumerate(records):
        if rec.get('index') != index:
            raise ValueError('candidate record order mismatch')
        split = 'train150' if (index, 'train150') in stages else 'dev50'
        stage = stages.get((index, split), {})
        if set(stage) != {1, 2, 4}:
            raise ValueError(f'missing K stages for image {index}/{split}')
        features.append(base.extract_features(base.make_first_observation(rec)))
        one, two = stage[1], stage[2]
        i1, u1 = int(one['current_intersection']), int(one['current_union'])
        i2, u2 = int(two['current_intersection']), int(two['current_union'])
        if int(one['next_intersection']) != i2 or int(one['next_union']) != u2:
            raise ValueError(f'K=1 prefix does not match K=2 for image {index}')
        image_id = int(re.search(r'(\d+)$', Path(rec['img_path']).stem).group(1))
        if image_id != int(one['image_id']):
            raise ValueError(f'image ID mismatch at index {index}')
        meta.append({
            'index': index, 'image_id': image_id, 'split': split,
            'i1': i1, 'u1': u1, 'iou1': ratio(i1, u1),
            'i2': i2, 'u2': u2, 'iou2': ratio(i2, u2),
            'model1': int(one['current_model_calls']),
            'seg1': int(one['current_segmentation_calls']),
            'model2': int(two['current_model_calls']),
            'seg2': int(two['current_segmentation_calls']),
        })
    return np.stack(features), meta


def loo_radius(X, y, train_idx):
    predictions = np.empty(len(train_idx), dtype=float)
    for local, held in enumerate(train_idx):
        fit_idx = np.delete(train_idx, local)
        scaler = StandardScaler().fit(X[fit_idx])
        model = Ridge(alpha=ALPHA).fit(scaler.transform(X[fit_idx]), y[fit_idx])
        predictions[local] = model.predict(scaler.transform(X[held:held+1]))[0]
    errors = np.abs(predictions - y[train_idx])
    return float(np.quantile(errors, ABSTENTION_QUANTILE)), predictions, errors


def actions(predictions, radius):
    result = []
    for gain in predictions:
        if gain - radius > 0:
            result.append('REFINE')
        elif gain + radius < 0:
            result.append('KEEP')
        else:
            result.append('ASK_HUMAN')
    return np.asarray(result, dtype=object)


def policy_metrics(rows, action):
    use_k2 = action == 'REFINE'
    inter = np.asarray([r['i2'] if use else r['i1'] for r, use in zip(rows, use_k2)], dtype=float)
    union = np.asarray([r['u2'] if use else r['u1'] for r, use in zip(rows, use_k2)], dtype=float)
    iou = np.divide(inter, union, out=np.ones(len(rows), dtype=float), where=union != 0)
    model_calls = np.asarray([r['model2'] if use else r['model1'] for r, use in zip(rows, use_k2)], dtype=float)
    seg_calls = np.asarray([r['seg2'] if use else r['seg1'] for r, use in zip(rows, use_k2)], dtype=float)
    gains = np.asarray([r['iou2'] - r['iou1'] for r in rows], dtype=float)
    refined = action == 'REFINE'
    asked = action == 'ASK_HUMAN'
    return {
        'n_images': len(rows),
        'ciou': float(inter.sum() / union.sum()) if union.sum() else 1.0,
        'mean_iou': float(iou.mean()),
        'iou_at_least_0_5': int((iou >= 0.5).sum()),
        'mean_model_calls': float(model_calls.mean()),
        'mean_simpleclick_calls': float(seg_calls.mean()),
        'actions': {name: int(np.sum(action == name)) for name in ('KEEP', 'REFINE', 'ASK_HUMAN')},
        'automated_coverage': float((~asked).mean()),
        'ask_rate': float(asked.mean()),
        'refine_mean_actual_delta_iou': float(gains[refined].mean()) if refined.any() else None,
        'refine_improvements_gt_0_05': int(np.sum(refined & (gains > 0.05))),
        'refine_harms_lt_minus_0_05': int(np.sum(refined & (gains < -0.05))),
        'refine_harm_rate_lt_minus_0_05': float(np.mean(gains[refined] < -0.05)) if refined.any() else None,
        'asked_cases_that_would_gain_gt_0_05_offline': int(np.sum(asked & (gains > 0.05))),
        'asked_cases_that_would_harm_lt_minus_0_05_offline': int(np.sum(asked & (gains < -0.05))),
        'human_outcome_note': 'ASK_HUMAN falls back to K=1 for quality/cost; actual human-review outcomes were not collected.',
    }


def bootstrap_ci(rows, action, draws=BOOTSTRAP_DRAWS, seed=20261209):
    rng = np.random.default_rng(seed)
    idx_policy = np.where(action == 'REFINE')[0]
    n = len(rows)
    i1 = np.asarray([r['i1'] for r in rows], dtype=float)
    u1 = np.asarray([r['u1'] for r in rows], dtype=float)
    ip = np.asarray([r['i2'] if action[i] == 'REFINE' else r['i1'] for i, r in enumerate(rows)], dtype=float)
    up = np.asarray([r['u2'] if action[i] == 'REFINE' else r['u1'] for i, r in enumerate(rows)], dtype=float)
    deltas = np.empty(draws)
    for b in range(draws):
        ix = rng.integers(0, n, n)
        deltas[b] = (ip[ix].sum() / up[ix].sum() if up[ix].sum() else 1.0) - (i1[ix].sum() / u1[ix].sum() if u1[ix].sum() else 1.0)
    return [float(x) for x in np.quantile(deltas, [0.025, 0.975])]


def random_matched(rows, action, draws=RANDOM_DRAWS, seed=20261209):
    n = len(rows)
    count = int(np.sum(action == 'REFINE'))
    if count == 0 or count == n:
        return {'available': False, 'reason': 'No nontrivial refinement count to match.'}
    rng = np.random.default_rng(seed)
    model1 = np.asarray([r['model1'] for r in rows], dtype=int)
    model2 = np.asarray([r['model2'] for r in rows], dtype=int)
    i1 = np.asarray([r['i1'] for r in rows], dtype=float)
    u1 = np.asarray([r['u1'] for r in rows], dtype=float)
    i2 = np.asarray([r['i2'] for r in rows], dtype=float)
    u2 = np.asarray([r['u2'] for r in rows], dtype=float)
    selected = action == 'REFINE'
    target = int(np.where(selected, model2, model1).sum())
    tolerance = max(2, int(math.ceil(0.04 * n)))
    scores, costs = [], []
    for _ in range(draws):
        choice = np.zeros(n, dtype=bool)
        choice[rng.choice(n, count, replace=False)] = True
        calls = int(np.where(choice, model2, model1).sum())
        if abs(calls - target) > tolerance:
            continue
        ii = np.where(choice, i2, i1)
        uu = np.where(choice, u2, u1)
        scores.append(float(ii.sum() / uu.sum()) if uu.sum() else 1.0)
        costs.append(calls / n)
    result = {'available': len(scores) >= 100, 'draws': draws, 'accepted': len(scores),
              'refinement_count_matched': count, 'total_model_call_tolerance': tolerance,
              'target_total_model_calls': target}
    if result['available']:
        result.update({'mean_ciou': float(np.mean(scores)),
                       'ciou_2_5_97_5_percentiles': [float(x) for x in np.quantile(scores, [0.025, 0.975])],
                       'mean_model_calls': float(np.mean(costs))})
    return result


def read_300(X_dim):
    candidates = json.loads(HELDOUT_CANDIDATES.read_text())
    rows_by_index = {}
    with HELDOUT_EVAL.open(newline='') as f:
        for row in csv.DictReader(f):
            idx = int(row['index'])
            if idx in rows_by_index:
                raise ValueError(f'duplicate exploratory evaluation row {idx}')
            rows_by_index[idx] = row
    if len(candidates) != 300 or len(rows_by_index) != 300:
        raise ValueError('expected 300 cached records and 300 evaluation rows')
    X, meta = [], []
    for index, rec in enumerate(candidates):
        row = rows_by_index[index]
        if rec.get('index') != index:
            raise ValueError('300-record order mismatch')
        image_id = int(re.search(r'(\d+)$', Path(rec['img_path']).stem).group(1))
        if image_id != int(row['image_id']):
            raise ValueError(f'300 image ID mismatch at index {index}')
        first = rec['pred_list'][0]
        if not first.get('valid'):
            raise ValueError(f'invalid first candidate at exploratory index {index}')
        X.append(base.extract_features(base.make_first_observation(rec)))
        i1, u1, i2, u2 = (int(row[k]) for k in ('i1', 'u1', 'i2', 'u2'))
        meta.append({'index': index, 'image_id': image_id, 'split': 'exploratory300',
                     'i1': i1, 'u1': u1, 'iou1': ratio(i1, u1),
                     'i2': i2, 'u2': u2, 'iou2': ratio(i2, u2),
                     'model1': int(row['model1']), 'seg1': int(row['seg1']),
                     'model2': int(row['model2']), 'seg2': int(row['seg2'])})
    arr = np.stack(X)
    if arr.shape[1] != X_dim:
        raise ValueError('feature dimensions mismatch')
    return arr, meta


def main():
    if OUT.exists():
        raise SystemExit(f'Refusing to overwrite {OUT}')
    audit = json.loads(AUDIT_SUMMARY.read_text())
    for path in (base.CANDIDATES, base.ANNOTATION, HERE / 'audit.py', HERE / 'PROTOCOL.md'):
        expected = audit['source_sha256'][str(path.relative_to(ROOT))]
        if sha(path) != expected:
            raise ValueError(f'audited source changed: {path}')
    records = json.loads(base.CANDIDATES.read_text())
    stages = stage_table()
    X, train_dev = make_training_rows(records, stages)
    train_idx = np.asarray([i for i, r in enumerate(train_dev) if r['split'] == 'train150'], dtype=int)
    dev_idx = np.asarray([i for i, r in enumerate(train_dev) if r['split'] == 'dev50'], dtype=int)
    expected = np.random.default_rng(20261201).permutation(200)[:150]
    if len(train_idx) != 150 or len(dev_idx) != 50 or set(train_idx) != set(expected):
        raise ValueError('image split does not match frozen train150/dev50 split')
    y = np.asarray([r['iou2'] - r['iou1'] for r in train_dev], dtype=float)
    harmful_train = int(np.sum(y[train_idx] < -0.05))
    radius, loo_pred, loo_abs = loo_radius(X, y, train_idx)
    scaler = StandardScaler().fit(X[train_idx])
    model = Ridge(alpha=ALPHA).fit(scaler.transform(X[train_idx]), y[train_idx])
    dev_pred = model.predict(scaler.transform(X[dev_idx]))
    dev_actions = actions(dev_pred, radius)
    dev_rows = [train_dev[i] for i in dev_idx]

    X300, rows300 = read_300(X.shape[1])
    pred300 = model.predict(scaler.transform(X300))
    action300 = actions(pred300, radius)

    results = {}
    for name, rows, pred, action in (
        ('dev50', dev_rows, dev_pred, dev_actions),
        ('exploratory300', rows300, pred300, action300),
    ):
        baseline = np.asarray(['KEEP'] * len(rows), dtype=object)
        fixed = np.asarray(['REFINE'] * len(rows), dtype=object)
        results[name] = {
            'scope': 'Previously explored data; diagnostic only, not an independent final evaluation.',
            'k1': policy_metrics(rows, baseline),
            'fixed_k2': policy_metrics(rows, fixed),
            'risk_aware_selective': policy_metrics(rows, action),
            'risk_aware_minus_k1_ciou_bootstrap_95': bootstrap_ci(rows, action),
            'cost_matched_random_k2_gate': random_matched(rows, action),
            'predicted_gain_mae_vs_cached_single_outcome': float(np.mean(np.abs(pred - np.asarray([r['iou2'] - r['iou1'] for r in rows])))),
            'prediction_spearman': None,
        }
        actual = np.asarray([r['iou2'] - r['iou1'] for r in rows])
        if len(actual) > 1 and np.std(actual) > 0 and np.std(pred) > 0:
            from scipy.stats import spearmanr
            corr = float(spearmanr(pred, actual).statistic)
            results[name]['prediction_spearman'] = corr if math.isfinite(corr) else None

    predictions = []
    for split, rows, pred, action in (
        ('dev50', dev_rows, dev_pred, dev_actions),
        ('exploratory300', rows300, pred300, action300),
    ):
        for row, gain, act in zip(rows, pred, action):
            predictions.append({
                'split': split, 'index': row['index'], 'image_id': row['image_id'],
                'predicted_k2_gain': float(gain), 'uncertainty_radius': radius,
                'lower_empirical_bound': float(gain - radius),
                'upper_empirical_bound': float(gain + radius), 'decision': act,
                'actual_k2_gain_offline_only': float(row['iou2'] - row['iou1']),
                'refine_harm_gt_0_05_offline_only': bool(row['iou2'] - row['iou1'] < -0.05),
            })

    sources = [base.CANDIDATES, STAGE_ROWS, HELDOUT_CANDIDATES, HELDOUT_EVAL,
               HERE / 'RISK_AWARE_CONTROLLER_PROTOCOL.md', Path(__file__)]
    summary = {
        'scope': 'CPU-only exploratory selective decision replay; no GPU or Runpod action.',
        'target': 'per-image IoU(K=2 self-score-selected cached outcome) minus IoU(K=1).',
        'model': {'kind': 'StandardScaler + Ridge', 'alpha': ALPHA,
                  'training_images': len(train_idx), 'feature_names': base.FEATURE_NAMES,
                  'uncertainty_rule': '75th percentile absolute leave-one-out residual on train150; empirical proxy, not calibrated.',
                  'uncertainty_radius': radius, 'loo_mae': float(loo_abs.mean()),
                  'loo_error_quantiles': {str(q): float(np.quantile(loo_abs, q)) for q in (0.5, 0.75, 0.9, 0.95)},
                  'train_k2_harms_below_minus_0_05': harmful_train,
                  'train_k2_negative_outcomes': int(np.sum(y[train_idx] < 0)),
                  'train_k2_gains_above_plus_0_05': int(np.sum(y[train_idx] > 0.05)),
                  'train_k2_gain_mean': float(y[train_idx].mean()),
                  'train_k2_gain_sd': float(y[train_idx].std())},
        'decision_rule': {'refine': 'predicted_gain - uncertainty_radius > 0',
                          'keep': 'predicted_gain + uncertainty_radius < 0',
                          'ask_human': 'otherwise; falls back to K=1 in reported automatic metrics'},
        'results': results,
        'limitations': [
            'Only one cached K=2 outcome per image is available; it does not estimate repeated-sampling expected gain.',
            'Only a few train images show large K=2 harm, so harmful-action probability is not learnable reliably from this sample.',
            'The leave-one-out residual quantile is not a calibrated prediction interval or probability of harm.',
            'ASK_HUMAN is an abstention label only; no human outcomes were collected.',
            'The 300-image cache was previously explored and is not a final holdout.',
            'Historical cached call counts do not measure online controller latency or human-review cost.',
        ],
        'source_sha256': {str(path.relative_to(ROOT)): sha(path) for path in sources},
    }
    OUT.mkdir()
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    model_data = {'feature_names': base.FEATURE_NAMES, 'scaler_mean': scaler.mean_.tolist(),
                  'scaler_scale': scaler.scale_.tolist(), 'coef': model.coef_.tolist(),
                  'intercept': float(model.intercept_), 'alpha': ALPHA,
                  'uncertainty_radius': radius,
                  'training_target': 'cached per-image IoU(K=2)-IoU(K=1)',
                  'training_candidate_sha256': sha(base.CANDIDATES)}
    (OUT / 'model.json').write_text(json.dumps(model_data, indent=2) + '\n')
    with (OUT / 'decisions.csv').open('w', newline='') as f:
        fields = list(predictions[0])
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader(); writer.writerows(predictions)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
