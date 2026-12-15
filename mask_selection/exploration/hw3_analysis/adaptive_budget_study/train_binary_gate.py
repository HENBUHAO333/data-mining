#!/usr/bin/env python3
"""Train and evaluate the fixed K=1/K=8 CPU-only exploratory gate."""
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import sys

import numpy as np
import sklearn
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from audit import CANDIDATES, ANNOTATION, ev

AUDIT_ROWS = HERE/'results/offline_stage_rows.csv'
AUDIT_SUMMARY = HERE/'results/summary.json'
OUT = HERE/'binary_gate_results'
FEATURE_NAMES = ['image_aspect', 'mask_area_fraction', 'bbox_width_fraction', 'bbox_height_fraction',
                 'mask_bbox_fill', 'centroid_x', 'centroid_y', 'click_x', 'click_y',
                 'click_positive', 'click_inside_mask', 'caption_word_count',
                 'word_left', 'word_right', 'word_top', 'word_bottom',
                 'word_red', 'word_green', 'word_blue', 'word_white', 'word_black', 'word_yellow']


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def make_first_observation(record):
    """Discard every future candidate, all scores, metadata, and any GT."""
    c = record['pred_list'][0]
    if c.get('candidate') != 0 or not c.get('valid') or c.get('duplicate_of') is not None:
        raise ValueError('First greedy action must be valid and distinct for this pilot')
    h, w = record['height'], record['width']
    mask = ev.decode(c['mask'], h, w)
    if mask.shape != (h, w): raise ValueError('Wrong first-mask shape')
    click = c['clicks']
    y, x = click['coords']
    if type(y) is not int or type(x) is not int or not (0 <= y < h and 0 <= x < w):
        raise ValueError('First click outside image')
    if type(click['is_positive']) is not bool: raise ValueError('Bad click polarity')
    caption = record['caption'][0]
    if not isinstance(caption, str): raise ValueError('Invalid caption')
    return {'height': h, 'width': w, 'mask': mask, 'click_y': y, 'click_x': x,
            'click_positive': click['is_positive'], 'caption': caption}


def extract_features(obs):
    allowed = {'height', 'width', 'mask', 'click_y', 'click_x', 'click_positive', 'caption'}
    if set(obs) != allowed: raise ValueError('Unexpected state field: possible feature leakage')
    h, w = obs['height'], obs['width']
    mask = obs['mask']
    ys, xs = np.nonzero(mask)
    n = len(xs)
    if n:
        bw = (int(xs.max()) - int(xs.min()) + 1) / w
        bh = (int(ys.max()) - int(ys.min()) + 1) / h
        fill = (n / (h*w)) / (bw*bh)
        cx, cy = (float(xs.mean()) + .5)/w, (float(ys.mean()) + .5)/h
    else:
        bw = bh = fill = 0.0
        cx = cy = .5
    words = re.findall(r'[a-z]+', obs['caption'].lower())
    ws = set(words)
    values = [w/h, n/(h*w), bw, bh, fill, cx, cy,
              obs['click_x']/w, obs['click_y']/h, float(obs['click_positive']),
              float(mask[obs['click_y'], obs['click_x']]), len(words),
              float(bool(ws & {'left','leftmost'})), float(bool(ws & {'right','rightmost'})),
              float(bool(ws & {'top','upper'})), float(bool(ws & {'bottom','lower'})),
              *[float(color in ws) for color in ('red','green','blue','white','black','yellow')]]
    if len(values) != len(FEATURE_NAMES) or not np.isfinite(values).all():
        raise ValueError('Invalid feature vector')
    return np.asarray(values, dtype=float)


def quality(intersection, union):
    total_union = float(np.sum(union))
    return float(np.sum(intersection)/total_union) if total_union else 1.0


def policy_metrics(selected, table):
    intersection = np.where(selected, table['i8'], table['i1'])
    union = np.where(selected, table['u8'], table['u1'])
    individual = np.divide(intersection, union, out=np.ones_like(intersection, dtype=float), where=union!=0)
    return {'n_images': len(selected), 'expand_count': int(np.sum(selected)),
            'ciou': quality(intersection, union), 'mean_iou': float(individual.mean()),
            'iou_at_least_05': int((individual >= .5).sum()),
            'mean_model_calls': float(np.where(selected, table['model8'], 1).mean()),
            'mean_segmentation_calls': float(np.where(selected, table['seg8'], 1).mean())}


def paired_interval(selected, table, draws=5000, seed=20261209):
    rng = np.random.default_rng(seed)
    n = len(selected)
    delta = np.empty(draws)
    chosen_i = np.where(selected, table['i8'], table['i1'])
    chosen_u = np.where(selected, table['u8'], table['u1'])
    for b in range(draws):
        idx = rng.integers(0, n, n)
        delta[b] = quality(chosen_i[idx], chosen_u[idx]) - quality(table['i1'][idx], table['u1'][idx])
    return [float(v) for v in np.quantile(delta, [.025,.975])]


def matched_random(selected, table, n_draws=10000, seed=20261209):
    rng = np.random.default_rng(seed)
    n, count = len(selected), int(np.sum(selected))
    target = int(np.where(selected, table['model8'], 1).sum())
    values = []
    totals = []
    for _ in range(n_draws):
        choice = np.zeros(n, dtype=bool)
        choice[rng.choice(n, count, replace=False)] = True
        calls = int(np.where(choice, table['model8'], 1).sum())
        if abs(calls-target) <= 2:
            values.append(policy_metrics(choice, table)['ciou'])
            totals.append(calls)
    out = {'draws': n_draws, 'accepted': len(values), 'matched_expand_count': count,
           'target_total_model_calls': target, 'max_absolute_difference_calls': 2,
           'available': len(values) >= 100}
    if out['available']:
        out.update({'mean_ciou': float(np.mean(values)),
                    'ciou_2_5_and_97_5_percentiles': [float(x) for x in np.quantile(values,[.025,.975])],
                    'mean_model_calls': float(np.mean(totals)/n)})
    return out


def main():
    if OUT.exists(): raise SystemExit('Refusing to overwrite prior prototype results')
    audit = json.loads(AUDIT_SUMMARY.read_text())
    for path in (CANDIDATES, ANNOTATION, HERE/'audit.py', HERE/'PROTOCOL.md'):
        if sha(path) != audit['source_sha256'][str(path.relative_to(ROOT))]:
            raise ValueError(f'Audited input changed: {path.name}')
    if not audit['prefix_cost_reconstruction_supported']: raise ValueError('Audit did not verify prefix calls')
    records = json.loads(CANDIDATES.read_text())
    annotations = ev.expand_annotation(ANNOTATION)
    grouped = {}
    with AUDIT_ROWS.open(newline='') as f:
        for row in csv.DictReader(f):
            key = int(row['index'])
            stage = int(row['current_k'])
            if stage in grouped.setdefault(key, {}): raise ValueError('Duplicate stage row')
            grouped[key][stage] = row
    if len(records) != 200 or len(annotations) != 200 or len(grouped) != 200:
        raise ValueError('Expected 200 images')
    feature_matrix=[]; meta=[]
    for ordinal, rec in enumerate(records):
        if rec['index'] != ordinal: raise ValueError('Record order mismatch')
        rows = grouped[ordinal]
        if set(rows) != {1,2,4}: raise ValueError('Missing stage')
        one, four = rows[1], rows[4]
        image_id = int(re.search(r'(\d+)$', Path(rec['img_path']).stem).group(1))
        if int(one['image_id']) != image_id or image_id != annotations[ordinal]['image_name']:
            raise ValueError('Image identity mismatch')
        if one['split'] != four['split']: raise ValueError('Split mismatch')
        feature_matrix.append(extract_features(make_first_observation(rec)))
        meta.append({'index':ordinal, 'image_id':image_id, 'split':one['split'],
                     'i1':int(one['current_intersection']), 'u1':int(one['current_union']),
                     'iou1':float(one['current_iou']), 'i2':int(one['next_intersection']),
                     'u2':int(one['next_union']), 'model2':int(one['next_model_calls']),
                     'seg2':int(one['next_segmentation_calls']),
                     'i8':int(four['next_intersection']), 'u8':int(four['next_union']),
                     'iou8':float(four['next_iou']), 'model8':int(four['next_model_calls']),
                     'seg8':int(four['next_segmentation_calls'])})
    X=np.stack(feature_matrix)
    train=np.asarray([i for i,r in enumerate(meta) if r['split']=='train150'])
    dev=np.asarray([i for i,r in enumerate(meta) if r['split']=='dev50'])
    expected_order=np.random.default_rng(20261201).permutation(200)
    if len(train)!=150 or len(dev)!=50 or set(train)!=set(expected_order[:150]):
        raise ValueError('Split does not match prior image split')
    y=np.asarray([r['iou8']-r['iou1'] for r in meta])
    scaler=StandardScaler().fit(X[train])
    model=Ridge(alpha=10.0).fit(scaler.transform(X[train]), y[train])
    predictions=model.predict(scaler.transform(X))
    threshold=float(np.quantile(predictions[train], .75))
    area_threshold=float(np.quantile(X[train, FEATURE_NAMES.index('mask_area_fraction')], .25))
    selected=predictions[dev]>threshold
    area_selected=X[dev, FEATURE_NAMES.index('mask_area_fraction')]<area_threshold
    keys=('i1','u1','i2','u2','i8','u8','model2','seg2','model8','seg8')
    table={key:np.asarray([meta[i][key] for i in dev]) for key in keys}
    fixed2 = {'n_images':len(dev), 'ciou':quality(table['i2'],table['u2']),
              'mean_iou':float(np.mean(np.divide(table['i2'],table['u2'],out=np.ones(len(dev)),where=table['u2']!=0))),
              'mean_model_calls':float(table['model2'].mean()), 'mean_segmentation_calls':float(table['seg2'].mean())}
    score_y=y[dev]
    try:
        from scipy.stats import spearmanr
        correlation=float(spearmanr(predictions[dev], score_y).statistic)
        if not math.isfinite(correlation): correlation=None
    except ImportError:
        correlation=None
    result={
        'scope':'Exploratory offline first-mask replay on previously used 150/50 development split; not final or online validation.',
        'n_train':150, 'n_development':50, 'selector':'existing model self-score selector for K=2/K=8',
        'threshold':threshold, 'training_expand_count':int((predictions[train]>threshold).sum()),
        'development_expand_count':int(selected.sum()), 'area_rule_training_threshold':area_threshold,
        'target':'single-realization IoU(K8 self-score selection) - IoU(K1 greedy)',
        'development_regression_mae':float(np.mean(np.abs(predictions[dev]-score_y))),
        'development_spearman':correlation,
        'methods':{'greedy_k1':policy_metrics(np.zeros(len(dev),dtype=bool),table),
                   'fixed_k2':fixed2,'fixed_k8':policy_metrics(np.ones(len(dev),dtype=bool),table),
                   'area_rule':policy_metrics(area_selected,table),'learned_gate':policy_metrics(selected,table)},
        'random_gate_matched_to_learned':matched_random(selected,table),
        'learned_minus_greedy_ciou_bootstrap_95':paired_interval(selected,table),
        'bootstrap_draws':5000,'random_seed':20261209,
        'cost_note':'Historical counterfactual call reconstructions only; greedy/gate K1 does not call self-score. No live execution, gate runtime, candidate-generation or second-click wall time is measured.',
        'source_sha256':{str(p.relative_to(ROOT)):sha(p) for p in (CANDIDATES,ANNOTATION,AUDIT_ROWS,AUDIT_SUMMARY,HERE/'PROTOTYPE_PROTOCOL.md',Path(__file__))},
    }
    model_data={'feature_names':FEATURE_NAMES,'scaler_mean':scaler.mean_.tolist(),
                'scaler_scale':scaler.scale_.tolist(),'coef':model.coef_.tolist(),
                'intercept':float(model.intercept_),'threshold':threshold,'model':'standardized Ridge alpha=10',
                'sklearn_version':sklearn.__version__,'numpy_version':np.__version__,
                'training_examples':150,'candidate_input_sha256':sha(CANDIDATES)}
    OUT.mkdir()
    (OUT/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    (OUT/'model.json').write_text(json.dumps(model_data,indent=2)+'\n')
    with (OUT/'predictions.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['index','image_id','split','predicted_gain','expand','area_rule_expand'])
        writer.writeheader()
        for i,r in enumerate(meta):
            writer.writerow({'index':r['index'],'image_id':r['image_id'],'split':r['split'],
                             'predicted_gain':predictions[i],'expand':bool(predictions[i]>threshold),
                             'area_rule_expand':bool(X[i,FEATURE_NAMES.index('mask_area_fraction')]<area_threshold)})
    with (OUT/'offline_evaluation.csv').open('w',newline='') as f:
        fields=['index','image_id','split','iou1','iou8','actual_delta_iou','i1','u1','i8','u8','model8','seg8']
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for i,r in enumerate(meta):writer.writerow({**{k:r[k] for k in fields if k!='actual_delta_iou'},'actual_delta_iou':y[i]})
    print(json.dumps(result,indent=2))


if __name__=='__main__': main()
