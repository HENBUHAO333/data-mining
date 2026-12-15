#!/usr/bin/env python3
"""Audit observed candidate prefixes; offline labels only, no model training."""
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PREVIOUS = ROOT / 'hw3_analysis/live_20261201'
CANDIDATES = PREVIOUS / 'dev200_sample_candidates.json'
ANNOTATION = ROOT / 'runpod_preparation/final_project_20261130/splits_ready/refcoco+_development.json'
IMAGE_ROOT = ROOT / 'runpod_preparation/segagent/data/images/mscoco/images/train2014'
EVALUATOR = ROOT / 'hw3_submission/scripts/eval_first_click_candidates.py'
RUNTIME = ROOT / '../runtime/segagent/evaltools/first_click_candidates.py'
OUTPUT = HERE / 'results'

spec = importlib.util.spec_from_file_location('candidate_eval', EVALUATOR)
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def valid_score(score):
    return isinstance(score, (int, float)) and not isinstance(score, bool) and math.isfinite(score) and 0 <= score <= 100


def summarize(rows):
    n = len(rows)
    if not n:
        raise ValueError('Cannot summarize empty rows')
    d = np.asarray([r['offline_delta_iou'] for r in rows])
    current_i = sum(r['current_intersection'] for r in rows)
    current_u = sum(r['current_union'] for r in rows)
    next_i = sum(r['next_intersection'] for r in rows)
    next_u = sum(r['next_union'] for r in rows)
    return {
        'n_images': n, 'selected_changed': sum(r['selection_changed'] for r in rows),
        'gain_gt_005': int(np.sum(d > .05)), 'loss_gt_005': int(np.sum(d < -.05)),
        'within_plus_minus_005': int(np.sum((d >= -.05) & (d <= .05))),
        'mean_delta_iou': float(np.mean(d)),
        'current_ciou': ev.ratio(current_i, current_u), 'next_ciou': ev.ratio(next_i, next_u),
        'current_mean_iou': float(np.mean([r['current_iou'] for r in rows])),
        'next_mean_iou': float(np.mean([r['next_iou'] for r in rows])),
        'current_mean_model_calls': float(np.mean([r['current_model_calls'] for r in rows])),
        'next_mean_model_calls': float(np.mean([r['next_model_calls'] for r in rows])),
        'current_mean_segmentation_calls': float(np.mean([r['current_segmentation_calls'] for r in rows])),
        'next_mean_segmentation_calls': float(np.mean([r['next_segmentation_calls'] for r in rows])),
        'current_mean_recorded_components_seconds': float(np.mean([r['current_component_seconds'] for r in rows])),
        'next_mean_recorded_components_seconds': float(np.mean([r['next_component_seconds'] for r in rows])),
    }


def main():
    if OUTPUT.exists():
        raise SystemExit('Refusing to overwrite results')
    records = json.loads(CANDIDATES.read_text())
    annotations = ev.expand_annotation(ANNOTATION)
    if len(records) != 200 or len(annotations) != 200:
        raise ValueError('Expected 200 candidate records and annotations')
    order = np.random.default_rng(20261201).permutation(len(records))
    train = set(order[:150].tolist())
    seen_ids = set()
    rows = []
    checks = {'image_identity_mismatches': 0, 'dimensions_mismatches': 0,
              'missing_local_images': 0, 'invalid_candidates': 0, 'duplicate_candidates': 0,
              'valid_distinct_missing_score': 0, 'score_output_missing_after_attempt': 0,
              'score_attempt_timing_missing_or_zero': 0, 'unexpected_score_data_on_duplicate': 0,
              'full_count_mismatch': 0, 'missing_or_invalid_timing_values': 0,
              'summary_component_timing_mismatch': 0, 'invalid_greedy': 0}
    for ordinal, rec in enumerate(records):
        idx = rec['index']
        if idx != ordinal:
            raise ValueError('Unexpected candidate ordering; partition provenance unclear')
        ann = annotations[idx]
        image_id = int(re.search(r'(\d+)$', Path(rec['img_path']).stem).group(1))
        if image_id in seen_ids:
            raise ValueError(f'Duplicate image ID: {image_id}')
        seen_ids.add(image_id)
        if image_id != ann['image_name'] or rec['caption'][0] != ann['caption']:
            checks['image_identity_mismatches'] += 1
            raise ValueError('Candidate and annotation identity differ')
        h, w = rec['height'], rec['width']
        if (h, w) != (ann['height'], ann['width']):
            checks['dimensions_mismatches'] += 1
            raise ValueError('Candidate and annotation dimensions differ')
        if not (IMAGE_ROOT / Path(rec['img_path']).name).is_file():
            checks['missing_local_images'] += 1
        cands = rec['pred_list']
        if len(cands) != 8 or [c.get('candidate') for c in cands] != list(range(8)):
            raise ValueError('Expected eight ordered candidates')
        gt = ev.decode(ann['gt'], h, w)
        if gt.shape != (h, w):
            raise ValueError('GT dimensions mismatch')
        metrics = []
        distinct = 0
        total_times = {'generate': 0.0, 'segment': 0.0, 'score': 0.0}
        prefix_info = {}
        for j, c in enumerate(cands):
            if not isinstance(c.get('valid'), bool):
                raise ValueError('Invalid validity flag')
            duration = c.get('seconds') or {}
            for key in total_times:
                value = duration.get(key)
                if not isinstance(value, (float, int)) or not math.isfinite(value) or value < 0:
                    checks['missing_or_invalid_timing_values'] += 1
                    raise ValueError('Missing or invalid candidate timing')
                total_times[key] += float(value)
            if not c['valid']:
                checks['invalid_candidates'] += 1
                if j == 0: checks['invalid_greedy'] += 1
                metrics.append((0, int(gt.sum())))
            else:
                mask = ev.decode(c['mask'], h, w)
                if mask.shape != (h, w): raise ValueError('Mask dimensions mismatch')
                metrics.append(ev.inter_union(gt, mask))
                prior = c.get('duplicate_of')
                if prior is None:
                    distinct += 1
                    if not valid_score(c.get('self_score')): checks['valid_distinct_missing_score'] += 1
                    if c.get('self_score_output') is None: checks['score_output_missing_after_attempt'] += 1
                    if duration['score'] <= 0: checks['score_attempt_timing_missing_or_zero'] += 1
                else:
                    checks['duplicate_candidates'] += 1
                    if not isinstance(prior, int) or not 0 <= prior < j or not cands[prior]['valid']:
                        raise ValueError('Invalid duplicate pointer')
                    old = cands[prior]
                    if c['clicks'] != old['clicks'] or not np.array_equal(mask, ev.decode(old['mask'], h, w)) or c.get('self_score') != old.get('self_score'):
                        raise ValueError('Duplicate candidate does not reproduce prior candidate')
                    if c.get('self_score_output') is not None or duration['score'] != 0 or duration['segment'] != 0:
                        checks['unexpected_score_data_on_duplicate'] += 1
            if j + 1 in (1, 2, 4, 8):
                k = j + 1
                selected = ev.select_by_self_score(cands[:k])
                pair = (0, int(gt.sum())) if selected is None else metrics[selected]
                prefix_info[k] = {
                    'selected': selected, 'intersection': pair[0], 'union': pair[1],
                    'iou': ev.ratio(*pair), 'model_calls': k + distinct,
                    'segmentation_calls': distinct,
                    'component_seconds': sum(total_times.values()),
                    'valid_scores': sum(valid_score(x.get('self_score')) for x in cands[:k] if x['valid'] and x['duplicate_of'] is None),
                }
        full = rec['first_click_candidates']
        if full['requested'] != 8 or full['model_calls'] != 8 + distinct or full['segmentation_calls'] != distinct:
            checks['full_count_mismatch'] += 1
        if any(not math.isclose(total_times[key], float(full['seconds'][key]), rel_tol=1e-8, abs_tol=1e-8) for key in total_times):
            checks['summary_component_timing_mismatch'] += 1
        for k, nxt in ((1, 2), (2, 4), (4, 8)):
            a, b = prefix_info[k], prefix_info[nxt]
            rows.append({
                'index': idx, 'image_id': image_id, 'split': 'train150' if ordinal in train else 'dev50',
                'current_k': k, 'next_k': nxt, 'current_selected': a['selected'],
                'next_selected': b['selected'], 'selection_changed': a['selected'] != b['selected'],
                'current_intersection': a['intersection'], 'current_union': a['union'], 'current_iou': a['iou'],
                'next_intersection': b['intersection'], 'next_union': b['union'], 'next_iou': b['iou'],
                'offline_delta_iou': b['iou'] - a['iou'],
                'current_model_calls': a['model_calls'], 'next_model_calls': b['model_calls'],
                'current_segmentation_calls': a['segmentation_calls'], 'next_segmentation_calls': b['segmentation_calls'],
                'current_component_seconds': a['component_seconds'], 'next_component_seconds': b['component_seconds'],
                'current_valid_distinct_self_scores': a['valid_scores'],
            })
    summary = {
        'scope': 'Exploratory first-mask development-data audit; no model training or GPU run.',
        'selection': 'existing self-score prefix selector; GT only in offline metrics and labels',
        'source_sha256': {str(p.relative_to(ROOT)): sha(p) for p in (CANDIDATES, ANNOTATION, EVALUATOR, RUNTIME, HERE/'PROTOCOL.md', Path(__file__))},
        'split': {'seed': 20261201, 'training_images': 150, 'development_images': 50,
                  'unit': 'image; stages never cross splits'},
        'n_images': len(records), 'n_image_stage_rows': len(rows), 'checks': checks,
        'prefix_cost_reconstruction_supported': all(checks[key] == 0 for key in
            ('full_count_mismatch', 'missing_or_invalid_timing_values', 'score_attempt_timing_missing_or_zero', 'unexpected_score_data_on_duplicate')),
        'cost_note': 'Prefix counts include one model self-score call per valid distinct candidate; greedy without scoring costs one model call plus one segmentation. Timing is summed historical component times, not end-to-end wall time.',
        'stages': {},
    }
    for k in (1, 2, 4):
        stage = [r for r in rows if r['current_k'] == k]
        summary['stages'][f'{k}_to_{k*2}'] = {
            name: summarize([r for r in stage if name == 'all' or r['split'] == name])
            for name in ('all', 'train150', 'dev50')}
    OUTPUT.mkdir()
    (OUTPUT/'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False)+'\n')
    with (OUTPUT/'offline_stage_rows.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
