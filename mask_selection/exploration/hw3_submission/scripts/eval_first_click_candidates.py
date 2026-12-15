#!/usr/bin/env python3
"""Offline scoring of first-click candidates (CPU). Ground truth is used only here.

Reports the oracle recall of the candidate set (does any candidate reach the IoU
threshold?), duplicate rates, selection by the model's own score, and timing.
Oracle recall is an upper bound for any selector, not a selector's result.

  python scripts/eval_first_click_candidates.py RUN/candidates.json ANNOTATION.json OUT.json \
      [--baseline results/predictions.json] [--threshold 0.5]
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np
from pycocotools import mask as mu

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parents[1] / 'runtime/segagent'))
from evaltools.first_click_candidates import select_by_self_score  # noqa: E402

_IOU = re.compile(r'Current IOU:\s*([0-9]+(?:\.[0-9]+)?)')


def _parse_model_iou(step):
    """Historical 'Current IOU' value of a saved step, or None (torch-free)."""
    match = _IOU.search(step.get('outputs') or '')
    return float(match.group(1)) if match else None

DUPLICATE_MASK_IOU = 0.8


def decode(seg, h, w):
    if seg is None:
        return np.zeros((h, w), dtype=bool)
    if isinstance(seg, list):
        return mu.decode(mu.merge(mu.frPyObjects(seg, h, w))).astype(bool)
    if isinstance(seg.get('counts'), list):
        return mu.decode(mu.frPyObjects(seg, h, w)).astype(bool)
    return mu.decode(seg).astype(bool)


def inter_union(a, b):
    return int(np.logical_and(a, b).sum()), int(np.logical_or(a, b).sum())


def ratio(i, u):
    return i / u if u else 1.0


def expand_annotation(path):
    """Expanded (image id, caption, height, width, gt) in the evaluator's order."""
    out = []
    for rec in json.loads(Path(path).read_text())['data']:
        name = rec['image_name']
        if isinstance(name, str) and '.png' in name:
            continue
        captions = rec['gt_ann']['caption']
        captions = captions if isinstance(captions, list) else [captions]
        for caption in captions:
            out.append({'image_name': name, 'caption': caption, 'height': rec['height'],
                        'width': rec['width'], 'gt': rec['gt_ann']['segmentation']})
    return out


def evaluate(records, expanded, threshold, baseline=None):
    rows, max_k = [], max(len(r['pred_list']) for r in records)
    totals = {'greedy': [0, 0], 'oracle': [0, 0], 'self_score': [0, 0]}
    for rec in records:
        ref = expanded[rec['index']]
        stem = Path(rec['img_path']).stem
        same_image = (int(stem.split('_')[-1]) == ref['image_name'] if isinstance(ref['image_name'], int)
                      else stem == Path(str(ref['image_name'])).stem)
        if ref['caption'] != rec['caption'][0] or not same_image:
            raise SystemExit(f'sample identity mismatch at index {rec["index"]}')
        h, w = rec['height'], rec['width']
        gt = decode(ref['gt'], h, w)
        cands = rec['pred_list']
        ious, distinct_masks = [], []
        for c in cands:
            if not c['valid']:
                ious.append(None)
                continue
            m = decode(c['mask'], h, w)
            i, u = inter_union(m, gt)
            ious.append((i, u))
            if c['duplicate_of'] is None and not any(
                    ratio(*inter_union(m, d)) >= DUPLICATE_MASK_IOU for d in distinct_masks):
                distinct_masks.append(m)
        valid_ious = [x for x in ious if x is not None]
        hits = [k for k, x in enumerate(ious) if x is not None and ratio(*x) >= threshold]
        greedy = ious[0] if ious and ious[0] is not None else (0, int(gt.sum()))
        oracle = max(valid_ious, key=lambda x: ratio(*x)) if valid_ious else (0, int(gt.sum()))
        choice = select_by_self_score(cands)
        chosen = ious[choice] if choice is not None else (0, int(gt.sum()))
        for key, val in (('greedy', greedy), ('oracle', oracle), ('self_score', chosen)):
            totals[key][0] += val[0]
            totals[key][1] += val[1]
        reproduces = score_reproduces = None
        if baseline is not None:
            history = baseline[rec['index']]['pred_list']
            reproduces = cands[0]['clicks'] == history[0]['clicks']
            # The greedy candidate's self-score sees the same input as historical step 2.
            if cands[0].get('self_score') is not None and len(history) > 1:
                score_reproduces = cands[0]['self_score'] == _parse_model_iou(history[1])
        rows.append({
            'index': rec['index'], 'caption': rec['caption'][0],
            'requested': len(cands), 'valid': sum(c['valid'] for c in cands),
            'distinct_clicks': sum(c['valid'] and c['duplicate_of'] is None for c in cands),
            'distinct_masks': len(distinct_masks),
            'greedy_iou': round(ratio(*greedy), 4), 'oracle_iou': round(ratio(*oracle), 4),
            'first_hit_candidate': hits[0] if hits else None,
            'self_score_choice': choice, 'self_score_iou': round(ratio(*chosen), 4),
            'self_scores': [c.get('self_score') for c in cands],
            'candidate_ious': [None if x is None else round(ratio(*x), 4) for x in ious],
            'greedy_reproduces_baseline': reproduces,
            'greedy_score_reproduces_baseline': score_reproduces,
            'model_calls': rec['first_click_candidates']['model_calls'],
            'segmentation_calls': rec['first_click_candidates']['segmentation_calls'],
            'wall_seconds': rec['first_click_candidates'].get('wall_seconds'),
        })

    n = len(rows)
    recall_at_k = {k: sum(r['first_hit_candidate'] is not None and r['first_hit_candidate'] < k
                          for r in rows) for k in range(1, max_k + 1)}
    total_valid = sum(r['valid'] for r in rows)
    all_cands = [c for rec in records for c in rec['pred_list']]
    summary = {
        'note': 'Oracle recall uses ground truth and is an upper bound, not a selector result.',
        'samples': n, 'iou_threshold': threshold,
        'oracle_recall_at_k': {str(k): {'hits': v, 'rate': v / n} for k, v in recall_at_k.items()},
        'greedy_hits': recall_at_k[1],
        'self_score_selection_hits': sum(r['self_score_iou'] >= threshold for r in rows),
        'cIoU': {k: ratio(*v) for k, v in totals.items()},
        'mean_iou': {'greedy': float(np.mean([r['greedy_iou'] for r in rows])),
                     'oracle': float(np.mean([r['oracle_iou'] for r in rows])),
                     'self_score': float(np.mean([r['self_score_iou'] for r in rows]))},
        'valid_candidates': total_valid, 'requested_candidates': sum(r['requested'] for r in rows),
        'mean_distinct_clicks': float(np.mean([r['distinct_clicks'] for r in rows])),
        'mean_distinct_masks': float(np.mean([r['distinct_masks'] for r in rows])),
        'exact_duplicate_click_rate': (sum(c['valid'] and c['duplicate_of'] is not None for c in all_cands)
                                       / total_valid if total_valid else None),
        'model_calls': sum(r['model_calls'] for r in rows),
        'segmentation_calls': sum(r['segmentation_calls'] for r in rows),
        'seconds_per_call': {key: (sum(c['seconds'][key] for c in all_cands) /
                                   max(1, sum(c['seconds'][key] > 0 for c in all_cands)))
                             for key in ('generate', 'segment', 'score')},
        'mean_wall_seconds_per_sample': (float(np.mean([r['wall_seconds'] for r in rows]))
                                         if all(r['wall_seconds'] is not None for r in rows) else None),
    }
    if baseline is not None:
        summary['greedy_reproduces_baseline_first_click'] = sum(bool(r['greedy_reproduces_baseline']) for r in rows)
        checked = [r['greedy_score_reproduces_baseline'] for r in rows
                   if r['greedy_score_reproduces_baseline'] is not None]
        summary['greedy_score_reproduces_baseline_step2'] = {'matches': sum(checked), 'checked': len(checked)}
    return summary, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('candidates')
    parser.add_argument('annotation')
    parser.add_argument('output')
    parser.add_argument('--baseline', help='historical predictions.json with the same index order')
    parser.add_argument('--threshold', type=float, default=0.5)
    cli = parser.parse_args()
    out = Path(cli.output)
    csv_path = out.with_suffix('.csv')
    for p in (out, csv_path):
        if p.exists():
            raise SystemExit(f'Refusing to overwrite {p}')
    records = json.loads(Path(cli.candidates).read_text())
    baseline = json.loads(Path(cli.baseline).read_text()) if cli.baseline else None
    summary, rows = evaluate(records, expand_annotation(cli.annotation), cli.threshold, baseline)
    out.write_text(json.dumps(summary, indent=1))
    with csv_path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
