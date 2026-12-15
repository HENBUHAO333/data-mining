#!/usr/bin/env python3
"""Offline paired first-mask evaluation, including image-level bootstrap."""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('candidate_eval', ROOT / 'hw3_submission/scripts/eval_first_click_candidates.py')
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)
p = argparse.ArgumentParser()
p.add_argument('candidates', type=Path)
p.add_argument('annotation', type=Path)
p.add_argument('output', type=Path)
p.add_argument('--seed', type=int, default=20261201)
p.add_argument('--bootstrap', type=int, default=5000)
args = p.parse_args()
if args.output.exists():
    raise SystemExit(f'Refusing to overwrite {args.output}')
records = json.loads(args.candidates.read_text())
annotations = ev.expand_annotation(args.annotation)
# Run existing identity validation before reading sample masks below.
ev.evaluate(records, annotations, .5)
rows = []
for rec in records:
    ref = annotations[rec['index']]
    gt = ev.decode(ref['gt'], rec['height'], rec['width'])
    candidates = rec['pred_list']
    chosen = ev.select_by_self_score(candidates)
    outputs = []
    for candidate in (candidates[0] if candidates[0]['valid'] else None,
                      candidates[chosen] if chosen is not None else None):
        prediction = ev.decode(candidate['mask'] if candidate else None, *gt.shape)
        intersection, union = ev.inter_union(gt, prediction)
        outputs.append((intersection, union, ev.ratio(intersection, union)))
    click = candidates[0]['clicks']
    if click is None:
        group = 'first_click_invalid'
    else:
        y, x = click['coords']
        group = 'first_click_in_target' if 0 <= y < gt.shape[0] and 0 <= x < gt.shape[1] and gt[y, x] else 'first_click_outside_target'
    rows.append((group, *outputs))


def metrics(group):
    a = np.array([r[1] for r in group], dtype=float)
    b = np.array([r[2] for r in group], dtype=float)
    return {'n': len(group), 'greedy_cIoU': float(a[:, 0].sum()/a[:, 1].sum()),
            'selected_cIoU': float(b[:, 0].sum()/b[:, 1].sum()),
            'greedy_mean_IoU': float(a[:, 2].mean()), 'selected_mean_IoU': float(b[:, 2].mean()),
            'greedy_hit_count': int((a[:, 2]>=.5).sum()), 'selected_hit_count': int((b[:, 2]>=.5).sum()),
            'gained_hit': int(((a[:, 2]<.5)&(b[:, 2]>=.5)).sum()),
            'lost_hit': int(((a[:, 2]>=.5)&(b[:, 2]<.5)).sum()),
            'improved_over_one_point': int(((b[:, 2]-a[:, 2])>.01).sum()),
            'degraded_over_one_point': int(((a[:, 2]-b[:, 2])>.01).sum())}


summary = {'scope': 'First-mask, paired, image-balanced input dataset; not seven-step performance.',
           'all': metrics(rows), 'groups': {}, 'bootstrap_seed': args.seed, 'bootstrap_replicates': args.bootstrap}
for name in sorted(set(r[0] for r in rows)):
    summary['groups'][name] = metrics([r for r in rows if r[0] == name])
rng = np.random.default_rng(args.seed)
a = np.array([r[1] for r in rows], dtype=float)
b = np.array([r[2] for r in rows], dtype=float)
diffs = []
for _ in range(args.bootstrap):
    ix = rng.integers(0, len(rows), len(rows))
    diffs.append(b[ix, 0].sum()/b[ix, 1].sum() - a[ix, 0].sum()/a[ix, 1].sum())
summary['paired_bootstrap_cIoU_difference_95pct'] = [float(x) for x in np.quantile(diffs, [.025, .975])]
args.output.write_text(json.dumps(summary, indent=2)+'\n')
print(json.dumps(summary, indent=2))
