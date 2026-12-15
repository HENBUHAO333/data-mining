#!/usr/bin/env python3
"""Score saved paired trajectories at one, two and seven clicks, on CPU."""
import json
from pathlib import Path
import numpy as np
from pycocotools import mask as coco

here = Path(__file__).resolve().parent
inputs = [here / 'heldout300_continue_greedy.json', here / 'heldout300_continue_selfscore.json']
runs = [json.loads(p.read_text()) for p in inputs]
if len(runs[0]) != 300 or len(runs[1]) != 300:
    raise ValueError('Expected both complete 300-image runs')
rows = []
seen = set()
for a, b in zip(*runs):
    for key in ('index', 'img_path', 'caption', 'height', 'width', 'gt_mask'):
        if a[key] != b[key]:
            raise ValueError(f'Mismatched pair: {key}')
    if a['index'] in seen:
        raise ValueError('Duplicate index')
    seen.add(a['index'])
    gt = coco.decode(a['gt_mask']).astype(bool)
    result = []
    for rec in (a, b):
        pred_list = rec['pred_list']
        if len(pred_list) != 7:
            raise ValueError(f'Expected seven saved masks at {a["index"]}')
        trajectory = []
        for pred in pred_list:
            mask = coco.decode(pred['mask']).astype(bool)
            intersection = int(np.count_nonzero(gt & mask))
            union = int(np.count_nonzero(gt | mask))
            trajectory.append([intersection, union, intersection / union if union else 1.])
        result.append(trajectory)
    rows.append(result)

arr = np.array(rows, dtype=float)  # image, policy, step, intersection/union/IoU
rng = np.random.default_rng(20261201)
boot = rng.integers(0, len(rows), size=(5000, len(rows)))
out = {'scope': 'Exploratory saved prefixes on the same 300 images used for first-mask evaluation. Self-score selector, not pairwise ranker.',
       'n': len(rows), 'bootstrap_seed': 20261201, 'steps': {}}
for step in (1, 2, 7):
    x, y = arr[:, 0, step - 1], arr[:, 1, step - 1]
    def metrics(v):
        return {'ciou': float(v[:,0].sum()/v[:,1].sum()), 'mean_iou': float(v[:,2].mean()),
                'hits_at_50': int((v[:,2] >= .5).sum())}
    diffs = y[boot,0].sum(axis=1)/y[boot,1].sum(axis=1)-x[boot,0].sum(axis=1)/x[boot,1].sum(axis=1)
    out['steps'][str(step)] = {'greedy': metrics(x), 'sample_selfscore': metrics(y),
        'ciou_difference': float(y[:,0].sum()/y[:,1].sum()-x[:,0].sum()/x[:,1].sum()),
        'ciou_difference_bootstrap_95pct': [float(v) for v in np.quantile(diffs,[.025,.975])],
        'improved_over_1pp': int(((y[:,2]-x[:,2])>.01).sum()),
        'degraded_over_1pp': int(((x[:,2]-y[:,2])>.01).sum())}
destination = here / 'heldout300_prefix12_analysis.json'
destination.write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
