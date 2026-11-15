#!/usr/bin/env python3
"""Compute fixed-trajectory analyses from a SegAgent prediction JSON (CPU)."""
import argparse
import csv
import json
import math
from pathlib import Path
import numpy as np
from pycocotools import mask as coco_mask

parser = argparse.ArgumentParser()
parser.add_argument('predictions', type=Path)
parser.add_argument('--output-dir', type=Path, default=Path('analysis_outputs'))
args = parser.parse_args()
args.output_dir.mkdir(parents=True, exist_ok=True)
examples = json.loads(args.predictions.read_text())
rows = []
intersections = []
unions = []
ious = []
for i, ex in enumerate(examples):
    traj = ex['pred_list']
    if len(traj) != 7:
        raise ValueError(f'Sample {i} has {len(traj)} masks; expected 7')
    gt = coco_mask.decode(ex['gt_mask']).astype(bool)
    one_i, one_u, one_iou = [], [], []
    for step in traj:
        pred = coco_mask.decode(step['mask']).astype(bool)
        if pred.shape != gt.shape:
            raise ValueError(f'Mask shape mismatch at sample {i}')
        inter = int(np.count_nonzero(pred & gt))
        union = int(np.count_nonzero(pred | gt))
        one_i.append(inter); one_u.append(union); one_iou.append(inter / union if union else 1.0)
    intersections.append(one_i); unions.append(one_u); ious.append(one_iou)
    row = {'index': i, 'image': Path(ex['img_path']).name, 'caption': ex['caption'][0],
           'gt_area': int(np.count_nonzero(gt))}
    row.update({f'iou_{j+1}': x for j, x in enumerate(one_iou)})
    row['delta_7_minus_1'] = one_iou[-1] - one_iou[0]
    rows.append(row)
I = np.array(intersections); U = np.array(unions); V = np.array(ious)
first, last = V[:,0], V[:,-1]
poor = first < .1
startzero_finalzero = (first == 0) & (last == 0)
summary = {
    'sample_count': len(examples),
    'cIoU_by_step': (I.sum(axis=0) / U.sum(axis=0)).tolist(),
    'mean_iou_by_step': V.mean(axis=0).tolist(),
    'median_iou_by_step': np.median(V, axis=0).tolist(),
    'zero_iou_by_step': (V == 0).sum(axis=0).tolist(),
    'first_below_10pct_count': int(poor.sum()),
    'first_below_10pct_final_at_least_50pct': int((poor & (last >= .5)).sum()),
    'first_below_10pct_ever_steps_2_to_7_at_least_50pct': int((poor & (V[:,1:] >= .5).any(axis=1)).sum()),
    'final_zero_count': int((last == 0).sum()),
    'first_and_final_zero_count': int(startzero_finalzero.sum()),
    'first_and_final_zero_all_steps_zero_count': int((startzero_finalzero & (V == 0).all(axis=1)).sum()),
    'net_improved_over_1_percentage_point': int((last-first > .01).sum()),
    'net_degraded_over_1_percentage_point': int((last-first < -.01).sum()),
    'net_within_1_percentage_point': int((np.abs(last-first) <= .01).sum()),
    'max_net_improvement_percentage_points': float((last-first).max()*100),
    'max_net_degradation_percentage_points': float((last-first).min()*100),
    'final_zero_samples': [row for row in rows if row['iou_7'] == 0],
    'poor_first_samples': [row for row in rows if row['iou_1'] < .1],
}
with (args.output_dir / 'per_sample.csv').open('w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows)
(args.output_dir / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False)+'\n')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                     'pdf.fonttype': 42, 'ps.fonttype': 42})
fig, (ax, bx) = plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
steps=np.arange(1,8)
ax.plot(steps, 100*I.sum(axis=0)/U.sum(axis=0), '-o', label='cIoU', color='#27599e')
ax.plot(steps, 100*V.mean(axis=0), '-s', label='Mean IoU', color='#c3552b')
ax.set(xlabel='Click / recorded step',ylabel='IoU (%)',xticks=steps,ylim=(55,85),title='Aggregate IoU by step')
ax.grid(alpha=.2); ax.legend(frameon=False)
bx.scatter(first[~poor]*100,last[~poor]*100,s=23,alpha=.55,color='#27599e',label='First-step IoU ≥ 10%')
bx.scatter(first[poor]*100,last[poor]*100,s=35,alpha=.8,color='#c3552b',label='First-step IoU < 10%')
bx.plot([0,100],[0,100],'--',lw=1,color='grey')
bx.axvline(10,color='#c3552b',lw=.8,ls=':');bx.axhline(50,color='#c3552b',lw=.8,ls=':')
bx.set(xlabel='First-step IoU (%)',ylabel='Seventh-step IoU (%)',xlim=(-4,104),ylim=(-4,104),title='Per-expression change');bx.grid(alpha=.2);bx.legend(frameon=False,fontsize=8,loc='lower right')
fig.suptitle('RefCOCO+ validation: fixed 100-expression subset',fontweight='bold')
fig.savefig(args.output_dir/'trajectory_analysis.png',dpi=200)
fig.savefig(args.output_dir/'trajectory_analysis.pdf')
print('Wrote',args.output_dir/'summary.json','and analysis figures')
