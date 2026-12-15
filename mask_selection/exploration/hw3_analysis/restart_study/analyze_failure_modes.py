#!/usr/bin/env python3
"""Explain the frozen dev40 results offline; no tuning or model invocation."""
import hashlib
import json
import statistics
from collections import Counter
from pathlib import Path

HERE=Path(__file__).resolve().parent
pred=HERE/'dev40_predictions.json'
gate=HERE/'dev40_gate_analysis.json'
output=HERE/'dev40_failure_modes.json'
if output.exists(): raise SystemExit(f'Refusing to overwrite {output}')
p=json.loads(pred.read_text())['records']
g=json.loads(gate.read_text())
if hashlib.sha256(pred.read_bytes()).hexdigest()!=g['predictions_sha256']:
    raise ValueError('Predictions do not match gate analysis')
rows=g['rows']
if len(p)!=40 or len(rows)!=40: raise ValueError('Expected all 40 samples')


def describe(group):
    return {'n':len(group),
        'gain_over_0_05':sum(r['delta_iou']>.05 for _,r in group),
        'loss_over_0_05':sum(r['delta_iou']<-.05 for _,r in group),
        'mean_per_image_iou_difference':statistics.mean(r['delta_iou'] for _,r in group) if group else None,
        'image_ids':[r['image_id'] for _,r in group]}


pairs=list(zip(p,rows))
for pred_row,score_row in pairs:
    if pred_row['image_id']!=score_row['image_id']:raise ValueError('Image IDs do not match')
valid=[(x,y) for x,y in pairs if y['valid']['restart']]
invalid=[(x,y) for x,y in pairs if not y['valid']['restart']]
reasons=Counter('negative_output' if 'Negative point:' in (x.get('branches',{}).get('restart',{}).get('raw') or '') else 'other_invalid' for x,_ in invalid)
result={'scope':'Post-hoc analysis of the same 40 development images; not independent validation.',
        'predictions_sha256':hashlib.sha256(pred.read_bytes()).hexdigest(),
        'gate_sha256':hashlib.sha256(gate.read_bytes()).hexdigest(),
        'executed_restart':describe(valid),'invalid_restart_first_mask_fallback':describe(invalid),
        'invalid_output_categories':dict(reasons),
        'executed_restart_same_click_as_refine':sum(x['branches']['refine']['action']==x['branches']['restart']['action'] for x,_ in valid),
        'interpretation':'Both >0.05 gains occurred under invalid-restart first-mask fallback; no executed restart gained >0.05. This descriptive subset comparison does not identify causal mechanism.'}
output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(result,indent=2))
