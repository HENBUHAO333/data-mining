#!/usr/bin/env python3
"""Assess the predeclared gate on the 40-image development set only.

Does not tune or freeze a rule threshold. Ground truth is used offline only.
"""
import hashlib
import json
from pathlib import Path
import numpy as np
from pycocotools import mask as coco
from analysis import metrics, paired_bootstrap

HERE=Path(__file__).resolve().parent
pred=HERE/'dev40_predictions.json'
ann=HERE/'samples/refcoco+_restart_development.json'
historical=HERE.parent/'live_20261201/dev200_sample_candidates.json'
out=HERE/'dev40_gate_analysis.json'
if out.exists(): raise SystemExit('Refusing to overwrite prior assessment')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
payload=json.loads(pred.read_text()); records=payload['records']
samples=json.loads(ann.read_text())['data']; old=json.loads(historical.read_text())
if len(records)!=40 or len(samples)!=40 or payload['annotation_sha256']!=sha(ann):
    raise ValueError('Development split incomplete or mismatched')

def decode(v,h,w):
    if v is None:return np.zeros((h,w),dtype=bool)
    v=dict(v)
    if isinstance(v['counts'],str):v['counts']=v['counts'].encode('ascii')
    mask=coco.decode(v).astype(bool)
    if mask.shape!=(h,w):raise ValueError('Mask shape mismatch')
    return mask

rows=[]
for i,(record, sample) in enumerate(zip(records,samples)):
    if record['image_id']!=sample['image_name'] or old[i]['index']!=i:
        raise ValueError('Sample identity mismatch')
    h,w=sample['height'],sample['width'];gt=decode(sample['gt_ann']['segmentation'],h,w)
    masks={k:decode(v,h,w) for k,v in record['masks'].items()}
    scores={k:[int((m&gt).sum()),int((m|gt).sum())] for k,m in masks.items()}
    def ratio(v): return v[0]/v[1] if v[1] else 1.
    rows.append({'image_id':record['image_id'],**scores,'self_score':record['self_score'],
                 'valid':record['valid'],'initial_valid':record['initial_valid'],
                 'match_prior_first_mask':bool(np.array_equal(masks['first'],decode(old[i]['pred_list'][0]['mask'],h,w))),
                 'delta_iou':ratio(scores['restart'])-ratio(scores['refine'])})
wins=sum(r['delta_iou']>.05 for r in rows); losses=sum(r['delta_iou']<-.05 for r in rows)
summary={'scope':'Predeclared 40-image development diagnostic; not independent final evaluation.',
 'predictions_sha256':sha(pred),'annotation_sha256':sha(ann),'config_sha256':payload['config_sha256'],
 'n':len(rows),'initial_valid':sum(r['initial_valid'] for r in rows),
 'historical_first_mask_matches':sum(r['match_prior_first_mask'] for r in rows),
 'restart_gain_over_005':wins,'restart_loss_over_005':losses,
 'gate_passes_outcome_criterion':wins>=5 and wins>losses,
 'methods':{name:metrics(rows,name) for name in ['refine','restart','oracle']},
 'restart_vs_refine_bootstrap_95pct':paired_bootstrap(rows,'restart'),
 'rows':rows}
out.write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps({k:v for k,v in summary.items() if k!='rows'},indent=2))
