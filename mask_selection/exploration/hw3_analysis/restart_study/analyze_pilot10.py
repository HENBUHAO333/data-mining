#!/usr/bin/env python3
"""Inspect ten exploratory GPU smoke records, not a final evaluation."""
import hashlib
import json
from pathlib import Path
import numpy as np
from pycocotools import mask as coco

HERE=Path(__file__).resolve().parent
pred=HERE/'pilot10_predictions.json'
annotation=HERE/'samples/refcoco+_restart_development.json'
previous=HERE.parent/'live_20261201/dev200_sample_candidates.json'
data=json.loads(pred.read_text())
samples=json.loads(annotation.read_text())['data']
old=json.loads(previous.read_text())
assert len(data['records'])==10
assert hashlib.sha256(annotation.read_bytes()).hexdigest()==data['annotation_sha256']

def decode(v,h,w):
    if v is None: return np.zeros((h,w),dtype=bool)
    v=dict(v)
    if isinstance(v['counts'],str):v['counts']=v['counts'].encode('ascii')
    a=coco.decode(v).astype(bool)
    if a.shape!=(h,w):raise ValueError('Invalid shape')
    return a

rows=[]
for i,r in enumerate(data['records']):
    a=samples[i]
    if a['image_name']!=r['image_id'] or old[i]['index']!=i: raise ValueError('identity mismatch')
    h,w=a['height'],a['width']; gt=decode(a['gt_ann']['segmentation'],h,w)
    masks={k:decode(v,h,w) for k,v in r['masks'].items()}
    def score(mask):
        u=int((mask|gt).sum());return float((mask&gt).sum()/u) if u else 1.
    rows.append({'image_id':r['image_id'], 'initial_valid':r['initial_valid'],
                 'restart_valid':r['valid']['restart'], 'refine_valid':r['valid']['refine'],
                 'first_mask_matches_historical':bool(np.array_equal(masks['first'],decode(old[i]['pred_list'][0]['mask'],h,w))),
                 'iou':{k:score(v) for k,v in masks.items()},'cost':r['cost']})
summary={'scope':'Exploratory first 10 development images, not a final or full development evaluation.',
         'predictions_sha256':hashlib.sha256(pred.read_bytes()).hexdigest(),
         'annotation_sha256':hashlib.sha256(annotation.read_bytes()).hexdigest(),
         'historical_candidate_sha256':hashlib.sha256(previous.read_bytes()).hexdigest(),
         'n':len(rows), 'initial_valid':sum(r['initial_valid'] for r in rows),
         'restart_valid':sum(r['restart_valid'] for r in rows),
         'refine_valid':sum(r['refine_valid'] for r in rows),
         'first_masks_match_historical':sum(r['first_mask_matches_historical'] for r in rows),
         'restart_improves_iou_over_005':sum(r['iou']['restart']-r['iou']['refine']>.05 for r in rows),
         'restart_degrades_iou_over_005':sum(r['iou']['refine']-r['iou']['restart']>.05 for r in rows),
         'mean_timed_per_sample_excluding_model_load':sum(r['cost'].get('diagnostic_elapsed_seconds',0)+r['cost'].get('initial_generation_seconds',0)+r['cost'].get('initial_segmentation_seconds',0) for r in rows)/len(rows),
         'rows':rows}
output=HERE/'pilot10_analysis.json'
if output.exists():raise SystemExit('Refusing to overwrite prior analysis')
output.write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps({k:v for k,v in summary.items() if k!='rows'},indent=2))
