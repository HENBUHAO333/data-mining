#!/usr/bin/env python3
"""Paired offline scoring of two complete fixed-click continuation runs."""
import argparse
import json
from pathlib import Path
import numpy as np
from pycocotools import mask as coco

p=argparse.ArgumentParser()
p.add_argument('baseline',type=Path)
p.add_argument('method',type=Path)
p.add_argument('output',type=Path)
p.add_argument('--seed',type=int,default=20261201)
args=p.parse_args()
if args.output.exists(): raise SystemExit('Refusing to overwrite output')
a=json.loads(args.baseline.read_text());b=json.loads(args.method.read_text())
if not a or len(a)!=len(b): raise ValueError('Empty or unequal runs')
rows=[];seen=set()
for x,y in zip(a,b):
    for key in ('index','img_path','caption','height','width','gt_mask'):
        if x[key]!=y[key]: raise ValueError(f'Paired sample mismatch: {key}')
    if x['index'] in seen: raise ValueError('Duplicate sample index')
    seen.add(x['index'])
    gt=coco.decode(x['gt_mask']).astype(bool)
    values=[]
    for record in (x,y):
        pred=(coco.decode(record['pred_list'][-1]['mask']).astype(bool)
              if record['pred_list'] else np.zeros_like(gt))
        intersection=int(np.count_nonzero(gt&pred));union=int(np.count_nonzero(gt|pred))
        values.append((intersection,union,intersection/union if union else 1.))
    rows.append({'index':x['index'],'baseline':values[0],'method':values[1],
                 'baseline_meta':x['first_click_continuation'],
                 'method_meta':y['first_click_continuation']})
arrs={name:np.asarray([r[name] for r in rows],dtype=float) for name in ('baseline','method')}
out={'scope':'Last available mask after the continuation click budget; paired by image and expression.',
     'n':len(rows),'metrics':{}}
for name in ('baseline','method'):
    ar=arrs[name];metas=[r[name+'_meta'] for r in rows]
    out['metrics'][name]={'cIoU':float(ar[:,0].sum()/ar[:,1].sum()),'mean_IoU':float(ar[:,2].mean()),
        'hits_at_50':int((ar[:,2]>=.5).sum()),
        'mean_executed_clicks':float(np.mean([m['executed_clicks'] for m in metas])),
        'mean_policy_model_calls':float(np.mean([m['policy_model_calls'] for m in metas])),
        'mean_policy_segmentation_calls':float(np.mean([m['policy_segmentation_calls'] for m in metas])),
        'invalid_action_stops':sum(m['stop_reason']=='invalid_action' for m in metas)}
x,y=arrs['baseline'],arrs['method']
out['paired']={'improved_over_one_point':int(((y[:,2]-x[:,2])>.01).sum()),
    'degraded_over_one_point':int(((x[:,2]-y[:,2])>.01).sum()),
    'gained_hit':int(((x[:,2]<.5)&(y[:,2]>=.5)).sum()),
    'lost_hit':int(((x[:,2]>=.5)&(y[:,2]<.5)).sum())}
rng=np.random.default_rng(args.seed);d=[]
for _ in range(5000):
    ix=rng.integers(0,len(rows),len(rows))
    d.append(y[ix,0].sum()/y[ix,1].sum()-x[ix,0].sum()/x[ix,1].sum())
out['paired']['bootstrap_ciou_difference_95pct']=[float(v) for v in np.quantile(d,[.025,.975])]
args.output.write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
