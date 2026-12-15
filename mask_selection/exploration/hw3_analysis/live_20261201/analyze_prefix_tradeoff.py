#!/usr/bin/env python3
"""Offline prefix analysis of first-click proposals and actual recorded calls.

Only for development/tuning. Values at smaller K are prefixes of K=8 runs,
not independent timed reruns. GT is used solely for offline scoring.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image
from train_pairwise import ev, mask_features

p=argparse.ArgumentParser()
p.add_argument('candidates',type=Path)
p.add_argument('annotation',type=Path)
p.add_argument('ranker',type=Path)
p.add_argument('image_root',type=Path)
p.add_argument('output',type=Path)
p.add_argument('--indices',type=Path,help='Optional JSON list of sample indices to score')
args=p.parse_args()
if args.output.exists(): raise SystemExit('Refusing to overwrite output')
records=json.loads(args.candidates.read_text())
annotations=ev.expand_annotation(args.annotation)
ev.evaluate(records,annotations,.5)
if args.indices:
    allowed=set(json.loads(args.indices.read_text()))
    records=[r for r in records if r['index'] in allowed]
    if not records or {r['index'] for r in records}!=allowed:
        raise ValueError('Empty or incomplete index selection')
ranker=json.loads(args.ranker.read_text())
mean=np.asarray(ranker['mean']);scale=np.asarray(ranker['scale']);coef=np.asarray(ranker['coef'])
if ranker['feature_version']!=1 or mean.shape!=coef.shape or np.any(scale<=0):
    raise ValueError('Invalid frozen ranker')
max_k=max(len(r['pred_list']) for r in records)
all_rows={k:[] for k in range(1,max_k+1)}
for rec in records:
    h,w=rec['height'],rec['width']
    image=np.asarray(Image.open(args.image_root/Path(rec['img_path']).name).convert('RGB'))
    if image.shape[:2]!=(h,w): raise ValueError('Image shape mismatch')
    gt=ev.decode(annotations[rec['index']]['gt'],h,w)
    c=rec['pred_list']
    metrics=[];rank_values=[]
    for item in c:
        if item['valid']:
            mask=ev.decode(item['mask'],h,w)
            a,b=ev.inter_union(gt,mask)
            metrics.append((a,b,ev.ratio(a,b)))
            rank_values.append(float(((mask_features(item,image,rec['caption'][0])-mean)/scale)@coef))
        else:
            metrics.append((0,int(gt.sum()),0.))
            rank_values.append(None)
    click=c[0]['clicks']
    if click is None: group='invalid'
    else:
        y,x=click['coords']
        group='inside' if 0<=y<h and 0<=x<w and gt[y,x] else 'outside'
    for k in range(1,max_k+1):
        prefix=c[:k]
        self_id=ev.select_by_self_score(prefix)
        distinct=[j for j,item in enumerate(prefix) if item['valid'] and item['duplicate_of'] is None]
        rank_id=max(distinct,key=lambda j:(rank_values[j],-j)) if distinct else None
        empty=(0,int(gt.sum()),0.)
        calls=k+sum(item['valid'] and item['duplicate_of'] is None and item['self_score_output'] is not None for item in prefix)
        segcalls=sum(item['valid'] and item['duplicate_of'] is None for item in prefix)
        all_rows[k].append({'group':group,'greedy':metrics[0] if c[0]['valid'] else empty,
                            'self_score':metrics[self_id] if self_id is not None else empty,
                            'pairwise':metrics[rank_id] if rank_id is not None else empty,
                            'calls':calls,'seg_calls':segcalls})
summary={'scope':'First-mask analysis of the supplied dataset. Smaller K values reuse K=8 trajectory prefixes, not independent timed runs.',
         'samples':len(records),'by_k':{}}
for k,rows in all_rows.items():
    out={'mean_model_calls':float(np.mean([r['calls'] for r in rows])),
         'mean_segmentation_calls':float(np.mean([r['seg_calls'] for r in rows]))}
    for method in ('greedy','self_score','pairwise'):
        arr=np.asarray([r[method] for r in rows],dtype=float)
        out[method]={'ciou':float(arr[:,0].sum()/arr[:,1].sum()),'mean_iou':float(arr[:,2].mean()),
                     'hits_at_50':int((arr[:,2]>=.5).sum())}
    summary['by_k'][str(k)]=out
args.output.write_text(json.dumps(summary,indent=2)+'\n')
print('Wrote prefix tradeoff for',len(records),'examples.')
