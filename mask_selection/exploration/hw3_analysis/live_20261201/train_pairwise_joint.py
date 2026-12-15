#!/usr/bin/env python3
"""Train one linear preference ranker on two proposal strategies, grouped by image."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from train_pairwise import ev, mask_features, summarize

p = argparse.ArgumentParser()
p.add_argument('sampling', type=Path)
p.add_argument('masking', type=Path)
p.add_argument('annotation', type=Path)
p.add_argument('image_root', type=Path)
p.add_argument('output', type=Path)
p.add_argument('--seed', type=int, default=20261201)
p.add_argument('--train-count', type=int, default=150)
p.add_argument('--margin', type=float, default=.1)
args = p.parse_args()
if args.output.exists(): raise SystemExit('Refusing to overwrite output')
sources = {'sampling': json.loads(args.sampling.read_text()), 'masking': json.loads(args.masking.read_text())}
annotations = ev.expand_annotation(args.annotation)
for records in sources.values(): ev.evaluate(records, annotations, .5)
first, second = sources.values()
if len(first) != len(second): raise ValueError('Proposal datasets have unequal lengths')
for a,b in zip(first,second):
    if any(a[k] != b[k] for k in ('index','img_path','caption','height','width')):
        raise ValueError('Proposal datasets must have identical sample identities and ordering')
if args.train_count <= 0 or args.train_count >= len(first): raise ValueError('Invalid train count')
order = np.random.default_rng(args.seed).permutation(len(first))
train, val = set(order[:args.train_count]), set(order[args.train_count:])
examples = {name:[] for name in sources}
for i, refrec in enumerate(first):
    h,w = refrec['height'],refrec['width']
    image = np.asarray(Image.open(args.image_root / Path(refrec['img_path']).name).convert('RGB'))
    if image.shape[:2] != (h,w): raise ValueError('Image size mismatch')
    gt = ev.decode(annotations[refrec['index']]['gt'],h,w)
    for name,records in sources.items():
        rec = records[i]
        valid = [c for c in rec['pred_list'] if c['valid'] and c['duplicate_of'] is None]
        feats = [mask_features(c,image,rec['caption'][0]) for c in valid]
        metrics=[]
        for c in valid:
            a,b=ev.inter_union(gt,ev.decode(c['mask'],h,w))
            metrics.append((a,b,ev.ratio(a,b)))
        examples[name].append({'rec':rec,'valid':valid,'features':feats,'metrics':metrics,'empty':(0,int(gt.sum()),0.)})
x,y=[],[]
for i in sorted(train):
    for exs in examples.values():
        ex=exs[i]
        for a in range(len(ex['valid'])):
            for b in range(a+1,len(ex['valid'])):
                gap=ex['metrics'][a][2]-ex['metrics'][b][2]
                if abs(gap)<args.margin: continue
                delta=ex['features'][a]-ex['features'][b]
                label=int(gap>0)
                x.extend((delta,-delta));y.extend((label,1-label))
if not x: raise ValueError('No training pairs')
x=np.asarray(x);y=np.asarray(y)
scaler=StandardScaler().fit(x)
model=LogisticRegression(C=1.0,fit_intercept=False,max_iter=2000,random_state=args.seed)
model.fit(scaler.transform(x),y)
results={}
for name,exs in examples.items():
    rows=[]
    for i in sorted(val):
        ex=exs[i]; valid=ex['valid']; metrics=ex['metrics']
        by_id={c['candidate']:j for j,c in enumerate(valid)}
        greedy=by_id.get(0)
        self_idx=by_id.get(ev.select_by_self_score(ex['rec']['pred_list']))
        if valid:
            scores=model.decision_function(scaler.transform(np.asarray(ex['features'])))
            rank=max(range(len(valid)),key=lambda j:(scores[j],-valid[j]['candidate']))
        else: rank=None
        rows.append({'index':ex['rec']['index'],
                     'greedy':metrics[greedy] if greedy is not None else ex['empty'],
                     'self_score':metrics[self_idx] if self_idx is not None else ex['empty'],
                     'pairwise':metrics[rank] if rank is not None else ex['empty'],
                     'pairwise_choice':valid[rank]['candidate'] if rank is not None else None})
    results[name]={'metrics':summarize(rows),'validation_rows':rows}
summary={'scope':'First-mask only; two strategies; image-disjoint development train/validation; no heldout used.',
         'seed':args.seed,'train_images':len(train),'validation_images':len(val),
         'train_pair_examples_including_reverse':len(y),'margin':args.margin,
         'method':'pairwise linear logistic ranking on two proposal strategies; StandardScaler; fixed C=1',
         'validation':results,'model':{'mean':scaler.mean_.tolist(),'scale':scaler.scale_.tolist(),
                                      'coef':model.coef_[0].tolist(),'intercept':float(model.intercept_[0])}}
args.output.write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps({k:v for k,v in summary.items() if k not in ('model','validation')},indent=2))
for name,v in results.items(): print(name,json.dumps(v['metrics']))
