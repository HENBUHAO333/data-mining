#!/usr/bin/env python3
"""Offline score frozen pairwise predictions with GT, after inference is complete."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('candidate_eval', ROOT / 'hw3_submission/scripts/eval_first_click_candidates.py')
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)
p = argparse.ArgumentParser()
for name in ('candidates', 'predictions', 'annotation', 'output'):
    p.add_argument(name, type=Path)
p.add_argument('--indices', type=Path)
p.add_argument('--seed', type=int, default=20261201)
args = p.parse_args()
if args.output.exists(): raise SystemExit('Refusing to overwrite output')
raw = args.candidates.read_bytes()
records = json.loads(raw)
payload = json.loads(args.predictions.read_text())
if payload['candidates_sha256'] != hashlib.sha256(raw).hexdigest():
    raise ValueError('Predictions and candidate file do not match')
chosen = payload['predictions']
if len(chosen) != len(records): raise ValueError('Prediction count mismatch')
annotations = ev.expand_annotation(args.annotation)
ev.evaluate(records, annotations, .5)
allowed = None
if args.indices:
    allowed = set(json.loads(args.indices.read_text()))
rows = []
for rec, pred in zip(records, chosen):
    if any(pred[k] != rec[k] for k in ('index','img_path','caption','height','width')):
        raise ValueError('Prediction sample identity mismatch')
    if allowed is not None and rec['index'] not in allowed:
        continue
    h,w = rec['height'],rec['width']
    gt = ev.decode(annotations[rec['index']]['gt'], h, w)
    cands = rec['pred_list']
    pick = pred['selected_candidate']
    if pick is not None and (not isinstance(pick,int) or pick < 0 or pick >= len(cands)
                             or not cands[pick]['valid'] or cands[pick]['mask'] != pred['selected_mask']):
        raise ValueError('Selected candidate is invalid or mask does not match')
    if pick is None and pred['selected_mask'] is not None:
        raise ValueError('Unexpected mask for empty selection')
    ids = {'greedy': 0 if cands[0]['valid'] else None,
           'self_score': ev.select_by_self_score(cands), 'pairwise': pick}
    click = cands[0]['clicks']
    if click is None:
        group = 'invalid_first_click'
    else:
        y,x = click['coords']
        group = 'first_click_in_target' if 0 <= y < h and 0 <= x < w and gt[y,x] else 'first_click_outside_target'
    row = {'index':rec['index'], 'first_click_group':group,
           'pairwise_choice':pick, 'self_score_choice':ids['self_score']}
    for name, i in ids.items():
        mask = ev.decode(cands[i]['mask'] if i is not None else None,h,w)
        a,b = ev.inter_union(gt,mask)
        row[name] = (a,b,ev.ratio(a,b))
    rows.append(row)
if not rows or (allowed is not None and {r['index'] for r in rows} != allowed):
    raise ValueError('Empty or incomplete index selection')
summary = {'scope':'First-mask only. Pairwise predictions made without annotation; GT used only for offline scoring.',
           'n':len(rows), 'metrics':{},
           'pairwise_kept_greedy':sum(r['pairwise_choice']==0 for r in rows),
           'self_score_kept_greedy':sum(r['self_score_choice']==0 for r in rows),
           'first_click_groups':{}}
arrays = {}
for name in ('greedy','self_score','pairwise'):
    arr=np.asarray([r[name] for r in rows],dtype=float);arrays[name]=arr
    summary['metrics'][name]={'cIoU':float(arr[:,0].sum()/arr[:,1].sum()),
                              'mean_IoU':float(arr[:,2].mean()),'hits_at_50':int((arr[:,2]>=.5).sum())}
for group in sorted({r['first_click_group'] for r in rows}):
    items = [r for r in rows if r['first_click_group'] == group]
    group_metrics = {'n':len(items)}
    for name in ('greedy','self_score','pairwise'):
        arr=np.asarray([r[name] for r in items],dtype=float)
        group_metrics[name]={'mean_IoU':float(arr[:,2].mean()),'hits_at_50':int((arr[:,2]>=.5).sum())}
    base=np.asarray([r['greedy'] for r in items],dtype=float)
    for name in ('self_score','pairwise'):
        arr=np.asarray([r[name] for r in items],dtype=float)
        group_metrics[name]['gained_hit_vs_greedy']=int(((base[:,2]<.5)&(arr[:,2]>=.5)).sum())
        group_metrics[name]['lost_hit_vs_greedy']=int(((base[:,2]>=.5)&(arr[:,2]<.5)).sum())
    summary['first_click_groups'][group]=group_metrics
for baseline in ('greedy','self_score'):
    a,b=arrays[baseline],arrays['pairwise']
    summary[f'pairwise_vs_{baseline}']={'improved_over_one_point':int(((b[:,2]-a[:,2])>.01).sum()),
                                        'degraded_over_one_point':int(((a[:,2]-b[:,2])>.01).sum()),
                                        'gained_hit':int(((a[:,2]<.5)&(b[:,2]>=.5)).sum()),
                                        'lost_hit':int(((a[:,2]>=.5)&(b[:,2]<.5)).sum())}
    rng=np.random.default_rng(args.seed)
    delta=[]
    for _ in range(5000):
        ix=rng.integers(0,len(rows),len(rows))
        delta.append(b[ix,0].sum()/b[ix,1].sum()-a[ix,0].sum()/a[ix,1].sum())
    summary[f'pairwise_vs_{baseline}']['paired_bootstrap_cIoU_diff_95pct']=[float(x) for x in np.quantile(delta,[.025,.975])]
args.output.write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2))
