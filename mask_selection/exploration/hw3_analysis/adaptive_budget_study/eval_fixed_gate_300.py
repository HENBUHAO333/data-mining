#!/usr/bin/env python3
"""Evaluate a fixed gate on previously inspected 300-image candidate records."""
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import sys

import numpy as np
from scipy.stats import spearmanr

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(HERE))
from train_binary_gate import FEATURE_NAMES, extract_features, make_first_observation
from audit import ev
from evaltools.prm_k1_runtime import parse_qwen_click

DATA=ROOT/'hw3_analysis/live_20261201/heldout300_sample_candidates.json'
ANN=ROOT/'runpod_preparation/final_project_20261130/splits_ready/refcoco+_heldout.json'
TRAIN=ROOT/'hw3_analysis/live_20261201/dev200_sample_candidates.json'
MODEL=HERE/'binary_gate_results/model.json'
TRAIN_SUMMARY=HERE/'binary_gate_results/summary.json'
TRAIN_PREDS=HERE/'binary_gate_results/predictions.csv'
LEGACY=ROOT/'hw3_analysis/live_20261201/heldout300_sample_tradeoff.json'
OUT=HERE/'heldout300_exploratory_results'


def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def ciou(i,u):
    den=float(np.sum(u))
    return float(np.sum(i)/den) if den else 1.0


def summarize(i,u,model_calls,seg_calls,expand_count=None):
    iou=np.divide(i,u,out=np.ones(len(i),dtype=float),where=u!=0)
    result={'n_images':len(i),'ciou':ciou(i,u),'mean_iou':float(iou.mean()),
            'hits_at_iou_05':int((iou>=.5).sum()),'mean_model_calls':float(model_calls.mean()),
            'mean_segmentation_calls':float(seg_calls.mean())}
    if expand_count is not None: result['expand_count']=int(expand_count)
    return result


def pair_interval(i_a,u_a,i_b,u_b,seed=20261209,draws=5000):
    rng=np.random.default_rng(seed);n=len(i_a);out=np.empty(draws)
    for j in range(draws):
        idx=rng.integers(0,n,n)
        out[j]=ciou(i_a[idx],u_a[idx])-ciou(i_b[idx],u_b[idx])
    return [float(x) for x in np.quantile(out,[.025,.975])]


def select_cost_matched_random(gate,eligible,i1,u1,i8,u8,c1,c8,s1,s8,seed=20261209,draws=10000):
    rng=np.random.default_rng(seed);n=len(gate);m=int(gate.sum());pool=np.flatnonzero(eligible)
    target=int(np.where(gate,c8,c1).sum());vals=[];costs=[];segments=[]
    for _ in range(draws):
        sel=np.zeros(n,dtype=bool);sel[rng.choice(pool,m,replace=False)]=True
        calls=int(np.where(sel,c8,c1).sum())
        if abs(calls-target)<=12:
            vals.append(ciou(np.where(sel,i8,i1),np.where(sel,u8,u1)))
            costs.append(calls/n);segments.append(float(np.where(sel,s8,s1).mean()))
    out={'draws':draws,'accepted':len(vals),'available':len(vals)>=100,'matched_expand_count':m,
         'target_total_model_calls':target,'max_absolute_difference_calls':12}
    if out['available']:
        out.update({'mean_ciou':float(np.mean(vals)),
                    'ciou_2_5_and_97_5_percentiles':[float(x) for x in np.quantile(vals,[.025,.975])],
                    'mean_model_calls':float(np.mean(costs)),'mean_segmentation_calls':float(np.mean(segments))})
    return out


def fixed_predict(model,x):
    return float(((x-np.asarray(model['scaler_mean']))/np.asarray(model['scaler_scale'])) @ np.asarray(model['coef']) + model['intercept'])


def main():
    if OUT.exists(): raise SystemExit('Refusing to overwrite exploratory evaluation')
    model=json.loads(MODEL.read_text());old=json.loads(TRAIN_SUMMARY.read_text())
    if model['feature_names']!=FEATURE_NAMES or model['threshold']!=old['threshold']:
        raise ValueError('Feature or threshold mismatch')
    if model['candidate_input_sha256']!=sha(TRAIN): raise ValueError('Training candidates hash mismatch')
    if any(sha(ROOT/path)!=digest for path,digest in old['source_sha256'].items()):
        raise ValueError('Training provenance does not match saved source hashes')
    if len(model['coef'])!=len(FEATURE_NAMES) or len(model['scaler_mean'])!=len(FEATURE_NAMES) or any(x<=0 for x in model['scaler_scale']):
        raise ValueError('Invalid model dimensions or scaling')
    train=json.loads(TRAIN.read_text())
    with TRAIN_PREDS.open(newline='') as f:preds=list(csv.DictReader(f))
    if len(train)!=200 or len(preds)!=200: raise ValueError('Training replay incomplete')
    train_ids=set()
    for rec,p in zip(train,preds):
        iid=int(re.search(r'(\d+)$',Path(rec['img_path']).stem).group(1));train_ids.add(iid)
        if iid!=int(p['image_id']):raise ValueError('Training replay ID mismatch')
        score=fixed_predict(model,extract_features(make_first_observation(rec)))
        if abs(score-float(p['predicted_gain']))>1e-12 or (score>model['threshold'])!=(p['expand']=='True'):
            raise ValueError('Frozen model replay mismatch')
    records=json.loads(DATA.read_text());annotations=ev.expand_annotation(ANN)
    if len(records)!=300 or len(annotations)!=300: raise ValueError('Expected exactly 300 records')

    # Phase A: calculate and freeze all decisions without reading GT or alternative candidates.
    decisions=[];seen=set()
    for idx,rec in enumerate(records):
        if rec['index']!=idx: raise ValueError('Unexpected sample order')
        ref=annotations[idx];iid=int(re.search(r'(\d+)$',Path(rec['img_path']).stem).group(1))
        if iid in seen or iid in train_ids: raise ValueError('Duplicate image or development overlap')
        seen.add(iid)
        if iid!=ref['image_name'] or rec['caption'][0]!=ref['caption'] or (rec['height'],rec['width'])!=(ref['height'],ref['width']):
            raise ValueError('Record and annotation identity mismatch')
        first=rec['pred_list'][0]
        if first['candidate']!=0: raise ValueError('First candidate not greedy')
        if first['valid']:
            x=extract_features(make_first_observation(rec));score=fixed_predict(model,x)
            gate=score>model['threshold'];area=x[FEATURE_NAMES.index('mask_area_fraction')]<old['area_rule_training_threshold']
        else: score=None;gate=False;area=False
        decisions.append({'index':idx,'image_id':iid,'first_valid':bool(first['valid']),
                          'predicted_gain':score,'expand':bool(gate),'area_rule_expand':bool(area)})

    # Phase B: compute labels, quality and costs offline only after decisions are fixed.
    rows=[];invalid=0;duplicates=0;score_missing=0;first_invalid=0
    for rec,ref,d in zip(records,annotations,decisions):
        h,w=rec['height'],rec['width'];gt=ev.decode(ref['gt'],h,w);cands=rec['pred_list']
        if gt.shape!=(h,w) or len(cands)!=8 or [c['candidate'] for c in cands]!=list(range(8)):
            raise ValueError('Bad image dimensions or candidate order')
        metrics=[];distinct=0;counts={}
        if not cands[0]['valid']: first_invalid+=1
        for j,c in enumerate(cands):
            action=parse_qwen_click(c['outputs'],h,w)
            if action!=c['clicks'] or (action is not None)!=c['valid']:
                raise ValueError('Saved action does not match parser')
            if not c['valid']:
                invalid+=1;metrics.append((0,int(gt.sum())))
            else:
                m=ev.decode(c['mask'],h,w)
                if m.shape!=(h,w):raise ValueError('Predicted-mask dimensions mismatch')
                metrics.append(ev.inter_union(m,gt))
                prev=c['duplicate_of']
                if prev is None:
                    distinct+=1
                    if c.get('self_score_output') is None or c['seconds']['score']<=0:score_missing+=1
                else:
                    duplicates+=1
                    if not isinstance(prev,int) or not 0<=prev<j:raise ValueError('Invalid duplicate pointer')
                    oldc=cands[prev]
                    if c['clicks']!=oldc['clicks'] or c.get('self_score')!=oldc.get('self_score') or not np.array_equal(m,ev.decode(oldc['mask'],h,w)):
                        raise ValueError('Duplicate does not reproduce prior candidate')
            if j+1 in (1,2,8):
                k=j+1;choice=0 if k==1 and cands[0]['valid'] else (None if k==1 else ev.select_by_self_score(cands[:k]))
                i,u=(0,int(gt.sum())) if choice is None else metrics[choice]
                counts[k]={'i':i,'u':u,'choice':choice,
                           'models':1 if k==1 else k+distinct,
                           'segments':int(cands[0]['valid']) if k==1 else distinct}
        saved=rec['first_click_candidates']
        if saved['requested']!=8 or saved['model_calls']!=8+distinct or saved['segmentation_calls']!=distinct or saved['valid']!=sum(c['valid'] for c in cands):
            raise ValueError('Saved full-run call counts disagree')
        a,b,z=counts[1],counts[2],counts[8]
        iou1=ev.ratio(a['i'],a['u']);iou8=ev.ratio(z['i'],z['u'])
        rows.append({**d, 'i1':a['i'],'u1':a['u'],'i2':b['i'],'u2':b['u'],'i8':z['i'],'u8':z['u'],
                     'model1':a['models'],'model2':b['models'],'model8':z['models'],
                     'seg1':a['segments'],'seg2':b['segments'],'seg8':z['segments'],
                     'choice2':b['choice'],'choice8':z['choice'],'iou1':iou1,'iou8':iou8,'offline_gain':iou8-iou1})
    if score_missing:raise ValueError('Score call ambiguous; do not infer prefix costs')
    def arr(key,dtype=None):return np.asarray([r[key] for r in rows],dtype=dtype)
    i1,u1,i2,u2,i8,u8=(arr(k) for k in ('i1','u1','i2','u2','i8','u8'))
    c1,c2,c8,s1,s2,s8=(arr(k) for k in ('model1','model2','model8','seg1','seg2','seg8'))
    eligible=arr('first_valid',bool);gate=arr('expand',bool);area=arr('area_rule_expand',bool)
    chosen_i,chosen_u=np.where(gate,i8,i1),np.where(gate,u8,u1)
    methods={'greedy_k1':summarize(i1,u1,c1,s1,0),
             'fixed_k2':summarize(i2,u2,c2,s2),
             'fixed_k8':summarize(i8,u8,c8,s8,300),
             'area_rule':summarize(np.where(area,i8,i1),np.where(area,u8,u1),np.where(area,c8,c1),np.where(area,s8,s1),area.sum()),
             'learned_gate':summarize(chosen_i,chosen_u,np.where(gate,c8,c1),np.where(gate,s8,s1),gate.sum())}
    legacy=json.loads(LEGACY.read_text())['by_k']
    for k in (1,2,8):
        current=methods[f'greedy_k1' if k==1 else f'fixed_k{k}']
        if not math.isclose(current['ciou'],legacy[str(k)]['self_score']['ciou'],abs_tol=1e-12):
            raise ValueError(f'Legacy K={k} quality does not match')
        if k>1 and (not math.isclose(current['mean_model_calls'],legacy[str(k)]['mean_model_calls'],abs_tol=1e-12) or not math.isclose(current['mean_segmentation_calls'],legacy[str(k)]['mean_segmentation_calls'],abs_tol=1e-12)):
            raise ValueError(f'Legacy K={k} call counts do not match')
    gain=arr('offline_gain');pred=np.asarray([r['predicted_gain'] if r['first_valid'] else np.nan for r in rows])
    corr=float(spearmanr(pred[eligible],gain[eligible]).statistic) if eligible.sum()>=2 else float('nan')
    summary={'scope':'Previously inspected 300-image validation subset; exploratory CPU replay, not an independent final test.',
             'n_images':len(rows),'n_invalid_first':first_invalid,'invalid_candidates':invalid,'duplicate_candidates':duplicates,
             'score_attempt_ambiguity':score_missing,'development_overlap_images':0,'frozen_model_training_replay_matches':len(train),
             'threshold':model['threshold'],'area_rule_threshold':old['area_rule_training_threshold'],
             'methods':methods,'random_gate_matched_to_learned':select_cost_matched_random(gate,eligible,i1,u1,i8,u8,c1,c8,s1,s8),
             'bootstrap_95_gate_minus_k1':pair_interval(chosen_i,chosen_u,i1,u1),
             'bootstrap_95_gate_minus_k8':pair_interval(chosen_i,chosen_u,i8,u8),
             'bootstrap_draws':5000,
             'score_quality':{'eligible_images':int(eligible.sum()),'mean_absolute_error':float(np.mean(np.abs(pred[eligible]-gain[eligible]))) if eligible.any() else None,
                              'spearman':corr if math.isfinite(corr) else None,
                              'k8_gain_gt_005_total':int((gain>.05).sum()),'k8_gain_gt_005_expanded':int(((gain>.05)&gate).sum()),
                              'k8_loss_gt_005_total':int((gain<-.05).sum()),'k8_loss_gt_005_expanded':int(((gain<-.05)&gate).sum())},
             'cost_note':'Counterfactual cached prefix call counts; no new model inference, token counts, gate CPU time, second-click costs, or end-to-end wall-time measurements.',
             'source_sha256':{str(p.relative_to(ROOT)):sha(p) for p in (DATA,ANN,TRAIN,MODEL,TRAIN_SUMMARY,TRAIN_PREDS,LEGACY,HERE/'train_binary_gate.py',HERE/'HELDOUT300_EXPLORATORY_PROTOCOL.md',Path(__file__))}}
    OUT.mkdir()
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    with (OUT/'predictions.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(decisions[0]));writer.writeheader();writer.writerows(decisions)
    with (OUT/'offline_evaluation.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
