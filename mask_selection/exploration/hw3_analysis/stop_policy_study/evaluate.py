#!/usr/bin/env python3
"""Compare one-vs-two click stopping from saved trajectories, CPU only."""
import csv
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np
from pycocotools import mask as coco

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
DEV=ROOT/'hw3_analysis/restart_study/dev40_predictions.json'
DEV_ANN=ROOT/'hw3_analysis/restart_study/samples/refcoco+_restart_development.json'
DEV_CAND=ROOT/'hw3_analysis/live_20261201/dev200_sample_candidates.json'
EVAL=ROOT/'hw3_analysis/live_20261201/heldout300_continue_greedy.json'
EVAL_CAND=ROOT/'hw3_analysis/live_20261201/heldout300_sample_candidates.json'
EVAL_ANN=ROOT/'runpod_preparation/final_project_20261130/splits_ready/refcoco+_heldout.json'
OUTPUT=HERE/'results'
THRESHOLDS=(0,20,40,60,70,80,85,90,95,100,101)
SCORE=re.compile(r'Current IOU:\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+))')


def filehash(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def decode(value, height, width):
    if value is None:return np.zeros((height,width),dtype=bool)
    rle=dict(value)
    if isinstance(rle['counts'],str):rle['counts']=rle['counts'].encode('ascii')
    mask=coco.decode(rle).astype(bool)
    if mask.shape!=(height,width):raise ValueError('Unexpected mask dimensions')
    return mask


def parse_score(raw):
    if not isinstance(raw,str):return None
    matches=SCORE.findall(raw)
    if len(matches)!=1:return None
    value=float(matches[0])
    return value if math.isfinite(value) and 0<=value<=100 else None


def intersection_union(pred,gt):
    return [int(np.count_nonzero(pred & gt)),int(np.count_nonzero(pred | gt))]


def iou(pair):return pair[0]/pair[1] if pair[1] else 1.0


def build_row(image_id, gt_rle, first_rle, second_rle, height, width, raw, valid):
    gt=decode(gt_rle,height,width)
    return {'image_id':image_id,'first':intersection_union(decode(first_rle,height,width),gt),
            'second':intersection_union(decode(second_rle,height,width),gt),
            'score':parse_score(raw),'second_action_valid':bool(valid)}


def load_development():
    data=json.loads(DEV.read_text())
    if data['annotation_sha256']!=filehash(DEV_ANN):raise ValueError('Development annotation hash mismatch')
    records=data['records']; anns=json.loads(DEV_ANN.read_text())['data']; cand=json.loads(DEV_CAND.read_text())
    if len(records)!=40 or len(anns)!=40:raise ValueError('Expected 40 development records')
    rows=[]
    for i,(r,a) in enumerate(zip(records,anns)):
        c=cand[i]['pred_list'][0]
        if r['image_id']!=a['image_name'] or cand[i]['index']!=i:raise ValueError('Development identity mismatch')
        if not r['initial_valid']:raise ValueError('Unexpected invalid first action; no sample should be dropped')
        if r['masks']['first']!=c['mask'] or r['first_action']['coords']!=c['clicks']['coords']:
            raise ValueError('Development first mask/click drift')
        raw=r['branches']['refine']['raw']
        if raw!=c['self_score_output'] or parse_score(raw)!=r['self_score']:
            raise ValueError('Development score is not aligned to first mask')
        rows.append(build_row(r['image_id'],a['gt_ann']['segmentation'],r['masks']['first'],
                              r['masks']['refine'],a['height'],a['width'],raw,r['valid']['refine']))
    return rows


def load_exploratory():
    records=json.loads(EVAL.read_text()); candidates=json.loads(EVAL_CAND.read_text()); anns=json.loads(EVAL_ANN.read_text())['data']
    if not (len(records)==len(candidates)==len(anns)==300):raise ValueError('Expected 300 complete paired records')
    rows=[]
    for i,(r,c,a) in enumerate(zip(records,candidates,anns)):
        image_id=a['image_name']; name=f'COCO_train2014_{image_id:012d}.jpg'
        if r['index']!=i or c['index']!=i or Path(r['img_path']).name!=name or Path(c['img_path']).name!=name:
            raise ValueError('Exploratory identity mismatch')
        if (r['height'],r['width'],r['caption'])!=(a['height'],a['width'],a['gt_ann']['caption']):
            raise ValueError('Caption/dimensions mismatch')
        if len(r['pred_list'])!=7:raise ValueError('Incomplete trajectory; do not silently skip')
        first,second=r['pred_list'][:2]; greedy=c['pred_list'][0]
        if first['mask']!=greedy['mask'] or first['clicks']!=greedy['clicks']:
            raise ValueError('Greedy candidate does not match replay')
        if second['outputs']!=greedy['self_score_output']:
            raise ValueError('Second output is not the saved first-mask observation')
        if r['gt_mask']!=a['gt_ann']['segmentation']:raise ValueError('GT identity mismatch')
        rows.append(build_row(image_id,a['gt_ann']['segmentation'],first['mask'],second['mask'],
                              a['height'],a['width'],second['outputs'],True))
    return rows


def selected_first(row,method,threshold):
    if method=='first':return True
    if method=='second':return False
    if method=='oracle':return iou(row['first'])>iou(row['second'])
    if method=='rule':return row['score'] is not None and row['score']>=threshold
    raise ValueError(method)


def evaluate(rows,method,threshold):
    choices=[selected_first(r,method,threshold) for r in rows]
    pairs=[r['first'] if first else r['second'] for r,first in zip(rows,choices)]
    total_u=sum(p[1] for p in pairs)
    if not total_u:raise ValueError('Zero total union')
    per=[iou(p) for p in pairs]; delta=[v-iou(r['second']) for r,v in zip(rows,per)]
    result={'n':len(rows),'ciou':sum(p[0] for p in pairs)/total_u,'mean_iou':float(np.mean(per)),
            'hit_count':sum(v>=.5 for v in per),'selected_first':sum(choices),
            'gained_hit_vs_second':sum(iou(r['second'])<.5 and v>=.5 for r,v in zip(rows,per)),
            'lost_hit_vs_second':sum(iou(r['second'])>=.5 and v<.5 for r,v in zip(rows,per)),
            'gain_over_005':sum(x>.05 for x in delta),'loss_over_005':sum(x<-.05 for x in delta)}
    if method=='first':result.update(mean_model_calls=1.0,mean_segmentation_calls=1.0)
    elif method in ('second','rule'):
        result.update(mean_model_calls=2.0,
                      mean_segmentation_calls=1+sum(not first and r['second_action_valid'] for r,first in zip(rows,choices))/len(rows))
    else:result.update(mean_model_calls=None,mean_segmentation_calls=None)
    return result


def bootstrap(rows,method,threshold,seed=20261205,n_boot=5000):
    rng=np.random.default_rng(seed);n=len(rows)
    base=np.asarray([r['second'] for r in rows],dtype=np.float64)
    proposed=np.asarray([r['first'] if selected_first(r,method,threshold) else r['second'] for r in rows],dtype=np.float64)
    idx=rng.integers(0,n,size=(n_boot,n))
    b=base[idx];p=proposed[idx]
    diffs=p[:,:,0].sum(axis=1)/p[:,:,1].sum(axis=1)-b[:,:,0].sum(axis=1)/b[:,:,1].sum(axis=1)
    return [float(x) for x in np.quantile(diffs,[.025,.975])]


def main():
    if OUTPUT.exists():raise SystemExit(f'Refusing to overwrite {OUTPUT}')
    dev=load_development();test=load_exploratory()
    dev_ids={r['image_id'] for r in dev}; test_ids={r['image_id'] for r in test}
    if len(dev_ids)!=40 or len(test_ids)!=300 or dev_ids & test_ids:raise ValueError('Image splits not unique/disjoint')
    grid=[{'threshold':t,**evaluate(dev,'rule',t)} for t in THRESHOLDS]
    # Ties favour fewer second segmentation calls, then the larger threshold.
    best=max(grid,key=lambda r:(r['ciou'],-r['mean_segmentation_calls'],r['threshold']))
    threshold=best['threshold']
    report={'scope':'Retrospective offline simulation; both sets previously inspected, not independent validation.',
            'source_sha256':{str(p.relative_to(ROOT)):filehash(p) for p in [DEV,DEV_ANN,DEV_CAND,EVAL,EVAL_CAND,EVAL_ANN,HERE/'PROTOCOL.md',Path(__file__)]},
            'threshold_candidates':list(THRESHOLDS),'selected_threshold':threshold,
            'threshold_selection':'max development cIoU; ties fewer segmentation calls, then higher threshold',
            'score_alignment_checks':{'development_first_mask_and_score_raw_matches':40,
                                      'exploratory_first_mask_click_and_score_raw_matches':300},
            'development_grid':grid,'splits':{}}
    for label,rows in [('development',dev),('exploratory_300',test)]:
        methods={k:evaluate(rows,k,threshold) for k in ('first','second','rule','oracle')}
        report['splits'][label]={'n':len(rows),'missing_or_invalid_score':sum(r['score'] is None for r in rows),
             'invalid_second_action':sum(not r['second_action_valid'] for r in rows),'methods':methods,
             'ciou_rule_minus_second':methods['rule']['ciou']-methods['second']['ciou'],
             'ciou_rule_minus_second_bootstrap_95pct':bootstrap(rows,'rule',threshold)}
    OUTPUT.mkdir()
    (OUTPUT/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    for label,rows in [('development',dev),('exploratory_300',test)]:
        with (OUTPUT/f'{label}_rows.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=['image_id','score','first_iou','second_iou','rule_action','first_intersection','first_union','second_intersection','second_union'])
            writer.writeheader()
            for r in rows:writer.writerow({'image_id':r['image_id'],'score':r['score'],'first_iou':iou(r['first']),'second_iou':iou(r['second']),'rule_action':'stop' if selected_first(r,'rule',threshold) else 'refine','first_intersection':r['first'][0],'first_union':r['first'][1],'second_intersection':r['second'][0],'second_union':r['second'][1]})
    print(json.dumps({k:v for k,v in report.items() if k not in ('source_sha256','development_grid')},indent=2))


if __name__=='__main__':main()
