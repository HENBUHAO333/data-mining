#!/usr/bin/env python3
"""Score complete paired inference output against annotations offline.

See PROTOCOL.md for input schema. Ground truth is loaded here only, never by
the online action selector. Development chooses the threshold; final requires
the saved development threshold and a matching model configuration hash.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from pycocotools import mask as coco
from analysis import choose, choose_threshold, metrics, paired_bootstrap


def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def decode(encoded, h, w):
    if encoded is None:
        return np.zeros((h,w),dtype=bool)
    obj=dict(encoded)
    if isinstance(obj.get('counts'),str): obj['counts']=obj['counts'].encode()
    array=coco.decode(obj).astype(bool)
    if array.shape != (h,w): raise ValueError('Mask dimensions do not match annotation')
    return array


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--split',choices=['development','final_candidate'],required=True)
    p.add_argument('--predictions',type=Path,required=True)
    p.add_argument('--threshold',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    folder=Path(__file__).resolve().parent/'samples'
    ann_path=folder/f'refcoco+_restart_{args.split}.json'
    annotation=json.loads(ann_path.read_text())['data']
    payload=json.loads(args.predictions.read_text())
    if payload.get('annotation_sha256') != sha(ann_path): raise ValueError('Wrong annotation hash')
    config_hash=payload.get('config_sha256')
    if not isinstance(config_hash,str) or len(config_hash)!=64: raise ValueError('Missing configuration fingerprint')
    records=payload['records']
    if len(records)!=len(annotation): raise ValueError('Incomplete output: do not drop failures')
    by_id={r['image_id']:r for r in records}
    if len(by_id)!=len(records): raise ValueError('Duplicate image IDs')
    rows=[]
    for rec in annotation:
        image_id=rec['image_name']; r=by_id.pop(image_id)
        h,w=rec['height'],rec['width']
        gt=decode(rec['gt_ann']['segmentation'],h,w)
        pairs={}
        for key in ('first','refine','restart'):
            pred=decode(r['masks'][key],h,w)
            pairs[key]=[int(np.count_nonzero(pred & gt)),int(np.count_nonzero(pred | gt))]
        rows.append({'image_id':image_id,**pairs,'self_score':r['self_score'],
                     'valid':r['valid']})
    if by_id: raise ValueError('Unexpected sample IDs')
    if args.output.exists(): raise SystemExit('Refusing to overwrite output')
    if args.split=='development':
        if args.threshold.exists(): raise SystemExit('Refusing to overwrite frozen threshold')
        threshold=choose_threshold(rows)
        args.threshold.write_text(json.dumps({'threshold':threshold,'config_sha256':config_hash,
            'development_annotation_sha256':sha(ann_path),'predictions_sha256':sha(args.predictions),
            'candidates':[0,20,40,60,80,100], 'tie_break':'fewer restarts, then smaller threshold'},indent=2)+'\n')
    else:
        frozen=json.loads(args.threshold.read_text())
        if frozen['config_sha256'] != config_hash: raise ValueError('Configuration changed after threshold selection')
        if frozen['development_annotation_sha256'] != sha(folder/'refcoco+_restart_development.json'):
            raise ValueError('Threshold was not derived from the frozen development split')
        threshold=frozen['threshold']
    summary={'split':args.split,'n':len(rows),'threshold':threshold,'config_sha256':config_hash,
             'annotation_sha256':sha(ann_path),'predictions_sha256':sha(args.predictions),
             'initial_invalid_count':sum(not r.get('initial_valid',False) for r in records),
             'methods':{},'paired_ciou_vs_refine':{},'rows':rows}
    for name in ('refine','restart','rule','oracle'):
        summary['methods'][name]=metrics(rows,name,threshold)
        if name!='refine': summary['paired_ciou_vs_refine'][name]=paired_bootstrap(rows,name,threshold)
    # Counterfactual online call counts exclude paired diagnostic replay and
    # unchosen tool calls. The rule must generate the refinement response to
    # read its score; if it restarts it must generate a second response.
    by_id={r['image_id']:r for r in records}
    for method in ('refine','restart','rule'):
        model_calls=seg_calls=0
        for row in rows:
            record=by_id[row['image_id']]
            model_calls+=1
            if not record['initial_valid']: continue
            seg_calls+=1
            branch=choose(row['self_score'],threshold) if method=='rule' else method
            model_calls += 2 if method=='rule' and branch=='restart' else 1
            seg_calls += int(row['valid'][branch])
        summary['methods'][method]['mean_online_model_calls']=model_calls/len(rows)
        summary['methods'][method]['mean_online_segmentation_calls']=seg_calls/len(rows)
    summary['cost_note']='Online call counts are counterfactual reconstructions; actual paired diagnostic calls and wall time are stored in predictions. Rule first generates a refinement response to obtain its score, then generates again if restarting.'
    args.output.write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k!='rows'},indent=2))


if __name__=='__main__': main()
