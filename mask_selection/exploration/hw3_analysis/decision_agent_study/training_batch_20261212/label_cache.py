"""Offline-only joining of collected predictions to GT; features are copied unchanged."""
import argparse
import json
from pathlib import Path
import numpy as np
from common import FEATURE_VERSION,atomic_json,sha,read_cache

def decode(seg,h,w):
    from pycocotools import mask as coco
    if isinstance(seg,list): rle=coco.frPyObjects(seg,h,w)
    elif isinstance(seg,dict) and isinstance(seg['counts'],list): rle=coco.frPyObjects(seg,h,w)
    else: rle=seg
    m=coco.decode(rle)
    if m.ndim==3: m=np.any(m,axis=2)
    if m.shape!=(h,w): raise ValueError('GT shape mismatch')
    return m.astype(bool)

def build(data,collection,out):
    data,collection,out=map(Path,(data,collection,out))
    manifest=json.loads((data/'inference_manifest.json').read_text())
    labels=json.loads((data/'offline_labels.json').read_text())
    identity=json.loads((collection/'identity.json').read_text())
    if identity['manifest_sha256']!=sha(data/'inference_manifest.json'): raise ValueError('Manifest mismatch')
    if identity['uses_candidate_mask_features'] is not False: raise ValueError('Post-call features prohibited')
    arrays={k:[] for k in ['embedding','geometry','candidate','image_id','split','inter','union','gain']}
    records={}; record_hashes={}
    for s in manifest['samples']:
        iid=s['image_id']; path=collection/'records'/f'{iid}.json'; record=json.loads(path.read_text()); npz=path.with_suffix('.npz')
        if record['identity_sha256']!=sha(collection/'identity.json') or record['npz_sha256']!=sha(npz): raise ValueError('Record integrity failure')
        if record['split']!=s['split'] or record['image_id']!=iid: raise ValueError('Record metadata mismatch')
        with np.load(npz,allow_pickle=False) as f: d={k:f[k] for k in f.files}
        gt=decode(labels[str(iid)]['segmentation'],s['height'],s['width'])
        masks=d['masks'].astype(bool); inter=(masks & gt).sum((1,2)); union=(masks | gt).sum((1,2))
        iou=np.divide(inter,union,out=np.ones(len(inter)),where=union!=0)
        if d['candidate'][0]!=0: raise ValueError('Missing keep row')
        n=len(iou)
        for k in ['embedding','geometry','candidate']: arrays[k].append(d[k])
        arrays['image_id'].append(np.full(n,iid,dtype=np.int64)); arrays['split'].append(np.full(n,s['split'],dtype='<U5'))
        arrays['inter'].append(inter); arrays['union'].append(union); arrays['gain'].append((iou-iou[0]).astype(np.float32))
        records[str(iid)]=record; record_hashes[str(iid)]=sha(path)
    out.mkdir(parents=True,exist_ok=True); target=out/'dataset.npz'; tmp=target.with_suffix('.npz.part')
    with tmp.open('wb') as f: np.savez_compressed(f,**{k:np.concatenate(v) for k,v in arrays.items()})
    tmp.replace(target)
    atomic_json(out/'timing_records.json',records)
    atomic_json(out/'metadata.json',{'feature_version':FEATURE_VERSION,'uses_candidate_mask_features':False,
        'dataset_sha256':sha(target),'timing_sha256':sha(out/'timing_records.json'),
        'manifest_sha256':sha(data/'inference_manifest.json'),'labels_sha256':sha(data/'offline_labels.json'),
        'collection_identity_sha256':sha(collection/'identity.json'),'record_sha256':record_hashes,
        'note':'GT affects targets and evaluation only; raw masks omitted from training feature cache'})
    d,_=read_cache(out)
    print(json.dumps({s:{'images':len(np.unique(d['image_id'][d['split']==s])),
        'alternatives':int(np.sum((d['split']==s)&(d['candidate']>0)))} for s in ['train','calib','dev']},indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',required=True);p.add_argument('--collection',required=True);p.add_argument('--out',required=True)
    a=p.parse_args();build(a.data,a.collection,a.out)
