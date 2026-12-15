"""Shared contracts; no model/GT access in the feature function."""
import hashlib
import json
from pathlib import Path
import numpy as np

FEATURE_VERSION = 'qwen-last-action-v1+precall-geometry-v1'

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''): h.update(block)
    return h.hexdigest()

def atomic_json(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.part')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    tmp.replace(path)

def precall_geometry(mask, click, baseline_click, caption):
    import re
    h,w=mask.shape; yy,xx=np.nonzero(mask); area=len(xx)/(h*w)
    if len(xx):
        bw=(xx.max()-xx.min()+1)/w; bh=(yy.max()-yy.min()+1)/h
        cx=(xx.mean()+.5)/w; cy=(yy.mean()+.5)/h; fill=area/(bw*bh)
    else: bw=bh=fill=0.; cx=cy=.5
    keep=click is None
    y,x=(0,0) if keep else click['coords']
    by,bx=(y,x) if baseline_click is None else baseline_click['coords']
    words=re.findall('[a-z]+',caption.lower()); wordset=set(words)
    return np.asarray([w/h,area,bw,bh,fill,cx,cy,x/w,y/h,
        0 if keep else float(click['is_positive']),0 if keep else float(mask[y,x]),len(words),
        *[float(bool(wordset & set(s))) for s in [('left','leftmost'),('right','rightmost'),('top','upper'),('bottom','lower')]],
        *[float(c in wordset) for c in ['red','green','blue','white','black','yellow']],
        (x-bx)/w,(y-by)/h,float(np.hypot((x-bx)/w,(y-by)/h)),
        float(keep),float(baseline_click is not None)], dtype=np.float32)

def read_cache(folder):
    folder=Path(folder); meta=json.loads((folder/'metadata.json').read_text())
    if meta['feature_version'] != FEATURE_VERSION or meta.get('uses_candidate_mask_features') is not False:
        raise ValueError('Only declared pre-call features are accepted')
    if sha(folder/'dataset.npz') != meta['dataset_sha256']: raise ValueError('Dataset hash mismatch')
    with np.load(folder/'dataset.npz',allow_pickle=False) as f: d={k:f[k] for k in f.files}
    if set(d)!={'embedding','geometry','candidate','image_id','split','inter','union','gain'}:
        raise ValueError('Unexpected cache columns')
    n=len(d['image_id'])
    if any(len(v)!=n for v in d.values()): raise ValueError('Unaligned cache arrays')
    if not np.isfinite(d['embedding']).all() or not np.isfinite(d['geometry']).all(): raise ValueError('Nonfinite feature')
    if d['embedding'].ndim!=2 or d['geometry'].shape!=(n,27):raise ValueError('Invalid feature dimensions')
    if not np.isfinite(d['gain']).all() or np.any(d['inter']<0) or np.any(d['union']<d['inter']):raise ValueError('Invalid labels')
    if set(d['split']) != {'train','calib','dev'}: raise ValueError('Need train/calib/dev')
    for image_id in np.unique(d['image_id']):
        ix=np.flatnonzero(d['image_id']==image_id)
        if len(set(d['split'][ix]))!=1 or np.sum(d['candidate'][ix]==0)!=1:
            raise ValueError('Image crosses splits or lacks unique keep action')
        if len(set(d['candidate'][ix]))!=len(ix): raise ValueError('Duplicate candidate ID')
        iou=np.divide(d['inter'][ix],d['union'][ix],out=np.ones(len(ix)),where=d['union'][ix]!=0)
        if not np.allclose(d['gain'][ix],iou-iou[d['candidate'][ix]==0][0],atol=1e-6):raise ValueError('Gain label mismatch')
    return d,meta

def aggregate(inter, union):
    return float(100*np.sum(inter)/np.sum(union)) if np.sum(union) else 100.

def paired_ci(base_inter,base_union,inter,union,seed=20261212,draws=2000):
    rng=np.random.default_rng(seed); ix=rng.integers(0,len(inter),size=(draws,len(inter)))
    def calc(i,u):
        si=np.asarray(i)[ix].sum(1); su=np.asarray(u)[ix].sum(1)
        return np.divide(si,su,out=np.ones(draws),where=su!=0)*100
    return np.quantile(calc(inter,union)-calc(base_inter,base_union),[.025,.975]).tolist()
