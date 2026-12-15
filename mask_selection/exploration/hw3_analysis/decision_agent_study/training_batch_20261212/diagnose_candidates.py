"""Exploratory diagnostics, separate from model selection. No GPU/model calls.
Box projections are limited to official training images, never calib or dev.
Usage: python3 diagnose_candidates.py runs/decision_heads_v2_20261213a
"""
import argparse
import re
import json
from pathlib import Path
import numpy as np
from analyze_run import HERE, get, export, groups, decode_coco, ciou, paired, SEED, DRAWS, quantiles
from common import read_cache, atomic_json

BOX=re.compile(r'<box>\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)\s*,\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)\s*</box>')

def box_center(outputs,h,w,order):
    matches=BOX.findall(outputs)
    if len(matches)!=1:
        return
    a,b,c,d=map(int,matches[0])
    if not (0<=a<c<=1000 and 0<=b<d<=1000):
        return
    cx,cy=(a+c)/2000,(b+d)/2000
    if order=='yx':
        cx,cy=cy,cx
    y,x=round(cy*h),round(cx*w)
    if 0<=x<w and 0<=y<h:
        return y,x

def analyze_boxes(d,records,order):
    gt=get(HERE/'data/offline_labels.json')
    rows=[]
    for g in groups(d,'train'):
        iid=int(d['image_id'][g[0]])
        r=records[str(iid)]
        c=r['candidates']
        assert r['split']=='train'
        seen={tuple(a['click']['coords']) for a in c if a['valid'] and a['click']['is_positive']}
        h,w=r['height'],r['width']
        label=decode_coco(gt[str(iid)]['segmentation'])
        assert label.shape==(h,w)
        invalid=[a for a in c[1:] if not a['valid']]
        parsed=0
        new=[]
        for a in invalid:
            center=box_center(a['outputs'],h,w,order)
            if center is None:
                continue
            parsed+=1
            if center not in seen:
                seen.add(center)
                new.append(center)
        hit=[int(label[pt]) for pt in new]
        rows.append(dict(image_id=iid,alternatives=len(g)-1,invalid=len(invalid),parseable=parsed,
                         extra=len(new),center_hits=sum(hit),first_center_hit=hit[0] if new else None,
                         first_center_y=new[0][0] if new else None,first_center_x=new[0][1] if new else None))
    no_alt=[r for r in rows if not r['alternatives']]
    return dict(invalid=sum(r['invalid'] for r in rows),parseable=sum(r['parseable'] for r in rows),
        additional_distinct_centers=sum(r['extra'] for r in rows),center_hits=sum(r['center_hits'] for r in rows),
        images_added_centers=sum(bool(r['extra']) for r in rows),
        first_center_hits=sum(r['first_center_hit'] or 0 for r in rows),
        images_without_alternative_before=len(no_alt),now_with_alternative=sum(bool(r['extra']) for r in no_alt),
        first_center_hits_among_newly_covered=sum(r['first_center_hit'] or 0 for r in no_alt)),rows

def diagnose(root):
    out=root/'analysis'
    out.mkdir(exist_ok=True)
    d,_=read_cache(root/'cache')
    rec=get(root/'cache/timing_records.json')
    results={'scope':'Post-hoc diagnostics only. No fitting or updates to checkpoints or primary results.',
             'boxes':{'note':'Training only. Interpret a single valid 0-1000 box as x,y (primary) or y,x (sensitivity), deduplicate positive-pixel locations. GT hit is not an IoU gain.'}}
    for order in ['xy','yx']:
        stats,rows=analyze_boxes(d,rec,order)
        results['boxes'][order]=stats
        export(out/f'train_box_centers_{order}.csv',rows)
    gr=groups(d,'dev')
    keep=np.array([g[0] for g in gr])
    rule=np.array([g[min(1,len(g)-1)] for g in gr])
    empty=d['geometry'][keep,1]==0
    sel=np.where(empty,rule,keep)
    draws=np.random.default_rng(SEED).integers(0,len(gr),(DRAWS,len(gr)))
    results['empty_mask_rule']=dict(note='Dev-only diagnostic. Take first valid alternative only for an empty initial mask, otherwise keep.',
        empty=int(empty.sum()),accepted=int(np.sum(sel!=keep)),ciou=float(ciou(d,sel)),
        ci_vs_keep=quantiles(paired(d,sel,draws)-paired(d,keep,draws)),ci_vs_rule=quantiles(paired(d,sel,draws)-paired(d,rule,draws)))
    iids=d['image_id'][keep].tolist()
    positions={iid:{int(d['candidate'][ix]):int(ix) for ix in g} for iid,g in zip(iids,gr)}
    jobs=get(root/'training/ALL_MODELS_FROZEN.json')['jobs']
    matched={}
    for job in jobs:
        rows=get(root/'training'/job/'dev_per_image.json')
        chosen=np.array([positions[row['image_id']][row['candidate']] for row in rows])
        assert [r['image_id'] for r in rows]==iids
        matched[job]=dict(different_from_empty_rule=int(np.sum(chosen!=sel)),accepted_nonempty=int(np.sum((chosen!=keep)&~empty)),
            rescued_empty=int(np.sum(empty & (d['gain'][chosen]>.01))),
            helped_nonempty=int(np.sum(~empty & (d['gain'][chosen]>.01))),
            harmed_nonempty=int(np.sum(~empty & (d['gain'][chosen]<-.01))))
    results['dev_actions']=matched
    atomic_json(out/'diagnostics.json',results)
    return results

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    print(json.dumps(diagnose(parser.parse_args().run),indent=2))
