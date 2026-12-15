"""Training-cache diagnosis only. Do not use the label-aware choices to predict."""
from collections import defaultdict
import numpy as np

from experiment import CACHE, SOURCE, OUT, old, export, require, atomic_json
from common import read_cache

def report():
    d,_ = read_cache(SOURCE/'cache')
    first = old.rows(CACHE/'train400.csv')
    boxes = defaultdict(list)
    for r in old.rows(CACHE/'all_centers.csv'):
        boxes[int(r['image_id'])].append((int(r['box_index']),float(r['box_iou_pct'])))
    require(len(first)==400 and len(boxes)==344 and sum(map(len,boxes.values()))==463,'Coverage')
    records=[]
    for r in first:
        iid=int(r['image_id'])
        idx=np.flatnonzero((d['split']=='train') & (d['image_id']==iid))
        idx=idx[np.argsort(d['candidate'][idx])]
        require(d['candidate'][idx[0]]==0 and len(idx)==int(r['old_distinct'])+1,'Original actions')
        io=100*d['inter'][idx].astype(float)/d['union'][idx]
        pool=[v for _,v in sorted(boxes[iid])]
        require(len(pool)==int(r['new_centers']),'Box actions')
        valid=len(io)>1
        base=float(r['baseline_iou_pct'])
        if valid:
            require(abs(base-io[1])<1.e-6,'First click mismatch')
        # Use the replayed first mask on fallback cases, the prior cached result elsewhere.
        clicks=list(io) if valid else [base]
        rec=dict(image_id=iid,branch='valid' if valid else ('fallback' if pool else 'no_box'),
                 active_boxes=len(pool),other_clicks=len(io)-1,rule=base,
                 first_or_original=max(base,clicks[0]),all_clicks=max(clicks),
                 rule_or_first_box=max([base]+pool[:1]),all_boxes_or_rule=max([base]+pool),
                 all_candidates=max(clicks+pool))
        records.append(rec)
    denom={r['image_id'] for r in records}
    require(len(denom)==400 and set(boxes)<=denom,'Image IDs')
    out=dict(scope='Training-only, label-aware per-image choices. Unit: mean IoU percentage points. Mixed historical A100 and Mac MPS cache; no deployment claim.')
    for group in ('valid','fallback','no_box','all'):
        data=[r for r in records if group=='all' or group==r['branch']]
        summary=dict(images=len(data),mean_rule=float(np.mean([r['rule'] for r in data])))
        for policy in ('first_or_original','all_clicks','rule_or_first_box','all_boxes_or_rule','all_candidates'):
            delta=np.array([r[policy]-r['rule'] for r in data])
            summary[policy]=dict(mean_gain_pp=float(delta.mean()),gain_gt1=int((delta>1+1e-9).sum()),
                                 gain_gt10=int((delta>10+1e-9).sum()))
        out[group]=summary
    export(OUT/'candidate_room400.csv',records)
    atomic_json(OUT/'candidate_room.json',out)
    print(out['all'])
    print('Valid branch:',out['valid']['all_candidates'], 'Fallback:',out['fallback']['all_candidates'])

if __name__=='__main__':
    report()
