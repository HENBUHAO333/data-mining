"""GT-only scoring after proposal generation. Does not select clicks with labels."""
import argparse
import csv
from pathlib import Path
import numpy as np
from segment import OUT, SOURCE, BATCH, read, sha, original, plan, require, atomic_json, match
from analyze_run import decode_coco, export

def pair(mask,gt):
    return int((mask & gt).sum()),int((mask | gt).sum())

def iou(p):
    return p[0]/p[1] if p[1] else 1.

def category(gain):
    return 'help' if gain>1+1e-9 else 'harm' if gain < -1-1e-9 else 'small'

def count(g):
    return {key:sum(category(x)==key for x in g) for key in ['help','small','harm']}

def stats(records,before,after):
    if not records:return {'n':0}
    a,b=(np.array([r[k] for r in records],dtype=np.float64) for k in [before,after])
    n=len(records)
    delta=100*(b[:,0]/b[:,1]-a[:,0]/a[:,1])
    measure=lambda x:100*x[...,0]/x[...,1]
    ga,gb=measure(a.sum(0)),measure(b.sum(0))
    rng=np.random.default_rng(20261213)
    diffs=[]
    means=[]
    for _ in range(50):
        idx=rng.integers(0,n,(200,n))
        diffs.extend(measure(b[idx].sum(1))-measure(a[idx].sum(1)))
        means.extend(delta[idx].mean(1))
    d=dict(n=n,baseline_ciou=ga,after_ciou=gb,delta_ciou=gb-ga,
        ciou_ci95=np.quantile(diffs,[.025,.975]).tolist(),baseline_miou=measure(a).mean(),
        after_miou=measure(b).mean(),delta_miou=delta.mean(),miou_ci95=np.quantile(means,[.025,.975]).tolist(),
        median_delta=np.median(delta),**count(delta))
    if n>1:
        omit=measure(b.sum(0)-b)-measure(a.sum(0)-a)
        d.update(loo_min=omit.min(),loo_max=omit.max(),most_influential=records[np.abs(omit-(gb-ga)).argmax()]['iid'])
    return d

def score(out,primary_only=False):
    fp=read(out/'identity.json')
    rows=read(out/'plan.json')
    require(rows==plan(),'input plan changed')
    require(fp['script']==sha(Path(__file__).with_name('segment.py')),'unknown inference code')
    require(fp['sha256']==read(SOURCE/'collection/identity.json')['checkpoint_sha256'],'wrong model')
    if not primary_only:
        require(read(out/'complete.json')['plan']==fp['plan'],'incomplete')
    gtpath=BATCH/'data/offline_labels.json'
    require(sha(gtpath)==read(SOURCE/'cache/metadata.json')['labels_sha256'],'label integrity')
    labels=read(gtpath)
    previous={int(r['image_id']):r for r in csv.DictReader((SOURCE/'analysis/train_box_centers_xy.csv').open(encoding='utf-8-sig'))}
    per_image=[];centers=[];graphs=[];parity=[]
    for r in rows:
        iid=r['image_id']
        rec=read(SOURCE/f'collection/records/{iid}.json')
        require(rec['split']=='train','unexpected split')
        gt=decode_coco(labels[str(iid)]['segmentation'])
        old=original(iid)
        primary=not r['old_alts'] and bool(r['boxes'])
        old_pairs={k:pair(m,gt) for k,m in old.items()}
        orig=old_pairs[0]
        cached=old_pairs[r['first_alt']]
        control=after=cached
        best_old=max(map(iou,old_pairs.values()))
        best_new=best_old
        item=dict(iid=iid,primary=primary,no_alts=not r['old_alts'],cached=cached,greedy=orig,old_best=best_old)
        check=previous[iid]
        require(int(check['extra'])==len(r['boxes']),'new center count mismatch')
        if r['boxes'] and (primary or not primary_only):
            path=out/f'predictions/{iid}.npz'
            info=read(path.with_suffix('.json'))
            require(info['sha256']==sha(path) and info['image_id']==iid,'mask integrity')
            with np.load(path,allow_pickle=False) as f:
                m=f['masks'];secs=f['seconds']
            require(m.dtype==np.bool_ and m.shape==(len(r['boxes'])+1,*gt.shape),'shape mismatch')
            require(len(secs)==len(m) and np.all(secs>0),'timing')
            agreement=match(m[0],old[0])
            require(agreement>=.98 and abs(agreement-info['replay_iou'])<1e-8,'replay parity')
            parity.append(agreement)
            local=pair(m[0],gt)
            if primary:control=local
            for z,b in enumerate(r['boxes'],1):
                y,x=b['point']
                p=pair(m[z],gt)
                if z==1:
                    require((y,x)==(int(check['first_center_y']),int(check['first_center_x'])),'point mismatch')
                    item.update(first=p,local=local,inside=bool(m[0,y,x]),hit=bool(gt[y,x]),seconds=float(secs[z]))
                    if primary:after=p
                g=100*(iou(p)-iou(local))
                best_new=max(best_new,iou(p))
                centers.append(dict(image_id=iid,candidate=b['candidate'],box_index=z,y=y,x=x,
                    is_primary_first=int(primary and z==1),inside_current=int(m[0,y,x]),inside_gt=int(gt[y,x]),
                    baseline_iou_pct=100*iou(local),box_iou_pct=100*iou(p),gain_pp=g,
                    outcome=category(g),inter=p[0],union=p[1],call_seconds=float(secs[z])))
        item.update(control=control,after=after,new_best=best_new,
                    inside_only=after if primary and item.get('inside') else control)
        graphs.append(item)
        gain=100*(iou(after)-iou(control))
        per_image.append(dict(image_id=iid,caption=rec['caption'],old_distinct=r['old_alts'],new_centers=len(r['boxes']),
            uses_box=int(primary),baseline_iou_pct=100*iou(control),after_iou_pct=100*iou(after),
            delta_pp=gain,outcome=category(gain),baseline_inter=control[0],baseline_union=control[1],
            after_inter=after[0],after_union=after[1],first_center_inside_current=item.get('inside',''),
            first_center_hits_gt=item.get('hit',''),extra_seconds=item.get('seconds',0.) if primary else 0.))
    primary=[r for r in graphs if r['primary']]
    require(len(primary)==91 and sum(r['hit'] for r in primary)==80,'not previous 91')
    times=[r['seconds'] for r in primary]
    answer={'scope':'training only / confirmatory claims prohibited','n_bootstrap':10000,
            'source':fp,'primary91':stats(primary,'control','after'),
            'cached91':stats(primary,'cached','after'),'all400':stats(graphs,'control','after'),
            'cached400':stats(graphs,'cached','after'),
            'inside_only91_exploratory':stats(primary,'control','inside_only'),
            'inside_only400_exploratory':stats(graphs,'control','inside_only'),
            'empty99':stats([x for x in graphs if x['no_alts']],'control','after'),
            'inside91':stats([x for x in primary if x['inside']],'control','after'),
            'outside91':stats([x for x in primary if not x['inside']],'control','after'),
            'hit91':stats([x for x in primary if x['hit']],'control','after'),
            'miss91':stats([x for x in primary if not x['hit']],'control','after'),
            'replay':{'images':len(parity),'min_iou':min(parity),'mean_iou':float(np.mean(parity)),
                      'exact':sum(v==1. for v in parity)},
            'time':dict(primary_total=sum(times),primary_median=float(np.median(times)),primary_avg_per400=sum(times)/400)}
    if primary_only:
        atomic_json(out/'early91.json',answer)
        return answer
    require(len(centers)==463 and sum(r['inside_gt'] for r in centers)==409,'box diagnostic mismatch')
    require(len(parity)==344 and sum(r['uses_box'] for r in per_image)==91,'missing primary cases')
    gains=[c['gain_pp'] for c in centers]
    existing=[r for r in graphs if 'first' in r and not r['primary']]
    answer.update(all_centers=dict(n=len(gains),hits=sum(c['inside_gt'] for c in centers),
                  **count(gains),mean=float(np.mean(gains)),median=float(np.median(gains)),
                  total_seconds=sum(c['call_seconds'] for c in centers)),
                  first344=stats([r for r in graphs if 'first' in r],'local','first'),
                  existing253=stats(existing,'local','first'),
                  offline_only=dict(old_best_mean=100*np.mean([r['old_best'] for r in graphs]),
                      new_best_mean=100*np.mean([r['new_best'] for r in graphs]),
                      images_extra_gt1=sum(r['new_best']>r['old_best']+.01 for r in graphs),
                      images_help_old=sum(r['old_best']>iou(r['greedy'])+.01 for r in graphs),
                      images_help_new=sum(r['new_best']>iou(r['greedy'])+.01 for r in graphs)))
    export(out/'train400.csv',per_image)
    export(out/'fallback91.csv',sorted([r for r in per_image if r['uses_box']],key=lambda v:-v['delta_pp']))
    export(out/'all_centers.csv',centers)
    atomic_json(out/'metrics.json',answer)
    return answer

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--primary-only',action='store_true')
    a=p.parse_args()
    result=score(a.out,a.primary_only)
    for k,r in result.items():
        if isinstance(r,dict) and 'delta_ciou' in r:
            print(k,r['n'],*[round(r[x],4) for x in ('baseline_ciou','after_ciou','delta_ciou','delta_miou')],
                  r['help'],r['small'],r['harm'],'CI',np.round(r['ciou_ci95'],3),'loo',r.get('most_influential'))
    for k in ['replay','time','all_centers','offline_only']:print(k,result.get(k))
