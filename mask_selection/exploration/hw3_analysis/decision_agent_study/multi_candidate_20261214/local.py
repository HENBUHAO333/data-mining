"""Image-isolated multi-candidate experiment on the existing 400-image training pool."""
import sys
from collections import Counter
from util import *
from selection import geometry, proposals, NAMES, choose, MultiCandidateAgent

sys.path.insert(0,str(HERE.parent/'box_recovery_20261213'))
import crossfit
from segment import plan, original, BATCH, SOURCE, OUT as CACHE
from score import stats

OUT=HERE/'local_results'
REF=SOURCE/'collection/records'
SEED=20261214

def raw(row):
    iid=row['image_id']
    rec=read(REF/f'{iid}.json')
    require(rec['split']=='train' and rec['image_id']==iid,'Train only')
    items,rule=proposals(rec['candidates'],row['h'],row['w'])
    old=original(iid)
    expected=[b['point'] for b in row['boxes']]
    require([p['click']['coords'] for p in items if p['source']=='box']==expected,'Recovered box drift')
    require(len(items)==len(old)+len(expected) and items[rule]['step']==row['first_alt'],'Wrong valid pool')
    masks=[old[item['step']] for item in items if item['source']!='box']
    if expected:
        path=CACHE/f'predictions/{iid}.npz'
        require(sha(path)==read(path.with_suffix('.json'))['sha256'],'SimpleClick checksum')
        with np.load(path,allow_pickle=False) as f:local=f['masks']
        if not rule: masks[0]=local[0]
        masks.extend(local[1:])
    return items,rule,np.stack(masks)

def folds(rows):
    assignment={}
    for job in read(CACHE/'crossfit/summary.json')['jobs']:
        k=job['fold']
        path=CACHE/f'crossfit/fold{k}.npz'
        require(job['sha256']==sha(path),'Old split checksum')
        with np.load(path,allow_pickle=False) as f:
            for uid in f['test_ids']:
                require(uid not in assignment,'Duplicate')
                assignment[int(uid)]=k
    extra=sorted({r['image_id'] for r in rows}-set(assignment))
    require(len(extra)==56 and len(assignment)==344,'Unexpected folds')
    for k,test in enumerate(np.array_split(np.random.default_rng(SEED).permutation(extra),5),1):
        for uid in test: assignment[int(uid)]=k
    return assignment

def extract(rows):
    groups=[]
    fs=folds(rows)
    for row in rows:
        items,rule,masks=raw(row)
        iid=row['image_id']
        clicks=sum(c['source']!='box' for c in items)
        x=geometry(masks,items,rule)
        xc=geometry(masks[:clicks],items[:clicks],rule) if clicks!=len(items) else x
        groups.append(dict(iid=iid,rule=rule,items=items,fold=fs[iid],multi=x,click=xc,
                branch='valid' if rule else 'fallback' if len(items)>1 else 'none'))
    require(sum(len(g['multi']) for g in groups)==1305 and sum(len(g['click']) for g in groups)==842,'Pool size')
    print('Feature extraction done, loading supervision',flush=True)
    labels=BATCH/'data/offline_labels.json'
    require(sha(labels)==read(SOURCE/'cache/metadata.json')['labels_sha256'],'Labels changed')
    labels=read(labels)
    cached={int(r['image_id']):r for r in crossfit.rows(CACHE/'train400.csv')}
    for row,g in zip(rows,groups):
        gt=decode(labels[str(g['iid'])]['segmentation'])
        m=raw(row)[2]
        pairs=[(int((gt&v).sum()),int((gt|v).sum())) for v in m]
        g['pairs']=pairs
        g['iou']=np.array([100*a/b for a,b in pairs])
        base=g['iou'][g['rule']]
        require(abs(float(cached[g['iid']]['baseline_iou_pct'])-base)<1e-7,'Baseline mismatch')
        g['gain']=g['iou']-base
    return groups

def fit(groups,key):
    alts=[(g,i) for g in groups for i in range(len(g[key])) if i!=g['rule']]
    x=np.stack([g[key][i] for g,i in alts])
    gain=np.array([g['gain'][i] for g,i in alts])
    ids=np.array([g['iid'] for g,i in alts])
    fold=np.array([g['fold'] for g,i in alts])
    jobs=[]
    for k in [1,2,3,4,5,0]:
        tr=fold!=k
        test=~tr
        require(not set(ids[tr])&set(ids[test]),'Leakage')
        _,scores,model=crossfit.predict(x[tr],gain[tr],ids[tr],x[test])
        path=OUT/f"{key}_{'fold'+str(k) if k else 'full_train'}.npz"
        arrays(path,**model,names=NAMES,boxes=key=='multi',train_ids=np.unique(ids[tr]),
               test_ids=[g['iid'] for g in groups if g['fold']==k])
        estimator=MultiCandidateAgent(path)
        require(np.allclose(estimator.predict(x[test]),scores,atol=1e-8),'Reload')
        jobs.append(dict(model=path.name,hash=sha(path),fit_pairs=int(tr.sum()),
                    fit_images=len(set(ids[tr])),test_images=sum(g['fold']==k for g in groups)))
        for g in groups:
            if g['fold']!=k:continue
            pred=estimator.predict(g[key])
            pred[g['rule']]=0.
            g[key+'_pred']=pred
            g[key+'_pick']=choose(pred,g['rule'],g[key][:,NAMES.index('overlap')])
    return jobs

def run():
    OUT.mkdir(exist_ok=True)
    rows=plan()
    gr=extract(rows)
    models={key:fit(gr,key) for key in ['multi','click']}
    decisions=[]; candidates=[]; measures=[]
    for g in gr:
        iid=g['iid']; base=g['rule']
        picks=dict(greedy=0,rule=base,click=g['click_pick'],multi=g['multi_pick'],oracle=int(g['iou'].argmax()))
        measures.append(dict(iid=iid,branch=g['branch'],fold=g['fold'],**{k:g['pairs'][i] for k,i in picks.items()}))
        decisions.append(dict(image_id=iid,fold=g['fold'],branch=g['branch'],n=len(g['items']),
             **{k+'_index':v for k,v in picks.items()},**{k+'_iou':g['iou'][v] for k,v in picks.items()},
             selected_source=g['items'][picks['multi']]['source'],gain_pp=g['gain'][picks['multi']]))
        for i,c in enumerate(g['items']):
            candidates.append(dict(image_id=iid,fold=g['fold'],index=i,source=c['source'],step=c['step'],
                rule=int(i==base),selected=int(i==picks['multi']),inter=g['pairs'][i][0],union=g['pairs'][i][1],
                predicted_pp=g['multi_pred'][i],actual_pp=g['gain'][i],
                click_score=g['click_pred'][i] if i<len(g['click_pred']) else ''))
    table(OUT/'decisions400.csv',decisions)
    table(OUT/'candidates1305.csv',candidates)
    def summarize(records,key):
        m=stats(records,'rule',key)
        diff=[100*(r[key][0]/r[key][1]-r['rule'][0]/r['rule'][1]) for r in records]
        m['severe']=sum(1 for v in diff if v< -10)
        return m
    metrics={}
    for split in ['all','valid','fallback','none']:
        subset=[r for r in measures if split=='all' or r['branch']==split]
        metrics[split]={k:summarize(subset,k) for k in ('greedy','click','multi','oracle')}
    metrics['folds']=[summarize([r for r in measures if r['fold']==i],'multi') for i in range(1,6)]
    metrics['changed_source']=dict(Counter(r['selected_source'] for r in decisions if r['rule_index']!=r['multi_index']))
    metrics['pair_vs_click']=stats(measures,'click','multi')
    metrics['models']=models
    metrics['hashes']={p.name:sha(p) for p in (HERE/'PROTOCOL_CN.md',HERE/'selection.py',Path(__file__),
                            OUT/'candidates1305.csv',OUT/'decisions400.csv')}
    metrics['scope']='Training split, grouped out-of-fold. Oracle uses labels for diagnosis only.'
    save(OUT/'summary.json',metrics)
    for split in ['all','valid','fallback']:
        for k,v in metrics[split].items():
            print(split,k,*(round(v[t],4) for t in ('after_ciou','delta_ciou','after_miou','delta_miou','help','harm','severe')),np.round(v['ciou_ci95'],4))
    print(metrics['changed_source'])

if __name__=='__main__':run()
