"""Lock label-free predictions first, then attach the held-out masks and calculate paired metrics."""
from util import *
from heads import frozen,load_groups,flatten,mask_choices,reload_scores,methods,ciou

def predict_all(groups,model_dir,stamp,cfg,refine,device):
    n=len(groups)
    require(n==cfg['eval'] and all(g['split']=='eval' for g in groups),'Evaluation only')
    picks={'rule':[int(g['rule']) for g in groups],'greedy':[0]*n}
    for method in methods(cfg,refine):
        d,_,_=flatten(groups,method)
        offset=np.array([ix[0] for ix in d['groups']])
        for job in stamp['jobs']:
            if job['method']!=method:continue
            scores=reload_scores(model_dir/job['file'],d,device)
            chosen=mask_choices(d,scores,job['decision']['threshold'],range(n))
            picks[method+'_'+str(job['seed'])]=(chosen-offset).tolist()
    return picks

def report(groups,picks,cfg,refine,folder):
    n=len(groups)
    by_name={}
    for k,ids in picks.items():
        by_name[k]=np.stack([g['pair'][i] for g,i in zip(groups,ids)])
    base=by_name['rule']
    base_iou=100*base[:,0]/base[:,1]
    rows=[];summary={}
    for key,pairs in by_name.items():
        pct=100*pairs[:,0]/pairs[:,1]
        delta=pct-base_iou
        summary[key]=dict(ciou=ciou(pairs),delta_ciou=ciou(pairs)-ciou(base),
            miou=float(pct.mean()),delta_miou=float(delta.mean()),
            improved=int((delta>1).sum()),harm=int((delta< -1).sum()),severe=int((delta< -10).sum()),
            swaps=int(np.sum(np.array(picks[key])!=picks['rule'])))
        for i,g in enumerate(groups):
            pick=picks[key][i]
            rows.append(dict(image_id=g['iid'],job=key,rule=g['rule'],choice=pick,
                source=g['items'][pick]['source'],inter=int(pairs[i,0]),union=int(pairs[i,1]),
                iou_pct=pct[i],rule_iou_pct=base_iou[i],delta_pp=delta[i]))
    # Sample image IDs jointly for all arms. Do not count multiple seeds as new images.
    names=list(by_name)
    values=np.stack(list(by_name.values()),axis=1).astype(float).reshape(n,-1)
    rng=np.random.default_rng(cfg['seed'])
    boot=[]
    for _ in range(100):
        idx=rng.integers(n,size=(100,n))
        weights=np.array([np.bincount(a,minlength=n) for a in idx],dtype=float)
        sums=(weights@values).reshape(100,len(names),2)
        ratios=100*sums[:,:,0]/sums[:,:,1]
        boot.append(ratios-ratios[:,[names.index('rule')]])
    boot=np.concatenate(boot)
    def interval(v):return np.quantile(v,[.025,.975]).tolist()
    for i,k in enumerate(names):summary[k]['ci95_delta_ciou']=interval(boot[:,i])
    compare={}
    for method in methods(cfg,refine):
        keys=[method+'_'+str(s) for s in cfg['seeds']]
        agg={k:float(np.mean([summary[t][k] for t in keys])) for k in summary['rule'] if k!='ci95_delta_ciou'}
        agg['ci95_delta_ciou']=interval(boot[:,[names.index(t) for t in keys]].mean(1))
        compare[method]=agg
    contrasts={}
    for left,right in [('semantic','visual'),('fusion','fusion_clicks'),('fusion','geometry'),
                       ('fusion_refine','fusion')]:
        if left not in compare:continue
        def sample(m):return boot[:,[names.index(m+'_'+str(s)) for s in cfg['seeds']]].mean(1)
        contrasts[left+' minus '+right]=dict(delta_ciou=compare[left]['ciou']-compare[right]['ciou'],
                                      ci95=interval(sample(left)-sample(right)))
    table(folder/'per_image.csv',rows)
    return dict(n=n,primary=cfg['primary'],reference=summary['rule'],by_seed=summary,
                mean_across_seeds=compare,paired_contrasts=contrasts,bootstrap_replicates=10000,
                note='Paired by image with models fixed. Seed means include fractional counts. Secondary contrasts are exploratory.')

def evaluate(cache,samples,labels_path,model_dir,folder,identity,cfg,refine,device):
    stamp=frozen(model_dir,identity,cfg,refine)
    folder.mkdir(exist_ok=True,parents=True)
    weights_hash=sha(model_dir/'frozen.json')
    ids=[g['image_id'] for g in samples]
    require(len(set(ids))==len(ids)==cfg['eval'],'Invalid evaluation IDs')
    blind=load_groups(cache,samples,None,identity)
    picks=predict_all(blind,model_dir,stamp,cfg,refine,device)
    record=dict(identity=identity,weights_hash=weights_hash,image_ids=ids,picks=picks)
    path=folder/'predictions.json'
    if path.exists():require(read(path)==record,'Frozen predictions changed')
    else:save(path,record)
    del blind
    labels=read(labels_path)
    require(set(labels)==set(map(str,ids)),'Evaluation labels mismatch')
    groups=load_groups(cache,samples,labels,identity)
    summary=report(groups,picks,cfg,refine,folder)
    summary.update(identity=identity,weights_hash=weights_hash,predictions_hash=sha(path),
                   per_image_hash=sha(folder/'per_image.csv'))
    save(folder/'summary.json',summary)
    print('Primary',summary['primary'],summary['mean_across_seeds'][summary['primary']],flush=True)
    return summary

