"""Fit small utility predictors on frozen mask views. Labels never enter scoring features."""
import copy, itertools
import torch
from torch import nn
from torch.nn import functional as F
from util import *
from selection import NAMES,choose
from collect_gpu import status

def load_groups(folder,samples,labels,identity):
    data=[]
    for s in samples:
        iid=s['image_id']
        require(status(folder,s,identity),'Missing record')
        r=read(folder/f'{iid}.json')
        with np.load(folder/f'{iid}.npz',allow_pickle=False) as f:
            m=f['masks']
            if labels is None:
                pair=np.zeros((len(m),2),dtype='int64')
            else:
                gt=decode(labels[str(iid)])
                require(gt.shape==m.shape[1:] and m.dtype==np.bool_ and gt.any(),'Mask shape or empty GT')
                pair=np.stack([(m & gt).sum((1,2)),(m | gt).sum((1,2))],axis=1)
            data.append(dict(iid=iid,split=s['split'],rule=r['rule'],items=r['items'],
              pair=pair,
              **{key:f[key] for key in ('pool','extra','clicks','emb')}))
    return data

def flatten(groups,method):
    # In click-only / one-step trials even the consensus features exclude inaccessible masks.
    key={'fusion_clicks':'clicks','fusion_refine':'extra'}.get(method,'pool')
    geo=[]; parts=[]; train=[]; split=[]; groups_ix=[]; rule=[]; weights=[]; pairs=[]; cursor=0
    for g in groups:
        x=g[key]
        n=len(x)
        require(0<=g['rule']<n,'Bad rule')
        if method!='geometry':
            parts.append(g['emb'][:n,0 if method=='visual' else 1])
        geo.append(x)
        split.extend([g['split']]*n)
        groups_ix.append(np.arange(cursor,cursor+n))
        rule.extend([cursor+g['rule']]*n)
        weights.extend([1/max(1,n-1)]*n)
        pairs.append(g['pair'][:n])
        cursor+=n
    geo=np.concatenate(geo)
    require(np.isfinite(geo).all(),'Invalid features')
    split=np.array(split); rule=np.array(rule)
    pred={'geo':geo,'raw':np.concatenate(parts) if parts else None,'split':split,'rule':rule,
          'groups':groups_ix,'eligible':(geo[:,NAMES.index('overlap')]<1.) & (rule!=np.arange(cursor))}
    return pred,np.concatenate(pairs),np.array(weights,dtype=np.float32)

def transform(method,d,prep=None,dim=64):
    tr=d['split']=='train'
    fit=prep is None
    if fit:
        require(tr.any(),'No training examples')
        prep={}
    pieces=[]
    if method not in ('visual','semantic'):
        pieces.append(d['geo'])
    if method!='geometry':
        raw=d['raw']
        raw=raw/np.maximum(np.linalg.norm(raw,axis=1,keepdims=True),1.e-8)
        if fit:
            mean=raw[tr].mean(0)
            mat=torch.from_numpy(raw[tr]-mean)
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(20261214)
                _,_,v=torch.pca_lowrank(mat,q=min(dim+8,*mat.shape),center=False,niter=3)
            prep['center']=mean
            prep['components']=v[:,:dim].numpy().copy()
        proj=(raw-prep['center'])@prep['components']
        pieces.extend([proj[d['rule']],proj-proj[d['rule']]])
    x=np.concatenate(pieces,axis=1).astype('float32')
    if fit:
        prep['mean']=x[tr].mean(0)
        sd=x[tr].std(0)
        prep['sd']=np.where(sd<1.e-6,1.,sd)
    x=np.clip((x-prep['mean'])/prep['sd'],-8.,8.)
    require(np.isfinite(x).all(),'Invalid representation')
    return x,prep

class Utility(nn.Module):
    def __init__(self,n,width):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(n,width),nn.SiLU(),nn.Dropout(.2),nn.Linear(width,5))
    def forward(self,x):return self.net(x)

def mask_choices(d,scores,threshold,group_ids):
    require(np.isfinite(scores).all(),'Nonfinite predictions')
    chosen=[]
    for i in group_ids:
        ix=d['groups'][i]
        base=d['rule'][ix[0]]
        pick=base if threshold is None else ix[choose(scores[ix],base-ix[0],d['geo'][ix,NAMES.index('overlap')],threshold)]
        chosen.append(pick)
    return np.array(chosen,dtype=int)

def ciou(pairs):
    total=pairs.sum(0)
    return 100*float(total[0])/total[1]

def predict(model,x,mu,device):
    with torch.inference_mode():
        logits=model.eval()(torch.as_tensor(x,device=device))
        return (logits.softmax(1)@torch.as_tensor(mu,device=device)).cpu().numpy()

def fit(method,seed,d,pairs,weights,x,prep,cfg,device,path):
    t=time.perf_counter()
    torch.manual_seed(seed)
    tr=(d['split']=='train')&d['eligible']
    va=(d['split']=='calib')&d['eligible']
    require(tr.sum()>=5 and va.any(),'Not enough distinct candidate masks to train or calibrate')
    iou=100*pairs[:,0]/pairs[:,1]
    gain=iou-iou[d['rule']]
    cls=np.select([gain< -10,gain< -1,gain<=1,gain<=10],[0,1,2,3],default=4)
    # Missing bins get zero mass in the signed expectation, no validation statistics.
    mu=np.array([np.average(gain[tr&(cls==c)],weights=weights[tr&(cls==c)])
                 if np.any(tr&(cls==c)) else 0. for c in range(5)],dtype=np.float32)
    model=Utility(x.shape[1],cfg['hidden']).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=.01)
    xx,yy,wt=[torch.as_tensor(v,device=device) for v in (x,cls.astype('int64'),weights)]
    rng=np.random.default_rng(seed)
    def criterion(ix):
        idx=torch.as_tensor(ix,device=device)
        return (F.cross_entropy(model(xx[idx]),yy[idx],reduction='none')*wt[idx]).sum()/wt[idx].sum()
    best=float('inf'); best_epoch=0; history=[]
    for epoch in range(1,cfg['steps']+1):
        model.train()
        ix=rng.permutation(np.flatnonzero(tr))
        losses=[]
        for j in range(0,len(ix),cfg['batch']):
            loss=criterion(ix[j:j+cfg['batch']])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(loss.detach())
        model.eval()
        with torch.inference_mode(): valid=float(criterion(np.flatnonzero(va)).item())
        require(np.isfinite(valid),'Diverged')
        history.append([epoch,float(torch.stack(losses).mean().item()),valid])
        if valid<best-1e-6:
            best=valid;best_epoch=epoch;state=copy.deepcopy(model.state_dict())
        if epoch-best_epoch>=cfg['patience']:break
    model.load_state_dict(state)
    scores=predict(model,x,mu,device)
    valid_ids=[i for i,ix in enumerate(d['groups']) if d['split'][ix[0]]=='calib']
    ref=mask_choices(d,scores,None,valid_ids)
    options=[]
    for threshold in [None,*cfg['thresholds']]:
        choice=mask_choices(d,scores,threshold,valid_ids)
        options.append(dict(threshold=threshold,ciou=ciou(pairs[choice]),swaps=int((choice!=ref).sum())))
    best_option=max(options,key=lambda item:(item['ciou'],-item['swaps']))
    arrays(path,**{'weight_'+k:v.detach().cpu().numpy() for k,v in state.items()},
           **prep,mu=mu,method=method,dim=x.shape[1],hidden=cfg['hidden'],seed=seed)
    reread=reload_scores(path,d,device)
    require(np.allclose(scores,reread,rtol=1.e-4,atol=2.e-4),'Saved estimator does not replay')
    return dict(file=path.name,sha=sha(path),method=method,seed=seed,epoch=best_epoch,
                history=history,calibration=options,decision=best_option,seconds=time.perf_counter()-t)

def reload_scores(path,d,device):
    with np.load(path,allow_pickle=False) as f:
        method=str(f['method'].item())
        x,_=transform(method,d,f)
        model=Utility(int(f['dim']),int(f['hidden']))
        model.load_state_dict({k[7:]:torch.from_numpy(f[k]) for k in f.files if k.startswith('weight_')})
        return predict(model.to(device),x,f['mu'],device)

def methods(cfg,refine):
    return cfg['methods']+([cfg['optional']] if refine else [])

def frozen(folder,identity,cfg,refine):
    stamp=read(folder/'frozen.json')
    require(stamp['identity']==identity and stamp['scope']=='full','Only full frozen models can be evaluated')
    require(stamp['counts']==dict(train=cfg['fit'],calib=cfg['calib']),'Incomplete fit set')
    expect=list(itertools.product(methods(cfg,refine),cfg['seeds']))
    require([(j['method'],j['seed']) for j in stamp['jobs']]==expect,'Incomplete frozen set')
    for j in stamp['jobs']:
        path=folder/j['file']
        meta=read(path.with_suffix('.json'))
        require(j['sha']==sha(path) and all(meta[k]==v for k,v in j.items())
                and meta['scope']=='full' and meta['identity']==identity,'Frozen weight or threshold changed')
    return stamp

def train(groups,folder,identity,cfg,refine,device,scope):
    folder.mkdir(exist_ok=True,parents=True)
    require(set(g['split'] for g in groups)=={'train','calib'},'Evaluation data in training')
    require(len({g['iid'] for g in groups})==len(groups),'Repeated training image')
    if scope=='full':
        require(all(sum(g['split']==key for g in groups)==cfg[num]
                    for key,num in [('train','fit'),('calib','calib')]),'Incomplete full set')
    jobs=[]
    for method in methods(cfg,refine):
        d,pairs,weights=flatten(groups,method)
        x,prep=transform(method,d,dim=cfg['pca'])
        for seed in cfg['seeds']:
            path=folder/f'{method}_{seed}.npz'
            record=path.with_suffix('.json')
            if record.exists():
                j=read(record)
                require(j['identity']==identity and j['scope']==scope and j['sha']==sha(path)
                        and j['method']==method and j['seed']==seed,'Wrong resume point')
            else:
                j=fit(method,seed,d,pairs,weights,x,prep,cfg,device,path)
                j.update(identity=identity,scope=scope)
                save(record,j)
            jobs.append({k:j[k] for k in ('method','seed','file','sha','decision','epoch')})
            print(method,seed,'epoch',j['epoch'],'calib',j['decision'],flush=True)
    save(folder/'frozen.json',dict(identity=identity,scope=scope,jobs=jobs,counts={split:sum(
        g['split']==split for g in groups) for split in ('train','calib')}))

