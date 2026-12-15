"""Train 4 frozen-feature heads x 3 seeds. Select only on calibration; then report dev."""
import argparse
import copy
import csv
import json
from pathlib import Path
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from common import atomic_json,sha,read_cache,aggregate,paired_ci

HERE=Path(__file__).resolve().parent

def fit_transform(d,k):
    e=d['embedding'].astype(np.float32); e=e/np.maximum(np.linalg.norm(e,axis=1,keepdims=True),1e-8)
    tr=d['split']=='train'; center=e[tr].mean(0)
    _,_,vt=np.linalg.svd(e[tr]-center,full_matrices=False)
    components=vt[:min(k,len(vt),int(tr.sum())-1)]
    x=np.concatenate(((e-center)@components.T,d['geometry']),axis=1)
    mean=x[tr].mean(0); std=x[tr].std(0);std[std<1e-6]=1.
    return ((x-mean)/std).astype(np.float32),{'center':center,'components':components,'mean':mean,'std':std}

def apply_transform(d,prep):
    e=d['embedding'].astype(np.float32);e=e/np.maximum(np.linalg.norm(e,axis=1,keepdims=True),1e-8)
    x=np.concatenate(((e-prep['center'])@prep['components'].T,d['geometry']),axis=1)
    return ((x-prep['mean'])/prep['std']).astype(np.float32)

class Head(nn.Module):
    def __init__(self,dim,method,cfg):
        super().__init__(); size=3 if method=='mlp_risk' else 1
        self.net=nn.Linear(dim,size) if method=='linear_huber' else nn.Sequential(
            nn.Linear(dim,cfg['hidden_dim']),nn.ReLU(),nn.Dropout(cfg['dropout']),nn.Linear(cfg['hidden_dim'],size))
    def forward(self,x): return self.net(x)

def risk_labels(gain,eps):
    return np.where(gain < -eps,0,np.where(gain>eps,2,1)).astype(np.int64)

def image_weights(ids):
    _,inv,counts=np.unique(ids,return_inverse=True,return_counts=True)
    w=1./counts[inv]; return (w/w.mean()).astype(np.float32)

def make_pairs(d,indices,eps):
    pairs=[];signs=[];weights=[]
    for iid in np.unique(d['image_id'][indices]):
        rows=indices[d['image_id'][indices]==iid]; local=[]
        for a,j in enumerate(rows):
            for k in rows[a+1:]:
                delta=d['gain'][j]-d['gain'][k]
                if abs(delta)>eps: local.append((j,k,float(np.sign(delta))))
        for j,k,s in local: pairs.append((j,k)); signs.append(s); weights.append(1/len(local))
    if not pairs: raise ValueError('No informative within-image pairs; ranking training cannot run')
    w=np.asarray(weights,dtype=np.float32);w/=w.mean()
    return np.asarray(pairs),np.asarray(signs,dtype=np.float32),w

def select_rows(d,indices,scores,threshold,mode='learned'):
    chosen=[]
    for iid in np.unique(d['image_id'][indices]):
        rows=indices[d['image_id'][indices]==iid];rows=rows[np.argsort(d['candidate'][rows])]
        keep=rows[d['candidate'][rows]==0][0]; pick=keep
        for j in rows[d['candidate'][rows]>0]:
            if mode=='greedy': break
            if mode=='first_valid' or (threshold is not None and scores[j]>threshold): pick=j;break
        chosen.append(pick)
    return np.asarray(chosen,dtype=np.int64)

def action_scores(model,x,d,method):
    model.eval()
    with torch.no_grad(): y=model(torch.from_numpy(x))
    if method=='mlp_risk':
        p=y.softmax(1).numpy(); return p[:,2]-p[:,0]
    y=y[:,0].numpy()
    if method=='mlp_pairwise':
        y=y.copy()
        for iid in np.unique(d['image_id']):
            rows=np.flatnonzero(d['image_id']==iid); keep=rows[d['candidate'][rows]==0][0];y[rows]-=y[keep]
    return y

def choose_threshold(d,indices,scores,grid):
    # None = reject all alternatives, a prespecified safety fallback. Never reads dev rows.
    if set(d['split'][indices])!={'calib'}: raise ValueError('Threshold fitting requires calibration only')
    best=None; table=[]
    for t in [None,*grid]:
        chosen=select_rows(d,indices,scores,t)
        ciou=aggregate(d['inter'][chosen],d['union'][chosen]);calls=int(np.sum(d['candidate'][chosen]>0))
        row={'threshold':t,'calibration_ciou':ciou,'accepted_images':calls};table.append(row)
        key=(ciou,-calls)
        if best is None or key>best[0]: best=(key,row)
    return best[1]['threshold'],table

def train_one(d,x,cfg,method,seed,out):
    torch.manual_seed(seed);np.random.seed(seed)
    tr=np.flatnonzero(d['split']=='train'); ca=np.flatnonzero(d['split']=='calib')
    model=Head(x.shape[1],method,cfg); optim=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
    features=torch.from_numpy(x); rng=np.random.default_rng(seed)
    class_weight=None
    if method=='mlp_pairwise':
        ti,ty,tw=make_pairs(d,tr,cfg['neutral_epsilon']);vi,vy,vw=make_pairs(d,ca,cfg['neutral_epsilon'])
    else:
        ti,vi=tr,ca;tw=image_weights(d['image_id'][tr]);vw=image_weights(d['image_id'][ca])
        ty,vy=d['gain'][tr],d['gain'][ca]
        if method=='mlp_risk':
            ty=risk_labels(ty,cfg['neutral_epsilon']);vy=risk_labels(vy,cfg['neutral_epsilon'])
            counts=np.bincount(ty,weights=tw,minlength=3)
            if np.any(counts==0): raise ValueError('Risk head needs all three classes in training data')
            class_weight=torch.tensor(counts.sum()/(3*counts),dtype=torch.float32)
    def loss(indices,target,weights):
        if method=='mlp_pairwise':
            delta=model(features[indices[:,0]])[:,0]-model(features[indices[:,1]])[:,0]
            values=F.softplus(-torch.as_tensor(target)*delta)
        elif method=='mlp_risk':
            values=F.cross_entropy(model(features[indices]),torch.as_tensor(target),weight=class_weight,reduction='none')
        else:
            values=F.smooth_l1_loss(model(features[indices])[:,0],torch.as_tensor(target),beta=cfg['huber_beta'],reduction='none')
        w=torch.as_tensor(weights);return (values*w).sum()/w.sum()
    logs=[];best_loss=float('inf');best_state=None;best_epoch=0;stale=0;begin=time.perf_counter()
    for epoch in range(1,cfg['epochs']+1):
        model.train();order=rng.permutation(len(ti));batch_losses=[]
        for b in range(0,len(order),cfg['batch_size']):
            ix=order[b:b+cfg['batch_size']];optim.zero_grad();l=loss(ti[ix],ty[ix],tw[ix]);l.backward();optim.step();batch_losses.append(float(l.detach()))
        model.eval()
        with torch.no_grad(): val=float(loss(vi,vy,vw))
        if not np.isfinite(val): raise ValueError('Nonfinite calibration loss')
        logs.append({'epoch':epoch,'train_loss':float(np.mean(batch_losses)),'calibration_loss':val})
        if val<best_loss-1e-7: best_loss=val;best_state=copy.deepcopy(model.state_dict());best_epoch=epoch;stale=0
        else: stale+=1
        if stale>=cfg['patience']: break
    model.load_state_dict(best_state)
    # Only calibration indices participate in the choice, even though features exist for all rows.
    scores=action_scores(model,x,d,method)
    kind='risk' if method=='mlp_risk' else 'pairwise' if method=='mlp_pairwise' else 'huber'
    threshold,table=choose_threshold(d,ca,scores,cfg['thresholds'][kind])
    out.mkdir(parents=True,exist_ok=True)
    checkpoint=out/'head.pt';tmp=out/'head.pt.part'
    torch.save({'state_dict':best_state,'method':method,'input_dim':x.shape[1],'config':cfg,'seed':seed},tmp);tmp.replace(checkpoint)
    atomic_json(out/'epoch_log.json',logs)
    frozen={'method':method,'seed':seed,'threshold':threshold,'threshold_table':table,'best_epoch':best_epoch,
        'calibration_loss':best_loss,'train_seconds':time.perf_counter()-begin,'checkpoint_sha256':sha(checkpoint),
        'train_rows_or_pairs':len(ti),'calibration_rows_or_pairs':len(vi)}
    atomic_json(out/'frozen.json',frozen)
    return frozen

def iou(d,ix): return np.divide(d['inter'][ix],d['union'][ix],out=np.ones(len(ix)),where=d['union'][ix]!=0)

def prefix_cost(record,choice,method):
    c=record['candidates'];base=c[0]['seconds'];secs=base['generate']+base['segment'];gen=1;seg=int(c[0]['valid']);feature=0
    if method=='greedy': return secs,gen,seg,feature
    if method=='mlp_pairwise': secs+=base['feature'];feature+=1
    stop=choice if choice>0 else len(c)-1
    for entry in c[1:stop+1]:
        secs+=entry['seconds']['generate'];gen+=1
        if entry['valid'] and not entry['duplicate']:
            if method!='first_valid': secs+=entry['seconds']['feature'];feature+=1
            if entry['candidate']==choice: secs+=entry['seconds']['segment'];seg+=1
    return secs,gen,seg,feature

def report(d,ix,chosen,base,records,method):
    v=iou(d,chosen); b=iou(d,base); gain=v-b; timings=[];per_image=[]
    for j,k,g in zip(chosen,base,gain):
        iid=int(d['image_id'][j]);cost=prefix_cost(records[str(iid)],int(d['candidate'][j]),method);timings.append(cost)
        per_image.append({'image_id':iid,'candidate':int(d['candidate'][j]),'iou':float(iou(d,[j])[0]),
            'rule_iou':float(iou(d,[k])[0]),'delta_iou':float(g),'gain_vs_keep':float(d['gain'][j]),
            'estimated_prefix_seconds':cost[0],'model_generate_calls':cost[1],'simpleclick_calls':cost[2],'feature_forwards':cost[3]})
    chosen_alts=d['candidate'][chosen]>0
    helpful_available=[]
    for j in chosen:
        rows=ix[d['image_id'][ix]==d['image_id'][j]]; helpful_available.append(bool(np.any(d['gain'][rows]>.01)))
    timing=np.asarray(timings)
    result={'ciou':aggregate(d['inter'][chosen],d['union'][chosen]),'mean_iou':float(v.mean()*100),'iou_ge_05':float(np.mean(v>=.5)),
        'delta_ciou_vs_rule':aggregate(d['inter'][chosen],d['union'][chosen])-aggregate(d['inter'][base],d['union'][base]),
        'paired_ci_95_pp':paired_ci(d['inter'][base],d['union'][base],d['inter'][chosen],d['union'][chosen]),
        'wins_vs_rule':int(np.sum(gain>1e-6)),'ties_vs_rule':int(np.sum(abs(gain)<=1e-6)),'losses_vs_rule':int(np.sum(gain< -1e-6)),
        'accepted_alternatives':int(chosen_alts.sum()),'harmful_acceptances':int(np.sum(chosen_alts&(d['gain'][chosen]<-.01))),
        'kept_despite_available_helpful':int(np.sum((~chosen_alts)&np.asarray(helpful_available))),
        'estimated_prefix_seconds_total':float(timing[:,0].sum()),'model_generate_calls':int(timing[:,1].sum()),
        'simpleclick_calls':int(timing[:,2].sum()),'feature_forwards':int(timing[:,3].sum()),'images':len(chosen)}
    return result,per_image

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--cache',required=True);p.add_argument('--out',required=True)
    p.add_argument('--config',default=str(HERE/'batch.json'));p.add_argument('--threads',type=int,default=4)
    a=p.parse_args();torch.set_num_threads(a.threads);out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    cfg=json.loads(Path(a.config).read_text());d,meta=read_cache(a.cache)
    for split,key in [('train','minimum_train_alternatives'),('calib','minimum_calibration_alternatives')]:
        if np.sum((d['split']==split)&(d['candidate']>0))<cfg[key]: raise ValueError(f'Too few valid alternatives in {split}; stop and inspect format failures')
    identity={'cache_sha256':meta['dataset_sha256'],'config_sha256':sha(a.config),'script_sha256':sha(__file__),
        'common_sha256':sha(HERE/'common.py'),'numpy':np.__version__,'torch':torch.__version__}
    if (out/'identity.json').exists() and json.loads((out/'identity.json').read_text())!=identity: raise ValueError('Training resume mismatch')
    atomic_json(out/'identity.json',identity)
    prep_path=out/'preprocessing.npz';prep_receipt=out/'preprocessing_identity.json'
    if prep_receipt.exists():
        if sha(prep_path)!=json.loads(prep_receipt.read_text())['sha256']:raise ValueError('Preprocessing integrity failure')
        with np.load(prep_path,allow_pickle=False) as f:prep={k:f[k] for k in f.files}
        x=apply_transform(d,prep)
    else:
        if list(out.glob('*_seed*/head.pt')):raise ValueError('Checkpoints exist without trusted preprocessing')
        x,prep=fit_transform(d,cfg['pca_components'])
        with prep_path.open('wb') as f:np.savez(f,**prep)
        atomic_json(prep_receipt,{'sha256':sha(prep_path),'fitted_on':'train only'})
    atomic_json(out/'data_distribution.json',{s:{'images':len(np.unique(d['image_id'][d['split']==s])),
        'rows':int(np.sum(d['split']==s)),'alternative_gain_classes':np.bincount(risk_labels(d['gain'][(d['split']==s)&(d['candidate']>0)],cfg['neutral_epsilon']),minlength=3).tolist()}
        for s in ['train','calib']})
    jobs=[]
    for method in cfg['jobs']:
        for seed in cfg['seeds']:
            folder=out/f'{method}_seed{seed}';frozen_file=folder/'frozen.json'
            if frozen_file.exists():
                frozen=json.loads(frozen_file.read_text())
                if sha(folder/'head.pt')!=frozen['checkpoint_sha256']: raise ValueError('Checkpoint hash mismatch')
            else: frozen=train_one(d,x,cfg,method,seed,folder)
            jobs.append((folder,frozen));print(f'Frozen {method} seed={seed} epoch={frozen["best_epoch"]} threshold={frozen["threshold"]}',flush=True)
    atomic_json(out/'ALL_MODELS_FROZEN.json',{'jobs':[str(f.relative_to(out)) for f,_ in jobs],
        'preprocessing_sha256':sha(out/'preprocessing.npz'),'identity_sha256':sha(out/'identity.json'),
        'selection_used':'official-train calibration100 only; no dev-based winner selection'})
    # Development evaluation begins after all checkpoints and policies are fixed.
    timing_path=Path(a.cache)/'timing_records.json'
    if sha(timing_path)!=meta['timing_sha256']: raise ValueError('Timing hash mismatch')
    records=json.loads(timing_path.read_text());ix=np.flatnonzero(d['split']=='dev');zero=np.zeros(len(d['image_id']))
    base=select_rows(d,ix,zero,None,mode='first_valid');summary=[]
    for method in ['greedy','first_valid']:
        chosen=select_rows(d,ix,zero,None,mode=method);result,rows=report(d,ix,chosen,base,records,method)
        result.update(method=method,seed=None);summary.append(result);atomic_json(out/f'{method}_per_image.json',rows)
    for folder,frozen in jobs:
        blob=torch.load(folder/'head.pt',map_location='cpu',weights_only=True)
        model=Head(x.shape[1],frozen['method'],cfg);model.load_state_dict(blob['state_dict'])
        t=time.perf_counter();scores=action_scores(model,x,d,frozen['method']);head_seconds=time.perf_counter()-t
        chosen=select_rows(d,ix,scores,frozen['threshold']);result,rows=report(d,ix,chosen,base,records,frozen['method'])
        result.update(method=frozen['method'],seed=frozen['seed'],threshold=frozen['threshold'],batched_head_seconds_all_rows=head_seconds)
        summary.append(result);atomic_json(folder/'dev_metrics.json',result);atomic_json(folder/'dev_per_image.json',rows)
    means=[]
    for method in cfg['jobs']:
        rows=[r for r in summary if r['method']==method]; vals=np.array([r['ciou'] for r in rows])
        means.append({'method':method,'seeds':len(rows),'ciou_mean':float(vals.mean()),'ciou_seed_std':float(vals.std(ddof=1)) if len(vals)>1 else 0.,
            'delta_vs_rule_mean_pp':float(np.mean([r['delta_ciou_vs_rule'] for r in rows]))})
    atomic_json(out/'summary.json',{'rows':summary,'seed_summaries':means,
        'limitations':['Development set is historical, not an independent test set.',
            'Prefix times are sums of cached synchronized stages, NOT measured per-policy end-to-end latency.',
            'Checkpoint loading, PCA/normalization, head CPU transfer and online orchestration costs are excluded from prefix timing.',
            'Image bootstrap intervals are conditional on each trained head; seed variability is reported separately.',
            'No winner is selected on development scores; new independent images required for final claims.']})
    with (out/'summary.csv').open('w',newline='') as f:
        keys=['method','seed','ciou','delta_ciou_vs_rule','paired_ci_95_pp','mean_iou','accepted_alternatives','harmful_acceptances','estimated_prefix_seconds_total','model_generate_calls','simpleclick_calls','feature_forwards']
        writer=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore');writer.writeheader();writer.writerows(summary)
    print(f'Completed {len(jobs)} heads. Development summaries: {out / "summary.json"}',flush=True)

if __name__=='__main__':main()
