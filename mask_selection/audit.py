"""Recompute all decisions from intersections, unions and frozen picks. Requires NumPy only."""
import csv
import numpy as np
from util import HERE,read,require,table,save
OUT=HERE/'runs'/'audit'
OUT.mkdir(parents=True,exist_ok=True)
D=HERE/'results'
cfg=read(HERE/'recipe.json')
seeds=cfg['seeds']
summary=read(D/'original.json')
pred=read(D/'predictions.json')
ids=pred['image_ids']
identity=pred['identity']
n=len(ids)
byid={v:i for i,v in enumerate(ids)}
require(n==len(byid)==500 and identity==summary['identity'],'invalid holdout')
rows=np.arange(n)
inter=np.zeros((n,5),np.int64)
union=inter.copy()
sources=np.full((n,5),'',dtype='<U8')
rule=np.array(pred['picks']['rule'])
ref=np.full(n,-1)
with (D/'candidates.csv').open(encoding='utf-8-sig') as f:records=list(csv.DictReader(f))
require(len(records)==2153,'candidate count')
for r in records:
    i=byid[int(r['image_id'])]
    t=int(r['choice'])
    require(not union[i,t] and int(r['is_rule'])==int(t==rule[i]),'wrong index')
    inter[i,t]=int(r['inter'])
    union[i,t]=int(r['union'])
    sources[i,t]=r['source']
    if r['source']=='refine':
        require(ref[i]<0,'duplicate correction')
        ref[i]=t
verified=set()
for job,choices in pred['picks'].items():
    a=inter[rows,choices]
    b=union[rows,choices]
    expected=summary['by_seed'][job]
    assert np.all(b>0) and np.isclose(100*a.sum()/b.sum(),expected['ciou'])
    assert np.isclose(100*(a/b).mean(),expected['miou'])
    verified.update((job,i) for i in range(n))
require(len(verified)==10000,'missing jobs')
avail=ref>=0
always=np.where(avail,ref,rule)
valid=union>0
quality=np.divide(100*inter,union,out=np.full(inter.shape,-np.inf),where=valid)
def choose_ciou():
    # Exact fractional optimization. At optimum sum(max_j(I_ij*U - U_ij*I))=0.
    a,b=0,1
    for _ in range(50):
        v=np.where(valid,inter*b-union*a,np.iinfo(np.int64).min)
        p=v.argmax(1)
        if v[rows,p].sum()==0:return p
        a,b=map(int,[inter[rows,p].sum(),union[rows,p].sum()])
    raise ValueError('ratio optimization')
def frozen(name):
    return np.array([pred['picks'][name+'_'+str(t)] for t in seeds])
X=frozen('fusion_refine')
F=frozen('fusion')
accepted=X==ref
reject=avail&~accepted
choices={'rule':rule,'fusion':F,'always':always,'learned':X,
         'gate':np.where(accepted,ref,rule),
         'always_else_fusion':np.where(avail,ref,F),
         'oracle_rule_refine':np.where(quality[rows,always]>quality[rows,rule],always,rule),
         'oracle_pool':np.where(sources!='refine',quality,-np.inf).argmax(1),
         'oracle_all':quality.argmax(1),'oracle_global':choose_ciou()}
names=list(choices)
p=np.stack([np.broadcast_to(x,X.shape) for x in choices.values()])
I=inter[rows,p]
U=union[rows,p]
Q=quality[rows,p]
require(np.isfinite(Q).all(),'invalid choice')
ci=100*I.sum(2)/U.sum(2)
mi=Q.mean(2)
def ix(m):return names.index(m)
def counts(d):
    return dict(win=int((d>1).sum()),tie=int((abs(d)<=1).sum()),loss=int((d< -1).sum()),severe=int((d< -10).sum()))
def means(d):
    return {k:float(v/len(seeds)) for k,v in counts(d).items()}
metrics={}
for j,m in enumerate(names):
    metrics[m]=dict(ciou=ci[j].mean(),miou=mi[j].mean(),vs_rule=means(Q[j]-Q[0]),by_seed=ci[j].tolist())
for m,src in [('fusion','fusion'),('learned','fusion_refine')]:
    require(np.isclose(metrics[m]['ciou'],summary['mean_across_seeds'][src]['ciou']),'metric mismatch')
require(np.all(Q[ix('oracle_all')]>=Q[ix('learned')]) and ci[-1,0]>=ci.max()-1e-8,'oracle')
mat=np.stack([I,U],-1).transpose(2,0,1,3).reshape(n,-1).astype(float)
qm=Q.mean(1).T
rng=np.random.default_rng(cfg['seed'])
bc=[];bm=[]
for _ in range(100):
    idx=rng.integers(n,size=(100,n))
    w=np.array([np.bincount(a,minlength=n) for a in idx],float)
    v=(w@mat).reshape(100,len(names),len(seeds),2)
    bc.append((100*v[:,:,:,0]/v[:,:,:,1]).mean(2))
    bm.append(w@qm/n)
bc=np.concatenate(bc);bm=np.concatenate(bm)
contrasts={}
for a,b in [('always','rule'),('learned','always'),('learned','rule'),('learned','fusion'),
            ('learned','always_else_fusion'),('gate','always'),('learned','gate'),
            ('oracle_all','learned'),('oracle_pool','fusion'),('oracle_all','oracle_pool')]:
    u,v=ix(a),ix(b)
    d=Q[u]-Q[v]
    contrasts[a+'-'+b]=dict(ciou=(ci[u]-ci[v]).mean(),ci95=np.quantile(bc[:,u]-bc[:,v],[.025,.975]).tolist(),
                     miou=(mi[u]-mi[v]).mean(),mi95=np.quantile(bm[:,u]-bm[:,v],[.025,.975]).tolist(),
                     by_seed=(ci[u]-ci[v]).tolist(),**means(d))
require(np.allclose(contrasts['learned-fusion']['ci95'],summary['paired_contrasts']['fusion_refine minus fusion']['ci95']),'bootstrap mismatch')
# Compare taking the proposed correction versus the actual alternative, not just the old mask.
B=Q[ix('rule')]
A=Q[ix('always')]
L=Q[ix('learned')]
G=Q[ix('gate')]
diff=L-A
proposal=A-B
res=L-B
src=np.where(X==rule,'rule',sources[rows,X])
contrib=(100*(I[ix('learned')]-I[ix('always')])-ci[ix('always'),:,None]*(U[ix('learned')]-U[ix('always')]))/U[ix('learned')].sum(1)[:,None]
require(np.allclose(contrib.sum(1),ci[ix('learned')]-ci[ix('always')]),'credit mismatch')
def count(m):return int(m.sum())/len(seeds)
def stat(m):
    return dict(n=count(m),saved=count(m&(diff>1)),lost=count(m&(diff< -1)),near=count(m&(abs(diff)<=1)),
                big_saved=count(m&(diff>10)),big_lost=count(m&(diff< -10)),
                mean_delta=float(diff[m].mean()) if m.any() else None,contribution=contrib[m].sum()/len(seeds),
                positives=diff[m&(diff>0)].sum()/len(seeds)/n,negatives=diff[m&(diff<0)].sum()/len(seeds)/n)
unseen=~accepted.any(0)
eligible=avail&np.ones_like(reject)
masks={'rejected':reject,'accepted':accepted,'unanimous_reject':reject&unseen,'mixed_reject':reject&~unseen,
       'harmful':eligible&(proposal< -1),'harmful_rejected':reject&(proposal< -1),
       'helpful':eligible&(proposal>1),'helpful_rejected':reject&(proposal>1),
       'neutral_rejected':reject&(abs(proposal)<=1),'severe_proposals':eligible&(proposal< -10),
       'severe_rejected':reject&(proposal< -10),'severe_accepted':accepted&(proposal< -10)}
for v in ('rule','greedy','click','box'):masks['to_'+v]=reject&(src==v)
groups={k:stat(v) for k,v in masks.items()}
require(np.isclose(sum(groups['to_'+v]['n'] for v in ('rule','greedy','click','box')),count(reject)),'source count')
per_seed=[];audit=[];individual=[]
for j,seed in enumerate(seeds):
    m=reject[j]
    per_seed.append(dict(seed=seed,n_rejected=int(m.sum()),n_accepted=int(accepted[j].sum()),
        severe_prevented=int((m&(proposal[j]< -10)&(res[j]>=-10)).sum()),
        severe_new=int(((proposal[j]>=-10)&(res[j]< -10)).sum()),
        ciou=ci[ix('learned'),j],miou=mi[ix('learned'),j],**counts(diff[j,m])))
    for i in range(n):
        audit.append(dict(seed=seed,image_id=ids[i],rule=int(rule[i]),always=int(always[i]),chosen=int(X[j,i]),alternative=src[j,i],
            decision='reject' if m[i] else ('accept' if accepted[j,i] else 'no_candidate'),
            rule_iou=B[j,i],always_iou=A[j,i],learned_iou=L[j,i],proposal_delta=proposal[j,i],
            learned_minus_always=diff[j,i],ciou_credit=contrib[j,i],oracle_iou=Q[ix('oracle_all'),j,i]))
for i in range(n):
    individual.append(dict(image_id=ids[i],n_candidates=int(valid[i].sum()),reject_votes=int(reject[:,i].sum()),
        rule_iou=B[0,i],always_iou=A[0,i],learned_iou=L[:,i].mean(),oracle_iou=Q[ix('oracle_all'),0,i],
        oracle_source=sources[i,choices['oracle_all'][i]],delta=diff[:,i].mean(),ciou_credit=contrib[:,i].mean(),
        **{f'source_{seed}':src[j,i] for j,seed in enumerate(seeds)}))
table(OUT/'decisions.csv',audit)
table(OUT/'images.csv',sorted(individual,key=lambda x:-x['ciou_credit']))
table(OUT/'by_seed.csv',per_seed)
def subset(mask):
    return {m:float((100*I[ix(m)][:,mask].sum(1)/U[ix(m)][:,mask].sum(1)).mean()) for m in ['rule','always','learned','oracle_all']}
subsets={'rejected_by_all':subset(unseen),'accepted_by_any':subset(~unseen)}
def sensitivity():
    order=np.argsort(-contrib.mean(0))
    return {str(k):subset(order[k:]) for k in (1,5,10,20)}
extra=dict(available=int(avail.sum()),votes=np.bincount(reject.sum(0),minlength=4).tolist(),
           near_oracle=count(Q[ix('oracle_all')]-L<=1),equal_best=count(Q[ix('oracle_all')]==L),
           major_opportunity=count(Q[ix('oracle_all')]-L>10),
           severe_prevented=count(reject&(proposal< -10)&(res>=-10)),severe_new=count((proposal>=-10)&(res< -10)),
           recovered_miou=100*(L-A).mean()/(Q[ix('oracle_all')]-A).mean(),
           recovered_ciou=100*(ci[ix('learned')]-ci[ix('always')]).mean()/(ci[ix('oracle_global')]-ci[ix('always')]).mean())
result=dict(n=n,candidates=len(records),verified=len(verified),identity=identity,seeds=seeds,metrics=metrics,contrasts=contrasts,
            groups=groups,extra=extra,by_seed=per_seed,subsets=subsets,exclude_top=sensitivity())
save(OUT/'summary.json',result)
print(n,'images;',len(records),'candidates;',len(verified),'frozen choices matched.')

old=read(D/'summary.json')
for k in ['metrics','contrasts','groups','extra','by_seed','subsets','exclude_top']:
    def verify(a,b):
        if isinstance(b,dict):
            for key,value in b.items(): verify(a[key],value)
        elif isinstance(b,list):
            assert len(a)==len(b)
            for x,y in zip(a,b): verify(x,y)
        elif b is None: assert a is None
        else: np.testing.assert_allclose(a,b,atol=1e-7,rtol=1e-7)
    verify(read(OUT/'summary.json')[k],old[k])
print('Evaluation and replay checks passed.')
for name,d in metrics.items():
    print(f"{name:22} cIoU {d['ciou']:.2f} mIoU {d['miou']:.2f}")
