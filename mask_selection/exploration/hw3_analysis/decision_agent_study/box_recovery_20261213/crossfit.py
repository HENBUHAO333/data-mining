"""Exploratory, image-isolated cross-fit via a frozen, train-only action cache."""
from pathlib import Path
import csv
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.special import log_softmax
from scipy.optimize import minimize
from segment import read, require, OUT, SOURCE, atomic_json, sha
from score import stats, category, iou, export
from diagnose_candidates import BOX

SEED=20261213
FEATURES=['inside','signed_depth','greedy_distance','center_x','center_y','bbox_area',
          'box_aspect_log','mask_area','mask_box_iou','box_fraction_in_mask',
          'mask_fraction_in_box','mask_centroid_distance','greedy_in_box','mask_bounds_iou']
def rows(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def features(mask,greedy,point,box,depth,mask_bounds):
    # No labels or proposed-action masks are passed here.
    h,w=mask.shape
    x0,y0,x1,y1=np.asarray(box)/1000
    yr,xr=point
    gy,gx=greedy
    box_width=x1-x0; box_height=y1-y0
    box_area=box_width*box_height
    loX,hiX=round(x0*w),round(x1*w)
    loY,hiY=round(y0*h),round(y1*h)
    count=(hiX-loX)*(hiY-loY)
    intersect=int(mask[loY:hiY,loX:hiX].sum())
    area=int(mask.sum())
    cx,cy,xa,ya,xb,yb=mask_bounds
    overlap=max(0,min(xb,x1)-max(xa,x0))*max(0,min(yb,y1)-max(ya,y0))
    return [int(mask[yr,xr]),depth[yr,xr]/np.hypot(h,w),
            np.hypot((gy-yr)/h,(gx-xr)/w),xr/w,yr/h,box_area,
            np.log(box_width/box_height),area/(h*w),intersect/max(1,area+count-intersect),
            intersect/max(1,count),intersect/max(1,area),np.hypot(cx-xr/w,cy-yr/h),
            float(x0<=gx/w<=x1 and y0<=gy/h<=y1),
            overlap/max(1e-9,(xb-xa)*(yb-ya)+box_area-overlap)]

def inputs(out):
    xs=[];keys=[]
    for r in read(out/'plan.json'):
        if not r['boxes']:continue
        iid=r['image_id']
        rec=read(SOURCE/f'collection/records/{iid}.json')
        require(rec['split']=='train','non-training image')
        # Only the local original click's mask (row 0) enters any feature.
        with np.load(out/f'predictions/{iid}.npz',allow_pickle=False) as f:
            mask=f['masks'][0]
        h,w=mask.shape
        depth=distance_transform_edt(mask)-distance_transform_edt(~mask)
        yy,xx=np.nonzero(mask)
        bounds=((xx.mean()+.5)/w,(yy.mean()+.5)/h,xx.min()/w,yy.min()/h,(xx.max()+1)/w,(yy.max()+1)/h) if len(xx) else (.5,.5,0.,0.,0.,0.)
        for i,b in enumerate(r['boxes'],1):
            digits=BOX.findall(rec['candidates'][b['candidate']]['outputs'])[0]
            f=features(mask,r['greedy'],b['point'],list(map(int,digits)),depth,bounds)
            xs.append(f)
            keys.append((iid,i))
    return np.array(xs),keys

def classify(d):
    return np.select([d< -10,d< -1,d<=1,d<=10],[0,1,2,3],default=4)

def predict(x,train_gain,train_ids,test):
    _,inv,counts=np.unique(train_ids,return_inverse=True,return_counts=True)
    w=1./counts[inv]
    center=np.average(x,axis=0,weights=w)
    sd=np.sqrt(np.average((x-center)**2,axis=0,weights=w))
    sd[sd<1e-8]=1
    transform=lambda v:np.column_stack(((v-center)/sd,np.ones(len(v))))
    z=transform(x)
    c=classify(train_gain)
    y=np.eye(5)[c]
    require(len(set(c))==5,'class absent')
    mu=np.array([np.average(train_gain[c==k],weights=w[c==k]) for k in range(5)])
    def fun(b):
        mat=b.reshape(z.shape[1],5)
        logp=log_softmax(z@mat,axis=1)
        loss=-(w[:,None]*y*logp).sum()+.5*(mat[:-1]**2).sum()
        grad=z.T@(w[:,None]*(np.exp(logp)-y))
        grad[:-1]+=mat[:-1]
        return loss,grad.ravel()
    fit=minimize(fun,np.zeros(5*z.shape[1]),jac=True,method='L-BFGS-B',options=dict(maxiter=800,ftol=1e-12))
    require(fit.success,str(fit.message))
    coef=fit.x.reshape(z.shape[1],5)
    p=np.exp(log_softmax(transform(test)@coef,axis=1))
    return p,p@mu,dict(mean=center,sd=sd,coef=coef,mu=mu)

def run(out=OUT):
    directory=out/'crossfit'
    directory.mkdir(exist_ok=True)
    x,keys=inputs(out)
    require(x.shape==(463,len(FEATURES)) and np.isfinite(x).all(),'input shape')
    samples=rows(out/'all_centers.csv')
    require(keys==[(int(r['image_id']),int(r['box_index'])) for r in samples],'bad order')
    ids=np.array([i for i,k in keys])
    gain=np.array([float(r['gain_pp']) for r in samples])
    unique=np.unique(ids)
    require(len(unique)==344,'unexpected coverage')
    folds=np.array_split(np.random.default_rng(SEED).permutation(unique),5)
    pred=np.full(len(x),np.nan)
    prob=np.zeros((len(x),5))
    which=np.zeros(len(x),int)
    jobs=[]
    for fold,testids in enumerate(folds,1):
        test=np.isin(ids,testids)
        train=~test
        require(not set(ids[train]) & set(ids[test]),'image crossed folds')
        p,v,model=predict(x[train],gain[train],ids[train],x[test])
        which[test]=fold;pred[test]=v;prob[test]=p
        path=directory/f'fold{fold}.npz'
        np.savez(path,**model,features=FEATURES,test_ids=testids,train_ids=np.unique(ids[train]))
        jobs.append(dict(fold=fold,train_images=len(set(ids[train])),test_images=len(testids),
                         train_actions=int(train.sum()),test_actions=int(test.sum()),sha256=sha(path)))
    require(np.isfinite(pred).all() and np.allclose(prob.sum(1),1) and which.min()==1,'incomplete')
    bykey={key:i for i,key in enumerate(keys)}
    results=[]; decisions=[]
    for r in rows(out/'train400.csv'):
        iid=int(r['image_id'])
        active=int(r['uses_box'])==1
        a=(int(r['baseline_inter']),int(r['baseline_union']))
        b=(int(r['after_inter']),int(r['after_union']))
        pick=False
        if active:
            j=bykey[iid,1]
            pick=bool(pred[j]>0)
            decisions.append(dict(image_id=iid,fold=which[j],pred_gain_pp=pred[j],
                                  prob_large_harm=prob[j,0],accept=int(pick),actual_gain_pp=gain[j],
                                  realized_gain_pp=gain[j] if pick else 0,first_inside=int(x[j,0])))
        results.append(dict(iid=iid,active=active,base=a,always=b,gated=b if pick else a))
    require(len(decisions)==91,'primary 91 mismatch')
    primary=[r for r in results if r['active']]
    export(directory/'decisions91.csv',decisions)
    export(directory/'scores463.csv',[dict(image_id=iid,box_index=k,fold=which[j],pred_gain_pp=pred[j],
             prob_large_harm=prob[j,0],actual_gain_pp=gain[j]) for j,(iid,k) in enumerate(keys)])
    for job in jobs:
        rows_fold=[z for z in decisions if z['fold']==job['fold']]
        job['n_primary']=len(rows_fold)
        job['accepted']=sum(r['accept'] for r in rows_fold)
    metrics=dict(scope='Post-hoc training-only grouped cross-fit. No untouched test or calibration images.',
                 seed=SEED,jobs=jobs,features=FEATURES,accepted=sum(d['accept'] for d in decisions),
                 severe=sum(1 for d in decisions if d['realized_gain_pp']< -10),
                 severe_if_always=sum(1 for d in decisions if d['actual_gain_pp']< -10),
                 missed_help=sum(1 for d in decisions if d['actual_gain_pp']>1 and not d['accept']),
                 policy91=stats(primary,'base','gated'),policy400=stats(results,'base','gated'),
                 relative_to_always91=stats(primary,'always','gated'))
    atomic_json(directory/'summary.json',metrics)
    print('OOF, accepted, severe, missed helpful:',metrics['accepted'],metrics['severe'],metrics['missed_help'])
    print('By fold:',[(j['accepted'],j['n_primary']) for j in jobs])
    for k in ('policy91','policy400','relative_to_always91'):
        print(k,metrics[k])
if __name__=='__main__':
    run()
