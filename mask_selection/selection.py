"""Ground-truth-free multi-candidate generation, geometry and inference."""
import re
import numpy as np
from scipy import ndimage as ndi
from scipy.special import softmax
from util import require

BOX = re.compile(r'<box>\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)\s*,\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)\s*</box>')
QUALITY=['log_area','fraction','extent','cx','cy','compact','edge','components','largest',
         'contains_first','contains_rule','point_coverage','consensus_mean','consensus_min','consensus_max']
NAMES=['is_initial','is_box','rule_initial','positive','step','pool_size','click_dist',
       'overlap','lost','added','boundary_dice','log_area_difference_abs','center_shift',
       'point_in_rule','rule_point_in_candidate']+['base_'+v for v in QUALITY]+['diff_'+v for v in QUALITY]

def proposals(candidates,h,w):
    # A slot is reserved for the initial mask even when the first response is malformed.
    base={'source':'greedy','step':0,'click':candidates[0]['click']}
    items=[base]
    seen=set()
    for i,c in enumerate(candidates):
        p=c['click']
        if not p:continue
        key=bool(p['is_positive']),*p['coords']
        if key in seen: continue
        seen.add(key)
        if i: items.append(dict(source='click',step=i,click=p))
    rule=int(len(items)>1)
    for i,c in enumerate(candidates[1:],1):
        if c['click']: continue
        found=BOX.findall(c['outputs'] or '')
        if len(found)!=1: continue
        x0,y0,x1,y1=map(int,found[0])
        if not 0<=x0<x1<=1000 or not 0<=y0<y1<=1000: continue
        y,x=round((y0+y1)/2000*h),round((x0+x1)/2000*w)
        if y>=h or x>=w or (True,y,x) in seen:continue
        seen.add((True,y,x))
        items.append(dict(source='box',step=i,click={'coords':[y,x],'is_positive':True}))
    return items,rule

def geometry(masks,items,rule):
    masks=np.asarray(masks)
    require(masks.dtype==np.bool_ and masks.ndim==3 and len(masks)==len(items) and 0<=rule<len(items),'Masks/prompts')
    n,h,w=masks.shape
    points=[tuple(c['click']['coords']) if c['click'] else None for c in items]
    require(all(p is None or (0<=p[0]<h and 0<=p[1]<w) for p in points),'Invalid click')
    def at(j,k):return int(points[k] is not None and masks[j][points[k]])
    ar=masks.sum((1,2)).astype(float)
    inter=np.zeros((n,n))
    for i in range(n):
        for j in range(i,n): inter[i,j]=inter[j,i]=np.count_nonzero(masks[i]&masks[j])
    un=ar[:,None]+ar[None,:]-inter
    ov=np.divide(inter,un,out=np.ones_like(inter),where=un!=0)
    bounds=[]; q=[]
    for i,m in enumerate(masks):
        a=ar[i]
        y,x=np.nonzero(m)
        cx,cy,extent=((x.mean()+.5)/w,(y.mean()+.5)/h,a/((x.max()-x.min()+1)*(y.max()-y.min()+1))) if a else (.5,.5,0.)
        edge=int(m[0].sum()+m[-1].sum()+m[1:-1,0].sum()+m[1:-1,-1].sum())
        perimeter=edge+np.count_nonzero(m[1:]^m[:-1])+np.count_nonzero(m[:,1:]^m[:,:-1])
        lab,nc=ndi.label(m,structure=np.ones((3,3)))
        largest=np.bincount(lab.ravel())[1:].max()/a if a else 0.
        bounds.append(m & ~ndi.binary_erosion(m,structure=np.ones((3,3))))
        sim=np.delete(ov[i],i) if n>1 else np.ones(1)
        q.append([np.log((a+1)/(h*w+1)),a/(h*w),extent,cx,cy,4*np.pi*a/max(perimeter**2,1),
                  edge/max(1,perimeter),np.log1p(nc),largest,at(i,0),at(i,rule),
                  sum(at(i,k) for k in range(n))/n,sim.mean(),sim.min(),sim.max()])
    q=np.array(q)
    features=[]
    for i,item in enumerate(items):
        a,b=points[i],points[rule]
        dist=np.hypot((a[0]-b[0])/h,(a[1]-b[1])/w) if a and b else 0.
        size=int(bounds[i].sum()+bounds[rule].sum())
        dice=2*np.count_nonzero(bounds[i]&bounds[rule])/size if size else 1.
        diff=q[i]-q[rule]
        features.append([i==0,item['source']=='box',rule==0,bool(item['click'] and item['click']['is_positive']),
                         item['step'],n,dist,ov[i,rule],(ar[rule]-inter[i,rule])/max(1,ar[rule]),
                         (ar[i]-inter[i,rule])/max(1,ar[i]),dice,abs(diff[0]),np.hypot(diff[3],diff[4]),
                         at(rule,i),at(i,rule),*q[rule],*diff])
    x=np.asarray(features,dtype=float)
    require(x.shape==(n,len(NAMES)) and np.isfinite(x).all(),'Invalid geometry')
    return x

def choose(values,rule,overlap,threshold=0.):
    scores=np.asarray(values,dtype=float).copy()
    require(np.isfinite(scores).all() and scores.shape==np.shape(overlap),'Invalid score')
    scores[np.asarray(overlap)==1.]=-np.inf
    scores[rule]=-np.inf
    best=int(np.argmax(scores))
    return best if scores[best]>threshold else rule

class MultiCandidateAgent:
    def __init__(self,path):
        with np.load(path,allow_pickle=False) as m:
            require(m['names'].tolist()==NAMES,'Wrong feature names')
            self.mean,self.sd,self.coef,self.mu=(m[k] for k in ('mean','sd','coef','mu'))
            self.boxes=bool(m['boxes'].item())
    def predict(self,x):
        logits=((x-self.mean)/self.sd)@self.coef[:-1]+self.coef[-1]
        return softmax(logits,axis=-1)@self.mu
    def select(self,masks,items,rule):
        if not self.boxes and any(c['source']=='box' for c in items):
            raise ValueError('Click-only model requires a click-only pool')
        x=geometry(masks,items,rule)
        pred=self.predict(x)
        pred[rule]=0.
        return choose(pred,rule,x[:,NAMES.index('overlap')]),pred

