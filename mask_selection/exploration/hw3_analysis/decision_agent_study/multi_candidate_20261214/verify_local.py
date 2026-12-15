"""Replay each held-out fold with inference-only code. Check membership, scores, decisions and pixel sums."""
from local import OUT, raw, plan, folds
from util import *
from selection import MultiCandidateAgent
from collections import defaultdict

def lines(file):
    with (OUT/file).open(encoding='utf-8-sig') as f: return list(csv.DictReader(f))

def check():
    rows=plan()
    summary=read(OUT/'summary.json')
    for fn,digest in summary['hashes'].items():
        require(sha((OUT if fn.endswith('.csv') else HERE)/fn)==digest,'File changed '+fn)
    fs=folds(rows)
    models={}
    for method,files in summary['models'].items():
        for k,entry in enumerate(files,1):
            path=OUT/entry['model']
            require(sha(path)==entry['hash'],'Weights changed')
            with np.load(path,allow_pickle=False) as model:
                test={i for i,t in fs.items() if t==k}
                require(set(model['test_ids'])==test and set(model['train_ids'])<=set(fs)-test,'Cross-fold overlap')
            models[method,k]=MultiCandidateAgent(path)
    choices={int(row['image_id']):row for row in lines('decisions400.csv')}
    candidates=defaultdict(list)
    for alt in lines('candidates1305.csv'):candidates[int(alt['image_id'])].append(alt)
    require(len(choices)==len(rows)==len(candidates)==400,'Records')
    sums=defaultdict(lambda:np.zeros(2,dtype=np.int64))
    for row in rows:
        iid=row['image_id']
        r=choices[iid];alts=candidates[iid];k=fs[iid]
        items,rule,masks=raw(row)
        require(int(r['fold'])==k and rule==int(r['rule_index']) and len(items)==len(alts),'Membership')
        for key,field in [('click','click_score'),('multi','predicted_pp')]:
            n=len(items) if key=='multi' else sum(c['source']!='box' for c in items)
            pick,scores=models[key,k].select(masks[:n],items[:n],rule)
            require(np.allclose(scores,[float(q[field]) for q in alts[:n]],rtol=1e-8,atol=1e-8),'Score mismatch')
            require(pick==int(r[key+'_index']),'Choice mismatch')
            if n==1: require(pick==rule,'No alternatives')
            sums[key]+=[int(alts[pick][a]) for a in ('inter','union')]
        sums['rule']+=[int(alts[rule][a]) for a in ('inter','union')]
    metrics={k:float(100*v[0]/v[1]) for k,v in sums.items()}
    for key in ('click','multi'):
        require(abs(metrics[key]-summary['all'][key]['after_ciou'])<1e-8,'cIoU mismatch')
        require(abs(metrics['rule']-summary['all'][key]['baseline_ciou'])<1e-8,'Reference mismatch')
    result=dict(fold_models=10,images=len(rows),replayed_choices=2*len(rows),
        candidates=sum(map(len,candidates.values())),ciou=metrics,summary_sha256=sha(OUT/'summary.json'))
    print(result)
    save(OUT/'verified.json',result)

if __name__=='__main__':check()
