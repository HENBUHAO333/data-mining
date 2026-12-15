"""Recheck a complete decision_heads_v2 run and summarize frozen policies on dev.
Usage: python3 analyze_run.py runs/decision_heads_v2_20261213a
No remote calls, training, threshold selection on dev, or external data needed.
"""
from pathlib import Path
import argparse
import csv
import json
from html import escape
from collections import defaultdict
import numpy as np
from common import atomic_json, read_cache, sha

HERE = Path(__file__).resolve().parent
SPLITS = {'train': '训练', 'calib': '校准', 'dev': '开发'}
NAMES = {'greedy':'保留首点', 'first_valid':'首个有效候选', 'linear_huber':'线性回归',
         'mlp_huber':'MLP 回归', 'mlp_risk':'风险分类', 'mlp_pairwise':'成对排序'}
DRAWS, SEED = 10000, 20261213

def get(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def check(ok, reason):
    if not ok:
        raise ValueError(reason)

def export(path, rows):
    with Path(path).open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def validate(root, cfg, d, meta, records):
    train = root/'training'
    manifest = get(HERE/'data/inference_manifest.json')['samples']
    frozen = get(train/'ALL_MODELS_FROZEN.json')
    identity = get(train/'identity.json')
    check(get(root/'queue_state.json')['state']=='complete', 'unfinished queue')
    check(frozen['jobs']==[f'{j}_seed{s}' for j in cfg['jobs'] for s in cfg['seeds']], 'incomplete jobs')
    for path, digest in [
        (train/'identity.json', frozen['identity_sha256']),
        (train/'preprocessing.npz', frozen['preprocessing_sha256']),
        (root/'cache/timing_records.json', meta['timing_sha256']),
        (root/'collection/identity.json', meta['collection_identity_sha256']),
        (HERE/'data/inference_manifest.json', meta['manifest_sha256']),
        (HERE/'data/offline_labels.json', meta['labels_sha256']),
        (HERE/'train_batch.py', identity['script_sha256']),
        (HERE/'batch.json', identity['config_sha256']),
        (HERE/'common.py', identity['common_sha256'])]:
        check(sha(path)==digest, f'integrity failure: {path}')
    for job in frozen['jobs']:
        check(sha(train/job/'head.pt')==get(train/job/'frozen.json')['checkpoint_sha256'], job)
    check(identity['cache_sha256']==meta['dataset_sha256'], 'training cache mismatch')
    expected = {int(s['image_id']):s['split'] for s in manifest}
    check(len(manifest)==len(expected)==len(records)==550 and
          set(expected)==set(map(int,records))==set(d['image_id']), 'sample mismatch')
    reserved = get(HERE.parent/'heldout_eval_20261210a/selection_manifest.json')['image_ids']
    check(not set(reserved).intersection(expected), 'overlap with earlier held-out set')
    for iid,split in expected.items():
        r = records[str(iid)]
        src = root/'collection/records'/f'{iid}.json'
        check(sha(src)==meta['record_sha256'][str(iid)] and get(src)==r and
              sha(src.with_suffix('.npz'))==r['npz_sha256'], f'corrupt raw data: {iid}')
        check(r['identity_sha256']==meta['collection_identity_sha256'] and r['split']==split, f'identity: {iid}')
        cand = r['candidates']
        check([c['candidate'] for c in cand]==list(range(cfg['candidate_count'])), 'candidate sequence')
        valid = [0]+[c['candidate'] for c in cand[1:] if c['valid'] and not c['duplicate']]
        ix = d['image_id']==iid
        check(all(d['split'][ix]==split) and list(d['candidate'][ix])==valid, f'candidate cache mismatch: {iid}')
    return frozen

def groups(d, split):
    return [np.flatnonzero(d['image_id']==iid) for iid in np.unique(d['image_id'][d['split']==split])]

def ratios(total, denom):
    return np.divide(total, denom, out=np.ones_like(total,dtype=float), where=denom!=0)

def ciou(d, choice):
    return 100*ratios(d['inter'][choice].sum(axis=-1),d['union'][choice].sum(axis=-1))

def paired(d, choice, draws):
    # Use the exact same sampled image IDs across all methods and training seeds.
    return ciou(d, choice[draws])

def auc(scores, y):
    if not np.any(y) or np.all(y):
        return None
    delta = scores[y,None]-scores[~y][None,:]
    return float(np.mean((delta>0)+.5*(delta==0)))

def pool_stats(d, records, split, v, eps):
    gr = groups(d, split)
    rec = [records[str(d['image_id'][g[0]])] for g in gr]
    alt = [c for r in rec for c in r['candidates'][1:]]
    invalid = [c for c in alt if not c['valid']]
    dup = sum(bool(c['duplicate']) for c in alt)
    gain = d['gain'][(d['candidate']>0)&(d['split']==split)]
    check(len(gain)+dup+len(invalid)==len(alt),'candidate accounting')
    keep,rule,best = [np.array([g[k(g)] for g in gr]) for k in
        (lambda g:0,lambda g:min(len(g)-1,1),lambda g:v[g].argmax())]
    pos = int(np.sum(gain>eps))
    neg = int(np.sum(gain < -eps))
    return dict(split=split, images=len(gr), proposals=len(alt), invalid=len(invalid),
                invalid_with_box=sum('<box>' in str(c['outputs']) for c in invalid),
                duplicates=dup, unique=len(gain), helpful=pos, neutral=len(gain)-pos-neg, harmful=neg,
                invalid_greedy=sum(not r['candidates'][0]['valid'] for r in rec),
                no_choice=sum(len(g)==1 for g in gr), multiple=sum(len(g)>2 for g in gr),
                helpful_images=int(np.sum(d['gain'][best]>eps)),
                harmful_images=sum(bool(np.any(d['gain'][g]<-eps)) for g in gr),
                keep=float(ciou(d,keep)),rule=float(ciou(d,rule)),oracle=float(ciou(d,best)),
                keep_mean=float(100*v[keep].mean()),rule_mean=float(100*v[rule].mean()),
                oracle_mean=float(100*v[best].mean()))

def replay(d, gr, model, scores, threshold, method):
    if method=='greedy' or (model and threshold is None):
        return np.array([g[0] for g in gr])
    if method=='first_valid':
        return np.array([g[min(1,len(g)-1)] for g in gr])
    return np.array([next((j for j in g[1:] if scores[j]>threshold),g[0]) for g in gr])

def frozen_scores(job,d):
    # Replay saved models on local CPU using the inference API.
    from decision_head import DecisionHead
    head = DecisionHead(job)
    scores = np.zeros(len(d['image_id']))
    for split in ('calib','dev'):
        for g in groups(d,split):
            keep = head.raw_score(d['embedding'][g[0]],d['geometry'][g[0]])
            for j in g[1:]:
                scores[j] = head.decide(d['embedding'][j],d['geometry'][j],keep)['score']
    return scores

def quantiles(vals):
    return np.quantile(vals,[.025,.975]).tolist()

def analysis(root):
    import torch
    torch.set_num_threads(1)
    cfg = get(HERE/'batch.json')
    eps = cfg['neutral_epsilon']
    d,meta = read_cache(root/'cache')
    records = get(root/'cache/timing_records.json')
    validate(root,cfg,d,meta,records)
    out = root/'analysis'
    out.mkdir(exist_ok=True)
    train = root/'training'
    v = ratios(d['inter'],d['union'])
    pools = [pool_stats(d,records,split,v,eps) for split in SPLITS]
    check([q['images'] for q in pools]==[400,100,50], 'unexpected split')
    gr = groups(d,'dev')
    cg = groups(d,'calib')
    keep = np.array([g[0] for g in gr])
    rule = np.array([g[min(1,len(g)-1)] for g in gr])
    best = np.array([g[v[g].argmax()] for g in gr])
    images = d['image_id'][keep]
    n=len(images)
    alt = np.flatnonzero((d['split']=='dev') & (d['candidate']>0))
    marked = alt[np.abs(d['gain'][alt])>eps]
    draws=np.random.default_rng(SEED).integers(0,n,(DRAWS,n))
    base_draws = {'rule':paired(d,rule,draws),'keep':paired(d,keep,draws)}
    baselines={'rule':rule,'keep':keep}
    loo = np.array([np.delete(np.arange(n),k) for k in range(n)])
    allrows = get(train/'summary.json')['rows']
    check(len(allrows)==14,'summary row count')
    rows, estimates, details, decisions = [], {}, [], []
    per_method=defaultdict(list)
    for src in allrows:
        m,seed = src['method'],src['seed']
        jobname = f'{m}_seed{seed}' if seed is not None else m
        job = train/jobname
        frozen = get(job/'frozen.json') if seed is not None else None
        scores = frozen_scores(job,d) if frozen else None
        t = src.get('threshold')
        if frozen:
            check(t==frozen['threshold'], 'threshold mismatch')
            epochs=get(job/'epoch_log.json')
            check(abs(epochs[frozen['best_epoch']-1]['calibration_loss']-frozen['calibration_loss'])<1e-7,'early stopping')
            for e in frozen['threshold_table']:
                c = replay(d,cg,True,scores,e['threshold'],m)
                check(np.isclose(ciou(d,c),e['calibration_ciou'],rtol=0,atol=1e-6) and
                      np.count_nonzero(d['candidate'][c])==e['accepted_images'], 'calibration replay mismatch: '+jobname)
            calibrated = max(frozen['threshold_table'], key=lambda e:(e['calibration_ciou'],-e['accepted_images']))
            check(calibrated['threshold']==t,'calibration rule mismatch')
            details.append(dict(method=m,seed=seed,best_epoch=frozen['best_epoch'],epochs=len(epochs),
                                train_examples=frozen['train_rows_or_pairs'],initial_loss=epochs[0]['calibration_loss'],
                                best_loss=frozen['calibration_loss'],threshold='KEEP' if t is None else t,
                                calibration_ciou=calibrated['calibration_ciou'],calibration_accept=calibrated['accepted_images'],
                                dev_ciou=src['ciou'],dev_accept=src['accepted_alternatives'],
                                train_seconds=frozen['train_seconds'],dev_help_vs_harm_auc=auc(scores[marked],d['gain'][marked]>eps)))
        per=get(job/'dev_per_image.json' if frozen else train/f'{m}_per_image.json')
        chosen=replay(d,gr,bool(frozen),scores,t,m)
        check([x['image_id'] for x in per]==images.tolist() and
              [x['candidate'] for x in per]==d['candidate'][chosen].tolist() and
              np.allclose([x['iou'] for x in per],v[chosen]), 'dev replay mismatch: '+jobname)
        check(abs(float(ciou(d,chosen))-src['ciou'])<1e-6, 'cIoU mismatch')
        gain = d['gain'][chosen]
        r = dict(method=m,seed=seed,ciou=src['ciou'],mean_iou=src['mean_iou'],
                 accepted=src['accepted_alternatives'],helps=int(np.sum(gain>eps)),harms=int(np.sum(gain < -eps)),
                 missed=int(np.sum((d['gain'][best]>eps)&(gain<=eps))),
                 fallback=int(bool(frozen) and t is None), wins_rule=src['wins_vs_rule'],losses_rule=src['losses_vs_rule'],
                 ties_rule=src['ties_vs_rule'],wins_keep=int(np.sum(gain>1e-6)),losses_keep=int(np.sum(gain < -1e-6)),
                 skipped_rule=int(np.sum((chosen==keep)&(rule!=keep))),
                 later=int(np.sum((chosen!=keep)&(chosen!=rule))),
                 seconds=src['estimated_prefix_seconds_total']/n,gen=src['model_generate_calls']/n,
                 seg=src['simpleclick_calls']/n,features=src['feature_forwards']/n)
        check(r['harms']==src['harmful_acceptances'] and r['accepted']==np.count_nonzero(chosen!=keep),'wrong acceptance counts')
        rows.append(r)
        per_method[m].append(chosen)
        for k,iid in enumerate(images):
            decisions.append(dict(image_id=int(iid),caption=records[str(iid)]['caption'],method=m,seed=seed,
                                  candidate=int(d['candidate'][chosen[k]]),alternatives=len(gr[k])-1,
                                  iou=v[chosen[k]],keep_iou=v[keep[k]],rule_iou=v[rule[k]],best_iou=v[best[k]],
                                  delta_pp_vs_keep=100*(v[chosen[k]]-v[keep[k]]),
                                  delta_pp_vs_rule=100*(v[chosen[k]]-v[rule[k]])))
    for m in ['greedy','first_valid',*cfg['jobs']]:
        picks=per_method[m]
        check(len(picks)==(3 if m in cfg['jobs'] else 1),'missing policies')
        jobs = [r for r in rows if r['method']==m]
        stats={k:float(np.mean([r[k] for r in jobs])) for k in jobs[0] if k not in ('seed','method','fallback')}
        stats['fallbacks']=sum(r['fallback'] for r in jobs)
        stats['seed_sd']=float(np.std([r['ciou'] for r in jobs],ddof=1)) if len(jobs)>1 else 0.
        boot=np.mean([paired(d,choice,draws) for choice in picks],axis=0)
        omit=np.mean([ciou(d,choice[loo]) for choice in picks],axis=0)
        for name,base in baselines.items():
            stats['delta_'+name]=stats['ciou']-float(ciou(d,base))
            stats[name+'_lo'],stats[name+'_hi']=quantiles(boot-base_draws[name])
            diffs=omit-ciou(d,base[loo])
            stats[name+'_loo_min'],stats[name+'_loo_max']=float(diffs.min()),float(diffs.max())
            stats[name+'_influence_id']=int(images[np.argmax(np.abs(diffs-stats['delta_'+name]))])
        estimates[m]=stats
    samples=np.array([r['sample_seconds'] for r in records.values()])
    report=dict(pool=pools,methods=estimates,heads=details,draws=DRAWS,seed=SEED,
                collection=get(root/'collection/collection_summary.json'),queue=get(root/'queue_state.json'),
                seconds_median=float(np.median(samples)),seconds_mean=float(samples.mean()),
                train_seconds=sum(r['train_seconds'] for r in details),
                verified={'records':len(records),'checkpoints':len(details),'replayed_dev_decisions':len(details)*n,
                          'earlier_12_overlap':0,'training_identity':get(train/'identity.json')})
    atomic_json(out/'results.json',report)
    export(out/'by_method.csv',[dict(method=m,**e) for m,e in estimates.items()])
    export(out/'by_seed.csv',details)
    export(out/'by_image.csv',decisions)
    export(out/'candidates.csv',pools)
    export(out/'policy_metrics.csv',rows)
    return report


def decode_coco(seg):
    """Expand COCO's signed delta run lengths, column-major."""
    runs = []
    acc = shift = 0
    for char in seg['counts']:
        digit = ord(char)-48
        check(0<=digit<64, 'invalid RLE digit')
        acc |= (digit&31)<<shift
        shift += 5
        if digit&32:
            continue
        if digit&16:
            acc -= 1<<shift
        if len(runs)>2:
            acc += runs[-2]
        check(acc>=0,'invalid run')
        runs.append(acc)
        acc = shift = 0
    check(shift==0 and sum(runs)==int(np.prod(seg['size'])), 'invalid annotation area')
    return np.repeat(np.arange(len(runs))%2==1,runs).reshape(seg['size'],order='F')

def spans(mask):
    # Alternating starts/ends for foreground pixels, row-major, for an offline viewer.
    return np.flatnonzero(np.diff(mask.ravel().astype('int8'),prepend=0,append=0)).tolist()

def cases(root):
    import base64
    d,_=read_cache(root/'cache')
    records=get(root/'cache/timing_records.json')
    gt=get(HERE/'data/offline_labels.json')
    samples=get(HERE/'data/inference_manifest.json')['samples']
    jobs=get(root/'training/ALL_MODELS_FROZEN.json')['jobs']
    choices={j:{r['image_id']:r['candidate'] for r in get(root/'training'/j/'dev_per_image.json')} for j in jobs}
    data=[]
    for sample in samples:
        iid=sample['image_id']
        mask=decode_coco(gt[str(iid)]['segmentation'])
        ix=d['image_id']==iid
        with np.load(root/f'collection/records/{iid}.npz',allow_pickle=False) as f:
            pred=f['masks'].astype(bool)
            check(np.array_equal(f['candidate'],d['candidate'][ix]),'candidate sequence')
        inter=(pred & mask).sum((1,2))
        union=(pred | mask).sum((1,2))
        check(np.array_equal(inter,d['inter'][ix]) and np.array_equal(union,d['union'][ix]), f'raw mask/label mismatch: {iid}')
        if sample['split']!='dev':
            continue
        r=records[str(iid)]
        ids=d['candidate'][ix].tolist()
        candidate=[r['candidates'][cid] for cid in ids]
        data.append(dict(id=iid,caption=r['caption'],image=base64.b64encode((HERE/'data'/sample['image']).read_bytes()).decode(),
                     w=r['width'],h=r['height'],gt=spans(mask),pred=[spans(p) for p in pred],
                     points=[e['click']['coords'] if e['valid'] else None for e in candidate],
                     iou=(100*ratios(inter,union)).tolist(),ids=ids,
                     picks=[ids.index(choices[j][iid]) for j in jobs]))
    return {'jobs':[NAMES[j.rsplit('_seed',1)[0]]+' · '+j.rsplit('_seed',1)[1] for j in jobs],'data':data}

def safe_json(data):
    return json.dumps(data,ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('<',r'\u003c')

STYLE = """
:root{--ink:#132c37;--quiet:#4f656a;--teal:#006957;--red:#9e432e;--line:#d6e2e0;--paper:#f4f7f5}
*{box-sizing:border-box}body{margin:0;font:16px/1.65 -apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft Yahei",sans-serif;color:var(--ink);background:var(--paper)}
main,header>div{width:min(1160px,93%);margin:auto}header{background:#102e38;color:white;padding:38px 0 40px}
.kicker{font-size:12px;letter-spacing:.13em;font-weight:650;color:#9ce4d0}h1,h2,h3{line-height:1.34;letter-spacing:-.02em;margin:10px 0}
h1{font-size:clamp(25px,3.6vw,43px)}h2{font-size:24px}h3{font-size:18px}header p{color:#cde0e3;max-width:900px}
a{color:var(--teal);text-underline-offset:4px;font-weight:600}header a{color:#a7f1de}section{margin:30px 0 42px}
p{margin:10px 0}.muted,small{font-size:14px;color:var(--quiet)}b{font-weight:650}strong{color:var(--teal)}
.sheet{overflow:auto;background:#fff;border:1px solid var(--line);border-radius:9px;margin:15px 0}table{min-width:100%;border-collapse:collapse;white-space:nowrap;font-variant-numeric:tabular-nums;font-size:14px;text-align:right}
th,td{padding:11px 14px;border-bottom:1px solid #e7edeb}th{background:#e4eeeb;font-weight:600;color:#264d50}
th:first-child,td:first-child{text-align:left}tr:last-child td{border:0}tr:hover td{background:#f0f8f5}td:first-child{font-weight:600}
.row{display:flex;gap:14px;flex-wrap:wrap;align-items:flex-end}.card{flex:1;min-width:180px;padding:17px 20px;background:white;border:1px solid var(--line);border-radius:9px}
.num{font-size:29px;line-height:1.4;font-weight:700;font-variant-numeric:tabular-nums}.bad{color:var(--red)}.good{color:var(--teal)}
button,select{font:inherit;border:1px solid #b8cdcb;border-radius:6px;color:var(--ink);background:white;padding:7px 11px;max-width:100%;cursor:pointer}button:hover{background:#dfece8}label{display:inline-grid;font-size:14px;color:var(--quiet);gap:4px;max-width:100%}
.grid{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}.grid>div{min-width:0}canvas{display:block;width:100%;border-radius:6px;margin:6px 0}.well{border-left:4px solid var(--teal);background:#e2efeb;padding:15px 20px;margin:18px 0}
details{margin:20px 0}summary{cursor:pointer;font-weight:600}svg{display:block;max-width:100%;height:auto}
@media(max-width:850px){.grid{grid-template-columns:repeat(2,1fr)}.card{min-width:40%}th,td{padding:9px}.num{font-size:24px}}
@media print{body{background:white;font-size:12px}header{color:var(--ink);background:white}header p,.kicker{color:var(--quiet)}section,.sheet,tr{break-inside:avoid}th,td{font-size:10px;padding:4px}#viewer{break-before:page}.noprint{display:none}}
"""
VIEWER = """
<section id="viewer"><h2>逐图检查决策</h2>
<p>默认展示成对排序的种子 17，方便查看换点带来的得失。可以切换到全部 12 个模型。候选跳号表示点击无效或重复。“逐图最优”读取了标注，只用于解释错过的机会。</p>
<div class="row">
<label>模型与种子<select id="model"></select></label>
<label>查看顺序<select id="order"><option value="abs">变化最大</option><option value="gain">改善最多</option><option value="loss">损失最大</option><option value="miss">错失机会最大</option><option value="rule">与简单规则分歧最大</option></select></label>
<label>图片 ID<select id="picture"></select></label>
<button type="button" id="prev">上一张</button><button type="button" id="next">下一张</button>
</div><h3 id="caption"></h3><div class="grid" id="panels"></div>
<p id="explain"></p><p class="muted">青绿色表示预测与标注重合，橙红色表示多分，蓝色表示漏分。白色圆点标出模型点击。所有 IoU 均按原始像素计算。图像和数值已嵌入本地文件，可离线翻阅。</p>
</section>
"""
JS = r"""
const $=id=>document.getElementById(id);
const {jobs,data}=JSON.parse($("payload").textContent);
jobs.forEach((name,i)=>$("model").add(new Option(name,i)));
if(jobs.includes('成对排序 · 17'))$("model").value=String(jobs.indexOf('成对排序 · 17'));
const names=['保留首点','首个有效候选','模型选择','逐图最优'];
const panels=names.map(name=>{
 let div=document.createElement('div'), h=document.createElement('b'), c=document.createElement('canvas'), p=document.createElement('small');
 h.textContent=name;div.append(h,c,p);$('panels').append(div);return {c,p};
});
function indexes(d){return [0,Math.min(1,d.ids.length-1),d.picks[Number($('model').value)],d.iou.indexOf(Math.max(...d.iou))]}
function priority(d){
 const [a,b,c,v]=indexes(d).map(i=>d.iou[i]);
 return {abs:Math.abs(c-a),gain:c-a,loss:a-c,miss:v-c,rule:Math.abs(c-b)}[$("order").value];
}
function sortCases(){
 const order=data.map((d,i)=>i).sort((a,b)=>priority(data[b])-priority(data[a])||data[a].id-data[b].id);
 $('picture').replaceChildren();order.forEach((i,k)=>$('picture').add(new Option((k+1)+' / '+data.length+' · '+data[i].id,i)));
 render();
}
function bitmap(x,n){let b=new Uint8Array(n);for(let i=0;i<x.length;i+=2)b.fill(1,x[i],x[i+1]);return b}
let generation=0;
function render(){
 const d=data[+$('picture').value],sel=indexes(d),token=++generation,im=new Image();
 delete document.body.dataset.ready;
 $('caption').textContent='“'+d.caption+'” · '+(d.ids.length-1)+' 个不同的有效备选';
 const sign=v=>(v>0?'+':'')+v.toFixed(2);
 $('explain').textContent='所选模型相对首点 '+sign(d.iou[sel[2]]-d.iou[0])+' 个百分点，相对简单规则 '+sign(d.iou[sel[2]]-d.iou[sel[1]])+' 个百分点。';
 im.onload=()=>{
  if(token!==generation)return;
  const gt=bitmap(d.gt,d.w*d.h);
  panels.forEach(({c,p},k)=>{
   const j=sel[k];c.width=d.w;c.height=d.h;
   const ctx=c.getContext('2d');ctx.drawImage(im,0,0);
   const mask=bitmap(d.pred[j],gt.length), layer=ctx.getImageData(0,0,d.w,d.h);
   const rgb=[[0,0,0],[255,100,40],[53,122,255],[0,199,143]];
   for(let i=0;i<gt.length;i++){const color=2*gt[i]+mask[i];if(color)for(let z=0;z<3;z++)layer.data[4*i+z]=layer.data[4*i+z]*.48+rgb[color][z]*.52}
   ctx.putImageData(layer,0,0);
   if(d.points[j]){const [y,x]=d.points[j];ctx.beginPath();ctx.arc(x,y,Math.max(5,d.w*.013),0,2*Math.PI);ctx.fillStyle='white';ctx.fill();ctx.strokeStyle='#172f39';ctx.lineWidth=2.5;ctx.stroke()}
   p.textContent=(j===0?'保留':'候选 '+d.ids[j])+' · IoU '+d.iou[j].toFixed(2)+'%';
  });
  document.body.dataset.ready=String(d.id);
 };
 im.src='data:image/jpeg;base64,'+d.image;
}
$('model').onchange=$('order').onchange=sortCases;$('picture').onchange=render;
function step(n){const s=$('picture');s.selectedIndex=(s.selectedIndex+n+s.length)%s.length;render()}
$('prev').onclick=()=>step(-1);$('next').onclick=()=>step(1);sortCases();
"""


def table(header,rows):
    cells=lambda tag,row: '<tr>'+''.join(f'<{tag}>{escape(str(x))}</{tag}>' for x in row)+'</tr>'
    return '<div class="sheet"><table><thead>'+cells('th',header)+'</thead><tbody>'+''.join(cells('td',r) for r in rows)+'</tbody></table></div>'

def pp(x):
    if abs(x)<.005:
        return '0.00'
    return ('+' if x>0 else '')+f'{x:.2f}'

def delta(m,ref):
    return f"{pp(m['delta_'+ref])}  [{pp(m[ref+'_lo'])}, {pp(m[ref+'_hi'])}]"

def interval_plot(methods):
    names=list(methods)[2:]
    bound=max(abs(v[k]) for v in methods.values() for k in ('keep_lo','keep_hi','rule_lo','rule_hi'))
    step=max(1,int(np.ceil(bound/3)))
    def x(v):
        return 509+v*112/step
    symbols=['<svg viewBox="0 0 1000 339" width="1000" role="img" aria-label="模型相对两条基线的 cIoU 差与图像配对区间" xmlns="http://www.w3.org/2000/svg">']
    def text(xx,yy,value,c='#173842',anchor='start',size=15):
        symbols.append(f'<text x="{xx}" y="{yy}" text-anchor="{anchor}" font-size="{size}" fill="{c}">{escape(value)}</text>')
    text(25,27,'cIoU 差值（百分点）')
    text(334,27,'● 相对保留首点','#006957')
    text(525,27,'● 相对首个有效候选','#9e432e')
    for tick in range(-3,4):
        xx=x(tick*step)
        symbols.append(f'<path d="M {xx} 44 V 296" stroke="{("#5e777d" if tick==0 else "#d7e3e3")}" stroke-width="{2 if tick==0 else 1}"/>')
        text(xx,321,str(step*tick),anchor='middle')
    for i,k in enumerate(names):
        y=74+63*i
        text(25,y+6,NAMES[k])
        for ref,yy,c in [('keep',y-10,'#006957'),('rule',y+10,'#9e432e')]:
            r=methods[k]
            a,b,z=x(r[ref+'_lo']),x(r[ref+'_hi']),x(r['delta_'+ref])
            symbols.append(f'<path d="M {a} {yy} H {b} M {a} {yy-5} v 10 M {b} {yy-5} v 10" stroke="{c}" stroke-width="2"/><circle cx="{z}" cy="{yy}" r="5" fill="{c}"/>')
            text(890,yy+5,pp(r['delta_'+ref]),c)
    return ''.join(symbols)+'</svg>'

def html_report(root,r,viewer):
    out=root/'analysis'
    methods=r['methods']
    heads=r['heads']
    pool=r['pool']
    dev=pool[-1]
    n=dev['images']
    q=r['queue']
    alt=sum(s['unique'] for s in pool)
    props=sum(s['proposals'] for s in pool)
    available=dev['helpful_images']
    src=out/'interpretation.json'
    note=get(src) if src.exists() else {}
    title=escape(note.get('title','决策模型能否选出更好的分割点击？'))
    summary=escape(note.get('summary','比较四种冻结决策策略与两种简单基线。'))
    def para(k):
        return ''.join('<p>'+escape(t)+'</p>' for t in note.get(k,[]))
    def card(label,value):
        return f'<div class="card"><small>{label}</small><div class="num">{value}</div></div>'
    base=methods['greedy']
    rule=methods['first_valid']
    ciou_rows=[]
    for m,stats in methods.items():
        ciou_rows.append([NAMES[m],f"{stats['ciou']:.2f}%",f"{stats['seed_sd']:.2f}" if m not in ('greedy','first_valid') else '—',
                          f"{stats['mean_iou']:.2f}%",delta(stats,'keep') if m!='greedy' else '—',
                          delta(stats,'rule') if m!='first_valid' else '—'])
    doc=f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Decision Agent · 训练结果 · 2026-12-13</title><style>{STYLE}</style></head>
<body><header><div><div class="kicker">SEGAGENT　/　DECISION AGENT　　·　　2026.12.13　　·　　RefCOCO+</div>
<h1>{title}</h1><p>{summary}</p>
<a href="#comparison">结果</a>　<a href="#actions">决策得失</a>　<a href="#viewer">逐图查看</a>　<a href="#training">训练细节</a>　<a href="#next">建议</a></div></header>
<main><section><div class="row">{card('已训练并复算的模型','12 / 12')}{card('保留首点 · cIoU',f"{base['ciou']:.2f}%")}{card('首个有效候选 · cIoU',f"{rule['ciou']:.2f}%")}{card('开发集有改善机会',f'{available} / {n} 张')}</div>
<p class="muted">400 张训练，100 张校准，50 张历史开发图。开发图以前分析过，仅用于诊断。另留的 12 张图本轮未使用。所有比较共享同一批候选。</p></section>
<section id="comparison"><h2>换一个点击，分割质量能提高多少？</h2>
<p>SegAgent-Qwen 先给出一个贪心首点，SimpleClick 据此分割。再独立采样至多三个首点，跳过无效和重复点击。决策头在看到新分割结果前选择接受或继续找，全部拒绝就保留原结果。接受时清空分割器状态，从新点重新分割。</p>
<div class="sheet">{interval_plot(methods)}</div>
{table(['策略','cIoU','种子标准差','平均 IoU','相对首点 Δ [95% 区间]','相对简单规则 Δ [95% 区间]'],ciou_rows)}
<p class="muted">cIoU 为交集像素之和除以并集像素之和，大目标通常影响更大。平均 IoU 赋予每张图相同权重。Δ 和标准差的单位均为百分点。模型取 3 个固定种子的算术平均，不挑最优种子。区间覆盖 0 时，现有图像不足以确定方向。</p>
{para('quality')}</section>
<section id="actions"><h2>改善来自主动选择，还是少换点？</h2>
{table(['策略','接受','有益','有害','错过改善','保留而规则换点','改选后续点','对规则胜 / 平 / 负','全保留种子'],
[[NAMES[m],*[f"{s[k]:.1f}" for k in ['accepted','helps','harms','missed','skipped_rule','later']],'/'.join(f"{s[k]:.1f}" for k in ('wins_rule','ties_rule','losses_rule')),str(s['fallbacks'])+'/3' if m not in ('greedy','first_valid') else '—'] for m,s in methods.items()])}
<p class="muted">每列按 50 张开发图计数，模型显示跨种子平均。相对保留首点，单图 IoU 提高超过 1 个百分点算有益，下降超过 1 个百分点算有害，其余归为中性。错过改善指有有益备选却未选到有益结果。胜平负用原始 IoU 差 ±0.000001 判平。全保留指校准阶段明确选择拒绝所有备选。</p>
<div class="well">若事先知道每张图的标注，在首点与全部有效备选中取单图 IoU 最高者，平均 IoU 可达 <b>{dev['oracle_mean']:.2f}%</b>，相对首点 {pp(dev['oracle_mean']-dev['keep_mean'])} 个百分点。对应 cIoU 为 {dev['oracle']:.2f}%。这项诊断只衡量现有候选的机会，不能线上使用，也不代表 cIoU 的理论最大值。</div>
{para('mechanism')}</section>
{VIEWER}
<section><h2>有多少备选能交给决策模型？</h2>
<p>共生成 {props} 个备选，去除无效输出与重复点击后保留 {alt} 个（{100*alt/props:.1f}%）。每张图另有一个保留动作。训练阶段没有因为首点无效而删图。</p>
{table(['划分','图片','备选生成','无效','其中含框标签','重复','有效去重后','有益 / 中性 / 有害','无备选图','有改善机会的图'],
[[SPLITS[p['split']],p['images'],p['proposals'],p['invalid'],p['invalid_with_box'],p['duplicates'],p['unique'],f"{p['helpful']} / {p['neutral']} / {p['harmful']}",p['no_choice'],p['helpful_images']] for p in pool])}
<p class="muted">无效表示不能解析为一个合法点击。含框标签是无效项的子集。重复按点击正负和像素坐标判定。有效点击仍可能产生相同的分割结果。</p>{para('pool')}</section>
<section id="training"><h2>四种训练目标与校准结果</h2>
<p>视觉语言模型与分割器均冻结。决策头读取当前分割叠加图、目标文字和拟议动作的隐藏表示（训练集 PCA 降到 64 维），再拼接 27 维几何与文字特征。候选执行后的分割结果仅用于离线标签和评估。四种目标分别为线性和非线性 Huber 增益回归、三分类风险预测、同图成对排序。</p>
{table(['模型','种子','训练行或配对','最佳 / 总轮','校准损失 首轮 → 最低','阈值','校准接受 / 100','校准 cIoU','开发接受 / 50','开发 cIoU'],
[[NAMES[h['method']],h['seed'],h['train_examples'],f"{h['best_epoch']} / {h['epochs']}",f"{h['initial_loss']:.4f} → {h['best_loss']:.4f}",h['threshold'],h['calibration_accept'],f"{h['calibration_ciou']:.2f}%",h['dev_accept'],f"{h['dev_ciou']:.2f}%"] for h in heads])}
<p class="muted">AdamW，学习率 0.001，最多 120 轮，校准损失连续 15 轮未改善时停止。阈值按校准 cIoU 选取，平分优先少执行。KEEP 表示固定保留。成对排序统计训练配对数，其他方法统计动作行数。各目标的损失不能跨方法直接比较。</p>
{para('train')}</section>
<section><h2>时间与调用成本</h2>
<p>本次队列运行 {q['elapsed_seconds']/60:.1f} 分钟。A100 负责生成、分割和提取特征，采集均值为 {r['seconds_mean']:.2f} 秒/图，CUDA 峰值分配 {r['collection']['peak_cuda_memory_MiB']/1024:.2f} GiB。12 个轻量头在 CPU 上共享同一缓存，各自记录的训练用时合计 {r['train_seconds']:.1f} 秒。</p>
{table(['策略','估计秒 / 图','生成次数 / 图','分割次数 / 图','特征前向 / 图'],
[[NAMES[m],*[f"{s[k]:.2f}" for k in ('seconds','gen','seg','features')]] for m,s in methods.items()])}
<p class="muted">按开发集上每种策略需要的生成、特征和分割步骤加总缓存计时，未计入模型加载、PCA、数据搬运、调度和决策头等开销。全保留策略在回放中仍遍历候选，部署时可以直接跳过。这些数值不等同于独立实测的在线端到端延迟。</p>{para('timing')}</section>
<section id="next"><h2>下一步建议</h2>{para('next')}
<details><summary>复核范围和统计方法</summary><p>已从原始掩码和 COCO 标注重新计算 550 张图所有候选的交集与并集。已核验缓存、预处理文件和 12 份权重的 SHA-256，并用本地推理接口重放全部冻结模型，逐项核对校准网格与开发集 600 次选择。</p>
<p>按图片配对重采样 {DRAWS:,} 次（种子 {SEED}），每次在相同的 50 个有放回图像索引上分别重算各个种子的 cIoU，再取跨种子差值均值的 2.5% 和 97.5% 分位数。区间以当前 3 个训练种子、固定候选和历史开发集为条件，未校正多重比较。原训练脚本的区间为逐种子 2,000 次重采样，两者口径不同。</p></details>
<p class="muted">本地明细见同目录 by_image.csv、by_method.csv、by_seed.csv、candidates.csv 和 results.json。</p></section></main>
<script type="application/json" id="payload">{safe_json(viewer)}</script><script>{JS}</script></body></html>"""
    (out/'report.html').write_text(doc,encoding='utf-8')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    args=parser.parse_args()
    result=analysis(args.run)
    html_report(args.run,result,cases(args.run))
    print('Analysis:',args.run/'analysis/report.html')
    for m,v in result['methods'].items():
        print(m,round(v['ciou'],3),delta(v,'keep'),delta(v,'rule'),v['fallbacks'])
