"""Train on frozen SimpleClick outputs and evaluate on image-disjoint folds."""
from pathlib import Path
import hashlib
import json
import sys
import time

import numpy as np
import scipy
from scipy.optimize import minimize
from scipy.special import expit

from agent import MaskSelectionAgent, NAMES, PRE, VERSION, encode, subset
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'box_recovery_20261213'))
import crossfit as old
from segment import BATCH, SOURCE, OUT as CACHE, read, sha, require, atomic_json, plan
from diagnose_candidates import BOX
from score import stats, export, iou

OUT = BATCH/'runs/mask_selection_train_20261213a'
GEOM = CACHE/'crossfit'
METHODS = ('mask', 'rank')
PROTOCOL = HERE/'PROTOCOL_CN.md'


def load_pair_inputs(row):
    iid = row['image_id']
    path = CACHE/f'predictions/{iid}.npz'
    info = read(path.with_suffix('.json'))
    require(info['image_id'] == iid and sha(path)==info['sha256'], 'Corrupted mask cache')
    with np.load(path, allow_pickle=False) as f:
        masks, times = f['masks'], f['seconds']
    require(masks.shape==(1+len(row['boxes']), row['h'], row['w']), 'Mask shape')
    require(times.shape==(len(masks),) and (times>0).all(), 'Timing')
    record = read(SOURCE/f'collection/records/{iid}.json')
    require(record['split']=='train' and record['image_id']==iid, 'Invalid split')
    for k, proposal in enumerate(row['boxes'], 1):
        box, = BOX.findall(record['candidates'][proposal['candidate']]['outputs'])
        raw = masks[0], masks[k], row['greedy'], proposal['point'], list(map(int, box))
        yield (iid,k), raw, float(times[k])


def extract():
    # This phase never loads GT or any table containing labels.
    items = read(CACHE/'plan.json')
    require(items == plan(), 'Training input changed')
    digest = hashlib.sha256(json.dumps(items,sort_keys=True).encode()).hexdigest()
    require(read(CACHE/'complete.json')['plan']==digest, 'Inconsistent source')
    values, keys, seconds, times = [], [], [], []
    for row in items:
        if not row['boxes']:
            continue
        for key, raw, cost in load_pair_inputs(row):
            start = time.perf_counter()
            feat = encode(*raw)
            times.append(time.perf_counter()-start)
            values.append(feat)
            keys.append(key)
            seconds.append(cost)
    x = np.asarray(values)
    require(x.shape==(463,len(NAMES['mask'])) and len(set(keys))==463, 'Coverage')
    ids = np.array([key[0] for key in keys])
    require(len(np.unique(ids))==344 and PRE==old.FEATURES, 'Input mismatch')
    np.savez_compressed(OUT/'features.npz', x=x, names=NAMES['mask'], keys=keys,
                        segment_seconds=seconds, encode_seconds=times)
    print('Features', x.shape, 'images', len(set(ids)), 'seconds', round(sum(times),2),flush=True)
    return x, keys, ids, np.array(seconds), np.array(times)


def fit_rank(x, delta, ids):
    _, inv, counts = np.unique(ids, return_inverse=True, return_counts=True)
    base = 1./counts[inv]
    mean = np.average(x, axis=0, weights=base)
    sd = np.sqrt(np.average((x-mean)**2, axis=0, weights=base))
    sd[sd<1e-8] = 1.
    design = np.column_stack(((x-mean)/sd, np.ones(len(x))))
    weights = base*np.abs(delta)
    weights *= len(counts)/weights.sum()
    sign = np.sign(delta)
    def objective(coef):
        margin = sign * (design @ coef)
        loss = weights @ np.logaddexp(0., -margin)+.5*(coef[:-1]@coef[:-1])
        grad = design.T @ (-sign * weights * expit(-margin))
        grad[:-1] += coef[:-1]
        return loss, grad
    fit = minimize(objective, np.zeros(design.shape[1]), jac=True, method='L-BFGS-B',
                   options={'maxiter':800, 'ftol':1e-12})
    require(fit.success,str(fit.message))
    return dict(mean=mean, sd=sd, coef=fit.x, mu=np.empty(0))


def fit_checkpoint(method, fold, x, gain, ids, train, test):
    data = subset(x, method)
    fit_x, fit_y, fit_ids = data[train], gain[train], ids[train]
    start = time.perf_counter()
    if method == 'mask':
        _, scores, params = old.predict(fit_x, fit_y, fit_ids, data[test])
    else:
        params = fit_rank(fit_x, fit_y, fit_ids)
        scores = ((data[test]-params['mean'])/params['sd'])@params['coef'][:-1]+params['coef'][-1]
    fit_time = time.perf_counter()-start
    tag = 'full_train' if not fold else f'fold{fold}'
    ckpt = OUT/f'{method}_{tag}.npz'
    np.savez(ckpt, **params, names=NAMES[method], method=method, version=VERSION, scope=tag,
             train_ids=np.unique(fit_ids), test_ids=np.unique(ids[test]), protocol=sha(PROTOCOL))
    saved = MaskSelectionAgent(ckpt)
    require(np.allclose(scores, saved.score(x[test]), rtol=1e-9, atol=1e-9), 'Checkpoint reload')
    return scores, dict(file=ckpt.name, sha256=sha(ckpt), seconds=fit_time)


def crossfit(x, keys, ids, gain):
    geo = read(GEOM/'summary.json')
    cached = old.rows(GEOM/'scores463.csv')
    require(keys==[(int(r['image_id']), int(r['box_index'])) for r in cached], 'Wrong baseline order')
    geo_scores = np.array([float(r['pred_gain_pp']) for r in cached])
    which = np.zeros(len(x), dtype=int)
    estimates = {name:np.full(len(x), np.nan) for name in METHODS}
    jobs = []
    for job in geo['jobs']:
        k = job['fold']
        checkpoint = GEOM/f'fold{k}.npz'
        require(sha(checkpoint)==job['sha256'], 'Previous model checksum')
        with np.load(checkpoint, allow_pickle=False) as f:
            test = np.isin(ids, f['test_ids'])
            train = ~test
            require(set(ids[train])==set(f['train_ids']) and set(ids[test])==set(f['test_ids'])
                    and not which[test].any(), 'Cross-fold contamination')
            z = (x[test,:len(PRE)]-f['mean'])/f['sd']
            pred = np.exp(old.log_softmax(z @ f['coef'][:-1]+f['coef'][-1], axis=1)) @ f['mu']
            require(np.allclose(pred,geo_scores[test],atol=1e-7,rtol=1e-7), 'Geometry mismatch')
        which[test] = k
        info = dict(fold=k, train_images=len(set(ids[train])), test_images=len(set(ids[test])),
                    train_pairs=int(train.sum()), test_pairs=int(test.sum()))
        for method in METHODS:
            estimates[method][test], info[method] = fit_checkpoint(method,k,x,gain,ids,train,test)
        jobs.append(info)
    require(which.tolist()==[int(r['fold']) for r in cached] and (which>0).all(), 'Fold coverage')
    require(all(np.isfinite(v).all() for v in estimates.values()), 'Missing predictions')
    estimates['geo'] = geo_scores
    exports = {}
    for method in METHODS:
        # The final fit is for future inference only. No evaluation uses these weights.
        _, exports[method] = fit_checkpoint(method,0,x,gain,ids,which>0,which==0)
    return estimates, which, jobs, exports


def evaluate(x, keys, ids, times, feat_times):
    labels = old.rows(CACHE/'all_centers.csv')
    require(keys==[(int(r['image_id']),int(r['box_index'])) for r in labels], 'Label misalignment')
    gain = np.array([float(r['gain_pp']) for r in labels])
    require(np.isfinite(gain).all() and np.allclose(gain,[float(r['actual_gain_pp'])
            for r in old.rows(GEOM/'scores463.csv')]), 'Gain cache mismatch')
    scores, folds, jobs, full_models = crossfit(x,keys,ids,gain)
    varying = x[:,NAMES['mask'].index('overlap')]<1.
    choices = {m: (s>0) & (varying if m in METHODS else True) for m,s in scores.items()}
    index = {key:j for j,key in enumerate(keys)}
    all_scores = []
    for j,(iid,k) in enumerate(keys):
        r = dict(image_id=iid, box_index=k, fold=int(folds[j]), same_mask=int(not varying[j]),
                 geo_gain_pp=scores['geo'][j], mask_gain_pp=scores['mask'][j], rank_score=scores['rank'][j],
                 geo_B=int(choices['geo'][j]), mask_B=int(choices['mask'][j]), rank_B=int(choices['rank'][j]),
                 actual_gain_pp=gain[j], segment_seconds=times[j], encode_seconds=feat_times[j])
        all_scores.append(r)
    controls = {int(v['image_id']):v for v in old.rows(GEOM/'decisions91.csv')}
    decisions, records, all_images = [], [], []
    for r in old.rows(CACHE/'train400.csv'):
        iid = int(r['image_id'])
        primary = bool(int(r['uses_box']))
        a = int(r['baseline_inter']), int(r['baseline_union'])
        b = int(r['after_inter']), int(r['after_union'])
        row = dict(iid=iid, primary=primary, base=a, always=b, fold=0)
        for name in choices:
            row[name] = a
        require(primary==(iid in controls), 'Primary image mismatch')
        if primary:
            j = index[(iid,1)]
            require(int(labels[j]['is_primary_first'])==1 and abs(gain[j]-100*(iou(b)-iou(a)))<1e-7,
                    'Primary score mismatch')
            require(int(controls[iid]['accept'])==choices['geo'][j], 'Previous decision mismatch')
            row['fold'] = int(folds[j])
            decision = dict(**all_scores[j], caption=r['caption'], A_iou=100*iou(a), B_iou=100*iou(b),
                            mask_overlap=x[j,NAMES['mask'].index('overlap')], A_inter=a[0], A_union=a[1],
                            B_inter=b[0], B_union=b[1])
            for name in choices:
                row[name] = b if choices[name][j] else a
                decision[name+'_realized_pp'] = float(gain[j]) if choices[name][j] else 0.
            decisions.append(decision)
        else:
            require(a==b,'Control changed')
        records.append(row)
        all_images.append(dict(image_id=iid, active=int(primary), **{
            name+'_iou':100*iou(row[name]) for name in ('base','always','geo','mask','rank')}))
    active = [r for r in records if r['primary']]
    require(len(active)==len(decisions)==91 and len({r['iid'] for r in records})==len(records)==400,
            'Unexpected population')
    export(OUT/'scores463.csv',all_scores)
    export(OUT/'decisions91.csv',decisions)
    export(OUT/'policy400.csv',all_images)
    def summary(group, name):
        v = stats(group,'base',name)
        changes = [100*(iou(r[name])-iou(r['base'])) for r in group]
        v['severe'] = sum(1 for g in changes if g< -10)
        v['missed_help'] = sum(1 for r in group if iou(r['always'])>iou(r['base'])+.01000000001)-v['help']
        return v
    results = {}
    for name in ('base','always','geo','mask','rank'):
        def selects(d):
            return name=='always' or (name!='base' and bool(d[name+'_B']))
        accepted = [d for d in decisions if selects(d)]
        calls = accepted if name in ('geo','base') else decisions
        result = dict(accepted=len(accepted), calls=len(calls),
                      segment_seconds=sum(float(d['segment_seconds']) for d in calls),
                      primary=summary(active,name), all400=summary(records,name))
        if name in METHODS:
            result.update(versus_geo=stats(active,'geo',name), all400_versus_geo=stats(records,'geo',name),
                          rescued_vs_geo=sum(1 for d in accepted if d['actual_gain_pp']>1 and not d['geo_B']),
                          avoided_severe_vs_geo=sum(1 for d in decisions if d['actual_gain_pp']< -10
                                                    and d['geo_B'] and not selects(d)),
                          new_severe_vs_geo=sum(1 for d in accepted if d['actual_gain_pp']< -10 and not d['geo_B']))
        results[name] = result
    for job in jobs:
        k = job['fold']
        group = [r for r in active if r['fold']==k]
        job['primary'] = {m:summary(group,m) for m in ('geo','mask','rank')}
        for m in job['primary']:
            job['primary'][m]['accepted'] = sum(d[m+'_B'] for d in decisions if d['fold']==k)
    baseline = read(GEOM/'summary.json')
    for scope, prev in [('primary','policy91'),('all400','policy400')]:
        require(abs(results['geo'][scope]['after_ciou']-baseline[prev]['after_ciou'])<1e-8,'Baseline drift')
    result = dict(scope='Training-only grouped out-of-fold predictions. No held-out test claimed.',
                  versions=dict(numpy=np.__version__,scipy=scipy.__version__,python=sys.version.split()[0]),
                  inputs={p.name:sha(p) for p in (PROTOCOL,Path(__file__),HERE/'agent.py',
                      CACHE/'plan.json',CACHE/'all_centers.csv',CACHE/'train400.csv',GEOM/'summary.json',
                      HERE.parent/'box_recovery_20261213/crossfit.py', HERE.parent/'box_recovery_20261213/score.py')},
                  n_images=len(set(ids)), n_pairs=len(keys), n_identical=int((~varying).sum()),
                  primary=91, bootstrap_draws=10000, seed=old.SEED, features=NAMES, checkpoints=jobs,
                  final_research_models=full_models, methods=results)
    atomic_json(OUT/'results.json', result)
    for name, v in results.items():
        q = v['primary']
        print(name, 'picked',v['accepted'],'ciou',round(q['after_ciou'],4),'95%',q['ciou_ci95'],
              'win, harm, severe',q['help'],q['harm'],q['severe'],'400',round(v['all400']['after_ciou'],4))
    return result


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    evaluate(*extract())
