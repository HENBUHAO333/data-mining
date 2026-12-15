"""Replay each held-out decision from masks, check all cached labels, and time CPU selection."""
import time
from collections import defaultdict

import numpy as np
from experiment import (OUT, GEOM, CACHE, BATCH, METHODS, HERE, PROTOCOL, read, old, sha,
                        load_pair_inputs, MaskSelectionAgent, require, atomic_json, export, plan)
from analyze_run import decode_coco


def verify():
    results = read(OUT/'results.json')
    require(results['inputs']['PROTOCOL_CN.md']==sha(PROTOCOL)
            and results['inputs']['agent.py']==sha(HERE/'agent.py'), 'Changed definitions')
    scores = {(int(d['image_id']), int(d['box_index'])):d for d in old.rows(OUT/'scores463.csv')}
    decisions = {int(d['image_id']): d for d in old.rows(OUT/'decisions91.csv')}
    labs = read(BATCH/'data/offline_labels.json')
    inputs = plan()
    ids = {r['image_id'] for r in inputs if r['boxes']}
    require(len(ids)==344 and len(scores)==463 and len(decisions)==91, 'Wrong counts')
    owners = {}
    agents = {}
    for job in results['checkpoints']:
        fold = job['fold']
        with np.load(GEOM/f'fold{fold}.npz', allow_pickle=False) as ref:
            left, right = set(ref['train_ids']), set(ref['test_ids'])
        require(not left & right and left|right==ids and not set(owners)&right,'Split overlap')
        owners.update({int(i):fold for i in right})
        for m in METHODS:
            path = OUT/job[m]['file']
            require(sha(path)==job[m]['sha256'],'Checkpoint mismatch')
            with np.load(path, allow_pickle=False) as f:
                require(set(f['train_ids'])==left and set(f['test_ids'])==right,'Wrong training IDs')
                require(str(f['protocol'])==sha(PROTOCOL),'Protocol mismatch')
            agents[m,fold] = MaskSelectionAgent(path)
    require(set(owners)==ids,'Missing fold')
    for m in METHODS:
        path = OUT/results['final_research_models'][m]['file']
        require(sha(path)==results['final_research_models'][m]['sha256'],'Wrong final weights')
        with np.load(path, allow_pickle=False) as f:
            require(set(f['train_ids'])==ids and not f['test_ids'].size, 'Invalid final scope')
        require(MaskSelectionAgent(path).scope=='full_train','Invalid full model')
    durations = []
    totals = defaultdict(lambda:np.zeros(2, dtype=np.int64))
    counted = set()
    for row in inputs:
        if not row['boxes']:
            continue
        iid = row['image_id']
        fold = owners[iid]
        gt = decode_coco(labs[str(iid)]['segmentation'])
        for key, args, split_sec in load_pair_inputs(row):
            sample = scores[key]
            require(int(sample['fold'])==fold,'Training leakage')
            counted.add(key)
            a, b, greedy, point, box = args
            # Check supervision after candidate masks have been generated.
            counts = {s:np.array([np.count_nonzero(mask & gt), np.count_nonzero(mask | gt)])
                      for s,mask in [('A',a),('B',b)]}
            delta = 100*(counts['B'][0]/counts['B'][1]-counts['A'][0]/counts['A'][1])
            require(abs(delta-float(sample['actual_gain_pp']))<1.e-7, 'Gain mismatch')
            primary = key[1]==1 and iid in decisions
            if primary:
                totals['base'] += counts['A']
                totals['always'] += counts['B']
                totals['geo'] += counts['B' if int(sample['geo_B']) else 'A']
                timing = dict(image_id=iid, fold=fold, previous_segment_seconds=split_sec)
            for method in METHODS:
                agent = agents[method,fold]
                start = time.perf_counter()
                selected, dec = agent.select(a,b,greedy,point,box)
                elapsed = time.perf_counter()-start
                pred = float(sample['mask_gain_pp' if method=='mask' else 'rank_score'])
                require(abs(dec.score-pred)<1.e-7 and (dec.choice=='B')==bool(int(sample[method+'_B'])),
                        'Replay mismatch')
                require(selected is (b if dec.choice=='B' else a),'Wrong mask')
                if primary:
                    timing[method+'_cpu_seconds'] = elapsed
                    totals[method] += counts[dec.choice]
                    require(int(decisions[iid][method+'_B'])==int(sample[method+'_B']), 'Decision drift')
            if primary:
                durations.append(timing)
    require(counted==set(scores) and len(durations)==len(decisions), 'Coverage mismatch')
    for method,v in totals.items():
        require(np.isclose(v[0]*100/v[1],results['methods'][method]['primary']['after_ciou'],atol=1.e-8,rtol=0),
                'Pooled score does not reproduce')
    # Empty A and identical masks must produce a finite score and retain A on a tie.
    for m in METHODS:
        model = agents[m,1]
        for a in [np.zeros((9,13),bool), np.ones((9,13),bool)]:
            d = model.decide(a,a.copy(),(0,0),(2,4),(0,0,1000,1000))
            require(d.choice=='A' and np.isfinite(d.score),'Identical-mask guard')
        try:
            model.decide(a, a[1:], (0,0), (1,1), (0,0,1000,1000))
        except ValueError:
            pass
        else:
            raise AssertionError('Mismatched input shape')
    times = {}
    for m in METHODS:
        t = np.array([r[m+'_cpu_seconds'] for r in durations])
        times[m] = dict(total_s=float(t.sum()), mean_ms=float(t.mean()*1000),
                        median_ms=float(np.median(t)*1000), p95_ms=float(np.quantile(t,.95)*1000))
    export(OUT/'timing91.csv',durations)
    status = dict(scores_checked=len(counted)*len(METHODS), masks_checked=len(counted),
                  inputs_checked=len(owners), primary=len(durations), cpu_times=times,
                  summary_sha=sha(OUT/'results.json'), decisions_sha=sha(OUT/'decisions91.csv'))
    atomic_json(OUT/'verified.json', status)
    print(status)


if __name__=='__main__':
    verify()
