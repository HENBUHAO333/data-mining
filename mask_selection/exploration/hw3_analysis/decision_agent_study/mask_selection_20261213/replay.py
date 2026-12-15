"""Replay the optional policy using precomputed masks. No annotations or IoU inputs."""
from collections import Counter
import numpy as np
from experiment import OUT, CACHE, SOURCE, MaskSelectionAgent, old, sha, require, atomic_json, read, plan
from segment import original
from policy import choose


def replay():
    ids = {}
    models = {}
    for k in range(1,6):
        path = OUT/f'mask_fold{k}.npz'
        models[k] = MaskSelectionAgent(path)
        with np.load(path,allow_pickle=False) as f:
            for iid in f['test_ids']:
                require(iid not in ids,'Repeated image')
                ids[int(iid)] = k
    picks = {int(r['image_id']):r for r in old.rows(OUT/'decisions91.csv')}
    counts = Counter()
    for row in plan():
        iid = row['image_id']
        rec = read(SOURCE/f'collection/records/{iid}.json')['candidates']
        old_masks = original(iid)
        # Unchanged examples use the prior baseline cache. Active pairs use one device.
        if iid in picks:
            with np.load(CACHE/f'predictions/{iid}.npz',allow_pickle=False) as f:
                a,b = f['masks'][:2]
            cmd = {'coords':row['boxes'][0]['point'], 'is_positive':True}
            target = b if int(picks[iid]['mask_B']) else a
        else:
            a = old_masks[0]
            b = target = old_masks[row['first_alt']]
            cmd = rec[row['first_alt']]['click'] if row['first_alt'] else None
        calls = []
        def segment(click):
            require(click==cmd, 'Unexpected model prompt')
            calls.append(click)
            return b
        # If an image has no box pairs, the branch must never invoke the agent.
        out = choose(models.get(ids.get(iid)),a,rec,segment)
        require(len(calls)==int(cmd is not None), 'Unexpected call count')
        require(np.array_equal(out.mask,target),'Policy output mismatch')
        if iid in picks:
            require(out.candidate==row['boxes'][0]['candidate'] and
                    abs(out.decision.score-float(picks[iid]['mask_gain_pp']))<1e-7, 'Box mismatch')
        else:
            require(out.decision is None,'Unexpected selection')
        counts[out.source]+=1
    require(counts==dict(existing_click=301, no_box=8, box=37, retained=54), 'Route count mismatch')
    result=dict(verified=sum(counts.values()),counts=dict(counts),adapter=sha(OUT.parents[2]/'mask_selection_20261213/policy.py'),
                decisions=sha(OUT/'decisions91.csv'))
    atomic_json(OUT/'policy_check.json',result)
    print(result)


if __name__=='__main__':
    replay()
