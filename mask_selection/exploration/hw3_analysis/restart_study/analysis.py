"""Offline paired metrics and threshold selection; no model inference.

Rows carry pixel intersection and union for first/refine/restart, score parsed
from the refinement response, and validity/cost information. Only development
rows may be passed to choose_threshold. See PROTOCOL.md for the JSON contract.
"""
import math
import random


def ratio(pair):
    i, u = pair
    if not (0 <= i <= u):
        raise ValueError('Invalid pixel intersection/union')
    return i / u if u else 1.0


def choose(score, threshold):
    """Missing/non-finite/out-of-range score falls back to refinement.

    Score is the existing Current IOU convention, 0--100, not true IoU.
    """
    if not isinstance(score, (int, float)) or isinstance(score, bool):
        return 'refine'
    if not math.isfinite(score) or not 0 <= score <= 100:
        return 'refine'
    return 'restart' if score < threshold else 'refine'


def metrics(rows, method, threshold=None):
    if not rows:
        raise ValueError('Cannot score an empty sample set')
    chosen=[]
    for r in rows:
        if method == 'rule':
            branch = choose(r.get('self_score'), threshold)
        elif method == 'oracle':
            branch = 'restart' if ratio(r['restart']) > ratio(r['refine']) else 'refine'
        elif method in ('refine','restart'):
            branch = method
        else:
            raise ValueError('Unknown method')
        chosen.append((r, branch))
    intersections=sum(r[b][0] for r,b in chosen)
    unions=sum(r[b][1] for r,b in chosen)
    if unions == 0:
        raise ValueError('cIoU undefined: zero total union')
    first=[ratio(r['first']) for r,b in chosen]
    final=[ratio(r[b]) for r,b in chosen]
    low=sum(x<.5 for x in first)
    high=len(first)-low
    return {'n':len(rows), 'ciou':intersections/unions,
            'mean_iou':sum(final)/len(final), 'hit_rate':sum(x>=.5 for x in final)/len(final),
            'recovery_count':sum(a<.5 and b>=.5 for a,b in zip(first,final)),
            'recovery_denominator':low,
            'degradation_count':sum(a>=.5 and b<.5 for a,b in zip(first,final)),
            'degradation_denominator':high,
            'restart_count':sum(b=='restart' for r,b in chosen),
            'invalid_action_count':sum(not r['valid'][b] for r,b in chosen)}


def choose_threshold(dev_rows, candidates=(0,20,40,60,80,100)):
    """Choose max cIoU on development only; ties choose fewer restarts.

    Candidate 0 means no restart. All score-missing inputs continue refinement.
    """
    scored=[]
    for threshold in candidates:
        m=metrics(dev_rows,'rule',threshold)
        scored.append((m['ciou'], -m['restart_count'], -threshold, threshold))
    return max(scored)[-1]


def paired_bootstrap(rows, method, threshold=None, n_boot=2000, seed=20261205):
    """Image-level bootstrap: recompute aggregate intersection/union each draw."""
    ids=[r['image_id'] for r in rows]
    if len(ids)!=len(set(ids)):
        raise ValueError('Expected one expression per image')
    rng=random.Random(seed)
    diffs=[]
    for _ in range(n_boot):
        sample=[rows[rng.randrange(len(rows))] for _ in rows]
        diffs.append(metrics(sample,method,threshold)['ciou']-metrics(sample,'refine')['ciou'])
    diffs.sort()
    return [diffs[int(.025*(n_boot-1))],diffs[int(.975*(n_boot-1))]]
