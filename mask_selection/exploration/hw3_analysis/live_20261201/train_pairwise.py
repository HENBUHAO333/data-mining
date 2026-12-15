#!/usr/bin/env python3
"""Train a small, experimental pairwise mask ranker on development images.

Ground truth is used only to label training pairs and to evaluate a fixed
image-disjoint development-validation portion. Features at inference use only
the RGB image, expression, proposed mask, click, and model self-score.
"""
import argparse
import importlib.util
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('candidate_eval', ROOT / 'hw3_submission/scripts/eval_first_click_candidates.py')
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)


def mask_features(candidate, image, caption):
    """Construct observable features only; never takes ground-truth data."""
    h, w = image.shape[:2]
    mask = ev.decode(candidate['mask'], h, w)
    ys, xs = np.nonzero(mask)
    area = len(xs)
    words = set(re.findall(r'[a-z]+', caption.lower()))
    if area:
        cx, cy = (xs.mean() + .5) / w, (ys.mean() + .5) / h
        bw, bh = (xs.max()-xs.min()+1)/w, (ys.max()-ys.min()+1)/h
        rgb = image[mask].mean(axis=0) / 255.0
    else:
        cx, cy, bw, bh = .5, .5, 0., 0.
        rgb = np.zeros(3)
    score = candidate.get('self_score')
    score_valid = isinstance(score, (int, float)) and np.isfinite(score) and 0 <= score <= 100
    value = float(score)/100 if score_valid else 0.
    click = candidate['clicks']['coords']
    red, green, blue = rgb
    color_features = [
        ('red' in words) * (red - .5*(green+blue)),
        ('green' in words) * (green - .5*(red+blue)),
        ('blue' in words) * (blue - .5*(red+green)),
        ('yellow' in words) * (.5*(red+green)-blue),
        ('white' in words) * float(rgb.mean()),
        ('black' in words) * float(1-rgb.mean()),
    ]
    return np.asarray([value, float(score_valid), area/(h*w), cx, cy, bw, bh,
                       float(red), float(green), float(blue),
                       click[1]/w, click[0]/h, float(candidate['candidate']==0),
                       ('left' in words or 'leftmost' in words) * (1-cx),
                       ('right' in words or 'rightmost' in words) * cx,
                       ('top' in words or 'upper' in words) * (1-cy),
                       ('bottom' in words or 'lower' in words) * cy,
                       *color_features], dtype=float)


def summarize(rows):
    base = np.asarray([r['greedy'] for r in rows])
    selfscore = np.asarray([r['self_score'] for r in rows])
    pairwise = np.asarray([r['pairwise'] for r in rows])
    result = {'n': len(rows)}
    for name, a in [('greedy', base), ('self_score', selfscore), ('pairwise', pairwise)]:
        result[name] = {'cIoU': float(a[:,0].sum()/a[:,1].sum()),
                        'mean_IoU': float(a[:,2].mean()), 'hits_at_50': int((a[:,2]>=.5).sum())}
    result['pairwise_vs_greedy'] = {'improved_over_one_point': int(((pairwise[:,2]-base[:,2])>.01).sum()),
                                   'degraded_over_one_point': int(((base[:,2]-pairwise[:,2])>.01).sum()),
                                   'gained_hit': int(((base[:,2]<.5)&(pairwise[:,2]>=.5)).sum()),
                                   'lost_hit': int(((base[:,2]>=.5)&(pairwise[:,2]<.5)).sum())}
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('candidates', type=Path)
    p.add_argument('annotation', type=Path)
    p.add_argument('image_root', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--seed', type=int, default=20261201)
    p.add_argument('--train-count', type=int, default=150)
    p.add_argument('--margin', type=float, default=.1)
    args = p.parse_args()
    if args.output.exists(): raise SystemExit('Refusing to overwrite output')
    records = json.loads(args.candidates.read_text())
    ann = ev.expand_annotation(args.annotation)
    ev.evaluate(records, ann, .5)  # validate image and caption identity
    if args.train_count <= 0 or args.train_count >= len(records):
        raise SystemExit('Need nonempty, disjoint train and validation partitions')
    order = np.random.default_rng(args.seed).permutation(len(records))
    train_indices, val_indices = set(order[:args.train_count]), set(order[args.train_count:])
    examples = []
    for rec in records:
        h, w = rec['height'], rec['width']
        image = np.asarray(Image.open(args.image_root / Path(rec['img_path']).name).convert('RGB'))
        if image.shape[:2] != (h, w): raise ValueError('Image dimensions do not match annotation')
        gt = ev.decode(ann[rec['index']]['gt'], h, w)
        cands = rec['pred_list']
        valid = [c for c in cands if c['valid'] and c['duplicate_of'] is None]
        features = [mask_features(c, image, rec['caption'][0]) for c in valid]
        metrics = []
        for candidate in valid:
            i, u = ev.inter_union(gt, ev.decode(candidate['mask'], h, w))
            metrics.append((i,u,ev.ratio(i,u)))
        examples.append({'rec': rec, 'valid': valid, 'features': features, 'metrics': metrics,
                         'empty': (0, int(gt.sum()), 0.)})
    pair_features, pair_labels = [], []
    for i in sorted(train_indices):
        ex = examples[i]
        for a in range(len(ex['valid'])):
            for b in range(a+1, len(ex['valid'])):
                gap = ex['metrics'][a][2] - ex['metrics'][b][2]
                if abs(gap) < args.margin: continue
                delta = ex['features'][a] - ex['features'][b]
                label = int(gap > 0)
                pair_features.extend((delta, -delta))
                pair_labels.extend((label, 1-label))
    if not pair_features: raise SystemExit('No training pairs meet the margin')
    x = np.asarray(pair_features)
    y = np.asarray(pair_labels)
    scaler = StandardScaler().fit(x)
    model = LogisticRegression(C=1.0, fit_intercept=False, max_iter=2000, random_state=args.seed)
    model.fit(scaler.transform(x), y)
    rows = []
    for i in sorted(val_indices):
        ex = examples[i]
        valid = ex['valid']
        metrics = ex['metrics']
        by_id = {c['candidate']: j for j,c in enumerate(valid)}
        greedy = by_id.get(0)
        self_choice = ev.select_by_self_score(ex['rec']['pred_list'])
        self_idx = by_id.get(self_choice)
        if valid:
            values = model.decision_function(scaler.transform(np.asarray(ex['features'])))
            rank = max(range(len(valid)), key=lambda j: (values[j], -valid[j]['candidate']))
        else:
            rank = None
        rows.append({'index': ex['rec']['index'], 'greedy': metrics[greedy] if greedy is not None else ex['empty'],
                     'self_score': metrics[self_idx] if self_idx is not None else ex['empty'],
                     'pairwise': metrics[rank] if rank is not None else ex['empty'],
                     'pairwise_choice': valid[rank]['candidate'] if rank is not None else None})
    summary = {'scope': 'First-mask only; exploratory development split, no heldout test used.',
               'seed': args.seed, 'train_images': len(train_indices), 'validation_images': len(val_indices),
               'train_pair_examples_including_reverse': len(pair_labels), 'minimum_iou_gap': args.margin,
               'features': 'self-score, relative mask/click geometry, average mask RGB, simple color/spatial word interactions, and greedy flag',
               'method': 'pairwise linear logistic ranking; StandardScaler; fixed C=1',
               'validation': summarize(rows), 'validation_rows': rows,
               'model': {'mean': scaler.mean_.tolist(), 'scale': scaler.scale_.tolist(),
                         'coef': model.coef_[0].tolist(), 'intercept': float(model.intercept_[0])}}
    args.output.write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k not in ('validation_rows','model')}, indent=2))


if __name__ == '__main__':
    main()
