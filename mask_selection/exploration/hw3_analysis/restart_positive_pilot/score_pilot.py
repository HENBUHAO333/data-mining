#!/usr/bin/env python3
"""Score exactly the fixed ten-image development pilot; never use GT online."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent / 'restart_study'
# Keep this experiment's qwen_adapter.py ahead of the earlier restart-study
# module; score_offline.py and the runtime helpers live in STUDY.
sys.path.append(str(STUDY))
import numpy as np
from score_offline import decode
from qwen_adapter import RESTART_INSTRUCTION


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def score(predictions, annotation, prior):
    samples = annotation['data'][:10]
    rows = predictions['records']
    old = prior['records'][:10]
    if len(samples) != 10 or len(rows) != 10 or len(old) != 10:
        raise ValueError('Expected exactly ten fixed development records')
    ids = [r['image_id'] for r in rows]
    if len(set(ids)) != 10 or ids != [s['image_name'] for s in samples] or ids != [r['image_id'] for r in old]:
        raise ValueError('Image IDs or ordering do not match the fixed pilot')
    scored = []
    for r, before, sample in zip(rows, old, samples):
        h, w = sample['height'], sample['width']
        gt = decode(sample['gt_ann']['segmentation'], h, w)
        values = {}
        masks = {}
        for name in ('first', 'refine', 'restart'):
            mask = decode(r['masks'][name], h, w)
            masks[name] = mask
            inter, union = int(np.count_nonzero(mask & gt)), int(np.count_nonzero(mask | gt))
            values[name] = {'intersection': inter, 'union': union, 'iou': inter / union if union else 1.0}
        matches = {name: bool(np.array_equal(masks[name], decode(before['masks'][name], h, w)))
                   for name in ('first', 'refine')}
        scored.append({'image_id': r['image_id'], 'scores': values,
                       'initial_valid': bool(r['initial_valid']),
                       'restart_valid': bool(r['valid']['restart']),
                       'prior_restart_valid': bool(before['valid']['restart']),
                       'matches_prior_masks': matches,
                       'restart_minus_refine_iou': values['restart']['iou'] - values['refine']['iou'],
                       'cost': r['cost']})
    methods = {}
    for name in ('first', 'refine', 'restart'):
        intersections = sum(row['scores'][name]['intersection'] for row in scored)
        unions = sum(row['scores'][name]['union'] for row in scored)
        methods[name] = {'ciou': intersections / unions if unions else 1.0,
                         'mean_iou': sum(row['scores'][name]['iou'] for row in scored) / 10}
    valid = sum(row['restart_valid'] for row in scored)
    prior_valid = sum(row['prior_restart_valid'] for row in scored)
    return {'scope': 'Previously inspected 10-image development pilot; exploratory only',
            'n': 10, 'new_restart_valid_count': valid, 'prior_restart_valid_count': prior_valid,
            'feasibility_signal': valid >= 9 and valid > prior_valid,
            'prior_first_mask_matches': sum(r['matches_prior_masks']['first'] for r in scored),
            'prior_refine_mask_matches': sum(r['matches_prior_masks']['refine'] for r in scored),
            'restart_wins_over_005': sum(r['restart_minus_refine_iou'] > .05 for r in scored),
            'restart_losses_over_005': sum(r['restart_minus_refine_iou'] < -.05 for r in scored),
            'methods': methods, 'rows': scored}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predictions', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('output already exists; refusing to overwrite')
    ann = STUDY / 'samples/refcoco+_restart_development.json'
    prior = STUDY / 'dev40_predictions.json'
    payload = json.loads(args.predictions.read_text())
    old = json.loads(prior.read_text())
    if payload.get('annotation_sha256') != sha(ann) or old.get('annotation_sha256') != sha(ann):
        raise ValueError('Annotation hash mismatch')
    if not isinstance(payload.get('config_sha256'), str) or len(payload['config_sha256']) != 64:
        raise ValueError('Missing configuration fingerprint')
    config = json.loads((args.predictions.parent / 'config.json').read_text())
    digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    if digest != payload['config_sha256']:
        raise ValueError('Config fingerprint mismatch')
    if config.get('settings', {}).get('restart_instruction') != RESTART_INSTRUCTION:
        raise ValueError('Unexpected restart prompt')
    if config.get('settings', {}).get('sample_count') != 10:
        raise ValueError('Expected the fixed ten-image configuration')
    result = score(payload, json.loads(ann.read_text()), old)
    result.update({'annotation_sha256': sha(ann), 'prior_predictions_sha256': sha(prior),
                   'predictions_sha256': sha(args.predictions), 'config_sha256': payload['config_sha256']})
    with args.output.open('x') as f:
        json.dump(result, f, indent=2)
        f.write('\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'rows'}, indent=2))


if __name__ == '__main__':
    main()
