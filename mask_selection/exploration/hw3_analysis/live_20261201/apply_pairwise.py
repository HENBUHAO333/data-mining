#!/usr/bin/env python3
"""Select first-mask candidates using a frozen pairwise linear ranker.

This inference script does not load annotations or target masks. Predictions
are saved separately; ground truth can be used later by an offline evaluator.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from train_pairwise import mask_features

p = argparse.ArgumentParser()
p.add_argument('candidates', type=Path)
p.add_argument('ranker', type=Path)
p.add_argument('image_root', type=Path)
p.add_argument('output', type=Path)
args = p.parse_args()
if args.output.exists(): raise SystemExit('Refusing to overwrite predictions')
raw = args.candidates.read_bytes()
records = json.loads(raw)
model = json.loads(args.ranker.read_text())
if model.get('feature_version') != 1: raise ValueError('Unsupported feature version')
mean = np.asarray(model['mean'], dtype=float)
scale = np.asarray(model['scale'], dtype=float)
coef = np.asarray(model['coef'], dtype=float)
if mean.shape != scale.shape or coef.shape != mean.shape or np.any(scale <= 0):
    raise ValueError('Invalid model dimensions or scaling')
results = []
for rec in records:
    img = np.asarray(Image.open(args.image_root / Path(rec['img_path']).name).convert('RGB'))
    if img.shape[:2] != (rec['height'], rec['width']): raise ValueError('Image size mismatch')
    cands = [c for c in rec['pred_list'] if c['valid'] and c['duplicate_of'] is None]
    if cands:
        x = np.asarray([mask_features(c, img, rec['caption'][0]) for c in cands])
        scores = ((x - mean)/scale) @ coef
        j = max(range(len(cands)), key=lambda i: (scores[i], -cands[i]['candidate']))
        chosen = cands[j]
        chosen_id, chosen_mask = chosen['candidate'], chosen['mask']
    else:
        chosen_id = chosen_mask = None
    results.append({'index': rec['index'], 'img_path': rec['img_path'], 'caption': rec['caption'],
                    'height': rec['height'], 'width': rec['width'],
                    'selected_candidate': chosen_id, 'selected_mask': chosen_mask})
args.output.write_text(json.dumps({'feature_version': 1, 'candidates_sha256': hashlib.sha256(raw).hexdigest(),
                                  'predictions': results}, separators=(',',':'))+'\n')
print('Saved',len(results),'predictions without loading annotations or ground-truth masks.')
