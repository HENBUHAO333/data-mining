#!/usr/bin/env python3
"""Rebuild the fixed 100-expression subset from the original annotation file."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('annotation', type=Path)
parser.add_argument('output', type=Path)
parser.add_argument('--ids', type=Path, default=Path(__file__).resolve().parents[1] / 'results/sample_ids.json')
args = parser.parse_args()
raw = args.annotation.read_bytes()
selection = json.loads(args.ids.read_text())
if hashlib.sha256(raw).hexdigest() != selection['annotation_sha256']:
    raise SystemExit('Annotation SHA-256 differs from the evaluated file; check the data source.')
source = json.loads(raw)
records = []
for sample in selection['samples']:
    record = copy.deepcopy(source['data'][sample['record_index']])
    caption = record['gt_ann']['caption'][sample['caption_index']]
    image_name = f"mscoco/images/train2014/COCO_train2014_{int(record['image_name']):012d}.jpg"
    if caption != sample['caption'] or image_name != sample['image_name']:
        raise SystemExit(f"Sample identity mismatch: {sample['sample_id']}")
    record['gt_ann']['caption'] = [caption]
    records.append(record)
if args.output.exists():
    raise SystemExit(f'Refusing to overwrite {args.output}')
args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(json.dumps({'info': source['info'], 'data': records}, ensure_ascii=False), encoding='utf-8')
print(f'Wrote {len(records)} expressions to {args.output}')
