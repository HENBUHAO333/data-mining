#!/usr/bin/env python3
"""Generate several first-click candidates per expression (GPU; no ground truth).

Writes a per-sample journal and ``candidates.json`` to a new output directory.
Score the result offline with ``scripts/eval_first_click_candidates.py``.

Example:
  python scripts/run_first_click_candidates.py \
    --model /workspace/segagent/assets/segagent_qwen_runtime \
    --checkpoint /workspace/segagent/assets/simpleclick/cocolvis_vit_large.pth \
    --img-root /workspace/segagent/data/images \
    --json '/workspace/segagent/data/sample_lists/refcoco+_val_hw3_100.json' \
    --indices results/first_click_miss_indices.json \
    --out-dir /workspace/segagent/runs/first_click_sample_k8_YYYYMMDD \
    --strategy sample --num-candidates 8 --score-candidates
"""
import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEGAGENT = ROOT.parents[1] / 'runtime/segagent'

parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
parser.add_argument('--model', required=True, help='writable runtime copy of the SegAgent-Qwen model')
parser.add_argument('--checkpoint', required=True, help='SimpleClick cocolvis_vit_large.pth')
parser.add_argument('--img-root', required=True, help='directory containing mscoco/images/train2014/')
parser.add_argument('--json', required=True, help='annotation subset in the SegAgent format')
parser.add_argument('--indices', required=True,
                    help='JSON list of expanded-expression indices, or an object with an "indices" list')
parser.add_argument('--out-dir', required=True, help='new output directory (or the same one with --resume)')
parser.add_argument('--strategy', choices=('sample', 'exclude'), required=True)
parser.add_argument('--num-candidates', type=int, default=8, help='including the greedy baseline candidate')
parser.add_argument('--temperature', type=float, default=1.0, help='sample strategy only')
parser.add_argument('--top-p', type=float, default=0.9, help='sample strategy only')
parser.add_argument('--seed', type=int, default=20261123, help='base seed; candidate i uses seed + i')
parser.add_argument('--score-candidates', action='store_true',
                    help='one extra greedy model call per distinct candidate to record its Current IOU')
parser.add_argument('--gpu', default='0')
parser.add_argument('--resume', action='store_true')
cli = parser.parse_args()

if cli.num_candidates < 1:
    parser.error('--num-candidates must be positive')
if cli.strategy == 'exclude' and (cli.temperature != 1.0 or cli.top_p != 0.9):
    parser.error('--temperature/--top-p apply only to --strategy sample')

os.environ['CUDA_VISIBLE_DEVICES'] = cli.gpu
out_dir = Path(cli.out_dir).resolve()
tmp_dir = out_dir / 'tmp_images'
tmp_dir.mkdir(parents=True, exist_ok=True)
os.environ['VIS_DIR'] = str(tmp_dir)  # the Qwen adapter writes transient overlays here

for path in (SEGAGENT / 'evaltools', SEGAGENT, SEGAGENT / 'third_party' / 'SimpleClick'):
    sys.path.insert(0, str(path))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import transformers  # noqa: E402

from config import get_config  # noqa: E402
from model_loader import load_model  # noqa: E402
from refcocog_eval import REFCOCOG_EVAL, convert_mask_to_coco_format  # noqa: E402
from evaltools.eval_result_iou import _parse_model_iou  # noqa: E402
from evaltools.first_click_candidates import generate_first_click_candidates  # noqa: E402
from evaltools.first_click_qwen import make_apply_action, make_generate, make_score  # noqa: E402
from evaltools.prm_k1_runtime import parse_qwen_click  # noqa: E402
from evaltools.run_journal import RunJournal, atomic_json, file_hash, sample_hash  # noqa: E402

raw_indices = json.loads(Path(cli.indices).read_text())
indices = raw_indices['indices'] if isinstance(raw_indices, dict) else raw_indices
if (not isinstance(indices, list) or not indices
        or any(isinstance(i, bool) or not isinstance(i, int) or i < 0 for i in indices)
        or len(set(indices)) != len(indices)):
    raise SystemExit('--indices must be a non-empty list of distinct nonnegative integers')

# Reuse the evaluation entry's argument parser so model loading matches run_eval.sh.
sys.argv = [sys.argv[0], 'NoBRS', '--model', cli.model, '--img', cli.img_root, '--json', cli.json,
            '--checkpoint', cli.checkpoint,
            '--config-path', str(SEGAGENT / 'third_party' / 'SimpleClick' / 'config.yml'),
            '--no_use_mask_module', '--use_previous_mask', '1', '--n-clicks', '1',
            '--seg_model', 'simple_click', '--grounding_model', 'qwen-full', '--gpus', '0']
args = get_config()
args.device = torch.device('cuda:0')
args.target_iou = max(0.8, args.target_iou)

model_dir = Path(cli.model)
code_files = [Path(__file__), SEGAGENT / 'evaltools/first_click_candidates.py',
              SEGAGENT / 'evaltools/first_click_qwen.py', SEGAGENT / 'evaltools/model_loader.py',
              SEGAGENT / 'evaltools/prm_k1_runtime.py', SEGAGENT / 'evaltools/refcocog_eval.py',
              SEGAGENT / 'third_party/SimpleClick/isegm/inference/utils.py',
              model_dir / 'tokenization_qwen.py', model_dir / 'modeling_qwen.py',
              model_dir / 'generation_config.json']
shards = sorted(model_dir.glob('model-*-of-*.safetensors'))
if not shards:
    raise SystemExit('No model safetensors shards found')
identity = {
    'version': 1,
    'experiment': 'first_click_candidates',
    'annotation_sha256': file_hash(cli.json),
    'indices': indices,
    'options': {k: v for k, v in sorted(vars(cli).items()) if k not in ('resume', 'gpu')},
    'code_sha256': {str(p): file_hash(p) for p in code_files},
    'checkpoint_sha256': file_hash(cli.checkpoint),
    'model_shards': {p.name: {'size': p.stat().st_size, 'mtime_ns': p.stat().st_mtime_ns} for p in shards},
    'versions': {'python': platform.python_version(), 'torch': torch.__version__,
                 'transformers': transformers.__version__, 'cuda': torch.version.cuda},
}
journal = RunJournal(out_dir / 'sample_journal', identity, resume=cli.resume)

load_start = time.perf_counter()
segmenter, grounding = load_model(args)
load_seconds = time.perf_counter() - load_start
evaluator = REFCOCOG_EVAL(grounding, segmenter, args)
evaluator.root_path = cli.img_root
samples = evaluator.load_annotations(cli.json)
if max(indices) >= len(samples):
    raise SystemExit(f'index {max(indices)} out of range for {len(samples)} expanded samples')

records, restored = [], 0
torch.cuda.reset_peak_memory_stats()
loop_start = time.perf_counter()
try:
    for done, index in enumerate(indices, start=1):
        sample = samples[index]
        fingerprint = sample_hash(sample)
        record = journal.load(index, fingerprint)
        if record is not None:
            restored += 1
            records.append(record)
            continue
        height, width = sample['height'], sample['width']
        image_path = sample['img_path']
        # Only the image path and expression reach the model and segmenter.
        prompt_inputs = {'img_path': image_path, 'caption': list(sample['caption'])}
        empty = torch.zeros((1, height, width), dtype=torch.uint8)
        image = segmenter.image_process(img_path=image_path)
        sample_start = time.perf_counter()
        with torch.no_grad():
            candidates, summary = generate_first_click_candidates(
                num_candidates=cli.num_candidates,
                generate=make_generate(grounding, prompt_inputs, image_path, empty,
                                       strategy=cli.strategy, temperature=cli.temperature,
                                       top_p=cli.top_p, seed=cli.seed, exclusion_dir=str(tmp_dir),
                                       height=height, width=width),
                parse_action=lambda raw: parse_qwen_click(raw, height, width),
                apply_action=make_apply_action(segmenter, image, height, width),
                copy_mask=lambda m: m.detach().cpu().clone(),
                encode_mask=convert_mask_to_coco_format,
                score=make_score(grounding, prompt_inputs, image_path) if cli.score_candidates else None,
                parse_score=(lambda raw: _parse_model_iou({'outputs': raw})) if cli.score_candidates else None)
        summary['wall_seconds'] = time.perf_counter() - sample_start
        record = {'index': index, 'img_path': image_path, 'caption': list(sample['caption']),
                  'height': height, 'width': width, 'strategy': cli.strategy,
                  'pred_list': candidates, 'first_click_candidates': summary}
        journal.commit(index, fingerprint, record)
        records.append(record)
        print(f'[{done}/{len(indices)}] index {index}: {summary["valid"]} valid, '
              f'{summary["distinct_clicks"]} distinct, {summary["wall_seconds"]:.1f}s', flush=True)
finally:
    journal.close()

loop_seconds = time.perf_counter() - loop_start
atomic_json(out_dir / 'candidates.json', records)
atomic_json(out_dir / 'run_summary.json', {
    'samples': len(records), 'restored_from_journal': restored,
    'model_load_seconds': load_seconds, 'loop_seconds_this_process': loop_seconds,
    'peak_cuda_memory_MiB': torch.cuda.max_memory_allocated() / 2**20,
    'gpu_name': torch.cuda.get_device_name(0)})
print(f'wrote {out_dir / "candidates.json"} ({len(records)} samples, {restored} restored)')
