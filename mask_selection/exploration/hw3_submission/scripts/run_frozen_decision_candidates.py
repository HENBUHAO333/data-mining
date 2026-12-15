#!/usr/bin/env python3
"""Collect a no-GT shared candidate pool for frozen Decision Agent replay."""
import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEGAGENT = ROOT.parents[1] / "runtime/segagent"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--model", required=True)
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--img-root", required=True)
parser.add_argument("--json", required=True)
parser.add_argument("--indices", required=True)
parser.add_argument("--out-dir", required=True)
parser.add_argument("--seed", type=int, default=20261210)
parser.add_argument("--gpu", default="0")
parser.add_argument("--resume", action="store_true")
cli = parser.parse_args()

os.environ["CUDA_VISIBLE_DEVICES"] = cli.gpu
out_dir = Path(cli.out_dir).resolve()
tmp_dir = out_dir / "tmp_images"
tmp_dir.mkdir(parents=True, exist_ok=True)
os.environ["VIS_DIR"] = str(tmp_dir)
for path in (SEGAGENT / "evaltools", SEGAGENT,
             SEGAGENT / "third_party" / "SimpleClick"):
    sys.path.insert(0, str(path))

import torch  # noqa: E402
import transformers  # noqa: E402
from config import get_config  # noqa: E402
from model_loader import load_model  # noqa: E402
from refcocog_eval import REFCOCOG_EVAL, convert_mask_to_coco_format  # noqa: E402
from evaltools.first_click_candidates import generate_first_click_candidates  # noqa: E402
from evaltools.first_click_qwen import make_apply_action, make_generate  # noqa: E402
from evaltools.prm_k1_runtime import parse_qwen_click  # noqa: E402
from evaltools.run_journal import RunJournal, atomic_json, file_hash, sample_hash  # noqa: E402

raw_indices = json.loads(Path(cli.indices).read_text())
indices = raw_indices["indices"] if isinstance(raw_indices, dict) else raw_indices
if (not isinstance(indices, list) or not indices or len(indices) != len(set(indices))
        or any(isinstance(i, bool) or not isinstance(i, int) or i < 0 for i in indices)):
    raise SystemExit("indices must be a nonempty list of distinct nonnegative integers")
annotation_rows = json.loads(Path(cli.json).read_text())["data"]
if len(annotation_rows) != 12 or any(row["gt_ann"].get("segmentation") is not None
                                     for row in annotation_rows):
    raise SystemExit("Expected exactly 12 no-GT annotation rows")

sys.argv = [sys.argv[0], "NoBRS", "--model", cli.model, "--img", cli.img_root,
            "--json", cli.json, "--checkpoint", cli.checkpoint,
            "--config-path", str(SEGAGENT / "third_party" / "SimpleClick" / "config.yml"),
            "--no_use_mask_module", "--use_previous_mask", "1", "--n-clicks", "1",
            "--seg_model", "simple_click", "--grounding_model", "qwen-full", "--gpus", "0"]
args = get_config()
args.device = torch.device("cuda:0")
args.target_iou = max(0.8, args.target_iou)

model_dir = Path(cli.model)
shards = sorted(model_dir.glob("model-*-of-*.safetensors"))
if not shards:
    raise SystemExit("No model safetensors shards found")
annotation_path = Path(cli.json)
code_files = [Path(__file__), SEGAGENT / "evaltools/first_click_candidates.py",
              SEGAGENT / "evaltools/first_click_qwen.py", SEGAGENT / "evaltools/model_loader.py",
              SEGAGENT / "evaltools/prm_k1_runtime.py", SEGAGENT / "evaltools/refcocog_eval.py",
              SEGAGENT / "evaltools/run_journal.py",
              SEGAGENT / "third_party/SimpleClick/isegm/inference/utils.py"]
identity = {
    "version": 1, "experiment": "frozen_decision_agent_heldout_pool",
    "annotation_sha256": file_hash(annotation_path), "indices": indices,
    "options": {key: value for key, value in sorted(vars(cli).items())
                 if key not in ("resume", "gpu")},
    "code_sha256": {str(path): file_hash(path) for path in code_files},
    "checkpoint_sha256": file_hash(cli.checkpoint),
    "model_shards": {path.name: {"size": path.stat().st_size, "mtime_ns": path.stat().st_mtime_ns}
                     for path in shards},
    "versions": {"python": platform.python_version(), "torch": torch.__version__,
                 "transformers": transformers.__version__, "cuda": torch.version.cuda},
}
journal = RunJournal(out_dir / "sample_journal", identity, resume=cli.resume)

load_start = time.perf_counter()
segmenter, grounding = load_model(args)
load_seconds = time.perf_counter() - load_start
evaluator = REFCOCOG_EVAL(grounding, segmenter, args)
evaluator.root_path = cli.img_root
samples = evaluator.load_annotations(cli.json)
if max(indices) >= len(samples):
    raise SystemExit("sample index is out of range")
if any(samples[index].get("gt_mask") is not None for index in indices):
    raise SystemExit("refusing to run: input contains a non-null GT mask")

records, restored = [], 0
torch.cuda.reset_peak_memory_stats()
loop_start = time.perf_counter()
try:
    for done, index in enumerate(indices, start=1):
        sample = samples[index]
        fingerprint = sample_hash(sample)
        saved = journal.load(index, fingerprint)
        if saved is not None:
            records.append(saved)
            restored += 1
            continue
        height, width, image_path = sample["height"], sample["width"], sample["img_path"]
        prompt_inputs = {"img_path": image_path, "caption": list(sample["caption"])}
        empty = torch.zeros((1, height, width), dtype=torch.uint8)
        image = segmenter.image_process(img_path=image_path)
        sample_start = time.perf_counter()
        with torch.no_grad():
            candidates, summary = generate_first_click_candidates(
                num_candidates=4,
                generate=make_generate(grounding, prompt_inputs, image_path, empty,
                                       strategy="sample", temperature=1.0, top_p=0.9,
                                       seed=cli.seed + index * 10, exclusion_dir=str(tmp_dir),
                                       height=height, width=width),
                parse_action=lambda raw: parse_qwen_click(raw, height, width),
                apply_action=make_apply_action(segmenter, image, height, width),
                copy_mask=lambda mask: mask.detach().cpu().clone(),
                encode_mask=convert_mask_to_coco_format,
            )
        sample_seconds = time.perf_counter() - sample_start
        record = {
            "index": index, "image_id": int(annotation_rows[index]["image_name"]),
            "img_path": image_path, "caption": list(sample["caption"]),
            "height": height, "width": width, "pred_list": candidates,
            "collection_summary": summary, "sample_wall_seconds": sample_seconds,
        }
        journal.commit(index, fingerprint, record)
        records.append(record)
        print(f"[{done}/{len(indices)}] index {index}: valid={summary['valid']}/4 "
              f"distinct={summary['distinct_clicks']} {sample_seconds:.1f}s", flush=True)
finally:
    journal.close()

loop_seconds = time.perf_counter() - loop_start
atomic_json(out_dir / "results.json", records)
atomic_json(out_dir / "run_summary.json", {
    "samples": len(records), "restored_from_journal": restored,
    "model_load_seconds": load_seconds, "loop_seconds_this_process": loop_seconds,
    "actual_candidate_generation_calls": sum(r["collection_summary"]["model_calls"] for r in records),
    "actual_simpleclick_calls": sum(r["collection_summary"]["segmentation_calls"] for r in records),
    "peak_cuda_memory_MiB": torch.cuda.max_memory_allocated() / 2**20,
    "gpu_name": torch.cuda.get_device_name(0), "candidate_count_per_image": 4,
})
print(f"wrote {out_dir / 'results.json'} ({len(records)} samples, {restored} restored)")
