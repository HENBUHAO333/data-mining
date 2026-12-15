#!/usr/bin/env python3
"""Paired GPU pilot: existing candidates vs one-retry/mask-dedup guard.

The runner receives only image/caption metadata (GT segmentation must be null).
It generates the initial candidates once, then evaluates both policies from
those exact shared outputs. At most one prompted retry is made per alternative.
"""
import argparse
import copy
import json
import os
import platform
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEGAGENT = ROOT.parents[1] / "runtime/segagent"

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--model", required=True)
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--img-root", required=True)
parser.add_argument("--json", required=True)
parser.add_argument("--indices", required=True)
parser.add_argument("--out-dir", required=True)
parser.add_argument("--seed", type=int, default=20261209)
parser.add_argument("--mask-duplicate-iou", type=float, default=0.99)
parser.add_argument("--gpu", default="0")
parser.add_argument("--resume", action="store_true")
cli = parser.parse_args()
if not 0.0 < cli.mask_duplicate_iou <= 1.0:
    parser.error("--mask-duplicate-iou must be in (0, 1]")

os.environ["CUDA_VISIBLE_DEVICES"] = cli.gpu
out_dir = Path(cli.out_dir).resolve()
tmp_dir = out_dir / "tmp_images"
tmp_dir.mkdir(parents=True, exist_ok=True)
os.environ["VIS_DIR"] = str(tmp_dir)
for path in (SEGAGENT / "evaltools", SEGAGENT,
             SEGAGENT / "third_party" / "SimpleClick"):
    sys.path.insert(0, str(path))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import transformers  # noqa: E402
from pycocotools import mask as mask_utils  # noqa: E402

from config import get_config  # noqa: E402
from model_loader import load_model  # noqa: E402
from refcocog_eval import REFCOCOG_EVAL, convert_mask_to_coco_format  # noqa: E402
from evaltools.eval_result_iou import _parse_model_iou  # noqa: E402
from evaltools.first_click_candidates import (  # noqa: E402
    generate_first_click_candidates,
    select_by_self_score,
)
from evaltools.first_click_qwen import make_apply_action, make_generate, make_score  # noqa: E402
from evaltools.prm_k1_runtime import parse_qwen_click  # noqa: E402
from evaltools.run_journal import RunJournal, atomic_json, file_hash, sample_hash  # noqa: E402


def decode_rle(rle, height, width):
    if rle is None:
        return np.zeros((height, width), dtype=bool)
    encoded = ({"counts": rle["counts"].encode("utf-8"), "size": rle["size"]}
               if isinstance(rle.get("counts"), str) else rle)
    return mask_utils.decode(encoded).astype(bool)


def mask_iou(left, right):
    union = np.logical_or(left, right).sum()
    return float(np.logical_and(left, right).sum() / union) if union else 1.0


def choose_unique(candidates):
    unique = [c for c in candidates
              if c.get("valid") and c.get("duplicate_of") is None and c.get("mask") is not None]
    scored = [c for c in unique if isinstance(c.get("self_score"), (int, float))
              and np.isfinite(c["self_score"]) and 0 <= c["self_score"] <= 100]
    if scored:
        return max(scored, key=lambda c: (c["self_score"], -c["candidate"]))["candidate"]
    return unique[0]["candidate"] if unique else None


def add_retry_instruction(prompt, reason):
    explanations = {
        "invalid_action": "The previous response failed strict action parsing or image-bound validation.",
        "duplicate_click": "The previous response repeated an earlier click exactly.",
        "near_duplicate_mask": "The previous click produced a mask almost identical to an earlier candidate.",
    }
    note = (
        "\nThe previous candidate failed an automatic validation check. "
        + explanations[reason]
        + " Make one different, useful click for the described object. "
        "Return exactly one action and no extra text, for example: "
        "Current IOU: 0 Positive point: (250, 640). Use two integers from 0 to 999. "
        "The first coordinate is the row "
        "scaled to image height; the second is the column scaled to image width."
    )
    boundary = "<|im_end|>\n<|im_start|>assistant\n"
    if boundary not in prompt:
        raise RuntimeError("could not find the user/assistant boundary in the Qwen prompt")
    return prompt.replace(boundary, note + boundary, 1)


def build_guarded_candidates(initial, *, grounding, segmenter, image, image_path,
                             prompt_inputs, height, width, empty_mask,
                             duplicate_threshold):
    guarded = copy.deepcopy(initial)
    accepted = []
    accepted_clicks = {}
    if guarded and guarded[0].get("valid") and guarded[0].get("mask") is not None:
        first = guarded[0]
        accepted.append((first["candidate"], decode_rle(first["mask"], height, width)))
        click = first["clicks"]
        accepted_clicks[(bool(click["is_positive"]), tuple(click["coords"]))] = first["candidate"]

    counts = {
        "triggered": 0, "succeeded": 0, "model_calls": 0,
        "segmentation_calls": 0, "score_calls": 0,
        "by_reason": {key: {"triggered": 0, "succeeded": 0}
                      for key in ("invalid_action", "duplicate_click", "near_duplicate_mask")},
        "seconds": {"generate": 0.0, "segment": 0.0, "score": 0.0},
    }
    score = make_score(grounding, prompt_inputs, image_path)
    for candidate in guarded:
        if candidate["candidate"] == 0:
            continue
        reason, near_ref = None, None
        action = candidate.get("clicks")
        if not candidate.get("valid"):
            reason = "invalid_action"
        elif action is not None:
            click_key = (bool(action["is_positive"]), tuple(action["coords"]))
            if click_key in accepted_clicks:
                reason, near_ref = "duplicate_click", accepted_clicks[click_key]
        if reason is None and candidate.get("mask") is not None:
            mask = decode_rle(candidate["mask"], height, width)
            duplicates = [(idx, mask_iou(mask, prior)) for idx, prior in accepted]
            duplicates = [(idx, iou) for idx, iou in duplicates if iou >= duplicate_threshold]
            if duplicates:
                reason = "near_duplicate_mask"
                near_ref = max(duplicates, key=lambda item: (item[1], -item[0]))[0]
        if reason is None:
            if action is not None:
                accepted_clicks[(bool(action["is_positive"]), tuple(action["coords"]))] = candidate["candidate"]
            if candidate.get("mask") is not None:
                accepted.append((candidate["candidate"], decode_rle(candidate["mask"], height, width)))
            continue

        counts["triggered"] += 1
        counts["by_reason"][reason]["triggered"] += 1
        original = copy.deepcopy(candidate)
        prompt, conv = grounding.build_prompt(prompt_inputs, None)
        prompt = add_retry_instruction(prompt, reason)
        t0 = time.perf_counter()
        retry_output = grounding.generate_response(prompt, image_path, empty_mask, conv)
        generate_seconds = time.perf_counter() - t0
        counts["seconds"]["generate"] += generate_seconds
        counts["model_calls"] += 1
        retry_action = parse_qwen_click(retry_output, height, width)
        retry_meta = {
            "reason": reason, "initial_candidate": original, "outputs": retry_output,
            "accepted": False, "action_valid": retry_action is not None, "rejected_as": None,
            "seconds": {"generate": generate_seconds, "segment": 0.0, "score": 0.0},
        }
        if retry_action is None:
            retry_meta["rejected_as"] = "invalid_action"
            if near_ref is not None:
                candidate["duplicate_of"] = near_ref
        else:
            retry_key = (bool(retry_action["is_positive"]), tuple(retry_action["coords"]))
            if retry_key in accepted_clicks:
                retry_meta["rejected_as"] = "duplicate_click"
                candidate["duplicate_of"] = accepted_clicks[retry_key]
            else:
                t0 = time.perf_counter()
                predicted = make_apply_action(segmenter, image, height, width)(retry_action)
                segment_seconds = time.perf_counter() - t0
                retry_meta["seconds"]["segment"] = segment_seconds
                counts["seconds"]["segment"] += segment_seconds
                counts["segmentation_calls"] += 1
                retry_rle = convert_mask_to_coco_format(predicted)
                retry_mask = decode_rle(retry_rle, height, width)
                duplicates = [(idx, mask_iou(retry_mask, prior)) for idx, prior in accepted]
                duplicates = [(idx, iou) for idx, iou in duplicates if iou >= duplicate_threshold]
                if duplicates:
                    retry_meta["rejected_as"] = "near_duplicate_mask"
                    retry_meta["duplicate_of"] = max(duplicates, key=lambda item: (item[1], -item[0]))[0]
                    candidate["duplicate_of"] = retry_meta["duplicate_of"]
                else:
                    t0 = time.perf_counter()
                    score_raw = score(predicted)
                    score_seconds = time.perf_counter() - t0
                    parsed_score = _parse_model_iou({"outputs": score_raw})
                    retry_meta["seconds"]["score"] = score_seconds
                    counts["seconds"]["score"] += score_seconds
                    counts["score_calls"] += 1
                    candidate.update({
                        "outputs": retry_output, "clicks": retry_action, "valid": True,
                        "duplicate_of": None, "mask": retry_rle,
                        "self_score_output": score_raw,
                        "self_score": (float(parsed_score) if parsed_score is not None
                                       and 0 <= parsed_score <= 100 else None),
                        "seconds": {"generate": generate_seconds, "segment": segment_seconds,
                                    "score": score_seconds},
                        "action_source": "one_retry",
                    })
                    accepted.append((candidate["candidate"], retry_mask))
                    accepted_clicks[retry_key] = candidate["candidate"]
                    retry_meta["accepted"] = True
                    counts["succeeded"] += 1
                    counts["by_reason"][reason]["succeeded"] += 1
        candidate["retry"] = retry_meta

    return guarded, counts, choose_unique(guarded)


raw_indices = json.loads(Path(cli.indices).read_text())
indices = raw_indices["indices"] if isinstance(raw_indices, dict) else raw_indices
if (not isinstance(indices, list) or not indices or len(indices) != len(set(indices))
        or any(isinstance(i, bool) or not isinstance(i, int) or i < 0 for i in indices)):
    raise SystemExit("indices must be a nonempty list of distinct nonnegative integers")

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
code_files = [Path(__file__), SEGAGENT / "evaltools/first_click_candidates.py",
              SEGAGENT / "evaltools/first_click_qwen.py", SEGAGENT / "evaltools/model_loader.py",
              SEGAGENT / "evaltools/prm_k1_runtime.py", SEGAGENT / "evaltools/refcocog_eval.py",
              SEGAGENT / "evaltools/run_journal.py",
              SEGAGENT / "third_party/SimpleClick/isegm/inference/utils.py"]
identity = {
    "version": 1, "experiment": "action_reliability_pilot",
    "annotation_sha256": file_hash(cli.json), "indices": indices,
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
            initial, base_summary = generate_first_click_candidates(
                num_candidates=4,
                generate=make_generate(grounding, prompt_inputs, image_path, empty,
                                       strategy="sample", temperature=1.0, top_p=0.9,
                                       seed=cli.seed + index * 10, exclusion_dir=str(tmp_dir),
                                       height=height, width=width),
                parse_action=lambda raw: parse_qwen_click(raw, height, width),
                apply_action=make_apply_action(segmenter, image, height, width),
                copy_mask=lambda mask: mask.detach().cpu().clone(),
                encode_mask=convert_mask_to_coco_format,
                score=make_score(grounding, prompt_inputs, image_path),
                parse_score=lambda raw: _parse_model_iou({"outputs": raw}),
            )
            guarded, retry_summary, guarded_choice = build_guarded_candidates(
                initial, grounding=grounding, segmenter=segmenter, image=image,
                image_path=image_path, prompt_inputs=prompt_inputs, height=height,
                width=width, empty_mask=empty,
                duplicate_threshold=cli.mask_duplicate_iou)
        sample_seconds = time.perf_counter() - sample_start
        record = {
            "index": index, "img_path": image_path, "caption": list(sample["caption"]),
            "height": height, "width": width,
            "baseline": {
                "pred_list": initial, "selected_candidate": select_by_self_score(initial),
                "initial_summary": base_summary,
            },
            "guarded": {
                "pred_list": guarded, "selected_candidate": guarded_choice,
                "initial_summary": base_summary, "retry_summary": retry_summary,
                "total_model_calls": base_summary["model_calls"] + retry_summary["model_calls"]
                                    + retry_summary["score_calls"],
                "total_segmentation_calls": base_summary["segmentation_calls"]
                                            + retry_summary["segmentation_calls"],
            },
            "sample_wall_seconds": sample_seconds,
        }
        journal.commit(index, fingerprint, record)
        records.append(record)
        print(f"[{done}/{len(indices)}] index {index}: "
              f"base_valid={base_summary['valid']}/4 retries={retry_summary['triggered']} "
              f"retry_ok={retry_summary['succeeded']} {sample_seconds:.1f}s", flush=True)
finally:
    journal.close()

loop_seconds = time.perf_counter() - loop_start
atomic_json(out_dir / "results.json", records)
atomic_json(out_dir / "run_summary.json", {
    "samples": len(records), "restored_from_journal": restored,
    "model_load_seconds": load_seconds, "loop_seconds_this_process": loop_seconds,
    "peak_cuda_memory_MiB": torch.cuda.max_memory_allocated() / 2**20,
    "gpu_name": torch.cuda.get_device_name(0),
    "mask_duplicate_iou": cli.mask_duplicate_iou,
    "max_retries_per_sample": 3,
})
print(f"wrote {out_dir / 'results.json'} ({len(records)} samples, {restored} restored)")
