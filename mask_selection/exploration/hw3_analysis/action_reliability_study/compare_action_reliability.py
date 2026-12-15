#!/usr/bin/env python3
"""Offline paired scoring; ground truth is read only by this local evaluator."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from pycocotools import mask as mask_utils


def decode(seg, height, width):
    if seg is None:
        return np.zeros((height, width), dtype=bool)
    encoded = ({"counts": seg["counts"].encode("utf-8"), "size": seg["size"]}
               if isinstance(seg.get("counts"), str) else seg)
    return mask_utils.decode(encoded).astype(bool)


def iou_counts(pred, gt):
    return int(np.logical_and(pred, gt).sum()), int(np.logical_or(pred, gt).sum())


def chosen_mask(arm):
    chosen = arm.get("selected_candidate")
    if chosen is None:
        return None, None
    for candidate in arm["pred_list"]:
        if candidate["candidate"] == chosen:
            return candidate, candidate.get("mask")
    raise ValueError(f"selected candidate {chosen} is missing")


def evaluate(results, annotation):
    rows_gt = annotation["data"]
    if len(results) != len(rows_gt):
        raise ValueError(f"sample count mismatch: results={len(results)} GT={len(rows_gt)}")
    per_sample = []
    for result, gt_row in zip(results, rows_gt):
        image_id = int(gt_row["image_name"])
        if int(Path(result["img_path"]).stem.split("_")[-1]) != image_id:
            raise ValueError(f"image mismatch at index {result['index']}")
        if result["caption"] != gt_row["gt_ann"]["caption"]:
            raise ValueError(f"caption mismatch at index {result['index']}")
        h, w = int(result["height"]), int(result["width"])
        if (h, w) != (int(gt_row["height"]), int(gt_row["width"])):
            raise ValueError(f"dimension mismatch at index {result['index']}")
        gt = decode(gt_row["gt_ann"]["segmentation"], h, w)
        sample = {"index": result["index"], "image_id": image_id, "caption": result["caption"][0]}
        for arm_name in ("baseline", "guarded"):
            arm = result[arm_name]
            candidate, encoded_mask = chosen_mask(arm)
            prediction = decode(encoded_mask, h, w)
            inter, union = iou_counts(prediction, gt)
            sample[f"{arm_name}_iou"] = inter / union if union else 1.0
            sample[f"{arm_name}_selected_candidate"] = arm.get("selected_candidate")
            sample[f"{arm_name}_selected_score"] = candidate.get("self_score") if candidate else None
            sample[f"{arm_name}_valid_unique"] = sum(
                bool(c.get("valid")) and c.get("duplicate_of") is None and c.get("mask") is not None
                for c in arm["pred_list"])
        per_sample.append(sample)

    summaries = {}
    for arm_name in ("baseline", "guarded"):
        vals = [row[f"{arm_name}_iou"] for row in per_sample]
        intersections, unions = 0, 0
        for result, gt_row in zip(results, rows_gt):
            _, encoded_mask = chosen_mask(result[arm_name])
            pred = decode(encoded_mask, int(result["height"]), int(result["width"]))
            gt = decode(gt_row["gt_ann"]["segmentation"], int(result["height"]), int(result["width"]))
            inter, union = iou_counts(pred, gt)
            intersections += inter
            unions += union
        summaries[arm_name] = {
            "cIoU": intersections / unions if unions else 1.0,
            "mean_IoU": float(np.mean(vals)),
            "hits_IoU_ge_0.5": sum(value >= 0.5 for value in vals),
            "mean_unique_valid_candidates": float(np.mean(
                [row[f"{arm_name}_valid_unique"] for row in per_sample])),
            "usable_candidate_slots_rate": sum(row[f"{arm_name}_valid_unique"]
                                                for row in per_sample) / (len(results) * 4),
        }

    retry_summary = {
        "triggered": sum(r["guarded"]["retry_summary"]["triggered"] for r in results),
        "succeeded": sum(r["guarded"]["retry_summary"]["succeeded"] for r in results),
        "model_calls": sum(r["guarded"]["retry_summary"]["model_calls"] for r in results),
        "segmentation_calls": sum(r["guarded"]["retry_summary"]["segmentation_calls"] for r in results),
        "score_calls": sum(r["guarded"]["retry_summary"]["score_calls"] for r in results),
        "by_reason": {},
    }
    reasons = ("invalid_action", "duplicate_click", "near_duplicate_mask")
    for reason in reasons:
        retry_summary["by_reason"][reason] = {
            key: sum(r["guarded"]["retry_summary"]["by_reason"][reason][key] for r in results)
            for key in ("triggered", "succeeded")
        }
    initial_model_calls = sum(r["baseline"]["initial_summary"]["model_calls"] for r in results)
    initial_seg_calls = sum(r["baseline"]["initial_summary"]["segmentation_calls"] for r in results)
    retry_summary["incremental_compute"] = {
        "shared_initial_model_calls": initial_model_calls,
        "guarded_total_model_calls": initial_model_calls + retry_summary["model_calls"] + retry_summary["score_calls"],
        "shared_initial_simpleclick_calls": initial_seg_calls,
        "guarded_total_simpleclick_calls": initial_seg_calls + retry_summary["segmentation_calls"],
        "added_seconds_for_retry_generation_segment_score": sum(
            sum(r["guarded"]["retry_summary"]["seconds"].values()) for r in results
        ),
    }
    differences = [r["guarded_iou"] - r["baseline_iou"] for r in per_sample]
    summary = {
        "samples": len(per_sample), "threshold": 0.5,
        "selection_rule": "highest valid Qwen Current IOU; first valid unique candidate fallback",
        "arms": summaries, "guarded_retry": retry_summary,
        "paired_delta": {
            "mean_IoU_points": float(np.mean(differences) * 100),
            "wins": sum(x > 0 for x in differences), "ties": sum(x == 0 for x in differences),
            "losses": sum(x < 0 for x in differences),
            "descriptive_only_small_n": True,
        },
    }
    return summary, per_sample


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("ground_truth", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".csv").exists():
        raise SystemExit("refusing to overwrite an existing output file")
    results = json.loads(args.results.read_text())
    annotation = json.loads(args.ground_truth.read_text())
    summary, rows = evaluate(results, annotation)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    with args.output.with_suffix(".csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
