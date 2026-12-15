#!/usr/bin/env python3
"""Offline GT evaluation for the fixed 12-image multi-trajectory pilot.

Run on CPU. Uses only prediction masks, the no-GT pilot input, the frozen
pilot manifest, and the matching RefCOCO+ development annotations.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from pycocotools import mask as mask_utils


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PREDICTIONS = ROOT / "hw3_analysis/adaptive_budget_study/results/multi_trajectory_pilot_20261209a/candidates.json"
DEFAULT_PILOT_INPUT = ROOT / "hw3_analysis/adaptive_budget_study/pilot_bundle/refcoco+_multi_trajectory_pilot.json"
DEFAULT_PILOT_MANIFEST = ROOT / "hw3_analysis/adaptive_budget_study/pilot_bundle/pilot_manifest.json"
DEFAULT_GT = ROOT / "runpod_preparation/final_project_20261130/splits_ready/refcoco+_development.json"
DEFAULT_OUTPUT = ROOT / "hw3_analysis/adaptive_budget_study/results/multi_trajectory_pilot_20261209a/quality_evaluation.json"


def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def image_id_from_row(row):
    value = row.get("image_name", row.get("image_id"))
    if isinstance(value, int):
        return value
    text = Path(str(value)).stem
    digits = "".join(c for c in text if c.isdigit())
    return int(digits[-6:]) if digits else None


def decode_mask(rle, height, width):
    if not isinstance(rle, dict) or "counts" not in rle:
        raise ValueError("Expected a COCO RLE mask")
    normalized = dict(rle)
    if isinstance(normalized["counts"], str):
        normalized["counts"] = normalized["counts"].encode("ascii")
    decoded = mask_utils.decode(normalized)
    if decoded.ndim == 3:
        if decoded.shape[2] != 1:
            raise ValueError(f"Expected one mask, got shape {decoded.shape}")
        decoded = decoded[:, :, 0]
    if decoded.shape != (height, width):
        raise ValueError(f"Mask shape {decoded.shape} does not match {(height, width)}")
    return decoded.astype(bool, copy=False)


def mask_stats(pred, gt):
    intersection = int(np.logical_and(pred, gt).sum())
    union = int(np.logical_or(pred, gt).sum())
    return {"intersection": intersection, "union": union,
            "iou": intersection / union if union else 1.0}


def aggregate(rows):
    intersection = sum(row["intersection"] for row in rows)
    union = sum(row["union"] for row in rows)
    ious = [row["iou"] for row in rows]
    return {"n": len(rows), "cIoU_pct": 100 * intersection / union if union else 100.0,
            "mean_IoU_pct": 100 * float(np.mean(ious)) if ious else None,
            "intersection": intersection, "union": union}


def spearman(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) < 2 or np.std(x) == 0 or np.std(y) == 0:
        return None
    # Average ranks for ties, with no SciPy dependency.
    def ranks(a):
        order = np.argsort(a, kind="mergesort")
        result = np.empty(len(a), dtype=float)
        i = 0
        while i < len(order):
            j = i + 1
            while j < len(order) and a[order[j]] == a[order[i]]:
                j += 1
            result[order[i:j]] = (i + j - 1) / 2 + 1
            i = j
        return result
    return float(np.corrcoef(ranks(x), ranks(y))[0, 1])


def bootstrap_delta(base_by_image, method_by_image, *, seed=20261209, n_boot=10000):
    """Image-cluster bootstrap; keeps all three K2 repetitions per image."""
    n = len(base_by_image)
    rng = np.random.default_rng(seed)
    ciou_deltas, miou_deltas = [], []
    for _ in range(n_boot):
        indices = rng.integers(0, n, size=n)
        b_rows = [r for i in indices for r in base_by_image[i]]
        m_rows = [r for i in indices for r in method_by_image[i]]
        b = aggregate(b_rows)
        m = aggregate(m_rows)
        ciou_deltas.append(m["cIoU_pct"] - b["cIoU_pct"])
        miou_deltas.append(m["mean_IoU_pct"] - b["mean_IoU_pct"])
    def interval(values):
        lo, hi = np.percentile(values, [2.5, 97.5])
        return [float(lo), float(hi)]
    return {"cIoU_delta_95pct_interval_pp": interval(ciou_deltas),
            "mean_IoU_delta_95pct_interval_pp": interval(miou_deltas),
            "bootstrap_replicates": n_boot, "unit": "image cluster"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--predictions", type=Path, default=DEFAULT_PREDICTIONS)
    p.add_argument("--pilot-input", type=Path, default=DEFAULT_PILOT_INPUT)
    p.add_argument("--pilot-manifest", type=Path, default=DEFAULT_PILOT_MANIFEST)
    p.add_argument("--gt-annotations", type=Path, default=DEFAULT_GT)
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = p.parse_args()
    if args.output.exists():
        raise SystemExit(f"Refusing to overwrite {args.output}")

    predictions = json.loads(args.predictions.read_text())
    pilot_input = json.loads(args.pilot_input.read_text())["data"]
    manifest = json.loads(args.pilot_manifest.read_text())
    gt_rows = json.loads(args.gt_annotations.read_text())["data"]
    gt_by_key = {}
    for row in gt_rows:
        image_id = image_id_from_row(row)
        ann = row.get("gt_ann", {})
        captions = ann.get("caption", [])
        if not isinstance(captions, list):
            captions = [captions]
        for caption in captions:
            gt_by_key.setdefault((image_id, caption), []).append(row)

    if not (len(predictions) == len(pilot_input) == len(manifest["samples"]) == 12):
        raise ValueError("Expected exactly 12 predictions, inputs and manifest entries")

    per_image = []
    k1_by_image, k2_by_image, k4_by_image, oracle_by_image = [], [], [], []
    all_scored_candidate_scores, all_scored_candidate_ious = [], []
    k2_rep_rows = [[], [], []]
    all_candidate_iou_deltas = []

    for i, (record, pilot_row, manifest_row) in enumerate(zip(predictions, pilot_input, manifest["samples"])):
        image_id = int(pilot_row["image_name"])
        caption = pilot_row["gt_ann"]["caption"][0]
        if record.get("index") != i or record.get("caption") != [caption]:
            raise ValueError(f"Prediction/input identity mismatch at index {i}")
        if int(manifest_row["image_id"]) != image_id or manifest_row["pilot_entry"] != i:
            raise ValueError(f"Manifest identity mismatch at index {i}")
        if pilot_row["gt_ann"].get("segmentation") is not None:
            raise ValueError("Pilot input unexpectedly contains a GT mask")
        matches = gt_by_key.get((image_id, caption), [])
        if len(matches) != 1:
            raise ValueError(f"Expected one matching GT row for {image_id}/{caption!r}; found {len(matches)}")
        gt_row = matches[0]
        gt_ann = gt_row["gt_ann"]
        h, w = int(record["height"]), int(record["width"])
        if (int(gt_row["height"]), int(gt_row["width"])) != (h, w):
            raise ValueError(f"Image dimensions differ for {image_id}")
        if gt_ann.get("segmentation") is None:
            raise ValueError(f"Missing GT segmentation for {image_id}")
        gt = decode_mask(gt_ann["segmentation"], h, w)

        candidates = record["pred_list"]
        if len(candidates) != 4 or [c.get("candidate") for c in candidates] != [0, 1, 2, 3]:
            raise ValueError(f"Expected K=4 candidates for {image_id}")
        distinct = []
        click_to_first = {}
        for candidate in candidates:
            if not candidate.get("valid"):
                continue
            click = (bool(candidate["clicks"]["is_positive"]), tuple(candidate["clicks"]["coords"]))
            if click not in click_to_first:
                click_to_first[click] = candidate["candidate"]
                pred = decode_mask(candidate["mask"], h, w)
                candidate["quality"] = mask_stats(pred, gt)
                distinct.append(candidate)
            else:
                candidate["quality"] = candidates[click_to_first[click]].get("quality")
        greedy = candidates[0]
        if not greedy.get("valid") or greedy.get("quality") is None:
            raise ValueError(f"Greedy candidate invalid at index {i}")
        greedy_stats = greedy["quality"]
        k1_by_image.append([greedy_stats])

        # K=2: three independently drawn alternatives, each paired with the
        # shared greedy click. Selection uses model self-score only.
        per_seed = []
        for r, alternative in enumerate(candidates[1:]):
            chosen = greedy
            if alternative.get("valid") and alternative.get("quality") is not None:
                alt_click = (bool(alternative["clicks"]["is_positive"]), tuple(alternative["clicks"]["coords"]))
                greedy_click = (bool(greedy["clicks"]["is_positive"]), tuple(greedy["clicks"]["coords"]))
                if (alt_click != greedy_click and isinstance(alternative.get("self_score"), (int, float))
                        and isinstance(greedy.get("self_score"), (int, float))
                        and alternative["self_score"] > greedy["self_score"]):
                    chosen = alternative
            stats = chosen["quality"]
            row = {**stats, "image_id": image_id, "replicate": r + 1,
                   "selected_candidate": chosen["candidate"]}
            per_seed.append(row)
            k2_rep_rows[r].append(row)
        k2_by_image.append(per_seed)

        # K=4 self-score selector; duplicate clicks are excluded and ties favor
        # the earlier candidate (therefore the greedy candidate on a tie).
        scored = [c for c in distinct if isinstance(c.get("self_score"), (int, float))]
        selected_k4 = (max(scored, key=lambda c: (float(c["self_score"],), -c["candidate"]))
                       if scored else greedy)
        k4_stats = selected_k4["quality"]
        k4_by_image.append([{**k4_stats, "image_id": image_id,
                             "selected_candidate": selected_k4["candidate"]}])

        oracle = max(distinct, key=lambda c: (c["quality"]["iou"], -c["candidate"]))
        oracle_stats = oracle["quality"]
        oracle_by_image.append([{**oracle_stats, "image_id": image_id,
                                 "selected_candidate": oracle["candidate"]}])

        for candidate in distinct:
            if isinstance(candidate.get("self_score"), (int, float)):
                all_scored_candidate_scores.append(float(candidate["self_score"]))
                all_scored_candidate_ious.append(float(candidate["quality"]["iou"]))
        all_candidate_iou_deltas.extend(
            float(c["quality"]["iou"] - greedy_stats["iou"])
            for c in candidates[1:] if c.get("valid") and c.get("quality") is not None
        )

        per_image.append({
            "image_id": image_id,
            "caption": caption,
            "gt_source": str(args.gt_annotations),
            "matching_gt_rows": len(matches),
            "greedy": {"iou_pct": 100 * greedy_stats["iou"], "intersection": greedy_stats["intersection"],
                       "union": greedy_stats["union"], "self_score": greedy.get("self_score")},
            "k2_three_replicates": [{"candidate": row["selected_candidate"], "iou_pct": 100 * row["iou"]}
                                     for row in per_seed],
            "k4_self_score": {"candidate": selected_k4["candidate"], "iou_pct": 100 * k4_stats["iou"],
                              "self_score": selected_k4.get("self_score")},
            "gt_oracle_upper_bound": {"candidate": oracle["candidate"], "iou_pct": 100 * oracle_stats["iou"]},
            "candidate_ious_pct": [None if c.get("quality") is None else 100 * c["quality"]["iou"]
                                   for c in candidates],
        })

    k1_rows_repeated = [[row for _ in range(3)] for row in k1_by_image]
    # Flattening helper: bootstrap expects each image's repetitions in a flat list.
    k1_repeated = [[row[0]] * 3 for row in k1_by_image]
    k2_boot = bootstrap_delta(k1_repeated, k2_by_image)
    k4_boot = bootstrap_delta(k1_by_image, k4_by_image)

    k2_pooled = [row for image_rows in k2_by_image for row in image_rows]
    k4_rows = [rows[0] for rows in k4_by_image]
    oracle_rows = [rows[0] for rows in oracle_by_image]
    leave_one_image_out = []
    for removed_idx, image in enumerate(per_image):
        base_k2 = [row for idx, block in enumerate(k1_repeated) if idx != removed_idx for row in block]
        method_k2 = [row for idx, block in enumerate(k2_by_image) if idx != removed_idx for row in block]
        base_k4 = [block[0] for idx, block in enumerate(k1_by_image) if idx != removed_idx]
        method_k4 = [block[0] for idx, block in enumerate(k4_by_image) if idx != removed_idx]
        leave_one_image_out.append({
            "removed_image_id": image["image_id"],
            "k2_r3_cIoU_delta_pp": aggregate(method_k2)["cIoU_pct"] - aggregate(base_k2)["cIoU_pct"],
            "k4_cIoU_delta_pp": aggregate(method_k4)["cIoU_pct"] - aggregate(base_k4)["cIoU_pct"],
        })
    report = {
        "scope": "development-set diagnostic on the 12-image technical pilot; not independent test evidence",
        "uses_gt": True,
        "training_performed": False,
        "image_split": "RefCOCO+ development subset (all 12 IDs matched the 200-image development annotation; none in heldout 300)",
        "n_images": len(per_image),
        "metrics": {
            "greedy_k1": aggregate([rows[0] for rows in k1_by_image]),
            "k2_self_score_selector_pooled_r3": aggregate(k2_pooled),
            "k2_self_score_selector_replicate_cIoU_pct": [aggregate(rows)["cIoU_pct"] for rows in k2_rep_rows],
            "k4_self_score_selector": aggregate(k4_rows),
            "gt_oracle_best_of_k4_upper_bound": aggregate(oracle_rows),
        },
        "paired_differences": {
            "k2_r3_minus_greedy": {
                "cIoU_delta_pp": aggregate(k2_pooled)["cIoU_pct"] - aggregate([r for group in k1_repeated for r in group])["cIoU_pct"],
                "mean_IoU_delta_pp": aggregate(k2_pooled)["mean_IoU_pct"] - aggregate([r for group in k1_repeated for r in group])["mean_IoU_pct"],
                **k2_boot,
            },
            "k4_self_score_minus_greedy": {
                "cIoU_delta_pp": aggregate(k4_rows)["cIoU_pct"] - aggregate([r[0] for r in k1_by_image])["cIoU_pct"],
                "mean_IoU_delta_pp": aggregate(k4_rows)["mean_IoU_pct"] - aggregate([r[0] for r in k1_by_image])["mean_IoU_pct"],
                **k4_boot,
            },
        },
        "posthoc_leave_one_image_out": {
            "note": "Exploratory sensitivity diagnostic added after the primary pilot analysis; not an independent validation.",
            "by_removed_image": leave_one_image_out,
        },
        "selection_and_scoring": {
            "k2_replicate_alt_selected": sum(row["selected_candidate"] != 0 for row in k2_pooled),
            "k2_replicate_total": len(k2_pooled),
            "k4_alt_selected": sum(row["k4_self_score"]["candidate"] != 0 for row in per_image),
            "k4_total": len(per_image),
            "distinct_scored_candidates": len(all_scored_candidate_scores),
            "spearman_self_score_vs_candidate_iou": spearman(all_scored_candidate_scores, all_scored_candidate_ious),
            "valid_alt_iou_delta_vs_greedy_mean_pp": 100 * float(np.mean(all_candidate_iou_deltas)),
            "valid_alt_iou_delta_vs_greedy_median_pp": 100 * float(np.median(all_candidate_iou_deltas)),
        },
        "per_image": per_image,
        "provenance_sha256": {"predictions": file_sha256(args.predictions),
                              "pilot_input": file_sha256(args.pilot_input),
                              "pilot_manifest": file_sha256(args.pilot_manifest),
                              "gt_annotations": file_sha256(args.gt_annotations),
                              "evaluation_script": file_sha256(__file__)},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("scope", "metrics", "paired_differences", "selection_and_scoring")},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
