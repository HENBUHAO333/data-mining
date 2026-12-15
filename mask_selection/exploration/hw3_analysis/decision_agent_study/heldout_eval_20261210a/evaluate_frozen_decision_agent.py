#!/usr/bin/env python3
"""Local-only GT evaluation of a frozen Decision Agent on a 12-image pool."""
import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from pycocotools import mask as mask_utils

HERE = Path(__file__).resolve().parent
DEFAULT_INPUT = HERE / "remote_payload/annotations/refcoco+_heldout_no_gt.json"
DEFAULT_GT = HERE / "local_eval/refcoco+_heldout_gt.json"
DEFAULT_MODEL = HERE / "frozen_model.json"
DEFAULT_IDS = HERE / "local_eval/sample_ids.json"


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def decode(rle, h, w):
    if not isinstance(rle, dict) or "counts" not in rle:
        raise ValueError("Expected one COCO RLE mask")
    rle = dict(rle)
    if isinstance(rle["counts"], str):
        rle["counts"] = rle["counts"].encode("ascii")
    mask = mask_utils.decode(rle)
    if mask.ndim == 3:
        if mask.shape[2] != 1:
            raise ValueError(f"Expected a single mask, got {mask.shape}")
        mask = mask[:, :, 0]
    if mask.shape != (h, w):
        raise ValueError(f"Mask shape {mask.shape} != {(h, w)}")
    return mask.astype(bool, copy=False)


def mask_stats(pred, gt):
    inter = int(np.logical_and(pred, gt).sum())
    union = int(np.logical_or(pred, gt).sum())
    return {"intersection": inter, "union": union, "iou": inter / union if union else 1.0}


def action_key(candidate):
    click = candidate.get("clicks") or {}
    return bool(click.get("is_positive")), tuple(click.get("coords", ()))


def features(record, candidate):
    """Mirror the training feature extractor, using only K=1 state + action."""
    h, w = int(record["height"]), int(record["width"])
    base = record["pred_list"][0]
    if not base.get("valid") or base.get("mask") is None or base.get("clicks") is None:
        raise ValueError("Greedy candidate must be valid and have a mask and click")
    if not candidate.get("valid") or candidate.get("clicks") is None:
        raise ValueError("Decision features require a valid parsed action")
    mask = decode(base["mask"], h, w)
    by, bx = map(int, base["clicks"]["coords"])
    cy, cx = map(int, candidate["clicks"]["coords"])
    if not (0 <= by < h and 0 <= bx < w and 0 <= cy < h and 0 <= cx < w):
        raise ValueError("Out-of-bounds click in candidate pool")
    caption = record["caption"]
    if isinstance(caption, list):
        if len(caption) != 1:
            raise ValueError("Expected one referring expression")
        caption = caption[0]
    ys, xs = np.nonzero(mask)
    n = len(xs)
    if n:
        bw = (int(xs.max()) - int(xs.min()) + 1) / w
        bh = (int(ys.max()) - int(ys.min()) + 1) / h
        fill = (n / (h * w)) / (bw * bh)
        centroid_x, centroid_y = (float(xs.mean()) + .5) / w, (float(ys.mean()) + .5) / h
    else:
        bw = bh = fill = 0.0
        centroid_x = centroid_y = .5
    words = re.findall(r"[a-z]+", caption.lower())
    word_set = set(words)
    base_values = [
        w / h, n / (h * w), bw, bh, fill, centroid_x, centroid_y,
        cx / w, cy / h, float(bool(candidate["clicks"]["is_positive"])),
        float(mask[cy, cx]), len(words),
        float(bool(word_set & {"left", "leftmost"})),
        float(bool(word_set & {"right", "rightmost"})),
        float(bool(word_set & {"top", "upper"})),
        float(bool(word_set & {"bottom", "lower"})),
        *[float(color in word_set) for color in ("red", "green", "blue", "white", "black", "yellow")],
    ]
    dx, dy = (cx - bx) / w, (cy - by) / h
    extra = [dx, dy, float(np.hypot(dx, dy)),
             float(bool(candidate["clicks"]["is_positive"])
                   != bool(base["clicks"]["is_positive"]))]
    return np.asarray(base_values + extra, dtype=float)


def predict(model, vector):
    if len(vector) != len(model["feature_names"]):
        raise ValueError("Frozen feature count does not match model artifact")
    mean = np.asarray(model["scaler_mean"], dtype=float)
    scale = np.asarray(model["scaler_scale"], dtype=float)
    coef = np.asarray(model["coefficients"], dtype=float)
    return float(((vector - mean) / scale) @ coef + float(model["intercept"]))


def aggregate(rows):
    inter = sum(r["intersection"] for r in rows)
    union = sum(r["union"] for r in rows)
    ious = [r["iou"] for r in rows]
    return {"n_images": len(rows), "cIoU_pct": 100 * inter / union if union else 100.0,
            "mean_IoU_pct": 100 * float(np.mean(ious)),
            "iou_at_least_0_5": sum(i >= .5 for i in ious),
            "intersection": inter, "union": union}


def ranks(values):
    values = np.asarray(values, dtype=float)
    order = np.argsort(values, kind="mergesort")
    ranked = np.empty(len(order), dtype=float)
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and values[order[j]] == values[order[i]]:
            j += 1
        ranked[order[i:j]] = (i + j - 1) / 2 + 1
        i = j
    return ranked


def spearman(x, y):
    if len(x) < 2 or np.std(x) == 0 or np.std(y) == 0:
        return None
    return float(np.corrcoef(ranks(x), ranks(y))[0, 1])


def bootstrap_ci(base_rows, policy_rows, seed=20261210, draws=10000):
    rng = np.random.default_rng(seed)
    deltas = np.empty(draws, dtype=float)
    n = len(base_rows)
    for i in range(draws):
        idx = rng.integers(0, n, size=n)
        deltas[i] = aggregate([policy_rows[j] for j in idx])["cIoU_pct"] - aggregate(
            [base_rows[j] for j in idx])["cIoU_pct"]
    return [float(x) for x in np.quantile(deltas, [.025, .975])]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--predictions", required=True, type=Path)
    ap.add_argument("--output", type=Path, default=HERE / "results/heldout_evaluation.json")
    ap.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    ap.add_argument("--gt", type=Path, default=DEFAULT_GT)
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--ids", type=Path, default=DEFAULT_IDS)
    ap.add_argument("--run-summary", type=Path)
    args = ap.parse_args()

    predictions = json.loads(args.predictions.read_text())
    runtime_input = json.loads(args.input.read_text())["data"]
    gt_rows = json.loads(args.gt.read_text())["data"]
    sample_ids = json.loads(args.ids.read_text())
    model = json.loads(args.model.read_text())
    expected_ids = [int(x["image_id"]) for x in sample_ids["samples"]]
    gt_by_id = {int(r["image_name"]): r for r in gt_rows}
    if len(predictions) != len(runtime_input) or len(predictions) != len(expected_ids) or len(gt_rows) != len(expected_ids):
        raise ValueError("Expected aligned prediction, no-GT, and local-GT rows")
    if any(r["gt_ann"].get("segmentation") is not None for r in runtime_input):
        raise ValueError("GT leaked into remote/model input")

    names = ("greedy_k1", "first_valid_unique", "frozen_decision_agent", "offline_oracle")
    policies = {name: [] for name in names}
    details, prediction_targets = [], []
    logical_costs = {name: {"generation_calls": 0, "simpleclick_calls": 0, "restarts": 0}
                     for name in names if name != "offline_oracle"}
    physical_generation = physical_simpleclick = 0
    threshold = float(model["threshold_predicted_delta_iou"])
    for idx, (rec, ann, image_id) in enumerate(zip(predictions, runtime_input, expected_ids)):
        if int(rec.get("index", idx)) != idx or int(ann["image_name"]) != image_id:
            raise ValueError(f"Row alignment failed at index {idx}")
        if int(rec.get("image_id", image_id)) != image_id:
            raise ValueError(f"Prediction image ID mismatch at row {idx}")
        caption = ann["gt_ann"]["caption"][0]
        if rec.get("caption") != [caption]:
            raise ValueError(f"Caption mismatch at image {image_id}")
        gt_row = gt_by_id.get(image_id)
        if not gt_row or gt_row["gt_ann"]["caption"] != [caption]:
            raise ValueError(f"Missing matching local GT for image {image_id}")
        h, w = int(rec["height"]), int(rec["width"])
        gt = decode(gt_row["gt_ann"]["segmentation"], h, w)
        candidates = rec.get("pred_list", [])
        if len(candidates) != 4 or [c.get("candidate") for c in candidates] != [0, 1, 2, 3]:
            raise ValueError(f"Expected four ordered candidates for image {image_id}")
        summary = rec.get("collection_summary", {})
        physical_generation += int(summary.get("model_calls", 0))
        physical_simpleclick += int(summary.get("segmentation_calls", 0))
        if not candidates[0].get("valid") or candidates[0].get("mask") is None:
            raise ValueError(f"Greedy K=1 output invalid for image {image_id}")

        candidate_metrics = {}
        seen = {action_key(candidates[0])}
        valid_unique = []
        for pos, c in enumerate(candidates):
            if not c.get("valid") or c.get("mask") is None or c.get("clicks") is None:
                continue
            key = action_key(c)
            if pos and (c.get("duplicate_of") is not None or key in seen):
                continue
            if pos:
                seen.add(key)
            candidate_metrics[int(c["candidate"])] = mask_stats(decode(c["mask"], h, w), gt)
            valid_unique.append(c)

        base_metrics = candidate_metrics[0]
        first_valid = None
        learned = None
        inspected_rule = 0
        inspected_learned = 0
        pred_gains, true_gains = [], []
        for c in candidates[1:]:
            if first_valid is None:
                inspected_rule += 1
            if learned is None:
                inspected_learned += 1
            if not c.get("valid") or c.get("mask") is None or c.get("clicks") is None:
                continue
            key = action_key(c)
            prior_keys = {action_key(x) for x in candidates[:int(c["candidate"])]
                          if x.get("valid") and x.get("clicks")}
            if c.get("duplicate_of") is not None or key in prior_keys:
                continue
            if first_valid is None:
                first_valid = c
            gain_prediction = predict(model, features(rec, c))
            actual_gain = candidate_metrics[int(c["candidate"])]["iou"] - base_metrics["iou"]
            pred_gains.append(gain_prediction)
            true_gains.append(actual_gain)
            prediction_targets.append({"image_id": image_id, "candidate": int(c["candidate"]),
                                       "predicted_gain": gain_prediction, "actual_gain": actual_gain})
            if learned is None and gain_prediction > threshold:
                learned = c

        choices = {
            "greedy_k1": candidates[0],
            "first_valid_unique": first_valid or candidates[0],
            "frozen_decision_agent": learned or candidates[0],
            "offline_oracle": max(valid_unique, key=lambda c: candidate_metrics[int(c["candidate"])]["iou"]),
        }
        for name, chosen in choices.items():
            policies[name].append(candidate_metrics[int(chosen["candidate"])])
        for name, chosen, inspected in (
            ("first_valid_unique", first_valid, inspected_rule),
            ("frozen_decision_agent", learned, inspected_learned),
        ):
            logical_costs[name]["generation_calls"] += 1 + inspected
            logical_costs[name]["simpleclick_calls"] += 1 + int(chosen is not None)
            logical_costs[name]["restarts"] += int(chosen is not None)
        logical_costs["greedy_k1"]["generation_calls"] += 1
        logical_costs["greedy_k1"]["simpleclick_calls"] += 1
        details.append({"image_id": image_id,
                        "first_valid_candidate": None if first_valid is None else int(first_valid["candidate"]),
                        "learned_candidate": None if learned is None else int(learned["candidate"]),
                        "candidate_predicted_gains": pred_gains,
                        "candidate_actual_gains": true_gains,
                        "baseline_iou": base_metrics["iou"]})

    metrics = {name: aggregate(rows) for name, rows in policies.items()}
    pred_values = [r["predicted_gain"] for r in prediction_targets]
    actual_values = [r["actual_gain"] for r in prediction_targets]
    abs_errors = [abs(a - b) for a, b in zip(pred_values, actual_values)]
    run_summary = json.loads(args.run_summary.read_text()) if args.run_summary else None
    pool_cost = {
        "generation_calls": physical_generation, "simpleclick_calls": physical_simpleclick,
        "note": "All ordered candidates were materialized for post-hoc paired replay; this is not online policy runtime cost."}
    if run_summary:
        pool_cost["measured_loop_seconds"] = run_summary.get("loop_seconds_this_process")
        pool_cost["gpu_name"] = run_summary.get("gpu_name")
    result = {
        "experiment": "frozen_decision_agent_heldout_feasibility_20261210a",
        "scope": "Descriptive 12-image feasibility check; no retraining or threshold tuning.",
        "model_sha256": sha(args.model), "threshold_predicted_delta_iou": threshold,
        "n_images": len(expected_ids), "image_ids": expected_ids,
        "metrics": metrics,
        "frozen_decision_agent_minus_greedy_ciou_bootstrap_95_pp": bootstrap_ci(
            policies["greedy_k1"], policies["frozen_decision_agent"]),
        "decision_model": {"n_valid_unique_actions": len(prediction_targets),
                           "gain_mae": float(np.mean(abs_errors)) if abs_errors else None,
                           "gain_spearman": spearman(pred_values, actual_values)},
        "simulated_policy_prefix_costs": logical_costs,
        "actual_shared_candidate_pool_cost": pool_cost,
        "source_sha256": {"predictions": sha(args.predictions), "no_gt_input": sha(args.input),
                          "local_gt": sha(args.gt), "sample_manifest": sha(args.ids),
                          "frozen_model": sha(args.model),
                          "run_summary": sha(args.run_summary) if args.run_summary else None},
        "per_image": details, "action_predictions": prediction_targets,
        "limitations": ["Only 12 images; descriptive estimates, not a final significance claim.",
                        "Shared-pool replay does not measure online wall-clock savings.",
                        "The exploratory 50-image development result was negative; this check cannot erase that result."],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"metrics": metrics,
                      "ciou_ci_pp": result["frozen_decision_agent_minus_greedy_ciou_bootstrap_95_pp"],
                      "model_fit": result["decision_model"],
                      "actual_pool_cost": result["actual_shared_candidate_pool_cost"]}, indent=2))


if __name__ == "__main__":
    main()
