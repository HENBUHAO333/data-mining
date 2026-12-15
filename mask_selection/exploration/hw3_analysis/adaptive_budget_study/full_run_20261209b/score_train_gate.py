#!/usr/bin/env python3
"""Score K=1/K=2,R=3 trajectories and fit the frozen Ridge Gate on CPU."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import sklearn
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RUN_ID = "multi_trajectory_gate_train_dev_k1_k2_r3_20261209b"
RUN_DIR = HERE / "results" / RUN_ID
PREDICTIONS = RUN_DIR / "candidates.json"
INPUT = HERE / "bundle" / "refcoco+_development_no_gt.json"
MANIFEST = HERE / "bundle" / "manifest.json"
GT_ANNOTATIONS = ROOT / "runpod_preparation/final_project_20261130/splits_ready/refcoco+_development.json"
OUT = RUN_DIR / "gate_eval"

sys.path.insert(0, str(ROOT / "hw3_analysis"))
sys.path.insert(0, str(ROOT / "../runtime/segagent"))
from adaptive_budget_study.train_binary_gate import FEATURE_NAMES, extract_features, make_first_observation
from adaptive_budget_study.evaluate_multi_trajectory_pilot_quality import decode_mask, mask_stats


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def valid_score(value):
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(float(value)) and 0 <= float(value) <= 100)


def click_key(candidate):
    click = candidate.get("clicks") or {}
    return bool(click.get("is_positive")), tuple(click.get("coords", ()))


def select_k2(greedy, alternative):
    """Frozen two-item self-score rule, with ties falling back to the greedy item."""
    if not greedy.get("valid"):
        raise ValueError("K=1 greedy baseline is invalid")
    if not alternative.get("valid") or click_key(alternative) == click_key(greedy):
        return greedy
    gscore, ascore = greedy.get("self_score"), alternative.get("self_score")
    if valid_score(ascore) and not valid_score(gscore):
        return alternative
    if valid_score(ascore) and valid_score(gscore) and float(ascore) > float(gscore):
        return alternative
    return greedy


def aggregate(rows):
    if not rows:
        raise ValueError("Cannot aggregate empty metric rows")
    intersection = sum(int(r["intersection"]) for r in rows)
    union = sum(int(r["union"]) for r in rows)
    ious = [float(r["iou"]) for r in rows]
    return {
        "n": len(rows),
        "cIoU_pct": 100.0 * intersection / union if union else 100.0,
        "mean_IoU_pct": 100.0 * float(np.mean(ious)),
        "intersection": intersection,
        "union": union,
    }


def repeated_policy_rows(image_rows, expand):
    result = []
    for row, use_k2 in zip(image_rows, expand):
        result.extend(row["k2"] if use_k2 else [row["k1"]] * 3)
    return result


def policy_cost(image_rows, expand):
    totals = {"generation_calls": 0.0, "self_score_calls": 0.0,
              "segmentation_calls": 0.0, "model_calls": 0.0}
    for row, use_k2 in zip(image_rows, expand):
        costs = row["k2_cost"] if use_k2 else [{"generation_calls": 1, "self_score_calls": 0,
                                                 "segmentation_calls": 1, "model_calls": 1}] * 3
        for cost in costs:
            for key in totals:
                totals[key] += cost[key]
    n = len(image_rows) * 3
    return {key: value / n for key, value in totals.items()}


def paired_bootstrap(base_rows, method_rows, *, seed=20261209, draws=5000):
    rng = np.random.default_rng(seed)
    n = len(base_rows)
    values = np.empty(draws, dtype=float)
    for b in range(draws):
        chosen = rng.integers(0, n, n)
        base = [metric for i in chosen for metric in base_rows[i]]
        method = [metric for i in chosen for metric in method_rows[i]]
        values[b] = aggregate(method)["cIoU_pct"] - aggregate(base)["cIoU_pct"]
    return [float(x) for x in np.quantile(values, [0.025, 0.975])]


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 2 or np.std(x) == 0 or np.std(y) == 0:
        return None

    def ranks(values):
        order = np.argsort(values, kind="mergesort")
        result = np.empty(len(values), dtype=float)
        pos = 0
        while pos < len(order):
            end = pos + 1
            while end < len(order) and values[order[end]] == values[order[pos]]:
                end += 1
            result[order[pos:end]] = (pos + end - 1) / 2 + 1
            pos = end
        return result

    return float(np.corrcoef(ranks(x), ranks(y))[0, 1])


def matched_random_gate(dev_rows, gate_expand, seed=20261209, draws=10000):
    rng = np.random.default_rng(seed)
    n, count = len(dev_rows), int(np.sum(gate_expand))
    target_calls = policy_cost(dev_rows, gate_expand)["model_calls"] * n * 3
    max_gap = max(2.0, math.ceil(target_calls * 0.01))
    base_only = np.zeros(n, dtype=bool)
    all_expanded = np.ones(n, dtype=bool)
    no_expand_calls = policy_cost(dev_rows, base_only)["model_calls"] * n * 3
    extra_calls = np.asarray([
        np.mean([c["model_calls"] for c in row["k2_cost"]]) - 1.0
        for row in dev_rows
    ])
    accepted = []
    for _ in range(draws):
        selected = np.zeros(n, dtype=bool)
        if count:
            selected[rng.choice(n, count, replace=False)] = True
        calls = no_expand_calls + float(extra_calls[selected].sum()) * 3
        if abs(calls - target_calls) <= max_gap:
            rows = repeated_policy_rows(dev_rows, selected)
            accepted.append(aggregate(rows)["cIoU_pct"])
    result = {"draws": draws, "accepted": len(accepted), "matched_expand_count": count,
              "target_total_model_calls": target_calls, "max_call_difference": max_gap,
              "available": len(accepted) >= 100}
    if result["available"]:
        result.update({"mean_ciou_pct": float(np.mean(accepted)),
                       "ciou_2_5_97_5_percentiles": [float(v) for v in np.quantile(accepted, [0.025, 0.975])]})
    return result


def main():
    if OUT.exists():
        raise SystemExit(f"Refusing to overwrite existing analysis: {OUT}")
    predictions = json.loads(PREDICTIONS.read_text())
    inputs = json.loads(INPUT.read_text())["data"]
    manifest = json.loads(MANIFEST.read_text())
    gt_doc = json.loads(GT_ANNOTATIONS.read_text())
    gt_by_key = {}
    for row in gt_doc["data"]:
        image_id = int(row["image_name"])
        for caption in row["gt_ann"]["caption"]:
            gt_by_key.setdefault((image_id, caption), []).append(row)
    if not (len(predictions) == len(inputs) == len(manifest["samples"]) == 200):
        raise ValueError("Expected 200 predictions, inputs, and frozen manifest rows")
    if len(gt_doc["data"]) != 200:
        raise ValueError("Expected exactly 200 matching development annotations")

    image_rows, feature_rows = [], []
    label_rows = []
    for i, (record, ann, sample) in enumerate(zip(predictions, inputs, manifest["samples"])):
        if ann["gt_ann"].get("segmentation") is not None:
            raise ValueError("Runtime input unexpectedly contains a GT mask")
        image_id = int(ann["image_name"])
        caption = ann["gt_ann"]["caption"][0]
        if (record.get("index") != i or sample.get("sample_index") != i
                or sample.get("image_id") != image_id or record.get("caption") != [caption]
                or int(record.get("height", -1)) != int(ann["height"])
                or int(record.get("width", -1)) != int(ann["width"])):
            raise ValueError(f"Prediction/input/manifest identity mismatch at sample {i}")
        matches = gt_by_key.get((image_id, caption), [])
        if len(matches) != 1:
            raise ValueError(f"Expected one GT row for image {image_id}, found {len(matches)}")
        gt_row = matches[0]
        h, w = int(record["height"]), int(record["width"])
        if (int(gt_row["height"]) != h or int(gt_row["width"]) != w
                or gt_row["gt_ann"].get("segmentation") is None):
            raise ValueError(f"GT dimensions/mask mismatch for image {image_id}")
        gt = decode_mask(gt_row["gt_ann"]["segmentation"], h, w)
        candidates = record.get("pred_list", [])
        if len(candidates) != 4 or [c.get("candidate") for c in candidates] != [0, 1, 2, 3]:
            raise ValueError(f"Expected four candidates for image {image_id}")
        greedy = candidates[0]
        if not greedy.get("valid") or greedy.get("mask") is None:
            raise ValueError(f"Invalid greedy baseline for image {image_id}")
        greedy_stats = mask_stats(decode_mask(greedy["mask"], h, w), gt)
        k2_metrics, k2_costs, replicate_labels = [], [], []
        for alt in candidates[1:]:
            selected = select_k2(greedy, alt)
            selected_stats = greedy_stats if selected is greedy else mask_stats(decode_mask(selected["mask"], h, w), gt)
            k2_metrics.append({**selected_stats, "selected_candidate": selected["candidate"]})
            distinct_from_greedy = bool(alt.get("valid")) and click_key(alt) != click_key(greedy)
            # Online K=2 cost: two action generations, score each distinct mask, and segment each distinct click.
            scores = 1 + int(distinct_from_greedy)
            segments = 1 + int(distinct_from_greedy)
            k2_costs.append({"generation_calls": 2, "self_score_calls": scores,
                             "segmentation_calls": segments, "model_calls": 2 + scores})
            replicate_labels.append(float(selected_stats["iou"] - greedy_stats["iou"]))

        observation = make_first_observation(record)
        features = extract_features(observation)
        split = sample["split"]
        if split not in {"train150", "dev50"}:
            raise ValueError(f"Unexpected split for image {image_id}: {split}")
        image_row = {"sample_index": i, "image_id": image_id, "split": split,
                     "k1": greedy_stats, "k2": k2_metrics, "k2_cost": k2_costs,
                     "replicate_delta_iou": replicate_labels,
                     "expected_gain_label": float(np.mean(replicate_labels)),
                     "gain_std": float(np.std(replicate_labels, ddof=1)) if len(replicate_labels) > 1 else 0.0,
                     "valid_replicates": sum(bool(x.get("valid")) for x in candidates[1:]),
                     "distinct_replicates": sum(bool(x.get("valid")) and click_key(x) != click_key(greedy)
                                                 for x in candidates[1:]),
                     "selected_candidates": [x["selected_candidate"] for x in k2_metrics]}
        image_rows.append(image_row)
        feature_rows.append(features)
        for j, (delta, selected_candidate) in enumerate(zip(replicate_labels, image_row["selected_candidates"])):
            label_rows.append({"sample_index": i, "image_id": image_id, "split": split,
                               "replicate": j + 1, "selected_candidate": selected_candidate,
                               "delta_iou": delta, "expected_gain_label": image_row["expected_gain_label"],
                               "valid_replicates": image_row["valid_replicates"],
                               "distinct_replicates": image_row["distinct_replicates"]})

    X = np.stack(feature_rows)
    y = np.asarray([r["expected_gain_label"] for r in image_rows], dtype=float)
    train_idx = np.asarray([i for i, r in enumerate(image_rows) if r["split"] == "train150"])
    dev_idx = np.asarray([i for i, r in enumerate(image_rows) if r["split"] == "dev50"])
    expected_train = set(np.random.default_rng(20261201).permutation(200)[:150].tolist())
    if len(train_idx) != 150 or len(dev_idx) != 50 or set(train_idx.tolist()) != expected_train:
        raise ValueError("Frozen image-level train150/dev50 split mismatch")

    scaler = StandardScaler().fit(X[train_idx])
    gate = Ridge(alpha=10.0).fit(scaler.transform(X[train_idx]), y[train_idx])
    predictions_gain = gate.predict(scaler.transform(X))
    threshold = float(np.quantile(predictions_gain[train_idx], 0.75))
    area_idx = FEATURE_NAMES.index("mask_area_fraction")
    area_threshold = float(np.quantile(X[train_idx, area_idx], 0.25))
    expand_all = predictions_gain > threshold
    area_expand_all = X[:, area_idx] < area_threshold
    dev_rows = [image_rows[i] for i in dev_idx]
    dev_gate = expand_all[dev_idx]
    dev_area = area_expand_all[dev_idx]
    dev_k1 = repeated_policy_rows(dev_rows, np.zeros(50, dtype=bool))
    dev_fixed_k2 = repeated_policy_rows(dev_rows, np.ones(50, dtype=bool))
    dev_gate_rows = repeated_policy_rows(dev_rows, dev_gate)
    dev_area_rows = repeated_policy_rows(dev_rows, dev_area)
    baseline_cio = aggregate(dev_k1)["cIoU_pct"]
    fixed_k2_cio = aggregate(dev_fixed_k2)["cIoU_pct"]
    gate_cio = aggregate(dev_gate_rows)["cIoU_pct"]
    area_cio = aggregate(dev_area_rows)["cIoU_pct"]
    random_result = matched_random_gate(dev_rows, dev_gate)
    gate_interval = paired_bootstrap(
        [[r["k1"]] * 3 for r in dev_rows],
        [r["k2"] if choose else [r["k1"]] * 3 for r, choose in zip(dev_rows, dev_gate)],
    )
    dev_labels = y[dev_idx]
    mae = float(np.mean(np.abs(predictions_gain[dev_idx] - dev_labels)))
    dev_corr = spearman(predictions_gain[dev_idx], dev_labels)
    pass_gate = (gate_cio > baseline_cio and random_result.get("available")
                 and gate_cio > random_result.get("mean_ciou_pct", math.inf)
                 and gate_interval[0] > -1.0)

    metrics = {
        "greedy_k1": {**aggregate(dev_k1), "expand_count": 0,
                      "mean_cost": policy_cost(dev_rows, np.zeros(50, dtype=bool))},
        "fixed_k2_self_score": {**aggregate(dev_fixed_k2), "expand_count": 50,
                                 "mean_cost": policy_cost(dev_rows, np.ones(50, dtype=bool))},
        "area_rule": {**aggregate(dev_area_rows), "expand_count": int(dev_area.sum()),
                      "mean_cost": policy_cost(dev_rows, dev_area)},
        "multi_trajectory_gate": {**aggregate(dev_gate_rows), "expand_count": int(dev_gate.sum()),
                                  "mean_cost": policy_cost(dev_rows, dev_gate)},
    }
    if random_result.get("available"):
        metrics["same_count_cost_matched_random"] = {"mean_ciou_pct": random_result["mean_ciou_pct"],
                                                     "expand_count": int(dev_gate.sum())}

    OUT.mkdir(parents=True)
    summary = {
        "run_id": RUN_ID,
        "scope": "150 train / 50 dev, K=1 vs K=2 with three sampled alternatives per image; exploratory development evidence, not final test",
        "n_images": 200,
        "n_train": len(train_idx),
        "n_dev": len(dev_idx),
        "label": "mean of three per-image IoU(K2 self-score selection) - IoU(K1 greedy)",
        "features": FEATURE_NAMES,
        "model": "StandardScaler + Ridge(alpha=10)",
        "train_prediction_p75_threshold": threshold,
        "area_rule_train_p25_threshold": area_threshold,
        "dev_gain_prediction_mae": mae,
        "dev_gain_prediction_spearman": dev_corr,
        "dev_gate_ciou_delta_vs_k1_95pct_pp": gate_interval,
        "random_gate": random_result,
        "metrics": metrics,
        "enter_final150_gate_passed": bool(pass_gate),
        "gate_rule": "Enter final150 only if dev Gate cIoU exceeds K1 and cost-matched random mean, with image-bootstrap lower bound above -1.0 pp.",
        "source_sha256": {"predictions": sha(PREDICTIONS), "no_gt_input": sha(INPUT),
                          "input_manifest": sha(MANIFEST), "gt_annotations": sha(GT_ANNOTATIONS),
                          "score_train_script": sha(Path(__file__))},
        "versions": {"python": sys.version.split()[0], "numpy": np.__version__, "sklearn": sklearn.__version__},
        "limits": ["Development 200 images were previously used in project exploration.",
                   "The 50-image dev split is not independent final evidence.",
                   "cIoU aggregates intersections/unions; expected-gain labels use mean per-image IoU.",
                   "Logged candidate generation was offline; online runtime is not re-measured here."],
    }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    (OUT / "offline_labels.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in label_rows))
    (OUT / "image_rows.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in image_rows))
    model = {
        "feature_names": FEATURE_NAMES,
        "scaler_mean": scaler.mean_.tolist(), "scaler_scale": scaler.scale_.tolist(),
        "coefficients": gate.coef_.tolist(), "intercept": float(gate.intercept_),
        "threshold": threshold, "model": "StandardScaler + Ridge(alpha=10)",
        "training_examples": len(train_idx), "candidate_sha256": sha(PREDICTIONS),
        "input_manifest_sha256": sha(MANIFEST), "sklearn_version": sklearn.__version__,
    }
    (OUT / "model.json").write_text(json.dumps(model, ensure_ascii=False, indent=2) + "\n")
    with (OUT / "predictions.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["sample_index", "image_id", "split", "expected_gain_label",
                                               "predicted_gain", "expand", "area_rule_expand"])
        writer.writeheader()
        for i, row in enumerate(image_rows):
            writer.writerow({"sample_index": i, "image_id": row["image_id"], "split": row["split"],
                             "expected_gain_label": row["expected_gain_label"],
                             "predicted_gain": float(predictions_gain[i]), "expand": bool(expand_all[i]),
                             "area_rule_expand": bool(area_expand_all[i])})
    print(json.dumps({"analysis_path": str(OUT), "enter_final150_gate_passed": bool(pass_gate),
                      "dev_metrics": metrics, "dev_gate_ciou_delta_vs_k1_95pct_pp": gate_interval,
                      "random_gate": random_result}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
