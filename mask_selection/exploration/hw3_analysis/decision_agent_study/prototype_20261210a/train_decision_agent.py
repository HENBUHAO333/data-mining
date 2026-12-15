#!/usr/bin/env python3
"""Train and evaluate a lightweight candidate-level Decision Agent on CPU."""
from __future__ import annotations

import hashlib
import json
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
RUN_DIR = ROOT / "hw3_analysis/adaptive_budget_study/full_run_20261209b/results" / RUN_ID
CANDIDATES = RUN_DIR / "candidates.json"
INPUT = ROOT / "hw3_analysis/adaptive_budget_study/full_run_20261209b/bundle/refcoco+_development_no_gt.json"
MANIFEST = ROOT / "hw3_analysis/adaptive_budget_study/full_run_20261209b/bundle/manifest.json"
GT_ANNOTATIONS = ROOT / "runpod_preparation/final_project_20261130/splits_ready/refcoco+_development.json"
OUT = HERE / "results"

sys.path.insert(0, str(ROOT / "hw3_analysis"))
sys.path.insert(0, str(ROOT / "../runtime/segagent"))
from adaptive_budget_study.train_binary_gate import FEATURE_NAMES as BASE_FEATURE_NAMES  # noqa: E402
from adaptive_budget_study.train_binary_gate import extract_features  # noqa: E402
from adaptive_budget_study.evaluate_multi_trajectory_pilot_quality import decode_mask, mask_stats  # noqa: E402


EXTRA_FEATURE_NAMES = [
    "candidate_dx_from_greedy",
    "candidate_dy_from_greedy",
    "candidate_distance_from_greedy",
    "candidate_polarity_changed",
]
FEATURE_NAMES = BASE_FEATURE_NAMES + EXTRA_FEATURE_NAMES


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def click_key(candidate):
    click = candidate.get("clicks") or {}
    return bool(click.get("is_positive")), tuple(click.get("coords", ()))


def action_features(record, candidate):
    """Build pre-SimpleClick features from the initial mask and proposed click only."""
    h, w = int(record["height"]), int(record["width"])
    greedy = record["pred_list"][0]
    if not greedy.get("valid") or greedy.get("mask") is None or greedy.get("clicks") is None:
        raise ValueError("Expected a valid initial greedy action and mask")
    if not candidate.get("valid") or candidate.get("mask") is None or candidate.get("clicks") is None:
        raise ValueError("Decision Agent features only accept valid, executable proposals")

    base_mask = decode_mask(greedy["mask"], h, w)
    by, bx = (int(v) for v in greedy["clicks"]["coords"])
    cy, cx = (int(v) for v in candidate["clicks"]["coords"])
    if not (0 <= by < h and 0 <= bx < w and 0 <= cy < h and 0 <= cx < w):
        raise ValueError("Out-of-bounds action reached feature extraction")
    caption = record["caption"]
    if isinstance(caption, list):
        if len(caption) != 1:
            raise ValueError("Expected one target phrase")
        caption = caption[0]
    observation = {
        "height": h,
        "width": w,
        "mask": base_mask,
        "click_y": cy,
        "click_x": cx,
        "click_positive": bool(candidate["clicks"]["is_positive"]),
        "caption": caption,
    }
    base = extract_features(observation)
    dx = (cx - bx) / w
    dy = (cy - by) / h
    extra = np.asarray([dx, dy, float(np.hypot(dx, dy)),
                        float(bool(candidate["clicks"]["is_positive"])
                              != bool(greedy["clicks"]["is_positive"]))], dtype=float)
    values = np.concatenate([base, extra])
    if values.shape != (len(FEATURE_NAMES),) or not np.isfinite(values).all():
        raise ValueError("Invalid Decision Agent feature vector")
    return values


def aggregate(rows):
    if not rows:
        raise ValueError("Cannot aggregate no metric rows")
    intersection = sum(int(row["intersection"]) for row in rows)
    union = sum(int(row["union"]) for row in rows)
    ious = [float(row["iou"]) for row in rows]
    return {
        "n_images": len(rows),
        "cIoU_pct": 100.0 * intersection / union if union else 100.0,
        "mean_IoU_pct": 100.0 * float(np.mean(ious)),
        "iou_at_least_0_5": sum(iou >= 0.5 for iou in ious),
        "intersection": intersection,
        "union": union,
    }


def paired_bootstrap(base_by_image, policy_by_image, *, seed=20261210, draws=10000):
    rng = np.random.default_rng(seed)
    n = len(base_by_image)
    deltas = np.empty(draws, dtype=float)
    for b in range(draws):
        idx = rng.integers(0, n, n)
        base = [base_by_image[i] for i in idx]
        policy = [policy_by_image[i] for i in idx]
        deltas[b] = aggregate(policy)["cIoU_pct"] - aggregate(base)["cIoU_pct"]
    return [float(v) for v in np.quantile(deltas, [0.025, 0.975])]


def ranks(values):
    values = np.asarray(values, dtype=float)
    order = np.argsort(values, kind="mergesort")
    result = np.empty(len(order), dtype=float)
    pos = 0
    while pos < len(order):
        end = pos + 1
        while end < len(order) and values[order[end]] == values[order[pos]]:
            end += 1
        result[order[pos:end]] = (pos + end - 1) / 2 + 1
        pos = end
    return result


def spearman(left, right):
    left, right = np.asarray(left, float), np.asarray(right, float)
    if len(left) < 2 or np.std(left) == 0 or np.std(right) == 0:
        return None
    return float(np.corrcoef(ranks(left), ranks(right))[0, 1])


def build_data():
    predictions = json.loads(CANDIDATES.read_text())
    inputs = json.loads(INPUT.read_text())["data"]
    manifest = json.loads(MANIFEST.read_text())
    gt_doc = json.loads(GT_ANNOTATIONS.read_text())
    if not (len(predictions) == len(inputs) == len(manifest["samples"]) == 200):
        raise ValueError("Expected exactly 200 candidate, input, and manifest rows")
    gt_by_key = {}
    for row in gt_doc["data"]:
        image_id = int(row["image_name"])
        for caption in row["gt_ann"]["caption"]:
            gt_by_key.setdefault((image_id, caption), []).append(row)

    action_rows = []
    image_rows = []
    proposal_counts = {"train150": {"invalid": 0, "duplicate": 0, "valid_unique": 0},
                       "dev50": {"invalid": 0, "duplicate": 0, "valid_unique": 0}}
    for i, (record, ann, sample) in enumerate(zip(predictions, inputs, manifest["samples"])):
        if ann["gt_ann"].get("segmentation") is not None:
            raise ValueError("GT mask leaked into the runtime input")
        image_id = int(ann["image_name"])
        caption = ann["gt_ann"]["caption"][0]
        split = sample.get("split")
        if (sample.get("sample_index") != i or sample.get("image_id") != image_id
                or split not in {"train150", "dev50"}
                or record.get("caption") != [caption]):
            raise ValueError(f"Input/manifest mismatch at image row {i}")
        gt_matches = gt_by_key.get((image_id, caption), [])
        if len(gt_matches) != 1:
            raise ValueError(f"Expected one matching GT row for {image_id}/{caption}")
        h, w = int(record["height"]), int(record["width"])
        gt_row = gt_matches[0]
        if int(gt_row["height"]) != h or int(gt_row["width"]) != w:
            raise ValueError(f"GT dimensions mismatch for image {image_id}")
        gt = decode_mask(gt_row["gt_ann"]["segmentation"], h, w)
        candidates = record.get("pred_list", [])
        if len(candidates) != 4 or [x.get("candidate") for x in candidates] != [0, 1, 2, 3]:
            raise ValueError(f"Expected four ordered candidates for image {image_id}")
        greedy = candidates[0]
        if not greedy.get("valid") or greedy.get("mask") is None:
            raise ValueError(f"Greedy baseline is invalid for image {image_id}")
        greedy_mask = decode_mask(greedy["mask"], h, w)
        base_metrics = mask_stats(greedy_mask, gt)
        seen = {click_key(greedy)}
        image_rows.append({"sample_index": i, "image_id": image_id, "split": split,
                           "baseline": base_metrics})
        for candidate in candidates[1:]:
            if not candidate.get("valid") or candidate.get("mask") is None or candidate.get("clicks") is None:
                proposal_counts[split]["invalid"] += 1
                continue
            key = click_key(candidate)
            if candidate.get("duplicate_of") is not None or key in seen:
                proposal_counts[split]["duplicate"] += 1
                continue
            seen.add(key)
            proposal_counts[split]["valid_unique"] += 1
            candidate_mask = decode_mask(candidate["mask"], h, w)
            candidate_metrics = mask_stats(candidate_mask, gt)
            vector = action_features(record, candidate)
            action_rows.append({
                "sample_index": i,
                "image_id": image_id,
                "split": split,
                "candidate": int(candidate["candidate"]),
                "features": vector,
                "delta_iou": float(candidate_metrics["iou"] - base_metrics["iou"]),
                "metrics": candidate_metrics,
            })
    return predictions, image_rows, action_rows, proposal_counts


def simulate(records, image_rows, action_rows, split, learned):
    rows_by_index = {row["sample_index"]: row for row in image_rows if row["split"] == split}
    actions_by_key = {(row["sample_index"], row["candidate"]): row
                      for row in action_rows if row["split"] == split}
    final_rows = []
    details = []
    totals = {"images": len(rows_by_index), "restarts": 0, "inspected_alternatives": 0,
              "invalid_skipped": 0, "duplicate_skipped": 0,
              "generation_calls": 0, "simpleclick_calls": 0}
    for i in sorted(rows_by_index):
        image = rows_by_index[i]
        chosen = None
        inspected = 0
        invalid_skipped = duplicate_skipped = 0
        seen = {click_key(records[i]["pred_list"][0])}
        for candidate in records[i]["pred_list"][1:]:
            inspected += 1
            if not candidate.get("valid") or candidate.get("mask") is None or candidate.get("clicks") is None:
                invalid_skipped += 1
                continue
            key = click_key(candidate)
            if candidate.get("duplicate_of") is not None or key in seen:
                duplicate_skipped += 1
                continue
            seen.add(key)
            row = actions_by_key.get((i, int(candidate["candidate"])))
            if row is None:
                raise ValueError("Missing offline label/features for valid unique proposal")
            if not learned or row["predicted_gain"] > 0.0:
                chosen = candidate
                break
        final = image["baseline"] if chosen is None else next(
            row["metrics"] for row in action_rows
            if row["sample_index"] == i and row["candidate"] == int(chosen["candidate"])
        )
        totals["restarts"] += int(chosen is not None)
        totals["inspected_alternatives"] += inspected
        totals["invalid_skipped"] += invalid_skipped
        totals["duplicate_skipped"] += duplicate_skipped
        totals["generation_calls"] += 1 + inspected
        totals["simpleclick_calls"] += 1 + int(chosen is not None)
        final_rows.append(final)
        details.append({"sample_index": i, "image_id": image["image_id"],
                        "chosen_candidate": None if chosen is None else int(chosen["candidate"]),
                        "inspected_alternatives": inspected,
                        "invalid_skipped": invalid_skipped,
                        "duplicate_skipped": duplicate_skipped,
                        "baseline_iou": image["baseline"]["iou"],
                        "final_iou": final["iou"]})
    totals["avg_generation_calls_per_image"] = totals["generation_calls"] / max(1, totals["images"])
    totals["avg_simpleclick_calls_per_image"] = totals["simpleclick_calls"] / max(1, totals["images"])
    totals["avg_inspected_alternatives_per_image"] = totals["inspected_alternatives"] / max(1, totals["images"])
    return aggregate(final_rows), totals, final_rows, details


def main():
    if OUT.exists():
        raise SystemExit(f"Refusing to overwrite existing experiment output: {OUT}")
    records, image_rows, action_rows, proposal_counts = build_data()
    train = [row for row in action_rows if row["split"] == "train150"]
    dev = [row for row in action_rows if row["split"] == "dev50"]
    if (len({row["image_id"] for row in image_rows if row["split"] == "train150"}) != 150
            or len({row["image_id"] for row in image_rows if row["split"] == "dev50"}) != 50):
        raise ValueError("Frozen image-level 150/50 split is incomplete")
    if not train or not dev:
        raise ValueError("Decision Agent requires valid unique train and dev actions")

    X_train = np.stack([row["features"] for row in train])
    y_train = np.asarray([row["delta_iou"] for row in train], dtype=float)
    X_dev = np.stack([row["features"] for row in dev])
    y_dev = np.asarray([row["delta_iou"] for row in dev], dtype=float)
    scaler = StandardScaler().fit(X_train)
    model = Ridge(alpha=10.0).fit(scaler.transform(X_train), y_train)
    for rows, matrix in ((train, X_train), (dev, X_dev)):
        pred = model.predict(scaler.transform(matrix))
        for row, value in zip(rows, pred):
            row["predicted_gain"] = float(value)

    base_dev = [row["baseline"] for row in image_rows if row["split"] == "dev50"]
    learned_metrics, learned_cost, learned_rows, learned_details = simulate(
        records, image_rows, action_rows, "dev50", learned=True)
    first_valid_metrics, first_valid_cost, first_valid_rows, first_valid_details = simulate(
        records, image_rows, action_rows, "dev50", learned=False)
    baseline_metrics = aggregate(base_dev)
    learned_ci = paired_bootstrap(base_dev, learned_rows)
    first_valid_ci = paired_bootstrap(base_dev, first_valid_rows, seed=20261211)

    # Oracle uses GT only to state the candidate-pool upper bound.
    oracle_rows = []
    for image in image_rows:
        if image["split"] != "dev50":
            continue
        options = [image["baseline"]] + [row["metrics"] for row in action_rows
                                          if row["sample_index"] == image["sample_index"]]
        oracle_rows.append(max(options, key=lambda row: row["iou"]))

    dev_pred = [row["predicted_gain"] for row in dev]
    report = {
        "experiment": "supervised_decision_agent_restart_gate_20261210a",
        "scope": "CPU exploratory prototype; learns whether to restart with a valid unique alternative first-click proposal",
        "n_images": 200,
        "n_train_images": 150,
        "n_dev_images": 50,
        "n_train_actions": len(train),
        "n_dev_actions": len(dev),
        "invalid_duplicate_counts_by_split": proposal_counts,
        "model": "StandardScaler + Ridge(alpha=10)",
        "threshold_predicted_delta_iou": 0.0,
        "input_features": FEATURE_NAMES,
        "target": "standalone candidate mask IoU minus greedy mask IoU",
        "dev_action_value_mae": float(np.mean(np.abs(np.asarray(dev_pred) - y_dev))),
        "dev_action_value_spearman": spearman(dev_pred, y_dev),
        "dev_true_positive_gain_actions": int(np.sum(y_dev > 0)),
        "dev_predicted_positive_gain_actions": int(np.sum(np.asarray(dev_pred) > 0)),
        "dev_metrics": {
            "greedy_k1": baseline_metrics,
            "learned_first_positive_restart": {**learned_metrics, **learned_cost,
                                                  "delta_ciou_vs_k1_95pct_pp": learned_ci},
            "first_valid_unique_restart_rule": {**first_valid_metrics, **first_valid_cost,
                                                   "delta_ciou_vs_k1_95pct_pp": first_valid_ci},
            "candidate_oracle_upper_bound": aggregate(oracle_rows),
        },
        "source_sha256": {"candidates": sha(CANDIDATES), "no_gt_input": sha(INPUT),
                          "input_manifest": sha(MANIFEST), "gt_annotations": sha(GT_ANNOTATIONS),
                          "protocol": sha(HERE / "PROTOCOL.md"), "training_script": sha(Path(__file__))},
        "versions": {"python": sys.version.split()[0], "numpy": np.__version__,
                     "sklearn": sklearn.__version__},
        "limits": [
            "The 200 development images have already been used during project exploration.",
            "The 50-image dev split is exploratory rather than untouched final evidence.",
            "Logged alternatives were sampled proposals, not feedback-conditioned retries.",
            "Invalid actions and exact duplicates use deterministic checks and are not learned by the model.",
            "The model predicts restart utility before SimpleClick; the offline target mask is never a model input.",
        ],
    }
    OUT.mkdir(parents=True)
    (OUT / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    (OUT / "model.json").write_text(json.dumps({
        "feature_names": FEATURE_NAMES,
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "coefficients": model.coef_.tolist(),
        "intercept": float(model.intercept_),
        "model": "StandardScaler + Ridge(alpha=10)",
        "threshold_predicted_delta_iou": 0.0,
        "training_images": 150,
        "training_actions": len(train),
        "source_candidates_sha256": sha(CANDIDATES),
        "protocol_sha256": sha(HERE / "PROTOCOL.md"),
    }, ensure_ascii=False, indent=2) + "\n")
    with (OUT / "action_predictions.jsonl").open("w") as f:
        for row in sorted(action_rows, key=lambda x: (x["sample_index"], x["candidate"])):
            f.write(json.dumps({key: row[key] for key in
                                ("sample_index", "image_id", "split", "candidate", "delta_iou", "predicted_gain")},
                               ensure_ascii=False) + "\n")
    (OUT / "dev_policy_decisions.json").write_text(json.dumps({
        "learned_first_positive_restart": learned_details,
        "first_valid_unique_restart_rule": first_valid_details,
    }, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
