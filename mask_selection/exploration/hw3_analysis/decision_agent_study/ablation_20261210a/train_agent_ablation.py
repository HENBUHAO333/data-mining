#!/usr/bin/env python3
"""Train small CPU Decision Agent variants on the existing 150/50 image split."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "hw3_analysis/decision_agent_study/heldout_eval_20261210a"))
from evaluate_frozen_decision_agent import (  # noqa: E402
    action_key, aggregate, bootstrap_ci, decode, features, mask_stats, spearman,
)

RUN_ID = "multi_trajectory_gate_train_dev_k1_k2_r3_20261209b"
CANDIDATES = ROOT / "hw3_analysis/adaptive_budget_study/full_run_20261209b/results" / RUN_ID / "candidates.json"
MANIFEST = ROOT / "hw3_analysis/adaptive_budget_study/full_run_20261209b/bundle/manifest.json"
GT_ANNOTATIONS = ROOT / "runpod_preparation/final_project_20261130/splits_ready/refcoco+_development.json"
FROZEN = ROOT / "hw3_analysis/decision_agent_study/prototype_20261210a/results/model.json"
OUT = HERE / "results"


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _sigmoid(z):
    z = np.clip(z, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z))


def fit_ridge(x, y, alpha):
    mean, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale == 0] = 1.0
    z = (x - mean) / scale
    intercept = float(y.mean())
    coef = np.linalg.solve(z.T @ z + alpha * np.eye(z.shape[1]), z.T @ (y - intercept))
    return {"model": f"StandardScaler + Ridge(alpha={alpha})", "kind": "ridge",
            "scaler_mean": mean.tolist(), "scaler_scale": scale.tolist(),
            "coefficients": coef.tolist(), "intercept": intercept,
            "threshold": 0.0, "score_semantics": "predicted_delta_iou"}


def fit_logistic(x, y, l2=1.0):
    target = (y > 0.0).astype(float)
    mean, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale == 0] = 1.0
    z = (x - mean) / scale
    n, p = z.shape
    coef = np.zeros(p, dtype=float)
    prevalence = float(target.mean())
    intercept = float(np.log((prevalence + 1e-6) / (1.0 - prevalence + 1e-6)))
    for _ in range(100):
        prob = _sigmoid(z @ coef + intercept)
        weights = np.maximum(prob * (1.0 - prob), 1e-8)
        grad_w = z.T @ (prob - target) / n + l2 * coef
        grad_b = float(np.mean(prob - target))
        h_ww = (z.T * weights) @ z / n + l2 * np.eye(p)
        h_wb = z.T @ weights / n
        h_bb = float(weights.mean() + 1e-8)
        hessian = np.empty((p + 1, p + 1), dtype=float)
        hessian[:p, :p] = h_ww
        hessian[:p, p] = h_wb
        hessian[p, :p] = h_wb
        hessian[p, p] = h_bb
        gradient = np.concatenate([grad_w, [grad_b]])
        step = np.linalg.solve(hessian, gradient)
        coef -= step[:p]
        intercept -= float(step[p])
        if float(np.linalg.norm(step)) < 1e-7:
            break
    return {"model": f"StandardScaler + LogisticRegression(l2={l2})", "kind": "logistic",
            "scaler_mean": mean.tolist(), "scaler_scale": scale.tolist(),
            "coefficients": coef.tolist(), "intercept": intercept,
            "threshold": 0.5, "score_semantics": "probability_delta_iou_positive"}


def score_model(model, vector):
    mean = np.asarray(model["scaler_mean"], dtype=float)
    scale = np.asarray(model["scaler_scale"], dtype=float)
    coef = np.asarray(model["coefficients"], dtype=float)
    raw = float(((vector - mean) / scale) @ coef + float(model["intercept"]))
    return float(_sigmoid(raw)) if model["kind"] == "logistic" else raw


def load_rows():
    candidates = json.loads(CANDIDATES.read_text())
    manifest = json.loads(MANIFEST.read_text())["samples"]
    gt_rows = json.loads(GT_ANNOTATIONS.read_text())["data"]
    if not (len(candidates) == len(manifest) == len(gt_rows) == 200):
        raise ValueError("Expected the frozen 200-image train/dev set")
    gt_by_key = {}
    for gt_row in gt_rows:
        image_id = int(gt_row.get("image_name", gt_row.get("image_id")))
        for caption in gt_row["gt_ann"]["caption"]:
            gt_by_key.setdefault((image_id, caption), []).append(gt_row)
    image_rows, action_rows = [], []
    for ordinal, (record, split_row) in enumerate(zip(candidates, manifest)):
        image_id = int(split_row["image_id"])
        if split_row["sample_index"] != ordinal or record.get("index") != ordinal:
            raise ValueError(f"Manifest alignment mismatch at row {ordinal}")
        caption = record["caption"][0]
        matches = gt_by_key.get((image_id, caption), [])
        if len(matches) != 1:
            raise ValueError(f"Expected unique GT row for {image_id}/{caption}")
        gt_row = matches[0]
        h, w = int(record["height"]), int(record["width"])
        if int(gt_row["height"]) != h or int(gt_row["width"]) != w:
            raise ValueError(f"GT dimensions mismatch for image {image_id}")
        gt = decode(gt_row["gt_ann"]["segmentation"], h, w)
        proposals = record.get("pred_list", [])
        if len(proposals) != 4 or not proposals[0].get("valid") or proposals[0].get("mask") is None:
            raise ValueError(f"Invalid greedy baseline for {image_id}")
        base = mask_stats(decode(proposals[0]["mask"], h, w), gt)
        image_rows.append({"sample_index": ordinal, "image_id": image_id,
                           "split": split_row["split"], "baseline": base,
                           "record": record, "candidate_metrics": {0: base}})
        seen = {action_key(proposals[0])}
        for candidate in proposals[1:]:
            if not candidate.get("valid") or candidate.get("mask") is None or candidate.get("clicks") is None:
                continue
            key = action_key(candidate)
            if candidate.get("duplicate_of") is not None or key in seen:
                continue
            seen.add(key)
            metrics = mask_stats(decode(candidate["mask"], h, w), gt)
            image_rows[-1]["candidate_metrics"][int(candidate["candidate"])] = metrics
            action_rows.append({"sample_index": ordinal, "image_id": image_id,
                                "split": split_row["split"],
                                "candidate": int(candidate["candidate"]),
                                "features": features(record, candidate),
                                "delta_iou": metrics["iou"] - base["iou"],
                                "metrics": metrics})
    return image_rows, action_rows


def policy_eval(model, image_rows, action_rows, split):
    actions = {(r["sample_index"], r["candidate"]): r for r in action_rows if r["split"] == split}
    selected_rows, decision_rows = [], []
    restarts = generation_calls = click_calls = 0
    for image in [r for r in image_rows if r["split"] == split]:
        rec = image["record"]
        selected = None
        inspected = 0
        for cand in rec["pred_list"][1:]:
            inspected += 1
            if not cand.get("valid") or cand.get("mask") is None or cand.get("clicks") is None:
                continue
            key = action_key(cand)
            if cand.get("duplicate_of") is not None:
                continue
            row = actions.get((image["sample_index"], int(cand["candidate"])))
            if row is None:
                continue
            score = score_model(model, row["features"])
            if score > model["threshold"]:
                selected = cand
                break
        if selected is None:
            selected_rows.append(image["baseline"])
        else:
            selected_rows.append(image["candidate_metrics"][int(selected["candidate"])])
        restart = selected is not None
        restarts += int(restart)
        generation_calls += 1 + inspected
        click_calls += 1 + int(restart)
        decision_rows.append({"image_id": image["image_id"],
                              "candidate": None if selected is None else int(selected["candidate"]),
                              "alternatives_inspected": inspected})
    metrics = aggregate(selected_rows)
    metrics.update({"restarts": restarts, "logical_generation_calls": generation_calls,
                    "logical_simpleclick_calls": click_calls})
    return metrics, selected_rows, decision_rows


def main():
    if OUT.exists():
        raise SystemExit(f"Refusing to overwrite {OUT}")
    image_rows, action_rows = load_rows()
    train = [r for r in action_rows if r["split"] == "train150"]
    dev = [r for r in action_rows if r["split"] == "dev50"]
    if (len(train), len(dev)) != (175, 62):
        raise ValueError(f"Unexpected action counts: train={len(train)}, dev={len(dev)}")
    x_train = np.stack([r["features"] for r in train])
    y_train = np.asarray([r["delta_iou"] for r in train], dtype=float)
    variants = {f"ridge_alpha_{alpha}": fit_ridge(x_train, y_train, alpha)
                for alpha in (1.0, 100.0)}
    variants["logistic_positive_gain"] = fit_logistic(x_train, y_train, l2=1.0)
    variants["frozen_ridge_alpha_10"] = json.loads(FROZEN.read_text())
    # Normalize the frozen artifact's field names to the shared scoring contract.
    variants["frozen_ridge_alpha_10"].update({"kind": "ridge", "threshold": 0.0,
                                               "score_semantics": "predicted_delta_iou"})

    results, model_docs = {}, {}
    for name, model in variants.items():
        # Current frozen model uses `threshold_predicted_delta_iou`; variants use `threshold`.
        if "threshold" not in model:
            model["threshold"] = float(model["threshold_predicted_delta_iou"])
        metrics, rows, decisions = policy_eval(model, image_rows, action_rows, "dev50")
        baseline = [r["baseline"] for r in image_rows if r["split"] == "dev50"]
        metrics["delta_ciou_vs_greedy_95_pp"] = bootstrap_ci(baseline, rows)
        predictions, targets = [], []
        for action in dev:
            predictions.append(score_model(model, action["features"]))
            targets.append(action["delta_iou"])
        if model["kind"] == "ridge":
            metrics["gain_mae"] = float(np.mean(np.abs(np.asarray(predictions) - targets)))
            metrics["gain_spearman"] = spearman(predictions, targets)
        else:
            predicted_positive = np.asarray(predictions) > model["threshold"]
            actual_positive = np.asarray(targets) > 0.0
            metrics["positive_gain_accuracy"] = float(np.mean(predicted_positive == actual_positive))
            metrics["predicted_restart_actions"] = int(predicted_positive.sum())
        results[name] = {"metrics": metrics, "decisions": decisions}
        model_docs[name] = model

    OUT.mkdir(parents=True)
    model_dir = OUT / "models"
    model_dir.mkdir()
    for name, model in model_docs.items():
        (model_dir / f"{name}.json").write_text(json.dumps(model, indent=2) + "\n")
    summary = {
        "experiment": "decision_agent_cpu_ablation_20261210a",
        "scope": "CPU-only train/dev ablation; no heldout 12-image data used.",
        "n_train_images": 150, "n_dev_images": 50,
        "n_train_actions": len(train), "n_dev_actions": len(dev),
        "train_jobs": ["Ridge(alpha=1)", "Ridge(alpha=100)", "LogisticRegression(L2=1)"],
        "control": "Previously frozen Ridge(alpha=10)",
        "results": results,
        "source_sha256": {"candidates": sha(CANDIDATES), "manifest": sha(MANIFEST),
                          "gt_annotations": sha(GT_ANNOTATIONS), "frozen_model": sha(FROZEN)},
        "selection_note": "No model was selected using the heldout set. These variants remain exploratory until a predeclared model is frozen.",
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({name: item["metrics"] for name, item in results.items()}, indent=2))


if __name__ == "__main__":
    main()
