#!/usr/bin/env python3
"""CPU-only, image-split diagnostic for mask-aware action ranking.

This is an offline reranking study: candidate masks are already materialized,
so its scores are not available before the SimpleClick calls that produced them.
It uses only the existing 150-image train / 50-image dev split and never reads
the separate 12-image held-out set.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
EVAL_DIR = ROOT / "hw3_analysis/decision_agent_study/heldout_eval_20261210a"
sys.path.insert(0, str(EVAL_DIR))
from evaluate_frozen_decision_agent import (  # noqa: E402
    action_key, aggregate, bootstrap_ci, decode, features as base_features,
    mask_stats, spearman,
)

ABLA_DIR = ROOT / "hw3_analysis/decision_agent_study/ablation_20261210a"
spec = importlib.util.spec_from_file_location("train_agent_ablation", ABLA_DIR / "train_agent_ablation.py")
ablation = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(ablation)

OUT = Path(__file__).resolve().parent / "results"
RIDGE_ALPHA = 10.0
PAIRWISE_L2 = 1.0
PAIRWISE_MAX_ITER = 100
PAIR_TIE_EPS = 1e-6
MASK_FEATURE_NAMES = [
    "candidate_mask_iou_to_base",
    "candidate_mask_area_fraction",
    "candidate_mask_area_delta_fraction",
    "candidate_added_fraction",
    "candidate_removed_fraction",
    "candidate_changed_fraction",
    "candidate_centroid_delta_x",
    "candidate_centroid_delta_y",
    "candidate_bbox_width_delta",
    "candidate_bbox_height_delta",
    "candidate_click_inside_mask",
]


def mask_geometry(mask: np.ndarray) -> tuple[float, float, float, float]:
    h, w = mask.shape
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return 0.5, 0.5, 0.0, 0.0
    return (
        (float(xs.mean()) + 0.5) / w,
        (float(ys.mean()) + 0.5) / h,
        (int(xs.max()) - int(xs.min()) + 1) / w,
        (int(ys.max()) - int(ys.min()) + 1) / h,
    )


def mask_aware_features(record: dict, candidate: dict, base_mask: np.ndarray) -> np.ndarray:
    h, w = int(record["height"]), int(record["width"])
    cand_mask = decode(candidate["mask"], h, w)
    inter = int(np.logical_and(base_mask, cand_mask).sum())
    union = int(np.logical_or(base_mask, cand_mask).sum())
    added = int(np.logical_and(cand_mask, ~base_mask).sum())
    removed = int(np.logical_and(base_mask, ~cand_mask).sum())
    base_cx, base_cy, base_bw, base_bh = mask_geometry(base_mask)
    cand_cx, cand_cy, cand_bw, cand_bh = mask_geometry(cand_mask)
    cy, cx = map(int, candidate["clicks"]["coords"])
    mask_features = np.asarray([
        inter / union if union else 1.0,
        float(cand_mask.mean()),
        float(cand_mask.sum() - base_mask.sum()) / (h * w),
        added / (h * w),
        removed / (h * w),
        float(np.logical_xor(base_mask, cand_mask).mean()),
        cand_cx - base_cx,
        cand_cy - base_cy,
        cand_bw - base_bw,
        cand_bh - base_bh,
        float(cand_mask[cy, cx]),
    ], dtype=float)
    return np.concatenate([base_features(record, candidate), mask_features])


def load_groups() -> tuple[list[dict], dict[str, int]]:
    images, _ = ablation.load_rows()
    groups: list[dict] = []
    invalid = duplicate = 0
    for image in images:
        record = image["record"]
        h, w = int(record["height"]), int(record["width"])
        base = record["pred_list"][0]
        base_mask = decode(base["mask"], h, w)
        actions = [{
            "candidate": 0,
            "gain": 0.0,
            "metrics": image["baseline"],
            "features": mask_aware_features(record, base, base_mask),
        }]
        seen = {action_key(base)}
        for candidate in record["pred_list"][1:]:
            if not candidate.get("valid") or candidate.get("mask") is None or candidate.get("clicks") is None:
                invalid += 1
                continue
            key = action_key(candidate)
            if candidate.get("duplicate_of") is not None or key in seen:
                duplicate += 1
                continue
            seen.add(key)
            candidate_id = int(candidate["candidate"])
            metrics = image["candidate_metrics"].get(candidate_id)
            if metrics is None:
                raise ValueError(f"Missing offline metric for image={image['image_id']} candidate={candidate_id}")
            actions.append({
                "candidate": candidate_id,
                "gain": float(metrics["iou"] - image["baseline"]["iou"]),
                "metrics": metrics,
                "features": mask_aware_features(record, candidate, base_mask),
            })
        groups.append({
            "sample_index": int(image["sample_index"]),
            "image_id": int(image["image_id"]),
            "split": image["split"],
            "actions": actions,
        })
    return groups, {"invalid_alternatives": invalid, "duplicate_alternatives": duplicate}


def fit_ridge(x: np.ndarray, y: np.ndarray, alpha: float) -> dict:
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale == 0] = 1.0
    z = (x - mean) / scale
    intercept = float(y.mean())
    coef = np.linalg.solve(z.T @ z + alpha * np.eye(z.shape[1]), z.T @ (y - intercept))
    return {"mean": mean, "scale": scale, "coef": coef, "intercept": intercept}


def pairwise_rows(groups: list[dict], split: str) -> tuple[np.ndarray, list[int]]:
    diffs: list[np.ndarray] = []
    owners: list[int] = []
    for group in groups:
        if group["split"] != split:
            continue
        rows = group["actions"]
        local = []
        for i in range(len(rows)):
            for j in range(i + 1, len(rows)):
                delta = rows[i]["gain"] - rows[j]["gain"]
                if abs(delta) <= PAIR_TIE_EPS:
                    continue
                hi, lo = (rows[i], rows[j]) if delta > 0 else (rows[j], rows[i])
                local.append(hi["features"] - lo["features"])
        if local:
            diffs.extend(local)
            owners.extend([group["sample_index"]] * len(local))
    if not diffs:
        return np.empty((0, 0), dtype=float), []
    return np.stack(diffs), owners


def fit_pairwise(groups: list[dict], mean: np.ndarray, scale: np.ndarray) -> tuple[np.ndarray, dict]:
    # Pair differences cancel the mean; divide by training-only feature scales.
    raw_diffs, owners = pairwise_rows(groups, "train150")
    if not len(raw_diffs):
        raise ValueError("No non-tied training action pairs")
    diffs = raw_diffs / scale
    owner_counts: dict[int, int] = {}
    for owner in owners:
        owner_counts[owner] = owner_counts.get(owner, 0) + 1
    weights = np.asarray([1.0 / owner_counts[o] for o in owners], dtype=float)
    weights /= len(owner_counts)
    coef = np.zeros(diffs.shape[1], dtype=float)
    iterations = 0
    for iterations in range(1, PAIRWISE_MAX_ITER + 1):
        margin = diffs @ coef
        neg_sigmoid = 1.0 / (1.0 + np.exp(np.clip(margin, -40.0, 40.0)))
        grad = -(diffs.T @ (weights * neg_sigmoid)) + PAIRWISE_L2 * coef
        curvature = weights * neg_sigmoid * (1.0 - neg_sigmoid)
        hessian = (diffs.T * curvature) @ diffs + PAIRWISE_L2 * np.eye(diffs.shape[1])
        step = np.linalg.solve(hessian, grad)
        coef -= step
        if float(np.linalg.norm(step)) < 1e-8:
            break
    margin = diffs @ coef
    loss = float(np.sum(weights * np.logaddexp(0.0, -margin)) + 0.5 * PAIRWISE_L2 * (coef @ coef))
    return coef, {"train_pair_count": int(len(diffs)), "train_images_with_pairs": int(len(owner_counts)),
                  "l2": PAIRWISE_L2, "iterations": iterations, "weighted_objective": loss}


def summarize_headroom(groups: list[dict], split: str) -> dict:
    sample = [g for g in groups if g["split"] == split]
    selected = {name: [] for name in ("greedy", "first_valid_unique", "offline_oracle")}
    better_first = tied_first = better_greedy = 0
    for g in sample:
        rows = g["actions"]
        base = rows[0]
        first = rows[1] if len(rows) > 1 else base
        oracle = max(rows, key=lambda r: r["gain"])
        selected["greedy"].append(base["metrics"])
        selected["first_valid_unique"].append(first["metrics"])
        selected["offline_oracle"].append(oracle["metrics"])
        better_first += int(oracle["gain"] > first["gain"] + PAIR_TIE_EPS)
        tied_first += int(abs(oracle["gain"] - first["gain"]) <= PAIR_TIE_EPS)
        better_greedy += int(oracle["gain"] > PAIR_TIE_EPS)
    metrics = {name: aggregate(rows) for name, rows in selected.items()}
    return {
        "images": len(sample),
        "valid_alternative_actions": sum(len(g["actions"]) - 1 for g in sample),
        "policies": metrics,
        "oracle_minus_greedy_ciou_pp": metrics["offline_oracle"]["cIoU_pct"] - metrics["greedy"]["cIoU_pct"],
        "oracle_minus_first_valid_ciou_pp": metrics["offline_oracle"]["cIoU_pct"] - metrics["first_valid_unique"]["cIoU_pct"],
        "images_oracle_better_than_first_valid": better_first,
        "images_oracle_tied_with_first_valid": tied_first,
        "images_oracle_better_than_greedy": better_greedy,
        "oracle_minus_greedy_ciou_bootstrap_95_pp": bootstrap_ci(selected["greedy"], selected["offline_oracle"]),
        "oracle_minus_first_valid_ciou_bootstrap_95_pp": bootstrap_ci(selected["first_valid_unique"], selected["offline_oracle"]),
    }


def policy_rows(groups: list[dict], split: str, kind: str, model: dict) -> tuple[list[dict], list[dict]]:
    selected, decisions = [], []
    for group in groups:
        if group["split"] != split:
            continue
        rows = group["actions"]
        if kind == "first_valid_unique":
            chosen = rows[1] if len(rows) > 1 else rows[0]
        elif kind == "ridge":
            scores = [float(((r["features"] - model["mean"]) / model["scale"]) @ model["coef"] + model["intercept"])
                      for r in rows[1:]]
            best = int(np.argmax(scores)) if scores else None
            chosen = rows[best + 1] if best is not None and scores[best] > 0.0 else rows[0]
        elif kind == "pairwise":
            scores = [float(((r["features"] - model["mean"]) / model["scale"]) @ model["coef"])
                      for r in rows]
            idx = int(np.argmax(scores))
            chosen = rows[idx]
        elif kind == "oracle":
            chosen = max(rows, key=lambda r: r["gain"])
        elif kind == "greedy":
            chosen = rows[0]
        else:
            raise ValueError(kind)
        selected.append(chosen["metrics"])
        decisions.append({"image_id": group["image_id"], "candidate": chosen["candidate"], "gain": chosen["gain"]})
    return selected, decisions


def evaluate_model(groups: list[dict], split: str, name: str, kind: str, model: dict) -> dict:
    selected, decisions = policy_rows(groups, split, kind, model)
    baseline, rule = policy_rows(groups, split, "greedy", {}), policy_rows(groups, split, "first_valid_unique", {})
    metrics = aggregate(selected)
    metrics["delta_ciou_vs_greedy_pp"] = metrics["cIoU_pct"] - aggregate(baseline[0])["cIoU_pct"]
    metrics["delta_ciou_vs_first_valid_pp"] = metrics["cIoU_pct"] - aggregate(rule[0])["cIoU_pct"]
    metrics["ci_vs_greedy_95_pp"] = bootstrap_ci(baseline[0], selected)
    metrics["ci_vs_first_valid_95_pp"] = bootstrap_ci(rule[0], selected)
    metrics["win_tie_loss_vs_first_valid"] = {
        "wins": sum(a["iou"] > b["iou"] + PAIR_TIE_EPS for a, b in zip(selected, rule[0])),
        "ties": sum(abs(a["iou"] - b["iou"]) <= PAIR_TIE_EPS for a, b in zip(selected, rule[0])),
        "losses": sum(a["iou"] < b["iou"] - PAIR_TIE_EPS for a, b in zip(selected, rule[0])),
    }
    if kind == "ridge":
        samples = [g for g in groups if g["split"] == split]
        pred, target = [], []
        for g in samples:
            for r in g["actions"][1:]:
                pred.append(float(((r["features"] - model["mean"]) / model["scale"]) @ model["coef"] + model["intercept"]))
                target.append(r["gain"])
        metrics["action_gain_mae"] = float(np.mean(np.abs(np.asarray(pred) - target)))
        metrics["action_gain_spearman"] = spearman(pred, target)
    elif kind == "pairwise":
        pairs = correct = 0
        for g in groups:
            if g["split"] != split:
                continue
            rows = g["actions"]
            scores = [float(((r["features"] - model["mean"]) / model["scale"]) @ model["coef"])
                      for r in rows]
            for i in range(len(rows)):
                for j in range(i + 1, len(rows)):
                    dy = rows[i]["gain"] - rows[j]["gain"]
                    if abs(dy) <= PAIR_TIE_EPS:
                        continue
                    ds = scores[i] - scores[j]
                    pairs += 1
                    correct += int((dy > 0) == (ds > 0))
        metrics["within_image_pairwise_accuracy"] = correct / pairs if pairs else None
        metrics["within_image_evaluated_pairs"] = pairs
    return {"policy": name, "metrics": metrics, "selected_candidates": decisions}


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"Refusing to overwrite {OUT}")
    groups, filtering = load_groups()
    train = [g for g in groups if g["split"] == "train150"]
    dev = [g for g in groups if g["split"] == "dev50"]
    if (len(train), len(dev), sum(len(g["actions"]) - 1 for g in train),
            sum(len(g["actions"]) - 1 for g in dev)) != (150, 50, 175, 62):
        raise ValueError("Unexpected split or valid-action counts; stopping without overwriting existing outputs")

    x_train = np.stack([a["features"] for g in train for a in g["actions"]])
    y_train = np.asarray([a["gain"] for g in train for a in g["actions"]], dtype=float)
    mean, scale = x_train.mean(axis=0), x_train.std(axis=0)
    scale[scale == 0] = 1.0
    ridge = fit_ridge(x_train, y_train, RIDGE_ALPHA)
    pair_coef, pair_meta = fit_pairwise(groups, mean, scale)
    pairwise = {"mean": mean, "scale": scale, "coef": pair_coef, **pair_meta}

    headroom = {split: summarize_headroom(groups, split) for split in ("train150", "dev50")}
    model_results = [
        evaluate_model(groups, "dev50", "first_valid_unique", "first_valid_unique", {}),
        evaluate_model(groups, "dev50", "mask_aware_ridge_alpha_10", "ridge", ridge),
        evaluate_model(groups, "dev50", "mask_aware_pairwise_logistic", "pairwise", pairwise),
    ]

    old_feature_names = json.loads((EVAL_DIR / "frozen_model.json").read_text())["feature_names"]
    result = {
        "experiment": "mask_aware_pairwise_train_dev_20261212",
        "scope": "CPU-only offline reranking diagnostic; no held-out images were loaded; no GPU training.",
        "data": {"train_images": len(train), "dev_images": len(dev),
                 "train_valid_alternatives": sum(len(g["actions"]) - 1 for g in train),
                 "dev_valid_alternatives": sum(len(g["actions"]) - 1 for g in dev),
                 "train_positive_gain_alternatives": sum(a["gain"] > 0 for g in train for a in g["actions"][1:]),
                 "train_nonpositive_gain_alternatives": sum(a["gain"] <= 0 for g in train for a in g["actions"][1:]),
                 "dev_positive_gain_alternatives": sum(a["gain"] > 0 for g in dev for a in g["actions"][1:]),
                 "dev_nonpositive_gain_alternatives": sum(a["gain"] <= 0 for g in dev for a in g["actions"][1:]),
                 **filtering},
        "mask_aware_feature_names": old_feature_names + MASK_FEATURE_NAMES,
        "candidate_space_headroom": headroom,
        "models": {
            "ridge": {"alpha": RIDGE_ALPHA, "features": len(mean)},
            "pairwise": {"l2": PAIRWISE_L2, "features": len(mean), **pair_meta},
        },
        "dev_policies": model_results,
        "operational_caveat": "Mask-aware reranking uses each candidate segmentation mask; each candidate therefore already incurred a SimpleClick call. This is not a pre-call gate and cannot claim those calls were avoided.",
        "interpretation_note": "The offline oracle uses GT and is only an upper-bound diagnostic, never a deployable policy.",
    }
    OUT.mkdir(parents=True)
    (OUT / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    (OUT / "README.md").write_text(
        "# Mask-aware pairwise ranking diagnostic\n\n"
        "CPU-only, image-split train/dev experiment on the existing 200-image candidate pool. "
        "No held-out image IDs are loaded and no GPU training is performed.\n\n"
        "The mask-aware features describe the proposed candidate's segmentation mask relative to the initial greedy mask. "
        "Because these features require running SimpleClick for each candidate, this experiment is an offline reranker diagnostic, "
        "not evidence of a pre-SimpleClick compute-saving gate. Ground truth is used only for training labels and local evaluation.\n\n"
        "The summary reports train/dev candidate-oracle headroom, a mask-aware Ridge control, a pairwise logistic ranker, "
        "and comparisons against greedy and first-valid policies. The 12-image held-out set is untouched.\n"
    )
    print(json.dumps({
        "data": result["data"],
        "headroom": {s: {k: v for k, v in h.items() if k != "policies"} | {
            "policy_ciou": {n: round(m["cIoU_pct"], 3) for n, m in h["policies"].items()}
        } for s, h in headroom.items()},
        "dev_models": [{"policy": r["policy"], "metrics": r["metrics"]} for r in model_results],
        "output": str(OUT / "summary.json"),
    }, indent=2))


if __name__ == "__main__":
    main()
