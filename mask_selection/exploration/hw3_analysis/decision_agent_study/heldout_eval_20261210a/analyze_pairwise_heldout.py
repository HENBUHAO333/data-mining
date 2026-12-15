#!/usr/bin/env python3
"""Derive per-image outcomes, paired cIoU bootstrap intervals, and call-time proxies."""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EVAL_DIR = HERE / "local_eval"
RUN_DIR = HERE / "remote_results/frozen_decision_agent_heldout_20261210a"


def decode_counts(value):
    if isinstance(value, list):
        return value
    counts = []
    pos = 0
    while pos < len(value):
        number = 0
        shift = 0
        while True:
            char = ord(value[pos]) - 48
            pos += 1
            number |= (char & 0x1F) << shift
            has_next = char & 0x20
            shift += 5
            if not has_next:
                if char & 0x10:
                    number |= -1 << shift
                break
        if len(counts) > 2:
            number += counts[-2]
        counts.append(number)
    return counts


def decode_mask(rle, height, width):
    total = height * width
    mask = np.zeros(total, dtype=np.bool_)
    index = 0
    foreground = False
    for run in decode_counts(rle["counts"]):
        end = index + int(run)
        if foreground:
            mask[index:end] = True
        index = end
        foreground = not foreground
    if index != total:
        raise ValueError(f"RLE length {index} does not match image size {total}")
    return mask


def mask_metrics(prediction, ground_truth):
    intersection = int(np.count_nonzero(prediction & ground_truth))
    union = int(np.count_nonzero(prediction | ground_truth))
    return {
        "intersection": intersection,
        "union": union,
        "iou": intersection / union if union else 1.0,
    }


def action_key(candidate):
    click = candidate.get("clicks") or {}
    return bool(click.get("is_positive")), tuple(click.get("coords", ()))


def aggregate(rows):
    inter = sum(row["intersection"] for row in rows)
    union = sum(row["union"] for row in rows)
    ious = [row["iou"] for row in rows]
    return {
        "n_images": len(rows),
        "cIoU_pct": 100 * inter / union if union else 100.0,
        "mean_IoU_pct": 100 * float(np.mean(ious)),
        "iou_at_least_0_5": sum(iou >= 0.5 for iou in ious),
        "intersection": inter,
        "union": union,
    }


def paired_bootstrap_ci(left_rows, right_rows, samples, indices):
    differences = np.empty(len(indices), dtype=float)
    for i, sample in enumerate(indices):
        left = aggregate([left_rows[int(j)] for j in sample])["cIoU_pct"]
        right = aggregate([right_rows[int(j)] for j in sample])["cIoU_pct"]
        differences[i] = left - right
    return [float(x) for x in np.quantile(differences, [0.025, 0.975])]


def policy_times(records, choices):
    results = {}
    for policy in ("greedy_k1", "first_valid_unique", "frozen_decision_agent"):
        generation_seconds = 0.0
        segment_seconds = 0.0
        generation_calls = 0
        simpleclick_calls = 0
        for record, choice in zip(records, choices):
            candidates = record["pred_list"]
            selected = choice[policy]["selected_candidate"]
            last_generated = choice[policy]["last_generated_candidate"]
            generation_calls += last_generated + 1
            generation_seconds += sum(
                float(candidates[index].get("seconds", {}).get("generate", 0.0))
                for index in range(last_generated + 1)
            )
            segment_indexes = {0}
            if selected != 0:
                segment_indexes.add(selected)
            simpleclick_calls += len(segment_indexes)
            segment_seconds += sum(
                float(candidates[index].get("seconds", {}).get("segment", 0.0))
                for index in segment_indexes
            )
        results[policy] = {
            "generation_calls": generation_calls,
            "simpleclick_calls": simpleclick_calls,
            "generation_call_seconds_sum": generation_seconds,
            "simpleclick_call_seconds_sum": segment_seconds,
            "observed_call_seconds_sum": generation_seconds + segment_seconds,
            "timing_scope": "Sum of candidate-pool per-call timings for the calls a policy would use; excludes wall-clock orchestration and is not isolated end-to-end runtime.",
        }
    return results


def main():
    predictions = json.loads((RUN_DIR / "results.json").read_text())
    gt_rows = json.loads((EVAL_DIR / "refcoco+_heldout_gt.json").read_text())["data"]
    previous = json.loads((EVAL_DIR / "heldout_evaluation.json").read_text())
    summary = json.loads((RUN_DIR / "run_summary.json").read_text())
    prior_rows = {int(row["image_id"]): row for row in previous["per_image"]}
    gt_by_id = {int(row["image_name"]): row for row in gt_rows}
    if len(predictions) != len(gt_rows) or len(predictions) != previous["n_images"]:
        raise ValueError("Prediction, GT, and evaluation row counts differ")

    policy_rows = {
        "greedy_k1": [],
        "first_valid_unique": [],
        "frozen_decision_agent": [],
        "offline_oracle": [],
    }
    choices = []
    image_rows = []
    for record in predictions:
        image_id = int(record["image_id"])
        choice_info = prior_rows[image_id]
        height, width = int(record["height"]), int(record["width"])
        gt = decode_mask(gt_by_id[image_id]["gt_ann"]["segmentation"], height, width)
        candidates = record["pred_list"]
        metrics_by_candidate = {}
        valid_unique = []
        seen = {action_key(candidates[0])}
        for position, candidate in enumerate(candidates):
            if not candidate.get("valid") or candidate.get("mask") is None or candidate.get("clicks") is None:
                continue
            key = action_key(candidate)
            if position and (candidate.get("duplicate_of") is not None or key in seen):
                continue
            if position:
                seen.add(key)
            candidate_id = int(candidate["candidate"])
            metrics_by_candidate[candidate_id] = mask_metrics(
                decode_mask(candidate["mask"], height, width), gt
            )
            valid_unique.append(candidate_id)

        greedy_id = 0
        rule_id = choice_info["first_valid_candidate"] or 0
        agent_id = choice_info["learned_candidate"] or 0
        oracle_id = max(valid_unique, key=lambda candidate_id: metrics_by_candidate[candidate_id]["iou"])
        selected_ids = {
            "greedy_k1": {"selected_candidate": greedy_id, "last_generated_candidate": 0},
            "first_valid_unique": {
                "selected_candidate": int(rule_id),
                "last_generated_candidate": int(choice_info["first_valid_candidate"] if choice_info["first_valid_candidate"] is not None else 3),
            },
            "frozen_decision_agent": {
                "selected_candidate": int(agent_id),
                "last_generated_candidate": int(choice_info["learned_candidate"] if choice_info["learned_candidate"] is not None else 3),
            },
            "offline_oracle": {"selected_candidate": int(oracle_id), "last_generated_candidate": 3},
        }
        choices.append(selected_ids)
        for policy, choice in selected_ids.items():
            policy_rows[policy].append(metrics_by_candidate[choice["selected_candidate"]])

        item = {"image_id": image_id}
        for policy in policy_rows:
            candidate_id = selected_ids[policy]["selected_candidate"]
            item[f"{policy}_candidate"] = candidate_id
            item[f"{policy}_IoU_pct"] = 100 * metrics_by_candidate[candidate_id]["iou"]
        for left, right in (
            ("first_valid_unique", "greedy_k1"),
            ("frozen_decision_agent", "greedy_k1"),
            ("frozen_decision_agent", "first_valid_unique"),
            ("offline_oracle", "first_valid_unique"),
        ):
            delta = item[f"{left}_IoU_pct"] - item[f"{right}_IoU_pct"]
            item[f"{left}_minus_{right}_IoU_pp"] = delta
        image_rows.append(item)

    metrics = {policy: aggregate(rows) for policy, rows in policy_rows.items()}
    rng = np.random.default_rng(20261210)
    indices = rng.integers(0, len(predictions), size=(10000, len(predictions)))
    comparisons = {}
    for left, right in (
        ("first_valid_unique", "greedy_k1"),
        ("frozen_decision_agent", "greedy_k1"),
        ("frozen_decision_agent", "first_valid_unique"),
        ("offline_oracle", "first_valid_unique"),
    ):
        comparisons[f"{left}_minus_{right}"] = {
            "delta_cIoU_pp": metrics[left]["cIoU_pct"] - metrics[right]["cIoU_pct"],
            "paired_image_bootstrap_95_ci_pp": paired_bootstrap_ci(
                policy_rows[left], policy_rows[right], 10000, indices
            ),
        }

    wins = {}
    for left, right in (
        ("first_valid_unique", "greedy_k1"),
        ("frozen_decision_agent", "greedy_k1"),
        ("frozen_decision_agent", "first_valid_unique"),
        ("offline_oracle", "first_valid_unique"),
    ):
        deltas = [row[f"{left}_minus_{right}_IoU_pp"] for row in image_rows]
        wins[f"{left}_vs_{right}"] = {
            "wins": sum(delta > 1e-12 for delta in deltas),
            "ties": sum(abs(delta) <= 1e-12 for delta in deltas),
            "losses": sum(delta < -1e-12 for delta in deltas),
            "mean_per_image_IoU_delta_pp": float(np.mean(deltas)),
        }

    timings = policy_times(predictions, choices)
    for policy, timing in timings.items():
        expected = previous["simulated_policy_prefix_costs"][policy]
        if timing["generation_calls"] != expected["generation_calls"] or timing["simpleclick_calls"] != expected["simpleclick_calls"]:
            raise ValueError(f"Call-count mismatch for {policy}: {timing} vs {expected}")
    per_candidate_call_seconds = sum(
        float(candidate.get("seconds", {}).get("generate", 0.0))
        + float(candidate.get("seconds", {}).get("segment", 0.0))
        for record in predictions for candidate in record["pred_list"]
    )
    measured_full_pool_seconds = float(summary["loop_seconds_this_process"])
    output = {
        "experiment": previous["experiment"],
        "n_images": len(predictions),
        "image_level_policy_metrics": metrics,
        "pairwise_cIoU": comparisons,
        "pairwise_per_image_IoU": wins,
        "per_image": image_rows,
        "counterfactual_policy_call_time_sums": timings,
        "actual_shared_pool_run": {
            "model_load_seconds": summary["model_load_seconds"],
            "full_candidate_pool_loop_seconds": measured_full_pool_seconds,
            "sum_of_recorded_generation_plus_segment_call_seconds": per_candidate_call_seconds,
            "generation_calls": summary["actual_candidate_generation_calls"],
            "simpleclick_calls": summary["actual_simpleclick_calls"],
            "gpu_name": summary["gpu_name"],
        },
        "bootstrap": {"draws": 10000, "seed": 20261210,
                      "method": "Resample paired image IDs; recompute cIoU by summing sampled intersections and unions for each policy on every draw."},
        "limitations": [
            "The existing run materialized a shared candidate pool, not each policy as a live end-to-end run.",
            "Policy timing values sum observed per-call durations for a counterfactual call prefix; they exclude orchestration and are not isolated wall-clock timings.",
            "Only 12 images; all intervals and win/loss counts are descriptive feasibility evidence.",
        ],
    }

    # Cross-check exact aggregates and the previously reported Agent-vs-greedy interval.
    for policy in ("greedy_k1", "first_valid_unique", "frozen_decision_agent", "offline_oracle"):
        old = previous["metrics"][policy]
        new = metrics[policy]
        if abs(old["cIoU_pct"] - new["cIoU_pct"]) > 1e-9 or abs(old["mean_IoU_pct"] - new["mean_IoU_pct"]) > 1e-9:
            raise ValueError(f"Metric mismatch for {policy}: {old} vs {new}")
    old_ci = previous["frozen_decision_agent_minus_greedy_ciou_bootstrap_95_pp"]
    new_ci = comparisons["frozen_decision_agent_minus_greedy_k1"]["paired_image_bootstrap_95_ci_pp"]
    if any(abs(a - b) > 1e-9 for a, b in zip(old_ci, new_ci)):
        raise ValueError(f"Bootstrap reproduction mismatch: {old_ci} vs {new_ci}")

    (EVAL_DIR / "pairwise_image_analysis.json").write_text(json.dumps(output, indent=2) + "\n")
    lines = [
        "# Per-image and pairwise analysis",
        "",
        "## Paired cIoU comparisons",
        "",
        "All confidence intervals use 10,000 paired image bootstrap draws. Each draw resamples image IDs and recomputes cIoU from the summed intersections and unions.",
        "",
        "| Comparison | Δ cIoU (pp) | 95% paired interval (pp) |",
        "|---|---:|---:|",
    ]
    for key, label in (
        ("first_valid_unique_minus_greedy_k1", "First-valid rule − greedy K=1"),
        ("frozen_decision_agent_minus_greedy_k1", "Frozen scorer − greedy K=1"),
        ("frozen_decision_agent_minus_first_valid_unique", "Frozen scorer − first-valid rule"),
        ("offline_oracle_minus_first_valid_unique", "Offline oracle − first-valid rule (diagnostic)"),
    ):
        row = comparisons[key]
        low, high = row["paired_image_bootstrap_95_ci_pp"]
        lines.append(f"| {label} | {row['delta_cIoU_pp']:+.3f} | [{low:+.3f}, {high:+.3f}] |")
    lines += [
        "",
        "## Per-image IoU and differences",
        "",
        "Differences are percentage points of per-image IoU. Candidate 0 is the greedy K=1 output; first-valid and frozen-scoring selections use the frozen decision file.",
        "",
        "| Image ID | Greedy | Rule | Scorer | Oracle* | Rule − Greedy | Scorer − Greedy | Scorer − Rule | Oracle − Rule |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in image_rows:
        lines.append(
            f"| {row['image_id']} | {row['greedy_k1_IoU_pct']:.2f}% | {row['first_valid_unique_IoU_pct']:.2f}% | {row['frozen_decision_agent_IoU_pct']:.2f}% | {row['offline_oracle_IoU_pct']:.2f}% | {row['first_valid_unique_minus_greedy_k1_IoU_pp']:+.2f} | {row['frozen_decision_agent_minus_greedy_k1_IoU_pp']:+.2f} | {row['frozen_decision_agent_minus_first_valid_unique_IoU_pp']:+.2f} | {row['offline_oracle_minus_first_valid_unique_IoU_pp']:+.2f} |"
        )
    lines += [
        "", "*Oracle is an offline upper-bound diagnostic that uses ground truth; it is not a runnable policy.",
        "", "## Win/tie/loss counts", "",
        "| Comparison | Wins | Ties | Losses | Mean per-image Δ IoU (pp) |",
        "|---|---:|---:|---:|---:|",
    ]
    for key, label in (
        ("first_valid_unique_vs_greedy_k1", "First-valid rule − greedy K=1"),
        ("frozen_decision_agent_vs_greedy_k1", "Frozen scorer − greedy K=1"),
        ("frozen_decision_agent_vs_first_valid_unique", "Frozen scorer − first-valid rule"),
    ):
        row = wins[key]
        lines.append(f"| {label} | {row['wins']} | {row['ties']} | {row['losses']} | {row['mean_per_image_IoU_delta_pp']:+.3f} |")
    lines += ["", "## Call-time evidence", "", "| Policy | Generation calls | SimpleClick calls | Sum of observed call durations (s) |", "|---|---:|---:|---:|"]
    labels = {"greedy_k1": "Greedy K=1", "first_valid_unique": "First-valid rule", "frozen_decision_agent": "Frozen scorer"}
    for policy, label in labels.items():
        row = timings[policy]
        lines.append(f"| {label} | {row['generation_calls']} | {row['simpleclick_calls']} | {row['observed_call_seconds_sum']:.2f} |")
    lines += [
        "",
        f"The shared candidate-pool run used {summary['actual_candidate_generation_calls']} generations and {summary['actual_simpleclick_calls']} SimpleClick calls. Its measured loop time was {measured_full_pool_seconds:.2f} seconds, plus {summary['model_load_seconds']:.2f} seconds for model loading. The policy-specific timing sums above are reconstructed from logged per-call timings; they are not isolated end-to-end wall-clock measurements.",
        "",
        "## Interpretation",
        "",
        "The extra candidate search accounts for nearly all of the observed cIoU lift over greedy. The frozen scorer has no descriptive advantage over the first-valid rule on this 12-image set. This does not establish a general result; it motivates a small, separately timed policy run only if the project needs true end-to-end cost evidence.",
    ]
    (HERE / "PAIRWISE_ANALYSIS.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({
        "pairwise_cIoU": comparisons,
        "pairwise_per_image_IoU": wins,
        "counterfactual_policy_call_time_sums": timings,
        "actual_shared_pool_seconds": measured_full_pool_seconds,
        "validated_original_bootstrap_ci": new_ci,
    }, indent=2))


if __name__ == "__main__":
    main()
