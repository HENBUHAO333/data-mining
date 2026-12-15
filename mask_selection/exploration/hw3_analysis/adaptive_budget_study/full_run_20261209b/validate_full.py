#!/usr/bin/env python3
"""Validate a full no-GT train/dev candidate generation run."""
import argparse
import hashlib
import json
import re
from pathlib import Path


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--candidates", required=True, type=Path)
    p.add_argument("--annotation", required=True, type=Path)
    p.add_argument("--input-manifest", required=True, type=Path)
    p.add_argument("--run-manifest", required=True, type=Path)
    p.add_argument("--repo", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    if a.output.exists():
        raise SystemExit(f"Refusing to overwrite {a.output}")
    from sys import path as sys_path
    sys_path.insert(0, str(a.repo / "segagent"))
    from evaltools.prm_k1_runtime import parse_qwen_click

    annotations = json.loads(a.annotation.read_text())["data"]
    input_manifest = json.loads(a.input_manifest.read_text())
    records = json.loads(a.candidates.read_text())
    run = json.loads(a.run_manifest.read_text())
    options = run.get("options", {})
    errors = []
    if sha(a.annotation) != input_manifest.get("no_gt_annotation_sha256"):
        errors.append("input annotation SHA-256 mismatch")
    if len(annotations) != 200 or len(records) != 200 or len(input_manifest.get("samples", [])) != 200:
        errors.append("expected exactly 200 rows in input, result and manifest")
    if run.get("annotation_sha256") != sha(a.annotation) or run.get("indices") != list(range(200)):
        errors.append("run journal identity differs from frozen 200-row input")
    expected_options = {"strategy": "sample", "num_candidates": 4, "seed": 20261208,
                        "temperature": 1.0, "top_p": 0.9, "score_candidates": True}
    if any(options.get(k) != v for k, v in expected_options.items()):
        errors.append("run settings differ from frozen K=1/K=2, R=3 protocol")

    per_image = []
    for i, (ann, manifest_row, rec) in enumerate(zip(annotations, input_manifest.get("samples", []), records)):
        if ann.get("gt_ann", {}).get("segmentation") is not None:
            errors.append(f"GT mask leaked into runtime input at row {i}")
        if set(ann.get("gt_ann", {})) != {"caption", "segmentation"}:
            errors.append(f"unexpected annotation fields at row {i}")
        image_id = int(ann["image_name"])
        if (manifest_row.get("sample_index") != i or manifest_row.get("image_id") != image_id
                or rec.get("index") != i or rec.get("caption") != ann["gt_ann"]["caption"]
                or rec.get("height") != ann["height"] or rec.get("width") != ann["width"]):
            errors.append(f"sample identity mismatch at row {i}")
        stem = re.search(r"(\d+)$", Path(rec.get("img_path", "")).stem)
        if stem is None or int(stem.group(1)) != image_id:
            errors.append(f"image path ID mismatch at row {i}")
        candidates = rec.get("pred_list", [])
        if len(candidates) != 4 or [c.get("candidate") for c in candidates] != [0, 1, 2, 3]:
            errors.append(f"expected four ordered candidates at row {i}")
            continue
        seen = {}
        distinct = score_calls = 0
        for j, c in enumerate(candidates):
            parsed = parse_qwen_click(c.get("outputs"), rec["height"], rec["width"])
            if parsed != c.get("clicks") or bool(parsed is not None) != bool(c.get("valid")):
                errors.append(f"action parser mismatch at row {i}, candidate {j}")
            if not c.get("valid"):
                if c.get("mask") is not None:
                    errors.append(f"invalid action has a mask at row {i}, candidate {j}")
                continue
            if c.get("mask") is None:
                errors.append(f"valid action lacks a mask at row {i}, candidate {j}")
            click = (bool(c["clicks"]["is_positive"]), tuple(c["clicks"]["coords"]))
            if click in seen:
                if c.get("duplicate_of") != seen[click]:
                    errors.append(f"duplicate pointer mismatch at row {i}, candidate {j}")
                if c.get("self_score_output") is not None:
                    errors.append(f"duplicate paid an unexpected score call at row {i}, candidate {j}")
            else:
                if c.get("duplicate_of") is not None:
                    errors.append(f"distinct click marked duplicate at row {i}, candidate {j}")
                seen[click] = j
                distinct += 1
                if c.get("self_score_output") is not None:
                    score_calls += 1
        if not candidates[0].get("valid"):
            errors.append(f"greedy baseline action invalid at row {i}")
        summary = rec.get("first_click_candidates", {})
        if (summary.get("requested") != 4 or summary.get("distinct_clicks") != distinct
                or summary.get("model_calls") != 4 + score_calls
                or summary.get("segmentation_calls") != distinct):
            errors.append(f"call accounting mismatch at row {i}")
        per_image.append({"sample_index": i, "image_id": image_id,
                          "split": manifest_row.get("split"), "valid_greedy": bool(candidates[0].get("valid")),
                          "distinct_candidates": distinct, "score_calls": score_calls,
                          "model_calls": summary.get("model_calls"),
                          "segmentation_calls": summary.get("segmentation_calls")})

    result = {
        "run_id": input_manifest.get("run_id"),
        "scope": "technical and protocol validation only; no GT quality metrics read",
        "n_images": len(per_image),
        "train150_count": sum(r.get("split") == "train150" for r in input_manifest.get("samples", [])),
        "dev50_count": sum(r.get("split") == "dev50" for r in input_manifest.get("samples", [])),
        "generation_calls": sum(4 for _ in per_image),
        "self_score_calls": sum(r["score_calls"] for r in per_image),
        "simpleclick_calls": sum(r["segmentation_calls"] for r in per_image),
        "all_greedy_actions_valid": bool(per_image) and all(r["valid_greedy"] for r in per_image),
        "errors": errors,
        "passed": not errors,
        "source_sha256": {"candidates": sha(a.candidates), "annotation": sha(a.annotation),
                          "input_manifest": sha(a.input_manifest), "run_manifest": sha(a.run_manifest),
                          "validator": sha(Path(__file__))},
        "per_image": per_image,
    }
    a.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "per_image"}, ensure_ascii=False, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
