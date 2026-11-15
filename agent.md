# Agent notes for the SegAgent HW3 project

## Project and scope

This public repository contains a partial baseline reproduction of SegAgent-Qwen with SimpleClick for a Data Mining HW3 project. Read `README.md` and the latest experiment outputs before changing code or making claims. The copied upstream SegAgent and SimpleClick code retains its original license files.

The completed experiment is **inference with released checkpoints**, not model training. It evaluates 100 expressions from 100 distinct images in RefCOCO+ validation, selected with a fixed seed. This is not the full validation set and is not a uniform random sample of all validation expressions. The paper reports 72.49% cIoU on its full validation split; do not present the 100-sample results as a direct full-split reproduction.

The recorded seven-step run scored all 100 expressions. Last-valid-mask selection produced 68.95% cIoU and 72.11% mean per-expression IoU. Offline selection by predicted `Current IOU` produced 71.19% cIoU and 74.56% mean IoU on the same trajectories. The local scorer maps the highest-scored step to the preceding mask, with a first-mask fallback; equivalence to the paper's selection procedure remains unverified. See `results/` and the report for details. Treat these figures as historical measurements, not assumptions about new runs.

## Files and reproducibility

- `segagent/evaltools/`: adapted evaluation entry points, offline scorer, and per-sample journal.
- `segagent/third_party/SimpleClick/`: included upstream source and license, with a checkpoint-loading compatibility change.
- `patches/qwen-tokenizer-init.patch`: compatibility patch for a separate, writable copy of the downloaded model. Preserve the original checkpoint and source.
- `results/predictions.json`: released 100-sample trajectories, predicted masks, and ground-truth masks; `results/sample_ids.json` identifies the subset. Other result files contain scores and trajectory analyses.
- `scripts/rebuild_subset.py` and `scripts/analyze_trajectories.py`: reconstruct the subset from the original annotations and analyze saved trajectories. Consult `README.md` for commands and dependencies.
- `report/HW3_SegAgent_Report.tex` and `report/HW3_SegAgent_Report.pdf`: NeurIPS-template report source and the current PDF; figures and style are in the same directory.
- `tests/`: journal and CPU offline-scoring tests. Run `python3 -m unittest discover -s tests -v` in an environment with the dependencies documented in `README.md`.

The environment freeze is a record of the measured run, not a verified clean-install recipe. Restoring the saved runtime on a fresh GPU machine has not been verified. Results from existing trajectories can be scored and analyzed on CPU without renting a GPU.

Resume only with a compatible manifest, the same inputs, settings, paths, model, and relevant code, and no other writer. The journal checks selected code and dependency fingerprints; model shard checks use sizes and modification times rather than full hashes on every resume. Use a fresh output directory for a changed configuration.

## Reporting and research

- Keep ground truth for offline scoring and analysis; do not use it for action selection in the reported inference baseline.
- A first-step IoU below 10% is an exploratory low-overlap proxy, not proof of wrong-instance selection. Do not generalize the 15-sample recovery statistic to the full dataset.
- Step-wise plots are prefixes from the saved seven-step trajectories, not independent reruns at different click budgets. Separate cIoU from mean IoU and report the evaluated sample count and selection rule.
- Distinguish proposed preference learning and other future experiments from work actually completed. Update the report, source, generated PDF, and results consistently when a relevant result changes. Follow the course's AI-use disclosure and individual-work requirements.

## Resource and credential safety

Before **each** Runpod resource-state action, explain the intended operation, affected resource, and available cost information, and obtain the user's confirmation for that specific action. This includes deploying, starting, stopping, restarting, terminating, or resizing a Pod and creating, changing, or deleting network volumes. Read-only inspection does not require this confirmation. Do not assume a previous confirmation authorizes a different action.

Never commit or print passwords, access tokens, Runpod S3 credentials, private SSH keys, or local authentication files. Do not ask the user to paste secrets into chat. Keep model checkpoints, bulk datasets, generated environments, and run directories out of Git; the explicitly committed 100-sample predictions and report artifacts are intentional exceptions. Before any upload, review the exact staged files and scan for sensitive material; `.gitignore` alone is not sufficient. Preserve existing work and avoid destructive Git operations or force pushes.
