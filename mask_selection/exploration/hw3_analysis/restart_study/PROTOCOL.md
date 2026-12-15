# Restart study: pre-run protocol

Status: prepared on 2026-12-05, before any restart model outcomes were observed. This is a frozen **development diagnostic protocol**, not a claim that a final method or threshold is already frozen. No training is planned.

## Question and arms

Starting from the same first model-generated click and first SimpleClick mask, compare (1) continuing with a positive/negative correction, (2) resetting SimpleClick and generating one fresh positive click, (3) a development-selected rule, and (4) an offline per-image IoU oracle. A path has at most two segmentation calls, excluding diagnostic replay. The oracle is not an online method and per-image IoU selection does not mathematically maximize aggregate cIoU.

Ground truth is never passed to `run_model_pair`, its prompt, the parser, or a policy. It is read only by `score_offline.py`. Input is one image, one expression and the model's first predicted mask. The historical first prediction is shown in both second-step prompts; for restart an explicit instruction says that all old tool clicks will be cleared and the mask is a previous attempt. The instruction can change model behavior as well as tool state; do not attribute any observed difference solely to reset. There is no asserted natural-language failure diagnosis supplied by GT or by a human.

Both branches use the baseline grounder, generation config and greedy decoding. Coordinates use the baseline `process_response`, followed by row = round(first * height), column = round(second * width). Out-of-bounds, unparsed, or restart-negative actions are invalid. On an invalid second action retain the first mask as fallback. On an invalid first action, retain an all-zero mask for all methods and report its count; do not omit the sample. The baseline's saved first mask must match deterministic replay exactly before either branch is accepted. The implementation resets `set_input_image` and constructs a new clicker, clearing the previous mask, transforms, click list and local logits; this still requires verification with a real GPU model.

## Sample construction

- Development: first 40 pre-existing development selection entries from the 200-image set. This is an already-used exploratory set, not held-out.
- Final **candidate**: 150 image IDs sampled with seed `20261205` from the 900 validation image IDs outside the prior 100/200/300. One original annotation and caption are selected per image. Exact IDs, record/caption indices, and annotation hashes are in `samples/manifest.json`.
- All 150 final candidate JPEGs were retrieved from COCO's public S3 bucket and checked as JPEGs; hashes are recorded in `samples/image_availability.json`. All 40 development JPEGs exist in the previous data root. Check availability and hashes again before running.
- Candidate IDs were chosen without looking at restart outcomes. The split may only become a final test set after development is complete and the rule, decoding settings, model, code and metrics are frozen. It is an image-disjoint subset of validation, not an external dataset or proof that the pretrained model has never seen these images. Audit checkpoint training-data provenance where possible.

## Development gate, fixed before restart results

Proceed to a rule-based final comparison only if all 40 samples are accounted for, replay/reset smoke tests pass, and **at least 5** development examples show an absolute per-image IoU improvement greater than 0.05 for restart versus refine, with strictly more such improvements than degradations greater than 0.05. This is a pragmatic go/no-go criterion, not a significance test. Count invalid actions as the fallback above, not as excluded samples. If this threshold is not met, report the diagnostic and stop; do not tune the gate to the result. If technically invalid, fix the implementation and rerun development in a fresh directory, documenting the change.

## Rule and final freeze

The existing `Current IOU` parsed from the **refine response to the first mask** is used as a model self-score, expected on a 0--100 scale. This is not ground-truth IoU and past calibration indicates it can be unreliable. Candidates for the threshold are `{0,20,40,60,80,100}`; restart when score < threshold. Missing, nonfinite or out-of-range scores mean refine. Pick the highest development cIoU; ties choose fewer restarts, then the lower threshold. `score_offline.py --split development` records the threshold and configuration hash in a new file. A rule threshold of 0 means never restart.

Before looking at any final outputs, preserve the code and configuration fingerprint, threshold file, list of 150 candidate IDs, no-GT policy, and primary metric. If development identifies a major unsupported issue, revise the protocol and obtain a new independent final list if existing final outcomes were examined.

## Metrics, failures and costs

Primary: cIoU = sum of pixel intersections / sum of pixel unions at the end of each two-call path. Also report per-image mean IoU, IoU >= 0.5 hit rate, recovery count/denominator among first IoU < 0.5, deterioration count/denominator among first IoU >= 0.5, restart count and invalid-action count. Report paired image-level bootstrap 95% intervals for cIoU differences, recomputing sums for each resample. Do not infer target identity errors from IoU alone; inspect cases manually.

The rule must generate the refine response to obtain its score. If it then chooses restart, the refine **model** call is incurred even though the refine segmentation call is not needed online; then an additional restart generation call occurs. The score script reconstructs these online model/segmentation counts, excluding the paired experiment's diagnostic replay. The actual diagnostic model calls, segmentation calls, per-generation and segmentation timings and replay overhead are stored in predictions. Shared initial calls and load/startup are not free. Report real wall time of actual runs separately; reconstructed policy costs are not independently measured end-to-end timings. The oracle cannot run online without executing both branches and GT.

## Output contract and restrictions

`run_gpu.py` creates a new output directory, writes `config.json`, append-only `records.jsonl`, and complete `predictions.json`. Each record contains image ID, RLE masks `first/refine/restart` (null is blank), `initial_valid`, 0--100 `self_score` or null, branch `valid` flags, raw outputs, actions and diagnostic counts/timings. `predictions.json` also has `annotation_sha256` and `config_sha256`; its records must cover the entire selected split exactly. The scorer refuses incomplete files and an existing destination. Development threshold and final predictions must have the same configuration fingerprint.

The runner records model weight and checkpoint hashes and selected source hashes, but this is not a complete environment lock or a verified clean-install recipe. Preserve full package/CUDA/driver versions and random seeds separately. No resumption is implemented: an interrupted batch leaves a partial journal, which must not be scored as a full experiment. After a GPU smoke test, add durable resume only if needed and test it before a large batch.
