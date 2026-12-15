# Section 4 · From click search to mask selection

These are the early experiments in *When Should a Segmentation Agent Reject a Correction?* The studies reused development images and sometimes used different generation settings. Compare methods on the same saved pool. The final experiment uses a separate 500-image evaluation set. See the [final experiment](../README.md) for the main evidence.

## Reproduce the early tables

From the repository root on branch `codex/mask-selection`, run

    python3 mask_selection/exploration/check.py

This command uses only the Python standard library. It reads numeric records, recomputes the two exploratory tables and checks additional reported values. It requires no credentials, network access, model weights or GPU. Zero exit status and the message “Section 4 checks passed.” indicate success.

| Report | Experiment and source | Records and interpretation |
|---|---|---|
| §4 | [First-click generator](hw3_submission/scripts/run_first_click_candidates.py) and [scorer](hw3_submission/scripts/eval_first_click_candidates.py) | [Sampling](results/sampling16.json) and [region masking](results/masking16.json) on 16 difficult images selected using labels. These are case diagnostics. |
| §4.1, Table 2 | [Single-strategy ranker](hw3_analysis/live_20261201/train_pairwise.py), [joint ranker](hw3_analysis/live_20261201/train_pairwise_joint.py), [prefix analysis](hw3_analysis/live_20261201/analyze_prefix_tradeoff.py) | [Per-image counts](results/search.csv) for 300 validation images. The joint ranker uses both proposal strategies. Masking previously proposed regions reduced cIoU. |
| §4.1 | [Continuation](hw3_submission/scripts/continue_first_click_candidates.py) and [trajectory analysis](hw3_analysis/live_20261201/eval_two_click_prefix.py) | [First two clicks](results/steps_1_2.json) and [seven clicks](results/step_7.json). Continuation used model self-scores. The sampling advantage faded with additional clicks. |
| §4.1 | [Restart](hw3_analysis/restart_study/), [positive prompt](hw3_analysis/restart_positive_pilot/), [stopping](hw3_analysis/stop_policy_study/evaluate.py) | [40 images](results/restart40.json), [revised prompt on ten](results/restart10.json), [stopping replay](results/stopping.json). Invalid restarts kept the original mask. |
| §4.1 | [Binary search budget](hw3_analysis/adaptive_budget_study/train_binary_gate.py), [repeated trials](hw3_analysis/adaptive_budget_study/full_run_20261209b/score_train_gate.py), [uncertainty](hw3_analysis/adaptive_budget_study/run_risk_aware_controller.py) | [Development](results/budget_dev.json), [300-image replay](results/budget300.json), [repeat results](results/budget_repeat.json), [deferrals](results/risk.json). Deferrals kept the first mask. No human decisions were collected. |
| §4.2 | [Decision Agent](hw3_analysis/decision_agent_study/prototype_20261210a/), [penalty and loss ablations](hw3_analysis/decision_agent_study/ablation_20261210a/), [frozen check](hw3_analysis/decision_agent_study/heldout_eval_20261210a/), [mask features](hw3_analysis/decision_agent_study/mask_aware_pairwise_20261212/) | [Prototype](results/prototype.json), [ablations](results/ablation.json), [12-image check](results/frozen12.json) and [mask-based comparison](results/mask_aware.json). The simple first-valid rule captured most of the benefit of extra proposals. |
| §4.2 | [Four objectives and training configuration](hw3_analysis/decision_agent_study/training_batch_20261212/) | [12 runs](results/heads.csv) and [averages](results/methods.csv). The 400 fitting and 100 calibration images precede a separate 50-image development comparison. |
| §4.2, Table 3 | [Box recovery](hw3_analysis/decision_agent_study/box_recovery_20261213/) and [two-mask prediction](hw3_analysis/decision_agent_study/mask_selection_20261213/) | [Center membership](results/centers.csv) and [out-of-fold choices](results/boxes.csv) for 91 eligible images. A center inside the target can still give a poor mask. |
| §4.2 | [First multi-candidate selector](hw3_analysis/decision_agent_study/multi_candidate_20261214/) | [1,305 candidates](results/candidates1305.csv) and [400 decisions](results/decisions400.csv). Boxes increased the attainable mean IoU but the geometric selector made more severe errors. Historical clicks used A100 and box masks used MPS. |

## How the replay works

- Table 2 uses the same image IDs and greedy masks for both strategies. Each row in `search.csv` records the strategy, image, number of requested starts, policy, zero-based selected index, intersection and union in pixels. Shorter searches are prefixes of eight-request runs. [search_counts.py](search_counts.py) extracts these records from the original candidate caches with the fitted ranker and authorized images and labels. It takes the live experiment folder, split folder, COCO image folder and output CSV path in that order.
- Table 3 joins the original mask A and the first recovered box mask B by image ID. The inside-mask rule switches only when the center lies within A. The other three decisions use stored out-of-fold predictions. Gains and losses exceed one IoU point. A loss exceeding ten points also counts as severe.
- All table scores pool pixel intersections and unions before dividing. Additional checks use saved model summaries or seed-level scores. The script checks that the 300-image and 400-image sets are disjoint from final evaluation IDs. It does not retrain the models or verify independence from backbone pretraining.

## Scope and attribution

The historical scripts under `hw3_analysis/` and `hw3_submission/scripts/` document the project algorithms. Runtime paths were adjusted to use the [bundled SegAgent and SimpleClick code](../runtime/segagent/) where applicable. Upstream code and licenses remain there. The project added proposal handling, scoring, training and analysis. ChatGPT/Codex assisted with implementation and writing, as disclosed in the paper.

The public checks replay the saved numbers. The individual historical scripts also need the corresponding experiment caches, manifests, licensed RefCOCO+ and COCO inputs, model files and prior outputs in the paths they reference. Some require NumPy, SciPy, scikit-learn, Pillow, pycocotools or the PyTorch environment described in the parent README. We omit raw inputs, private run folders and weights. The [validation and retry pilot](hw3_analysis/action_reliability_study/) is included as a planned protocol implementation only. Its execution could not be verified and it contributes no measured result.
