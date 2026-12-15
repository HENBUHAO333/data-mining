# When Should a Segmentation Agent Reject a Correction?

Hanzhe Jiang · DATS-SHU-200 Data Mining · Final project

This package adds a learned relative-gain selector to frozen SegAgent-Qwen and SimpleClick. The [Homework 3 repository](https://github.com/HENBUHAO333/data-mining) contains the earlier 100-image validation reproduction, its inputs list, evaluation patches and saved trajectories. The final study uses a different sample and generation procedure.

## Guide to the nine-page report

[Section 4 experiments and early results](exploration/README.md) include failed restarts, budget allocation, click scoring, box recovery and the first mask selectors. Run these commands from `mask_selection/` in a checkout of the `codex/mask-selection` branch with Python 3.11 and NumPy installed.

    python3 exploration/check.py
    python3 review_checks.py

The first command uses only the standard library and reproduces Tables 2 and 3. The second runs the main audit below and checks the greedy comparison, reduction in severe losses and two-choice global ceiling in Sections 7.1–7.3. It recomputes the optimum in each of 10,000 paired resamples. The original HW3 materials remain on [main](https://github.com/HENBUHAO333/data-mining/tree/main).

## Verify the reported results on CPU

From the directory containing this file, use Python 3.11 with NumPy (tested with 2.4.4).

    python3 -m pip install numpy
    python3 audit.py

The audit needs no GPU, checkpoint, network call, photograph or segmentation label. It recomputes scores for 20 archived policies from 2,153 pairs of intersection and union counts and the saved decisions. It verifies 10,000 decisions, reruns Always Refine, fallback, oracle and rejection analyses and compares the output with the archived results. It uses 10,000 image-paired draws with seed 20261214. New files go under runs/audit. This numerical audit cannot independently regenerate the original masks.

| Final holdout of 500 images | cIoU | mIoU |
|---|---:|---:|
| Rule | 74.35 | 78.47 |
| Fusion | 80.13 | 81.65 |
| Always Refine | 81.96 | 82.57 |
| Rejection with forced fallback | 81.00 | 83.17 |
| Fusion Refine | 85.81 | 85.46 |

results/candidates.csv contains mask statistics keyed by image ID and zero-based candidate index. results/predictions.json fixes the order of image IDs and candidate picks. results/original.json holds the original training-run evaluation. results/summary.json contains replay metrics and intervals. results/frozen.json records checkpoint hashes, epochs and thresholds. The three seeds share the same images and candidate pool. The primary comparison was Fusion against the reference. Correction analyses were exploratory.

## Source and attribution

- Project code in selection.py builds the first-click pool, recovers box centers, measures mask geometry and implements thresholded selection. collect_gpu.py uses the frozen models and creates a correction only from the reference mask. heads.py fits the PCA transform and five-class gain heads. evaluate.py locks predictions before attaching evaluation labels. audit.py tests the resulting policies with the same generated candidates.
- The underlying [SegAgent](https://github.com/aim-uofa/SegAgent) evaluation runtime (base revision 21eca0a) and [SimpleClick](https://github.com/uncbiag/SimpleClick) are included with their licenses inside runtime/segagent. The bundled evaluation tree includes local compatibility patches and click adapters. The original model weights are unchanged and are not distributed. The accompanying GPU entry point runs sequentially. The measured collection used two workers on one A100 80 GB. Do not use serial driver time to reconstruct the original throughput.
- The split in split.json lists image ID, original annotation record index, caption index, partition and JPEG SHA-256. Indices are zero-based. It covers 4,000 fitting, 500 calibration and 500 evaluation images from RefCOCO+ train. The pilot reuses the first 400 fitting and 100 calibration images. The subset does not establish independence from foundation-model pretraining.

## Optional full experiment

Use Linux and local licensed copies of [SegAgent-Qwen](https://www.modelscope.cn/models/zzzmmz/SegAgent-Model), the [SegAgent RefCOCO+ train annotations](https://www.modelscope.cn/models/zzzmmz/SegAgent-Dataset), corresponding COCO train2014 JPEGs and SimpleClick cocolvis_vit_large.pth. Follow upstream license terms. The tested GPU environment used Python 3.12.3, PyTorch 2.8.0+cu128, torchvision 0.23 and Transformers 4.37.2. runtime/environment-freeze.txt records the original environment and is not a portable lock file. Use the original project's installation instructions. Apply runtime/qwen-tokenizer-init.patch to a separate trusted model runtime copy. assets.json records the expected runtime hashes. Only use trusted checkpoint code.

    python3 restore_inputs.py /path/to/refcoco+_train.json /path/to/train2014
    python3 verify_bundle.py
    python3 test_pipeline.py
    python3 run_gpu.py --stage all --refine --minutes 900 --out /absolute/new/run --model /path/to/runtime-model --checkpoint /path/to/cocolvis_vit_large.pth

The restore script validates annotation and image hashes and symlinks the local image directory. The CPU pipeline test uses synthetic inputs and requires PyTorch, Pillow, NumPy and SciPy. The final command runs GPU inference and training, writes records, frozen heads and evaluation results, and never manages or stops rented resources. The time limit is an example process limit, not a runtime estimate. Training and exact GPU determinism have not been retested on a fresh machine. Do not combine a changed configuration with an old output directory. Model thresholds are calibrated on calibration data only. Keep test labels out of model inputs.

The report discloses AI assistance in design, implementation, analysis and writing.
