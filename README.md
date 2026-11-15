# SegAgent baseline study for Data Mining HW3

This repository contains the evaluation code and results for a preliminary reproduction of **SegAgent-Qwen + SimpleClick** on a fixed subset of RefCOCO+ validation. It is based on [SegAgent](https://github.com/aim-uofa/SegAgent) commit `21eca0a76a800440f3e4d8a8300b65f59f8dc782`, with the necessary SimpleClick source included under `segagent/third_party/SimpleClick`. Their original license files are preserved. Model weights, images, annotations, private keys, and credentials are not included.

## Results and scope

On a fixed subset of 100 expressions from 100 distinct images, the released checkpoints achieved **68.95% cIoU** and **72.11% mean per-expression IoU** using the last valid mask, and **71.19% cIoU** and **74.56% mean IoU** using offline model-predicted-IoU mask selection. Both use the same saved trajectories and a maximum of 7 clicks. All 100 were scored. This is an inference experiment, not model training and not a reproduction of the complete validation-set result. The published paper reports 72.49% cIoU on the full RefCOCO+ validation set; the precise mapping between predicted scores and masks still needs verification before the scores can be compared. The local model-score rule selects the preceding mask for the highest parsed score (or the first mask when the maximum is at step zero). All 700 scores were parsed; this is not a verified exact reimplementation of the paper's selection procedure.

`results/predictions.json` contains the saved model outputs, seven-step mask trajectories, and ground-truth masks for these 100 expressions. `results/summary.json`, `results/offline_metrics.txt`, `results/sample_scores.csv`, and `results/sample_ids.json` preserve the original run summary and subset identity. The `predictions_sel*_clickNone.*` files contain the offline score outputs for both selection rules. The report is in `report/`. In the CSV each expression row is followed by an image summary row (`mask_idx=-1`); the 200 rows do not represent 200 samples.

## Prerequisites

- Linux with an NVIDIA GPU and a compatible PyTorch environment. The measured run used an A100 80 GB with Python 3.12.3, PyTorch 2.8.0+cu128, torchvision 0.23.0, and Transformers 4.37.2. `environment-freeze.txt` records the observed environment; it is a snapshot, not a tested portable installation recipe. In particular, some OS-provided packages may not install with `pip` on another image.
- Author-released [SegAgent-Qwen model](https://www.modelscope.cn/models/zzzmmz/SegAgent-Model), [RefCOCO+ validation annotation](https://www.modelscope.cn/models/zzzmmz/SegAgent-Dataset), corresponding COCO train2014 images, and the SimpleClick `cocolvis_vit_large.pth` checkpoint. Follow the original projects' download links and licenses. The SimpleClick source and checkpoint are identified in [the SegAgent repository](https://github.com/aim-uofa/SegAgent).
- A runtime copy of the model with the compatibility patch in `patches/qwen-tokenizer-init.patch` applied to `tokenization_qwen.py`. Do not alter the downloaded original. For example, after copying or otherwise preparing a writable runtime directory:

  ```bash
  patch --dry-run -d /path/to/model-runtime -p1 < patches/qwen-tokenizer-init.patch
  patch -d /path/to/model-runtime -p1 < patches/qwen-tokenizer-init.patch
  ```

The included SimpleClick loader has the PyTorch 2.6+ `safe_globals` adjustment used in the evaluated environment. Only load checkpoints obtained from trusted sources. The full environment has not yet been restored and verified from scratch on a new machine.

## Rebuild the fixed subset

The sample list verifies the original annotation SHA-256 and the individual identities before writing an output file. It does not download or redistribute the annotations.

```bash
python3 scripts/rebuild_subset.py /path/to/refcoco+_val.json /path/to/refcoco+_val_hw3_100.json
```

Image paths are resolved relative to an image root containing `mscoco/images/train2014/`. Obtain all 100 referenced images before running.

## Run and resume evaluation

```bash
export SIMPLECLICK_CKPT=/path/to/cocolvis_vit_large.pth
export IMG_ROOT=/path/to/image-root
export JSON_PATH='/path/to/refcoco+_val_hw3_100.json'
export OUT_DIR=/path/to/a/new/output-directory
export GPU_ID=0 N_CLICKS=7 MAX_SAMPLES=100 RESUME=0
bash segagent/evaltools/run_eval.sh /path/to/model-runtime
```

The run is serial. Each completed sample is atomically journaled. After an interruption, make sure no other process is writing to the directory and use the exact same inputs, paths, limits, code, environment, and output directory with `RESUME=1`. The manifest checks key code and inputs; it cannot prove every package or file is unchanged. Model shard fingerprints use file size and modification time rather than rehashing on every restart. Use a new output directory for any new configuration. Final outputs are rebuilt from the journal after completion.

Offline scoring works in a single CPU process as well as on a GPU host. It requires PyTorch, NumPy, pycocotools, and tqdm. The scorer refuses to overwrite an existing results CSV, so copy the predictions to a new path to recompute:

```bash
cp results/predictions.json /tmp/segagent-predictions.json
python segagent/evaltools/eval_result_iou.py --input_json /tmp/segagent-predictions.json --selection last
python segagent/evaltools/eval_result_iou.py --input_json /tmp/segagent-predictions.json --selection model_iou
```

Use `python segagent/evaltools/eval_result_iou.py --help` to inspect available flags. The repository contains no training run or preference-learning implementation; those are future work.

## Tests

```bash
python3 -m unittest discover -s tests -v
```

The tests exercise journal interruption and resume, integrity checks, and the single-writer lock. The offline-scoring test additionally requires PyTorch, NumPy, pycocotools, and tqdm; it runs on CPU using the committed predictions. The GPU integration test and a new full experiment require the external models and data.

## Trajectory analysis

The committed `results/trajectory_summary.json` and `results/trajectory_per_sample.csv` describe the seven recorded masks per expression. To regenerate the statistics and two-panel figure on CPU, install NumPy, pycocotools, and Matplotlib, then run:

```bash
python scripts/analyze_trajectories.py results/predictions.json --output-dir /tmp/segagent-trajectory-analysis
```

The curves use prefixes of the same seven-step runs, not independently rerun click budgets. A first-step IoU below 10% is a low-overlap proxy, not proof of a wrong object. The 100-image subset and the thresholds are exploratory.
