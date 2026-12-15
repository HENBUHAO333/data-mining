#!/usr/bin/env python3
"""Continue saved first-click candidates to a fixed click budget on a GPU Pod.

This runner is experimental and has not yet been verified with real models.
Candidate selection and continuation never receive target masks; ground truth
is saved only for the existing offline evaluator and sample identity checks.
"""
import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEG = ROOT.parents[1] / 'runtime/segagent'


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    for arg in ('model', 'checkpoint', 'img-root', 'json', 'candidates', 'out-dir'):
        p.add_argument('--' + arg, required=True)
    p.add_argument('--selection', choices=('greedy', 'self_score', 'pairwise'), required=True)
    p.add_argument('--selection-map', help='Frozen pairwise predictions JSON for this exact candidate file')
    p.add_argument('--clicks', type=int, default=7)
    p.add_argument('--gpu', default='0')
    p.add_argument('--resume', action='store_true')
    cli = p.parse_args()
    if (cli.selection == 'pairwise') != bool(cli.selection_map):
        p.error('--selection-map is required only for pairwise selection')
    if cli.clicks < 1:
        p.error('--clicks must be positive')
    os.environ['CUDA_VISIBLE_DEVICES'] = cli.gpu
    out_dir = Path(cli.out_dir).resolve()
    tmp_dir = out_dir / 'tmp_images'
    tmp_dir.mkdir(parents=True, exist_ok=True)
    os.environ['VIS_DIR'] = str(tmp_dir)
    for path in (SEG / 'evaltools', SEG, SEG / 'third_party/SimpleClick'):
        sys.path.insert(0, str(path))

    import numpy as np
    import torch
    import transformers
    from config import get_config
    from model_loader import load_model
    from refcocog_eval import REFCOCOG_EVAL, convert_mask_to_coco_format
    from evaltools.continue_first_click import continue_selected_first_click
    from evaltools.pairwise_selection_map import validate_selection_map
    from evaltools.prm_k1_runtime import parse_qwen_click
    from evaltools.run_journal import RunJournal, atomic_json, file_hash, sample_hash
    from third_party.SimpleClick.isegm.inference.clicker import Click, Clicker

    saved = json.loads(Path(cli.candidates).read_text())
    if not isinstance(saved, list) or not saved:
        raise SystemExit('Candidate file must contain a nonempty record list')
    indices = [r['index'] for r in saved]
    if any(isinstance(i, bool) or not isinstance(i, int) or i < 0 for i in indices) or len(set(indices)) != len(indices):
        raise SystemExit('Candidate indices must be unique nonnegative integers')
    pairwise = {}
    if cli.selection_map:
        mapping = json.loads(Path(cli.selection_map).read_text())
        pairwise = validate_selection_map(saved, mapping, file_hash(cli.candidates))
    sys.argv = [sys.argv[0], 'NoBRS', '--model', cli.model, '--img', cli.img_root,
                '--json', cli.json, '--checkpoint', cli.checkpoint,
                '--config-path', str(SEG / 'third_party/SimpleClick/config.yml'),
                '--no_use_mask_module', '--use_previous_mask', '1', '--n-clicks', str(cli.clicks),
                '--seg_model', 'simple_click', '--grounding_model', 'qwen-full', '--gpus', '0']
    args = get_config()
    args.device = torch.device('cuda:0')
    args.target_iou = max(.8, args.target_iou)
    model_dir = Path(cli.model)
    files = [Path(__file__), SEG / 'evaltools/continue_first_click.py',
             SEG / 'evaltools/pairwise_selection_map.py',
             SEG / 'evaltools/first_click_candidates.py', SEG / 'evaltools/model_loader.py',
             SEG / 'evaltools/prm_k1_runtime.py', SEG / 'evaltools/refcocog_eval.py',
             SEG / 'third_party/SimpleClick/isegm/inference/utils.py',
             model_dir / 'tokenization_qwen.py', model_dir / 'modeling_qwen.py',
             model_dir / 'generation_config.json']
    shards = sorted(model_dir.glob('model-*-of-*.safetensors'))
    if not shards:
        raise SystemExit('Model safetensors shards not found')
    identity = {'version': 1, 'experiment': 'continue_first_click_candidates',
                'annotation_sha256': file_hash(cli.json), 'candidates_sha256': file_hash(cli.candidates),
                'selection_map_sha256': file_hash(cli.selection_map) if cli.selection_map else None,
                'options': {k: v for k, v in sorted(vars(cli).items()) if k not in ('resume', 'gpu')},
                'code_sha256': {str(path): file_hash(path) for path in files},
                'checkpoint_sha256': file_hash(cli.checkpoint),
                'model_shards': {q.name: {'size': q.stat().st_size, 'mtime_ns': q.stat().st_mtime_ns}
                                 for q in shards},
                'versions': {'python': platform.python_version(), 'torch': torch.__version__,
                             'transformers': transformers.__version__, 'cuda': torch.version.cuda}}
    journal = RunJournal(out_dir / 'sample_journal', identity, resume=cli.resume)
    records = []
    try:
        load_started = time.perf_counter()
        segmenter, grounding = load_model(args)
        model_load_seconds = time.perf_counter() - load_started
        evaluator = REFCOCOG_EVAL(grounding, segmenter, args)
        evaluator.root_path = cli.img_root
        samples = evaluator.load_annotations(cli.json)
        if max(indices) >= len(samples):
            raise SystemExit('Candidate index exceeds annotation sample count')
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        restored = 0
        for done, rec in enumerate(saved, 1):
            index = rec['index']
            sample = samples[index]
            if (rec['img_path'] != sample['img_path'] or rec['caption'] != sample['caption']
                    or rec['height'] != sample['height'] or rec['width'] != sample['width']):
                raise ValueError(f'Candidate identity mismatch at index {index}')
            fingerprint = sample_hash(sample)
            existing = journal.load(index, fingerprint)
            if existing is not None:
                restored += 1
                records.append(existing)
                continue
            h, w = sample['height'], sample['width']
            image_path = sample['img_path']
            prompt_inputs = {'img_path': image_path, 'caption': list(sample['caption'])}
            image = segmenter.image_process(img_path=image_path)
            segmenter.set_input_image(image)
            clicker = Clicker()
            empty = torch.zeros((1, h, w), dtype=torch.uint8)

            def apply(action):
                clicker.add_click(Click(is_positive=action['is_positive'],
                                        coords=tuple(action['coords'])), args.undo_radius)
                result = segmenter.get_prediction(clicker, box=None, mask=None)
                if isinstance(result, tuple): result = result[0]
                result = np.asarray(result)
                if result.shape != (h, w): raise ValueError('Unexpected mask shape')
                return torch.from_numpy(result.copy()).to(torch.uint8).unsqueeze(0)

            def generate(mask):
                prompt, conv = grounding.build_prompt(prompt_inputs, None)
                return grounding.generate_response(prompt, image_path, mask, conv)

            sample_started = time.perf_counter()
            with torch.no_grad():
                _, steps, metadata = continue_selected_first_click(
                    rec['pred_list'], selection=cli.selection, initial_mask=empty,
                    apply_action=apply, generate=generate,
                    parse_action=lambda text: parse_qwen_click(text, h, w),
                    copy_mask=lambda mask: mask.detach().cpu().clone(),
                    encode_mask=convert_mask_to_coco_format, max_clicks=cli.clicks,
                    selected_index=pairwise.get(index))
            metadata['wall_seconds'] = time.perf_counter() - sample_started
            metadata['candidate_generation_model_calls'] = rec['first_click_candidates']['model_calls']
            metadata['candidate_generation_segmentation_calls'] = rec['first_click_candidates']['segmentation_calls']
            # Greedy's policy needs only the first generation; the shared K-way
            # candidate file was produced once for paired experimental control.
            prefix_model_calls = 1 if cli.selection == 'greedy' else metadata['candidate_generation_model_calls']
            prefix_segmentation_calls = (int(rec['pred_list'][0]['valid']) if cli.selection == 'greedy'
                                         else metadata['candidate_generation_segmentation_calls'])
            metadata['policy_model_calls'] = prefix_model_calls + metadata['continuation_model_calls']
            metadata['policy_segmentation_calls'] = (prefix_segmentation_calls
                                                       + max(0, metadata['executed_clicks'] - 1))
            metadata['replay_segmentation_calls'] = int(metadata['selected_candidate'] is not None)
            result = dict(sample)
            result['index'] = index
            result['pred_list'] = steps
            result['first_click_continuation'] = metadata
            journal.commit(index, fingerprint, result)
            records.append(result)
            print(f'[{done}/{len(saved)}] index {index}: {len(steps)} clicks, '
                  f'{metadata["wall_seconds"]:.1f}s, {metadata["stop_reason"]}', flush=True)
        atomic_json(out_dir / 'predictions.json', records)
        atomic_json(out_dir / 'run_summary.json', {'samples': len(records), 'restored': restored,
                    'model_load_seconds': model_load_seconds, 'loop_seconds_this_process': time.perf_counter()-started,
                    'gpu_name': torch.cuda.get_device_name(0),
                    'peak_cuda_memory_MiB': torch.cuda.max_memory_allocated()/2**20})
    finally:
        journal.close()


if __name__ == '__main__':
    main()
