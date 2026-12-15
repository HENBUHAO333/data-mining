#!/usr/bin/env python3
"""Explicitly post-hoc long-horizon and malformed-click diagnostics."""
import csv
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE = ROOT/'hw3_analysis/live_20261201/dev200_sample_candidates.json'
OUTPUT = HERE/'results/posthoc_diagnostics_v2.json'
sys.path.insert(0, str(ROOT/'../runtime/segagent'))
from evaltools.prm_k1_runtime import _CLICK_PATTERN, parse_qwen_click


def invalid_reason(raw, h, w):
    if not isinstance(raw, str): return 'non_string_output'
    matches = _CLICK_PATTERN.findall(raw)
    if not matches: return 'no_parseable_click'
    if len(matches) > 1: return 'multiple_parseable_clicks'
    _, a, b = matches[0]
    a, b = int(a), int(b)
    if a >= 1000 or b >= 1000: return 'normalized_coordinate_out_of_range'
    if not (0 <= round(a / 1000 * h) < h and 0 <= round(b / 1000 * w) < w): return 'rounded_coordinate_out_of_bounds'
    raise ValueError('Invalid action unexpectedly passed parse checks')


def main():
    if OUTPUT.exists(): raise SystemExit('Refusing to overwrite output')
    records = json.loads(SOURCE.read_text())
    by_pos = [Counter() for _ in range(8)]
    reasons = Counter()
    invalid_with_box_markup = 0
    mismatches = 0
    for rec in records:
        for c in rec['pred_list']:
            action = parse_qwen_click(c['outputs'], rec['height'], rec['width'])
            if action != c['clicks'] or (action is not None) != c['valid']:
                mismatches += 1
            pos = by_pos[c['candidate']]
            if not c['valid']:
                reason = invalid_reason(c['outputs'], rec['height'], rec['width'])
                reasons[reason] += 1
                if '<box>' in (c['outputs'] or ''): invalid_with_box_markup += 1
                pos['invalid'] += 1
            elif c['duplicate_of'] is not None:
                pos['duplicate'] += 1
            else:
                pos['valid_distinct'] += 1
    grouped = defaultdict(dict)
    with (HERE/'results/offline_stage_rows.csv').open(newline='') as f:
        for r in csv.DictReader(f): grouped[int(r['image_id'])][int(r['current_k'])] = r
    long_horizons = {}
    for start in (1, 2):
        results = []
        for image_id, stages in grouped.items():
            if set(stages) != {1, 2, 4}: raise ValueError('Incomplete stage records')
            a, b = stages[start], stages[4]
            delta = float(b['next_iou']) - float(a['current_iou'])
            results.append({'split':a['split'], 'delta':delta,
                            'selected_changed':a['current_selected'] != b['next_selected']})
        out = {}
        for split in ('all', 'train150', 'dev50'):
            r = [x for x in results if split == 'all' or x['split'] == split]
            out[split] = {'n_images': len(r), 'selected_changed':sum(x['selected_changed'] for x in r),
                          'gain_gt_005':sum(x['delta'] > .05 for x in r),
                          'loss_gt_005':sum(x['delta'] < -.05 for x in r),
                          'within_plus_minus_005':sum(-.05 <= x['delta'] <= .05 for x in r),
                          'mean_delta_iou':sum(x['delta'] for x in r)/len(r)}
        long_horizons[f'{start}_to_8'] = out
    result = {'scope':'Post-hoc exploratory diagnostics on the same 200 development images; no policy tested.',
              'source_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in
                               (SOURCE, HERE/'results/offline_stage_rows.csv', Path(__file__),
                                ROOT/'../runtime/segagent/evaltools/prm_k1_runtime.py')},
              'parser_output_mismatches':mismatches, 'invalid_reasons':dict(reasons),
              'invalid_outputs_with_box_markup':invalid_with_box_markup,
              'candidate_position_counts':[dict(c) for c in by_pos],
              'long_horizons':long_horizons}
    OUTPUT.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__ == '__main__': main()
