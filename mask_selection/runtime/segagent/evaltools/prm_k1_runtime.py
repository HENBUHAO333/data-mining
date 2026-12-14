"""Injectable online K=1 loop; model and segmentation callbacks are supplied.

The runner never receives ground truth. State snapshots are copied explicitly,
so choosing an earlier mask is safe even if a segmenter mutates its output.
"""
from dataclasses import asdict
import re

from evaltools.prm_k1 import K1Tracker


_CLICK_PATTERN = re.compile(r'(Positive|Negative)\s+point\s*:\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)')


def parse_qwen_click(raw, height, width):
    """Parse one explicit Qwen click using the historical row/column scaling."""
    if not isinstance(raw, str):
        return None
    matches = _CLICK_PATTERN.findall(raw)
    if len(matches) != 1:
        return None
    polarity, first, second = matches[0]
    first, second = int(first), int(second)
    if first >= 1000 or second >= 1000:
        return None
    row, col = round((first / 1000.0) * height), round((second / 1000.0) * width)
    if not (0 <= row < height and 0 <= col < width):
        return None
    return {'is_positive': polarity == 'Positive', 'coords': [row, col]}


def run_k1(initial_mask, *, generate, parse_score, parse_action, apply_action,
           copy_mask, encode_mask, max_clicks=7, patience=None, min_delta=0.0,
           min_clicks=1):
    """Return selected mask and a JSON-serializable sample record extension.

    ``generate(mask)`` returns raw model text for the current mask. The model's
    score refers to that pre-click state; its action is executed only when the
    tracker requests continuation. To score M_T after T clicks, generate is
    called once more at M_T. This policy does not implement candidate search.
    """
    tracker = K1Tracker(max_clicks=max_clicks, patience=patience,
                        min_delta=min_delta, min_clicks=min_clicks)
    states = [copy_mask(initial_mask)]
    predicted_steps = []
    observations = []
    decision = None
    for state_index in range(max_clicks + 1):
        raw = generate(copy_mask(states[-1]))
        if raw is not None and not isinstance(raw, str):
            raise TypeError('model output must be a string or None')
        score = parse_score(raw)
        decision = tracker.observe(state_index, score)
        observations.append({'state': state_index, 'model_output': raw})
        if decision.should_stop:
            break
        action = parse_action(raw)
        if action is None:
            decision = tracker.finish('invalid_action')
            break
        updated = apply_action(action)
        states.append(copy_mask(updated))
        predicted_steps.append({'click_id': state_index, 'clicks': action,
                                'used_box': None, 'mask': encode_mask(states[-1]),
                                'outputs': raw})
    if decision is None or not decision.should_stop:
        raise RuntimeError('K=1 run ended without an explicit stop decision')
    selected = copy_mask(states[decision.selected_state])
    metadata = {
        'schema_version': 1,
        'selected_state': decision.selected_state,
        'selected_mask': encode_mask(selected),
        'last_state': len(predicted_steps),
        'best_score': decision.best_score,
        'stop_reason': decision.reason,
        'model_calls': len(observations),
        'executed_clicks': len(predicted_steps),
        'parameters': {'max_clicks': max_clicks, 'patience': patience,
                       'min_delta': min_delta, 'min_clicks': min_clicks},
        'score_history': [asdict(x) for x in tracker.history],
        'observations': observations,
    }
    return selected, predicted_steps, metadata


def selected_mask_from_record(record, *, require_prm=False):
    """Get the exact encoded mask returned by a completed, checkpointed run."""
    metadata = record.get('prm_k1')
    if require_prm:
        if not isinstance(metadata, dict) or 'selected_mask' not in metadata:
            raise ValueError('K=1 checkpoint is missing its selected mask')
        if metadata.get('schema_version') != 1:
            raise ValueError('K=1 checkpoint has an unsupported schema version')
        selected = metadata.get('selected_state')
        steps = record.get('pred_list')
        if isinstance(selected, bool) or not isinstance(selected, int) or not isinstance(steps, list) or not 0 <= selected <= len(steps):
            raise ValueError('K=1 checkpoint has an invalid selected state')
        if not isinstance(metadata['selected_mask'], dict):
            raise ValueError('K=1 checkpoint has an invalid selected mask')
        if metadata.get('last_state') != len(steps) or metadata.get('executed_clicks') != len(steps):
            raise ValueError('K=1 checkpoint has inconsistent click counts')
        if selected > 0 and steps[selected-1].get('mask') != metadata['selected_mask']:
            raise ValueError('K=1 checkpoint selected mask does not match its trajectory')
        return metadata['selected_mask']
    if metadata is not None:
        raise ValueError('K=1 checkpoint cannot be resumed in baseline mode')
    steps = record.get('pred_list')
    if not isinstance(steps, list):
        raise ValueError('checkpoint is missing prediction history')
    return steps[-1]['mask'] if steps else None
