"""First-click candidate generation for re-localization experiments.

Pure control logic with injected callbacks; nothing here receives ground truth.
Candidate 0 is the unmodified greedy first click of the baseline. Later
candidates come from an alternative strategy chosen by the caller (for example
sampling, or hiding earlier candidate masks). Every distinct click is segmented
independently from an empty mask, so candidates do not share SimpleClick state.
"""
from math import isfinite
from numbers import Real
import time


def _valid_score(value):
    return (isinstance(value, Real) and not isinstance(value, bool)
            and isfinite(value) and 0 <= value <= 100)


def generate_first_click_candidates(*, num_candidates, generate, parse_action, apply_action,
                                    copy_mask, encode_mask, score=None, parse_score=None,
                                    clock=time.perf_counter):
    """Return (candidates, summary) for one expression.

    ``generate(index, prior_masks)`` returns raw model text for candidate
    ``index``; ``prior_masks`` holds the masks of earlier distinct valid
    candidates, for strategies that hide them. ``apply_action(action)`` must
    segment a single click from an empty initial mask. An exact repeat of an
    earlier click is recorded as a duplicate and reuses that mask instead of
    calling the segmenter again. ``score(mask)``/``parse_score(raw)`` optionally
    obtain the model's own quality estimate for each distinct mask.
    """
    if isinstance(num_candidates, bool) or not isinstance(num_candidates, int) or num_candidates < 1:
        raise ValueError('num_candidates must be a positive integer')
    if (score is None) != (parse_score is None):
        raise ValueError('score and parse_score must be supplied together')

    candidates, prior_masks, seen = [], [], {}
    model_calls = segmentation_calls = 0
    for index in range(num_candidates):
        start = clock()
        raw = generate(index, tuple(prior_masks))
        generated = clock()
        model_calls += 1
        if raw is not None and not isinstance(raw, str):
            raise TypeError('model output must be a string or None')
        action = parse_action(raw)
        entry = {
            'candidate': index,
            'role': 'greedy' if index == 0 else 'alternative',
            'outputs': raw,
            'clicks': action,
            'valid': action is not None,
            'duplicate_of': None,
            'mask': None,
            'self_score_output': None,
            'self_score': None,
            'seconds': {'generate': generated - start, 'segment': 0.0, 'score': 0.0},
        }
        if action is not None:
            key = (bool(action['is_positive']), tuple(action['coords']))
            if key in seen:
                original = candidates[seen[key]]
                entry['duplicate_of'] = original['candidate']
                entry['mask'] = original['mask']
                entry['self_score'] = original['self_score']
            else:
                seen[key] = index
                segment_start = clock()
                mask = copy_mask(apply_action(action))
                segmented = clock()
                segmentation_calls += 1
                prior_masks.append(mask)
                entry['mask'] = encode_mask(mask)
                entry['seconds']['segment'] = segmented - segment_start
                if score is not None:
                    score_start = clock()
                    score_raw = score(copy_mask(mask))
                    scored = clock()
                    model_calls += 1
                    parsed = parse_score(score_raw)
                    entry['self_score_output'] = score_raw
                    entry['self_score'] = float(parsed) if _valid_score(parsed) else None
                    entry['seconds']['score'] = scored - score_start
        candidates.append(entry)

    summary = {
        'schema_version': 1,
        'requested': num_candidates,
        'valid': sum(c['valid'] for c in candidates),
        'distinct_clicks': len(seen),
        'model_calls': model_calls,
        'segmentation_calls': segmentation_calls,
        'seconds': {key: sum(c['seconds'][key] for c in candidates)
                    for key in ('generate', 'segment', 'score')},
    }
    return candidates, summary


def select_by_self_score(candidates):
    """Choose a candidate without ground truth.

    Highest valid self-score among distinct valid candidates; ties keep the
    earlier candidate, so the greedy baseline wins any tie it is part of. With
    no valid score, fall back to the greedy candidate, then the first valid one.
    Returns the candidate index or None when no candidate is valid.
    """
    distinct = [c for c in candidates if c['valid'] and c['duplicate_of'] is None]
    scored = [c for c in distinct if _valid_score(c.get('self_score'))]
    if scored:
        return max(scored, key=lambda c: (c['self_score'], -c['candidate']))['candidate']
    for c in candidates:
        if c['valid']:
            return c['candidate']
    return None
