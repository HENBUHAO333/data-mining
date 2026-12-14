"""Continue a selected first-click candidate without access to ground truth."""
from .first_click_candidates import select_by_self_score


def continue_selected_first_click(candidates, *, selection, initial_mask, apply_action,
                                  generate, parse_action, copy_mask, encode_mask,
                                  max_clicks=7, selected_index=None):
    """Replay an initial click, then run the baseline's remaining greedy clicks.

    ``apply_action`` owns the fresh per-image segmenter/clicker state. It is
    called on the selected first click as well, so later clicks see the same
    history. Compare its re-created first mask to the saved candidate mask to
    detect model/environment drift before using a cached selection. The
    callbacks receive only model-visible information; no ground truth is used.
    """
    if selection not in ('greedy', 'self_score', 'pairwise'):
        raise ValueError('selection must be greedy, self_score or pairwise')
    if isinstance(max_clicks, bool) or not isinstance(max_clicks, int) or max_clicks < 1:
        raise ValueError('max_clicks must be positive')
    if not candidates:
        raise ValueError('candidate list must not be empty')
    if any(c.get('candidate') != i for i, c in enumerate(candidates)):
        raise ValueError('candidate IDs must match their list positions')

    if selection == 'greedy':
        selected = 0 if candidates[0].get('valid') else None
    elif selection == 'self_score':
        selected = select_by_self_score(candidates)
    else:
        if selected_index is None:
            if any(c.get('valid') for c in candidates):
                raise ValueError('pairwise selection missing for valid candidates')
            selected = None
        elif (isinstance(selected_index, bool) or not isinstance(selected_index, int)
              or not 0 <= selected_index < len(candidates)
              or not candidates[selected_index].get('valid')):
            raise ValueError('invalid pairwise selected index')
        else:
            selected = selected_index
    metadata = {'selection': selection, 'selected_candidate': selected,
                'continuation_model_calls': 0, 'executed_clicks': 0,
                'first_mask_matches_cached': None, 'stop_reason': None}
    mask = copy_mask(initial_mask)
    if selected is None:
        metadata['stop_reason'] = 'no_valid_candidate'
        return mask, [], metadata

    first = candidates[selected]
    action = first['clicks']
    mask = copy_mask(apply_action(action))
    encoded = encode_mask(mask)
    metadata['first_mask_matches_cached'] = (encoded == first['mask'])
    if not metadata['first_mask_matches_cached']:
        raise ValueError('Replayed first mask differs from the saved selected candidate')
    steps = [{'click_id': 0, 'clicks': action, 'used_box': None,
              'mask': encoded, 'outputs': first['outputs']}]
    metadata['executed_clicks'] = 1
    for click_id in range(1, max_clicks):
        output = generate(copy_mask(mask))
        metadata['continuation_model_calls'] += 1
        action = parse_action(output)
        if action is None:
            metadata['stop_reason'] = 'invalid_action'
            break
        mask = copy_mask(apply_action(action))
        steps.append({'click_id': click_id, 'clicks': action, 'used_box': None,
                      'mask': encode_mask(mask), 'outputs': output})
        metadata['executed_clicks'] += 1
    if metadata['stop_reason'] is None:
        metadata['stop_reason'] = 'click_budget'
    return mask, steps, metadata
