"""Validate frozen first-mask selections without accessing target masks."""

def validate_selection_map(saved, mapping, candidates_sha256):
    if mapping.get('candidates_sha256') != candidates_sha256:
        raise ValueError('Pairwise mapping does not match candidate file SHA-256')
    predictions = mapping.get('predictions')
    if not isinstance(predictions, list) or len(predictions) != len(saved):
        raise ValueError('Pairwise mapping must contain exactly one prediction per sample')
    selections = {}
    for rec, prediction in zip(saved, predictions):
        for field in ('index', 'img_path', 'caption', 'height', 'width'):
            if rec[field] != prediction.get(field):
                raise ValueError(f'Pairwise mapping sample mismatch: {field}')
        selected = prediction.get('selected_candidate')
        candidates = rec['pred_list']
        if selected is None:
            if any(c.get('valid') for c in candidates):
                raise ValueError('Pairwise mapping omitted a valid selection')
        elif (isinstance(selected, bool) or not isinstance(selected, int)
              or not 0 <= selected < len(candidates) or not candidates[selected].get('valid')
              or prediction.get('selected_mask') != candidates[selected].get('mask')):
            raise ValueError('Invalid pairwise selection or selected mask mismatch')
        if rec['index'] in selections:
            raise ValueError('Duplicate pairwise sample index')
        selections[rec['index']] = selected
    return selections
