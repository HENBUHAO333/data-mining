"""Connect paired branching to loaded SegAgent Qwen + SimpleClick objects.

Run this module inside the existing model environment. The caller owns model
loading, annotation/image access, manifest logging and durable result storage.
No ground truth is accepted by this interface.
"""
import numpy as np
from time import perf_counter

from branch_runtime import Action, run_pair, validate_action
from simpleclick_adapter import SimpleClickAdapter

RESTART_INSTRUCTION = (
    'The green mask is a previous attempt, not the current segmentation. '
    'All earlier clicks and tool state will be cleared. Find the target described '
    'in the image and choose one point inside that target. The first click after '
    'reset must be positive. Return exactly one positive point in the same format '
    'and coordinate convention as usual; do not return a negative point.'
)


def run_model_pair(*, image_path, caption, height, width, grounder, segmenter,
                   click_class, clicker_class, undo_radius=0):
    """Run one first click and both counterfactual branches (diagnostic only).

    Returns NumPy masks, text responses, call counts, and initial failure status.
    Caller must serialize masks and model/decoder settings. This has not been
    tested with model weights; model smoke test is required before a batch run.
    """
    import torch
    inputs = {'img_path': image_path, 'caption': [caption]}
    image = segmenter.image_process(img_path=image_path)
    adapter = SimpleClickAdapter(segmenter, image, click_class, clicker_class, undo_radius)

    def generate(mode, mask):
        prompt, conv = grounder.build_prompt(inputs, None)
        if mode == 'restart':
            marker = '<|im_end|>\n<|im_start|>assistant\n'
            if prompt.count(marker) != 1:
                raise ValueError('Unsupported Qwen prompt layout; cannot inject restart instruction')
            prompt = prompt.replace(marker, '\n'+RESTART_INSTRUCTION+marker, 1)
        mask_tensor = torch.from_numpy(np.asarray(mask, dtype=np.uint8).copy()).unsqueeze(0)
        return grounder.generate_response(prompt, image_path, mask_tensor, conv)

    def parse(raw):
        positive, relative = grounder.process_response(raw)
        if type(positive) is not bool or relative is None:
            return None
        try:
            y = round(relative[0] * height)
            x = round(relative[1] * width)
            return Action(positive, (y, x))
        except (IndexError, TypeError, ValueError, OverflowError):
            return None

    initial_started=perf_counter()
    with torch.no_grad():
        initial_raw = generate('initial', np.zeros((height, width), dtype=np.uint8))
    initial_generation_seconds=perf_counter()-initial_started
    first_action = parse(initial_raw)
    if not validate_action(first_action, height, width, require_positive=True):
        return {'initial_valid': False, 'initial_raw': initial_raw,
                'initial_model_calls': 1, 'initial_segmentation_calls': 0,
                'initial_generation_seconds':initial_generation_seconds,
                'initial_segmentation_seconds':0.0}
    adapter.reset()
    with torch.no_grad():
        segment_started=perf_counter()
        first_mask = np.asarray(adapter.apply(first_action), dtype=np.uint8).copy()
        initial_segmentation_seconds=perf_counter()-segment_started
        if first_mask.shape != (height, width):
            raise ValueError('Unexpected mask dimensions')
        paired = run_pair(height=height, width=width, first_action=first_action,
                          first_mask=first_mask, reset=adapter.reset, apply=adapter.apply,
                          generate=generate, parse=parse,
                          copy_mask=lambda x: np.asarray(x).copy(),
                          masks_equal=lambda a,b: np.array_equal(a,b))
    paired.update({'initial_valid': True, 'initial_raw': initial_raw,
                   'first_action': first_action, 'first_mask': first_mask,
                   'initial_model_calls': 1, 'initial_segmentation_calls': 1,
                   'initial_generation_seconds':initial_generation_seconds,
                   'initial_segmentation_seconds':initial_segmentation_seconds})
    return paired
