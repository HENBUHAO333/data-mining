"""Qwen-VL and SimpleClick adapters for first-click candidate generation.

Callers pass only the image path and the expression; ground truth never
reaches these callbacks. Heavy dependencies are imported lazily so the control
logic can be tested without a GPU environment.
"""
from contextlib import contextmanager
import os
import tempfile

STRATEGIES = ('sample', 'exclude')
EXCLUSION_FILL = (128, 128, 128)


@contextmanager
def generation_overrides(model, **overrides):
    """Temporarily force keyword arguments of ``model.generate``.

    Reuses the unmodified ``generate_response`` pre-processing (mask overlay,
    prompt, stop words) and changes only the decoding arguments.
    """
    original = model.generate
    had_instance_attr = 'generate' in vars(model)

    def patched(*args, **kwargs):
        kwargs.update(overrides)
        return original(*args, **kwargs)

    model.generate = patched
    try:
        yield
    finally:
        if had_instance_attr:
            model.generate = original
        else:
            del model.generate


def _default_seed(seed):
    import torch
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def write_excluded_image(image_path, masks, height, width, directory):
    """Save a copy of the image with earlier candidate masks filled in gray."""
    import numpy as np
    from PIL import Image

    image = np.array(Image.open(image_path).convert('RGB'))
    if image.shape[:2] != (height, width):
        raise ValueError(f'image {image.shape[:2]} does not match annotation {(height, width)}')
    hidden = np.zeros((height, width), dtype=bool)
    for mask in masks:
        array = np.asarray(mask).astype(bool).reshape(-1, height, width).any(axis=0)
        hidden |= array
    image[hidden] = EXCLUSION_FILL
    fd, path = tempfile.mkstemp(prefix='exclude_', suffix='.jpg', dir=directory)
    os.close(fd)
    Image.fromarray(image).save(path, quality=95)
    return path


def make_generate(grounding, prompt_inputs, image_path, empty_mask, *, strategy,
                  temperature=1.0, top_p=0.9, seed=0, exclusion_dir=None,
                  height=None, width=None, seed_fn=_default_seed):
    """Build ``generate(index, prior_masks)`` for one expression.

    Candidate 0 is the greedy baseline call. ``sample`` draws later candidates
    with nucleus sampling and a per-candidate seed. ``exclude`` keeps greedy
    decoding but hides the masks of earlier candidates in the input image, an
    exploratory intervention outside the model's training distribution.
    """
    if strategy not in STRATEGIES:
        raise ValueError(f'strategy must be one of {STRATEGIES}')
    if strategy == 'exclude' and (exclusion_dir is None or height is None or width is None):
        raise ValueError('exclude strategy needs exclusion_dir, height and width')
    if set(prompt_inputs) != {'img_path', 'caption'}:
        raise ValueError('prompt_inputs must contain only img_path and caption')

    def call(inputs, path):
        prompt, conv = grounding.build_prompt(inputs, None)
        return grounding.generate_response(prompt, path, empty_mask, conv)

    def generate(index, prior_masks):
        if index == 0:
            return call(prompt_inputs, image_path)
        if strategy == 'sample':
            seed_fn(seed + index)
            with generation_overrides(grounding.model, do_sample=True,
                                      temperature=temperature, top_p=top_p):
                return call(prompt_inputs, image_path)
        hidden_path = write_excluded_image(image_path, prior_masks, height, width, exclusion_dir)
        try:
            return call({'img_path': hidden_path, 'caption': list(prompt_inputs['caption'])},
                        hidden_path)
        finally:
            os.remove(hidden_path)

    return generate


def make_apply_action(segmenter, image, height, width):
    """Segment one click from an empty mask, resetting SimpleClick state first."""
    def apply_action(action):
        import numpy as np
        import torch
        from third_party.SimpleClick.isegm.inference.clicker import Click, Clicker

        segmenter.set_input_image(image)
        clicker = Clicker()
        clicker.add_click(Click(is_positive=action['is_positive'], coords=tuple(action['coords'])))
        predicted = segmenter.get_prediction(clicker, box=None, mask=None)
        if isinstance(predicted, tuple):
            predicted = predicted[0]
        predicted = np.asarray(predicted)
        if predicted.shape != (height, width):
            raise ValueError(f'SimpleClick returned {predicted.shape}; expected {(height, width)}')
        return torch.from_numpy(predicted.copy()).to(torch.uint8).unsqueeze(0)

    return apply_action


def make_score(grounding, prompt_inputs, image_path):
    """Greedy model call on a candidate mask; its ``Current IOU`` is the self-score."""
    def score(mask):
        prompt, conv = grounding.build_prompt(prompt_inputs, None)
        return grounding.generate_response(prompt, image_path, mask, conv)

    return score
