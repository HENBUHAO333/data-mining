"""Reset and apply clicks using the existing SimpleClick wrapper.

No torch import: production imports Click/Clicker from the existing repository
and supplies those classes; CPU tests can supply faithful fakes. The adapter is
not a complete SegAgent command-line runner.
"""
from branch_runtime import Action


class SimpleClickAdapter:
    def __init__(self, segmenter, image, click_class, clicker_class, undo_radius=0):
        self.segmenter = segmenter
        self.image = image
        self.click_class = click_class
        self.clicker_class = clicker_class
        self.undo_radius = undo_radius
        self.clicker = None
        self.last_logits = None

    def reset(self):
        # set_input_image resets predictor transforms and prev_prediction;
        # a fresh Clicker removes click-index offsets and stale click history.
        self.segmenter.set_input_image(self.image)
        self.clicker = self.clicker_class()
        self.last_logits = None

    def apply(self, action: Action):
        if self.clicker is None:
            raise RuntimeError('Call reset before applying a click')
        self.clicker.add_click(self.click_class(is_positive=action.is_positive,
                                                coords=action.coords), self.undo_radius)
        # Match the existing SimpleClick wrapper: mask argument is ignored by
        # its get_prediction; state resides in its predictor. A fresh reset
        # clears it regardless of any logits returned by another wrapper.
        result = self.segmenter.get_prediction(self.clicker, box=None, mask=None)
        if isinstance(result, tuple):
            result, self.last_logits = result
        return result
