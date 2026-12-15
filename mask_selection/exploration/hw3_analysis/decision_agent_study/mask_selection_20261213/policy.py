"""Opt-in adapter for SegAgent records and a stateless SimpleClick callback."""
from dataclasses import dataclass
import re
import numpy as np

from agent import Decision, MaskSelectionAgent

_BOX = re.compile(r'<box>\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)\s*,\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)\s*</box>')


@dataclass(frozen=True)
class Selection:
    mask: np.ndarray
    source: str
    candidate: int
    decision: Decision | None = None


def choose(agent: MaskSelectionAgent, original, candidates, segment):
    """Use a previous valid click if present, otherwise evaluate the first usable box.

    candidates includes the original click at index zero. Its click coordinates and
    the callback's click coordinates are (row, column). segment(click) must reset the
    predictor and return a same-resolution boolean mask for one independent click.
    """
    a = np.asarray(original)
    if a.dtype != np.bool_ or a.ndim != 2 or min(a.shape) < 2:
        raise ValueError('Expected original boolean mask')
    if not candidates or not candidates[0]['valid'] or not candidates[0]['click']['is_positive']:
        raise ValueError('A valid positive initial click is required')
    h,w = a.shape
    greedy = tuple(candidates[0]['click']['coords'])
    def execute(click):
        mask = np.asarray(segment(click))
        if mask.dtype != np.bool_ or mask.shape != a.shape:
            raise ValueError('The segmentation callback must return a matching boolean mask')
        return mask
    for entry in candidates[1:]:
        if entry['valid'] and not entry['duplicate']:
            return Selection(execute(entry['click']), 'existing_click', entry['candidate'])
    for entry in candidates[1:]:
        if entry['valid']:
            continue
        matches = _BOX.findall(entry['outputs'])
        if len(matches)!=1:
            continue
        x0,y0,x1,y1 = box = tuple(map(int,matches[0]))
        if not (0<=x0<x1<=1000 and 0<=y0<y1<=1000):
            continue
        y,x = point = (round((y0+y1)/2000*h),round((x0+x1)/2000*w))
        if not (0<=y<h and 0<=x<w) or point==greedy:
            continue
        b = execute({'coords':[y,x], 'is_positive':True})
        mask, decision = agent.select(a,b,greedy,point,box)
        return Selection(mask, 'box' if decision.choice=='B' else 'retained', entry['candidate'], decision)
    return Selection(a,'no_box',0)
