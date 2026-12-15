"""Mask selection inference. Only two predicted masks, prompts and a predicted box are inputs."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from scipy.special import softmax

VERSION = 1
PRE = ['inside', 'signed_depth', 'greedy_distance', 'center_x', 'center_y', 'bbox_area',
       'box_aspect_log', 'mask_area', 'mask_box_iou', 'box_fraction_in_mask',
       'mask_fraction_in_box', 'mask_centroid_distance', 'greedy_in_box', 'mask_bounds_iou']
QUALITY = ['log_area', 'box_iou', 'box_covered', 'inside_box', 'bounds_iou',
           'centroid_to_center', 'centroid_to_greedy', 'contains_greedy', 'contains_center',
           'component_log_count', 'largest_fraction', 'compactness', 'extent', 'edge_contact']
DIFF = ['change_' + name for name in QUALITY]
PAIR = ['overlap', 'lost_fraction', 'added_fraction', 'center_shift', 'boundary_dice',
        'change_strength', 'component_count_A', 'largest_A', 'compactness_A', 'extent_A',
        'edge_contact_A']
NAMES = {'mask': PRE + DIFF + PAIR, 'rank': DIFF}
NEIGHBORS = np.ones((3, 3), dtype=bool)


def describe(mask, greedy, point, box):
    h, w = mask.shape
    gy, gx = greedy
    y, x = point
    x0, y0, x1, y1 = box
    xlo, xhi, ylo, yhi = round(x0*w), round(x1*w), round(y0*h), round(y1*h)
    box_area = (xhi-xlo)*(yhi-ylo)
    inside = int(mask[ylo:yhi, xlo:xhi].sum())
    area = int(mask.sum())
    yy, xx = np.nonzero(mask)
    if area:
        cx, cy = (xx.mean()+.5)/w, (yy.mean()+.5)/h
        xa, ya, xb, yb = xx.min()/w, yy.min()/h, (xx.max()+1)/w, (yy.max()+1)/h
    else:
        cx, cy, xa, ya, xb, yb = .5, .5, 0., 0., 0., 0.
    intersection = max(0, min(x1, xb)-max(x0, xa))*max(0, min(y1, yb)-max(y0, ya))
    bounds_area = (xb-xa)*(yb-ya)
    union = bounds_area+(x1-x0)*(y1-y0)-intersection
    labels, n = ndi.label(mask, structure=NEIGHBORS)
    largest = np.bincount(labels.ravel())[1:].max()/area if area else 0.
    boundary = mask & ~ndi.binary_erosion(mask, structure=NEIGHBORS, border_value=0)
    edges = mask[0].sum()+mask[-1].sum()+mask[1:-1, 0].sum()+mask[1:-1, -1].sum()
    perimeter = (edges + np.count_nonzero(mask[:, 1:] != mask[:, :-1])
                 + np.count_nonzero(mask[1:] != mask[:-1]))
    quality = np.array([
        np.log((area+1)/(h*w+1)), inside/max(1, area+box_area-inside),
        inside/max(1, box_area), inside/max(1, area), intersection/max(1e-9, union),
        np.hypot(cx-x/w, cy-y/h), np.hypot(cx-gx/w, cy-gy/h), mask[gy, gx], mask[y, x],
        np.log1p(n), largest, 4*np.pi*area/max(1, perimeter**2),
        area/max(1., bounds_area*h*w), edges/max(1, perimeter)
    ], dtype=np.float64)
    return quality, area, np.array([cx, cy]), boundary


def encode(a, b, greedy, point, box_xyxy):
    """Boolean masks; clicks in integer (row, column); box in normalized 0..1000 xyxy."""
    a, b = np.asarray(a), np.asarray(b)
    if a.dtype != np.bool_ or b.dtype != np.bool_ or a.ndim != 2 or a.shape != b.shape or min(a.shape)<2:
        raise ValueError('Expected two matching, nondegenerate H x W boolean masks')
    h, w = a.shape
    for p in (greedy, point):
        if np.shape(p) != (2,) or not np.issubdtype(np.asarray(p).dtype, np.integer):
            raise ValueError('Expected integer pixel coordinates')
        if not (0 <= p[0] < h and 0 <= p[1] < w):
            raise ValueError('Click outside mask')
    box = np.asarray(box_xyxy, dtype=float)/1000.
    x0, y0, x1, y1 = box
    if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
        raise ValueError('Invalid box')
    gy, gx = map(int, greedy)
    y, x = map(int, point)
    qa, na, ca, ba = describe(a, (gy, gx), (y, x), box)
    qb, nb, cb, bb = describe(b, (gy, gx), (y, x), box)
    # Only one distance transform is needed for the single requested pixel.
    inside = a[y, x]
    depth = ndi.distance_transform_edt(a if inside else ~a)[y, x] * (1 if inside else -1)
    pre = [inside, depth/np.hypot(h, w), np.hypot((gy-y)/h, (gx-x)/w), x/w, y/h,
           (x1-x0)*(y1-y0), np.log((x1-x0)/(y1-y0)), na/(h*w),
           qa[1], qa[2], qa[3], qa[5], float(x0 <= gx/w <= x1 and y0 <= gy/h <= y1), qa[4]]
    both = int((a & b).sum())
    overlap = both/(na+nb-both) if na+nb else 1.
    length = int(ba.sum()+bb.sum())
    bdice = 2*(ba & bb).sum()/length if length else 1.
    pair = [overlap, (na-both)/max(1, na), (nb-both)/max(1, nb), np.linalg.norm(cb-ca),
            bdice, abs(qb[0]-qa[0]), *qa[9:]]
    full = np.r_[pre, qb-qa, pair]
    if not np.isfinite(full).all() or full.shape != (len(NAMES['mask']),):
        raise ValueError('Invalid features')
    return full


def subset(features, method):
    if method == 'mask':
        return features
    if method == 'rank':
        return features[..., len(PRE):len(PRE)+len(DIFF)]
    raise ValueError('Unknown selector')


@dataclass(frozen=True)
class Decision:
    choice: str
    score: float
    unit: str


class MaskSelectionAgent:
    def __init__(self, checkpoint):
        with np.load(Path(checkpoint), allow_pickle=False) as f:
            self.method = str(f['method'].item())
            self.scope = str(f['scope'].item())
            if f['version'].item() != VERSION or f['names'].tolist() != NAMES[self.method]:
                raise ValueError('Incompatible selector')
            self.mean, self.sd, self.coef, self.mu = (f[k] for k in ('mean', 'sd', 'coef', 'mu'))
        size = len(NAMES[self.method])
        cls = self.method == 'mask'
        if (self.mean.shape != (size,) or self.sd.shape != (size,) or (self.sd <= 0).any()
                or self.coef.shape != ((size+1, 5) if cls else (size+1,))
                or self.mu.shape != ((5,) if cls else (0,))
                or not all(np.isfinite(v).all() for v in (self.mean, self.sd, self.coef, self.mu))):
            raise ValueError('Invalid model weights')

    def score(self, full):
        x = subset(full, self.method)
        z = (x-self.mean)/self.sd
        raw = z @ self.coef[:-1]+self.coef[-1]
        return softmax(raw, axis=-1) @ self.mu if self.method == 'mask' else raw

    def decide(self, a, b, greedy, point, box_xyxy):
        full = encode(a, b, greedy, point, box_xyxy)
        score = float(self.score(full))
        use_b = score > 0 and not np.array_equal(a, b)
        return Decision('B' if use_b else 'A', score,
                        'predicted_gain_pp' if self.method == 'mask' else 'ranking_score')

    def select(self, a, b, greedy, point, box_xyxy):
        decision = self.decide(a, b, greedy, point, box_xyxy)
        return (b if decision.choice == 'B' else a), decision
