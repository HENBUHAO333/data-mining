"""Replay the additional checks in the reviewed paper.

Run python3 review_checks.py from the mask_selection directory.
Only NumPy and the files used by audit.py are required. The import runs that
audit first and generates its standard outputs in runs/audit.
"""
import sys
from pathlib import Path
from collections import Counter

import numpy as np

import audit as a


def binary_ceiling(weights):
    """Maximize pooled IoU over reference and correction for each bootstrap draw.

    Integer cross products avoid floating-point comparisons at convergence.
    At equal objective values, choose the reference.
    """
    inter = a.I[[a.ix('rule'), a.ix('always')], 0, :]
    union = a.U[[a.ix('rule'), a.ix('always')], 0, :]
    num = np.zeros((len(weights), 1), dtype=np.int64)
    den = np.ones_like(num)
    for _ in range(50):
        edit = (inter[1] - inter[0]) * den > (union[1] - union[0]) * num
        new_num = (weights * np.where(edit, inter[1], inter[0])).sum(1, keepdims=True)
        new_den = (weights * np.where(edit, union[1], union[0])).sum(1, keepdims=True)
        if np.all(new_num * den == new_den * num):
            return (100 * new_num / new_den).ravel(), edit
        num, den = new_num, new_den
    raise ValueError("Ratio optimization did not converge")


def show(label, point, draws, expected):
    lo, hi = np.quantile(draws, [0.025, 0.975])
    print(f"{label}    {point:.2f} [{lo:.2f}, {hi:.2f}]")
    np.testing.assert_allclose([point, lo, hi], expected, atol=0.005, rtol=0)


def main():
    split = a.read(a.HERE / 'split.json')['rows']
    assert len({r[0] for r in split}) == len({r[4] for r in split}) == len(split) == 5000
    assert set(a.ids) == {r[0] for r in split if r[3] == 'eval'}
    print(Counter(r[3] for r in split))
    greedy = np.array(a.pred['picks']['greedy'])
    assert (a.sources[a.rows, greedy] == 'greedy').all()
    x, y = a.inter[a.rows, greedy], a.union[a.rows, greedy]
    score = 100 * x.sum() / y.sum()
    print(f"Greedy cIoU {score:.2f}, mIoU {(100*x/y).mean():.2f}, severe {(100*x/y-a.B[0] < -10).sum()}")
    risk = 100 * ((a.A-a.B < -10).astype(float) - (a.L-a.B < -10)).mean(0)
    ceiling, edit = binary_ceiling(np.ones((1, a.n), dtype=np.int64))
    miou = np.where(edit[0], a.A[0], a.B[0]).mean()
    print(f"Binary global oracle cIoU {ceiling[0]:.2f}, mIoU {miou:.2f}")
    print("Gains and losses over ten points by seed", (a.diff > 10).sum(1), (a.diff < -10).sum(1))

    # Use exactly the same paired image draws and ordering as audit.py.
    rng = np.random.default_rng(a.cfg['seed'])
    results = []
    for _ in range(100):
        idx = rng.integers(a.n, size=(100, a.n))
        w = np.array([np.bincount(v, minlength=a.n) for v in idx])
        results.append(np.column_stack((100 * (w @ x) / (w @ y), w @ risk / a.n, binary_ceiling(w)[0])))
    greedy_draws, risk_draws, oracle_draws = np.concatenate(results).T
    rule, fusion, learned = map(a.ix, ['rule', 'fusion', 'learned'])
    show("Greedy minus rule", score - a.ci[rule].mean(),
         greedy_draws - a.bc[:, rule], [0.35, -1.98, 2.70])
    show("Fusion minus greedy", a.ci[fusion].mean() - score,
         a.bc[:, fusion] - greedy_draws, [5.43, 2.72, 8.66])
    show("Reduction in severe drops (percentage points)", risk.mean(),
         risk_draws, [3.53, 2.07, 5.20])
    show("Fusion Refine minus binary ceiling", a.ci[learned].mean() - ceiling[0],
         a.bc[:, learned] - oracle_draws, [1.98, 0.28, 4.12])


if __name__ == '__main__':
    main()
