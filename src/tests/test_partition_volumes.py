"""The partition solver gives every cell its target volume (v4 Stage 1c).

Synthetic settings in the spirit of the design-review prototype: a periodic 120 x 80 um field at
0.5 um/px, two populations -- big elongated cells and small round ones -- plus the matrix phase,
across PACK 0.5-1, size ratios 1-6 and elongations up to 5. Each cell's cost is an anisotropic
quadratic d^T A d with det A = 1 (size lives in the weight, as in the shape grammar), on the
minimum-image displacement, so its free area at weight w is pi w and dV/dw = pi.

Acceptance (brief, test table): median relative volume error <= 0.5%, max <= max(1%, 2 voxels);
<= 30 Newton steps for PACK <= 0.95 (the count at PACK = 1 is reported, not bounded). A 3D case
on an anisotropic grid (z 4x coarser, z not periodic) checks the per-axis periodicity and the
voxel-volume face weights that the 2D prototype did not need.

The small cells are 3.5 um in radius (154 px), the size of the gallery's smallest cell (a
lymphocyte, R 3.6). At 2.5 um (78 px) one voxel is 1.3% of a cell, and a converged solve already
sits at a median error of ~0.5 voxel = 0.6% -- the bound then measures the pixel grid, not the
solver.

The tests run solve_weights at its defaults: dead band + excess guard (a cell inside its
tolerance neither drives the step nor counts against it; approved by Max 2026-11-27, see the
partition module docstring), then up to 6 polish steps that keep every cell converged. Without the
polish the median criterion failed once (0.65% at PACK 0.7, ratio 3). test_l1_guard_report runs
the design-review rule (full residual, L1 guard, no polish) on the same settings and prints it
without asserting the max: it stalls 3.4 voxels short on isolated round cells at PACK 0.5.

Run from src/tests/ with synmac:
    /mnt/Vol_b/miniconda3/envs/synmac/bin/python -m pytest -q --import-mode=importlib test_partition_volumes.py -s
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from geometry.partition import TopK, solve_weights

H_UM = 0.5
FIELD_UM = (80.0, 120.0)          # (y, x)


def _rot2(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])


def _setting_2d(pack, ratio, elong, seed, r_small=3.5, frac_big_area=0.6, k=(6, 6)):
    """Seeds, shapes and targets for one 2D setting; returns everything solve_weights needs."""
    rng = np.random.default_rng(seed)
    ny, nx = int(FIELD_UM[0] / H_UM), int(FIELD_UM[1] / H_UM)
    area = FIELD_UM[0] * FIELD_UM[1]
    a_small = np.pi * r_small ** 2
    a_big = a_small * ratio ** 2
    n_big = max(1, int(round(pack * area * frac_big_area / a_big)))
    n_small = max(1, int(round(pack * area * (1 - frac_big_area) / a_small)))
    if ratio == 1:
        n_big, n_small = 0, n_big + n_small
    n = n_big + n_small
    targ = np.r_[np.full(n_big, a_big), np.full(n_small, a_small)]
    targ *= pack * area / targ.sum()                      # sum V* = PACK |domain| exactly
    seeds = rng.uniform([0, 0], FIELD_UM, size=(n, 2))    # (y, x) in um
    # metric per cell: big ones elongated along a shared grain (+-15 deg), small ones round
    A = np.empty((n, 2, 2))
    for j in range(n):
        e = elong if j < n_big else 1.0
        R = _rot2(np.deg2rad(20.0 + 15.0 * rng.standard_normal()))
        A[j] = R @ np.diag([e, 1.0 / e]) @ R.T            # det = 1; long axis = 2nd column
    yy, xx = np.meshgrid((np.arange(ny) + 0.5) * H_UM, (np.arange(nx) + 0.5) * H_UM, indexing="ij")
    pts = np.stack([yy.ravel(), xx.ravel()], 1)
    period = np.array(FIELD_UM)
    top = TopK(len(pts), k)                               # 6 nearest big + 6 nearest small
    for j in range(n):
        d = pts - seeds[j]
        d -= period * np.round(d / period)                # minimum image
        c = np.einsum("vi,ij,vj->v", d, A[j], d)
        top.offer(j, np.arange(len(pts)), c, c - targ[j] / np.pi, group=0 if j < n_big else 1)
    c0, nb = top.arrays()
    return dict(c0=c0, nb=nb, target=targ, shape=(ny, nx), spacing=(H_UM, H_UM), n=n,
                n_big=n_big, free_slope=lambda w: np.full(np.shape(w), np.pi))


SETTINGS_2D = [
    # (PACK, size ratio, elongation)
    (0.5, 1.0, 1.0),
    (0.7, 3.0, 3.0),
    (0.85, 6.0, 5.0),
    (0.95, 4.0, 5.0),
    (0.9, 2.0, 2.0),
    (1.0, 6.0, 3.0),
]


@pytest.mark.parametrize("pack,ratio,elong", SETTINGS_2D)
def test_partition_volumes_2d(pack, ratio, elong):
    s = _setting_2d(pack, ratio, elong, seed=int(100 * pack + 10 * ratio + elong))
    res = solve_weights(s["c0"], s["nb"], s["target"], s["shape"], s["spacing"], s["free_slope"],
                        periodic=True)
    dv = H_UM ** 2
    rel = np.abs(res["vol"] - s["target"]) / s["target"]
    absv = np.abs(res["vol"] - s["target"])
    print(f"\n  PACK {pack} ratio {ratio} elong {elong}: {s['n']} cells ({s['n_big']} big), "
          f"{res['steps']} Newton steps, median err {100 * np.median(rel):.3f}%, "
          f"max {100 * rel.max():.2f}% ({absv.max() / dv:.1f} vox), converged {res['converged']}")
    assert np.median(rel) <= 0.005
    assert np.all(absv <= np.maximum(0.01 * s["target"], 2.0 * dv) + 1e-9)
    if pack <= 0.95:
        assert res["steps"] <= 30
    # the matrix is exactly what PACK leaves over, up to the per-cell voxel floor
    matrix = float((res["owner"] < 0).sum()) * dv
    assert abs(matrix - (1 - pack) * FIELD_UM[0] * FIELD_UM[1]) <= 2.0 * dv * s["n"] + 1e-9


def test_partition_volumes_3d_anisotropic():
    """3D, z 4x coarser and NOT periodic, x/y periodic: per-axis periodicity and the voxel-volume
    face weight. Mixed sizes, PACK 0.8."""
    rng = np.random.default_rng(3)
    sp_ = (2.0, 0.5, 0.5)                                 # (z, y, x) um
    shape = (12, 48, 48)                                  # 24 x 24 x 24 um
    ext = np.array(shape) * np.array(sp_)
    vol = float(np.prod(ext))
    r = np.r_[np.full(6, 4.0), np.full(30, 2.0)]
    targ = 4.0 / 3.0 * np.pi * r ** 3
    targ *= 0.8 * vol / targ.sum()
    n = len(targ)
    seeds = rng.uniform([2.0, 0, 0], [ext[0] - 2.0, ext[1], ext[2]], size=(n, 3))
    zz, yy, xx = np.meshgrid(*[(np.arange(k) + 0.5) * h for k, h in zip(shape, sp_)], indexing="ij")
    pts = np.stack([zz.ravel(), yy.ravel(), xx.ravel()], 1)
    period = np.array([np.inf, ext[1], ext[2]])
    top = TopK(len(pts), 16)
    for j in range(n):
        d = pts - seeds[j]
        d[:, 1:] -= period[1:] * np.round(d[:, 1:] / period[1:])
        c = (d ** 2).sum(1)
        top.offer(j, np.arange(len(pts)), c, c - (3 * targ[j] / (4 * np.pi)) ** (2 / 3))
    c0, nb = top.arrays()
    res = solve_weights(c0, nb, targ, shape, sp_, lambda w: 2 * np.pi * np.sqrt(np.maximum(w, 1e-9)),
                        periodic=(False, True, True))
    dv = float(np.prod(sp_))
    rel = np.abs(res["vol"] - targ) / targ
    print(f"\n  3D: {n} cells, {res['steps']} steps, median {100 * np.median(rel):.3f}%, "
          f"max {100 * rel.max():.2f}%")
    assert np.median(rel) <= 0.005
    assert np.all(np.abs(res["vol"] - targ) <= np.maximum(0.01 * targ, 2.0 * dv) + 1e-9)
    assert res["steps"] <= 30


def test_l1_guard_report():
    """The design-review rule (full residual, L1 guard) on the same settings: reported, median
    asserted, max not (see the module docstring). Keeps the measurement behind the default
    visible."""
    for pack, ratio, elong in SETTINGS_2D:
        s = _setting_2d(pack, ratio, elong, seed=int(100 * pack + 10 * ratio + elong))
        res = solve_weights(s["c0"], s["nb"], s["target"], s["shape"], s["spacing"],
                            s["free_slope"], periodic=True, guard="l1", deadband=False, polish=0)
        rel = np.abs(res["vol"] - s["target"]) / s["target"]
        absv = np.abs(res["vol"] - s["target"]) / H_UM ** 2
        print(f"\n  [l1] PACK {pack} ratio {ratio} elong {elong}: {res['steps']} steps, median "
              f"{100 * np.median(rel):.3f}%, max {100 * rel.max():.2f}% ({absv.max():.1f} vox), "
              f"converged {res['converged']}")
        assert np.median(rel) <= 0.005
