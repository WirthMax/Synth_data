"""Weights solved on the coarse grid give the right volumes on the fine one (v4 Stage 1c, brief
test table: test_partition_resolution).

The partition's labels depend only on the cells and their weights, so the drop-in solves the
weights on a coarse grid through the whole slab and evaluates the block at full resolution. This
checks what that costs: legacy-style star cells (spherical-harmonic wobble, elongation, random
orientation; geometry.dropin's cost) in a laterally periodic block, solved at h_c = 4 lateral
voxels (1.3 um, one 4x-coarser z plane -- the coarse step of a 512 px tile), then evaluated on
the native grid (0.325 um lateral, 1.3 um axial) over the WHOLE domain, by the solve's own
ownership rule (dropin.evaluate: candidate lists included), and counted.

Pass (brief): realised fine-grid volume within 2% of target for every cell with R_eq >= 4 h_c
(16 voxels, 5.2 um). Smaller cells are reported, not bounded: at h_c they are a few hundred coarse
voxels or fewer, and their re-solve on the fine grid is Phase 6.

THIS TEST FAILS THE BRIEF'S BOUND, AND THE FAILURE IS SAMPLING NOISE (2026-11-28, reported to Max,
bound left as the brief states it until he decides): the coarse -> fine error is unbiased (signed
mean within +-0.45% over three seeds and both cost forms) with sd 0.8-1.0% at R_eq >= 4 h_c, so
the worst of 22 cells lands at 1.5-3.4%. At R_eq >= 6 h_c the worst is 1.1%; at h_c = 2 voxels
every R_eq >= 16 voxel cell is within 1.4%. Before the ownership rule included the candidate
lists the same test measured 25% -- that was a real bug (see geometry.dropin.candidates).

Run from src/tests/ with synmac:
    /mnt/Vol_b/miniconda3/envs/synmac/bin/python -m pytest -q --import-mode=importlib test_partition_resolution.py -s
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import scene
from geometry import dropin as D
from geometry import shape as S
from geometry.partition import solve_weights

H_C = 4                          # coarse lateral step, tile voxels
SPACING = (4.0, 1.0, 1.0)        # native (z, y, x) in lateral voxels
SHAPE = (24, 128, 128)           # native block: 31 x 42 x 42 um, x/y periodic, z open


def _cells(rng):
    """22 big (R 16-26, elongation up to 3) and 70 small (R 5-10) star cells, PACK ~0.75."""
    ext = np.array([SHAPE[2] * SPACING[2], SHAPE[1] * SPACING[1], SHAPE[0] * SPACING[0]])  # x, y, z
    r = np.r_[rng.uniform(16, 26, 22), rng.uniform(5, 10, 70)]
    e = np.r_[np.exp(rng.uniform(0, np.log(3.0), 22)), np.exp(rng.uniform(0, np.log(1.5), 70))]
    targ = 4.0 / 3.0 * np.pi * r ** 3
    targ *= 0.75 * np.prod(ext) / targ.sum()
    dirs = scene.fit_directions()
    cells = []
    for j in range(len(r)):
        coeff = rng.standard_normal(scene.n_sh())
        r_unit = scene.make_boundary(coeff=coeff, R=1.0, kappa=0.15, beta=2.0)
        o = rng.random(3)
        cells.append(S.plain_cell(
            centre=(rng.random(3) - 0.5) * ext * np.array([1.0, 1.0, 0.85]),
            rot=scene.rotation_matrix(np.rad2deg(np.arccos(1 - 2 * o[0])), 360 * o[1], 360 * o[2]),
            elong=float(e[j]), r_unit=r_unit, target=float(targ[j])))
    r_eq = (targ / (4.0 / 3.0 * np.pi)) ** (1.0 / 3.0)
    split = float(np.exp(np.log(r_eq).mean()))
    for c, rr in zip(cells, r_eq):
        c.group = int(rr < split)
    return cells, r_eq


def test_partition_resolution():
    rng = np.random.default_rng(11)
    cells, r_eq = _cells(rng)
    fine = D.block_grid(SHAPE, SPACING)
    coarse = D.Grid(shape=(SHAPE[0], SHAPE[1] // H_C, SHAPE[2] // H_C),
                    spacing=(SPACING[0], H_C * SPACING[1], H_C * SPACING[2]),
                    origin=(fine.origin[0], -(SHAPE[1] - H_C) / 2.0, -(SHAPE[2] - H_C) / 2.0),
                    period=fine.period)
    c0, nb, target, n_wide, n_clip = D.candidates(cells, coarse, D.K_PAIR)
    assert n_clip == 0
    w_g = (target / (4.0 / 3.0 * np.pi)) ** (2.0 / 3.0)
    w0 = np.full(len(cells), min(0.6 * target.mean() / (2.0 * np.pi), float(w_g.min())))
    res = solve_weights(c0, nb, target, coarse.shape, coarse.spacing,
                        lambda w: 2.0 * np.pi * np.sqrt(np.maximum(w, 1e-9)), w0=w0,
                        periodic=(False, True, True))
    assert res["converged"], res["err"]
    lab = D.evaluate(cells, res["w"], fine, k=D.K_PAIR)
    vol_fine = np.bincount(lab.ravel(), minlength=len(cells) + 1)[1:] * fine.dv
    rel_c = np.abs(res["vol"] - target) / target
    rel_f = np.abs(vol_fine - target) / target
    big = r_eq >= 4 * H_C
    print(f"\n  {len(cells)} cells ({big.sum()} with R_eq >= {4 * H_C} vox), coarse grid "
          f"{coarse.shape}, {res['steps']} steps; coarse median {100 * np.median(rel_c):.2f}%")
    print(f"  fine, R_eq >= 4 h_c: median {100 * np.median(rel_f[big]):.2f}%, "
          f"max {100 * rel_f[big].max():.2f}%")
    print(f"  fine, R_eq <  4 h_c: median {100 * np.median(rel_f[~big]):.2f}%, "
          f"max {100 * rel_f[~big].max():.2f}% (reported; Phase 6 re-solves them)")
    assert np.all(rel_f[big] <= 0.02), np.sort(rel_f[big])[-5:]
