"""Soft births through the partition (v4 brief, Phase 3 exit): a newborn cell's REALISED volume is
continuous as its compartment's count threshold crosses its rank -- it enters at a sliver and
grows with its birth weight, never appearing at full size -- and everyone else's volume moves only
by the little kappa hands back. Plus the realised PACK: the cells' volume after the endomysial
sheath is cut fills the compartment to its recipe's PACK (geometry.scene_v4.realised_pack).

The scene is one random background compartment on a 64 px x 12 um slab, solved on the 0.325 um
lateral grid the domain picks for it (a 150 um^3 cell is ~1100 solve voxels, so the newborn is
resolved -- held to the solve's tolerance -- from 1% of its volume on).

Run from src/tests/ with synmac:
    /mnt/Vol_b/miniconda3/envs/synmac/bin/python -m pytest -q --import-mode=importlib test_soft_births.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from geometry import dropin, matrix, scene_v4
from geometry import domain as D
from geometry import seeding as S
from parameter import CellGeometry, CellShape, CellType, Recipe, TissueGeometry

UM, ZR = 0.325, 4.0
SEED = 5
VOL = 150.0


class _Tape(dict):
    seed = SEED


def _scene(pack, endo_um=0.0, z_half=6.0):
    dom = D.make_domain((6, 64, 64), UM, ZR, z_half, 64)
    rec = Recipe(ORIENT="random", PACK=pack, ENDO_UM=endo_um,
                 Mix={"lym": 1.0})
    e1 = S.lattice_frame(np.array([1.0, 0.0, 0.0]))

    def frame(pts):
        n = len(pts)
        return tuple(np.tile(e1[i], (n, 1)) for i in range(3)) + (np.ones(n),)
    comp = D.Compartment(cid=0, kind="background", key=("background",),
                         phi=lambda p: np.full(len(p), -1e3, np.float32), frame=frame, recipe=rec)
    types = {"lym": CellType(name="lym", Geometry=CellGeometry(ELONG=1.0, ALIGN=0.0),
                             Shape=CellShape(VOL=VOL))}
    return dom, [comp], types


def _cells(dom, comps, types, pack, endo_um=0.0):
    vol_c = {0: dom.px * dom.py * 2.0 * dom.z_half}
    seeds = S.seed_cells(SEED, comps, None, types, dom, vol_c)
    tape = _Tape(texture_noise=None, gate_noise=None)
    ctape = scene_v4.cell_tape(SEED, seeds.key, tape, 1)
    TG = TissueGeometry()
    geoms = [scene_v4.cell_geometry_v4(types["lym"].Geometry, seeds.angles[j], seeds.v_star[j],
                                       seeds.z_nf[j], TG, UM) for j in range(len(seeds))]
    cells = scene_v4.grammar_cells(SEED, seeds, types, ctape, geoms, seeds.kappa, UM)
    gc = dom.coarse
    space = dict(charts=None)                    # no tubes: every cell straight
    return seeds, cells, space, vol_c


def _solve(pack):
    dom, comps, types = _scene(pack)
    seeds, cells, space, vol_c = _cells(dom, comps, types, pack)
    res, _ = scene_v4.solve(cells, dom, space)
    return dom, seeds, res


def test_newborn_volume_is_continuous_through_the_partition():
    dom, comps, types = _scene(0.6)
    P = S.pool(SEED, dom)
    q0 = S.threshold(0.6, [1.0], [VOL])
    # the next candidate to be born as PACK grows, away from the slab's faded faces
    ok = (P["u"] > q0) & (np.abs(P["xyz"][:, 2]) < dom.z_half - 2.0 * S.BIRTH_EDGE_UM)
    i = np.flatnonzero(ok)[np.argmin(P["u"][ok])]
    key, u = P["key"][i], float(P["u"][i])
    lam_mu = S.POOL_LAM * VOL
    packs = lam_mu * u * np.linspace(0.995, 1.0 / (1.0 - S.BIRTH_DELTA) + 0.005, 14)
    vol, tgt, full, others = [], [], [], []
    dv = dom.coarse.dv
    for pack in packs:
        dom, seeds, res = _solve(float(pack))
        assert res["converged_resolved"], (pack, res["steps"])
        at = {k: n for n, k in enumerate(seeds.key)}
        if key in at:
            j = at[key]
            vol.append(res["vol"][j])
            tgt.append(res["target"][j])
            full.append(seeds.v_full[j] * seeds.kappa[0])
        else:
            vol.append(0.0)
            tgt.append(0.0)
            full.append(np.nan)
        # the fully born cells around it (another candidate may be ramping in at the same time)
        others.append({k: res["vol"][n] for k, n in at.items() if k != key and seeds.beta[n] == 1})
    vol, tgt, full = np.array(vol), np.array(tgt), np.array(full)
    v_full = float(full[-1])                                # its full size, kappa included
    assert vol[0] == 0.0                                    # not yet born below its rank
    assert abs(vol[-1] - v_full) < 0.01 * v_full            # fully born past the ramp
    born = np.flatnonzero(vol > 0)
    assert vol[born[0]] < 0.1 * v_full                      # enters as a sliver, not at full size
    # resolved, it sits on its target within the solve's tolerance
    res_ok = tgt >= dropin.RESOLVE_VOXELS * dv
    assert np.all(np.abs(vol - tgt)[res_ok] <= np.maximum(2e-3 * tgt, 2.0 * dv)[res_ok])
    # and no step of 1/13 of the ramp moves it by more than a fifth of its full volume
    assert np.abs(np.diff(vol)).max() < 0.2 * v_full, np.diff(vol) / v_full
    # the cells around it give back only what kappa takes: under 3% per step
    for a, b in zip(others[:-1], others[1:]):
        common = [k for k in a if k in b and a[k] > 0]
        rel = np.array([abs(b[k] - a[k]) / a[k] for k in common])
        assert rel.max() < 0.03, rel.max()


def test_realised_pack_after_the_sheath():
    """PACK counts cells after the sheath: the brief's single inflation leaves a PACK 0.4
    compartment with a 1 um sheath short; sheath_solve's measured correction brings it back. At
    PACK 0.6 the cells and their sheath cannot both fit: the cap binds and says so."""
    out = {}
    for pack, endo in ((0.4, 1.0), (0.6, 1.0)):
        dom, comps, types = _scene(pack, endo_um=endo)
        seeds, cells, space, vol_c = _cells(dom, comps, types, pack, endo)
        gc = dom.coarse
        res, _ = scene_v4.solve(cells, dom, space)
        endo_c = np.full(len(cells), endo)
        area = matrix.cell_cell_area(res["owner"], gc.shape, gc.spacing, len(cells))
        t_in, _ = matrix.inflate(res["target"], area, endo_c, group=seeds.cid, group_volume=vol_c)
        once, _ = scene_v4.solve(cells, dom, space, target=t_in, w0=res["w"])
        one = scene_v4.realised_pack(once, endo_c, gc, seeds.cid, vol_c, {0: pack})[0]
        res, lost, rep_s = scene_v4.sheath_solve(cells, dom, space, res, endo_c,
                                                 seeds.cid, vol_c)
        hist = rep_s["shortfall"]
        assert res["converged_resolved"] and not rep_s["failed"]
        rep = scene_v4.realised_pack(res, endo_c, gc, seeds.cid, vol_c, {0: pack})[0]
        out[pack] = (one, rep, lost, hist)
    one, rep, lost, hist = out[0.4]
    assert lost == 0.0 and hist[-1] <= scene_v4.SHEATH_TOL, hist
    assert 0.4 - one["after_sheath"] > 0.01, one            # once: short
    assert abs(rep["after_sheath"] - 0.4) < 0.01, rep        # corrected: back at PACK
    assert rep["solved"] > 0.5                              # the cells carry their sheath
    one, rep, lost, hist = out[0.6]
    assert lost > 0.0 and abs(rep["solved"] - scene_v4.SHEATH_CAP) < 0.01, (lost, rep)  # capped
    assert rep["after_sheath"] < 0.6, rep                   # and short of PACK, reported
