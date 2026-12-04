"""Compartments are spawn fields and the cells are free (Max, 2026-11-30): a compartment says where
its cells are BORN (geometry.seeding.spawn_fields, Recipe.BORDER_UM), never where they may go, so
a boundary between two tissues is drawn by their cells -- a dense tissue's cells bulge into a
sparse neighbour instead of being cut at the edge, and a soft border intermixes the two tissues'
cells while a sharp one keeps them in clean lines. No kind is a wall (2026-12-02): a vessel holds
together by where its layers' cells are born, and its lumen's edge is its lining's faces. A tube's wall
cells take their shapes in the tube's own coordinates (scene_v4.attach_charts, dropin.developed),
so a circumferential cell follows the ring instead of its tangent, and the chart runs on straight
past the walk's ends instead of wrapping round the blunt cap.

Run from src/tests/ with synmac:
    /mnt/Vol_b/miniconda3/envs/synmac/bin/python -m pytest -q --import-mode=importlib test_spawn_fields.py
"""
import os
import sys
import types as pytypes

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import scene
from geometry import shape as GS
from geometry import compartments as C
from geometry import domain as D
from geometry import dropin, scene_v4
from geometry import seeding as S
from parameter import (CellGeometry, CellPlacement, CellShape, CellType, Recipe, Recipes,
                       TissueArchitecture, TissueGeometry, TubeRecipe, Vasculature)

UM, ZR = 0.325, 4.0
SEED = 9


class _Tape(dict):
    seed = SEED


def _comp(cid, kind, phi, recipe=None):
    e1 = S.lattice_frame(np.array([1.0, 0.0, 0.0]))

    def frame(pts):
        n = len(pts)
        return tuple(np.tile(e1[i], (n, 1)) for i in range(3)) + (np.ones(n),)
    return D.Compartment(cid=cid, kind=kind, key=(kind, cid), phi=phi, frame=frame, recipe=recipe)


def _types(**spec):
    """name=(VOL um^3, ELONG, ALIGN[, ARRANGE, ORDER]) -> CellTypes."""
    out = {}
    for nm, sp in spec.items():
        pl = CellPlacement(ARRANGE=sp[3], ORDER=sp[4]) if len(sp) > 3 else None
        out[nm] = CellType(name=nm, Geometry=CellGeometry(ELONG=sp[1], ALIGN=sp[2]),
                           Shape=CellShape(VOL=sp[0]), Placement=pl)
    return out


def _solve(comps, types, dom, seed=SEED):
    """Seeds, partition cells (charts attached) and the converged coarse solve."""
    g = dom.coarse
    vol, _ = C.realised_volumes(comps, g)
    vol_c = {c.cid: float(vol[c.cid]) for c in comps if c.recipe is not None}
    seeds = S.seed_cells(seed, comps, None, types, dom, vol_c)
    ctape = scene_v4.cell_tape(seed, seeds.key, _Tape(texture_noise=None, gate_noise=None), 1)
    TG = TissueGeometry()
    names = list(types)
    geoms = [scene_v4.cell_geometry_v4(types[names[int(t)]].Geometry, seeds.angles[j],
                                       seeds.v_star[j], seeds.z_nf[j], TG, UM)
             for j, t in enumerate(seeds.type)]
    cells = scene_v4.attach_charts(scene_v4.grammar_cells(seed, seeds, types, ctape, geoms,
                                                          seeds.kappa, UM), seeds, comps)
    space = scene_v4.space_on(comps, g, cells)
    res, _ = scene_v4.solve(cells, dom, space)
    return seeds, cells, res, space


def _halves(border):
    """A dense band A (|x| < px / 4, PACK 0.9, type a) in a sparser background B (PACK 0.5, type
    b), A's spawning edge BORDER_UM = border; a 10 um slab."""
    dom = D.make_domain((6, 128, 128), UM, ZR, 5.0, 128)
    px = dom.px

    def phi_a(p):
        x = np.mod(np.asarray(p)[:, 0] + px / 2.0, px) - px / 2.0
        return (np.abs(x) - px / 4.0).astype(np.float32)
    comps = [_comp(0, "bundle", phi_a, Recipe(ORIENT="random", PACK=0.9, BORDER_UM=border,
                                              Mix={"a": 1.0})),
             _comp(1, "background", lambda p: np.full(len(p), -1e3, np.float32),
                   Recipe(ORIENT="random", PACK=0.5, Mix={"b": 1.0}))]
    types = _types(a=(60.0, 1.0, 0.0), b=(60.0, 1.0, 0.0))
    return dom, comps, types, phi_a


def test_cells_are_free_across_a_border_and_a_soft_one_intermixes():
    out = {}
    for border in (0.0, 15.0):
        dom, comps, types, phi_a = _halves(border)
        seeds, cells, res, _ = _solve(comps, types, dom)
        assert res["converged_resolved"], border
        g = dom.coarse
        owner = res["owner"]
        pts = C.grid_points(g)
        inside_a = np.asarray(phi_a(pts)) < 0.0
        mine = owner >= 0
        a_cell = np.zeros(len(owner), bool)
        a_cell[mine] = seeds.cid[owner[mine]] == 0
        # A's cells bulge past A's edge into the sparse side: the brief's hard cut kept 0
        out[border] = dict(spill=float((a_cell & ~inside_a).sum() / max(a_cell.sum(), 1)),
                           d_b=-np.asarray(phi_a(seeds.xyz[seeds.cid == 1])),
                           d_a=np.asarray(phi_a(seeds.xyz[seeds.cid == 0])))
    hard, soft = out[0.0], out[15.0]
    assert hard["spill"] > 0.02, hard["spill"]
    # a sharp edge: no B cell born more than half the 1.5 um ramp inside A, nor A cell outside it
    assert hard["d_b"].max() <= 0.75 + 1e-6 and hard["d_a"].max() <= 0.75 + 1e-6
    # a soft one: each tissue's cells are born up to W / 2 into the other, and many are
    W = np.hypot(15.0, S.BIRTH_EDGE_UM)
    assert 2.5 < soft["d_b"].max() <= 0.5 * W + 1e-6 and 2.5 < soft["d_a"].max() <= 0.5 * W
    assert (soft["d_b"] > 1.0).sum() > 5 * max((hard["d_b"] > 1.0).sum(), 1)


def _tube_world():
    """A tube along z (lumen 4 um, endothelium 1.5, IEL 0.8, media 3, adventitia 3) in a
    background, COVER 1: flat endothelial cells ring, smooth muscle ring, fibroblasts random."""
    shape = (6, 96, 96)
    dom = D.make_domain(shape, UM, ZR, 8.0, shape[1])
    rng = np.random.default_rng(1)
    tape = pytypes.SimpleNamespace(**{k: rng.standard_normal(shape).astype(np.float32)
                                      for k in ("support3",) + C.DIR_KEYS})
    tape.struct_noise = rng.standard_normal((1,) + shape).astype(np.float32)
    tube = TubeRecipe(R_UM=4.0, ENDOTHELIUM_UM=1.5, IEL_UM=0.8, MEDIA_UM=3.0, ADVENT_UM=3.0,
                      PERSIST_UM=5000.0, R_WOBBLE=0.0, OVAL=0.0, LUMEN_ROUGH=0.0, WALL_CV=0.0,
                      IEL_WAVE=0.0,
                      Layers={
                          "endothelium": Recipe(ORIENT="radial", PACK=0.9, Mix={"endo": 1.0}),
                          "media": Recipe(ORIENT="circumferential", PACK=0.85,
                                          Mix={"smc": 1.0}),
                          "adventitia": Recipe(ORIENT="axial", PACK=0.45, Mix={"fib": 1.0})})
    rec = Recipes(Background=Recipe(ORIENT="random", PACK=0.4, Mix={"fib": 1.0}), Tube=tube)
    world = dict(ARCH=TissueArchitecture(Structures=[Vasculature(TILT_DEG=0.0)]),
                 TG=TissueGeometry(COVER=1.0), RECIPES=rec)
    comps, _ = C.build_compartments(SEED, world, tape, dom)
    types = _types(endo=(150.0, 0.2, 1.0, "ring", 0.8), smc=(250.0, 6.0, 1.0, "ring", 0.8),
                   fib=(200.0, 3.0, 0.5, "random", 0.5))
    return dom, comps, types


def test_a_vessel_holds_together_without_walls():
    """No kind is a wall: the cells are free everywhere, yet the vessel keeps its order -- the
    lining's voxels lie inside the media's (median depth), the lining lines the lumen from inside
    its nominal surface, no seed is born in the lamina's band, and the wall cells carry the
    tube's chart while the background's do not."""
    dom, comps, types = _tube_world()
    g = dom.coarse
    seeds, cells, res, space = _solve(comps, types, dom)
    assert res["converged_resolved"]
    assert set(space) == {"charts"}
    owner = res["owner"]
    by = {c.cid: c.kind for c in comps}
    kinds = np.array([by[int(c)] for c in seeds.cid])
    lum = next(c for c in comps if c.kind == "lumen")
    iel = next(c for c in comps if c.kind == "iel")
    pts = C.grid_points(g)
    d = np.asarray(lum.phi(pts), np.float64)                     # depth past the lumen surface
    mine = owner >= 0
    of = np.where(mine, kinds[np.maximum(owner, 0)], "")
    d_endo, d_media = d[of == "endothelium"], d[of == "media"]
    assert np.median(d_endo) < np.median(d_media)
    assert np.median(d_endo) < iel.chart["depth_in"] < np.median(d_media)
    assert (mine & (d < 0.0) & (of == "endothelium")).any()      # the lining bulges into the lumen
    assert ((of == "endothelium") & (d < 0.0)).sum() > ((of == "media") & (d < 0.0)).sum()
    dz = np.asarray(lum.phi(seeds.xyz), np.float64)
    born_in_iel = (dz > iel.chart["depth_in"] + 0.2) & (dz < iel.chart["depth_out"] - 0.2)
    assert not born_in_iel.any()
    charted = np.array([c.chart is not None for c in cells])
    assert charted[np.isin(kinds, ("endothelium", "media", "adventitia"))].mean() > 0.9
    assert not charted[kinds == "background"].any()


def test_a_wall_cell_follows_the_ring_not_its_tangent():
    """A circumferential cell laid out on the tube chart: at arc length L along its own ring its
    cost is the straight cost at distance L along e_c (the developed shape), while the point L
    along the straight tangent -- off the ring by L^2 / 2 rho -- costs more."""
    dom, comps, _ = _tube_world()
    media = next(c for c in comps if c.kind == "media")
    tube = media.chart
    rho0 = 4.0 + 1.5 + 0.8 + 1.5                                 # the media's mid radius
    seed = np.array([[rho0, 0.0, 1.0]]) + tube["poly"][tube["i0"]] * np.array([1, 1, 0])
    s0, th0, r0, d0, t0, ec0, er0 = C.tube_cell_frame(tube, seed)
    assert abs(r0[0] - rho0) < 0.2
    rot = np.stack([t0[0], er0[0], ec0[0]], 1)                   # body z (long) along e_c
    r_unit = scene.make_boundary(coeff=np.zeros(scene.n_sh(4, 2)), R=1.0, kappa=0.0, beta=1.9,
                                 L=4, l_min=2)
    cell = GS.plain_cell(centre=seed[0], rot=rot, elong=6.0, r_unit=r_unit, target=250.0)
    straight = dropin.cell_cost(cell, (seed + 6.0 * ec0).astype(np.float32))
    cell.chart = dropin.tube_cell_chart(tube["key"], lambda p: C.tube_coords(tube, p), s0[0],
                                        th0[0], r0[0], d0[0], t0[0], ec0[0], er0[0])
    foot = seed[0] - r0[0] * er0[0]
    ang = 6.0 / r0[0]
    on_ring = foot + r0[0] * (np.cos(ang) * er0[0] + np.sin(ang) * ec0[0])
    ring_cost = dropin.cell_cost(cell, on_ring[None].astype(np.float32))
    assert np.isclose(ring_cost[0], straight[0], rtol=2e-3), (ring_cost, straight)
    tangent_cost = dropin.cell_cost(cell, (seed + 6.0 * ec0).astype(np.float32))
    assert tangent_cost[0] > 1.5 * ring_cost[0]
    # the box around a charted cell holds its whole arc
    hw = dropin.half_width(cell, 4.0 * dropin._w_guess(cell))
    assert np.all(hw >= np.abs(on_ring - seed[0])[::-1] - 1e-6)


def test_tube_chart_runs_on_straight_past_the_walk_ends():
    dom, comps, _ = _tube_world()
    tube = next(c for c in comps if c.kind == "media").chart
    V, T = tube["poly"], tube["T"]
    n = np.cross(T[-1], [1.0, 0.0, 0.0])
    n /= np.linalg.norm(n)
    a = np.array([1.0, 4.0, 9.0])
    p = V[-1] + a[:, None] * T[-1] + 6.0 * n
    s, th, d = C.tube_coords(tube, p)
    assert np.allclose(s, tube["s"][-1] + a, atol=1e-4)          # on the cap s would stop
    assert np.allclose(d, 6.0 - C.tube_radius(tube, np.full(3, tube["s"][-1]), th), atol=1e-4)
    n0 = np.cross(T[0], [1.0, 0.0, 0.0])
    n0 /= np.linalg.norm(n0)
    q = V[0] - a[:, None] * T[0] + 6.0 * n0                       # and before the start
    s, _, d = C.tube_coords(tube, q)
    assert np.allclose(s, tube["s"][0] - a, atol=1e-4)


def test_a_wide_tube_border_is_not_cut_by_the_chart():
    """Review 2026-11-30: the tube chart stopped 4 um past the outer wall, so an adventitia of
    BORDER_UM 30 (a 15 um half band) stopped spawning there in a step. The chart now reaches past
    the widest half band, and the membership follows its declared ramp out to it. (A 192 px period,
    so the points stay nearer this tube than its periodic image.)"""
    shape = (6, 192, 192)
    dom = D.make_domain(shape, UM, ZR, 8.0, shape[1])
    rng = np.random.default_rng(1)
    tape = pytypes.SimpleNamespace(**{k: rng.standard_normal(shape).astype(np.float32)
                                      for k in ("support3",) + C.DIR_KEYS})
    tape.struct_noise = rng.standard_normal((1,) + shape).astype(np.float32)
    tube = TubeRecipe(R_UM=4.0, ENDOTHELIUM_UM=1.5, IEL_UM=0.8, MEDIA_UM=3.0, ADVENT_UM=3.0,
                      PERSIST_UM=5000.0, R_WOBBLE=0.0, OVAL=0.0, LUMEN_ROUGH=0.0, WALL_CV=0.0,
                      IEL_WAVE=0.0,
                      Layers={
                          "endothelium": Recipe(PACK=0.9), "media": Recipe(PACK=0.85),
                          "adventitia": Recipe(PACK=0.45, BORDER_UM=30.0)})
    world = dict(ARCH=TissueArchitecture(Structures=[Vasculature(TILT_DEG=0.0)]),
                 TG=TissueGeometry(COVER=1.0), RECIPES=Recipes(Tube=tube))
    comps, _ = C.build_compartments(SEED, world, tape, dom)
    adv = next(c for c in comps if c.kind == "adventitia")
    ch = adv.chart
    assert ch["reach"] >= ch["r_out"] + 0.5 * np.hypot(30.0, 1.5)
    foot = ch["poly"][ch["i0"]]
    n = np.cross(ch["T"][ch["i0"]], [1.0, 0.0, 0.0])
    n /= np.linalg.norm(n)
    out = np.array([2.0, 4.0, 6.0, 8.0, 10.0, 14.0])
    m = S.spawn_fields(comps, foot + (ch["r_out"] + out)[:, None] * n)[adv.cid]
    want = S.smoothstep(0.5 - out / np.hypot(30.0, 1.5))
    assert np.allclose(m, want, atol=0.02), (m, want)


def test_a_flat_cell_gets_a_flat_nucleus():
    """Review 2026-11-30: the legacy NUC_ELONG floor (0.3) undid the nucleus fit for a flat cell
    and pushed the nucleus through its faces; the fit is now clipped to the class bounds."""
    geo = CellGeometry(ELONG=0.15, NUC_ELONG=0.4, NUC_FRAC=0.6)
    g = scene_v4.cell_geometry_v4(geo, (0.0, 0.0, 0.0), 700.0, 1.0, TissueGeometry(), UM)
    assert g.NUC_ELONG.v < 0.3
    assert np.isclose(g.NUC_ELONG.v, scene.nuc_elong_fit(0.4, 0.15, g.NUC_FRAC.v))
