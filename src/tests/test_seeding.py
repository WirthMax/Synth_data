"""Seeding (v4 Phase 3, geometry/seeding.py): compartments are SPAWN FIELDS whose memberships sum
to 1 and fall across a band BORDER_UM wide (Max, 2026-11-30), counts follow volume, births are
soft and keyed by structure (no flip when a candidate passes from one compartment or type to the
next), a compartment's first cell grows in from nothing, the bands are real distances whatever the
scale of a compartment's phi, each TYPE has its own arrangement (lattice / ring / random, its
ORDER), the lattice is a zoom about the tile centre along a sign-stable axis, ring seeds sit on
their layers, and a cell turned by ALIGN = 1 lies along its compartment's e1 with a body rotation
continuous through the pole.

The compartments here are mostly analytic (a tube along x with its layers, a periodic band for a
bundle, a slab of glass), built directly as geometry.domain.Compartment. One test builds a real
bundle with geometry.compartments, because its phi is a scaled bound, which no analytic phi here
reproduces.

Run from src/tests/ with synmac:
    /mnt/Vol_b/miniconda3/envs/synmac/bin/python -m pytest -q --import-mode=importlib test_seeding.py
"""
import dataclasses
import os
import sys
import types as pytypes

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import scene
import tissue_direction as tdir
from geometry import compartments as C
from geometry import domain as D
from geometry import seeding as S
from geometry.sdf import min_image, shell
from parameter import (CellGeometry, CellPlacement, CellShape, CellType, Ordered, Recipe,
                       Recipes, TissueArchitecture, TissueGeometry)

UM, ZR = 0.325, 4.0


def _domain(n=128, z_half=20.0):
    return D.make_domain((6, n, n), UM, ZR, z_half, n)


def _frame(e1):
    """A constant frame with coherence 1."""
    f = S.lattice_frame(e1)

    def frame(pts):
        n = len(pts)
        return tuple(np.tile(f[i], (n, 1)) for i in range(3)) + (np.ones(n),)
    return frame


def _const(value):
    return lambda pts: np.full(len(pts), value, np.float32)


def _comp(cid, kind, key, phi, recipe=None, e1=(1.0, 0.0, 0.0), thickness=None, chart=None):
    return D.Compartment(cid=cid, kind=kind, key=key, phi=phi, frame=_frame(e1), recipe=recipe,
                         thickness_um=thickness, chart=chart)


def _types(**spec):
    """name=(VOL um^3, ELONG, ALIGN[, ARRANGE[, ORDER]]) -> CellTypes."""
    out = {}
    for nm, sp in spec.items():
        vol, el, al = sp[:3]
        pl = CellPlacement(ARRANGE=sp[3], ORDER=sp[4] if len(sp) > 4 else 0.5) \
            if len(sp) > 3 else None
        out[nm] = CellType(name=nm, Geometry=CellGeometry(ELONG=el, ALIGN=al),
                           Shape=CellShape(VOL=vol), Placement=pl)
    return out


def _rho(pts, py):
    """Distance from a tube centreline along x through y = z = 0, periodic in y."""
    d = min_image(np.asarray(pts, np.float64), py=py)
    return np.sqrt(d[:, 1] ** 2 + d[:, 2] ** 2)


def _grid_points(grid):
    Z, Y, X = np.meshgrid(*[grid.origin[a] + np.arange(grid.shape[a]) * grid.spacing[a]
                            for a in range(3)], indexing="ij")
    return np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)


def _volumes(comps, grid):
    """Each compartment's realised volume (first phi < 0 in priority order) on a grid, um^3."""
    pts = _grid_points(grid)
    ph = np.stack([c.phi(pts) for c in comps])
    first = np.argmax(ph < 0, axis=0)
    return {c.cid: float((first == i).sum() * grid.dv) for i, c in enumerate(comps)}


def _owner_at(comps, pts):
    ph = np.stack([c.phi(pts) for c in comps])
    return np.array([comps[i].cid for i in np.argmax(ph < 0, axis=0)])


def _tube_scene(pack_bg=0.6, pack_bundle=0.85, border_bundle=0.0):
    """Glass beyond |x| = 15 um, a tube along x (lumen 4 um, a 1.5 um endothelial layer, a media
    to 11 um), a bundle in the periodic band 9 < y < 19 and a background; endothelial cells ring,
    myocytes lattice (ORDER 0.5), the rest random."""
    dom = _domain(128, 15.0)
    py = dom.py
    rec = dict(
        endo=Recipe(ORIENT="axial", PACK=0.9, Mix={"endo": 1.0}),
        media=Recipe(ORIENT="circumferential", PACK=0.85, Mix={"smc": 1.0}),
        bundle=Recipe(ORIENT="director", PACK=pack_bundle, BORDER_UM=border_bundle,
                      Mix={"myo": 1.0}),
        bg=Recipe(ORIENT="director", PACK=pack_bg, Mix={"fib": 0.7, "lym": 0.3}))
    comps = [
        _comp(0, "glass", ("glass",),
              lambda p: (15.0 - np.abs(min_image(p, px=dom.px)[:, 0])).astype(np.float32)),
        _comp(1, "lumen", ("tube", 0, "lumen"), lambda p: (_rho(p, py) - 4.0).astype(np.float32)),
        _comp(2, "endothelium", ("tube", 0, "endothelium"),
              lambda p: shell(_rho(p, py), 4.0, 5.5).astype(np.float32), rec["endo"],
              thickness=1.5),
        _comp(3, "media", ("tube", 0, "media"),
              lambda p: shell(_rho(p, py), 5.5, 11.0).astype(np.float32), rec["media"],
              e1=(0.0, 1.0, 0.0), thickness=5.5),
        _comp(4, "bundle", ("bundle", 0),
              lambda p: (np.abs(min_image(p - [0.0, 14.0, 0.0], py=py)[:, 1]) - 5.0)
              .astype(np.float32), rec["bundle"], e1=(1.0, 0.2, 0.0)),
        _comp(5, "background", ("background",), _const(-1e3), rec["bg"]),
    ]
    types = _types(endo=(40.0, 2.5, 1.0, "ring", 1.0), smc=(300.0, 5.0, 1.0),
                   myo=(600.0, 3.0, 1.0, "lattice", 0.5), fib=(400.0, 3.0, 1.0),
                   lym=(150.0, 1.0, 0.0))
    return dom, comps, types


def test_type_volumes_from_shape_or_radius():
    types = {"a": CellType(name="a", Geometry=CellGeometry(ELONG=3.0),
                           Shape=CellShape(VOL=500.0, VOL_CV=0.3)),
             "b": CellType(name="b", Geometry=CellGeometry(RADIUS=10.0, ELONG=1.5)),
             "c": CellType(name="c", Geometry=CellGeometry(RADIUS=4.0))}
    mu, sigma, elong, names = S.type_volumes(types, um_per_vox=UM)
    assert names == ["a", "b", "c"]
    assert mu[0] == 500.0 and np.isclose(sigma[0], np.sqrt(np.log(1.09)))
    assert np.isclose(mu[1], 4.0 / 3.0 * np.pi * (10.0 * UM) ** 3)
    assert np.isclose(sigma[1], np.sqrt(np.log(1.04)))             # CellShape's default CV 0.2
    assert mu[2] == CellShape().VOL.lo                               # 9.2 um^3 clipped up to 30
    assert np.allclose(elong, [3.0, 1.5, CellGeometry().ELONG.v])


def test_pool_keys_stable_when_slab_deepens_or_period_grows():
    small = S.pool(11, _domain(128, 12.0))
    for big in (S.pool(11, _domain(128, 30.0)), S.pool(11, _domain(160, 12.0))):
        at = {k: i for i, k in enumerate(big["key"])}
        idx = np.array([at[k] for k in small["key"]])            # every small key exists in big
        for f in ("xyz", "u", "v", "z", "z_nf", "o3"):
            assert np.array_equal(small[f], big[f][idx]), f
    # the rank filter only drops candidates; it never changes a draw
    sub = S.pool(11, _domain(128, 12.0), u_max=0.1)
    at = {k: i for i, k in enumerate(small["key"])}
    idx = np.array([at[k] for k in sub["key"]])
    assert np.array_equal(sub["xyz"], small["xyz"][idx]) and (sub["u"] < 0.1).all()
    assert len(sub["key"]) == int((small["u"] < 0.1).sum())


def test_pool_density_is_uniform():
    dom = _domain(160, 25.0)                                     # 5 bins: half bins at the seam
    P = S.pool(5, dom)
    x = P["xyz"]
    assert (np.abs(x[:, :2]) <= 0.5 * dom.px).all() and (np.abs(x[:, 2]) < dom.z_half).all()
    vol = dom.px * dom.py * 2.0 * dom.z_half
    n_exp = S.POOL_LAM * vol
    assert abs(len(x) - n_exp) < 4.0 * np.sqrt(n_exp)
    # the half bins at the lateral seam are as dense as the rest
    seam = np.abs(x[:, 0]) > 0.5 * dom.px - 0.5 * S.POOL_BIN_UM
    n_seam = S.POOL_LAM * vol * (S.POOL_BIN_UM / dom.px)
    assert abs(seam.sum() - n_seam) < 4.0 * np.sqrt(n_seam)


def test_threshold_raises_when_pool_saturates():
    q = S.threshold(0.75, [0.5, 0.5], [200.0, 400.0])
    assert np.isclose(q, 0.75 / (S.POOL_LAM * 300.0))
    with pytest.raises(ValueError, match="pool saturated.*Raise the mix"):
        S.threshold(1.0, [1.0], [15.0])


def _one(pack, mix=None, z_half=20.0):
    """Glass nowhere, one background of PACK pack spawning the types of `mix` (default one type)."""
    dom = _domain(128, z_half)
    rec = Recipe(ORIENT="random", PACK=pack, Mix=mix or {"a": 1.0})
    comps = [_comp(0, "glass", ("glass",), _const(1e3)),
             _comp(1, "background", ("background",), _const(-1e3), rec)]
    return dom, comps, {1: dom.px * dom.py * 2.0 * dom.z_half}


def test_births_continuous_and_nested_in_pack():
    types = _types(a=(250.0, 1.0, 0.0))
    out = {}
    for pack in (0.6, 0.6001, 0.7):
        dom, comps, vol_c = _one(pack)
        out[pack] = S.seed_cells(3, comps, None, types, dom, vol_c)
    a, b, c = out[0.6], out[0.6001], out[0.7]
    wa, wb, wc = (dict(zip(o.key, o.beta)) for o in (a, b, c))
    common = set(wa) | set(wb)
    assert max(abs(wa.get(k, 0.0) - wb.get(k, 0.0)) for k in common) < 0.05
    assert all(wc.get(k, 0.0) >= w - 1e-12 for k, w in wa.items())   # births are nested in PACK
    assert ((a.beta > 0) & (a.beta < 1)).any()                         # and some are ramping in


def test_spawn_fields_sum_to_one_and_ramp_across_the_border():
    """Glass beyond |x| = 20, a band compartment |y| < 6 of border W, the background below it:
    the memberships sum to 1, the band's falls from 1 to 0 over W centred on |y| = 6 while the
    background's rises, glass takes its own 1.5 um ramp; a phi 0.3 x the distance reads the same."""
    rng = np.random.default_rng(6)
    pts = np.stack([rng.uniform(-30, 30, 6000), rng.uniform(-15, 15, 6000),
                    rng.uniform(-5, 5, 6000)], 1)
    for border, g in ((0.0, 1.0), (10.0, 1.0), (10.0, 0.3)):
        comps = [_comp(0, "glass", ("glass",),
                       lambda p: (20.0 - np.abs(p[:, 0])).astype(np.float32)),
                 _comp(1, "bundle", ("bundle", 0),
                       lambda p, g=g: (g * (np.abs(p[:, 1]) - 6.0)).astype(np.float32),
                       Recipe(PACK=0.8, BORDER_UM=border)),
                 _comp(2, "background", ("background",), _const(-1e3), Recipe(PACK=0.5))]
        m = S.spawn_fields(comps, pts)
        assert np.allclose(m.sum(0), 1.0)
        W = np.hypot(border, S.BIRTH_EDGE_UM)
        assert np.isclose(S.border_width(comps[1]), W)
        mid = np.abs(pts[:, 0]) < 20.0 - 1.0                      # away from the glass ramp
        d = np.abs(pts[:, 1]) - 6.0
        want = S.smoothstep(0.5 - d / W)
        assert np.abs(m[1, mid] - want[mid]).max() < 1e-3, (border, g)
        assert np.allclose(m[2, mid], 1.0 - want[mid], atol=1e-3)
        out = np.abs(pts[:, 0]) > 20.0 + 0.75
        assert np.all(m[0, out] == 1.0) and np.all(m[1:, out] == 0.0)


def test_face_fade():
    z = np.array([0.0, 19.0, 20.0, 18.5])
    f = S.face_fade(z, 20.0)
    assert f[0] == 1.0 and f[2] == 0.0 and 0.0 < f[1] < 1.0 and f[3] == 1.0


def test_edge_distance_is_a_distance_whatever_the_phi_scale():
    rng = np.random.default_rng(4)
    pts = rng.uniform(-8.0, 8.0, (4000, 3))
    true = np.linalg.norm(pts, axis=1) - 5.0
    for g in (1.0, 0.3, 0.07):                                   # a bound g x (true distance)
        comp = _comp(1, "bundle", ("bundle", 0), lambda p, g=g: (g * (np.linalg.norm(
            p, axis=1) - 5.0)).astype(np.float32))
        d = S.edge_distance(comp, pts)
        near = np.abs(true) < 1.4
        assert np.abs(d[near] - true[near]).max() < 0.01, g      # the distance, not the bound
        far = np.abs(true) > 1.6
        assert np.all(d[far] == np.sign(true[far]) * S.BIRTH_EDGE_UM)
    # a footprint-like phi that OVERSTATES distance (|grad| 1.8) is read back as the distance too
    over = _comp(0, "background", ("background",),
                 lambda p: (1.8 * (p[:, 2] - 1.0)).astype(np.float32))
    assert np.allclose(S.edge_distance(over, pts)[np.abs(pts[:, 2] - 1.0) < 1.4],
                       (pts[:, 2] - 1.0)[np.abs(pts[:, 2] - 1.0) < 1.4], atol=1e-5)


def test_births_ignore_the_scale_of_phi():
    """A compartment's phi only promises a sign and |grad phi| <= 1, and builders scale it down to
    keep that (a bundle to a median 0.29 at its edge). The births must not care: the tube scene
    with the bundle's and the glass's phi multiplied by 0.3 seeds the same cells, the same weights
    and the same kappa -- read raw, their bands would be 3.3x wider."""
    dom, comps, types = _tube_scene(border_bundle=6.0)
    vol_c = _volumes(comps, dom.coarse)
    a = S.seed_cells(17, comps, None, types, dom, vol_c)

    def scaled(f):
        return lambda p: (0.3 * np.asarray(f(p), np.float64)).astype(np.float32)
    shrunk = [dataclasses.replace(c, phi=scaled(c.phi)) if c.kind in ("glass", "bundle") else c
              for c in comps]
    b = S.seed_cells(17, shrunk, None, types, dom, vol_c)
    assert a.key == b.key
    assert np.abs(a.beta - b.beta).max() < 1e-4
    for c in a.kappa:
        assert np.isclose(a.kappa[c], b.kappa[c], rtol=1e-4), c
    # and the band is W wide, centred on the bundle's edge: background cells reach W / 2 into the
    # bundle and myocytes W / 2 out of it, no farther
    W = S.border_width(comps[4])
    into = 5.0 - np.abs(min_image(a.xyz - [0.0, 14.0, 0.0], py=dom.py)[:, 1])   # > 0 inside
    bg = (a.cid == 5) & (np.abs(a.xyz[:, 0]) < 13.0)
    assert 0.0 < into[bg].max() <= 0.5 * W + 1e-6
    assert into[a.cid == 4].min() >= -0.5 * W - 2.0               # lattice sites jitter


def test_edge_fade_on_a_real_bundle():
    """A bundle from geometry.compartments (Ordered defaults: ROUGH 0.25, ASPECT 3) has a phi whose
    |grad| is 0.29 at its edge. Marching in from its surface along the normal, edge_distance reads
    the distance marched (raw phi read 67% short), and with births faded over real distance the
    bundle's kappa is ~1 (it was 1.72-1.79 on this scene, 1.21-1.33 for the background)."""
    shape = (6, 128, 128)
    dom = D.make_domain(shape, UM, ZR, 15.0, 128)
    rng = np.random.default_rng(9)
    tape = pytypes.SimpleNamespace(**{k: rng.standard_normal(shape).astype(np.float32)
                                      for k in ("support3",) + C.DIR_KEYS})
    tape.struct_noise = rng.standard_normal((1,) + shape).astype(np.float32)
    rec = Recipes(Bundle=Recipe(ORIENT="director", PACK=0.85, Mix={"myo": 1.0}),
                  Background=Recipe(ORIENT="director", PACK=0.6, Mix={"fib": 1.0}))
    world = dict(ARCH=TissueArchitecture(Structures=[Ordered(FRAC=0.3)]),
                 TG=TissueGeometry(COVER=1.0), RECIPES=rec)
    comps, rep = C.build_compartments(4, world, tape, dom)
    bundle = next(c for c in comps if c.kind == "bundle")
    # surface points by Newton from candidates near the edge, then rays inward along the normal
    P = S.pool(3, dom)["xyz"]
    x = P[np.abs(np.asarray(bundle.phi(P), np.float64)) < 1.0][:400]
    for _ in range(6):
        g = S._grad(bundle.phi, x, h=0.05)
        step = np.asarray(bundle.phi(x), np.float64) / np.maximum((g * g).sum(1), 1e-12)
        x = x - step[:, None] * g
    nrm = S._unit(S._grad(bundle.phi, x, h=0.05))
    assert np.median(np.linalg.norm(S._grad(bundle.phi, x, h=0.05), axis=1)) < 0.5  # a bound
    for t in (0.375, 0.75, 1.125):
        err = np.abs(-S.edge_distance(bundle, x - t * nrm) / t - 1.0)
        assert np.median(err) < 0.1, (t, np.median(err))
    vol_c = {c["cid"]: c["vol_um3"] for c in rep["compartments"] if not c["cell_free"]}
    types = _types(myo=(600.0, 3.0, 1.0), fib=(400.0, 2.0, 0.5))
    ss = S.seed_cells(5, comps, None, types, dom, vol_c)
    assert ss.report[bundle.cid]["kappa"] < 1.25, ss.report[bundle.cid]
    bg = next(c for c in comps if c.kind == "background")
    assert ss.report[bg.cid]["kappa"] < 1.25, ss.report[bg.cid]


def test_types_follow_pi():
    """Each type of a compartment is its own rank interval: its count follows its share, a zero
    share is never born, and a share change moves births between types softly (no flip)."""
    types = _types(a=(300.0, 1.0, 0.0), b=(300.0, 1.0, 0.0), c=(300.0, 1.0, 0.0),
                   d=(300.0, 1.0, 0.0))
    pi = np.array([0.5, 0.0, 0.3, 0.2])
    dom, comps, vol_c = _one(0.6, dict(a=0.5, b=0.0, c=0.3, d=0.2), z_half=30.0)
    ss = S.seed_cells(0, comps, None, types, dom, vol_c)
    w = np.bincount(ss.type, weights=ss.beta, minlength=4)
    assert w[1] == 0.0
    n = w.sum()
    assert np.all(np.abs(w - n * pi) <= 3.0 * np.sqrt(n * pi * (1.0 - pi)) + 1e-9), w
    dom, comps2, _ = _one(0.6, dict(a=0.5001, b=0.0, c=0.3, d=0.2), z_half=30.0)
    s2 = S.seed_cells(0, comps2, None, types, dom, vol_c)
    wa = {k: (t, b) for k, t, b in zip(ss.key, ss.type, ss.beta)}
    for k, t, b in zip(s2.key, s2.type, s2.beta):
        if k in wa and wa[k][0] != t:                            # a candidate that changed type
            assert wa[k][1] < 0.05 and b < 0.05


def test_target_volumes_fill_pack_per_group():
    rng = np.random.default_rng(1)
    n = 4000
    groups = np.r_[np.full(n, 2), np.full(n, 7)]
    beta = np.clip(rng.random(2 * n) * 1.5, 1e-3, 1.0)
    mu_t = np.r_[np.full(n, 300.0), np.full(n, 1e4)]
    sig = np.full(2 * n, np.sqrt(np.log1p(0.2 ** 2)))
    zn = rng.standard_normal(2 * n)
    vs, vf, kappa = S.target_volumes(beta, mu_t, sig, zn, groups, {2: 0.75, 7: 0.9},
                                     {2: 1e6, 7: 5e7}, {2: 300.0, 7: 1e4})
    assert np.isclose(vs[groups == 2].sum(), 0.75 * 1e6, rtol=1e-9)
    assert np.isclose(vs[groups == 7].sum(), 0.9 * 5e7, rtol=1e-9)
    for g in (2, 7):
        r = vs[groups == g] / (beta[groups == g] * vf[groups == g])
        assert np.allclose(r, kappa[g])                          # one kappa per compartment
    assert abs(vf[groups == 2].mean() / 300.0 - 1.0) < 0.02      # the lognormal keeps its mean


def test_target_volumes_floor_at_one_mean_cell():
    """A lone newborn is dealt beta x V_full x N (N = PACK |C| / mu_bar), never the whole
    compartment: without the floor a cell at beta 0.003 was dealt all of PACK |C|."""
    want = 0.6 * 268.0                                           # PACK |C|: N = 0.32 cells of 500
    for beta in (1e-3, 0.1, 0.5, 1.0):
        vs, vf, k = S.target_volumes([beta], [500.0], [0.0], [0.0], [1], {1: 0.6}, {1: 268.0},
                                     {1: 500.0})
        assert np.isclose(vs[0], beta * want) and np.isclose(k[1], want / 500.0)
    # a second cell ramping in: sum V* follows the births up to one mean cell, then holds PACK |C|
    # exactly, and passes the kink without a jump
    b2 = np.linspace(0.0, 1.0, 201)
    tot = np.array([S.target_volumes([0.6, b], [500.0, 500.0], [0.0, 0.0], [0.0, 0.0], [1, 1],
                                     {1: 0.6}, {1: 268.0}, {1: 500.0})[0].sum() for b in b2])
    assert np.allclose(tot, want * np.minimum(1.0, 0.6 + b2))
    assert np.abs(np.diff(tot)).max() <= want * (b2[1] - b2[0]) * (1.0 + 1e-9)


def test_first_birth_in_a_small_compartment_ramps_in_from_zero():
    """PACK swept across the first birth of a 4 um sphere (268 um^3, under one 500 um^3 cell): the
    newborn's V* starts at ~0 and never exceeds beta x V_full x N, and the report says how much of
    PACK |C| no cell holds. Before the floor, the first candidate at beta 0.003 was dealt the
    full 149 um^3."""
    dom = _domain(128, 20.0)
    types = _types(a=(500.0, 1.0, 0.0))
    R = 4.0
    vol = 4.0 / 3.0 * np.pi * R ** 3

    def comps(pack):
        return [_comp(0, "glass", ("glass",), _const(1e3)),
                _comp(1, "bundle", ("bundle", 0),
                      lambda p: (np.linalg.norm(p, axis=1) - R).astype(np.float32),
                      Recipe(ORIENT="random", PACK=pack, Mix={"a": 1.0})),
                _comp(2, "background", ("background",), _const(-1e3),
                      Recipe(ORIENT="random", PACK=0.5, Mix={"a": 1.0}))]
    vol_c = {1: vol, 2: dom.px * dom.py * 2.0 * dom.z_half}
    P = S.pool(7, dom)
    m = S.spawn_fields(comps(0.5), P["xyz"])[1]                  # the sphere's membership
    live = m > 0
    u0 = (P["u"][live] / m[live]).min()                          # the first to be born: u < m q
    pack0 = u0 * S.POOL_LAM * 500.0                              # where q reaches it
    assert 0.05 < pack0 < 1.0 / 1.05
    first = None
    for f in (0.0, 5e-4, 1e-3, 3e-3, 1e-2, 2e-2, 5e-2):
        ss = S.seed_cells(7, comps(pack0 * (1.0 + f)), None, types, dom, vol_c)
        sel = ss.cid == 1
        n_exp = pack0 * (1.0 + f) * vol / 500.0
        assert np.all(ss.v_star[sel] <= ss.beta[sel] * ss.v_full[sel] * n_exp * (1.0 + 1e-9))
        held = ss.v_star[sel].sum()
        if sel.any():
            assert np.isclose(ss.report[1]["unfilled"], 1.0 - held / (n_exp * 500.0))
            if first is None:
                first = held / (n_exp * 500.0)
    assert first is not None and first < 0.01, first             # born at ~0, not at PACK |C|


def test_expected_count_follows_volume():
    dom = _domain(256, 30.0)
    vol = dom.px * dom.py * 2.0 * dom.z_half
    types = _types(a=(300.0, 2.0, 0.5))
    rec = Recipe(PACK=0.75, Mix={"a": 1.0})
    comps = [_comp(0, "glass", ("glass",), _const(1e3)),
             _comp(1, "background", ("background",), _const(-1e3), rec)]
    n_exp = 0.75 * vol / 300.0
    counts = []
    for seed in range(4):
        ss = S.seed_cells(seed, comps, None, types, dom, {1: vol})
        assert (ss.beta > 0).all() and (ss.beta <= 1).all() and (ss.cid == 1).all()
        assert np.isclose(ss.v_star.sum(), 0.75 * vol, rtol=1e-9)
        assert np.isclose(ss.report[1]["n_expected"], n_exp)
        counts.append(len(ss))
    mean = float(np.mean(counts))
    assert abs(mean / n_exp - 1.0) < 0.05
    assert abs(mean - n_exp) < 3.0 * np.sqrt(n_exp / len(counts))


def test_lattice_spacing_packs_volume():
    for site, el in ((1e4 / 0.9, 5.0), (700.0, 0.15)):
        s, l = S.lattice_spacing(site, el)
        assert np.isclose(np.sqrt(3.0) / 2.0 * s * s * l, site)
        assert np.isclose(l / s, el)


def test_each_type_its_own_arrangement():
    """Two types in ONE compartment, ordered differently: the myocytes on a lattice (one site per
    myocyte of their share, keyed per type), the fibroblasts random among them; both counts follow
    their shares, and the report says which is which."""
    dom = _domain(160, 25.0)
    vol = dom.px * dom.py * 2.0 * dom.z_half
    rec = Recipe(ORIENT="director", PACK=0.8, Mix={"myo": 0.4, "fib": 0.6})
    comps = [_comp(0, "glass", ("glass",), _const(1e3)),
             _comp(1, "bundle", ("bundle", 0), _const(-1e3), rec,
                   chart=dict(kind="bundle", axis=np.array([1.0, 0.0, 0.0])))]
    types = _types(myo=(2000.0, 4.0, 1.0, "lattice", 1.0), fib=(400.0, 3.0, 0.5))
    ss = S.seed_cells(5, comps, None, types, dom, {1: vol})
    myo = ss.type == ss.names.index("myo")
    assert set(ss.arrangement[myo]) == {"lattice"} and set(ss.arrangement[~myo]) == {"random"}
    assert all(k[:3] == ("l", "bundle", "myo") for k, m in zip(ss.key, myo) if m)
    mu_bar = 0.4 * 2000.0 + 0.6 * 400.0
    n_exp = 0.6 * 0.8 * vol / mu_bar
    assert abs(ss.beta[~myo].sum() / n_exp - 1.0) < 0.1, (ss.beta[~myo].sum(), n_exp)
    t = ss.report[1]["types"]
    assert t["myo"]["arrangement"] == "lattice" and t["fib"]["arrangement"] == "random"
    s, l = t["myo"]["s"], t["myo"]["l"]
    assert np.isclose(np.sqrt(3.0) / 2.0 * s * s * l, mu_bar / (0.4 * 0.8))
    # the lattice holds one site per myocyte of the share: with membership 1 everywhere, its
    # births are exactly its sites as v thins them against the seam share, faded off the slab
    # faces and at the top of v's ramp
    L = S.lattice_sites(5, ("bundle",), s, l, np.array([1.0, 0.0, 0.0]), dom, 1.0, "myo")
    w = L["w_seam"]
    assert np.isclose(ss.beta[myo].sum(), ((L["v"] < w) * S.face_fade(L["xyz"][:, 2], dom.z_half)
                                           * S.smoothstep((w - L["v"]) / S.BIRTH_DELTA)).sum())
    n_lat = 0.4 * 0.8 * vol / mu_bar                              # counts from volume
    assert abs(w.sum() / n_lat - 1.0) < 0.3                        # sites over the slab
    at = {k: i for i, k in enumerate(L["keys"])}
    rows = [at[k] for k, m in zip(ss.key, myo) if m]
    assert np.allclose(ss.xyz[myo], min_image(L["ideal"][rows], px=dom.px, py=dom.py))


def test_lattice_count_seam_and_keys():
    dom = _domain(256, 30.0)
    vol = dom.px * dom.py * 2.0 * dom.z_half
    s, l = S.lattice_spacing(600.0 / 0.85, 3.0)
    comp = _comp(1, "bundle", ("bundle", 3), _const(-1e3))
    e1 = np.array([np.cos(0.5), np.sin(0.5), 0.1])
    L = S.lattice_sites(4, comp, s, l, e1, dom, 0.5, "a")
    inz = np.abs(L["xyz"][:, 2]) < dom.z_half
    n_exp = 0.85 * vol / 600.0
    assert abs(L["w_seam"][inz].sum() / n_exp - 1.0) < 0.10
    # the seam band: sites are laid out half a spacing past the wrap and crossfade over one
    # spacing centred on it; deeper in they weigh 1
    f = min(s, l)
    edge = np.max(np.abs(L["ideal"][:, :2]) - 0.5 * dom.px, axis=1)
    assert np.all(edge < 0.5 * f + 1e-9)
    assert ((L["w_seam"] > 0) & (L["w_seam"] < 0.5)).any()
    assert np.all(L["w_seam"][edge <= -0.5 * f] == 1.0)
    assert np.all(L["w_seam"][edge > -0.5 * f] < 1.0)
    assert np.all(np.abs(L["xyz"][:, :2]) <= 0.5 * dom.px + 1e-9)       # wrapped into the period
    # ORDER moves a site along a fixed direction; its key and draws never change
    lo = S.lattice_sites(4, comp, s, l, e1, dom, 0.2, "a")
    hi = S.lattice_sites(4, comp, s, l, e1, dom, 0.8, "a")
    at = {k: i for i, k in enumerate(lo["keys"])}
    common = [(at[k], j) for j, k in enumerate(hi["keys"]) if k in at]
    assert len(common) == len(hi["keys"])                         # fewer reach the slab at 0.8
    assert all(k[:4] == ("l", "bundle", 3, "a") for k in hi["keys"])
    i, j = np.array(common).T
    for f in ("eps", "v", "z", "z_nf", "o3", "ideal"):
        assert np.array_equal(lo[f][i], hi[f][j]), f
    d_lo = min_image(lo["xyz"][i] - lo["ideal"][i], px=dom.px, py=dom.py)
    d_hi = min_image(hi["xyz"][j] - hi["ideal"][j], px=dom.px, py=dom.py)
    assert np.allclose(d_hi, d_lo * (0.2 / 0.8), atol=1e-9)


def test_lattice_seam_crossfade_sums_to_one():
    """Wrapped into the period, a lattice and its periodic images weigh 1 together at every point,
    corners included: the seam is a soft border between the lattice and itself."""
    px, py, f = 52.0, 41.6, 9.0
    rng = np.random.default_rng(0)
    x = np.column_stack([rng.uniform(-px / 2, px / 2, 4000), rng.uniform(-py / 2, py / 2, 4000),
                         np.zeros(4000)])
    tot = sum(S._seam_weight(x + np.array([a * px, b * py, 0.0]), px, py, f)
              for a in (-1, 0, 1) for b in (-1, 0, 1))
    assert np.allclose(tot, 1.0, atol=1e-12)


def test_lattice_seam_keeps_the_density():
    """Myocyte-sized lattice cells on a period barely one cell long along the rows: over row
    directions the births add up to the counts from volume, so kappa does not inflate every cell
    for a seam. The fade to 0 on both sides kept 0.66-0.68 of the density here (dealing the heart
    tile's myocytes 1.6x their VOL, 2026-12-01); the crossfade keeps 0.95-0.96, the rest the slab
    faces, the top of v's ramp and the lattice's own discreteness -- a row holds ~1 cell, so a
    single direction reads 0.86-1.10."""
    dom = _domain(256, 90.0)
    vol = dom.px * dom.py * 2.0 * dom.z_half
    types = _types(myo=(1e4, 5.0, 1.0, "lattice", 1.0))
    rec = Recipe(ORIENT="director", PACK=0.9, Mix={"myo": 1.0})
    axes = np.random.default_rng(0).standard_normal((8, 3)) * np.array([1.0, 1.0, 0.3])
    r = []
    for ax in axes / np.linalg.norm(axes, axis=1, keepdims=True):
        comps = [_comp(0, "glass", ("glass",), _const(1e3)),
                 _comp(1, "bundle", ("bundle", 0), _const(-1e3), rec, e1=ax,
                       chart=dict(kind="bundle", axis=ax))]
        ss = S.seed_cells(3, comps, None, types, dom, {1: vol})
        r.append(ss.beta.sum() / (0.9 * vol / 1e4))
        assert abs(r[-1] - 1.0) < 0.2, (ax, r[-1])
    assert abs(np.mean(r) - 1.0) < 0.08, r


def test_lattice_zoom_keeps_the_anchor():
    dom = _domain(128, 20.0)
    comp = _comp(1, "bundle", ("bundle", 0), _const(-1e3))
    e1 = np.array([1.0, 0.3, 0.0])
    out = [S.lattice_sites(9, comp, *S.lattice_spacing(600.0 / pack, 3.0), e1, dom, 0.0, "a")
           for pack in (0.85, 0.7)]
    anchor = ("l", "bundle", 0, "a", 0, 0, 0)
    a, b = (o["keys"].index(anchor) for o in out)
    assert np.array_equal(out[0]["ideal"][a], np.zeros(3))
    assert np.array_equal(out[1]["ideal"][b], np.zeros(3))
    assert np.array_equal(out[0]["eps"][a], out[1]["eps"][b])
    # a spacing change is a zoom about the anchor: every shared site's ideal position scales
    s0, s1 = (S.lattice_spacing(600.0 / p, 3.0)[0] for p in (0.85, 0.7))
    at = {k: i for i, k in enumerate(out[1]["keys"])}
    pairs = np.array([(i, at[k]) for i, k in enumerate(out[0]["keys"]) if k in at])
    assert np.allclose(out[1]["ideal"][pairs[:, 1]], out[0]["ideal"][pairs[:, 0]] * (s1 / s0))


def test_lattice_rows_follow_the_declared_axis_whatever_the_director_sign():
    """A bundle's director is headless and its frame sign-aligns it to the bundle axis; with FLOW
    'field' the director at the anchor can sit across that axis, where 1e-4 degrees flips its sign.
    The lattice must not care: it runs along the declared axis (chart['axis']), so the two signs
    seed the same keys at the same places -- built on e1 at the anchor, 2% of the keys survived."""
    dom = _domain(128, 15.0)
    d = 1e-6
    out = []
    for e1 in ((np.sin(d), np.cos(d), 0.0), (np.sin(d), -np.cos(d), 0.0)):
        rec = Recipe(ORIENT="director", PACK=0.85, Mix={"myo": 1.0})
        comps = [_comp(0, "glass", ("glass",), _const(1e3)),
                 _comp(1, "bundle", ("bundle", 0),
                       lambda p: (np.abs(min_image(p, py=dom.py)[:, 1]) - 12.0).astype(np.float32),
                       rec, e1=e1, chart=dict(kind="bundle", axis=np.array([1.0, 0.0, 0.0]))),
                 _comp(2, "background", ("background",), _const(-1e3),
                       Recipe(PACK=0.6, Mix={"myo": 1.0}))]
        vol_c = _volumes(comps, dom.coarse)
        out.append(S.seed_cells(2, comps, None, _types(myo=(600.0, 3.0, 1.0, "lattice", 0.3)),
                                dom, vol_c))
        assert np.array_equal(S._lattice_axis(comps[1]), [1.0, 0.0, 0.0])
    a, b = out
    lat = a.arrangement == "lattice"
    assert lat.sum() > 10 and a.key == b.key
    assert np.array_equal(a.xyz, b.xyz) and np.array_equal(a.beta, b.beta)
    assert np.allclose(a.axis, b.axis, atol=1e-5)                 # each cell's e1 is headless
    # the rows run along the declared axis: the sites are lattice_sites' along +x
    s, l = a.report[1]["types"]["myo"]["s"], a.report[1]["types"]["myo"]["l"]
    L = S.lattice_sites(2, ("bundle",), s, l, np.array([1.0, 0.0, 0.0]), dom, 0.3, "myo")
    at = {k: i for i, k in enumerate(L["keys"])}
    lat &= a.cid == 1                                             # the bundle's lattice
    rows = [at[k] for k, m in zip(a.key, lat) if m]
    assert np.allclose(a.xyz[lat], L["xyz"][rows])
    # without a declared axis (a background, a lobule) the lattice reads e1 at the anchor
    plain = _comp(3, "background", ("background",), _const(-1.0), e1=(0.0, 1.0, 0.0))
    assert np.allclose(S._lattice_axis(plain), [0.0, 1.0, 0.0])


def test_orient_aligns_long_axis():
    rng = np.random.default_rng(2)
    e1 = S._unit(rng.standard_normal((50, 3)))
    o3 = rng.random((50, 3))
    ang = S.orient(e1, 1.0, o3)
    p, az = np.arccos(1.0 - 2.0 * o3[:, 0]), 2.0 * np.pi * o3[:, 1]
    d = np.stack([np.sin(p) * np.cos(az), np.sin(p) * np.sin(az), np.cos(p)], 1)
    for k in range(50):
        R = scene.rotation_matrix(*ang[k])
        assert abs(abs(R[:, 2] @ e1[k]) - 1.0) < 1e-9             # body z: _stretch's long axis
        # the frozen frame is CARRIED by the shortest arc from its axis d to the new one: the turn
        # R R0^T has its rotation axis along d x body_z, so the cross-section is not re-rolled
        R0 = scene.rotation_matrix(np.rad2deg(p[k]), np.rad2deg(az[k]), 360.0 * o3[k, 2])
        rv = Rotation.from_matrix(R @ R0.T).as_rotvec()
        assert np.linalg.norm(np.cross(rv, np.cross(d[k], R[:, 2]))) < 1e-9
        assert np.isclose(np.linalg.norm(rv), np.arccos(np.clip(d[k] @ R[:, 2], -1.0, 1.0)))
    # a = 0: the frozen frame itself -- the isotropic axis legacy cell_geometry draws, rolled by
    # 360 o3[2] about it
    ang0 = S.orient(e1, 0.0, o3)
    for k in range(50):
        R0 = scene.rotation_matrix(np.rad2deg(p[k]), np.rad2deg(az[k]), 360.0 * o3[k, 2])
        assert np.allclose(scene.rotation_matrix(*ang0[k]), R0, atol=1e-9)
        assert np.allclose(R0[:, 2], d[k], atol=1e-9)
    # the vectorised slerp is legacy's, case by case
    a = rng.random(50)
    many = S.slerp_axes(d, e1, a)
    for k in range(50):
        assert np.allclose(many[k], tdir.slerp_axis(d[k], e1[k], a[k]), atol=1e-12)
    assert np.allclose(S.body_rotation(e1, a, o3)[:, :, 2], many, atol=1e-12)


def test_orient_is_continuous_through_the_pole():
    """An end-on director (e1 = z: TILT_DEG 0, the class bound) is where the ZYZ angles are
    singular. Legacy set the roll on top of the azimuth of the new axis, so a TILT of 1e-6 degrees
    turned the cross-section by a median 42 degrees; the rotation is now continuous there and the
    angles, whatever they do, describe it."""
    o3 = np.random.default_rng(0).random((200, 3))
    for a in (1.0, 0.6):
        rot = []
        for tilt, azim in ((0.0, 0.0), (1e-6, 40.0), (1e-6, 220.0), (1e-6, 300.0)):
            t, z = np.deg2rad(tilt), np.deg2rad(azim)
            e1 = np.array([np.sin(t) * np.cos(z), np.sin(t) * np.sin(z), np.cos(t)])
            ang = S.orient(np.broadcast_to(e1, (200, 3)), a, o3)
            assert np.all((ang[:, 0] >= 0) & (ang[:, 0] <= 180))
            assert np.all((ang[:, 1:] >= 0) & (ang[:, 1:] < 360))
            R = np.stack([scene.rotation_matrix(*g) for g in ang])
            # within ~1e-7 rad of the pole scipy reads the angles as gimbal-locked: they give
            # the rotation back to the size of the polar angle, not to rounding
            assert np.allclose(R, S.body_rotation(np.broadcast_to(e1, (200, 3)), a, o3),
                               atol=1e-7)
            rot.append(R)
        for R in rot[1:]:
            assert np.abs(R - rot[0]).max() < 1e-6, a
    # and in the pull: a moved by 1e-7 moves every body axis by ~1e-7
    e1 = S._unit(np.random.default_rng(1).standard_normal((200, 3)))
    R1, R2 = (S.body_rotation(e1, a, o3) for a in (0.5, 0.5 + 1e-7))
    assert np.abs(R1 - R2).max() < 1e-6


def test_midsurface_puts_ring_and_shell_seeds_on_the_mid_surface():
    rng = np.random.default_rng(3)
    py = 41.6
    ring = _comp(2, "endothelium", ("tube", 0, "endothelium"),
                 lambda p: shell(_rho(p, py), 4.0, 5.5).astype(np.float32), thickness=1.5)
    ang = rng.random(400) * 2.0 * np.pi
    r = 4.0 + 1.5 * rng.random(400)
    pts = np.stack([rng.uniform(-10, 10, 400), r * np.cos(ang), r * np.sin(ang)], 1)
    out = S.midsurface(pts, ring)
    assert np.abs(_rho(out, py) - 4.75).max() < 1e-3
    assert np.allclose(out[:, 0], pts[:, 0], atol=1e-6)          # straight tube: radial moves
    sheet = _comp(6, "septum", ("lobule", 0, "septum"),
                  lambda p: shell(p[:, 2] - 2.0, -1.0, 1.0).astype(np.float32), thickness=2.0)
    pts = np.stack([rng.uniform(-5, 5, 200), rng.uniform(-5, 5, 200), rng.uniform(1, 3, 200)], 1)
    assert np.abs(S.midsurface(pts, sheet)[:, 2] - 2.0).max() < 1e-3
    with pytest.raises(ValueError, match="thickness_um"):
        S.midsurface(pts, _comp(5, "background", ("background",), _const(-1.0)))


def test_seed_cells_compartments():
    dom, comps, types = _tube_scene()
    vol_c = _volumes(comps, dom.coarse)
    ss = S.seed_cells(13, comps, None, types, dom, vol_c)
    names = ss.names
    assert len(ss) == len(set(ss.key))                           # keys are unique
    assert (ss.beta > 0).all() and (ss.beta <= 1).all()
    assert set(np.unique(ss.cid)) == {2, 3, 4, 5}                # no cells in glass or lumen
    assert (np.abs(ss.xyz[:, 2]) < dom.z_half).all()
    want_types = {2: {"endo"}, 3: {"smc"}, 4: {"myo"}, 5: {"fib", "lym"}}
    pack = {2: 0.9, 3: 0.85, 4: 0.85, 5: 0.6}
    for c in (2, 3, 4, 5):
        sel = ss.cid == c
        assert {names[t] for t in ss.type[sel]} <= want_types[c]
        assert np.isclose(ss.v_star[sel].sum(), pack[c] * vol_c[c], rtol=1e-9)
        n_exp = ss.report[c]["n_expected"]
        assert 0.5 * n_exp < sel.sum() < 1.6 * n_exp, (c, sel.sum(), n_exp)
    # every seed sits where its compartment spawns (its own region or its 0.75 um band)
    m = S.spawn_fields(comps, ss.xyz)
    assert np.all(m[ss.cid, np.arange(len(ss))] > 0.0)
    assert np.mean(_owner_at(comps, ss.xyz) == ss.cid) > 0.9
    ring = ss.cid == 2
    assert np.abs(_rho(ss.xyz[ring], dom.py) - 4.75).max() < 1e-3
    assert set(ss.arrangement[ring]) == {"ring"} and set(ss.arrangement[ss.cid == 4]) == {"lattice"}
    # ALIGN 1 with coherence 1: the endothelium lies along the tube, the media along e1 = y
    assert np.allclose(np.abs(ss.axis[ring, 0]), 1.0)
    assert np.allclose(np.abs(ss.axis[ss.cid == 3, 1]), 1.0)
    lym = np.array([names[t] == "lym" for t in ss.type])
    assert np.all(ss.align[lym] == 0.0)                          # ALIGN 0 stays isotropic
    assert np.isfinite(ss.angles).all() and ss.angles.shape == (len(ss), 3)
    assert ss.report[4]["types"]["myo"]["s"] > 0 and ss.report[2]["q"] < 1


def test_seed_cells_continuous_in_pack():
    for change in (dict(pack_bg=0.6001), dict(pack_bundle=0.8501)):
        dom, comps, types = _tube_scene()
        vol_c = _volumes(comps, dom.coarse)
        a = S.seed_cells(21, comps, None, types, dom, vol_c)
        dom, comps, types = _tube_scene(**change)
        b = S.seed_cells(21, comps, None, types, dom, vol_c)
        at = {k: i for i, k in enumerate(b.key)}
        i = np.array([n for n, k in enumerate(a.key) if k in at])
        j = np.array([at[a.key[n]] for n in i])
        assert np.abs(a.beta[i] - b.beta[j]).max() < 0.05, change
        only_a = np.setdiff1d(np.arange(len(a)), i)
        only_b = np.setdiff1d(np.arange(len(b)), j)
        assert np.all(a.beta[only_a] < 0.05) and np.all(b.beta[only_b] < 0.05), change
        assert np.abs(a.xyz[i] - b.xyz[j]).max() < 1e-2               # a lattice zoom moves sites
        full = a.beta[i] > 0.5
        assert np.abs(b.v_star[j][full] / a.v_star[i][full] - 1.0).max() < 0.01, change


def test_seed_cells_needs_every_volume():
    dom, comps, types = _tube_scene()
    vol_c = _volumes(comps, dom.coarse)
    vol_c.pop(3)
    with pytest.raises(ValueError, match="vol_c has no volume for compartment cid 3"):
        S.seed_cells(1, comps, None, types, dom, vol_c)


def test_centroids_minimum_image():
    dom = _domain(64, 3.0)
    g = dom.coarse
    owner = np.zeros(g.shape, np.int32)
    owner[1:3, 10:14, :3] = 1                                    # cell 1 straddles the x seam
    owner[1:3, 10:14, 61:] = 1
    owner[0:2, 30:34, 20:26] = 3                                 # cell 3 in the interior
    seeds = np.array([[10.3, 0.0, 0.0], [1.0, 2.0, 0.5], [0.0, 0.0, 0.0]])
    c = S.centroids(owner, g, seeds, 3, dom.px, dom.py)
    ys = g.origin[1] + np.arange(10, 14) * g.spacing[1]
    zs = g.origin[0] + np.arange(1, 3) * g.spacing[0]
    assert np.isclose(c[0, 0], 0.5 * dom.px, atol=1e-9)          # the seam, not the tile centre
    assert np.isclose(c[0, 1], ys.mean()) and np.isclose(c[0, 2], zs.mean())
    assert np.array_equal(c[1], seeds[1])                        # no voxels: keeps its seed
    xs = g.origin[2] + np.arange(20, 26) * g.spacing[2]
    assert np.isclose(c[2, 0], xs.mean())


def _layer(t, depth_in=4.0):
    """A tube layer along x from rho = depth_in to depth_in + t, with the tube chart's depth."""
    py = 41.6
    comp = _comp(3, "media", ("tube", 0, "media"),
                 lambda p: shell(_rho(p, py), depth_in, depth_in + t).astype(np.float32),
                 thickness=t)
    return dataclasses.replace(comp, depth=lambda p: (_rho(p, py) - depth_in).astype(
        np.float32)), py


def test_ring_snap_layers_across_a_tube_layer():
    """A tube layer thinner than a cell is ONE ring on its mid radius; a thicker one stacks rings h
    apart from its inner face, the last a partial one centred in what is left; ORDER pulls a seed
    that share of the way; the pull fades to 0 at a layer boundary instead of the birth."""
    rng = np.random.default_rng(8)
    n = 3000
    h = 2.0
    w = min(S.BIRTH_EDGE_UM, 0.25 * h)
    for t, want in ((1.5, [0.75]), (5.0, [1.0, 3.0, 4.5])):
        comp, py = _layer(t)
        ang = rng.random(n) * 2.0 * np.pi
        r = 4.0 + t * rng.random(n)
        pts = np.stack([rng.uniform(-10, 10, n), r * np.cos(ang), r * np.sin(ang)], 1)
        x = S.ring_snap(comp, pts, h, 1.0)
        dep = _rho(x, py) - 4.0
        bounds = h * np.arange(1, int(t / h) + 1)
        clear = np.ones(n, bool) if t < h else \
            np.min(np.abs((r - 4.0)[:, None] - bounds[None]), axis=1) > w
        near = np.min(np.abs(dep[:, None] - np.array(want)[None]), axis=1)
        assert near[clear].max() < 1e-3, (t, np.unique(np.round(dep[clear], 2)))
        assert np.allclose(x[:, 0], pts[:, 0], atol=1e-6)        # radial moves only
        if t > h:                                                # on a boundary: not pulled
            on = np.array([[0.0, 4.0 + h, 0.0], [0.0, 0.0, 4.0 + 2.0 * h]])
            assert np.allclose(_rho(S.ring_snap(comp, on, h, 1.0), py) - 4.0, [h, 2.0 * h],
                               atol=1e-3)
        half = S.ring_snap(comp, pts, h, 0.5)
        assert np.allclose((_rho(half, py) - 4.0)[clear], 0.5 * (dep + (r - 4.0))[clear],
                           atol=1e-3)
    # an ellipsoid (CAPS 0) keeps its pre-grammar thickness; a capsule of the same volume and
    # ELONG is thinner (its skeleton carries the length)
    assert np.isclose(S.layer_thickness(1000.0, 0.85, CellGeometry(ELONG=8.0)), 6.55, atol=0.01)
    assert S.layer_thickness(1000.0, 0.85, CellGeometry(ELONG=8.0, CAPS=1.0)) < 6.0


def test_ring_snap_is_continuous_as_a_layer_grows_past_a_cell_thickness():
    """Review 2026-11-30: as t passed a multiple of h the new boundary's fade appeared at full
    strength and seeds past the outer face jumped by ORDER h / 2. The new boundary and the partial
    ring's centre ramp in with the partial ring's width, so the snapped seeds are continuous in t
    -- and no birth weight is lost to the boundaries at all."""
    h = 2.9
    rng = np.random.default_rng(2)
    r = 4.0 + rng.uniform(-0.5, 2 * h + 1.0, 4000)
    pts = np.stack([np.zeros_like(r), r, np.zeros_like(r)], 1)
    for n in (1, 2):
        out = []
        for t in (n * h - 1e-5, n * h + 1e-5):
            comp, py = _layer(t)
            out.append(_rho(S.ring_snap(comp, pts, h, 1.0), py))
        assert np.abs(out[1] - out[0]).max() < 1e-3, (n, np.abs(out[1] - out[0]).max())


def test_ring_snap_stops_on_the_medial_surface():
    """Review 2026-11-30: in a compartment with no inner face (a 12 um slab), a seed whose bin
    centre lay past the medial plane was thrown across it. It now stops on the ridge."""
    comp = _comp(1, "background", ("background",),
                 lambda p: (np.abs(p[:, 0]) - 6.0).astype(np.float32))
    xs = np.linspace(-5.9, 5.9, 200)
    pts = np.stack([xs, np.zeros_like(xs), np.zeros_like(xs)], 1)
    x = S.ring_snap(comp, pts, 4.4, 1.0)[:, 0]
    w = min(S.BIRTH_EDGE_UM, 0.25 * 4.4)
    assert np.all(x * xs >= -1e-6)                               # nobody crosses the midplane
    outer = np.abs(xs) > 6.0 - 4.4 + w                           # bin 0: onto its layer
    assert np.allclose(np.abs(x[outer]), 6.0 - 2.2, atol=1e-3)
    inner = np.abs(xs) < 6.0 - 4.4 - w                           # bin 1 lies past the midplane:
    assert np.abs(x[inner]).max() < 0.1                          # it stops on the ridge


def test_hold_depth_restores_the_birth_depth():
    comp, py = _layer(5.0)
    rng = np.random.default_rng(4)
    ang = rng.random(300) * 2.0 * np.pi
    r = 4.0 + 5.0 * rng.random(300)
    pts = np.stack([rng.uniform(-5, 5, 300), r * np.cos(ang), r * np.sin(ang)], 1)
    d0 = S.seed_depth(comp, pts, 2.0)
    moved = pts * np.array([1.0, 1.15, 0.9])[None]               # a relaxation step off the layer
    back = S.hold_depth(comp, moved, d0, 2.0)
    assert np.abs(_rho(back, py) - 4.0 - d0).max() < 1e-3


def test_a_shared_lattice_is_born_once():
    """Review 2026-11-30: two compartments that lay the same lattice (one recipe, one axis, one
    type -- the lobules of a host) drew it twice and thinned it independently, so in their
    overlapping band a site could be born in both: two cells on one seed. They now share it and
    cut each site's v by their memberships."""
    dom = _domain(160, 15.0)
    rec = Recipe(ORIENT="director", PACK=0.85, BORDER_UM=12.0, Mix={"myo": 1.0})
    ax = dict(kind="lobule", axis=None)
    comps = [_comp(0, "glass", ("glass",), _const(1e3)),
             _comp(1, "lobule", ("lobule", 0),
                   lambda p: min_image(p, px=dom.px)[:, 0].astype(np.float32), rec, chart=ax),
             _comp(2, "lobule", ("lobule", 1),
                   lambda p: (-min_image(p, px=dom.px)[:, 0]).astype(np.float32), rec, chart=ax),
             _comp(3, "background", ("background",), _const(-1e3), Recipe(PACK=0.3, Mix={"f": 1.0}))]
    types = _types(myo=(800.0, 3.0, 1.0, "lattice", 1.0), f=(300.0, 1.0, 0.0))
    vol = dom.px * dom.py * 2.0 * dom.z_half
    ss = S.seed_cells(3, comps, None, types, dom, {1: 0.5 * vol, 2: 0.5 * vol, 3: 1.0})
    lat = ss.arrangement == "lattice"
    assert set(np.unique(ss.cid[lat])) == {1, 2}
    x = ss.xyz[lat]
    d = np.linalg.norm(min_image(x[:, None] - x[None], px=dom.px, py=dom.py), axis=-1)
    np.fill_diagonal(d, np.inf)
    assert d.min() > 1.0, d.min()                                # no two seeds on one site
    assert len(set(ss.key)) == len(ss)
