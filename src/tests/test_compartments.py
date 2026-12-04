"""Compartments (v4 Phase 3, geometry/compartments.py): the block-field sampler, the periodic
footprint and its continuity in COVER, the prior director, the tube walk and chart, the bundle
volumes and keyed centres, lobules and septa, and the priority map that turns them into exactly one
compartment per voxel. Also the review fixes (2026-11-29), each test failing when its bug is put
back: the metric minimum image under an oblique axis (bundle seams, lobules meeting with no
septum), the first lobule born small, smoothing continuous across kernel-radius steps, the tube
clamp continuous, the memo seeing in-place edits, the COVER sweep that tells a level set from a
staircase, and the matrix bias decaying past the tube chart's reach.

Run from src/tests/ with synmac:
    /mnt/Vol_b/miniconda3/envs/synmac/bin/python -m pytest -q --import-mode=importlib test_compartments.py
"""
import os
import sys
import types

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from geometry import compartments as C
from geometry import sdf
from geometry.domain import NOT_TISSUE, BlockField, make_domain
from parameter import (LobuleRecipe, Ordered, Recipe, Recipes, TissueArchitecture,
                       TissueGeometry, TubeRecipe, Vasculature)

SHAPE = (6, 64, 64)
UPV, ZR = 0.65, 2.0            # um per lateral voxel, planes 1.3 um apart
SEED = 7


def _domain(shape=SHAPE, z_half=12.0, budget=1.2e6):
    return make_domain(shape, UPV, ZR, z_half, shape[1], coarse_budget=budget)


def _tape(shape=SHAPE, n_struct=2, seed=1):
    rng = np.random.default_rng(seed)
    t = types.SimpleNamespace(**{k: rng.standard_normal(shape).astype(np.float32)
                                 for k in ("support3",) + C.DIR_KEYS})
    t.struct_noise = rng.standard_normal((n_struct,) + shape).astype(np.float32)
    return t


def _tg(cover=0.8):
    return TissueGeometry(COVER=cover, SUPPORT_SCALE=10, SUPPORT_SCALE_Z=8)


def _tube_recipe(**kw):
    """A circular tube (no wobble, no cross-section harmonics, no folds) unless the caller says
    otherwise."""
    base = dict(R_UM=4.0, ENDOTHELIUM_UM=1.5, IEL_UM=0.8, MEDIA_UM=3.0, ADVENT_UM=3.0,
                PERSIST_UM=5000.0, R_WOBBLE=0.0, OVAL=0.0, LUMEN_ROUGH=0.0, WALL_CV=0.0,
                IEL_WAVE=0.0)
    base.update(kw)
    return TubeRecipe(**base)


def _build(structs, cover=0.8, recipes=None, dom=None, tape=None, seed=SEED):
    dom = dom or _domain()
    tape = tape or _tape(dom.block.shape, n_struct=max(len(structs), 1))
    world = dict(ARCH=TissueArchitecture(Structures=structs), TG=_tg(cover),
                 RECIPES=recipes or Recipes(Tube=_tube_recipe()))
    comps, rep = C.build_compartments(seed, world, tape, dom)
    return comps, rep, dom


def _vol(rep, kind):
    return sum(r["vol_um3"] for r in rep["compartments"] if r["kind"] == kind)


def _max_steps(outputs):
    """The largest absolute change between consecutive outputs of a sweep, per step."""
    return np.array([float(np.abs(np.asarray(b, np.float64) - np.asarray(a, np.float64)).max())
                     for a, b in zip(outputs, outputs[1:])])


def test_block_field_periodic_linear_in_z_and_clamped():
    dom = _domain()
    g = dom.block
    nz, ny, nx = g.shape
    zc = g.origin[0] + np.arange(nz) * g.spacing[0]
    rng = np.random.default_rng(0)
    lat = rng.standard_normal((ny, nx)).astype(np.float32)
    vals = lat[None] + zc[:, None, None].astype(np.float32)        # linear in z
    bf = BlockField(vals, g)
    p = np.column_stack([rng.uniform(-30, 30, 50), rng.uniform(-30, 30, 50),
                         rng.uniform(zc[0], zc[-1], 50)])
    v0 = bf.at(p)
    # periodic on the block's own extent, laterally
    assert np.allclose(bf.at(p + [dom.px, 0.0, 0.0]), v0, atol=1e-4)
    assert np.allclose(bf.at(p - [0.0, 2.0 * dom.py, 0.0]), v0, atol=1e-4)
    # linear between planes: a z shift inside the block adds exactly the shift
    q = p.copy()
    q[:, 2] = np.clip(q[:, 2], zc[0], zc[-1] - 0.5)
    assert np.allclose(bf.at(q + [0, 0, 0.37]) - bf.at(q), 0.37, atol=1e-4)
    # clamped (extruded) outside
    hi = p.copy()
    hi[:, 2] = zc[-1] + 25.0
    top = p.copy()
    top[:, 2] = zc[-1]
    assert np.allclose(bf.at(hi), bf.at(top), atol=1e-5)


def test_periodic_smooth_is_seamless_across_the_wrap():
    w = np.random.default_rng(2).standard_normal(SHAPE).astype(np.float32)
    s = C.periodic_smooth(w, (1.0, 6.0, 6.0))
    # rolling the input rolls the output: no edge exists laterally
    assert np.allclose(C.periodic_smooth(np.roll(w, 17, 2), (1.0, 6.0, 6.0)),
                       np.roll(s, 17, 2), atol=1e-5)
    seam = np.abs(s[:, :, 0] - s[:, :, -1]).max()
    inner = np.abs(np.diff(s, axis=2)).max()
    assert seam <= inner + 1e-6
    assert abs(float(s.mean())) < 1e-5 and abs(float(s.std()) - 1.0) < 1e-4


def test_footprint_realises_cover_and_is_continuous_in_cover():
    dom = _domain()
    tape = _tape()
    gb, gc = dom.block, dom.coarse
    h = float(min(gc.spacing))
    for cover in (0.3, 0.75):
        foot, thr = C.footprint(tape, _tg(cover), gb, UPV, ZR)
        realised = float((foot.v < 0).mean())
        assert abs(realised - cover) <= 1.0 / foot.v.size + 1e-9
    vols = []
    for cover in (0.600, 0.601, 0.602):
        foot, _ = C.footprint(tape, _tg(cover), gb, UPV, ZR)
        vols.append(sdf.smooth_volume(foot.on(gc), gc.dv, h))
    for a, b in zip(vols, vols[1:]):
        assert b > a                                  # monotone
        assert abs(b - a) / a < 0.01                  # < 1% per 0.001
    # NO VOXEL STAIRCASE: a COVER step of 1e-5 is a quarter of one block voxel's share (1 / 24576),
    # so a thresholded mask would sit still for most steps and then jump a voxel (mask_sdf of the
    # thresholded field gives increments 0.55, 0, 0.55, 0, ..., 4.1, 0 um^3); the level set must
    # grow at every step, and move the boundary by a small fraction of a voxel
    vols, phis = [], []
    for cover in 0.6 + 1e-5 * np.arange(31):
        foot, _ = C.footprint(tape, _tg(cover), gb, UPV, ZR)
        vols.append(sdf.smooth_volume(foot.on(gc), gc.dv, h))
        phis.append(foot.v)
    assert (np.diff(vols) > 0.0).all()
    edge = np.abs(phis[0]) < 2.0 * UPV
    assert max(float(np.abs(b - a)[edge].max()) for a, b in zip(phis, phis[1:])) < 0.05 * UPV


def test_footprint_nulls_all_glass_and_no_glass():
    comps, rep, dom = _build([], cover=0.0)
    cm = C.priority_map(comps, dom.coarse)
    kinds = np.array([c.kind for c in comps])
    assert set(kinds[np.unique(cm)]) == {"glass"}
    comps, rep, dom = _build([], cover=1.0)
    cm = C.priority_map(comps, dom.coarse)
    assert "glass" not in set(kinds[np.unique(cm)]) and set(
        np.array([c.kind for c in comps])[np.unique(cm)]) == {"background"}


def test_director_at_similarity_and_frames():
    dom = _domain()
    arch = TissueArchitecture()
    Q = C.prior_director(_tape(), arch, dom.block, UPV, ZR)
    pts = C.grid_points(dom.coarse)[::97]
    ax = C.axis_of(Ordered(DIR_DEG=30.0, TILT_DEG=60.0))
    e0, S0 = C.director_at(Q, pts)
    assert np.allclose(np.linalg.norm(e0, axis=1), 1.0, atol=1e-5)
    assert (S0 >= 0).all() and (S0 <= 1).all()
    ang = {}
    for s in (0.0, 0.5, 1.0):
        e, S = C.director_at(Q, pts, axis=ax, similarity=s)
        assert e.shape == pts.shape and np.isfinite(e).all() and (S >= 0).all() and (S <= 1).all()
        assert (e @ ax >= -1e-6).all()                # sign-aligned to the axis
        ang[s] = np.arccos(np.clip(e @ ax, -1, 1))
    assert np.allclose(ang[1.0], 0.0, atol=1e-3)
    assert np.allclose(ang[0.5], 0.5 * ang[0.0], atol=1e-3)   # half way along the shortest arc
    e1, e2, e3 = C.frame_from_e1(e0)
    assert np.allclose(np.cross(e1, e2), e3, atol=1e-5)
    assert np.allclose(np.abs(np.cross(e3, e1) - e2), 0.0, atol=1e-5)
    # near z the reference falls back to x instead of collapsing
    f = C.frame_from_e1(np.array([[0.0, 0.01, 1.0]]))
    assert np.isfinite(np.stack(f)).all() and abs(float(f[2][0] @ f[0][0])) < 1e-6


def test_axis_of_is_point_order():
    assert np.allclose(C.axis_of(Ordered(DIR_DEG=0.0, TILT_DEG=90.0)), [1, 0, 0], atol=1e-12)
    assert np.allclose(C.axis_of(Ordered(DIR_DEG=90.0, TILT_DEG=90.0)), [0, 1, 0], atol=1e-12)
    assert np.allclose(C.axis_of(Vasculature(TILT_DEG=0.0)), [0, 0, 1], atol=1e-12)


def test_smoothing_is_continuous_across_kernel_radius_steps():
    """A Gaussian cut at an integer radius steps whenever sigma (a theta) crosses the next
    integer: at 3 sigma (legacy) the footprint boundary moved 0.545 um at that step against
    0.008-0.015 um for an ordinary one. Sweep every smoothing length across such a step -- the
    old 3-sigma ones ((k + 0.5) / 3) and the GAUSS_TAIL ones (k / 10) -- and ask for no outlier."""
    rng = np.random.default_rng(11)
    w = rng.standard_normal((6, 64, 64)).astype(np.float32)
    # lateral (exact in Fourier space) across 10.1667, z (cut at 10 sigma) across 1.5 planes
    lat = _max_steps([C.periodic_smooth(w, (0.0, s, s)) for s in 10.160 + 0.002 * np.arange(7)])
    ax = _max_steps([C.periodic_smooth(w, (s, 0.0, 0.0)) for s in 1.495 + 0.002 * np.arange(6)])
    x = rng.standard_normal((600, 3))
    one = _max_steps([C._smooth1d(x, s, "nearest") for s in 2.995 + 0.002 * np.arange(6)])
    rad = _max_steps([C._radius_factor(SEED, 0, TubeRecipe(R_CORR_UM=r, R_WOBBLE=0.3))[1]
                      for r in 10.160 + 0.002 * np.arange(7)])
    for steps in (lat, ax, one, rad):
        assert steps.max() <= 1.5 * np.median(steps) + 1e-12
    # the tube's tangent low-pass, whose sigma is its outer radius: across 28.1667 um
    nrm = rng.standard_normal((2, C.WALK_N, 3))
    polys = [C.tube_centreline(np.zeros(3), np.array([1.0, 0.0, 0.0]), nrm[0], nrm[1], 100.0, s,
                               60.0, 1e9)[0][:100] for s in 28.160 + 0.002 * np.arange(7)]
    steps = _max_steps(polys)
    assert steps.max() <= 1.5 * np.median(steps)


def _chart(poly, i0, px, py, reach):
    T, N, B = C.rmf(poly, i0=i0)
    seg = np.linalg.norm(np.diff(poly, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    return dict(poly=poly, s=s - s[i0], T=T, N=N, B=B, reach=reach, px=px, py=py)


def test_tube_chart_straight_and_arc():
    rng = np.random.default_rng(3)
    # straight centreline along z at (5, -3), across a 40 um period
    z = np.arange(-30.0, 30.01, 1.0)
    poly = np.column_stack([np.full_like(z, 5.0), np.full_like(z, -3.0), z])
    ch = _chart(poly, 30, 40.0, 40.0, 15.0)
    p = np.column_stack([rng.uniform(-20, 20, 400), rng.uniform(-20, 20, 400),
                         rng.uniform(-25, 25, 400)])
    c = C.tube_chart(p, ch, 40.0, 40.0)
    d = sdf.min_image(p - [5.0, -3.0, 0.0], px=40.0, py=40.0)
    rho = np.hypot(d[:, 0], d[:, 1])
    m = ~c["far"]
    # pi 15^2 / 40^2 = 44% of the period lies within the chart's reach
    assert m.sum() > 150 and np.array_equal(m, rho <= 15.0)
    assert np.allclose(c["rho"][m], rho[m], atol=1e-6)
    assert np.allclose(c["s"][m], p[m, 2], atol=1e-6)
    assert (c["rho"][~m] <= rho[~m] + 1e-9).all()             # far points: a lower bound
    # the chart round-trips: foot + rho e_r is the point, in its own periodic image
    back = c["foot"] + c["rho"][:, None] * c["e_r"]
    assert np.allclose(sdf.min_image(back - p, px=40.0, py=40.0)[m], 0.0, atol=1e-6)
    assert np.allclose((c["t"] * c["e_r"]).sum(1)[m], 0.0, atol=1e-9)
    # a circular arc of radius 30 in the z = 0 plane, sampled every 0.2 um
    Rc = 30.0
    a = np.arange(-1.0, 1.0, 0.2 / Rc)
    arc = np.column_stack([Rc * np.cos(a), Rc * np.sin(a), np.zeros_like(a)])
    i0 = int(np.argmin(np.abs(a)))
    ch = _chart(arc, i0, 1000.0, 1000.0, 12.0)
    phi = rng.uniform(-0.8, 0.8, 300)
    rr = Rc + rng.uniform(-8, 8, 300)
    zz = rng.uniform(-5, 5, 300)
    p = np.column_stack([rr * np.cos(phi), rr * np.sin(phi), zz])
    c = C.tube_chart(p, ch, 1000.0, 1000.0)
    # against the circle: rho to the chord sagitta (0.2^2 / 8 / 30 = 1.7e-4 um, scaled by the
    # lever arm), s to half a step on the outside of the bend, where the nearest polyline point
    # is a vertex
    assert np.allclose(c["rho"], np.hypot(rr - Rc, zz), atol=5e-4)
    assert np.allclose(c["s"], Rc * phi, atol=0.1 * (Rc + 8.0) / Rc + 1e-3)
    # against the polyline itself the chart is exact: the foot lies on it at arc length s
    fx = np.interp(c["s"], ch["s"], arc[:, 0])
    fy = np.interp(c["s"], ch["s"], arc[:, 1])
    assert np.allclose(np.column_stack([fx, fy]), c["foot"][:, :2], atol=1e-9)
    assert np.allclose(np.linalg.norm(p - c["foot"], axis=1), c["rho"], atol=1e-9)
    # rotation-minimising frames are orthonormal and turn smoothly
    T, N, B = ch["T"], ch["N"], ch["B"]
    assert np.allclose((T * N).sum(1), 0.0, atol=1e-9) and np.allclose(np.linalg.norm(N, axis=1), 1)
    assert ((N[1:] * N[:-1]).sum(1) > 0.999).all()


def test_persistent_walk_pure_and_fractional_end():
    nrm = np.random.default_rng(4).standard_normal((C.WALK_N, 3))
    a = C.persistent_walk([0, 0, 0], [1, 0, 0], nrm, 1.0, 50.0, 40.3)
    b = C.persistent_walk([0, 0, 0], [1, 0, 0], nrm, 1.0, 50.0, 40.3)
    assert np.array_equal(a, b)
    c = C.persistent_walk([0, 0, 0], [1, 0, 0], nrm, 1.0, 50.0, 40.31)
    assert np.linalg.norm(c[-1] - a[-1]) < 0.011                 # the end slides, never jumps
    assert abs(np.linalg.norm(np.diff(a, axis=0), axis=1).sum() - 40.3) < 1e-9
    z = C.persistent_walk([0, 0, 0], [0, 0, 1], nrm, 1.0, 50.0, 1e9, z_lim=10.0)
    assert abs(abs(z[-1, 2]) - 10.0) < 1e-9 and (np.abs(z[:, 2]) <= 10.0 + 1e-9).all()


def test_walk_persistence_is_persist_um():
    rng = np.random.default_rng(8)
    c = np.mean([(lambda t: t[[50, 100]] @ t[0])(
        C._raw_tangents([1, 0, 0], rng.standard_normal((120, 3)), 1.0, 100.0))
        for _ in range(300)], axis=0)
    assert np.allclose(c, np.exp(-np.array([0.5, 1.0])), atol=0.06)


def test_tube_and_bundle_phi_are_continuous_in_theta():
    dom = _domain()
    P = C.grid_points(dom.coarse)[::3]
    st = Vasculature(TILT_DEG=60.0, DIR_DEG=20.0)
    phis = [C.tube_compartments(SEED, 0, st, _tube_recipe(MEDIA_UM=m, PERSIST_UM=400.0), dom)[3]
            .phi(P) for m in (3.0, 3.01)]
    assert np.abs(phis[1] - phis[0]).max() < 0.05
    # and in every cross-section amplitude (the harmonics only scale frozen rows): the largest
    # change halves with the step, so there is no jump. It is large far out -- d = (rho - r) / q
    # scales with q there -- measured 0.045 / 0.11 / 0.46 um for a step of 0.005 in OVAL /
    # LUMEN_ROUGH / WALL_CV
    base = dict(OVAL=0.2, LUMEN_ROUGH=0.08, WALL_CV=0.2, IEL_WAVE=0.8, IEL_WAVE_UM=5.0,
                PERSIST_UM=400.0)
    ref = C.tube_compartments(SEED, 0, st, _tube_recipe(**base), dom)[3].phi(P)
    for k in ("OVAL", "LUMEN_ROUGH", "WALL_CV", "IEL_WAVE", "IEL_WAVE_UM"):
        ch = [float(np.abs(C.tube_compartments(SEED, 0, st, _tube_recipe(
            **dict(base, **{k: base[k] + dv})), dom)[3].phi(P) - ref).max()) for dv in (0.004, 0.002)]
        assert 1.6 < ch[0] / max(ch[1], 1e-12) < 2.4, (k, ch)
    tape = _tape()
    foot, _ = C.footprint(tape, _tg(), dom.block, UPV, ZR)
    Q = C.prior_director(tape, TissueArchitecture(), dom.block, UPV, ZR)
    out = []
    for frac in (0.400, 0.401):
        (b,) = C.bundle_compartments(SEED, 0, Ordered(FRAC=frac, SIZE_UM=6.0), Recipes().Bundle,
                                     foot, Q, dom, noise=tape.struct_noise[0])
        out.append((b.chart["k"], b.phi(P)))
    assert out[0][0] == out[1][0] and np.abs(out[1][1] - out[0][1]).max() < 0.05


def test_tube_layers_have_their_declared_thicknesses():
    tr = _tube_recipe()
    comps, rep, dom = _build([Vasculature(TILT_DEG=0.0)], cover=1.0,
                             recipes=Recipes(Tube=tr))
    gc = dom.coarse
    h = float(gc.spacing[1])
    cm = C.priority_map(comps, gc).ravel()
    P = C.grid_points(gc)
    lumen = next(c for c in comps if c.kind == "lumen")
    ch = lumen.chart
    assert ch["clamp"] == 1.0
    c = C.tube_chart(P, ch, dom.px, dom.py)
    declared = dict(endothelium=1.5, iel=0.8, media=3.0, adventitia=3.0)
    for comp in comps:
        if comp.kind not in declared:
            continue
        rho = c["rho"][cm == comp.cid]
        assert abs(comp.thickness_um - declared[comp.kind]) < 1e-12
        assert abs((rho.max() - rho.min()) - declared[comp.kind]) <= h
        assert abs(rho.min() - (4.0 + comp.chart["depth_in"])) <= h
    assert c["rho"][cm == lumen.cid].max() <= 4.0 + 1e-6
    # the chart's s and foot agree with the polyline itself
    near = (~c["far"]) & (c["rho"] < 10.0)
    zs = np.interp(c["s"][near], ch["s"], ch["poly"][:, 2])
    assert np.allclose(zs, c["foot"][near, 2], atol=1e-6)
    # frames follow the recipes: media is circumferential, endothelium axial
    media = next(x for x in comps if x.kind == "media")
    q = P[cm == media.cid][:50]
    e1, e2, e3, S = media.frame(q)
    cq = C.tube_chart(q, ch, dom.px, dom.py)
    assert np.allclose(np.abs((e1 * cq["e_c"]).sum(1)), 1.0, atol=1e-5) and (S == 1).all()
    endo = next(x for x in comps if x.kind == "endothelium")
    e1 = endo.frame(q)[0]
    assert np.allclose(np.abs((e1 * cq["t"]).sum(1)), 1.0, atol=1e-5)


def test_tube_cross_section_is_an_oval_that_turns_along_the_vessel():
    """r(s, theta) with every cross-section amplitude 0 is the circular tube's radius to the last
    bit, and q is exactly 1. With OVAL 0.3 the lumen is an oval -- the median aspect (max / min r
    over 64 angles, 400 arc lengths) near exp(2 x 1.177 x 0.3) = 2.03, the Rayleigh median --
    whose long axis turns along the walk; r is 2 pi periodic in theta."""
    dom = _domain()
    st = Vasculature(TILT_DEG=0.0)
    circ = C.tube_compartments(SEED, 0, st, _tube_recipe(), dom)[0].chart
    s = np.linspace(-20.0, 20.0, 50)
    th = np.linspace(-np.pi, np.pi, 50)
    assert np.array_equal(C.tube_radius(circ, s, th),
                          circ["r_scale"] * np.interp(s, circ["s_grid"], circ["r_fac"]))
    assert np.array_equal(C.wall_scale(circ, s, th), np.ones(len(s)))
    ov = C.tube_compartments(SEED, 0, st, _tube_recipe(OVAL=0.3, R_CORR_UM=20.0), dom)[0].chart
    S = np.linspace(-2000.0, 2000.0, 400)
    T = np.linspace(-np.pi, np.pi, 64, endpoint=False)
    R = C.tube_radius(ov, np.repeat(S, 64), np.tile(T, len(S))).reshape(len(S), 64)
    asp = R.max(1) / R.min(1)
    assert 1.8 < np.median(asp) < 2.3, np.median(asp)
    axis = 2.0 * T[np.argmax(R, 1)]                          # the long axis, doubled (headless)
    assert np.hypot(np.cos(axis).mean(), np.sin(axis).mean()) < 0.3
    assert np.allclose(C.tube_radius(ov, S, np.full(len(S), -np.pi)),
                       C.tube_radius(ov, S, np.full(len(S), np.pi)))


def test_wall_scale_thickens_every_layer_round_the_vessel():
    """Along rays out of a straight tube at 32 angles, the lumen ends at r(s, theta) and the media
    is its thickness x q(s, theta) thick (to the ray's 0.01 um step; the thickness is MEDIA_UM x
    the clamp, which binds on this 42 um period): the whole chain -- chart angle, harmonics,
    depth, shell -- puts the oval and the uneven wall where the tables say."""
    dom = _domain()
    tr = _tube_recipe(OVAL=0.2, LUMEN_ROUGH=0.08, WALL_CV=0.3)          # no folds: IEL_WAVE 0
    comps = C.tube_compartments(SEED, 0, Vasculature(TILT_DEG=0.0), tr, dom)
    ch = comps[0].chart
    lumen = next(c for c in comps if c.kind == "lumen")
    media = next(c for c in comps if c.kind == "media")
    i0 = ch["i0"]
    foot, N, B = ch["poly"][i0], ch["N"][i0], ch["B"][i0]
    rho = np.arange(0.005, 25.0, 0.01)
    q_all, t_all = [], []
    for th in np.linspace(-np.pi, np.pi, 32, endpoint=False):
        pts = foot + rho[:, None] * (np.cos(th) * N + np.sin(th) * B)[None]
        r = float(C.tube_radius(ch, np.array([0.0]), np.array([th]))[0])
        q = float(C.wall_scale(ch, np.array([0.0]), np.array([th]))[0])
        inside = np.asarray(lumen.phi(pts)) < 0
        assert abs(rho[inside].max() - r) < 0.02, (th, rho[inside].max(), r)
        band = np.asarray(media.phi(pts)) < 0
        t_all.append(band.sum() * 0.01)
        q_all.append(q)
    t_all, q_all = np.array(t_all), np.array(q_all)
    t = float(media.thickness_um)
    assert np.abs(t_all - t * q_all).max() < 0.03, np.abs(t_all - t * q_all).max()
    assert q_all.max() / q_all.min() > 1.3


def test_folds_corrugate_the_lining_and_fade_through_the_wall():
    """IEL_WAVE folds the luminal surface into ridges: along rays at 360 angles the lumen's edge
    swings by about 2 x 1.2 x IEL_WAVE rms round its fold-free oval, with a dominant harmonic
    near k* = 2 pi R_UM / IEL_WAVE_UM, while the media's OUTER face (past D, twice the depth of the
    IEL's outer face) does not fold at all; d stays monotone along every ray."""
    dom = _domain((6, 160, 160))
    st = Vasculature(TILT_DEG=0.0)
    kw = dict(R_UM=8.0, OVAL=0.1, IEL_WAVE_UM=5.0, MEDIA_UM=6.0)
    flat = C.tube_compartments(SEED, 0, st, _tube_recipe(**kw), dom)
    fold = C.tube_compartments(SEED, 0, st, _tube_recipe(IEL_WAVE=1.0, **kw), dom)
    ch = fold[0].chart
    assert ch["clamp"] == 1.0
    i0 = ch["i0"]
    foot, N, B = ch["poly"][i0], ch["N"][i0], ch["B"][i0]
    rho = np.arange(0.005, ch["reach"] - 1.0, 0.01)                # beyond the reach rho is pinned
    ths = np.linspace(-np.pi, np.pi, 360, endpoint=False)
    edge, outer = {}, {}
    for name, comps in (("flat", flat), ("fold", fold)):
        lum = next(c for c in comps if c.kind == "lumen")
        med = next(c for c in comps if c.kind == "media")
        e, o = [], []
        for th in ths:
            pts = foot + rho[:, None] * (np.cos(th) * N + np.sin(th) * B)[None]
            d = np.asarray(lum.phi(pts), np.float64)
            assert np.all(np.diff(d) > 0.0)                   # monotone: no fold overhangs
            e.append(rho[d < 0].max())
            o.append(rho[np.asarray(med.phi(pts)) < 0].max())
        edge[name], outer[name] = np.array(e), np.array(o)
    dev = edge["fold"] - edge["flat"]
    assert 0.6 < dev.std() < 1.6, dev.std()
    spec = np.abs(np.fft.rfft(dev))
    k_peak = int(np.argmax(spec[1:]) + 1)
    assert 5 <= k_peak <= 18, k_peak                           # k* = 2 pi 8 / 5 = 10
    assert np.abs(outer["fold"] - outer["flat"]).max() < 0.011


def test_small_lumen_stays_open_and_folds_ignore_the_wall_thickness():
    """Review 2026-12-02. (1) The folds are clipped to 0.9 r as well as 0.45 D q, so a capillary-sized
    lumen (R_UM 1.5) is open round its axis on every ray (unclipped, up to 4% of its angles were
    shut there). (2) The folds fade in DEPTH, so the lining's outer face folds by the same amount
    on the thick and the thin side of a WALL_CV 0.5 wall (faded in um of radius, the thick side
    kept 0.27 of 0.87 um rms)."""
    dom = _domain((6, 128, 128))
    st = Vasculature(TILT_DEG=0.0)
    tiny = C.tube_compartments(SEED, 0, st, _tube_recipe(R_UM=1.5, IEL_WAVE=0.8), dom)[0].chart
    S = np.repeat(np.linspace(-60.0, 60.0, 41), 360)
    T = np.tile(np.linspace(-np.pi, np.pi, 360, endpoint=False), 41)
    assert (C.tube_depth(tiny, S, T, np.full(len(S), 1e-3)) < 0.0).all()
    kw = dict(R_UM=10.0, WALL_CV=0.5, MEDIA_UM=6.0)
    pair = [C.tube_compartments(SEED, 0, st, _tube_recipe(IEL_WAVE=w, **kw), dom)
            for w in (0.0, 1.5)]
    ch = pair[1][0].chart
    i0 = ch["i0"]
    foot, N, B = ch["poly"][i0], ch["N"][i0], ch["B"][i0]
    rho = np.arange(0.005, ch["reach"] - 1.0, 0.005)
    ths = np.linspace(-np.pi, np.pi, 360, endpoint=False)
    face = np.zeros((2, len(ths)))
    for k, comps in enumerate(pair):
        endo = next(c for c in comps if c.kind == "endothelium")
        for j, th in enumerate(ths):
            pts = foot + rho[:, None] * (np.cos(th) * N + np.sin(th) * B)[None]
            face[k, j] = rho[np.asarray(endo.phi(pts)) < 0].max()
    q = C.wall_scale(ch, np.zeros(len(ths)), ths)
    dev = face[1] - face[0]
    thick, thin = dev[q > 1.25], dev[np.abs(q - 1.0) < 0.15]
    assert len(thick) > 20 and len(thin) > 20
    ratio = np.sqrt((thick ** 2).mean() / (thin ** 2).mean())
    assert 0.6 < ratio < 1.6, ratio


def test_radial_field_is_the_folded_walls_normal():
    """radial_field gives the outward normal of the depth levels, folds included: within the wall
    it agrees with the world gradient of the lumen's phi (central differences, 0.05 um) to within
    a few degrees, where the centreline's radial e_r is tens of degrees off on the fold flanks."""
    dom = _domain((6, 128, 128))
    comps = C.order_compartments(C.tube_compartments(
        SEED, 0, Vasculature(TILT_DEG=0.0), _tube_recipe(IEL_WAVE=1.5, OVAL=0.2), dom))
    g = dom.block
    lum = next(c for c in comps if c.kind == "lumen")
    P = C.grid_points(g)
    d = np.asarray(lum.phi(P), np.float64)
    sel = np.flatnonzero((d > 0.3) & (d < 2.0))[::7]
    nf = C.radial_field(comps, g)[sel][:, ::-1]                # back to (x, y, z)
    q = P[sel]
    grad = np.stack([(np.asarray(lum.phi(q + e), np.float64) - np.asarray(lum.phi(q - e),
                                                                          np.float64)) / 0.1
                     for e in 0.05 * np.eye(3)], 1)
    grad /= np.linalg.norm(grad, axis=1, keepdims=True)
    cos = (nf * grad).sum(1)
    assert np.median(cos) > 0.999 and np.percentile(cos, 5) > 0.98, np.percentile(cos, [5, 50])
    er = C.tube_chart(q, lum.chart, dom.px, dom.py)["e_r"]
    assert np.percentile((er * grad).sum(1), 5) < 0.9           # e_r alone would be off


def test_tube_clamp_keeps_a_tight_walk_from_folding():
    tr = _tube_recipe(PERSIST_UM=10.0, MEDIA_UM=8.0, ADVENT_UM=6.0)
    dom = _domain()
    comps = C.tube_compartments(SEED, 0, Vasculature(TILT_DEG=90.0), tr, dom)
    ch = comps[0].chart
    assert ch["clamp"] < 1.0
    assert ch["r_out"] <= C.CLAMP_FRAC * min(ch["rc_min"], 0.5 * dom.px) + 1e-9
    # every layer scaled by the same factor
    t = {c.kind: c.thickness_um for c in comps if c.thickness_um}
    assert abs(t["media"] / t["adventitia"] - 8.0 / 6.0) < 1e-9


def test_tube_clamp_is_continuous_in_theta():
    """On a 160 px period the clamp binds (half the period, 26 um, is under the default outer
    radius). The walk then ends at max_len = 26.000 um per side, on a grid point of r(s) to within
    rounding; a max over the grid points near the walk flipped as that point went in and out, and
    r(0) chattered by 0.013 um per MEDIA_UM step of 0.001 against 0.0004 um ordinarily."""
    dom = make_domain((24, 160, 160), 0.325, 4.0, 20.0, 160)
    st = Vasculature(TILT_DEG=20.0, DIR_DEG=10.0)
    r0, clamp = [], []
    for m in 8.0 + 0.001 * np.arange(30):
        tr = TubeRecipe(MEDIA_UM=float(m), R_WOBBLE=0.3)
        ch = C.tube_compartments(4, 0, st, tr, dom)[0].chart
        r0.append(C.tube_radius(ch, np.array([0.0]), np.array([0.0])))
        clamp.append(ch["clamp"])
    assert max(clamp) < 1.0
    steps = _max_steps(r0)
    assert steps.max() <= 1.5 * np.median(steps)


def test_memo_sees_an_in_place_edit():
    """The one-slot memos key on the points array's identity; an edit of the array in place must
    still give a fresh phi, whichever row it touches (a sampled fingerprint missed most rows)."""
    comps, rep, dom = _build([Vasculature(TILT_DEG=0.0)], cover=1.0)
    lum = next(c for c in comps if c.kind == "lumen")
    pts = C.grid_points(dom.coarse)[:1000].copy()
    for row in (5, 6, 7, 500):
        before = lum.phi(pts)[row]                          # the memo now holds this array
        assert before > 0.0
        pts[row] = lum.chart["poly"][lum.chart["i0"]]         # onto the centreline, in place
        assert lum.phi(pts)[row] == pytest.approx(-4.0, abs=1e-4)
        assert C.priority_at(comps, pts)[0][row] == lum.cid
    fresh = pts.copy()
    assert np.array_equal(lum.phi(pts), lum.phi(fresh))
    # the priority map's own frozen chunks cannot be edited, and still agree with a plain copy
    sl, chunk = next(C._chunks(dom.coarse))
    assert not chunk.flags.writeable
    assert np.array_equal(C.priority_at(comps, chunk)[0], C.priority_at(comps, chunk.copy())[0])


def test_priority_map_one_compartment_per_voxel_and_lumens_are_not_tissue():
    structs = [Ordered(FRAC=0.4, SIZE_UM=6.0, ROUGH=0.25), Vasculature(TILT_DEG=0.0)]
    comps, rep, dom = _build(structs)
    gc = dom.coarse
    cm = C.priority_map(comps, gc)
    assert cm.shape == tuple(gc.shape) and cm.dtype == np.int16
    assert cm.min() >= 0 and cm.max() < len(comps)
    # brute force on a sample: the first compartment with phi < 0 (the background catches the rest)
    P = C.grid_points(gc)
    idx = np.random.default_rng(5).choice(len(P), 3000, replace=False)
    PHI = np.stack([c.phi(P[idx]) for c in comps])
    first = np.where((PHI < 0).any(0), np.argmax(PHI < 0, 0), len(comps) - 1)
    assert np.array_equal(cm.ravel()[idx], first)
    kinds = [c.kind for c in comps]
    assert kinds == sorted(kinds, key=C.KIND_ORDER.index)
    sup = C.support_mask(cm, comps)
    for c in comps:
        if c.kind in NOT_TISSUE:
            assert not sup[cm == c.cid].any()
        else:
            assert sup[cm == c.cid].all()
    # priority_at agrees with the map, and the owner's realised phi is negative inside
    cid, pr = C.priority_at(comps, P[idx])
    assert np.array_equal(cid, cm.ravel()[idx])
    assert (pr[(PHI < 0).any(0)] < 0).all()
    ctx = C.context_volume(cm, comps)
    assert ctx.dtype == np.int8
    want = {"bundle": 1, "lumen": 2, "media": 2, "background": 0, "glass": 0}
    for c in comps:
        if c.kind in want and (cm == c.cid).any():
            assert (ctx[cm == c.cid] == want[c.kind]).all()
    # the realised sizes cover the domain once (partial volumes shared at boundaries)
    total = sum(r["vol_um3"] for r in rep["compartments"])
    assert abs(total / (gc.dv * cm.size) - 1.0) < 0.05


def test_bundle_holds_frac_of_the_footprint():
    """FRAC is a share of the footprint within the bundle's own slab, |z| <= block half +
    SIZE_UM (compartments.structure_grid), measured on that grid by the realised map."""
    for frac in (0.15, 0.4):
        comps, rep, dom = _build([Ordered(FRAC=frac, SIZE_UM=6.0, ROUGH=0.25)])
        b = next(c for c in comps if c.kind == "bundle")
        sg = C.structure_grid(dom, b.chart["measure_z_half_um"])
        vol, _ = C.realised_volumes(comps, sg)
        F = b.chart["footprint_um3"]
        assert abs(vol[b.cid] - frac * F) / (frac * F) < 0.02


def test_bundle_does_not_depend_on_the_solve_slab():
    """The solve slab grows with the biggest cell (a theta); the bundle must not grow with it."""
    out = []
    for z_half in (12.0, 30.0):
        dom = _domain(z_half=z_half)
        comps, rep, _ = _build([Ordered(FRAC=0.4, SIZE_UM=6.0, ROUGH=0.25)], dom=dom)
        b = next(c for c in comps if c.kind == "bundle")
        P = C.grid_points(dom.block)
        out.append((b.chart["k"], b.chart["R"], np.asarray(b.phi(P))))
    assert out[0][0] == out[1][0] and out[0][1] == out[1][1]
    assert np.array_equal(out[0][2], out[1][2])


def test_bundle_centres_are_keyed_per_instance():
    dom = _domain()
    tape = _tape()
    st = Ordered(FRAC=0.4, SIZE_UM=6.0)
    a = C.bundle_centres(SEED, 0, st, 5, dom)
    b = C.bundle_centres(SEED, 0, st, 9, dom)
    assert np.array_equal(a, b[:5])
    ks, cs = [], []
    foot, _ = C.footprint(tape, _tg(), dom.block, UPV, ZR)
    Q = C.prior_director(tape, TissueArchitecture(), dom.block, UPV, ZR)
    for frac in (0.3, 0.4):
        # 12 um instances: k = FRAC |F| / V_inst stays under N_MAX in the 128 um structure slab
        (comp,) = C.bundle_compartments(SEED, 0, Ordered(FRAC=frac, SIZE_UM=12.0), Recipes().Bundle,
                                        foot, Q, dom, noise=tape.struct_noise[0])
        ks.append(comp.chart["k"])
        cs.append(comp.chart["centres"])
    assert ks[0] < ks[1]
    assert np.array_equal(cs[0], cs[1][:ks[0]])
    # a second bundle structure draws its own centres
    assert not np.allclose(C.bundle_centres(SEED, 1, st, 5, dom), a)


@pytest.mark.parametrize("dir_deg, tilt_deg", [(0.0, 90.0), (35.0, 60.0)])
def test_bundle_phi_is_a_conservative_distance(dir_deg, tilt_deg):
    comps, rep, dom = _build([Ordered(FRAC=0.4, SIZE_UM=6.0, ROUGH=0.4, ASPECT=3.0,
                                      DIR_DEG=dir_deg, TILT_DEG=tilt_deg)])
    b = next(c for c in comps if c.kind == "bundle")
    P = C.grid_points(dom.coarse)[::7]
    rng = np.random.default_rng(6)
    d = rng.standard_normal(P.shape)
    d = 0.3 * d / np.linalg.norm(d, axis=1, keepdims=True)
    slope = np.abs(b.phi(P + d) - b.phi(P)) / 0.3
    assert slope.max() <= 1.0 + 1e-3
    # straddling every centre's wrap lines x = c_x + px / 2 and y = c_y + py / 2, where the
    # Euclidean minimum image switched images under an oblique metric
    for c in b.chart["centres"]:
        t = np.linspace(-dom.py / 2, dom.py / 2, 200, endpoint=False)
        z = rng.uniform(-dom.z_half, dom.z_half, 200)
        for e, line in (([1e-4, 0, 0], np.column_stack([np.full(200, c[0] + dom.px / 2), t, z])),
                        ([0, 1e-4, 0], np.column_stack([t, np.full(200, c[1] + dom.py / 2), z]))):
            assert np.abs(b.phi(line + e) - b.phi(line - e)).max() <= 2e-4 + 1e-5


def test_metric_image_is_the_metric_nearest_image():
    """The image of a displacement nearest under an ellipsoid metric, against a brute force over
    25 x 25 lateral images, for oblique and tilted axes up to ASPECT 8 on non-square periods --
    and the axis-aligned (diagonal) case takes the Euclidean minimum image, which is exact there."""
    rng = np.random.default_rng(12)
    n = np.arange(-12, 13)
    NX, NY = np.meshgrid(n, n)
    for trial in range(40):
        axis = rng.standard_normal(3) if trial % 4 else np.eye(3)[trial % 3]
        A = C.ellipsoid_metric(axis, rng.uniform(1.0, 8.0))
        px, py = rng.uniform(20.0, 120.0, 2)
        img = C._MetricImage(A, px, py)
        assert img.trivial == (trial % 4 == 0)
        d = np.column_stack([rng.uniform(-2 * px, 2 * px, 500), rng.uniform(-2 * py, 2 * py, 500),
                             rng.uniform(-40, 40, 500)])
        dm, cost = img(d)
        assert np.allclose(cost, ((dm @ A) * dm).sum(1), rtol=1e-12)
        lat = (dm - d)[:, :2] / [px, py]                       # a whole number of periods
        assert np.allclose(lat, np.round(lat), atol=1e-9) and np.allclose(dm[:, 2], d[:, 2])
        brute = np.full(len(d), np.inf)
        for sx, sy in zip(NX.ravel() * px, NY.ravel() * py):
            q = d + [sx, sy, 0.0]
            brute = np.minimum(brute, ((q @ A) * q).sum(1))
        assert np.allclose(cost, brute, rtol=1e-10, atol=1e-9)


def test_lobules_are_volume_exact_with_exact_septa():
    dom = make_domain((6, 128, 128), UPV, ZR, 30.0, 128, coarse_budget=2.5e5)
    lob = LobuleRecipe(HOST="tissue", LOBULE_UM=50.0, SEPTUM_UM=2.0, LOBULE_CV=0.2)
    comps = rep = None
    for seed in range(20):
        comps, rep, _ = _build([], cover=1.0, recipes=Recipes(Lobule=lob), dom=dom, seed=seed)
        if sum(c.kind == "lobule" for c in comps) >= 3:
            break
    lobs = [c for c in comps if c.kind == "lobule"]
    sept = next(c for c in comps if c.kind == "septum")
    assert len(lobs) >= 3 and sept.recipe is None and sept.thickness_um == 2.0
    solve = rep["lobules"]
    tol = np.maximum(2e-3 * solve["target"], 2.0 * solve["dv"])
    assert solve["converged"] and (np.abs(solve["vol"] - solve["target"]) <= tol).all()
    # the born volumes are scaled DOWN to the host when they over-fill it, never up: COVER 1, so
    # the host is the whole lobule grid
    host = solve["host_um3"]
    assert host == pytest.approx(solve["dv"] * np.prod(solve["grid"]), rel=1e-12)
    assert solve["kappa"] == pytest.approx(min(1.0, host / solve["v0"].sum()), rel=1e-12)
    assert solve["target"].sum() == pytest.approx(min(solve["v0"].sum(), host), rel=1e-9)
    # the septum is exactly SEPTUM_UM thick across an interface plane: walk along the normal
    # through the midpoint of each pair of neighbouring seeds' interface
    ch = sept.chart
    s, w = ch["seeds"], ch["weights"]
    widths = []
    for i in range(len(s)):
        for j in range(i + 1, len(s)):
            dij = sdf.min_image(s[j] - s[i], px=dom.px, py=dom.py)
            n = dij / np.linalg.norm(dij)
            # m_i - m_j = 2 x.(s_j - s_i) + |s_i|^2 - |s_j|^2 - w_i + w_j = 0 along the seed line
            tz = 0.5 + (w[i] - w[j]) / (2.0 * float(dij @ dij))
            x0 = s[i] + tz * dij
            t = np.arange(-3.0, 3.0, 0.005)
            line = x0 + t[:, None] * n
            o, _ = C.priority_at(comps, line)
            if np.abs(line[:, 2]).max() > dom.z_half - 3.0:
                continue
            inside = o == sept.cid
            if inside.any() and inside[0] == inside[-1] == False:     # noqa: E712
                widths.append(np.ptp(t[inside]) + 0.005)
    assert widths and np.median(widths) == pytest.approx(2.0, abs=0.02)
    # interiors inherit the host (background) frame
    p = C.grid_points(dom.coarse)[::501]
    assert np.allclose(lobs[0].frame(p)[0], next(c for c in comps
                                                 if c.kind == "background").frame(p)[0])


def test_first_lobule_is_born_small():
    """At the 0 <-> 1 birth the newborn's weight is ~0, so it must claim ~0 of its host: before
    the targets were scaled only downwards, a candidate of birth weight 1.6e-25 took the whole
    host (79% of the voxels became 'ordered' with a lattice recipe) and the report said no
    lobules. The threshold is where the first candidate inside the host's fades passes the rank
    ramp: u = q = V_bin / V_lobule."""
    dom = _domain()
    tape = _tape()
    foot, _ = C.footprint(tape, _tg(0.8), dom.block, UPV, ZR)
    cand = C.lobule_pool(SEED, dom)
    fade = (C._smoothstep(-foot.at(cand["xyz"]).astype(np.float64) / C.LOB_EDGE_UM)
            * C._smoothstep((dom.z_half - np.abs(cand["xyz"][:, 2])) / C.LOB_EDGE_UM))
    u = cand["u"][fade > 0.0].min()
    L = (6.0 / np.pi * cand["v_bin"] / u) ** (1.0 / 3.0)
    out = {}
    for tag, lob_um in (("born", L * (1.0 - 1e-9)), ("not", L * (1.0 + 1e-9))):
        lob = LobuleRecipe(HOST="tissue", LOBULE_UM=float(lob_um), SEPTUM_UM=2.0)
        comps, rep, _ = _build([], cover=0.8, recipes=Recipes(Lobule=lob), dom=dom, tape=tape)
        cm = C.priority_map(comps, dom.coarse)
        out[tag] = (comps, rep, C.context_volume(cm, comps))
    comps, rep, ctx = out["born"]
    assert [c.kind for c in comps] == ["glass", "lobule", "background"]
    assert rep["lobules"] is not None and rep["lobules"]["n"] == 1      # the lone lobule reports
    dv = dom.coarse.dv
    assert _vol(rep, "lobule") < dv and (ctx == 1).sum() == 0
    assert abs(_vol(rep, "background") - _vol(out["not"][1], "background")) < dv
    assert [c.kind for c in out["not"][0]] == ["glass", "background"]


def test_oblique_lobules_meet_only_through_a_septum():
    """Lobules in a bundle host share its oblique metric (ASPECT 4, DIR 45). Wherever two of them
    own neighbouring samples, a septum (or the host they leave) must lie between: with the
    Euclidean minimum image the power cells met on the wrap lines with nothing between (24 direct
    contacts here; 0 at ASPECT 1 or DIR 0)."""
    dom = make_domain((6, 128, 128), UPV, ZR, 20.0, 128, coarse_budget=2.5e5)
    st = Ordered(FRAC=0.95, SIZE_UM=40.0, N_MAX=4, ASPECT=4.0, DIR_DEG=45.0, TILT_DEG=90.0,
                 ROUGH=0.0)
    lob = LobuleRecipe(HOST="bundle", LOBULE_UM=50.0, SEPTUM_UM=2.0)
    comps, rep, _ = _build([st], cover=1.0, recipes=Recipes(Lobule=lob), dom=dom, seed=3)
    lob_ids = {c.cid for c in comps if c.kind == "lobule"}
    assert len(lob_ids) >= 3 and rep["lobules"]["converged"]
    xs = np.arange(-dom.px / 2, dom.px / 2, 0.05)
    lines = [np.column_stack([xs, np.full_like(xs, y), np.full_like(xs, z)])
             for y in np.linspace(-dom.py / 2, dom.py / 2, 25, endpoint=False) for z in (-4.0, 4.0)]
    P = np.concatenate(lines)
    o = C.priority_at(comps, P)[0].reshape(len(lines), -1)
    a, b = o[:, :-1], o[:, 1:]
    hit = np.isin(a, list(lob_ids)) & np.isin(b, list(lob_ids)) & (a != b)
    seen = 0
    for li, k in zip(*np.nonzero(hit)):
        # refine between the two samples: something other than the two lobules must be there
        p0, p1 = lines[li][k], lines[li][k + 1]
        fine = p0 + np.linspace(0.0, 1.0, 101)[:, None] * (p1 - p0)
        f = C.priority_at(comps, fine)[0]
        assert not np.isin(f, [a[li, k], b[li, k]]).all()
        seen += 1
    assert seen <= 2               # a septum narrower than a sample is rare, not the rule


def test_matrix_bias_is_zero_by_default():
    comps, rep, dom = _build([Vasculature(TILT_DEG=0.0)])
    m = C.matrix_bias(comps, dom.coarse, {c.cid: 5.0 for c in comps})
    assert m.shape == tuple(dom.coarse.shape) and not m.any()


def test_matrix_bias_decays_with_distance_from_the_wall():
    """m = -MATRIX_BIAS w exp(-d / MATRIX_BIAS_UM), d the distance from the tube's outer wall.
    Read through the layers' phi, d stopped at the chart's reach (~4 um past the wall) and m sat
    at -0.449 from 8 um to 40 um away, where it should have decayed to 0.137 and 0.003."""
    dom = _domain((6, 128, 128))
    bgr = Recipe(ORIENT="director", PACK=0.75, MATRIX_BIAS=1.0,
                 MATRIX_BIAS_UM=5.0)
    comps, rep, _ = _build([Vasculature(TILT_DEG=0.0)], cover=1.0,
                           recipes=Recipes(Background=bgr, Tube=_tube_recipe()), dom=dom)
    g = dom.coarse
    cm = C.priority_map(comps, g)
    m = C.matrix_bias(comps, g, {c.cid: 1.0 for c in comps}, cid_map=cm).ravel()
    lum = next(c for c in comps if c.kind == "lumen")
    ch = lum.chart
    bg = np.flatnonzero(cm.ravel() == next(c.cid for c in comps if c.kind == "background"))
    sel = bg[np.random.default_rng(13).choice(len(bg), 3000, replace=False)]
    P = C.grid_points(g, sel)
    # the true distance to the centreline polyline, brute force over its segments
    V = ch["poly"]
    a, v = V[:-1], np.diff(V, axis=0)
    d = sdf.min_image(P[:, None, :] - a[None], px=dom.px, py=dom.py)
    u = np.clip((d * v).sum(-1) / (v * v).sum(-1), 0.0, 1.0)
    rho = np.linalg.norm(d - u[..., None] * v, axis=-1).min(1)
    dist = rho - ch["r_out"]                                  # R_WOBBLE 0: r(s) is R_UM
    want = -np.exp(-dist / 5.0)
    far = dist > 6.0
    assert far.sum() > 1000 and dist.max() > 25.0
    assert np.abs(m[sel] - want).max() < 1e-3
    assert np.abs(m[sel][dist > 25.0]).max() < 0.01
