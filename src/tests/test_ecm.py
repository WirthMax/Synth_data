"""The extracellular matrix's materials (geometry/matrix.py, second half): the basement membrane
laid from the partition's costs, the collagen fibres, the elastic lamina laid on the lining's
abluminal faces, and the prior's draw.

Run from src/tests/ with synmac:
    /mnt/Vol_b/miniconda3/envs/synmac/bin/python -m pytest -q --import-mode=importlib test_ecm.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config as cfg
from geometry import compartments as C
from geometry import dropin, kernels, matrix
from geometry.domain import Compartment

SP = (1.3, 0.325, 0.325)        # um per voxel (z, y, x), the render block's


def _axes(shape, sp=SP):
    return np.meshgrid(*[(np.arange(n) - (n - 1) / 2.0) * s for n, s in zip(shape, sp)],
                       indexing="ij")


def _one_cell(c, R, shape):
    """One cell of cost c (um^2, any quadratic form) and weight R^2: its surface is c = R^2. The
    block is OPEN: these costs are not periodic, and wrapped, the far edges' costs would meet in
    a false steep gradient there."""
    c0 = c.reshape(-1, 1).astype(np.float32)
    nb = np.zeros((c0.shape[0], 1), np.int32)
    return matrix.basement_sheet(c0, nb, np.array([R * R]), np.array([0.0]), np.array([1.0]),
                                 shape, SP, periodic=(False, False, False))


def test_sheet_holds_its_area_and_draws_no_contour_lines():
    """A sphere's membrane integrates to BM_UM x 4 pi R^2, wherever it sits between the planes
    (measured 0.3-2.4% over for R 3-8 um), and its projected column follows the exact secant law
    at every pixel (the 0.2 um slab: max 7.1%, SD 1.6-3.2%; the thin-sheet limit it replaced on
    2026-12-02 had max 7.5%, SD 1.2-2.7%): a sheet built from voxel faces would add a contour
    line at each 1.3 um step of the near-horizontal top and bottom, a 2-4x jump."""
    shape = (16, 64, 64)
    Z, Y, X = _axes(shape)
    for R, off in ((6.0, (0.0, 0.0, 0.0)), (6.0, (0.4, 0.1, 0.05)), (8.0, (0.65, 0.0, 0.0)),
                   (3.0, (0.3, 0.0, 0.0))):
        rho = _one_cell((X - off[2]) ** 2 + (Y - off[1]) ** 2 + (Z - off[0]) ** 2, R, shape)
        area = rho.sum() * np.prod(SP) / matrix.BM_UM
        assert abs(area / (4 * np.pi * R * R) - 1.0) < 0.03, (R, off, area / (4 * np.pi * R * R))
        col = rho.sum(0) * SP[0] / matrix.BM_UM
        rl = np.hypot(X[0] - off[2], Y[0] - off[1])
        ok = rl < 0.8 * R
        rel = col[ok] / (2.0 * R / np.sqrt(R * R - rl[ok] ** 2)) - 1.0
        assert np.abs(rel).max() < 0.1 and rel.std() < 0.035, (R, off, np.abs(rel).max(), rel.std())


def test_sheet_area_does_not_depend_on_orientation():
    """An elongated cell (aspect 2.5) lying in the plane, tilted 45 degrees and standing along z:
    its area within 3% (measured +0.5 to +2.5%), the same at every orientation (a face count
    would differ by up to the staircase's sqrt(3))."""
    shape = (20, 72, 72)
    Z, Y, X = _axes(shape)
    a, b = 7.5, 3.0
    areas = []
    for tilt in (0.0, 45.0, 90.0):
        t = np.deg2rad(tilt)
        u = np.cos(t) * X + np.sin(t) * Z            # the long axis turns from x toward z
        v = -np.sin(t) * X + np.cos(t) * Z
        c = (u / a) ** 2 + (Y / b) ** 2 + (v / b) ** 2
        rho = _one_cell(c * b * b, b, shape)
        areas.append(rho.sum() * np.prod(SP) / matrix.BM_UM)
    areas = np.array(areas)
    # a prolate spheroid's area, 2 pi b^2 (1 + a / (b e) arcsin e)
    e = np.sqrt(1.0 - (b / a) ** 2)
    exact = 2 * np.pi * b * b * (1.0 + a / (b * e) * np.arcsin(e))
    assert np.abs(areas / exact - 1.0).max() < 0.03, areas / exact
    assert areas.max() / areas.min() < 1.03, areas


def test_sheet_faces_the_matrix_not_a_junction():
    """Two cells sharing a plane at x = 0, no matrix: with no sheath they touch and carry no
    membrane there; with a 1 um sheath each has its own, at x = -0.5 and +0.5."""
    shape = (6, 40, 64)
    Z, Y, X = _axes(shape)
    c0 = np.stack([((X + 6.0) ** 2 + Y ** 2 + Z ** 2).ravel(),
                   ((X - 6.0) ** 2 + Y ** 2 + Z ** 2).ravel()], 1).astype(np.float32)
    nb = np.tile(np.array([[0, 1]], np.int32), (c0.shape[0], 1))
    w = np.array([1e4, 1e4])
    per = (False, False, False)
    none = matrix.basement_sheet(c0, nb, w, np.zeros(2), np.ones(2), shape, SP, periodic=per)
    assert none.max() == 0.0
    rho = matrix.basement_sheet(c0, nb, w, np.ones(2), np.ones(2), shape, SP, periodic=per)
    prof = rho.mean((0, 1))
    xs = X[0, 0]
    assert abs(xs[np.argmax(np.where(xs < 0, prof, 0))] + 0.5) <= SP[2]
    assert abs(xs[np.argmax(np.where(xs > 0, prof, 0))] - 0.5) <= SP[2]
    per_area = prof.sum() * SP[2] / matrix.BM_UM
    assert abs(per_area - 2.0) < 0.1, per_area


def _background(direction):
    """One background compartment with a fixed, fully coherent frame."""
    return [Compartment(cid=0, kind="background", key=("background",), phi=lambda p: -np.ones(len(p)),
                        frame=C._frame_const(direction, 1.0), recipe=None)]


def _spec(**kw):
    s = dict(fill=0.4, fibre_um=0.8, length_um=20.0, crimp_um=0.0, crimp_period_um=8.0,
             wrap_um=1.0, coherence=1.0, helix_deg=0.0)
    s.update(kw)
    return s


def _orientation(img):
    """The dominant in-plane orientation (degrees, x toward y) and coherence of an image, from its
    summed structure tensor."""
    gy, gx = np.gradient(img.astype(np.float64))
    jxx, jyy, jxy = (gx * gx).sum(), (gy * gy).sum(), (gx * gy).sum()
    # the gradient's main axis is ACROSS the fibres
    ang = 0.5 * np.degrees(np.arctan2(2 * jxy, jxx - jyy)) + 90.0
    coh = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / (jxx + jyy + 1e-12)
    return (ang + 180.0) % 180.0, coh


def test_fibres_follow_the_tissue_direction():
    shape = (6, 128, 128)
    g = dropin.block_grid(shape, SP)
    cells = np.zeros(shape, bool)
    for deg in (0.0, 35.0, 80.0):
        t = np.deg2rad(deg)
        comps = _background([np.cos(t), np.sin(t), 0.0])
        out, fill = matrix.collagen(_spec(), 3, cells, ~cells, np.ones(shape, np.float32), comps,
                                    np.zeros(shape, np.int64), g)
        ang, coh = _orientation(out.sum(0))
        d = min(abs(ang - deg), 180.0 - abs(ang - deg))
        assert d < 6.0 and coh > 0.5, (deg, ang, coh)
        assert 0.8 < fill < 1.25, fill


def test_fibres_never_enter_a_cell():
    """A wall of cell across the fibres' way: the walk slides along it, so no fibre lights the far
    side from the near one, and the matrix field is exactly 0 inside the cell."""
    shape = (6, 64, 96)
    starts = np.array([[2.5, 32.0, 30.0]])
    dirs = np.zeros(shape + (3,), np.float32)
    dirs[..., 2] = 1.0                                    # +x, into the wall
    normals = np.zeros(shape + (3,), np.float32)
    normals[:, :, 39, 2] = -1.0                           # the wall's outward normal, at its face
    mask = np.ones(shape, bool)
    mask[:, :, 40:56] = False
    out = kernels.fibre_splat(starts, np.array([40.0]), np.zeros(1), dirs, normals, mask, SP,
                              0.2, 0.0, 8.0, np.zeros(shape))
    # 20 um each way: forward it meets the wall at x 40, backward it wraps round x and ends at
    # x 64.4, so only a crossing could light x 41-63 (a point just short of the wall splats
    # trilinearly into its first voxel)
    assert out[:, :, 41:64].sum() == 0.0 and out[:, :, 30:40].sum() > 0.0
    assert out[:, :, 66:].sum() > 0.0
    # the whole field, round some cells
    g = dropin.block_grid(shape, SP)
    Z, Y, X = _axes(shape)
    cells = ((X - 4.0) ** 2 + Y ** 2 + Z ** 2 < 25.0) | ((X + 6.0) ** 2 + (Y - 3) ** 2 < 9.0)
    col, _ = matrix.collagen(_spec(), 5, cells, ~cells, np.ones(shape, np.float32),
                             _background([1.0, 0.0, 0.0]), np.zeros(shape, np.int64), g)
    assert col[cells].max() == 0.0 and col.max() > 0.3


def test_collagen_is_frozen_on_the_materials_stream():
    shape = (6, 64, 64)
    g = dropin.block_grid(shape, SP)
    cells = np.zeros(shape, bool)
    args = (cells, ~cells, np.ones(shape, np.float32), _background([1.0, 0.0, 0.0]),
            np.zeros(shape, np.int64), g)
    a, _ = matrix.collagen(_spec(crimp_um=0.8), 11, *args)
    b, _ = matrix.collagen(_spec(crimp_um=0.8), 11, *args)
    c, _ = matrix.collagen(_spec(crimp_um=0.8), 12, *args)
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def _lining_pair(gap_um):
    """A lining cell (cost um^2 whose surface is the slab |x| = 2 um, laterally unbounded) with the
    lumen on its -x side, and a smooth muscle cell from x = 2 + gap_um outwards; the abluminal
    direction (the side field) is +x everywhere."""
    shape = (6, 24, 96)
    Z, Y, X = _axes(shape)
    c_lin = (X * X).ravel()
    c_smc = ((X - (7.0 + gap_um)) ** 2).ravel()
    c0 = np.stack([c_lin, c_smc], 1).astype(np.float32)
    nb = np.tile(np.array([[0, 1]], np.int32), (c0.shape[0], 1))
    w = np.array([4.0, 25.0])
    side = np.zeros(c0.shape[0] * 3, np.float32).reshape(-1, 3)
    side[:, 2] = 1.0                                     # +x, in array order (z, y, x)
    return shape, X[0, 0], c0, nb, w, side


def test_lamina_lies_on_the_abluminal_face():
    """The elastic lamina is a slab of its thickness on the lining cell's face AWAY from the lumen
    -- against the matrix, or against the smooth muscle with no sheath between -- and none on the
    luminal face: its per-area volume is t_iel to 3%, its peak at x = +2 um, and no voxel holds
    more than all of itself (the thin-sheet form gave 2.5 for 0.8 um across 0.325 um voxels). The
    surface distance is FIRST ORDER in a cost quadratic about the cell's centre, so a thin cell
    reads its sheets off by ~ (offset)^2 / its half-thickness, and where the surface falls between
    voxels decides the sign: on a flat cell of half-thickness 1 / 2 / 4 um the 0.2 um membrane
    reads -6.7 to +4.8% / -4.8 to +2.6% / -1.8 to +1.5% over surface offsets 0-0.2 um (the
    thin-sheet limit -5.3 to 0% / 0 to +0.9% / -0.3 to +1.0%); here (half-thickness 2 um) the
    lamina +1.3% against matrix and 0.0% against the smooth muscle, the membrane -4.8% per face
    (measured 2026-12-02)."""
    per = (False, True, True)
    for gap in (2.0, 0.0):
        shape, xs, c0, nb, w, side = _lining_pair(gap)
        lam = matrix.lamina_sheet(c0, nb, w, np.zeros(2), np.array([0.8, 0.0]), side, shape, SP,
                                  periodic=per)
        prof = lam.mean((0, 1))
        assert abs(xs[np.argmax(prof)] - 2.0) <= SP[2], (gap, xs[np.argmax(prof)])
        assert prof[xs < -0.2].max() == 0.0, gap                 # nothing toward the lumen
        assert abs(prof.sum() * SP[2] / 0.8 - 1.0) < 0.03, (gap, prof.sum() * SP[2] / 0.8)
        assert lam.max() <= 1.0 + 1e-6
    # the membrane of a sided cell is abluminal too, and runs on along its contact with the media
    # (no sheath there); unsided, it covers both faces against matrix and none at the contact
    for gap in (2.0, 0.0):
        shape, xs, c0, nb, w, side = _lining_pair(gap)
        sided = matrix.basement_sheet(c0, nb, w, np.zeros(2), np.array([1.0, 0.0]), shape, SP,
                                      sided=np.array([True, False]), side=side, periodic=per)
        a = sided.mean((0, 1)).sum() * SP[2] / matrix.BM_UM
        assert abs(a - 1.0) < 0.06, (gap, a)
        assert sided.mean((0, 1))[xs < -0.2].max() == 0.0
    shape, xs, c0, nb, w, side = _lining_pair(2.0)
    both = matrix.basement_sheet(c0, nb, w, np.zeros(2), np.array([1.0, 0.0]), shape, SP,
                                 periodic=per)
    assert abs(both.mean((0, 1)).sum() * SP[2] / matrix.BM_UM - 2.0) < 0.12


def test_no_lamina_between_two_lining_cells():
    """A lining two cells deep along the abluminal direction (review 2026-12-02): the lamina is on
    the outer cell's abluminal face only, none on the face the two lining cells share."""
    shape = (6, 24, 96)
    Z, Y, X = _axes(shape)
    c0 = np.stack([((X + 1.0) ** 2).ravel(), ((X - 1.0) ** 2).ravel()], 1).astype(np.float32)
    nb = np.tile(np.array([[0, 1]], np.int32), (c0.shape[0], 1))
    side = np.zeros((c0.shape[0], 3), np.float32)
    side[:, 2] = 1.0
    lam = matrix.lamina_sheet(c0, nb, np.array([1.0, 1.0]), np.zeros(2), np.array([0.8, 0.8]),
                              side, shape, SP, periodic=(False, True, True))
    prof = lam.mean((0, 1))
    xs = X[0, 0]
    assert prof[np.abs(xs) < 0.5].max() == 0.0                 # the shared face at x = 0
    assert abs(xs[np.argmax(prof)] - 2.0) <= SP[2]
    assert abs(prof.sum() * SP[2] / 0.8 - 1.0) < 0.05


def test_lamina_skips_the_junctions_within_the_lining():
    """Two lining cells side by side along y (their shared face's normal is along y, the abluminal
    direction along x): no lamina between them, a lamina on their abluminal faces."""
    shape = (6, 64, 48)
    Z, Y, X = _axes(shape)
    c0 = np.stack([(X * X + ((Y + 5.0) / 3.0) ** 2).ravel(),
                   (X * X + ((Y - 5.0) / 3.0) ** 2).ravel()], 1).astype(np.float32)
    nb = np.tile(np.array([[0, 1]], np.int32), (c0.shape[0], 1))
    side = np.zeros((c0.shape[0], 3), np.float32)
    side[:, 2] = 1.0
    lam = matrix.lamina_sheet(c0, nb, np.array([4.0, 4.0]), np.zeros(2), np.array([0.8, 0.8]),
                              side, shape, SP, periodic=(False, False, False))
    junction = (np.abs(Y) < 0.5) & (np.abs(X) < 0.6)
    face = (np.abs(X - 2.0) < 0.4) & (np.abs(np.abs(Y) - 5.0) < 2.0)
    assert lam[junction].max() == 0.0
    assert lam[face].mean() > 0.3


def test_lamina_holes_take_their_share():
    """The fenestrae remove about their declared share of the lamina (within 0.03), continuously in
    the share, nothing at share 0, and are frozen on the materials stream."""
    g = dropin.block_grid((6, 96, 96), SP)
    assert np.array_equal(matrix.fenestrae(3, 0.0, g), np.ones(g.shape, np.float32))
    prev = None
    for h in (0.1, 0.3, 0.5):
        keep = matrix.fenestrae(3, h, g)
        assert abs((1.0 - keep.mean()) - h) < 0.03, (h, 1.0 - keep.mean())
        assert 0.0 <= keep.min() and keep.max() <= 1.0
    a, b = matrix.fenestrae(3, 0.3, g), matrix.fenestrae(3, 0.301, g)
    assert np.abs(a - b).max() < 0.02
    assert np.array_equal(a, matrix.fenestrae(3, 0.3, g))


def test_prior_draws_a_spec_and_levels():
    """sample_ecm: every type gets a membrane weight, every kind a collagen share and a ground
    level; an extracellular marker binds one material profile, an ordinary channel sees the
    materials at its own tissue background."""
    import flexible_types as ft
    w = ft.heart_world(7)
    ecm, lv = w["BG"]["ecm"], w["BG"]["ecm_level"]
    role = w["HEART_ROLES"]
    assert ecm["basement"][role["myocyte"]] == 1.0 and ecm["basement"][role["fibroblast"]] == 0.0
    assert set(ecm["collagen"]["vf"]) == set(cfg.WIDE_PRIOR["ECM"]["VF"])
    for k in ("fill", "fibre_um", "length_um", "crimp_um", "crimp_period_um", "wrap_um",
              "coherence", "helix_deg"):
        lo, hi = cfg.WIDE_PRIOR["ECM"][k.upper()]
        assert lo <= ecm["collagen"][k] <= hi
    names = list(lv)
    ecm_ch = [names[i] for i in range(len(names)) if w["PANEL_SPEC"]["ecm"][i]]
    profiles = [p for _, p in cfg.WIDE_PRIOR["ECM"]["MARKERS"].values()]
    for k in ecm_ch:
        top = max(lv[k].values())
        assert any(all(abs(lv[k][m] - top * p.get(m, 0.0)) < 1e-9 for m in cfg.ECM_MATERIALS)
                   for p in profiles)
    assert all(set(lv[k]) == set(cfg.ECM_MATERIALS) for k in names)
