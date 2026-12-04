"""v4 Phase 4: the cell shape grammar (geometry.shape).

  * test_blob_equivalence -- a point-skeleton cell without processes IS the star cell the partition
    costed before Phase 4: isolated-cell voxel IoU >= 0.99 (brief); the costs agree to ~1e-6.
  * test_gallery -- the brief's 16 archetypes (config.ARCHETYPES) render; their volumes and spans
    are within 10% of the reference table. The brief's table came from a design-review prototype
    that is not available (Max, 2026-12-04), so the REFERENCE IS THE GRAMMAR'S OWN ANALYTIC SHAPE,
    printed by the test: the volume K R_ref^3 + the cell's own process volume outside its body;
    the body's extent along e1, e2, e3 (2 (h + R a1), 2 R a2 + the bend's offset, 2 R a3) on a
    smooth (ROUGH 0), process-free copy; and the farthest process tip + its radius. So this
    checks that the rasterised shape is the shape the formulas say -- not that the formulas match
    a cell biologist's measurements.
  * continuity in CAPS, LEAD and N_PROC (invariant 4), the nucleus rules, process cells in the
    partition.

Run from src/tests/ with synmac:
    /mnt/Vol_b/miniconda3/envs/synmac/bin/python -m pytest -q --import-mode=importlib test_shape_grammar.py
"""
import dataclasses
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config as cfg
import scene
from geometry import dropin as D
from geometry import shape as S
from geometry.partition import solve_weights
from parameter import CellGeometry, CellProcesses

RNG = np.random.default_rng(4)
SH, SH2 = RNG.standard_normal(21), RNG.standard_normal(21)
OFF = np.array([0.6, -0.8, 0.3])


def _cell(geom, procs=None, vol=900.0, rot=None, key=("t", 0), offmag=0.5, centre=(0.0, 0, 0)):
    r, _ = S.type_ref_radius(geom, procs, vol)
    return S.build_cell(3, key, np.asarray(centre, float), np.eye(3) if rot is None else rot,
                        geom, procs, r, 1.0, SH, SH2, OFF, offmag, vol)


def _star_mask(geom, rot, vol, pts):
    """The pre-Phase 4 star cell's free shape at the same volume, by its own formula."""
    rb = scene.make_boundary(coeff=SH, R=1.0, kappa=geom.ROUGH.v, beta=geom.BETA.v)
    rho, phi = scene.body_frame(pts, rot=rot, centre=np.zeros(3), elong=geom.ELONG.v)
    w = (vol / (4.0 / 3.0 * np.pi)) ** (2.0 / 3.0)
    return (rho / np.maximum(rb(phi), 1e-6)) ** 2 <= w


@pytest.mark.parametrize("elong,rough,beta,caps", [(1.0, 0.25, 1.9, 0.0), (4.0, 0.2, 1.2, 0.0),
                                                    (0.2, 0.1, 3.0, 0.0), (1.0, 0.3, 1.9, 0.7)])
def test_blob_equivalence(elong, rough, beta, caps):
    """CAPS 0 (or ELONG <= 1, where CAPS has nothing to act on), FLAT 1, no processes: the same
    cell as before the grammar, voxel for voxel."""
    g = CellGeometry(ELONG=elong, ROUGH=rough, BETA=beta, CAPS=caps)
    rot = scene.rotation_matrix(35.0, 120.0, 40.0)
    c = _cell(g, rot=rot)
    ax = np.arange(-30.0, 30.0, 0.25)
    Z, Y, X = np.meshgrid(ax, ax, ax, indexing="ij")
    pts = np.stack([X, Y, Z], -1).astype(np.float32)
    w = (900.0 / (4.0 / 3.0 * np.pi)) ** (2.0 / 3.0)
    new = S.cost(c, pts) <= w
    old = _star_mask(g, rot, 900.0, pts)
    iou = (new & old).sum() / max((new | old).sum(), 1)
    assert iou >= 0.99, iou
    assert np.isclose(S.weight_for_volume(c, 900.0), w)


def _extent(mask, pts, centre, rot, sp):
    """The mask's extent along each body axis (x, y, z), um: from the outer faces of its end
    voxels (centres + one voxel), the unbiased estimate of the continuous extent."""
    p = (pts[mask] - centre[None, :]) @ rot
    return p.max(0) - p.min(0) + sp


def _spacing(cell):
    """Fine enough that the thinnest body axis spans >= 20 voxels (an endothelial cell's 2.2 um
    is 10 voxels at 0.22 um, and one voxel is the 10% the test allows)."""
    return float(np.clip(0.05 * 2.0 * cell.r_ref * cell.semi.min(), 0.1, 0.5))


GALLERY = list(cfg.ARCHETYPES)


@pytest.mark.parametrize("name", GALLERY)
def test_gallery(name):
    geom, procs, r, vol = S.archetype(name)
    cell = S.build_cell(5, ("gallery", name), np.zeros(3), np.eye(3), geom, procs, r, 1.0, SH,
                        SH2, OFF, 0.5, vol)
    sp = _spacing(cell)
    # the volume at w = R_ref^2: body K R^3 + this cell's own processes outside its body
    ref_vol = S.body_coef(geom.ELONG.v, geom.CAPS.v, geom.FLAT.v) * cell.r_ref ** 3 + cell.v_proc
    w = cell.r_ref ** 2
    hw = S.half_width(cell, 1.5 * w) + 1.0
    axes = [np.arange(-np.ceil(hw[a] / sp), np.ceil(hw[a] / sp) + 1) * sp for a in (2, 1, 0)]
    Z, Y, X = np.meshgrid(*axes, indexing="ij")
    pts = np.stack([X, Y, Z], -1).astype(np.float32)
    c = S.cost(cell, pts, w_cut=1.5 * w)
    m = c <= w
    vol_r = float(m.sum()) * sp ** 3
    psi, _ = S.nucleus_fields(cell, pts)
    nuc = psi <= 0.0
    print(f"\n  {name}: R_ref {cell.r_ref:.2f} um, VOL {vol:.0f} um^3, at w = R_ref^2 "
          f"{vol_r:.0f} vs reference {ref_vol:.0f} ({100 * (vol_r / ref_vol - 1):+.1f}%), "
          f"nucleus {100 * (nuc & m).sum() / max(nuc.sum(), 1):.0f}% inside, grid {sp} um")
    assert m.any() and (nuc & m).any()
    assert abs(vol_r / ref_vol - 1.0) <= 0.10
    # the brief fits the nucleus to its cell in Phase 5 (d_C); until then it is clipped to the
    # territory, and a big rough nucleus (lymphocyte NUC_FRAC 0.86 at the class NUC_ROUGH 0.5) or
    # a flat one on a curved membrane (adipocyte) keeps only part of itself -- reported, and
    # held to keeping at least a quarter
    assert (nuc & m).sum() >= 0.25 * nuc.sum()
    # the body's spans on a smooth, process-free copy
    smooth = S.build_cell(5, ("gallery", name), np.zeros(3), np.eye(3),
                          dataclasses.replace(geom, ROUGH=0.0, ROUGH_AX=0.0), None, cell.r_ref,
                          1.0, SH, SH2, OFF, 0.5, vol)
    hw = S.half_width(smooth, 1.5 * w) + 1.0
    axes = [np.arange(-np.ceil(hw[a] / sp), np.ceil(hw[a] / sp) + 1) * sp for a in (2, 1, 0)]
    Z, Y, X = np.meshgrid(*axes, indexing="ij")
    pts_s = np.stack([X, Y, Z], -1).astype(np.float32)
    ext = _extent(S.body_cost(smooth, pts_s) <= w, pts_s, np.zeros(3), np.eye(3), sp)
    a2, a3, a1 = smooth.semi
    want = np.array([2.0 * smooth.r_ref * a2 + smooth.bend_k * smooth.h ** 2,
                     2.0 * smooth.r_ref * a3, 2.0 * (smooth.h + smooth.r_ref * a1)])
    print(f"  body spans (e2, e3, e1) {np.round(ext, 2)} vs reference {np.round(want, 2)} um")
    assert np.all(np.abs(ext / want - 1.0) <= 0.10), (ext, want)
    if cell.segs is not None:
        # the processes' reach: the farthest voxel where the process term, not the body, sets the
        # cost, against the farthest segment tip + its radius
        tips = cell.segs["p1"]
        reach_ref = float((np.linalg.norm(tips, axis=1) + cell.segs["rb"]).max())
        cp = S.proc_cost(cell, pts, 1.5 * w)
        on_proc = m & (cp < S.body_cost(cell, pts))
        reach = float(np.linalg.norm(pts[on_proc], axis=1).max())
        print(f"  reach {reach:.1f} um vs reference {reach_ref:.1f} um, "
              f"{len(cell.segs['ra'])} segments")
        assert abs(reach / reach_ref - 1.0) <= 0.10


def test_caps_is_continuous():
    """CAPS 0 -> 0.001 moves the free shape by a hair: the skeleton grows from zero length and the
    along-skeleton wobble fades in with it (invariant 4)."""
    pts = (np.random.default_rng(0).standard_normal((20000, 3)) * 6.0).astype(np.float32)
    a = S.body_cost(_cell(CellGeometry(ELONG=5.0, CAPS=0.0, ROUGH_AX=0.3)), pts)
    b = S.body_cost(_cell(CellGeometry(ELONG=5.0, CAPS=0.001, ROUGH_AX=0.3)), pts)
    c = S.body_cost(_cell(CellGeometry(ELONG=5.0, CAPS=0.0001, ROUGH_AX=0.3)), pts)
    # the free-shape radius sqrt(c) moves by well under 1%, and ten times less for a ten times
    # smaller step
    d1 = np.max(np.abs(np.sqrt(a) - np.sqrt(b)) / np.sqrt(a))
    d2 = np.max(np.abs(np.sqrt(a) - np.sqrt(c)) / np.sqrt(a))
    assert d1 < 0.02 and d2 < 0.2 * d1, (d1, d2)


def test_lead_and_nproc_are_continuous():
    """The lead process blends in over LEAD 1 -> 1.01 and the j-th primary's radius over N_PROC j ->
    j + 1: a small step in either moves the segments a little, never by a jump."""
    g = CellGeometry(ELONG=1.0)
    base = dict(ARBOR=20, PROC_W=1.0, PERSIST=60, LEAD_DIR=(0.0, 0.0, 1.0))
    seg = [_cell(g, CellProcesses(N_PROC=2.0, LEAD=lead, **base), vol=1500.0).segs
           for lead in (1.0, 1.00001, 1.000001)]
    n = min(len(q["p1"]) for q in seg)
    m1 = np.max(np.abs(seg[0]["p1"][:n] - seg[1]["p1"][:n]))
    m2 = np.max(np.abs(seg[0]["p1"][:n] - seg[2]["p1"][:n]))
    # a steep ramp, but a ramp: the tips move in proportion to the step
    assert m1 < 0.05 and m2 < 0.2 * m1, (m1, m2)
    a = _cell(g, CellProcesses(N_PROC=2.5, **base), vol=1500.0).segs
    b = _cell(g, CellProcesses(N_PROC=2.51, **base), vol=1500.0).segs
    third_a, third_b = a["primary"] == 2, b["primary"] == 2
    # the same walk (R_ref moves with the process volume, so the roots shift by ~1e-4 um)
    assert np.allclose(a["p1"][third_a], b["p1"][third_b], atol=1e-3)
    assert np.allclose(b["ra"][third_b] / a["ra"][third_a], 0.51 / 0.5)
    assert _cell(g, CellProcesses(N_PROC=2.0, **base), vol=1500.0).segs["primary"].max() == 1


def test_processes_scale_with_the_cell():
    """A cell (V / VOL)^(1/3) = s times its type's mean carries the same tree scaled by s."""
    g = CellGeometry(ELONG=1.0)
    p = CellProcesses(N_PROC=3.0, ARBOR=15, BRANCH=0.05, PROC_W=1.0, PERSIST=30)
    r, _ = S.type_ref_radius(g, p, 1200.0)
    a = S.build_cell(3, ("t", 9), np.zeros(3), np.eye(3), g, p, r, 1.0, SH, SH2, OFF, 0.5, 1200.0)
    b = S.build_cell(3, ("t", 9), np.zeros(3), np.eye(3), g, p, r, 1.3, SH, SH2, OFF, 0.5,
                     1200.0 * 1.3 ** 3)
    assert len(a.segs["ra"]) == len(b.segs["ra"])
    # the roots sit 0.6 R_ref min(a) out, and R_ref follows each cell's own tree: compare the walks
    da = a.segs["p1"] - a.segs["p0"]
    db = b.segs["p1"] - b.segs["p0"]
    assert np.allclose(db, 1.3 * da, atol=1e-9)
    assert np.allclose(b.segs["ra"], 1.3 * a.segs["ra"])


def test_nucleus_rules():
    """NUC_POS 0 centres the nucleus on the skeleton, 1 puts it against the membrane; NUC_AX moves
    it along the skeleton; NUC_COUNT and LOBES give the right number of components."""
    g0 = CellGeometry(ELONG=4.0, CAPS=1.0, NUC_FRAC=0.4, NUC_POS=0.0, NUC_AX=-0.5, NUC_ROUGH=0.0)
    c0 = _cell(g0, vol=2000.0)
    ctr = c0.nuclei[0][1]
    assert np.allclose(ctr[:2], 0.0, atol=1e-9) and np.isclose(ctr[2], -0.5 * c0.h)
    g1 = dataclasses.replace(g0, NUC_POS=1.0, NUC_FLAT=3.0, ROUGH=0.0, ROUGH_AX=0.0)
    c1 = _cell(g1, vol=2000.0)
    _, ctr1, frame, st, unit = c1.nuclei[0]
    side = frame[:, 0]
    reach, _ = S._ray_room(c1, -0.5 * c1.h, side)
    # the nucleus's radial edge reaches the membrane
    edge = float(ctr1[:2] @ side[:2]) + st[0] * float(unit(np.array([[1.0, 0.0, 0.0]]))[0])
    assert abs(edge - reach) < 1e-6
    g5 = CellGeometry(ELONG=8.0, CAPS=1.0, NUC_COUNT=5, NUC_FRAC=0.35)
    assert len(_cell(g5, vol=3e4).nuclei) == 5
    gl = CellGeometry(ELONG=1.0, LOBES=3, NUC_FRAC=0.42)
    kinds = [k[0] for k in _cell(gl, vol=500.0).nuclei]
    assert kinds.count("ell") == 3 and kinds.count("cap") == 2


def test_nuc_pos_spread():
    """NUC_POS 0.5 scatters a type's nuclei about the middle of the room (NUC_POS^(3^(2u-1)):
    0.79, 0.5, 0.13 of it at u = 0, 0.5, 1); 1 puts every one on the membrane whatever its frozen
    draw."""
    g = CellGeometry(ELONG=1.0, NUC_FRAC=0.4, NUC_POS=0.5, ROUGH=0.0, NUC_ROUGH=0.0)
    off = [np.linalg.norm(_cell(g, offmag=u).nuclei[0][1]) for u in (0.0, 0.5, 1.0)]
    assert off[0] > off[1] > off[2]
    assert np.isclose(off[0] / off[1], 0.5 ** (1 / 3) / 0.5) and np.isclose(off[2] / off[1], 0.25)
    g1 = dataclasses.replace(g, NUC_POS=1.0)
    off1 = [np.linalg.norm(_cell(g1, offmag=u).nuclei[0][1]) for u in (0.0, 0.5, 1.0)]
    assert np.allclose(off1, off1[0])


def test_process_cells_in_the_partition():
    """Process candidates inside the partition: three astrocyte-like cells among small round cells
    in a periodic box converge to their volumes, and each owns voxels far out along its processes
    (its candidate region is its body's box plus one box per segment)."""
    grid = D.Grid(shape=(24, 64, 64), spacing=(1.0, 1.0, 1.0), origin=(-11.5, -31.5, -31.5),
                  period=(None, 64.0, 64.0))
    rng = np.random.default_rng(2)
    gp = CellGeometry(ELONG=1.0, NUC_FRAC=0.6)
    pr = CellProcesses(N_PROC=5, ARBOR=12, BRANCH=0.04, PROC_W=1.0, TAPER=0.8, PERSIST=30,
                       PLANAR=0.9)
    vol_p = S.type_volume(gp, pr, 3.5)
    cells = []
    for j in range(3):
        c = S.build_cell(1, ("p", j), np.array([-20.0 + 20.0 * j, 10.0 * (j - 1), 0.0]),
                         np.eye(3)[:, [1, 2, 0]], gp, pr, 3.5, 1.0, SH, SH2, OFF, 0.5, vol_p)
        cells.append(c)
    gs = CellGeometry(ELONG=1.0, ROUGH=0.1)
    for j in range(40):
        xyz = np.r_[rng.uniform(-32, 32, 2), rng.uniform(-8, 8)]
        cells.append(_cell(gs, vol=60.0, key=("s", j), centre=xyz))
    r_eq = (np.array([c.target for c in cells]) / (4 / 3 * np.pi)) ** (1 / 3)
    for c, r in zip(cells, r_eq):
        c.group = int(r < 3.0)
    c0, nb, target, n_wide, n_clip = D.candidates(cells, grid, D.K_PAIR)
    w_g = np.array([D._w_guess(c) for c in cells])
    w0 = D.start_weights(cells, w_g, (64.0, 64.0))
    res = solve_weights(c0, nb, target, grid.shape, grid.spacing, S.free_slope(cells), w0=w0,
                        periodic=(False, True, True), polish=6)
    err = np.abs(res["vol"] - res["target"]) / res["target"]
    print(f"\n  {len(cells)} cells, {res['steps']} steps, median err {100 * np.median(err):.2f}%, "
          f"max {100 * err.max():.2f}%")
    assert res["converged"]
    owner = res["owner"].reshape(grid.shape)
    Z, Y, X = np.meshgrid(*[grid.origin[a] + np.arange(grid.shape[a]) * grid.spacing[a]
                            for a in range(3)], indexing="ij")
    for j in range(3):
        m = owner == j
        d = np.sqrt((X[m] - cells[j].centre[0]) ** 2 + (Y[m] - cells[j].centre[1]) ** 2)
        assert d.max() > 2.5 * cells[j].r_ref, (j, d.max(), cells[j].r_ref)
