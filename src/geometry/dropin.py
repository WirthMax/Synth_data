"""v4 Phase 2: the legacy scene packed by the volume-constrained partition instead of the GROW
tessellation.

Everything upstream of the packing is the legacy scene, untouched (scene.seed_scene): the same
architecture, the same hard-core survivors through the slab, the same types, the same star-shaped
free cells with their frozen size, orientation and harmonic draws. Only the question "which cell
owns this voxel" is answered differently. Legacy: the smallest normalised distance d_j(x) up to
GROW -- so a cell's realised size is set by how far its neighbours are, not by its RADIUS. Here:
the smallest c_j(x) - w_j, with matrix at cost 0, and the weights solved so every cell has
EXACTLY its target volume (geometry.partition).

THE COST IS THE LEGACY SHAPE, SQUARED AND STRIPPED OF ITS SIZE: c_j(x) = (rho / r_hat_j(phi))^2,
rho and phi the cell's un-stretched body-frame radius and direction (scene.body_frame) and r_hat_j
its spherical-harmonic boundary normalised to unit volume. The free shape {c_j <= w} is then the
legacy star shape scaled to radius sqrt(w), of volume (4/3) pi w^(3/2) whatever the cell's
roughness or elongation -- size lives in the weight only, as in the v4 shape grammar, and
R_j^2 d_j^2 is the same number the legacy stamp computes.

Targets come from RADIUS: V*_j = (4/3) pi R_j^3, the volume the legacy free shape was always
normalised to. The legacy prior was never built to make those fit: its spacing, not RADIUS, sets
the realised size, and over the wide prior sum V* / tissue volume has median 1.10 at 160 px (p90
5, max 22; measured 2026-11-28). So EVERY TARGET IS SCALED BY ONE kappa = min(1, PACK_DROPIN x
|support| / sum V*) and each cell's radius by kappa^(1/3) -- the nucleus is fitted to the scaled
cell, so NUC_FRAC keeps its meaning (decision: Max, 2026-11-28). An under-full tile keeps its
cells at their RADIUS and the rest is matrix; legacy would have grown them up to GROW instead.

THE DOMAIN IS THE WHOLE SEEDED SLAB, laterally periodic on the tile. Cells are seeded through a
slab TG.SLAB thick (scene.seed_positions) and most of them reach the 6-plane block only as caps,
so their weights cannot be solved on the block. The solve runs on a coarse grid over the slab
(z open: seeds end there; the support is the block's, extruded through z exactly as the legacy
seed filter reads it) and the block is then evaluated at its own resolution BY THE SAME
OWNERSHIP RULE, candidate lists included (see `candidates` for why they are part of the rule).
The lateral period is the tile (decision: Max, 2026-11-28): legacy seeds only
cover the tile, so it cannot be larger. The brief wants a period of at least twice the largest
cell diameter; at 160 px 73% of prior worlds hold a cell longer than half the tile, and such a
cell is cut at +-P/2 by the minimum image (counted in info["partition"]["n_cut_at_period"]).

What this does NOT do yet (later phases): small cells re-solved on the fine grid (Phase 6 -- at
the 512 px coarse step of 1.3 um a 4 um lymphocyte is ~30 voxels), the endomysial sheath,
connectivity repair to the next-best owner (stray pieces become matrix, as in legacy), seed
relaxation (legacy seeds are only hard-core thinned, so cells in crowded patches reach up to ~3x
their own long semi-axis for their volume; Phase 3), and a periodic tissue support (the legacy
support field is smoothed with reflecting edges, so tissue boundaries can step at the seam).
"""
import time
from dataclasses import dataclass, replace

import numpy as np
from scipy import ndimage as ndi

import scene
from geometry.partition import TopK, assign, solve_weights

# sum V* never exceeds this share of the tissue: 0.9 leaves a thin interstitium in an over-full
# tile instead of an exactly confluent one, whose Newton solve is the slowest (~60 steps in 2D)
PACK_DROPIN = 0.9
# candidates per voxel: one list, or one per size class when the radii span more than 1.5x (a
# single list ranked across sizes starves the big cells -- see geometry.partition.TopK)
K_SINGLE = 16
K_PAIR = (10, 10)
# a voxel is offered to a cell out to twice its guessed free shape (d <= 2 at the target weight):
# a squeezed cell takes its volume where its neighbours leave room, like the legacy GROW ~2
REACH = 2.0
# the coarse lateral step is the finest of 1, 2, 4 tile voxels that keeps the slab under this
VOX_BUDGET = 1.2e6
# "additive": c = rho^2 / r_hat^2, size in the weight (the brief, the default); "normalised":
# c = d^2 = rho^2 / (R r_hat)^2, size in the metric (legacy's normalised distance; experimental).
# Under the additive form two cells of one metric meet on a PLANE, and a small seed inside a big
# cell's free shape needs a weight near the big cell's to keep its seed, so its free shape spills
# far into the matrix wherever the candidate rule does not stop it: evaluated WITHOUT that rule,
# small cells went up to +1776% off target (random seeds, PACK 0.75) against 0.5% for the
# normalised form. With the rule part of ownership (see `candidates`) the two measure alike --
# coarse -> fine and on five legacy worlds -- except that the normalised form failed to converge
# on one over-full legacy world (1115 cells, kappa 0.44). Kept for the shape comparison only.
COST_FORM = "additive"


@dataclass
class Grid:
    """A regular grid in world units (lateral voxels): index i on axis a sits at
    origin[a] + i x spacing[a]; axes (z, y, x); `period` is the wrap length per axis (None = open)."""
    shape: tuple
    spacing: tuple
    origin: tuple
    period: tuple

    @property
    def dv(self):
        return float(np.prod(self.spacing))


def block_grid(shape, spacing):
    """The render block, with world coordinates exactly as scene.centred_grid_3d lays them."""
    nz, ny, nx = shape
    sz, sy, sx = spacing
    return Grid(shape=tuple(shape), spacing=tuple(spacing),
                origin=(-(nz - 1) / 2.0 * sz, -(ny - 1) / 2.0 * sy, -(nx - 1) / 2.0 * sx),
                period=(None, ny * sy, nx * sx))


def coarse_grid(shape, spacing, slab, budget=VOX_BUDGET):
    """The solve grid: one block plane in z (z is already 4x coarser) through the whole slab, and
    the finest lateral step of 1, 2 or 4 tile voxels that fits the budget (the coarsest if none
    does). Centred on the block, so for an even plane count its planes coincide with the block's."""
    nz, ny, nx = shape
    sz, sy, sx = spacing
    Nz = max(int(np.ceil(float(slab) / sz)), 1)
    h = 4
    for cand in (1, 2, 4):
        if ny % cand == 0 and nx % cand == 0 and Nz * (ny // cand) * (nx // cand) <= budget:
            h = cand
            break
    return Grid(shape=(Nz, ny // h, nx // h), spacing=(sz, h * sy, h * sx),
                origin=(-(Nz - 1) / 2.0 * sz, -(ny - h) / 2.0 * sy, -(nx - h) / 2.0 * sx),
                period=(None, ny * sy, nx * sx))


@dataclass
class StarCell:
    """One legacy cell as the partition sees it: where it is, how it is turned and stretched, its
    unit-volume boundary, and its target volume (lateral voxels^3)."""
    centre: np.ndarray      # world (x, y, z), lateral voxels
    rot: np.ndarray
    elong: float
    r_unit: object          # scene.Boundary normalised to (4/3) pi
    r_max: float            # its largest radius over directions, for the reach box
    target: float
    group: int = 0
    scale2: float = 1.0     # 1 (additive cost) or R_eq^2 (normalised cost), see COST_FORM
    reach: float = 2.0      # the reach its candidates were offered at (candidates() widens it)


def cell_cost(cell, pts_xyz):
    """c(x) = (rho / r_hat(phi))^2 at world points (..., 3) (x, y, z). Minimum image is the
    caller's job (patch() hands out unwrapped coordinates)."""
    rho, phi = scene.body_frame(pts_xyz, rot=cell.rot, centre=cell.centre, elong=cell.elong)
    return (rho / np.maximum(cell.r_unit(phi), 1e-6)) ** 2 / np.float32(cell.scale2)


def half_width(cell, w):
    """World half-widths (z, y, x) of the box around the free shape {c <= w}."""
    s = scene._stretch(cell.elong) * np.sqrt(max(float(w), 0.0) * cell.scale2) * cell.r_max
    hw = np.sqrt(((np.asarray(cell.rot, float) * s[None, :]) ** 2).sum(1))   # (x, y, z)
    return hw[::-1]


def patch(grid, centre_xyz, hw_zyx):
    """The grid points within hw of a centre: unwrapped index ranges per axis, the gather index
    into the grid (wrapped on periodic axes), and their world coordinates (pz, py, px, 3) in
    (x, y, z). On a periodic axis the range never exceeds one period, centred on the cell, so the
    unwrapped coordinates ARE the minimum-image ones. Returns None if the box misses the grid."""
    c_zyx = np.asarray(centre_xyz, float)[::-1]
    ranges, cut = [], False
    for a in range(3):
        n, s, o, per = grid.shape[a], grid.spacing[a], grid.origin[a], grid.period[a]
        lo = int(np.ceil((c_zyx[a] - hw_zyx[a] - o) / s))
        hi = int(np.floor((c_zyx[a] + hw_zyx[a] - o) / s)) + 1
        if per is None:
            lo, hi = max(lo, 0), min(hi, n)
            if hi <= lo:
                return None
        elif hi - lo > n:
            ic = int(np.round((c_zyx[a] - o) / s))
            lo, hi, cut = ic - n // 2, ic - n // 2 + n, True
        ranges.append(np.arange(lo, hi))
    zr, yr, xr = ranges
    gather = np.ix_(zr % grid.shape[0], yr % grid.shape[1], xr % grid.shape[2])
    Z, Y, X = np.meshgrid(grid.origin[0] + zr * grid.spacing[0],
                          grid.origin[1] + yr * grid.spacing[1],
                          grid.origin[2] + xr * grid.spacing[2], indexing="ij")
    pts = np.stack([X, Y, Z], -1).astype(np.float32)
    return dict(ranges=(zr, yr, xr), gather=gather, pts=pts, cut=cut)


def star_cells(tape, S, shape, spacing, L=4, l_min=2):
    """Every survivor as a StarCell (target (4/3) pi RADIUS^3) and its legacy geometry."""
    keep, xyz = S["keep"], S["xyz"]
    dirs = scene.fit_directions()
    cells, geoms = [], []
    for n in range(1, len(keep) + 1):
        i = int(keep[n - 1])
        g = S["geom_of"](n)
        r_unit = scene.make_boundary(coeff=tape["sh"][i], R=1.0, kappa=g.ROUGH.v, beta=g.BETA.v,
                                     L=L, l_min=l_min)
        cells.append(StarCell(
            centre=scene.vox_to_world(xyz[i], shape, spacing),
            rot=scene.rotation_matrix(g.POLAR_DEG.v, g.AZIM_DEG.v, g.ROLL_DEG.v),
            elong=float(g.ELONG.v), r_unit=r_unit, r_max=1.05 * float(r_unit(dirs).max()),
            target=4.0 / 3.0 * np.pi * float(g.RADIUS.v) ** 3))
        geoms.append(g)
    return cells, geoms


def shrink(cells, geoms, kappa):
    """Scale every target by kappa and every radius by kappa^(1/3) (the cost is size-free, so the
    cells themselves do not change). The scaled radius can sit below CellGeometry.RADIUS.lo (4
    voxels) in a crowded tile: it is a record of this realised cell, not a parameter anyone fits,
    so its P is widened explicitly rather than clipped -- clipping would break sum V* = PACK |C|."""
    s3 = float(kappa) ** (1.0 / 3.0)
    out = []
    for c, g in zip(cells, geoms):
        r = float(g.RADIUS.v) * s3
        c.target = 4.0 / 3.0 * np.pi * r ** 3
        out.append(_with_radius(g, r))
    return out


def _with_radius(g, r):
    return replace(g, RADIUS=replace(g.RADIUS, v=float(r), lo=min(float(g.RADIUS.lo), float(r))))


def coarse_support(sup, grid_c, shape, spacing):
    """The block's support on the coarse grid: each coarse plane reads the nearest block plane
    (clipped, i.e. extruded through the slab as scene.seed_scene's seed filter reads it), and a
    coarse lateral voxel is tissue when at least half of its tile voxels are."""
    nz, ny, nx = shape
    Nz, Ny, Nx = grid_c.shape
    h = ny // Ny
    zc = grid_c.origin[0] + np.arange(Nz) * grid_c.spacing[0]
    zi = np.clip(np.round(zc / spacing[0] + (nz - 1) / 2.0).astype(int), 0, nz - 1)
    s = sup.astype(np.float32).reshape(nz, Ny, h, Nx, h).mean((2, 4)) >= 0.5
    return s[zi]


def _w_guess(cell):
    """The weight of the cell's free shape at its target volume."""
    return (cell.target / (4.0 / 3.0 * np.pi)) ** (2.0 / 3.0) / cell.scale2


def _offer_region(cell, grid, sup_flat, reach):
    """Where a cell is a candidate: the tissue voxels with cost <= reach^2 x w_guess, as (flat
    index, cost) -- or None if its box misses the grid."""
    w_g = _w_guess(cell)
    p = patch(grid, cell.centre, half_width(cell, reach ** 2 * w_g))
    if p is None:
        return None
    c = cell_cost(cell, p["pts"]).ravel()
    zr, yr, xr = p["ranges"]
    flat = np.ravel_multi_index(np.meshgrid(zr % grid.shape[0], yr % grid.shape[1],
                                            xr % grid.shape[2], indexing="ij"), grid.shape).ravel()
    ok = (c <= reach ** 2 * w_g)
    if sup_flat is not None:
        ok &= sup_flat[flat]
    return flat[ok], c[ok]


def candidates(cells, grid, sup_c, k):
    """(c0, nb) over every voxel of the solve grid: each cell offered the tissue voxels within its
    reach (cost <= reach^2 x its target-size weight w_g), every voxel keeping the k best per size
    class by c - w_g (geometry.partition.TopK).

    THE CANDIDATE RULE IS PART OF THE OWNERSHIP RULE, not an acceleration: wherever a cell's reach
    or a voxel's top-k binds at the solution, an argmin over ALL cells gives a different cell
    there. Measured on legacy worlds, re-evaluating the solved weights without it put cells up to
    30% off target on the solve grid itself (and +1776% under the additive cost on random seeds).
    So every grid is evaluated with this same rule (`evaluate`), and coarse vs fine differs only
    by sampling.

    The reach WIDENS PER CELL, REACH -> 3 -> 4, until the tissue it covers holds 1.5x the cell's
    target: a cell at the edge of the support, or of a lumen, otherwise has fewer candidate voxels
    than volume to place and cannot converge (measured: one cell of 69 at 77% of its target). A
    cell still short at 4x gets its target cut to 2/3 of what it can reach -- the only place the
    drop-in changes a target cell by cell. Each cell's reach is stored on it for `evaluate`.
    Returns (c0, nb, targets, n_widened, n_clipped)."""
    top = TopK(int(np.prod(grid.shape)), k)
    sup_flat = sup_c.ravel()
    targets = np.array([c.target for c in cells], float)
    n_wide = n_clip = 0
    for j, cell in enumerate(cells):
        for reach in (REACH, 1.5 * REACH, 2.0 * REACH):
            r = _offer_region(cell, grid, sup_flat, reach)
            if r is None:
                break
            room = float(len(r[0])) * grid.dv
            if room >= 1.5 * cell.target:
                break
        cell.reach = reach
        if r is None:
            continue
        n_wide += int(reach > REACH)
        if room < 1.5 * cell.target:
            targets[j] = room / 1.5
            n_clip += 1
        top.offer(j, r[0], r[1], r[1] - _w_guess(cell), group=cell.group)
    c0, nb = top.arrays(dtype=np.float32)
    return c0, nb, targets, n_wide, n_clip


def evaluate(cells, w, grid, support=None, k=K_SINGLE):
    """Ownership on ANY grid from solved weights, by the solve's own rule: each cell offered at
    its stored reach, top-k per size class by c - w_g, then argmin of c - w with matrix at 0
    (geometry.partition.assign). Labels are cell index + 1. Weights solved on one grid are
    evaluated on another this way -- the two-scale idea; test_partition_resolution measures what
    it costs in volume. `k` must be the solve's (K_PAIR or K_SINGLE)."""
    top = TopK(int(np.prod(grid.shape)), k)
    sup_flat = None if support is None else support.ravel()
    for j, cell in enumerate(cells):
        r = _offer_region(cell, grid, sup_flat, cell.reach)
        if r is not None:
            top.offer(j, r[0], r[1], r[1] - _w_guess(cell), group=cell.group)
    c0, nb = top.arrays(dtype=np.float32)
    del top
    owner, _ = assign(c0, nb, np.asarray(w, np.float64), len(cells), grid.dv)
    return (owner + 1).reshape(grid.shape).astype(np.int32)


def _largest_piece_periodic(labels, nuc_labels):
    """Each cell keeps its largest connected piece in the block, pieces joined across the lateral
    wrap counting as one. Returns the voxels dropped (they become matrix, as in legacy)."""
    nz, ny, nx = labels.shape
    dropped = 0
    for n, slc in enumerate(ndi.find_objects(labels), start=1):
        if slc is None:
            continue
        m = labels[slc] == n
        cc, k = ndi.label(m)
        if k <= 1:
            continue
        parent = list(range(k + 1))

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a
        # a piece on the x = 0 face and one on the x = nx - 1 face touch through the wrap
        for ax, full in ((1, slc[1].start == 0 and slc[1].stop == ny),
                         (2, slc[2].start == 0 and slc[2].stop == nx)):
            if not full:
                continue
            a = np.take(cc, 0, axis=ax)
            b = np.take(cc, -1, axis=ax)
            for p, q in zip(a[(a > 0) & (b > 0)], b[(a > 0) & (b > 0)]):
                parent[find(int(p))] = find(int(q))
        roots = np.array([find(i) for i in range(k + 1)])
        size = np.bincount(roots[cc.ravel()], minlength=k + 1)
        size[0] = 0
        main = int(np.argmax(size))
        drop = m & (roots[cc] != main)
        if drop.any():
            labels[slc][drop] = 0
            nuc_labels[slc][drop] = 0
            dropped += int(drop.sum())
    return dropped


def pack_partition(tape, S, TG, shape, spacing, L=4, l_min=2):
    """The drop-in for scene._pack_legacy: same inputs, same outputs (labels, nuc_labels, geoms,
    slices, centres_w, fits, orphan_vox), plus info["partition"] (the solve report),
    info["periodic_xy"] and info["boxes_uw"] (each cell's territory box in UNWRAPPED block indices,
    which the appearance pass needs for a cell that crosses the tile edge)."""
    t0 = time.time()
    keep, sup = S["keep"], S["sup"]
    nz, ny, nx = shape
    labels = np.zeros(shape, np.int32)
    nuc_labels = np.zeros(shape, np.int32)
    out = dict(labels=labels, nuc_labels=nuc_labels, geoms={}, slices={}, centres_w={}, fits={},
               orphan_vox=0, info=dict(periodic_xy=True, boxes_uw={}, partition={}))
    if not len(keep):
        return out

    gc = coarse_grid(shape, spacing, TG.SLAB.v)
    sup_c = coarse_support(sup, gc, shape, spacing)
    vol_c = float(sup_c.sum()) * gc.dv
    cells, geoms = star_cells(tape, S, shape, spacing, L=L, l_min=l_min)
    v0 = np.array([c.target for c in cells])
    kappa = float(min(1.0, PACK_DROPIN * vol_c / max(v0.sum(), 1e-12)))
    if kappa < 1.0:
        geoms = shrink(cells, geoms, kappa)
    target = np.array([c.target for c in cells])
    r_eq = (target / (4.0 / 3.0 * np.pi)) ** (1.0 / 3.0)
    if COST_FORM == "normalised":
        for c, r in zip(cells, r_eq):
            c.scale2 = float(r) ** 2
    elif COST_FORM != "additive":
        raise ValueError(f"COST_FORM = {COST_FORM!r}; use 'additive' (the brief) or 'normalised'.")
    scale2 = np.array([c.scale2 for c in cells])
    split = float(np.exp(np.log(r_eq).mean()))
    two = r_eq.max() > 1.5 * r_eq.min()
    for c, r in zip(cells, r_eq):
        c.group = int(two and r < split)
    k = K_PAIR if two else K_SINGLE
    t1 = time.time()

    c0, nb, target, n_wide, n_clip = candidates(cells, gc, sup_c, k)
    for j in np.flatnonzero(target < np.array([c.target for c in cells])):
        # a clipped cell's nucleus is fitted to the cell it can actually become
        geoms[j] = _with_radius(geoms[j], (target[j] / (4.0 / 3.0 * np.pi)) ** (1.0 / 3.0))
    t2 = time.time()
    # equal weights, so every cell owns its own seed (the brief's start), but no larger than the
    # smallest cell's target-size weight: the brief's 0.6 x mean V* / mean slope put every free
    # shape past its candidate reach, where volume no longer answers to weight, the Hessian saw
    # only cell-cell faces (which move volume, never shed it), and an over-full start stalled at
    # 3 steps (measured: realised PACK 0.98 against a target of 0.80)
    # (normalised: every free shape at half its target size; equal, so each owns its seed too)
    w_g = (target / (4.0 / 3.0 * np.pi)) ** (2.0 / 3.0) / scale2
    w_eq = 0.6 * target.mean() / (2.0 * np.pi) if COST_FORM == "additive" else 0.5
    w0 = np.full(len(cells), min(w_eq, float(w_g.min())))
    res = solve_weights(c0, nb, target, gc.shape, gc.spacing,
                        lambda w: 2.0 * np.pi * scale2 ** 1.5 * np.sqrt(np.maximum(w, 1e-9)),
                        w0=w0, periodic=(False, True, True))
    del c0, nb
    # a solve that stopped short beyond twice the brief's acceptance (max(1%, 2 voxels)) is not a
    # scene: refuse it, so draw_flexible's retry draws another world instead of bundling it
    miss = np.abs(res["vol"] - target) - 2.0 * np.maximum(0.01 * target, 2.0 * gc.dv)
    if not res["converged"] and (miss > 0).any():
        j = int(np.argmax(miss))
        raise ValueError(
            f"partition solve did not converge ({res['steps']} steps): cell {j + 1} of "
            f"{len(cells)} has volume {res['vol'][j]:.0f} for a target of {target[j]:.0f} "
            f"(w {res['w'][j]:.4g}, target-size w {w_g[j]:.4g}). Re-draw the tile (draw_flexible "
            f"retries a ValueError), or set geometry.dropin.REACH higher if this repeats.")
    t3 = time.time()

    # the block at its own resolution, by the solve's own ownership rule
    gb = block_grid(shape, spacing)
    w = res["w"]
    labels[...] = evaluate(cells, w, gb, support=sup, k=k)
    owners = np.unique(labels[labels > 0])
    reach_block = []
    n_cut = 0
    for j, cell in enumerate(cells):
        # free shape at the solved weight wider than the tile: cut at +-P/2 by the minimum image
        hw = half_width(cell, max(min(w[j], cell.reach ** 2 * _w_guess(cell)), 0.0))
        n_cut += int(2.0 * max(hw[1], hw[2]) > min(gb.period[1], gb.period[2]))
    for n in owners:
        j = int(n) - 1
        cell, g = cells[j], geoms[j]
        # the territory lies inside both the free shape at w and the reach
        p = patch(gb, cell.centre, half_width(cell, min(w[j], cell.reach ** 2 * _w_guess(cell))))
        if p is None:
            continue
        f = scene.stamp_cell(tape, int(keep[j]), g, p["pts"], (slice(None),) * 3, cell.centre,
                             L=L, l_min=l_min, grow=1.0)
        ix = p["gather"]
        own = labels[ix] == n
        nuc_labels[ix] = np.where(own & f["nuc"], n, nuc_labels[ix])
        out["geoms"][n], out["centres_w"][n], out["fits"][n] = g, cell.centre, f["fit"]
        out["slices"][n] = tuple(slice(int(r[0]), int(r[-1]) + 1) for r in p["ranges"])
        reach_block.append(int(n))
    out["orphan_vox"] = _largest_piece_periodic(labels, nuc_labels)

    # every surviving territory's box in unwrapped block indices, from its own patch
    for n in reach_block:
        zs, ys, xs = out["slices"][n]
        zr, yr, xr = (np.arange(s.start, s.stop) for s in (zs, ys, xs))
        m = labels[np.ix_(zr, yr % ny, xr % nx)] == n
        if not m.any():
            continue
        iz, iy, ix_ = (np.flatnonzero(m.any(axis=ax)) for ax in ((1, 2), (0, 2), (0, 1)))
        out["info"]["boxes_uw"][n] = (slice(int(zr[iz[0]]), int(zr[iz[-1]]) + 1),
                                      slice(int(yr[iy[0]]), int(yr[iy[-1]]) + 1),
                                      slice(int(xr[ix_[0]]), int(xr[ix_[-1]]) + 1))
    t4 = time.time()

    err = np.abs(res["vol"] - target) / np.maximum(target, 1e-12)
    out["info"]["partition"] = dict(
        n_cells=len(cells), n_in_block=len(out["info"]["boxes_uw"]), kappa=kappa,
        pack_target=float(target.sum() / max(vol_c, 1e-12)),
        pack_realised=float(res["vol"].sum() / max(vol_c, 1e-12)),
        grid=tuple(gc.shape), h_lat=float(gc.spacing[1]), k=k, steps=res["steps"],
        polish_steps=res["polish_steps"], converged=res["converged"],
        err_median=float(np.median(err)), err_max=float(err.max()),
        vox_err_max=float((np.abs(res["vol"] - target) / gc.dv).max()),
        n_cut_at_period=n_cut, n_reach_widened=n_wide, n_target_clipped=n_clip,
        orphan_vox=out["orphan_vox"],
        t_cells=t1 - t0, t_candidates=t2 - t1, t_solve=t3 - t2, t_block=t4 - t3,
        weights=w, targets=target, volumes=res["vol"])
    return out
