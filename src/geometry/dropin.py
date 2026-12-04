"""The cells as the partition sees them: their cost on a grid, where each may live, and the grids
the solve and the render block are evaluated on. (The module began as the Phase 2 drop-in that
packed legacy seeds; that path and the legacy seeding are gone, 2026-11-29, and the v4 scene --
geometry.scene_v4 -- builds its cells here. The name stays to keep imports stable.)

THE COST IS THE CELL'S SHAPE GRAMMAR (geometry.shape.GrammarCell, Phase 4, 2026-12-04): a
skeleton swept by a stretched star shape, soft-unioned with its processes, stripped of its size
-- the free shape {c_j <= w} grows with the weight. A point-skeleton cell without processes is
exactly the star cell this module costed before (rho / r_hat(phi))^2.

THE CANDIDATE RULE IS PART OF THE OWNERSHIP RULE (`candidates`): a cell is a candidate out to its
reach (no compartment, tissue mask or wall enters -- compartments say where cells are born, not
where they may go), and in each voxel's top-k per size class; every grid is evaluated by that same rule (`evaluate`), so coarse and fine differ only by
sampling.

Grids are unit-agnostic (geometry.domain builds them in um); `Grid.period` is per array axis,
None for the open z.
"""
from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from geometry import kernels
from geometry import shape as S
from geometry.partition import TopK, assign

# candidates per voxel: one list, or one per size class when the radii span more than 1.5x (a
# single list ranked across sizes starves the big cells -- see geometry.partition.TopK)
K_SINGLE = 16
K_PAIR = (10, 10)
# a voxel is offered to a cell out to twice its guessed free shape (d <= 2 at the target weight):
# a squeezed cell takes its volume where its neighbours leave room
REACH = 2.0
# the coarse lateral step is the finest of 1, 2, 4 block voxels that keeps the slab under this
VOX_BUDGET = 1.2e6
# a cell below this many coarse voxels is not resolved by the solve grid: no volume floor, and it
# does not decide whether a solve is accepted (geometry.partition.solve_weights). At 512 px the
# legacy worlds put 85-100% of cells below the brief's R_eq >= 4 h_c and their median at 12-60
# coarse voxels (smoke test, 2026-11-29)
RESOLVE_VOXELS = 8.0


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


def coarse_grid(shape, spacing, slab, budget=VOX_BUDGET, step=None):
    """The solve grid: one block plane in z (z is already 4x coarser) through the whole slab, and
    the finest lateral step of 1, 2 or 4 tile voxels that fits the budget (the coarsest if none
    does) -- or `step` itself when given. Centred on the block, so for an even plane count its
    planes coincide with the block's."""
    nz, ny, nx = shape
    sz, sy, sx = spacing
    Nz = max(int(np.ceil(float(slab) / sz)), 1)
    h = 4
    for cand in ((int(step),) if step is not None else (1, 2, 4)):
        if ny % cand == 0 and nx % cand == 0 and (
                step is not None or Nz * (ny // cand) * (nx // cand) <= budget):
            h = cand
            break
    return Grid(shape=(Nz, ny // h, nx // h), spacing=(sz, h * sy, h * sx),
                origin=(-(Nz - 1) / 2.0 * sz, -(ny - h) / 2.0 * sy, -(nx - h) / 2.0 * sx),
                period=(None, ny * sy, nx * sx))


def tube_cell_chart(key, at, s0, th0, rho0, d0, t0, ec0, er0):
    """A tube-wall cell's chart: the tube's coordinates at its seed -- arc length s0, angle th0,
    radius rho0, depth d0 = rho0 - r(s0) -- with the axial, circumferential and radial unit
    vectors there, and `at`, pts -> (s, theta, d) of the tube anywhere (NaN where the chart does
    not reach). `key` names the tube, so a grid's precomputed chart (chart fields) can stand in
    for `at`."""
    return dict(key=key, at=at, s0=float(s0), th0=float(th0), rho0=float(rho0), d0=float(d0),
                T0=np.asarray(t0, np.float64), C0=np.asarray(ec0, np.float64),
                E0=np.asarray(er0, np.float64))


def developed(cell, s, th, d):
    """World points that stand in, for a tube-wall cell, for points of tube coordinates (s, theta,
    d): its seed plus the DEVELOPED displacement (s - s0) t0 + rho0 wrap(theta - th0) e_c0 + (d -
    d0) e_r0 -- the wall unrolled flat about the seed. A shape straight in it wraps around the
    vessel in the world: a circumferential smooth muscle cell follows the ring, a flat endothelial
    cell the curve of its lumen. Exact at the seed's radius, stretched by rho / rho0 off it; the
    depth d (not rho) makes a wobbling lumen's layers flat too. NaN coordinates (beyond the chart)
    stay NaN, which the cost turns into +inf."""
    ch = cell.chart
    dth = np.mod(np.asarray(th, np.float64) - ch["th0"] + np.pi, 2.0 * np.pi) - np.pi
    D = (np.asarray(s, np.float64) - ch["s0"])[:, None] * ch["T0"] \
        + (ch["rho0"] * dth)[:, None] * ch["C0"] \
        + (np.asarray(d, np.float64) - ch["d0"])[:, None] * ch["E0"]
    return (np.asarray(cell.centre, np.float64) + D).astype(np.float32)


def _extent_along(cell, w, v):
    """How far the body's free shape {c_body <= w} reaches from its centre along the world unit
    direction v, both ways: the skeleton's reach plus the swept ellipsoid's support (the wobble at
    its largest). A wall cell's processes are not included (none of the vessel archetypes has
    any)."""
    vb = np.asarray(cell.rot, float).T @ np.asarray(v, float)
    e = S.body_half_axes(cell, w)
    return float(np.abs(S._skeleton_points(cell) @ vb).max() + np.sqrt(((vb * e) ** 2).sum()))


def _dev_extent(cell, w):
    """How far along the tube (Es), round it (Ec, arc length at the seed's radius) and across it
    (Ed) a wall cell's free shape {c <= w} reaches in its developed coordinates: its extent along
    t0, e_c0 and e_r0 -- the same bound the straight box takes along the world axes."""
    ch = cell.chart
    return tuple(_extent_along(cell, w, ch[k]) for k in ("T0", "C0", "E0"))


def _charted_cost(cell, s, th, d, w=None):
    """A wall cell's cost on its developed displacement; +inf beyond the chart (NaN) and -- when
    w is given -- wherever the developed displacement leaves the box of {c <= w} (_dev_extent),
    which is decided on the cheap coordinates before the full cost is evaluated."""
    out = np.full(len(s), np.inf, np.float32)
    s = np.asarray(s, np.float32)
    d = np.asarray(d, np.float32)
    ch = cell.chart
    ok = np.isfinite(s) & np.isfinite(d)
    if w is not None:
        es, ec, ed = _dev_extent(cell, w)
        ok &= (np.abs(s - np.float32(ch["s0"])) <= es) & (np.abs(d - np.float32(ch["d0"])) <= ed)
        th = np.asarray(th, np.float32)
        dth = np.mod(th - np.float32(ch["th0"]) + np.float32(np.pi), np.float32(2.0 * np.pi)) \
            - np.float32(np.pi)
        ok &= np.abs(dth) * np.float32(ch["rho0"]) <= ec
    idx = np.flatnonzero(ok)
    if len(idx):
        c = np.asarray(S.cost(cell, developed(cell, s[idx], np.asarray(th)[idx], d[idx]),
                              w_cut=w), np.float32)
        out[idx] = np.where(np.isfinite(c), c, np.float32(np.inf))
    return out


def cell_cost(cell, pts_xyz, w_cut=None):
    """The cell's grammar cost c(x) at world points (..., 3) (x, y, z) (geometry.shape.cost; its
    processes exact up to w_cut) -- for a tube-wall cell (cell.chart) on the developed displacement
    instead of the straight one. Minimum image is the caller's job (patch() hands out unwrapped
    coordinates; a chart wraps on its own)."""
    if cell.chart is None:
        return S.cost(cell, pts_xyz, w_cut=w_cut)
    p = np.asarray(pts_xyz, np.float64)
    s, th, d = cell.chart["at"](p.reshape(-1, 3))
    return _charted_cost(cell, s, th, d).reshape(p.shape[:-1])


def _straight_half_width(cell, w):
    """(x, y, z) half-widths of the straight free shape {c <= w}, processes included."""
    return S.half_width(cell, w)


# a wall cell's world box: slack for the tube's own bend over the cell's length, um
_CHART_BOX_PAD_UM = 2.0


def half_width(cell, w):
    """World half-widths (z, y, x) of the box around the free shape {c <= w}. A tube-wall cell's
    is bounded in its developed coordinates (_dev_extent: Es along the tube, Ec round it, Ed
    across): it reaches Es |t0_a| along the tube, and across it the points rho e_r(theta) - rho0
    e_r0 for theta within Ec / rho0 of its own (at most half a turn) and rho within rho0 +- Ed --
    sampled, exact for a straight tube -- plus _CHART_BOX_PAD_UM for the tube's own bend. The
    straight box scaled up by the curvature (2026-11-30, first version) spanned the whole period
    for a smooth muscle cell and cost 46 of a heart frame's 87 s."""
    hw = _straight_half_width(cell, w)
    if cell.chart is not None:
        es, ec, ed = _dev_extent(cell, w)
        ch = cell.chart
        r0 = max(float(ch["rho0"]), 1e-3)
        a = min(ec / r0, np.pi)
        th = np.linspace(-a, a, 33)
        rho = np.array([max(r0 - ed, 0.0), r0 + ed])
        E0, C0 = np.asarray(ch["E0"], float), np.asarray(ch["C0"], float)
        v = rho[:, None, None] * (np.cos(th)[None, :, None] * E0 + np.sin(th)[None, :, None] * C0) \
            - r0 * E0
        hw = es * np.abs(np.asarray(ch["T0"], float)) + np.abs(v).reshape(-1, 3).max(0) \
            + _CHART_BOX_PAD_UM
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


def _box(grid, centre_xyz, hw_zyx):
    """patch()'s index box without its points: (lo, count) per axis (z, y, x), unwrapped, by
    patch()'s own rule; None if the box misses the grid."""
    c_zyx = np.asarray(centre_xyz, float)[::-1]
    lo_a, cnt_a = [], []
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
            lo, hi = ic - n // 2, ic - n // 2 + n
        lo_a.append(lo)
        cnt_a.append(hi - lo)
    return np.array(lo_a, np.int64), np.array(cnt_a, np.int64)


def _w_guess(cell):
    """The weight of the cell's free shape at the volume its candidate region is sized for."""
    v = cell.target if cell.key_target is None else cell.key_target
    return S.weight_for_volume(cell, v)


def _region_cost(cell, pts, flat, charts, w_box=None):
    """A cell's cost at a box's points: straight, or -- a tube-wall cell -- on its chart, read off
    the grid's precomputed chart field (charts[key] = (s, theta, d) flat over the grid) when there
    is one, else evaluated at the points. `w_box` is the weight the points were gathered for; the
    processes are exact up to it."""
    if cell.chart is not None and charts is not None and cell.chart["key"] in charts:
        s, th, d = charts[cell.chart["key"]]
        return np.ascontiguousarray(_charted_cost(cell, s[flat], th[flat], d[flat], w=w_box),
                                    np.float32)
    return np.ascontiguousarray(np.asarray(cell_cost(cell, pts, w_cut=w_box), np.float32).ravel())


def _box_pts(grid, box):
    return kernels.box_points(box[0], box[1], np.asarray(grid.origin, np.float64),
                              np.asarray(grid.spacing, np.float64),
                              np.asarray(grid.shape, np.int64))


def region_points(cell, grid, W):
    """The grid points a cell's free shape {c <= W} can cover, as (pts (n, 3) float32 x, y, z
    unwrapped about the cell, flat (n,) int64), or None if none lies on the grid: the box round
    the whole shape -- or, for a straight cell with processes, the box round its BODY plus one
    small box round each process segment, deduplicated, so a neuron's 100 um arbor costs its
    segments' voxels instead of the 100 um cube round them. A tree spanning more than the period
    keeps the first image of a voxel."""
    segs = getattr(cell, "segs", None)
    if segs is None or cell.chart is not None:
        box = _box(grid, cell.centre, half_width(cell, W))
        if box is None:
            return None
        pts, flat = _box_pts(grid, box)
        return pts.reshape(-1, 3), flat
    boxes = [_box(grid, cell.centre, S.body_half_width(cell, W)[::-1])]
    lo, hi = S.segment_boxes(cell, W)
    for l, h in zip(lo, hi):
        boxes.append(_box(grid, 0.5 * (l + h), (0.5 * (h - l))[::-1]))
    parts = [_box_pts(grid, b) for b in boxes if b is not None]
    if not parts:
        return None
    pts = np.concatenate([q.reshape(-1, 3) for q, _ in parts])
    flat = np.concatenate([f for _, f in parts])
    flat, first = np.unique(flat, return_index=True)
    return pts[first], flat


def _offer_region(cell, grid, reach, charts=None):
    """Where a cell is a candidate, as (flat index, cost) -- or None if its box misses the grid:
    the voxels with cost <= reach^2 x w_guess. No compartment, tissue mask or wall enters: glass,
    lumens and the neighbouring tissue are all open to the cell, and only its shape and its
    neighbours stop it. `charts` ({tube key: (s, theta, d) flat over this grid},
    geometry.compartments.chart_fields) lets a tube-wall cell read its chart off the grid."""
    if kernels.box_points is None:
        raise ImportError("geometry.dropin needs numba (geometry.kernels.box_points) to offer the "
                          "grammar cells' regions. Install it: conda install -n synmac numba")
    W = reach ** 2 * _w_guess(cell)
    r = region_points(cell, grid, W)
    if r is None:
        return None
    pts, flat = r
    c = _region_cost(cell, pts, flat, charts, w_box=W)
    return kernels.region_select(c, flat, np.float32(W))


def candidates(cells, grid, k, charts=None):
    """(c0, nb) over every voxel of the solve grid: each cell offered the voxels within its
    reach (cost <= reach^2 x its target-size weight w_g), every voxel keeping the k best
    per size class by c - w_g (geometry.partition.TopK).

    THE CANDIDATE RULE IS PART OF THE OWNERSHIP RULE, not an acceleration: wherever a cell's reach
    or a voxel's top-k binds at the solution, an argmin over ALL cells gives a different cell
    there. Measured on legacy worlds, re-evaluating the solved weights without it put cells up to
    30% off target on the solve grid itself (and +1776% under the additive cost on random seeds).
    So every grid is evaluated with this same rule (`evaluate`), and coarse vs fine differs only
    by sampling.

    The reach WIDENS PER CELL, REACH -> 3 -> 4, until the voxels it covers hold 1.5x the cell's
    target: a cell cut off by the slab's open z face otherwise has fewer
    candidate voxels than volume to place and cannot converge (measured: one cell of 69 at 77% of
    its target). A cell still short at 4x gets its target cut to 2/3 of what it can reach -- the
    only place the partition changes a target cell by cell. Each cell's reach is stored on it for
    `evaluate`. `charts` (geometry.compartments.chart_fields on this grid) serves the tube-wall cells' charts. Returns (c0, nb, targets, n_widened, n_clipped)."""
    top = TopK(int(np.prod(grid.shape)), k)
    targets = np.array([c.target for c in cells], float)
    n_wide = n_clip = 0
    for j, cell in enumerate(cells):
        for reach in (REACH, 1.5 * REACH, 2.0 * REACH):
            r = _offer_region(cell, grid, reach, charts)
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


def start_weights(cells, w_g, period_xy):
    """The solve's starting weights: w0_j = min(w_g_j, 0.5 x min over the other seeds k of
    c_j(x_k)), minimum image across the lateral period (period_xy = (P_x, P_y)).

    EVERY CELL STILL OWNS ITS OWN SEED, the reason the brief starts from equal weights: at x_j a
    cell's margin is -w_j <= 0, and a neighbour k's margin there is c_k(x_j) - w_k >= c_k(x_j)/2
    > 0. But a cell with room around it starts at its own target size instead of the smallest
    cell's. The equal start capped at min(w_g) (Phase 2) started a 200-voxel cell of a dense
    512 px region at 2-9 voxels and the smallest cells at a fraction of one; the Newton step that
    had to grow the big cells emptied single-voxel cells at every step length, and 11 of the 17
    solves that failed in the 2026-11-29 smoke test stopped within 1-3 steps (fix A, approved by
    Max the same day). Crowded cells still start small: the start is limited by the nearest seed,
    and legacy seeds do not know cell sizes."""
    n = len(cells)
    w0 = np.array(w_g, float).copy()
    if n < 2:
        return w0
    xyz = np.array([c.centre for c in cells], float)
    px, py = float(period_xy[0]), float(period_xy[1])
    zlo = float(xyz[:, 2].min())
    zspan = float(xyz[:, 2].max()) - zlo
    # z is open: a box four times the seed span never wraps a pair within a cell's reach
    pts = np.stack([np.mod(xyz[:, 0], px), np.mod(xyz[:, 1], py), xyz[:, 2] - zlo], 1)
    tree = cKDTree(pts, boxsize=[px, py, 4.0 * zspan + 1.0])
    for j, c in enumerate(cells):
        # only seeds inside the free shape at 2 w_g can pull w0 below w_g
        near = [k for k in tree.query_ball_point(pts[j], float(np.max(half_width(c, 2.0 * w_g[j]))))
                if k != j]
        if not near:
            continue
        d = xyz[near] - xyz[j]
        d[:, 0] -= px * np.round(d[:, 0] / px)
        d[:, 1] -= py * np.round(d[:, 1] / py)
        w0[j] = min(w0[j], 0.5 * float(np.min(cell_cost(c, (xyz[j] + d).astype(np.float32)))))
    return w0


def evaluate(cells, w, grid, k=K_SINGLE, charts=None):
    """Ownership on ANY grid from solved weights, by the solve's own rule: each cell offered at
    its stored reach, top-k per size class by c - w_g, then argmin of c - w with
    matrix at 0 (geometry.partition.assign). Labels are cell index + 1. Weights solved on one grid
    are evaluated on another this way -- the two-scale idea; test_partition_resolution measures
    what it costs in volume. `k` must be the solve's (K_PAIR or K_SINGLE)."""
    top = TopK(int(np.prod(grid.shape)), k)
    for j, cell in enumerate(cells):
        r = _offer_region(cell, grid, cell.reach, charts)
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


