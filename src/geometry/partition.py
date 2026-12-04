"""The volume-constrained partition: every cell gets exactly its target volume, the rest is matrix.

Ownership of a point x is the smallest weighted cost over the cells that may live there, plus a
matrix phase of cost m(x) (0 by default) and weight 0:

    L(x) = argmin_{j in J(x) + {matrix}} [ c_j(x) - w_j ]

c_j is the cell's shape cost (its free shape is {c_j <= w_j}); w_j is the one number per cell the
solver chooses. This is semi-discrete optimal transport with an extra phase: the dual
Phi(w) = sum_j w_j V*_j + int min_j (c_j - w_j) dx is concave in w with gradient V*_j - V_j(w), so
the weights that give every cell its target are unique up to degenerate cases, and exist whenever
the targets fit (PACK <= 1). Matrix is whatever no cell wants at its weight -- the interstitium is
not a gap left over by a packing that happened to stop, it is a declared fraction of the volume.

The solver is the damped Newton of Kitagawa, Merigot and Thibert: the Hessian dV_i/dw_j comes from
the voxel faces between owners (each face contributes cell volume / |jump of the cost margin across
it| / d, averaged over the d axes), the Newton direction from Jacobi-preconditioned CG, and every
step is guarded -- accepted only if no cell falls below a volume floor and the volume mismatch
drops. Simpler updates (scaled gradient, Rprop, diagonal Newton) stalled at 1-5% error on confluent
settings in the design-review prototype, and an unguarded fallback step emptied cells and let the
weights diverge. Volumes are counted in voxels, so a cell cannot be closer than about two voxels to
its target: that is the stopping floor, not a tolerance to tune.

A CELL INSIDE ITS TOLERANCE IS FINISHED: it neither drives the Newton step (dead band) nor counts
against the guard (excess mismatch). This departs from the design review's rule (full residual,
L1 guard), approved by Max on 2026-11-27 after measuring why that rule stalls. A cell's volume is a
staircase in its weight -- one 154-voxel round cell, nudged in weight, went 147, 148, 149, 153,
155 voxels -- so a cell cannot be put closer than its staircase allows, and every converged cell
keeps a sub-voxel residual. The full Newton step chases all of those residuals at once and knocks
in-tolerance cells over their next step: on 125 cells at PACK 0.5 with one cell 3.4 voxels short,
the full step raised the L1 mismatch from 67 to 119 voxels and pushed 13 cells out of tolerance,
the L1 guard rejected that and every halving of it, and the solve stopped. Over eleven 2D
settings: L1 guard 7/11 converged, excess guard 10/11, dead band + excess 11/11 (the remaining big
cells sit up to ~10 voxels off, still inside 0.2% of their target). Because the dead band leaves a
converged cell anywhere inside its tolerance, a short POLISH follows: full-residual Newton steps
that must keep every cell converged and lower the L1 mismatch (solve_weights docstring).


VOLUMES COUNTED IN VOXELS NEED GUARDS COUNTED IN VOXELS (2026-11-29, on 512 px legacy worlds whose
cells are mostly a few to a few dozen solve voxels): a cell below `resolve_voxels` has no floor
and does not decide convergence, a cell's last voxel is never protected, and a stall is first
handled -- emptied cells revived, saturated cells optionally clipped -- before the solve gives up
(solve_weights docstring). On the 17 solves that had failed in the smoke test this took 14 to an
accepted solve, among them every first attempt, and changed nothing on the 2D/3D unit settings.

Everything here is a pure function of (c0, nb, targets): the base costs c0[v, k] of the K candidate
cells nb[v, k] at every voxel v are computed ONCE (seeds and shapes are fixed during a solve), and
each Newton iteration is then a single argmin over K values per voxel. Building c0 is the caller's
job (a legacy star-shaped cost for the Phase 2 drop-in, the shape grammar later).

Departures from the design-review reference code, both required by the 3D block:
  * periodicity is per axis (x and y wrap on the tile period, z does not);
  * voxels may be anisotropic (z is 4x coarser), so a face contributes the voxel VOLUME, not h^d.
"""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator, cg

from geometry import kernels


def _periodic_axes(periodic, ndim):
    if isinstance(periodic, (bool, np.bool_)):
        return (bool(periodic),) * ndim
    periodic = tuple(bool(p) for p in periodic)
    if len(periodic) != ndim:
        raise ValueError(f"periodic has {len(periodic)} entries for a {ndim}-D grid. Give one bool "
                         f"per array axis, e.g. (False, True, True) for (z, y, x) with z open.")
    return periodic


def assign(c0, nb, w, n, dv):
    """One ownership pass. owner[v] is the winning cell id, -1 for matrix (cost 0, weight 0).
    Returns (owner, volumes) with volumes in the units of dv. Works in c0's precision: a float32
    c0 (the large 3D blocks) keeps the (V, K) temporaries at half the memory. The numba kernel
    (geometry.kernels) gives the same owners without the temporaries, ~50x faster."""
    if kernels.assign_owner is not None and c0.ndim == 2 and len(c0):
        owner = kernels.assign_owner(np.ascontiguousarray(c0),
                                     np.ascontiguousarray(nb, np.int32),
                                     np.asarray(w).astype(c0.dtype))
        vol = np.bincount(owner[owner >= 0], minlength=n).astype(np.float64) * dv
        return owner, vol
    v = c0 - w[np.maximum(nb, 0)].astype(c0.dtype, copy=False)
    v = np.where(nb >= 0, v, np.inf)
    k = np.argmin(v, axis=1)
    rows = np.arange(len(v))
    best = v[rows, k]
    owner = np.where(best < 0, nb[rows, k], -1)
    vol = np.bincount(owner[owner >= 0], minlength=n).astype(np.float64) * dv
    return owner, vol


def _margin_at(c0, nb, w, pix, cell):
    """c_cell(pix) - w_cell at each (pix, cell) pair; 0 for the matrix (cell = -1); NaN where the
    cell is not one of the voxel's candidates (then the face cannot be measured and is skipped)."""
    out = np.zeros(len(pix))
    m = cell >= 0
    if m.any():
        hit = nb[pix[m]] == cell[m, None]
        ok = hit.any(1)
        vals = np.full(int(m.sum()), np.nan)
        vals[ok] = c0[pix[m]][hit] - w[cell[m]][ok]
        out[m] = vals
    return out


def hessian(c0, nb, w, owner, shape, spacing, n, periodic=True):
    """H_ij = dV_i/dw_j from the faces between voxels of different owners.

    Across a face p -> q along axis a between owners i and j the margin
    delta = (c_i - w_i) - (c_j - w_j) changes by |delta(q) - delta(p)|; the face then adds
    voxel_volume / |delta(q) - delta(p)| / d. Each axis alone is an unbiased estimate of the
    interface integral of 1 / |grad delta|, so the d axes are averaged. Faces against the matrix
    (owner -1) only add to the diagonal: growing w_i there takes volume from nobody's weight.
    Returns (off-diagonal sparse, diagonal) with H = off + diag(diag); off has non-positive entries.
    """
    d = len(shape)
    per = _periodic_axes(periodic, d)
    dv = float(np.prod(spacing))
    if kernels.hessian_faces is not None and d in (2, 3):
        sh3 = (1,) * (3 - d) + tuple(int(x) for x in shape)
        pe3 = (False,) * (3 - d) + tuple(per)
        Ik, Jk, Vk, kind, bounds = kernels.hessian_faces(
            c0, np.ascontiguousarray(nb, np.int32), np.asarray(w, np.float64),
            np.asarray(owner, np.int64), sh3, pe3, dv, int(n), d)
        I, J, V = [], [], []
        diag_extra = np.zeros(n)
        for ax in range(3):
            seg = slice(int(bounds[ax]), int(bounds[ax + 1]))
            k = kind[seg]
            cc, mx = k == 1, k == 2
            I.append(Ik[seg][cc])
            J.append(Jk[seg][cc])
            V.append(Vk[seg][cc])
            if mx.any():
                diag_extra += np.bincount(Ik[seg][mx], weights=Vk[seg][mx], minlength=n)
        I, J, V = np.concatenate(I), np.concatenate(J), np.concatenate(V)
        off = sp.coo_matrix((-V, (I, J)), shape=(n, n)).tocsr()
        off = off + off.T
        diag = -np.asarray(off.sum(1)).ravel() + diag_extra
        return off, diag
    idx = np.arange(owner.size).reshape(shape)
    I, J, V = [], [], []
    diag_extra = np.zeros(n)
    for ax in range(d):
        if per[ax]:
            p_idx = idx.ravel()
            q_idx = np.roll(idx, -1, axis=ax).ravel()
        else:
            sl_p = [slice(None)] * d
            sl_q = [slice(None)] * d
            sl_p[ax] = slice(0, -1)
            sl_q[ax] = slice(1, None)
            p_idx = idx[tuple(sl_p)].ravel()
            q_idx = idx[tuple(sl_q)].ravel()
        i = owner[p_idx]
        j = owner[q_idx]
        diff = i != j
        p, q, i, j = p_idx[diff], q_idx[diff], i[diff], j[diff]
        if not len(p):
            continue
        dp = _margin_at(c0, nb, w, p, i) - _margin_at(c0, nb, w, p, j)
        dq = _margin_at(c0, nb, w, q, i) - _margin_at(c0, nb, w, q, j)
        g = np.abs(dq - dp)
        ok = np.isfinite(g) & (g > 1e-12)
        val = dv / g[ok] / d
        i, j = i[ok], j[ok]
        both = (i >= 0) & (j >= 0)
        I.append(i[both])
        J.append(j[both])
        V.append(val[both])
        one = ~both
        cell = np.where(i[one] >= 0, i[one], j[one])
        diag_extra += np.bincount(cell, weights=val[one], minlength=n)
    if I:
        I, J, V = np.concatenate(I), np.concatenate(J), np.concatenate(V)
    else:
        I = J = np.zeros(0, int)
        V = np.zeros(0)
    off = sp.coo_matrix((-V, (I, J)), shape=(n, n)).tocsr()
    off = off + off.T
    diag = -np.asarray(off.sum(1)).ravel() + diag_extra
    return off, diag


def _win_gap(c0, nb, w, cells, need=None):
    """For each cell in the mask `cells`: how far its weight must rise, the others held, before it
    wins `need[j]` more of the voxels it is a candidate on (1 when need is None): the need-th
    smallest of (its margin - the winning margin, the matrix's 0 included) over its candidate
    voxels it does not own. +inf for a cell with no such voxel; a cell with fewer than `need`
    gets the gap to win all of them."""
    n = len(w)
    m = c0 - w[np.maximum(nb, 0)].astype(c0.dtype, copy=False)
    m = np.where(nb >= 0, m, np.inf)
    best = np.minimum(m.min(axis=1), 0.0)
    rows, cols = np.nonzero(cells[np.maximum(nb, 0)] & (nb >= 0))
    gap = np.full(n, np.inf)
    g = np.asarray(m[rows, cols] - best[rows], np.float64)
    who = nb[rows, cols]
    if need is None:
        np.minimum.at(gap, who, g)
        return gap
    # a voxel the cell already wins has gap <= 0 and is not one it still has to win
    keep = g > 0
    g, who = g[keep], who[keep]
    order = np.lexsort((g, who))
    g, who = g[order], who[order]
    start = np.searchsorted(who, np.arange(n))
    count = np.bincount(who, minlength=n)
    for j in np.flatnonzero(cells & (count > 0)):
        k = int(min(max(int(need[j]), 1), count[j])) - 1
        gap[j] = g[start[j] + k]
    return gap


def _lose_gap(c0, nb, w, owner, cells, need):
    """For each cell in the mask `cells`: how far its weight must FALL, the others held, before it
    loses `need[j]` of the voxels it owns: the need-th smallest of (the best other margin there,
    the matrix's 0 included, minus its own) over its voxels. +inf for a cell that owns none; a cell
    owning fewer than `need` gets the gap to lose all of them."""
    n = len(w)
    gap = np.full(n, np.inf)
    vox = np.flatnonzero((owner >= 0) & cells[np.maximum(owner, 0)])
    if not len(vox):
        return gap
    m = c0[vox] - w[np.maximum(nb[vox], 0)].astype(c0.dtype, copy=False)
    m = np.where(nb[vox] >= 0, m, np.inf).astype(np.float64)
    own = nb[vox] == owner[vox, None]
    mine = np.where(own, m, np.inf).min(axis=1)
    other = np.minimum(np.where(own, np.inf, m).min(axis=1), 0.0)
    g, who = other - mine, owner[vox]
    order = np.lexsort((g, who))
    g, who = g[order], who[order]
    start = np.searchsorted(who, np.arange(n))
    count = np.bincount(who, minlength=n)
    for j in np.flatnonzero(cells & (count > 0)):
        k = int(min(max(int(need[j]), 1), count[j])) - 1
        gap[j] = g[start[j] + k]
    return gap


def solve_weights(c0, nb, target, shape, spacing, free_slope, w0=None, tol=2e-3, max_steps=100,
                  periodic=True, floor_voxels=2.0, guard="excess", deadband=True, polish=6,
                  resolve_voxels=8.0, revive=8, clip_saturated=False):
    """Damped, guarded Newton for the weights that give every cell its target volume.

    c0, nb: (V, K) base costs and candidate ids over EVERY voxel of the grid in raster order
    (c0 = +inf, or nb = -1, where a slot is empty). target: (n,) volumes in the units of
    prod(spacing). free_slope(w): dV/dw of an unconstrained cell, used to start and wherever a cell
    has no faces (2 pi sqrt(w) for a point-skeleton cell in 3D, pi in 2D).

    Start: equal weights (w = 0.6 x mean target / mean free slope), so every cell owns the voxels
    around its own seed. Starting from w proportional to the target left small cells empty and
    Newton could not bring them back.

    Converges when every cell is within max(tol x target, floor_voxels voxels) of its target; stops
    early when neither the Newton nor the preconditioned-gradient direction passes the guard and
    the stall handling below has nothing left to do (the voxel-discretisation floor). Then polishes
    (below). Returns a dict: w, owner, vol, steps (Newton iterations, polish and stall handling
    included), polish_steps, converged (every cell inside its tolerance), converged_resolved (every
    RESOLVED cell inside it), target (the targets actually solved for -- clipped where
    `clip_saturated` cut them), clipped (bool per cell), volume_clipped, unresolved (bool per
    cell), revived (number of revive rounds), err (max relative error against the ORIGINAL
    targets), history (guard mismatch per accepted step).

    A CELL BELOW `resolve_voxels` VOXELS IS NOT RESOLVED BY THIS GRID, and the guards must not
    pretend it is. Its volume is a staircase of whole voxels: at 512 px on the 1.3 um solve grid
    the legacy worlds put the median cell at 12-60 voxels and the smallest below one (region 10 of
    the 2026-11-29 smoke test: median 11.6, min 0.3), and a cell holding one voxel loses it to a
    neighbour at ANY step length -- at tau = 1/512 one such cell still emptied, so every step was
    refused and 11 of 17 failed solves stopped within 1-3 steps. So an unresolved cell has no
    floor, its ceiling is V* + resolve_voxels voxels rather than 2 V*, and `converged_resolved`
    leaves it out; it is still in the Newton step and the guard, and its fine-grid volume is the
    two-scale step's job (brief Phase 6). The floor itself is the brief's, half the smallest
    min(V0, V*), but taken only over resolved cells that start with at least 2 voxels, and a cell
    holding a single voxel may lose it (the same staircase); `revive` brings such a cell back.
    `revive`: on a stall, up to this many times, every cell that is empty and short of its target
    has its weight raised just past the margin at which it wins its best candidate voxel
    (`_win_gap`), every other short resolved cell to the weight at which it wins the voxels it
    lacks (others held), and the solve goes on. An empty cell has no faces, so Newton only sees its free
    slope, which moves it far too little to win anything back from a neighbour that took its seed;
    measured on the 23 captured 512 px smoke-test solves, an emptied cell with a target of 9-45
    voxels was what kept 7 of them from being accepted. 0 turns it off.
    `clip_saturated`: on a stall, a cell that is short of its target although its weight is past
    its farthest candidate's cost (it beats the matrix everywhere it may live, so it can only grow
    into other cells) gets its target cut to the volume it holds, and the solve goes on. Off by
    default: it changes the problem. The Phase 2 drop-in turns it on, because legacy seeds are
    locally over-full (dropin docstring).

    `guard` is the sufficient-decrease measure a step must lower by (1 - tau/4):
      "excess" -- sum max(0, |V* - V| - tolerance): cells already inside their tolerance do not
                  count (default).
      "l1"     -- sum |V* - V|, the design-review rule. Kept selectable for comparison; it stalls
                  3-4 voxels short on small round cells (module docstring).
    `deadband`: residuals of cells within deadband x their tolerance are zeroed in the Newton
    right-hand side (and the gradient fallback), so the step moves only the cells that still need
    it and their neighbours as far as the Hessian couples them. True = 1.0 (default), False = 0.
    Alone, with the L1 guard, it is worse than nothing (1/11 settings converged): the guard still
    counts the jitter the step does not try to remove. It belongs with "excess".
    `polish`: once converged, up to this many full-residual Newton steps, each accepted only if
    EVERY cell stays inside its tolerance and the L1 mismatch drops by (1 - tau/4); the first
    rejected step ends it. The dead band leaves a converged cell wherever it entered its
    tolerance -- up to 2 voxels, 1.3% of a 154-voxel lymphocyte -- and the median error sat at
    0.65% on one test setting (brief: <= 0.5%). Six polish steps brought the worst median of
    twelve settings to 0.40% for about 2x the solve time; three gave 0.47%. Polishing can never
    un-converge a solve, so it carries none of the L1 guard's stall risk. 0 turns it off.
    """
    if guard not in ("l1", "excess"):
        raise ValueError(f"guard must be 'excess' (default) or 'l1' (the design-review rule), "
                         f"got {guard!r}")
    target0 = np.asarray(target, np.float64)
    target = target0.copy()
    n = len(target)
    dv = float(np.prod(spacing))
    if w0 is None:
        w = np.full(n, 0.6 * target.mean() / max(float(np.mean(free_slope(np.ones(n)))), 1e-12))
    else:
        w = np.asarray(w0, np.float64).copy()
    tol_abs = np.maximum(tol * target, floor_voxels * dv)
    band = float(deadband) * tol_abs
    unresolved = target < resolve_voxels * dv
    clipped = np.zeros(n, bool)
    # A CELL PAST ITS FARTHEST CANDIDATE CAN SATURATE: once it owns every voxel it is a candidate
    # on, its volume stops answering to its weight, its faces all lie against voxels where it is
    # no candidate (an empty Hessian row), and the free-slope fallback moves it by ~10 when it
    # needs ~10^4. An accepted step that put a small cell there (it lowered the total excess) left
    # it at 4-8x its target with the solve stalled (review 2026-11-28: 3 of ~15 legacy worlds).
    # Two guards, both narrow: no step may grow a cell past max(2 V*, its current volume) (see
    # line_search), and an over-target cell with an empty row past its farthest candidate cost
    # is stepped back to just under that cost (see directions). The weight itself is NOT capped
    # there: in a confluent packing a uniform shift of all weights is the same partition, and a
    # cap broke four of six 2D settings.
    cmax = np.full(n, np.inf)
    if n:
        has = nb >= 0
        cm = np.full(n, -np.inf)
        np.maximum.at(cm, nb[has], np.asarray(c0[has], np.float64))
        cmax = np.where(np.isfinite(cm), cm, np.inf)

    def done(vol):
        return bool(np.all(np.abs(vol - target) <= tol_abs))

    def mismatch(vol):
        e = np.abs(target - vol)
        return float((np.maximum(e - tol_abs, 0.0) if guard == "excess" else e).sum())

    def directions(w, owner, rhs, vol):
        # the Newton direction, then the preconditioned gradient as the fallback
        off, diag = hessian(c0, nb, w, owner, shape, spacing, n, periodic)
        empty = diag < 1e-9
        diag = np.where(empty, free_slope(np.maximum(w, 1e-6)), diag) + 1e-9
        prec = LinearOperator((n, n), matvec=lambda x: x / diag)
        dw, _ = cg(off + sp.diags(diag), rhs, M=prec, maxiter=100)
        grad = rhs / diag
        # NO STEP LARGER THAN THE BIGGEST CELL: a weight past a cell's farthest candidate cost buys
        # nothing more from the matrix, and a group of saturated cells with only cell-cell faces
        # is a null direction of H that CG follows without bound -- three endothelial cells in a
        # 1.5 um wall reached w = 6.7e9 (their size: ~25), where the float32 margins c0 - w lose
        # every digit and the solve stalled (v4 Phase 3, 2026-11-29). So every component is
        # clipped to the largest cost range of any cell, max_j cmax_j. NOT each cell to its own
        # cmax_j (the first fix): from an equal start the small cells must follow the big ones'
        # rise, and per-cell clipping stalled test_partition_resolution's solve in 3 steps and
        # took the PACK 1 unit setting from 25 to 40 steps (2026-11-30; with the global bound:
        # converged, and 24).
        fin = cmax[np.isfinite(cmax)]
        lim = float(np.abs(fin).max()) if len(fin) else np.inf
        dw = np.clip(dw, -lim, lim)
        grad = np.clip(grad, -lim, lim)
        stuck = empty & (vol > target) & (w > cmax)
        if stuck.any():
            back = cmax - w - 1e-3 * (np.abs(cmax) + 1.0)
            dw = np.where(stuck, back, dw)
            grad = np.where(stuck, back, grad)
        return dw, grad

    def line_search(w_prev, v_prev, dirs, accept):
        # never an unguarded step: halve tau until every cell is above its volume floor, none has
        # grown past max(2 V*, V* + resolve_voxels voxels, its current volume), and `accept`
        # holds. A cell down to its last voxel has no floor for this step (see the docstring).
        ceil = np.maximum(np.maximum(2.0 * target, target + resolve_voxels * dv), v_prev)
        fl = np.where(v_prev <= dv, 0.0, floor)
        for direction in dirs:
            tau = 1.0
            for _ in range(10):
                w_new = w_prev + tau * direction
                o, v = assign(c0, nb, w_new, n, dv)
                if np.all(v >= fl) and np.all(v <= ceil) and accept(v, tau):
                    return w_new, o, v
                tau *= 0.5
        return None

    owner, vol = assign(c0, nb, w, n, dv)
    # the brief's floor, half the smallest min(V0, V*), taken over the resolved cells that start
    # with at least 2 voxels: one cell that starts empty used to set it to 0 and switch it off for
    # every cell, and one that starts with a single voxel set it to half a voxel, which no step can
    # respect (docstring). Every other cell is held to >= 0 only. (A per-cell floor,
    # 0.5 min(V0_j, V*_j), also works but is stricter: 32 steps instead of 25 at PACK 0.95.)
    m0 = np.minimum(vol, target)
    live = ~unresolved & (m0 >= 2.0 * dv)
    floor = np.where(live, 0.5 * float(m0[live].min()) if live.any() else 0.0, 0.0)
    g0 = mismatch(vol)
    history = [g0]
    steps = 0
    revived = 0

    while n and not done(vol) and steps < max_steps:
        steps += 1
        rhs = target - vol
        rhs = np.where(np.abs(rhs) <= band, 0.0, rhs)
        res = line_search(w, vol, directions(w, owner, rhs, vol),
                          lambda v, tau, g=g0: mismatch(v) <= (1.0 - tau / 4.0) * g)
        if res is None:
            # a stall: bring back cells that were pushed out, cut saturated cells to what they
            # hold, and go on; stop only when neither applies
            acted = False
            short = target - vol > tol_abs
            dead = (vol == 0) & short
            # a short cell the guarded step cannot move gets a lift of its own: raised, the others
            # held, to the weight at which it wins the voxels it lacks among its candidates. First
            # for a cell the Hessian cannot see (no face measurable on both sides): one
            # endothelial cell of a 160 px heart tile, 34 um^3 short in a one-voxel layer between
            # cells of weight 400-600, was offered 0.5 of the ~60 it needed. Then for every short
            # resolved cell: a 512 px flexible world stalled at 33 steps with 89 cells of 30-150
            # voxels 1.5-14% short, none saturated or faceless, each with 2-30x its target in
            # candidate voxels; lifted at each stall it converged in 83 steps (2026-11-30). The
            # lift only acts on a stall, so a solve that converges by Newton is unchanged.
            lift = short & ~dead & ~unresolved
            # and the mirror: a resolved cell OVER its target is lowered, the others held, to
            # the weight at which it gives up the voxels it holds too many -- mostly saturated
            # cells (past their farthest candidate's cost) that Newton cannot pull back through
            # the guard; 2 of 12 flexible tiles of a 160 px smoke run were re-drawn for one
            # (2026-11-30)
            drop = (vol - target > tol_abs) & ~unresolved
            if revived < revive and (dead | lift | drop).any():
                gap = _win_gap(c0, nb, w, dead)
                if lift.any():
                    gl = _win_gap(c0, nb, w, lift, need=np.ceil((target - vol) / dv))
                    gap = np.where(lift, gl, gap)
                if drop.any():
                    gd = _lose_gap(c0, nb, w, owner, drop, need=np.ceil((vol - target) / dv))
                    gap = np.where(drop, -gd, gap)
                up = (dead | lift | drop) & np.isfinite(gap)
                if up.any():
                    w = w.copy()
                    sgn = np.where(drop, -1.0, 1.0)[up]
                    w[up] += gap[up] * (1.0 + 1e-6) + sgn * 1e-6 * (np.abs(w[up]) + 1.0)
                    v_before = vol
                    owner, vol = assign(c0, nb, w, n, dv)
                    # the voxels a lifted cell wins come from its neighbours, which may now sit
                    # under the floor no step can then respect: their floor restarts at half
                    # what they hold, the brief's 1/2 min(V0, V*) with V0 taken here
                    fell = (vol < floor) & (vol < v_before)
                    floor = np.where(fell, 0.5 * vol, floor)
                    revived += 1
                    acted = True
            sat = (w > cmax) & (vol < target - tol_abs)
            if clip_saturated and sat.any():
                target[sat] = vol[sat]
                clipped |= sat
                tol_abs = np.maximum(tol * target, floor_voxels * dv)
                band = float(deadband) * tol_abs
                floor = np.minimum(floor, np.maximum(target - tol_abs, 0.0))
                acted = True
            if not acted:
                break
            g0 = mismatch(vol)
            history.append(g0)
            continue
        w, owner, vol = res
        g0 = mismatch(vol)
        history.append(g0)

    polished = 0
    if n and done(vol):
        l1 = float(np.abs(target - vol).sum())
        while polished < polish and steps < max_steps:
            steps += 1
            res = line_search(w, vol, directions(w, owner, target - vol, vol),
                              lambda v, tau, g=l1: done(v)
                              and float(np.abs(target - v).sum()) <= (1.0 - tau / 4.0) * g)
            if res is None:
                break
            w, owner, vol = res
            l1 = float(np.abs(target - vol).sum())
            polished += 1
    err = np.abs(vol - target0) / np.maximum(target0, 1e-30) if n else np.zeros(0)
    inside = np.abs(vol - target) <= tol_abs
    return dict(w=w, owner=owner, vol=vol, steps=steps, polish_steps=polished, converged=done(vol),
                converged_resolved=bool(np.all(inside | unresolved)), target=target,
                clipped=clipped, volume_clipped=float((target0 - target).sum()),
                unresolved=unresolved, revived=revived,
                err=float(err.max()) if n else 0.0, history=history)


class TopK:
    """The best candidate cells per voxel, kept PER POPULATION while cells are stamped one at a time.

    Each cell offers (flat voxel indices, base cost, ranking key, population); a voxel keeps, for
    every population g, the k[g] offers with the smallest key, and the candidate list is the union.
    The key is the margin the cell is expected to have there (base cost minus a first-guess
    weight). ONE list ranked across populations is wrong, and measurably so: in a confluent
    (PACK = 1) field with a few big cells among many small ones, the 12 best keys in the gaps
    between seeds were all small cells, the big cell that had to own those voxels was not a
    candidate, and the solver pushed a cluster of small cells' weights to ~6e9 trying to cover
    them (median volume error 8%, worst cell -96%). The brief's rule -- K nearest per population,
    union -- is what this implements. Deterministic: ties keep the earlier offer.
    """

    def __init__(self, n_vox, k, n_groups=None):
        ks = [int(k)] if np.isscalar(k) else [int(x) for x in k]
        if n_groups is not None and len(ks) == 1:
            ks = ks * int(n_groups)
        self.ks = ks
        self.nb = [np.full((n_vox, kk), -1, np.int32) for kk in ks]
        self.c0 = [np.full((n_vox, kk), np.inf, np.float32) for kk in ks]
        self.key = [np.full((n_vox, kk), np.inf, np.float32) for kk in ks]

    def offer(self, cell, flat, cost, key, group=0):
        flat = np.asarray(flat, np.int64)
        if not len(flat):
            return
        if not 0 <= group < len(self.ks):
            raise IndexError(f"population {group} but TopK was built for {len(self.ks)}; pass one "
                             f"k per population, e.g. TopK(n_vox, k=[6, 6]) for big + small cells.")
        kb, nb, cb = self.key[group], self.nb[group], self.c0[group]
        if kernels.topk_offer is not None:
            kernels.topk_offer(kb, nb, cb, int(cell), flat, np.asarray(cost, np.float32),
                               np.asarray(key, np.float32))
            return
        slot = np.argmax(kb[flat], axis=1)
        worst = kb[flat, slot]
        better = np.asarray(key, np.float32) < worst
        if not better.any():
            return
        f, s = flat[better], slot[better]
        nb[f, s] = cell
        cb[f, s] = np.asarray(cost, np.float32)[better]
        kb[f, s] = np.asarray(key, np.float32)[better]

    def arrays(self, dtype=np.float64):
        """(c0, nb) for solve_weights; empty slots carry c0 = +inf (offer writes a slot's cost and
        id together, so an empty slot still holds its initial inf). float32 halves the memory of a
        3D block (1.2M voxels x 20 candidates: 96 MB instead of 192) at a cost resolution of ~1e-7
        relative, far below one voxel's worth of weight. CONSUMES the TopK: its buffers are handed
        over or freed as they are joined, so a 512 px solve grid does not hold them twice."""
        self.key = None
        if len(self.nb) == 1:
            nb, c0 = self.nb[0], self.c0[0]
        else:
            nb = np.concatenate(self.nb, axis=1)
            self.nb = None
            c0 = np.concatenate(self.c0, axis=1)
        self.nb = self.c0 = None
        return c0.astype(dtype, copy=False), nb
