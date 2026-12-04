"""v4 Stage 1: the tissue as compartments filled by recipe and packed to exact volumes.

The scene is built in this order, every step a deterministic function of (theta, seed):
  1. the domain: the render block is the lateral period (geometry.domain), the solve runs on a
     slab thick enough for every cell that can reach the section;
  2. compartments (geometry.compartments): glass, tube lumens and wall layers, lobules and septa,
     bundles, the background -- signed distances in um, a priority map, a frame per point;
  3. cells (geometry.seeding): every compartment a SPAWN FIELD whose edge may be soft (Recipe
     .BORDER_UM), counts from volume, soft births from a fixed candidate pool, each TYPE's own
     arrangement (random / lattice / ring, CellPlacement), targets that sum to PACK |C|;
  4. the partition (geometry.partition through geometry.dropin's candidate machinery). THE CELLS
     ARE FREE (Max, 2026-11-30): a compartment says where a cell is born, not where it may go, so
     every cell competes for space with every other -- glass and lumens included -- and a
     boundary between tissues is drawn by their cells -- a vessel's lumen edge and the line
     between its endothelium and its media too: no kind is a wall (Max, 2026-12-02). Two
     centroidal relaxations for the random and ring types (each by
     its ORDER), a fresh final solve, and the endomysial sheath (geometry.matrix) -- targets
     inflated and corrected until the cells hold PACK once it is carved (sheath_solve); the
     realised PACK per compartment is reported (realised_pack);
  5. the render block evaluated by the same ownership rule, nuclei stamped per cell from a
     per-cell tape keyed by the cell's structural key.

Speed (2026-11-30): the ownership pass, the Hessian's face sweep, the sheath's interface distance
and the candidate bookkeeping run as numba kernels (geometry.kernels) that reproduce the numpy
expressions bit for bit; a re-solve of unmoved cells reuses its candidate arrays; a solve's
candidate arrays are freed before the next set is built. A 160 px heart frame went from 4 min to
about 35 s, a 512 px one from 66 min to about 4 min.

It returns the build_scene contract (labels, nuc_labels, types, info) that render_agents, the
section, the artifacts, the image and the labels read. Cells are still the legacy star shapes
(the Phase 4 grammar replaces them); everything here is in um and converted to lateral voxels
only for the star-shape stamp, whose geometry is in voxels.
"""
import dataclasses
import time

import numpy as np

import config as cfg
import scene
from geometry import compartments as C
from geometry import domain as D
from geometry import dropin, matrix, partition, seeding
from geometry import shape as S
from geometry.rng import rng_for

# the cells' spherical-harmonic order, as the legacy tape draws them (scene.n_sh(4, 2) = 21)
L_SH, L_MIN_SH = 4, 2
# the period never grows past this many tile edges laterally: the brief's P >= 2 x the largest
# cell diameter would put a 15-elongation, 15 um legacy cell in a 1184 px period around a 160 px
# tile (55x the pixels). A cell longer than P / 2 is cut at the wrap and counted
# (info["partition"]["n_cut_at_period"]). VERIFY with Max: the cap is not in the brief.
PERIOD_MAX_TILES = 2.0
# the solve slab: the block plus this many long semi-axes of the biggest cell (99th percentile
# volume of its type) above and below, as if any cell could stand on end. Trimming it to the
# seeded cells' own orientations (the largest z half-height of any cell that can reach the
# section) was tried on 2026-11-30 and dropped: one steep cell among hundreds sets that height,
# and the slab shrank by 2 of 142 planes on a heart tile and by none on two flexible worlds
SLAB_REACH = 1.5
# the 99th percentile cell of a type sets the sizes the period and the slab must hold
Z99 = 2.326
# centroidal relaxation (brief: n_L = 2 steps at a loose 3% tolerance)
N_RELAX = 2
RELAX_TOL = 0.03
# how far a relaxed seed's stray out of its compartment is measured, um
CLAMP_REACH_UM = 40.0
# DISPLAY ONLY (notebooks/v4_geometry.ipynb): keep the solve grid's arrays in info['solve'] --
# the coarse priority map, the solved and the carved owner, the grid and the seeds. Off in
# generation: they are the size of the solve slab
KEEP_SOLVE = False
# the sheath re-solve (sheath_solve): at most this many solves, until every compartment's cells
# hold their targets to within this share once the sheath is carved
SHEATH_ITERS = 3
SHEATH_TOL = 0.01
# no compartment's cells + sheath are inflated past this share of its volume. At 0.99 (the first
# cap) the inflated solve failed on two heart tiles packed to it -- 180 cells off target on one --
# so a compartment whose recipe cannot hold its cells and their sheath is packed to 0.95 and
# reports the shortfall (info['partition']['pack'], 'sheath_capped_frac')
SHEATH_CAP = 0.95


def type_long_semi_axis_um(CellTypes, um_per_vox):
    """How far the 99th-percentile cell of each type reaches from its centre, um: its body's long
    semi-axis or its processes' farthest tip (geometry.shape.type_reach_um), whichever is
    farther."""
    mu, sigma, elong, names = seeding.type_volumes(CellTypes, um_per_vox)
    v99 = np.asarray(mu) * np.exp(Z99 * np.asarray(sigma) - 0.5 * np.asarray(sigma) ** 2)
    return np.array([S.type_reach_um(CellTypes[nm].Geometry,
                                     getattr(CellTypes[nm], "Processes", None), float(v))
                     for nm, v in zip(names, v99)])


def period_px_for(world, tile_px, um_per_vox=cfg.UM_PER_VOX):
    """The lateral period of a world's render block, px: max(tile, 2 x the biggest cell's
    diameter), a multiple of 32, capped at PERIOD_MAX_TILES tiles (see there)."""
    semi = type_long_semi_axis_um(world["TYPES"], um_per_vox)
    p = D.period_px(tile_px, 2.0 * float(semi.max()) if len(semi) else 0.0, um_per_vox)
    cap = int(32 * np.floor(PERIOD_MAX_TILES * tile_px / 32.0))
    return int(min(p, max(cap, tile_px)))


def cell_tape(seed, keys, tape, n_ch):
    """Every cell's own frozen draws, addressed by its structural key: the spherical-harmonic
    coefficients of its body and nucleus (sh, sh2), the nucleus offset direction and magnitude,
    and its expression spread per channel (z_expr) -- the rows the legacy tape held per candidate,
    now keyed so a cell keeps its shape when theta adds or removes others. Row n - 1 is cell n.
    The block textures (texture_noise, gate_noise) are the main tape's."""
    n = len(keys)
    n_lm = scene.n_sh(L_SH, L_MIN_SH)
    sh = np.zeros((n, n_lm))
    sh2 = np.zeros((n, n_lm))
    offdir = np.zeros((n, 3))
    offmag = np.zeros(n)
    zexpr = np.zeros((n, max(int(n_ch), 1)))
    for j, key in enumerate(keys):
        r = rng_for(seed, "shapes", *key)
        sh[j] = r.standard_normal(n_lm)
        sh2[j] = r.standard_normal(n_lm)
        v = r.standard_normal(3)
        offdir[j] = v / max(float(np.linalg.norm(v)), 1e-12)
        offmag[j] = r.random()
        zexpr[j] = rng_for(seed, "geometry_v4", "expr", *key).standard_normal(zexpr.shape[1])
    return scene.TapeDict(sh=sh, sh2=sh2, u_offdir=offdir, u_offmag=offmag, z_expr=zexpr,
                          texture_noise=tape["texture_noise"], gate_noise=tape["gate_noise"],
                          seed=tape.seed)


def cell_geometry_v4(base, angles, v_star_um3, z_nf, TG, um_per_vox):
    """One cell's CellGeometry from its v4 draws: RADIUS is the equivalent-sphere radius of its
    target volume in lateral voxels (a record of THIS cell, so its P bounds are widened, never
    clipped -- clipping would break sum V* = PACK |C|), the nucleus fraction jittered as legacy
    did, the orientation from geometry.seeding.orient. Every grammar knob (CAPS, FLAT, NUC_POS
    ...) is the type's."""
    r = float((3.0 * max(float(v_star_um3), 1e-12) / (4.0 * np.pi)) ** (1.0 / 3.0) / um_per_vox)
    # the jitter is clipped to the CLASS bounds: a lymphocyte archetype's 0.86 is above the legacy
    # 0.8 the flexible prior draws inside, and must not be cut to it
    nf = float(np.clip(base.NUC_FRAC.v * np.exp(TG.NUC_FRAC_SIGMA.v * float(z_nf)),
                       float(base.NUC_FRAC.lo), float(base.NUC_FRAC.hi)))
    # the nucleus fit is clipped to the CLASS bounds, not the legacy 0.3 floor: a flat cell (ELONG
    # 0.15) needs a nucleus flatter than 0.3 to fit, and the floor pushed it through the membrane
    # (review 2026-11-30: 12% of the heart's endothelial nuclei)
    ne = float(np.clip(scene.nuc_elong_fit(base.NUC_ELONG.v, base.ELONG.v, nf),
                       float(base.NUC_ELONG.lo), float(base.NUC_ELONG.hi)))
    R = dataclasses.replace(base.RADIUS, v=r, lo=min(float(base.RADIUS.lo), r),
                            hi=max(float(base.RADIUS.hi), r))
    pol, az, roll = (float(a) for a in angles)
    return dataclasses.replace(base, RADIUS=R, NUC_FRAC=nf, NUC_ELONG=ne, POLAR_DEG=pol,
                               AZIM_DEG=az, ROLL_DEG=roll)


def mix_of(comps, CellTypes, compositions=None, fractions=None):
    """{cid: type weights in CellTypes order} for every cellular compartment whose recipe names no
    Mix: the world's composition row for the compartment's context (config.KIND_TO_CONTEXT; the
    background row for kinds it does not list), else the world's Fractions -- so a flexible world
    keeps the per-context type shares its prior drew."""
    names = list(CellTypes)
    out = {}
    for c in comps:
        if c.recipe is None or c.recipe.Mix:
            continue
        w = None
        if compositions is not None:
            ctxs = list(compositions["contexts"])
            name = cfg.KIND_TO_CONTEXT.get(c.kind, "background")
            row = np.asarray(compositions["pi"], float)[ctxs.index(name if name in ctxs
                                                                   else "background")]
            order = list(compositions["type_order"])
            w = np.array([row[order.index(nm)] if nm in order else 0.0 for nm in names])
        elif fractions is not None:
            w = np.array([float(getattr(f, "v", f)) for f in fractions], float)
        if w is not None and w.sum() > 0:
            out[c.cid] = w / w.sum()
    return out


def align_of(comps, ARCH):
    """{cid: the architecture's pull toward e1}: ARCH.ALIGN everywhere, times the structure's own
    ALIGN inside a bundle or a tube (legacy's g_align x s_align; the type's ALIGN and the frame's
    coherence S are applied by geometry.seeding)."""
    g = float(ARCH.ALIGN.v) if ARCH is not None else 0.0
    out = {}
    for c in comps:
        a = g
        if c.key and c.key[0] in ("bundle", "tube") and len(c.key) > 1:
            st = ARCH.Structures[int(c.key[1])]
            a = g * float(st.ALIGN.v)
        out[c.cid] = a
    return out


def grammar_cells(seed, seeds, CellTypes, ctape, geoms, kappa, um_per_vox, L=L_SH,
                  l_min=L_MIN_SH):
    """The partition's view of every cell (geometry.shape.GrammarCell, in um): centre, frame, the
    shape grammar of its type -- skeleton, metric, wobble from its own harmonics, its processes
    grown under its structural key, its nucleus -- its target, and the full (beta = 1) volume its
    candidate region and its shape are sized for. A cell's shape is its type's scaled by (V_full
    / VOL)^(1/3), so a soft-born cell keeps its full-size shape and only its weight grows."""
    names = list(CellTypes)
    mu, _, _, _ = seeding.type_volumes(CellTypes, um_per_vox)
    r_type = {}
    for t in np.unique(np.asarray(seeds.type, int)):
        ct = CellTypes[names[int(t)]]
        r_type[int(t)] = S.type_ref_radius(ct.Geometry, getattr(ct, "Processes", None),
                                           float(mu[int(t)]))[0]
    cells = []
    for j in range(len(seeds)):
        g = geoms[j]
        t = int(seeds.type[j])
        cid = int(seeds.cid[j])
        v_full = float(seeds.v_full[j] * kappa.get(cid, 1.0))
        cells.append(S.build_cell(
            seed, seeds.key[j], np.asarray(seeds.xyz[j], float),
            scene.rotation_matrix(g.POLAR_DEG.v, g.AZIM_DEG.v, g.ROLL_DEG.v), g,
            getattr(CellTypes[names[t]], "Processes", None), r_type[t],
            (v_full / float(mu[t])) ** (1.0 / 3.0), ctape["sh"][j], ctape["sh2"][j],
            ctape["u_offdir"][j], ctape["u_offmag"][j], target=float(seeds.v_star[j]),
            key_target=v_full, um_per_vox=um_per_vox, L=L, l_min=l_min))
    if cells:
        r_eq = (np.array([c.target for c in cells]) / (4.0 / 3.0 * np.pi)) ** (1.0 / 3.0)
        split = float(np.exp(np.log(np.maximum(r_eq, 1e-9)).mean()))
        two = r_eq.max() > 1.5 * r_eq.min()
        for c, r in zip(cells, r_eq):
            c.group = int(two and r < split)
    return cells


def attach_charts(cells, seeds, comps):
    """Every cell spawned by a tube's wall layer gets that tube's chart at its seed (geometry.dropin
    .tube_cell_chart): its shape is laid out in the tube's own coordinates, so a circumferential
    smooth muscle cell wraps round the vessel and a flat endothelial cell follows the curve of its
    lumen. A straight cell 50 um long round a 14 um radius stood off the ring by its tangent (2026-
    11-30, the first free-cell vessel): the cells are free, so their shapes must carry the
    structure. Cells elsewhere keep straight shapes (chart None). Called again whenever seeds
    move: a wall cell's body frame is then CARRIED with its chart frame (rot <- F_new F_old^T rot,
    F = [t e_c e_r] at the seed), so a circumferential cell that slides round the ring stays
    circumferential instead of keeping the direction it was born with (measured before: the
    median smooth muscle cell 43 degrees off e_c after relaxation, some radial)."""
    by_cid = {c.cid: c for c in comps}
    groups = {}
    for j in range(len(cells)):
        comp = by_cid.get(int(seeds.cid[j]))
        ch = None if comp is None else comp.chart
        if ch is not None and ch.get("kind") == "tube" and comp.recipe is not None:
            groups.setdefault(ch["key"], (ch, []))[1].append(j)
        else:
            cells[j].chart = None
    for key, (ch, rows) in groups.items():
        s0, th0, rho0, d0, t0, ec0, er0 = C.tube_cell_frame(ch, seeds.xyz[rows])
        # a cell born past the walk's end sits on the blunt cap (compartments.WALK_PERIODS), a
        # hemisphere no tube chart describes: it keeps a straight shape
        on = (s0 > ch["s"][0] + 1e-6) & (s0 < ch["s"][-1] - 1e-6)
        # and one born so far out in a wide spawning band that its chart would barely reach past
        # its own seed (tube_coords stops at the outer wall + cell_pad) stays straight too
        on &= rho0 < float(ch["r_out"]) + float(ch["cell_pad"]) - 4.0

        def at(pts, ch=ch):
            return C.tube_coords(ch, pts)
        for q, j in enumerate(rows):
            if not on[q]:
                cells[j].chart = None
                continue
            old = cells[j].chart
            cells[j].chart = dropin.tube_cell_chart(key, at, s0[q], th0[q], rho0[q], d0[q],
                                                    t0[q], ec0[q], er0[q])
            if old is not None:
                F0 = np.stack([old["T0"], old["C0"], old["E0"]], 1)
                F1 = np.stack([cells[j].chart["T0"], cells[j].chart["C0"],
                               cells[j].chart["E0"]], 1)
                cells[j].rot = F1 @ F0.T @ np.asarray(cells[j].rot, np.float64)
    return cells


def space_on(comps, grid, cells):
    """What a grid's ownership needs besides the cells: the chart fields of the tubes whose wall
    cells carry charts."""
    keys = {c.chart["key"] for c in cells if c.chart is not None}
    return dict(charts=C.chart_fields(comps, grid, keys) if keys else None)


def _k(cells):
    return dropin.K_PAIR if any(c.group for c in cells) else dropin.K_SINGLE


def solve(cells, domain, space_c, target=None, w0=None, tol=2e-3, polish=6, cand=None):
    """Candidates (each cell out to its reach, the tube-wall cells on their charts: space_c =
    space_on(the coarse grid)) and the guarded Newton solve on the coarse grid.
    Returns
    (res, target) -- target as the candidate step left it (a cell whose reach holds too little
    room is clipped there, geometry.dropin.candidates). `cand` is a previous solve's res["cand"]:
    the candidate arrays depend only on the cells' seeds and shapes, so a re-solve of unmoved
    cells (the sheath's) reuses them instead of rebuilding them."""
    gc = domain.coarse
    if cand is None:
        cand = dropin.candidates(cells, gc, _k(cells), charts=space_c["charts"])
    c0, nb, t_c, n_wide, n_clip = cand
    # the candidate step cuts only the cells whose reach holds too little room; every other cell
    # keeps the target it was handed (a sheath-inflated one is ABOVE the cell's own target, and
    # min(target, t_c) silently undid the inflation until 2026-11-30)
    cut = t_c < np.array([c.target for c in cells], float)
    t = t_c if target is None else np.where(cut, np.minimum(np.asarray(target, float), t_c),
                                            np.asarray(target, float))
    if w0 is None:
        w_g = np.array([min(dropin._w_guess(c), S.weight_for_volume(c, tj))
                        for c, tj in zip(cells, t)])
        w0 = dropin.start_weights(cells, w_g, (domain.px, domain.py))
    res = partition.solve_weights(c0, nb, t, gc.shape, gc.spacing, S.free_slope(cells), w0=w0,
                                  tol=tol, polish=polish, periodic=(False, True, True),
                                  resolve_voxels=dropin.RESOLVE_VOXELS, clip_saturated=True)
    res.update(n_reach_widened=n_wide, n_target_clipped=n_clip, c0=c0, nb=nb, cand=cand, w0=w0)
    return res, t


def realised_pack(res, endo, grid, cid_of_cell, vol_c, pack_of):
    """Each cellular compartment's PACK as realised on the solve grid: {cid: dict(pack = the
    recipe's, solved = the solved cell volume / |C|, after_sheath = the same once the endomysial
    sheath is carved by the render's own rule (geometry.matrix), n = its cells)}. PACK COUNTS
    CELLS AFTER THE SHEATH, so `after_sheath` is the number to hold against `pack`; it falls short
    by what matrix.inflate_by's cap took back where a compartment cannot hold the cells and their
    sheath (info['partition']['sheath_capped_frac'])."""
    v0, v1 = carve_volumes(res, endo, grid)
    cid_of_cell = np.asarray(cid_of_cell)
    out = {}
    for c, vol in vol_c.items():
        sel = cid_of_cell == c
        if not sel.any() or vol <= 0:
            continue
        out[int(c)] = dict(pack=float(pack_of[c]), solved=float(v0[sel].sum() / vol),
                           after_sheath=float(v1[sel].sum() / vol), n=int(sel.sum()))
    return out


def carve_volumes(res, endo, grid):
    """Each cell's solved volume and its volume once the sheath is carved by the render's rule
    (geometry.matrix) on the solve grid: (solved, carved), um^3."""
    owner = np.asarray(res["owner"])
    n = len(res["target"])
    carved = owner
    if np.any(np.asarray(endo) > 0):
        delta = matrix.interface_distance(res["c0"], res["nb"], res["w"], owner, grid.shape,
                                          grid.spacing)
        carved = matrix.carve(owner, delta, endo)
    return (np.bincount(owner[owner >= 0], minlength=n) * grid.dv,
            np.bincount(carved[carved >= 0], minlength=n) * grid.dv)


def sheath_solve(cells, domain, space_c, res, endo, cid_of_cell, vol_c):
    """The partition re-solved so every cell is back at its target once its sheath is carved
    (PACK COUNTS CELLS AFTER THE SHEATH, Max 2026-11-29). The brief inflates once, by
    ENDO_UM / 2 x the cell's cell-cell area in the first solve; that is the first step here.
    It is NOT enough: the inflated cells touch more of each other than the first solve's did, and
    the sheath grows with the contact -- one random compartment at PACK 0.6 and ENDO_UM 1 kept
    0.54 of its volume as cells after the carve. So the inflation is then corrected cell by cell
    by what the carve actually left, t <- t + (V* - carved), warm-started, until every
    compartment's carved total is within SHEATH_TOL of its targets (either way: the voxel-face
    area overstates a smooth surface, and at PACK 0.5, ENDO_UM 0.5 the single inflation
    over-filled by 1.4%) or SHEATH_ITERS solves have run. Measured on that compartment (150 um^3
    cells, 0.325 um grid): PACK 0.4 at ENDO_UM 1 went 0.383 -> 0.397 in three solves; PACK 0.6
    at ENDO_UM 1 needs cells + sheath above the whole volume, hits the cap and keeps less. Each
    compartment's inflated sum stays capped at SHEATH_CAP of its volume (matrix.inflate_by); the
    share of the needed inflation the cap took back is returned. An iteration that does not
    converge is dropped for the last one that did. Returns (res, capped share, dict(shortfall =
    the worst compartment's per iteration, failed = whether an iteration was dropped))."""
    gc = domain.coarse
    base = np.asarray(res["target"], float).copy()
    cid_of_cell = np.asarray(cid_of_cell)
    area = matrix.cell_cell_area(res["owner"], gc.shape, gc.spacing, len(cells))
    add = 0.5 * np.asarray(endo, float) * area
    groups = [c for c in vol_c if (cid_of_cell == c).any()]
    hist = []
    lost = 0.0
    good, good_lost = res, 0.0
    failed = False
    # a cell the solve had to clip (saturated: it already wins every voxel it may live on) cannot
    # hold more than it was clipped to, and asking again stalled the next iteration (10 clipped
    # myocytes, 9 cells off target, on a 160 px heart tile)
    held = np.full(len(cells), np.inf)
    for it in range(SHEATH_ITERS):
        t_in, lost = matrix.inflate_by(base, add, group=cid_of_cell, group_volume=vol_c,
                                       cap_frac=SHEATH_CAP)
        t_in = np.minimum(t_in, held)
        res, _ = solve(cells, domain, space_c, target=t_in, w0=res["w"], cand=res["cand"])
        if not _accepted(res, gc):
            # an inflated solve that does not converge (a compartment packed to its cap is the
            # hardest case the solver meets) is not worth a re-drawn tile: the scene keeps
            # the last solve that did, and its shortfall is reported
            failed = True
            res, lost = good, good_lost
            break
        good, good_lost = res, lost
        held = np.where(res["clipped"], np.minimum(held, res["target"]), held)
        _, carved = carve_volumes(res, endo, gc)
        # a compartment at its cap cannot take more inflation; the others are corrected
        free = [c for c in groups
                if t_in[cid_of_cell == c].sum() < SHEATH_CAP * float(vol_c[c]) * (1.0 - 1e-6)]
        short = max((abs(1.0 - carved[cid_of_cell == c].sum()
                         / max(base[cid_of_cell == c].sum(), 1e-12)) for c in free), default=0.0)
        hist.append(float(short))
        if short <= SHEATH_TOL or it == SHEATH_ITERS - 1:
            break
        grow = np.isin(cid_of_cell, free) & (np.asarray(endo, float) > 0)
        add = add + (base - carved) * grow
    return res, lost, dict(shortfall=hist, failed=failed)


def _accepted(res, grid):
    """The scene's acceptance rule for a solve: converged on every resolved cell, or no resolved
    cell further than 2 x max(1% of its target, 2 voxels) from it."""
    if res["converged_resolved"]:
        return True
    miss = np.abs(res["vol"] - res["target"]) - 2.0 * np.maximum(0.01 * res["target"],
                                                                 2.0 * grid.dv)
    miss[res["unresolved"]] = -np.inf
    return not bool((miss > 0).any())


def _clamp_into(comp, pts, allowed, iters=3):
    """Points pulled back to at most `allowed` um outside their compartment (edge distance, < 0
    inside) along its outward normal: a continuous clamp -- a moved seed that strays comes back by
    exactly how far it strayed -- never a backtrack that would jump."""
    p = np.asarray(pts, np.float64).copy()
    allowed = np.asarray(allowed, np.float64)
    # the distance must not saturate before the stray is measured: a curved cell's centroid lies
    # inside its arc, ~10 um off a vessel's media
    reach = CLAMP_REACH_UM + (float(np.max(np.abs(allowed))) if len(allowed) else 0.0)
    for _ in range(iters):
        d = seeding.edge_distance(comp, p, reach=reach)
        out = d > allowed
        if not out.any():
            break
        g = seeding._unit(seeding._grad(comp.phi, p[out], h=0.05))
        p[out] -= (d[out] - allowed[out])[:, None] * g
    return p


def relax(seeds, comps, cells, domain, res, space_c):
    """The brief's centroidal relaxation, for the random and ring TYPES, each by its own ORDER:
    each seed moves ORDER x (its territory's centroid - seed) -- a tube-wall cell only along the
    wall (the radial part dropped: a cell curved round the vessel has its centroid inside its arc,
    and the full step pulled smooth muscle seeds into the lumen); a ring seed is then put back at
    the depth its birth snap gave it (seeding.hold_depth: re-snapping at every relaxation
    compounded ORDER to 1 - (1 - ORDER)^3); no seed strays farther out of the compartment that
    spawned it than it was born (and none from inside to within 0.5 um of its edge); wall cells'
    charts and body frames follow their seeds (attach_charts);
    and the partition is re-solved warm-started at the loose RELAX_TOL, N_RELAX times. Lattice
    cells stay where their lattice put them. Updates seeds.xyz, .angles and .axis in place."""
    by_cid = {c.cid: c for c in comps}
    order = np.asarray(seeds.order, float)
    moves = np.isin(seeds.arrangement, ("random", "ring")) & (order > 0)
    if not moves.any():
        return seeds, cells, res
    allowed = np.zeros(len(cells))
    for cid in np.unique(seeds.cid[moves]):
        sel = moves & (seeds.cid == cid)
        comp = by_cid[int(cid)]
        d = seeding.edge_distance(comp, seeds.xyz[sel], reach=seeding.border_width(comp))
        allowed[sel] = np.maximum(d, -0.5)
    ring = moves & (seeds.arrangement == "ring")
    depth0 = np.full(len(cells), np.nan)
    for cid in np.unique(seeds.cid[ring]):
        sel = ring & (seeds.cid == cid)
        for h in np.unique(seeds.layer_um[sel]):
            r = sel & (seeds.layer_um == h)
            depth0[r] = seeding.seed_depth(by_cid[int(cid)], seeds.xyz[r], h)
    gc = domain.coarse
    for _ in range(N_RELAX):
        cen = seeding.centroids(res["owner"].reshape(gc.shape) + 1, gc, seeds.xyz, len(cells),
                                domain.px, domain.py)
        step = cen - seeds.xyz
        for j, c in enumerate(cells):
            if c.chart is not None:
                step[j] -= float(step[j] @ c.chart["E0"]) * c.chart["E0"]
        new = seeds.xyz + order[:, None] * step * moves[:, None]
        for cid in np.unique(seeds.cid[moves]):
            sel = np.flatnonzero(moves & (seeds.cid == cid))
            comp = by_cid[int(cid)]
            p = _clamp_into(comp, new[sel], allowed[sel])
            for h in np.unique(seeds.layer_um[sel][ring[sel]]):
                r = ring[sel] & (seeds.layer_um[sel] == h)
                p[r] = seeding.hold_depth(comp, p[r], depth0[sel][r], h)
            new[sel] = p
        new[:, 0] = np.mod(new[:, 0] + domain.px / 2.0, domain.px) - domain.px / 2.0
        new[:, 1] = np.mod(new[:, 1] + domain.py / 2.0, domain.py) - domain.py / 2.0
        seeds.xyz = new
        for c, x in zip(cells, new):
            c.centre = np.asarray(x, float)
        attach_charts(cells, seeds, comps)
        for j, c in enumerate(cells):
            if c.chart is not None:
                seeds.axis[j] = np.asarray(c.rot)[:, 2]
                seeds.angles[j] = seeding.angles_of(np.asarray(c.rot)[None])[0]
        w0, tgt = res["w"], res["target"]
        _drop_candidates(res)
        res, _ = solve(cells, domain, space_c, target=tgt, w0=w0, tol=RELAX_TOL, polish=0)
    return seeds, cells, res


def _drop_candidates(res):
    """Free a solve's candidate arrays (c0, nb: 770 MB on a 512 px solve grid) before the next
    candidate set is built or the render block is evaluated."""
    for k in ("c0", "nb", "cand"):
        res.pop(k, None)


def _evaluate_full(cells, w, grid, space):
    """The ownership rule on a grid, as geometry.dropin.evaluate, but returning the candidate
    arrays too (the sheath measures its interface distance on them): (owner, c0, nb)."""
    top = partition.TopK(int(np.prod(grid.shape)), _k(cells))
    for j, cell in enumerate(cells):
        r = dropin._offer_region(cell, grid, cell.reach, space["charts"])
        if r is not None:
            top.offer(j, r[0], r[1], r[1] - dropin._w_guess(cell), group=cell.group)
    c0, nb = top.arrays(dtype=np.float32)
    owner, _ = partition.assign(c0, nb, np.asarray(w, np.float64), len(cells), grid.dv)
    return owner, c0, nb


def lining_of(seeds, comps):
    """Which cells line a vessel and how thick an elastic lamina each lays: (lining, t_iel) per
    cell -- lining the cells a tube's endothelium layer spawned (their sheets are sided: on the
    abluminal face only, geometry.matrix), t_iel that tube's IEL thickness after its clamp (0 for
    every other cell, and for a tube with no IEL). By the compartment that spawned the cell, not
    by its type: the lining is whatever the endothelium layer's recipe made."""
    by_cid = {c.cid: c for c in comps}
    iel = {c.key[:2]: float(c.thickness_um) for c in comps if c.kind == "iel"}
    lining = np.zeros(len(seeds), bool)
    t_iel = np.zeros(len(seeds))
    for j, cid in enumerate(np.asarray(seeds.cid).tolist()):
        c = by_cid.get(int(cid))
        if c is not None and c.kind == "endothelium":
            lining[j] = True
            t_iel[j] = iel.get(c.key[:2], 0.0)
    return lining, t_iel


def realise_block(cells, geoms, w, endo, domain, space_b, ctape, um_per_vox, L, l_min, bm=None,
                  lining=None, t_iel=None, comps=None):
    """The render block by the solve's own ownership rule (candidates included), the sheath cut by
    the same first-order interface distance, every present cell's nucleus stamped from its own
    tape row and clipped to its territory, each cell's largest piece (pieces joined across the
    wrap), and every territory's box in unwrapped block indices for the appearance pass. Points
    are um here; the star-shape stamp works in lateral voxels, so its patch and centre are divided
    by um_per_vox (the legacy world frame: z in lateral voxels too). With `bm` (each cell's
    basement-membrane weight) the membranes are laid here too, from the same candidate arrays
    (matrix.basement_sheet), and come back as out["basement"]; with `t_iel` (lining_of) the
    elastic laminae (matrix.lamina_sheet) as out["lamina"]. `lining` cells lay both on their
    abluminal face only, read off compartments.radial_field of `comps`, evaluated only at the
    voxels where a lining cell is a candidate."""
    gb = domain.block
    owner, c0, nb = _evaluate_full(cells, w, gb, space_b)
    if np.any(endo > 0):
        delta = matrix.interface_distance(c0, nb, w, owner, gb.shape, gb.spacing)
        owner = matrix.carve(owner, delta, endo)
    basement = lamina = side = None
    want = ((bm is not None and np.any(np.asarray(bm) > 0))
            or (t_iel is not None and np.any(np.asarray(t_iel) > 0)))
    if want and lining is not None and np.any(lining):
        ids = np.flatnonzero(np.asarray(lining))
        near = np.flatnonzero(np.isin(nb, ids).any(1))
        side = C.radial_field(comps, gb, flat=near)
    if bm is not None and np.any(np.asarray(bm) > 0):
        basement = matrix.basement_sheet(c0, nb, w, endo, bm, gb.shape, gb.spacing, sided=lining,
                                         side=side)
    if t_iel is not None and np.any(np.asarray(t_iel) > 0):
        lamina = matrix.lamina_sheet(c0, nb, w, endo, t_iel, side, gb.shape, gb.spacing)
    del c0, nb
    labels = (owner + 1).reshape(gb.shape).astype(np.int32)
    nuc_labels = np.zeros(gb.shape, np.int32)
    out = dict(geoms={}, slices={}, centres_w={}, cells={}, boxes_uw={}, basement=basement,
               lamina=lamina)
    nz, ny, nx = gb.shape
    for n in np.unique(labels[labels > 0]):
        j = int(n) - 1
        cell, g = cells[j], geoms[j]
        W = min(w[j], cell.reach ** 2 * dropin._w_guess(cell))
        # the box the territory can occupy (processes included) bounds its appearance pass; the
        # nucleus is stamped on the body's box alone
        full = dropin._box(gb, cell.centre, dropin.half_width(cell, W))
        p = dropin.patch(gb, cell.centre, S.body_half_width(cell, W)[::-1])
        if full is None or p is None:
            continue
        psi, _ = S.nucleus_fields(cell, p["pts"])
        ix = p["gather"]
        own = labels[ix] == n
        nuc_labels[ix] = np.where(own & (psi <= 0.0), n, nuc_labels[ix])
        out["geoms"][int(n)] = g
        out["centres_w"][int(n)] = np.asarray(cell.centre, float) / um_per_vox
        # what the appearance pass and the labels read (no chart: its tube closure stays here)
        out["cells"][int(n)] = dataclasses.replace(cell, chart=None)
        out["slices"][int(n)] = tuple(slice(int(lo), int(lo + c)) for lo, c in zip(*full))
    orphan = dropin._largest_piece_periodic(labels, nuc_labels)
    for n, (zs, ys, xs) in out["slices"].items():
        zr, yr, xr = (np.arange(s.start, s.stop) for s in (zs, ys, xs))
        m = labels[np.ix_(zr, yr % ny, xr % nx)] == n
        if not m.any():
            continue
        iz, iy, ix_ = (np.flatnonzero(m.any(axis=ax)) for ax in ((1, 2), (0, 2), (0, 1)))
        out["boxes_uw"][n] = (slice(int(zr[iz[0]]), int(zr[iz[-1]]) + 1),
                              slice(int(yr[iy[0]]), int(yr[iy[-1]]) + 1),
                              slice(int(xr[ix_[0]]), int(xr[ix_[-1]]) + 1))
    return labels, nuc_labels, out, orphan


def build_scene_v4(tape, ARCH, TG, shape, spacing, CellTypes, Fractions, um_per_vox, L=4,
                   l_min=2, compositions=None, recipes=None, tile_px=None, n_ch=64, ecm=None):
    """The v4 scene on a render block of `shape` (the period; spacing in lateral voxels, as the
    legacy block): (labels, nuc_labels, types, info) -- the build_scene contract. `recipes` is a
    parameter.Recipes (None = the class defaults); `tile_px` the image tile the block's centre is
    cropped to (None = the block). info carries, besides the legacy keys, the compartment and
    partition reports, the per-cell tape (info["cell_tape"], which render_agents must use),
    each cell's context and the block's context volume. With `ecm` (the tile's extracellular
    matrix spec, flexible_types.sample_ecm) also info["ecm"], {material: volume share} on the
    block (geometry.matrix.ecm_fields), and its report info["ecm_report"]; None leaves both
    None."""
    from parameter import Recipes
    t0 = time.time()
    seed = int(tape.seed)
    rec = recipes if recipes is not None else Recipes()
    shape = tuple(int(s) for s in shape)
    z_ratio = float(spacing[0]) / float(spacing[2])
    semi = type_long_semi_axis_um(CellTypes, um_per_vox)
    block_half = 0.5 * shape[0] * z_ratio * um_per_vox
    z_half = block_half + SLAB_REACH * float(semi.max() if len(semi) else 0.0)
    domain = D.make_domain(shape, um_per_vox, z_ratio, z_half, tile_px=int(tile_px or shape[1]))
    comps, crep = C.build_compartments(seed, dict(ARCH=ARCH, TG=TG, RECIPES=rec), tape, domain)
    vol_c = {c["cid"]: c["vol_um3"] for c in crep["compartments"] if not c["cell_free"]}
    t1 = time.time()
    seeds = seeding.seed_cells(seed, comps, rec, CellTypes, domain, vol_c,
                               align_gain=align_of(comps, ARCH),
                               pi_of=mix_of(comps, CellTypes, compositions, Fractions))
    names = list(CellTypes)
    ctape = cell_tape(seed, seeds.key, tape, n_ch)
    geoms = [cell_geometry_v4(CellTypes[names[int(t)]].Geometry, seeds.angles[j],
                              seeds.v_star[j], seeds.z_nf[j], TG, um_per_vox)
             for j, t in enumerate(seeds.type)]
    cells = attach_charts(grammar_cells(seed, seeds, CellTypes, ctape, geoms, seeds.kappa,
                                        um_per_vox), seeds, comps)
    # the compartments measured the solve grid once: its priority map is theirs (display and the
    # report only -- the cells are free of it); the tube charts are what the solve
    # sees
    cid_c = crep["coarse_map"]["cid"]
    gc, gb = domain.coarse, domain.block
    space_c = space_on(comps, gc, cells)
    n = len(seeds)
    t2 = time.time()

    labels = np.zeros(shape, np.int32)
    nuc_labels = np.zeros(shape, np.int32)
    by_cid = {c.cid: c for c in comps}
    part = dict(n_cells=n)
    blk = dict(geoms={}, slices={}, centres_w={}, cells={}, boxes_uw={})
    orphan = 0
    if n:
        res, _ = solve(cells, domain, space_c)
        seeds, cells, res = relax(seeds, comps, cells, domain, res, space_c)
        # the wall cells' frames turned with their seeds: their star geometry follows
        geoms = [cell_geometry_v4(CellTypes[names[int(t)]].Geometry, seeds.angles[j],
                                  seeds.v_star[j], seeds.z_nf[j], TG, um_per_vox)
                 for j, t in enumerate(seeds.type)]
        # the final solve starts afresh from the relaxed seeds and their own targets: warm-started
        # from the last loose relaxation solve (cells moved, 3% tolerance, no polish) it stalled
        # in 2 steps with 52 cells over target on a 1259-cell 160 px world (2026-11-29)
        _drop_candidates(res)
        res, _ = solve(cells, domain, space_c)
        endo = np.array([float(by_cid[int(c)].recipe.ENDO_UM.v) for c in seeds.cid])
        lost_sheath, sheath_hist = 0.0, dict(shortfall=[], failed=False)
        if np.any(endo > 0):
            res, lost_sheath, sheath_hist = sheath_solve(cells, domain, space_c, res, endo,
                                                         seeds.cid, vol_c)
        unres = res["unresolved"]
        if not _accepted(res, gc):
            miss = np.abs(res["vol"] - res["target"]) - 2.0 * np.maximum(0.01 * res["target"],
                                                                         2.0 * gc.dv)
            miss[unres] = -np.inf
            j = int(np.argmax(miss))
            raise ValueError(
                f"v4 partition solve did not converge ({res['steps']} steps): cell {j + 1} of {n} "
                f"({seeds.arrangement[j]} in a {by_cid[int(seeds.cid[j])].kind}) has volume "
                f"{res['vol'][j]:.0f} um^3 for a target of {res['target'][j]:.0f}. Re-draw the "
                f"tile (draw_flexible retries a ValueError).")
        pack_rep = realised_pack(res, endo, gc, seeds.cid, vol_c,
                                 {c.cid: float(c.recipe.PACK.v) for c in comps
                                  if c.recipe is not None and c.cid in vol_c})
        if KEEP_SOLVE:
            carved = res["owner"]
            if np.any(endo > 0):
                carved = matrix.carve(res["owner"], matrix.interface_distance(
                    res["c0"], res["nb"], res["w"], res["owner"], gc.shape, gc.spacing), endo)
            keep = dict(grid=gc, cid=np.asarray(cid_c).copy(),
                        owner=res["owner"].reshape(gc.shape),
                        carved=np.asarray(carved).reshape(gc.shape), xyz=seeds.xyz.copy(),
                        seed_cid=seeds.cid.copy(), arrangement=seeds.arrangement.copy(),
                        beta=seeds.beta.copy(), key=list(seeds.key), vol=res["vol"].copy(),
                        target=res["target"].copy(), unresolved=res["unresolved"].copy(),
                        kinds=[c.kind for c in comps], z_half=z_half,
                        # the free shape's z half-height, straight (a wall cell's charted box
                        # is widened for its curvature)
                        hz=np.array([float(dropin.half_width(dataclasses.replace(c, chart=None),
                                                             dropin._w_guess(c))[0])
                                     for c in cells]))
        _drop_candidates(res)
        t3 = time.time()
        cid_b = C.priority_map(comps, gb)
        sup_b = C.support_mask(cid_b, comps)
        space_c = None
        # a cell's basement membrane is its TYPE's (0 for a type without one)
        bm = (None if ecm is None else
              np.array([float(ecm["basement"].get(names[int(t)], 0.0)) for t in seeds.type]))
        # the lining's sheets are sided, laid on the face away from the lumen
        lining, t_iel = lining_of(seeds, comps)
        labels, nuc_labels, blk, orphan = realise_block(
            cells, geoms, res["w"], endo, domain, space_on(comps, gb, cells), ctape, um_per_vox, L,
            l_min, bm=bm, lining=lining, t_iel=(t_iel if ecm is not None else None), comps=comps)
        t4 = time.time()
        err = np.abs(res["vol"] - res["target"]) / np.maximum(res["target"], 1e-12)
        n_cut = sum(int(2.0 * max(dropin.half_width(dataclasses.replace(c, chart=None), min(
            res["w"][j], c.reach ** 2 * dropin._w_guess(c)))[1:]) > min(domain.px, domain.py))
            for j, c in enumerate(cells))
        part.update(
            steps=res["steps"], converged=res["converged"],
            converged_resolved=res["converged_resolved"],
            err_median=float(np.median(err[~unres])) if (~unres).any() else 0.0,
            err_max=float(err[~unres].max()) if (~unres).any() else 0.0,
            n_unresolved=int(unres.sum()), n_clipped_in_solve=int(res["clipped"].sum()),
            clipped_volume_frac=float(res["volume_clipped"] / max(seeds.v_star.sum(), 1e-12)),
            n_revived=res["revived"], n_reach_widened=res["n_reach_widened"],
            n_target_clipped=res["n_target_clipped"], sheath_capped_frac=float(lost_sheath),
            sheath_shortfall=sheath_hist["shortfall"], sheath_failed=sheath_hist["failed"],
            pack=pack_rep,
            n_cut_at_period=n_cut, grid=tuple(gc.shape), h_lat_um=float(gc.spacing[1]),
            z_half_um=float(z_half), w_max=float(np.abs(res["w"]).max()),
            t_compartments=t1 - t0, t_seeding=t2 - t1, t_solve=t3 - t2, t_block=t4 - t3)
    else:
        cid_b = C.priority_map(comps, gb)
        sup_b = C.support_mask(cid_b, comps)
    ecm_vols, ecm_rep = None, None
    if ecm is not None:
        ecm_vols, ecm_rep = matrix.ecm_fields(ecm, seed, labels, blk.get("basement"),
                                              blk.get("lamina"), sup_b, cid_b, comps, gb)

    present = sorted(int(v) for v in blk["boxes_uw"])
    ctx_of_cid = C.context_volume(np.arange(len(comps)), comps)
    ny, nx = shape[1], shape[2]
    centres_vox = {}
    for nn in present:
        cw = blk["centres_w"][nn]
        centres_vox[nn] = np.array([(cw[0] / spacing[2] + (nx - 1) / 2.0) % nx,
                                    (cw[1] / spacing[1] + (ny - 1) / 2.0) % ny,
                                    cw[2] / spacing[0] + (shape[0] - 1) / 2.0])
    info = dict(
        labels_present=present, cand_idx={nn: nn - 1 for nn in present},
        geoms={nn: blk["geoms"][nn] for nn in present},
        slices={nn: blk["slices"][nn] for nn in present},
        centres_w={nn: blk["centres_w"][nn] for nn in present},
        cells={nn: blk["cells"][nn] for nn in present},
        r_short_vox={nn: float(blk["cells"][nn].r_short_um) / um_per_vox for nn in present},
        centres_vox=centres_vox, neighbours={},
        support=sup_b, orphan_vox=orphan,
        packing=float((labels > 0).sum() / max(int(sup_b.sum()), 1)),
        field=None, psi=None, psi_bar=None, thr=crep["footprint"]["thr"], report=None, arch=ARCH,
        periodic_xy=True, boxes_uw={nn: blk["boxes_uw"][nn] for nn in present},
        partition=part, seeding=seeds.report,
        compartments={k: v for k, v in crep.items() if k not in ("fields", "coarse_map")},
        cell_tape=ctape,
        cell_context={nn: int(ctx_of_cid[int(seeds.cid[nn - 1])]) for nn in present},
        cell_keys={nn: seeds.key[nn - 1] for nn in present},
        solve=keep if (KEEP_SOLVE and n) else None,
        context_vol=C.context_volume(cid_b, comps), ecm=ecm_vols, ecm_report=ecm_rep)
    types = {nn: names[int(seeds.type[nn - 1])] for nn in present}
    return labels, nuc_labels, types, info
