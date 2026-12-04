"""The matrix around and between cells: the endomysial sheath (brief Stage 1c, "Cleanup and the
endomysial sheath") and the extracellular matrix's MATERIALS (`ecm_fields`; the brief's Stage 1d
matrix, brought forward on 2026-12-01 -- see below the sheath).

THE SHEATH IS CUT FROM THE CELLS, NOT LEFT BETWEEN THEM: in the partition every cell-cell interface
is a zero-thickness surface, while real muscle fibres are each wrapped in ~0.5-2 um of endomysium.
So voxels within ENDO_UM / 2 of an interface become matrix, with the distance to the interface
taken to first order from the ownership rule itself,

    delta(x) = [(c_j - w_j) - (c_i - w_i)](x) / |grad((c_j - w_j) - (c_i - w_i))|(x),

i the owner and j the runner-up cell at x. The difference is evaluated for that FIXED PAIR at the
neighbouring voxels, so its gradient is the signed one; the gradient of |delta| (owner and
runner-up re-picked at each voxel) is a V with its kink on the interface -- zero exactly where it is
needed (critique of the 2026-11-29 Phase 3 design). Margins are um^2 (the additive cost), their
gradient um, delta um. Cell-matrix boundaries get no sheath: they are matrix already.

PACK COUNTS CELLS AFTER THE SHEATH (Max, 2026-11-29): the caller inflates every target once by
ENDO_UM / 2 x the cell's cell-cell interface area (`inflate`), re-solves warm-started, and carves
(`carve`); what is left of each cell is then close to its target again.

THE EXTRACELLULAR MATRIX IS MADE BY THE CELLS, SO IT IS BUILT FROM THEM. A real extracellular
stain never shows a texture of its own laid across the tissue. Laminin and collagen IV outline
every myocyte, capillary and smooth muscle cell (the basement membrane; anti-laminin sections are
how myocyte cross-sections are measured); collagen I / III is a fine weave around each myocyte
with struts to its neighbours (endomysium), wavy cords along the fascicles (perimysium, up to
~10 um) and a dense wavy coat round the vessels (adventitia); elastin is a vessel's internal
elastic lamina. Until 2026-12-01 the gaps were filled with block-wide random textures whose fibres
were straight and all at one azimuth, so in projection they ran across cells (measured on the heart
tile: 63% of the fibre texture's light inside cells, 76% of an extracellular channel's light).
Now four MATERIALS, each a volume share in [0, 1] on the render block (`ecm_fields`):

- basement: a sheet of BM_UM on the surface of every cell whose TYPE carries one, wherever that
  surface faces matrix (none at a junction with no sheath, none on the lumen side -- an
  endothelium's membrane is abluminal -- none against the glass). Placed from the partition's own
  costs at sub-voxel accuracy (kernels.sheet_density), NOT from voxel faces: a near-horizontal
  surface steps through the 1.3 um planes, and counting faces draws a bright contour line at every
  step (a riser counts as a vertical sheet 1.3 um high) -- false boundaries inside cells. Measured
  on spheres of radius 3-8 um: area within 3%, the projected column within 7% of exact at every
  pixel (SD 1.6-3.2%). An endothelial cell's membrane is on its abluminal face only (sided).
- collagen: fibres in the space no cell holds -- explicit walks (the brief's curve primitive)
  along the tissue's own direction (the compartment frames: a bundle's director, a vessel's
  circumference in the media, a helix round its axis in the adventitia), turned tangential within
  WRAP_UM of a cell, mixed toward random by 1 - COHERENCE, crimped, STOPPED where they meet a cell,
  as many as fill FILL of a per-compartment-kind volume share VF of the space.
- gag: the ground substance, a diffuse fill of the same space at a per-kind level, mild texture.
- elastin: every tube's internal elastic lamina, a slab of the tube's IEL_UM laid on the
  abluminal face of the cells its endothelium spawned (`lamina_sheet`) -- between them and the
  media, where it runs in a vessel -- so it follows those cells and not a cylinder (Max,
  2026-12-02: a vessel is a cellular probability field), with holes (`fenestrae`). Until 2026-12-02 it was the band
  [depth_in, depth_out] of a circular tube's chart, a perfect ring in every plane, and the
  endothelium was walled in by it.

Nuisance, not theta: flexible_types.sample_ecm draws the spec per tile, and every random field is
keyed on the "materials" side stream (geometry.rng), so the ECM never moves a geometry draw.
"""
import numpy as np
from scipy import ndimage as ndi

import config as cfg
from geometry import kernels
from geometry.rng import rng_for


def top2_cell_margins(c0, nb, w):
    """The best and runner-up CELL margins c - w at every voxel (the matrix excluded): (i1, m1,
    i2, m2), ids -1 and margins +inf where a voxel has fewer than one / two candidates."""
    m = c0 - w[np.maximum(nb, 0)].astype(c0.dtype, copy=False)
    m = np.where(nb >= 0, m, np.inf)
    order = np.argsort(m, axis=1)[:, :2]
    rows = np.arange(len(m))
    k1 = order[:, 0]
    k2 = order[:, 1] if m.shape[1] > 1 else order[:, 0]
    m1, m2 = m[rows, k1], (m[rows, k2] if m.shape[1] > 1 else np.full(len(m), np.inf))
    i1 = np.where(np.isfinite(m1), nb[rows, k1], -1)
    i2 = np.where(np.isfinite(m2), nb[rows, k2], -1)
    return i1, m1.astype(np.float64), i2, np.asarray(m2, np.float64)


def _margin_of(c0, nb, w, vox, cell):
    """c_cell - w_cell at voxels `vox` for per-voxel cells `cell`; NaN where the cell is not a
    candidate there (the difference cannot be measured on that side)."""
    out = np.full(len(vox), np.nan)
    ok = cell >= 0
    if ok.any():
        hit = nb[vox[ok]] == cell[ok, None]
        has = hit.any(1)
        vals = np.full(int(ok.sum()), np.nan)
        vals[has] = c0[vox[ok]][hit] - w[cell[ok]][has]
        out[ok] = vals
    return out


def interface_distance(c0, nb, w, owner, shape, spacing, periodic=(False, True, True)):
    """delta (um) at every voxel owned by a cell: its first-order distance to the interface with
    the runner-up cell (module docstring); +inf where there is no runner-up or the gradient cannot
    be measured. c0, nb over every voxel of the grid in raster order (geometry.partition layout),
    owner from partition.assign, spacing in um per axis (z, y, x)."""
    shape = tuple(int(s) for s in shape)
    n_vox = int(np.prod(shape))
    if kernels.interface_delta is not None and len(shape) == 3 and n_vox:
        w = np.asarray(w, np.float64)
        return kernels.interface_delta(
            np.ascontiguousarray(c0), np.ascontiguousarray(nb, np.int32), w, w.astype(c0.dtype),
            np.asarray(owner, np.int64).ravel(), shape, tuple(bool(p) for p in periodic),
            tuple(float(x) for x in spacing)).reshape(shape)
    _, m1, i2, m2 = top2_cell_margins(c0, nb, w)
    owner = np.asarray(owner)
    delta = np.full(n_vox, np.inf)
    vox = np.flatnonzero((owner >= 0) & (i2 >= 0))
    if not len(vox):
        return delta.reshape(shape)
    i, j = owner[vox], i2[vox]
    coords = np.unravel_index(vox, shape)
    g2 = np.zeros(len(vox))
    for ax in range(3):
        if shape[ax] < 2:
            continue
        d = {}
        for step in (-1, 1):
            c = [np.array(a, copy=True) for a in coords]
            c[ax] = c[ax] + step
            if periodic[ax]:
                c[ax] %= shape[ax]
                inside = np.ones(len(vox), bool)
            else:
                inside = (c[ax] >= 0) & (c[ax] < shape[ax])
                c[ax] = np.clip(c[ax], 0, shape[ax] - 1)
            q = np.ravel_multi_index(c, shape)
            dq = _margin_of(c0, nb, w, q, j) - _margin_of(c0, nb, w, q, i)
            d[step] = np.where(inside, dq, np.nan)
        d0 = _margin_of(c0, nb, w, vox, j) - _margin_of(c0, nb, w, vox, i)
        h = float(spacing[ax])
        # central where both sides exist, one-sided where one does, nothing where neither
        cen = (d[1] - d[-1]) / (2.0 * h)
        fwd = (d[1] - d0) / h
        bwd = (d0 - d[-1]) / h
        g = np.where(np.isfinite(cen), cen, np.where(np.isfinite(fwd), fwd, bwd))
        g2 += np.where(np.isfinite(g), g * g, 0.0)
    gn = np.sqrt(g2)
    dm = m2[vox] - m1[vox]
    delta[vox] = np.where(gn > 1e-12, dm / np.maximum(gn, 1e-12), np.inf)
    return delta.reshape(shape)


def cell_cell_area(owner, shape, spacing, n, periodic=(False, True, True)):
    """Each cell's interface area with OTHER cells, um^2, from the voxel faces between two
    different cell owners (a face normal to axis a has area = the product of the other two
    spacings). Faces against the matrix do not count: they get no sheath."""
    lab = np.asarray(owner).reshape(tuple(shape))
    area = np.zeros(int(n))
    for ax in range(3):
        if lab.shape[ax] < 2:
            continue
        if periodic[ax]:
            a, b = lab, np.roll(lab, -1, axis=ax)
        else:
            sl_a = [slice(None)] * 3
            sl_b = [slice(None)] * 3
            sl_a[ax], sl_b[ax] = slice(0, -1), slice(1, None)
            a, b = lab[tuple(sl_a)], lab[tuple(sl_b)]
        face = float(np.prod([spacing[k] for k in range(3) if k != ax]))
        both = (a >= 0) & (b >= 0) & (a != b)
        area += np.bincount(a[both].ravel(), minlength=int(n)) * face
        area += np.bincount(b[both].ravel(), minlength=int(n)) * face
    return area


def inflate(targets, area, endo_um, group=None, group_volume=None, cap_frac=0.99):
    """Targets grown so a cell is back near its target once its half of the sheath is cut away:
    V* + ENDO_UM / 2 x its cell-cell area. `endo_um` per cell. With `group` (each cell's
    compartment id) and `group_volume` ({id: volume}), each compartment's inflated sum is capped at
    cap_frac of its volume: a confluent compartment (PACK near 1) cannot hold both the cells and
    their sheath, and only the INFLATION is then scaled back, never a cell's own target. Returns
    (inflated targets, the fraction of the total inflation the cap took back)."""
    add = 0.5 * np.asarray(endo_um, float) * np.asarray(area, float)
    return inflate_by(targets, add, group=group, group_volume=group_volume, cap_frac=cap_frac)


def inflate_by(targets, add, group=None, group_volume=None, cap_frac=0.99):
    """Targets + `add` (um^3 per cell), each compartment's inflated sum capped at cap_frac of its
    volume exactly as `inflate` does. Returns (inflated targets, the fraction of the total
    inflation the cap took back)."""
    targets = np.asarray(targets, float)
    add = np.maximum(np.asarray(add, float), 0.0)
    out = targets + add
    if group is None or group_volume is None or not add.any():
        return out, 0.0
    group = np.asarray(group)
    lost = 0.0
    for g, vol in group_volume.items():
        sel = group == g
        a = float(add[sel].sum())
        lim = cap_frac * float(vol)
        if a > 0 and float(out[sel].sum()) > lim:
            keep = max(lim - float(targets[sel].sum()), 0.0) / a
            lost += a * (1.0 - keep)
            out[sel] = targets[sel] + keep * add[sel]
    return out, lost / max(float(add.sum()), 1e-12)


def carve(owner, delta, endo_of_cell):
    """Voxels owned by cell i within endo_of_cell[i] / 2 of an interface become matrix (-1)."""
    owner = np.asarray(owner).ravel().copy()
    d = np.asarray(delta).ravel()
    endo = np.asarray(endo_of_cell, float)
    own = owner >= 0
    cut = np.zeros_like(own)
    cut[own] = d[own] < 0.5 * endo[owner[own]]
    owner[cut] = -1
    return owner


# ---------------------------------------------------------------------------------------------
# the extracellular matrix's materials (module docstring, second half)

MATERIALS = cfg.ECM_MATERIALS
# the basement membrane's apparent thickness, um: the material a sheet holds per um^2. The lamina
# densa is 30-70 nm, an antibody shell adds ~0.1; the optics, not this, set its width in the image
# VERIFY against a laminin channel's line brightness
BM_UM = 0.2
# the narrowest extent a voxel is given along a sheet's normal, um: a voxel's share of a flat slab
# is P(|g + n . U| <= t / 2) (kernels.sheet_density), U spread over three boxes of widths |n_a| x
# the spacing, and a box of width 0 (a normal exactly along an axis) is a delta
BM_MIN_W_UM = 0.05
# a SIDED sheet (an endothelial cell's: its basement membrane and the elastic lamina are on its
# abluminal face only) is laid with weight smoothstep((n . e_r - lo) / (hi - lo)), n the face's
# outward normal and e_r the tube's radial direction at the voxel: full within 60 degrees of
# abluminal, none on the luminal face and none at the junctions between neighbours in the lining
# (n . e_r ~ 0)
SIDE_N = (0.15, 0.5)
# the elastic lamina's holes (fenestrae): a frozen noise on the materials stream smoothed over this
# (um), cut at the quantile of the spec's hole share with a ramp of IEL_HOLE_RAMP SD, so the holes
# are ~2 um across (1.4-3.5 um measured) and their share moves continuously with the spec
IEL_HOLE_SIGMA_UM = 0.8
IEL_HOLE_RAMP = 0.3
# no basement membrane within this band of the GLASS (um from the nearest glass voxel, a smoothstep
# from the first to the second): a cell's face at the tissue's cut edge carries none. Not the
# lumen's: the lining is sided (its membrane abluminal) and bulges into the lumen, and clearing
# round the lumen compartment erased 12-29% of its abluminal membrane (review 2026-12-02)
BM_CLEAR_UM = (0.3, 0.9)
# collagen: a fibre's step along its walk, um (under a lateral voxel, so its splats join up), and
# the spread of its length (lognormal SD) about LENGTH_UM
FIBRE_STEP_UM = 0.2
LENGTH_SD = 0.4
# a compartment kind's volume share and ground level are blurred over this, um: a kind boundary is
# invisible in the tissue, and a step in matrix density along it would draw one
KIND_SMOOTH_UM = 2.0
# the smoothing of the cell indicator whose gradient gives the wrap normal, um
WRAP_NORMAL_UM = 0.5
# the correlation length of the random directions COHERENCE mixes in, um
TANGLE_UM = 4.0
# neighbouring fibres crimp nearly in step (a bundle waves together): a fibre's crimp phase is a
# smooth field at its start, correlated over a few crimp periods, scaled to this many radians (SD)
CRIMP_PHASE_SD = 1.5
# at most this many fibre candidates per tile (a 512 px period at the densest prior corner needs
# ~1e6)
MAX_FIBRES = 2_000_000


def _sheets(c0, nb, w, endo, t_c, sided, junction, side, shape, spacing, periodic):
    if kernels.sheet_density is None:
        raise ImportError("geometry.matrix's sheets need numba (kernels.sheet_density). Install "
                          "it in the env: conda install -n synmac numba.")
    shape = tuple(int(s) for s in shape)
    sided = np.ascontiguousarray(np.asarray(sided, np.bool_))
    if sided.any():
        side = np.ascontiguousarray(np.asarray(side, np.float32).reshape(-1, 3))
        if len(side) != int(np.prod(shape)):
            raise ValueError(f"side field has {len(side)} rows for a block of {shape}; pass "
                             f"compartments.radial_field(comps, grid) on the same grid.")
    else:
        side = np.zeros((1, 3), np.float32)
    w = np.asarray(w, np.float64)
    out = kernels.sheet_density(
        np.ascontiguousarray(c0), np.ascontiguousarray(nb, np.int32), w, w.astype(c0.dtype),
        np.asarray(endo, np.float64), np.asarray(t_c, np.float64), sided,
        np.ascontiguousarray(np.asarray(junction, np.bool_)), side, shape,
        tuple(bool(p) for p in periodic), tuple(float(s) for s in spacing), float(BM_MIN_W_UM),
        float(SIDE_N[0]), float(SIDE_N[1]))
    return out.reshape(shape)


def basement_sheet(c0, nb, w, endo, bm, shape, spacing, sided=None, side=None,
                   periodic=(False, True, True)):
    """The basement membranes on the render block (module docstring): every voxel's volume share
    of the sheets (BM_UM thick) of its two best cells, from the partition's candidate arrays (c0,
    nb over every voxel in raster order, w the weights, endo the per-cell sheath width um, bm the
    per-cell membrane weight -- 0 for a type without one). `sided` (per cell, None = none) marks
    the lining: its membrane is on its abluminal face only, read off `side`
    (compartments.radial_field), and runs on along its contacts with the media, where an
    endothelium's membrane is whatever touches it (a junction with no sheath carries none
    otherwise). float32 (z, y, x)."""
    bm = np.asarray(bm, np.float64)
    n = len(bm)
    sided = np.zeros(n, bool) if sided is None else np.asarray(sided, bool)
    return _sheets(c0, nb, w, endo, bm * BM_UM, sided, sided, side, shape, spacing, periodic)


def lamina_sheet(c0, nb, w, endo, t_iel, side, shape, spacing, periodic=(False, True, True)):
    """The internal elastic laminae on the render block: every voxel's volume share of a slab
    t_iel[c] um thick (the IEL_UM of the tube whose endothelium spawned cell c, 0 for every other
    cell) on the ABLUMINAL face of each such cell (`side` = compartments.radial_field), including
    where it meets a smooth muscle cell with no sheath between -- the lamina runs between the
    endothelium and the media -- and never between two lining cells (kernels.sheet_density's
    per-pair junction rule). Built from the cells, it is as wavy as their basal faces are: the
    endothelium lines the lumen, and its lamina follows it rather than a cylinder. Where the
    lining leaves a gap the lamina has one too. float32 (z, y, x)."""
    t_iel = np.asarray(t_iel, np.float64)
    on = t_iel > 0.0
    return _sheets(c0, nb, w, endo, t_iel, on, on, side, shape, spacing, periodic)


def _smooth(field, sigma_um, spacing):
    """A Gaussian blur of a block field, sigma in um per axis: y and x wrap (the block is the
    period), z holds its edge planes."""
    sig = [float(sigma_um) / float(s) for s in spacing]
    return ndi.gaussian_filter(np.asarray(field, np.float32), sig,
                               mode=("nearest", "wrap", "wrap")).astype(np.float32)


def _noise(seed, key, shape, sigma_um, spacing):
    """A frozen unit-variance noise field on the block, keyed on the materials side stream by
    `key` (a material and a role), smoothed over sigma_um (0 = white)."""
    z = rng_for(seed, "materials", *key).standard_normal(tuple(shape), dtype=np.float32)
    if sigma_um > 0.0:
        z = _smooth(z, sigma_um, spacing)
    return ((z - z.mean()) / (z.std() + 1e-12)).astype(np.float32)


def _by_kind(table, comps, cid, spacing):
    """A per-compartment-KIND value ({kind: value}, absent kinds 0) on the block, blurred over
    KIND_SMOOTH_UM so a kind boundary leaves no step."""
    lut = np.array([float(table.get(c.kind, 0.0)) for c in comps], np.float32)
    if not lut.any():
        return None
    return _smooth(lut[np.asarray(cid, np.int64)], KIND_SMOOTH_UM, spacing)


def _wrap_edt(mask, spacing, reach_um):
    """The distance (um) from every voxel to the nearest voxel of `mask` (0 on it), with the
    lateral axes wrapped by padding: exact up to reach_um."""
    nz, ny, nx = mask.shape
    py = min(ny, int(np.ceil(reach_um / spacing[1])) + 2)
    px = min(nx, int(np.ceil(reach_um / spacing[2])) + 2)
    m = np.pad(mask, ((0, 0), (py, py), (px, px)), mode="wrap")
    if not m.any():
        return np.full(mask.shape, np.inf, np.float32)
    d = ndi.distance_transform_edt(~m, sampling=spacing)
    return d[:, py:py + ny, px:px + nx].astype(np.float32)


def _tube_dirs(c, pts, helix_deg):
    """A tube layer's collagen direction at points (x, y, z) um: circumferential in the media,
    a helix of helix_deg off the axis in the adventitia, axial elsewhere; and its coherence (0
    beyond the chart's reach, where the chart has no axis to give)."""
    from geometry import compartments as C
    ch = C.tube_chart(pts, c.chart, c.chart["px"], c.chart["py"])
    if c.kind == "media":
        e1 = ch["e_c"]
    elif c.kind == "adventitia":
        a = np.deg2rad(float(helix_deg))
        e1 = np.cos(a) * ch["t"] + np.sin(a) * ch["e_c"]
    else:
        e1 = ch["t"]
    return e1, np.where(ch["far"], 0.0, 1.0)


def _directions(comps, cid, flat, grid, helix_deg):
    """The tissue's own direction (x, y, z) and its coherence at the block voxels `flat`: each
    compartment's frame e1 (a bundle's or the background's director; a tube layer's chart)."""
    from geometry import compartments as C
    e1 = np.zeros((len(flat), 3))
    e1[:, 0] = 1.0
    S = np.zeros(len(flat))
    cf = np.asarray(cid).ravel()[flat]
    for c in comps:
        m = cf == c.cid
        if not m.any():
            continue
        pts = C.grid_points(grid, flat[m])
        if c.chart is not None and c.chart.get("kind") == "tube":
            d, s = _tube_dirs(c, pts, helix_deg)
        else:
            d, _, _, s = c.frame(pts)
        e1[m] = np.asarray(d, np.float64)
        S[m] = np.asarray(s, np.float64)
    return e1, S


def collagen(spec, seed, cells, space, vf, comps, cid, grid):
    """Interstitial fibrillar collagen (module docstring): its volume share on the block and the
    share of its target it realised. `cells` is the cell mask, `space` the extracellular space it
    may fill (tissue, no cell), `vf` the per-kind volume share already on the block.

    FIBRES ARE OBJECTS, the brief's curve primitive: starts are a frozen uniform pool thinned to
    a density of VF x FILL / (fibre cross-section x mean length) per um^3 of space, so a dense
    kind holds more fibres, not brighter ones; each walks both ways along the direction field
    (kernels.fibre_splat), crimped, and stops where it meets a cell; the walk is splatted, blurred
    to the fibre thickness and saturated (1 - exp(-density)). A first version convolved frozen
    noise along the field and thresholded it (the brief's LIC form), but a streamline stopped at
    a cell after a step or two averages almost nothing, so its value spread was 3-5x that of an
    open-matrix streamline: one global threshold filled thin gaps and left whole open regions
    empty or full -- blobs, not fibres (2026-12-01, the heart tile)."""
    spacing = tuple(float(s) for s in grid.spacing)
    shape = tuple(int(s) for s in grid.shape)
    sel = space & (vf > 1e-4)
    out = np.zeros(shape, np.float32)
    if not sel.any():
        return out, 0.0
    if kernels.fibre_splat is None:
        raise ImportError("geometry.matrix.collagen needs numba (kernels.fibre_splat). Install it "
                          "in the env: conda install -n synmac numba.")
    flat = np.flatnonzero(sel)
    # 1. the tissue's own direction, mixed toward a frozen random one by 1 - COHERENCE x S
    e1, S = _directions(comps, cid, flat, grid, spec["helix_deg"])
    s_eff = (float(spec["coherence"]) * S)[:, None]
    if np.any(s_eff < 1.0):
        rnd = np.stack([_noise(seed, ("collagen", "tangle", a), shape, TANGLE_UM, spacing).ravel()[flat]
                        for a in range(3)], 1)
        rnd /= np.linalg.norm(rnd, axis=1, keepdims=True) + 1e-12
        e1 = s_eff * e1 + (1.0 - s_eff) * rnd
    e1 /= np.linalg.norm(e1, axis=1, keepdims=True) + 1e-12
    # 2. within WRAP_UM of a cell the fibres turn along its surface (the outward normal is minus
    # the gradient of the blurred cell indicator, in um)
    wrap = float(spec["wrap_um"])
    if wrap > 0.0 and cells.any():
        chi = _smooth(cells.astype(np.float32), WRAP_NORMAL_UM, spacing)
        g = np.stack([np.gradient(chi, spacing[0], axis=0),
                      (np.roll(chi, -1, 1) - np.roll(chi, 1, 1)) / (2.0 * spacing[1]),
                      (np.roll(chi, -1, 2) - np.roll(chi, 1, 2)) / (2.0 * spacing[2])], -1)
        g = g.reshape(-1, 3)[flat][:, ::-1]                      # (x, y, z)
        gn = np.linalg.norm(g, axis=1)
        n = -g / np.maximum(gn, 1e-12)[:, None]
        # the EDT runs between voxel centres, so a voxel touching a cell reads one lateral voxel:
        # that much is free, and a fibre touching a cell runs fully along it
        dist = _wrap_edt(cells, spacing, 4.0 * wrap).ravel()[flat]
        dist = np.maximum(dist - 1.1 * spacing[2], 0.0)
        om = np.where(gn > 1e-6, np.exp(-dist / wrap), 0.0)[:, None]
        tan = e1 - (e1 * n).sum(1, keepdims=True) * n
        tn = np.linalg.norm(tan, axis=1, keepdims=True)
        tan = np.where(tn > 1e-6, tan / np.maximum(tn, 1e-12), e1)
        e1 = (1.0 - om) * e1 + om * tan
        e1 /= np.linalg.norm(e1, axis=1, keepdims=True) + 1e-12
    dirs = np.zeros(shape + (3,), np.float32)
    dirs.reshape(-1, 3)[flat] = e1[:, ::-1]                      # array order (z, y, x)
    # the outward cell normal the walk slides along (0 where no cell is near)
    normals = np.zeros(shape + (3,), np.float32)
    if wrap > 0.0 and cells.any():
        normals.reshape(-1, 3)[flat] = np.where(gn[:, None] > 1e-6, n, 0.0)[:, ::-1]
    # 3. the starts: a frozen uniform pool over the block, thinned by the local fibre density;
    # 4. each walked and splatted. A fibre stopped at a cell or a z face is short, so the first
    # round fills about half its target (0.49 on the heart tile): a second round, from its own
    # pool, adds the shortfall the first one's occupancy measured
    r = 0.5 * float(spec["fibre_um"])
    length = float(spec["length_um"])
    lam = vf * np.float32(float(spec["fill"]) / (np.pi * r * r * length))   # fibres per um^3
    v_block = float(np.prod(shape)) * float(np.prod(spacing))
    ph = _noise(seed, ("collagen", "crimp"), shape, 2.0 * float(spec["crimp_period_um"]), spacing)
    mask = np.ascontiguousarray(sel)
    pts = np.zeros(shape, np.float64)
    dv = float(np.prod(spacing))
    target = float(vf[sel].sum()) * float(spec["fill"]) * dv
    sig = r / 1.1775                                     # FWHM = fibre_um

    def occupancy(points):
        # splatted points -> volume share: the material, blurred to the fibre's thickness and
        # saturated (two fibres crossing do not hold more than the voxel)
        dens = points * (np.pi * r * r * FIBRE_STEP_UM / dv)
        dens = ndi.gaussian_filter(dens, [sig / spacing[0], sig / spacing[1], sig / spacing[2]],
                                   mode=("nearest", "wrap", "wrap"))
        return ((1.0 - np.exp(-dens)) * space).astype(np.float32)

    gain = 1.0
    for rnd_i in range(2):
        n_pool = int(min(np.ceil(1.2 * gain * float(lam[sel].max()) * v_block), MAX_FIBRES))
        rng = rng_for(seed, "materials", "collagen", "starts", rnd_i)
        u = rng.random((n_pool, 4))
        starts = u[:, :3] * np.array(shape, float) - np.array([0.5, 0.0, 0.0])
        near = (np.clip(np.floor(starts[:, 0] + 0.5), 0, shape[0] - 1).astype(np.int64),
                np.floor(starts[:, 1] + 0.5).astype(np.int64) % shape[1],
                np.floor(starts[:, 2] + 0.5).astype(np.int64) % shape[2])
        born = sel[near] & (u[:, 3] < gain * lam[near] * v_block / max(n_pool, 1))
        lengths = length * np.exp(LENGTH_SD * rng_for(seed, "materials", "collagen", "lengths",
                                                      rnd_i).standard_normal(n_pool)[born]
                                  - 0.5 * LENGTH_SD ** 2)
        kernels.fibre_splat(np.ascontiguousarray(starts[born]), np.ascontiguousarray(lengths),
                            np.ascontiguousarray(CRIMP_PHASE_SD * ph[near][born], np.float64),
                            dirs, normals, mask, spacing, FIBRE_STEP_UM, float(spec["crimp_um"]),
                            float(spec["crimp_period_um"]), pts)
        if rnd_i == 0:
            got = float(occupancy(pts)[sel].sum()) * dv
            gain = max(target / max(got, 1e-12) - 1.0, 0.0)
            if gain < 0.05:
                break
    out = occupancy(pts)
    return out, float(out[sel].sum() * dv / max(target, 1e-12))


def _grid_points(grid, flat):
    from geometry import compartments as C
    return C.grid_points(grid, flat)


def ground(spec, seed, space, level, grid):
    """The ground substance: a per-kind level (already on the block) times a mild lognormal
    texture of correlation GAG_UM, in the extracellular space only."""
    spacing = tuple(float(s) for s in grid.spacing)
    s = float(spec["s"])
    tex = np.exp(s * _noise(seed, ("gag",), grid.shape, float(spec["corr_um"]), spacing)
                 - 0.5 * s * s)
    return (level * tex * space).astype(np.float32)


def fenestrae(seed, holes, grid):
    """What of the elastic lamina is left after its holes, a volume share in [0, 1] on the block:
    smoothstep((z - z_q) / IEL_HOLE_RAMP + 1/2), z a frozen unit-variance noise smoothed over
    IEL_HOLE_SIGMA_UM (keyed ('elastin', 'holes') on the materials stream) and z_q its quantile at
    `holes`, so about that share of the sheet is gone, in ~2 um holes that open and close from
    one z plane to the next. 1 everywhere at holes 0."""
    from scipy.special import ndtri
    shape = tuple(int(s) for s in grid.shape)
    if holes <= 0.0:
        return np.ones(shape, np.float32)
    spacing = tuple(float(s) for s in grid.spacing)
    z = _noise(seed, ("elastin", "holes"), shape, IEL_HOLE_SIGMA_UM, spacing)
    u = np.clip((z - float(ndtri(min(holes, 0.999)))) / IEL_HOLE_RAMP + 0.5, 0.0, 1.0)
    return (u * u * (3.0 - 2.0 * u)).astype(np.float32)


def ecm_fields(spec, seed, labels, basement, lamina, support, cid, comps, grid):
    """The extracellular matrix of one render block (module docstring): {material: volume share
    (z, y, x) float32} over MATERIALS, and a report. `spec` the tile's ECM spec
    (flexible_types.sample_ecm), `labels` the cell ids after the sheath, `basement` and `lamina`
    the sheets basement_sheet and lamina_sheet already laid from the partition's costs (None:
    none), `support` the tissue, `cid` the block's compartment map, `comps` the compartments,
    `grid` the block grid (um)."""
    import time
    t0 = time.time()
    spacing = tuple(float(s) for s in grid.spacing)
    shape = tuple(int(s) for s in grid.shape)
    cells = np.asarray(labels) > 0
    support = np.asarray(support, bool)
    space = support & ~cells
    out = {}
    # two cells' sheets may overlap in a voxel (a contact both lay theirs on); a share is at most
    # the whole voxel
    basement = None if basement is None else np.minimum(np.asarray(basement, np.float32), 1.0)
    lamina = None if lamina is None else np.minimum(np.asarray(lamina, np.float32), 1.0)
    glass = np.isin(np.asarray(cid), [c.cid for c in comps if c.kind == "glass"])
    if basement is not None and not glass.any():
        out["basement"] = np.asarray(basement, np.float32)
    elif basement is not None:
        d = _wrap_edt(glass, spacing, BM_CLEAR_UM[1] + 1.0)
        lo, hi = BM_CLEAR_UM
        keep = np.clip((d - lo) / (hi - lo), 0.0, 1.0)
        out["basement"] = (np.asarray(basement, np.float32) * keep * keep * (3.0 - 2.0 * keep)
                           ).astype(np.float32)
    else:
        out["basement"] = np.zeros(shape, np.float32)
    t1 = time.time()
    vf = _by_kind(spec["collagen"]["vf"], comps, cid, spacing)
    if vf is None:
        out["collagen"], fill = np.zeros(shape, np.float32), 0.0
    else:
        out["collagen"], fill = collagen(spec["collagen"], seed, cells, space, vf, comps, cid, grid)
    t2 = time.time()
    lv = _by_kind(spec["gag"]["level"], comps, cid, spacing)
    out["gag"] = (np.zeros(shape, np.float32) if lv is None
                  else ground(spec["gag"], seed, space, lv, grid))
    out["elastin"] = (np.zeros(shape, np.float32) if lamina is None else
                      (np.asarray(lamina, np.float32) * np.float32(spec["elastin"]["level"])
                       * fenestrae(seed, float(spec["elastin"].get("holes", 0.0)), grid)
                       ).astype(np.float32))
    t3 = time.time()
    dv = float(np.prod(spacing))
    report = dict(
        collagen_fill=fill,
        collagen_in_cells=float(out["collagen"][cells].sum() / max(out["collagen"].sum(), 1e-12)),
        gag_in_cells=float(out["gag"][cells].sum() / max(out["gag"].sum(), 1e-12)),
        basement_area_um2=float(out["basement"].sum() * dv / BM_UM),
        elastin_um3=float(out["elastin"].sum() * dv),
        t_basement=t1 - t0, t_collagen=t2 - t1, t_rest=t3 - t2)
    return out, report
