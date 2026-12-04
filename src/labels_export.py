"""Exact 2D label export (Phase 2).

The generator already knows everything about the scene it rendered -- which cell owns each voxel,
which structure each voxel sits in, every cell's type and geometry. This module collapses that
3D truth to the 2D frame the model sees, through the SAME optics that made the image, so the labels
line up with the pixels. Nothing here is segmented out of the image: every array is a deterministic
readout of the generator's own state.

Outputs per frame:
  inst         uint32 [H, W]  cell instance ids (same ids as the GeoJSON polygons)
  nuc          uint8  [H, W]  1 = nucleus pixel of a VISIBLE cell
  type_map     uint8  [H, W]  0 = background, 1..K_true = type (sample order), 255 = ignore
  context_map  uint8  [H, W]  0 = background tissue, 1.. = structure kind (cfg.CONTEXT_KINDS)
  cells        structured array, one row per present instance (see CELL_DTYPE)

A cell is VISIBLE if its 2D area >= cfg.VIS["min_area_px"]; a type is PRESENT if it has at least
cfg.VIS["min_visible_cells"] visible cells. Pixels of invisible cells and of non-present types get
the ignore label, so the loss is never charged where there is too little evidence.
"""
import numpy as np
from scipy import ndimage as ndi

from optics import kryostat, mask_collapse
from artifacts import lift_slab, extend_z
import config as cfg

CELL_DTYPE = np.dtype([
    ("id",         np.int32),
    ("type_idx",   np.int32),   # 1..K_true, index into the sample's type order (0 = n/a)
    ("context",    np.int32),   # 0 = background tissue, 1.. = cfg.CONTEXT_KINDS
    ("visible",    np.bool_),
    ("area_px",    np.int32),
    ("cy",         np.float32),
    ("cx",         np.float32),
    ("radius_vox", np.float32),
    ("elong",      np.float32),
    ("polar_deg",  np.float32),
    ("azim_deg",   np.float32),
])


def _collapse(vol3d, opt, shift, n_ext, mask_pct, periodic=False):
    """Section a 3D label volume and collapse it to 2D through the optics, matching exactly how the
    cell mask is produced in render_frame (same kryostat + detachment lift)."""
    sub, sub_z = kryostat(vol3d, opt)
    if shift is not None:
        sub, sub_z = lift_slab(sub, shift, n_ext), extend_z(sub_z, n_ext, opt.um_per_pz)
    out, _ = mask_collapse(sub, sub_z, opt, mask_pct=mask_pct, periodic=periodic)
    return out


def split_pieces(inst):
    """Every connected piece of an instance becomes its own instance, the largest keeping the
    cell's id and the rest numbered on after the largest id. Returns (inst, parent) with parent
    {new id: cell id}.

    WHAT A REAL TILE SHOWS (Max, 2026-11-29): a cell crossing the tile edge appears in a real crop
    as separate profiles, never as one object with halves on opposite edges -- a crop-based model
    cannot learn to join those, so the 2D truth must not either. On a tile that IS the period
    (P = tile) this splits the halves the periodic collapse joined (4.9% of 512 px region
    instances, 14.1% of 160 px tile instances in the 2026-11-29 smoke test); on a tile cropped out
    of a larger period it splits a cell the crop window cuts twice."""
    inst = np.asarray(inst)
    out = inst.astype(np.uint32, copy=True)
    parent = {}
    nxt = int(out.max()) + 1
    for n, slc in enumerate(ndi.find_objects(out.astype(np.int64)), start=1):
        if slc is None:
            continue
        m = out[slc] == n
        cc, k = ndi.label(m)
        if k <= 1:
            continue
        sizes = np.bincount(cc.ravel())[1:]
        for piece in np.argsort(-sizes, kind="stable")[1:] + 1:
            out[slc][cc == piece] = nxt
            parent[nxt] = n
            nxt += 1
    return out, parent


def _context_of_index(struct_idx, arch, context_kinds):
    """structure instance index (into arch.Structures) -> context id (0 bg, 1.. kind)."""
    if struct_idx < 0 or arch is None or struct_idx >= len(arch.Structures):
        return 0
    kind = getattr(arch.Structures[struct_idx], "kind", None)
    return (context_kinds.index(kind) + 1) if kind in context_kinds else 0


def build_frame_labels(cell2d, nuc_labels3d, field, types, info, type_names, opt,
                       shift=None, n_ext=0, context_kinds=None,
                       min_area_px=None, min_visible_cells=None, periodic=False, crop=None,
                       id_parent=None):
    """Collapse the generator's 3D truth to the 2D label set. `cell2d` is the already-collapsed
    instance map from render_frame (reused so `inst` matches the GeoJSON exactly), already CROPPED
    to the tile and SPLIT into pieces (split_pieces); `crop` is the (y, x) slice pair that cut the
    tile out of the period block, and `id_parent` maps a piece's id to its cell's id, so a piece
    inherits its cell's type, shape and context. The 3D volumes (nuclei, contexts) are collapsed on
    the whole period (`periodic` joins across its wrap) and cropped the same way. `type_names` is
    the sample's canonical type order (list(CellTypes)); `types` maps cell id -> type name."""
    context_kinds = cfg.CONTEXT_KINDS if context_kinds is None else context_kinds
    min_area_px = cfg.VIS["min_area_px"] if min_area_px is None else min_area_px
    min_visible_cells = cfg.VIS["min_visible_cells"] if min_visible_cells is None else min_visible_cells
    arch = info.get("arch")
    crop = (slice(None), slice(None)) if crop is None else tuple(crop)
    id_parent = {} if id_parent is None else id_parent

    inst = np.ascontiguousarray(cell2d).astype(np.uint32)
    H, W = inst.shape
    type_index = {name: i + 1 for i, name in enumerate(type_names)}   # 1..K_true

    # --- per-cell geometry / visibility, from the exact scene state ---
    ids = [int(n) for n in np.unique(inst) if n != 0]
    r_short_vox, centres_vox = info["r_short_vox"], info["centres_vox"]
    # the record's geometry columns (equivalent radius, elongation, axis angles): display only
    geoms = info.get("geoms", {})
    labels3d = field["labels"] if (field is not None) else None

    rows, visible_of, typeidx_of = [], {}, {}
    visible_count = {}
    min_frac = float(cfg.VIS.get("min_frac", 0.0))
    cell_context = info.get("cell_context")
    for n in ids:
        m = inst == n
        area = int(m.sum())
        c = id_parent.get(n, n)          # the cell this piece belongs to
        tname = types.get(c)
        tidx = type_index.get(tname, 0)
        g = geoms.get(c)
        # a sliver of a big cell is not a visible cell: see config.VIS["min_frac"]. r_short is the
        # cell's cross-section short semi-axis, lateral voxels (geometry.shape)
        r_short = float(r_short_vox.get(c, 0.0))
        vis = area >= max(min_area_px, min_frac * np.pi * r_short ** 2)
        # context from the cell's own centre voxel in the structure-label volume
        ctx = 0
        if cell_context is not None:
            ctx = int(cell_context.get(c, 0))
        elif labels3d is not None and c in centres_vox:
            cx, cy, cz = centres_vox[c]
            nz, ny, nx = labels3d.shape
            si = int(labels3d[int(np.clip(cz, 0, nz - 1)),
                              int(np.clip(cy, 0, ny - 1)),
                              int(np.clip(cx, 0, nx - 1))])
            ctx = _context_of_index(si, arch, context_kinds)
        ys, xs = np.nonzero(m)
        rows.append((n, tidx, ctx, vis, area,
                     float(ys.mean()) if area else 0.0,
                     float(xs.mean()) if area else 0.0,
                     float(g.RADIUS.v) if g is not None else 0.0,
                     float(g.ELONG.v) if g is not None else 0.0,
                     float(g.POLAR_DEG.v) if g is not None else 0.0,
                     float(g.AZIM_DEG.v) if g is not None else 0.0))
        visible_of[n] = vis
        typeidx_of[n] = tidx
        if vis and tname is not None:
            visible_count[tname] = visible_count.get(tname, 0) + 1
    cells = np.array(rows, dtype=CELL_DTYPE) if rows else np.empty(0, dtype=CELL_DTYPE)

    # a type is present if it has enough visible cells; non-present -> ignore in type_map
    present = np.array([visible_count.get(name, 0) >= min_visible_cells for name in type_names],
                       dtype=bool)
    present_type = {name for name, p in zip(type_names, present) if p}

    # --- type_map: bg 0, type 1..K_true for visible cells of present types, else ignore ---
    type_map = np.zeros((H, W), np.uint8)
    for n in ids:
        tname = types.get(id_parent.get(n, n))
        if visible_of[n] and tname in present_type:
            type_map[inst == n] = typeidx_of[n]
        else:
            type_map[inst == n] = cfg.IGNORE_LABEL

    # --- nucleus mask (visible cells only) ---
    # cell and nucleus footprints are collapsed independently through the PSF, so at a boundary
    # they can disagree by a pixel. A nucleus pixel is only honest where the collapsed nucleus id
    # equals the collapsed CELL id at that pixel (the nucleus sits inside its own cell's body), so
    # require nuc2d == inst; that also guarantees nuc is a subset of the visible-cell footprint.
    nuc = np.zeros((H, W), np.uint8)
    if nuc_labels3d is not None and nuc_labels3d.any():
        nuc2d = _collapse(nuc_labels3d, opt, shift, n_ext, mask_pct=0.95,
                          periodic=periodic)[crop]
        # a nucleus pixel belongs to whichever PIECE of its cell it lies in
        cell_of = inst.astype(np.int64)
        for piece, c in id_parent.items():
            cell_of[inst == piece] = c
        vis = np.zeros(int(inst.max()) + 1, bool)
        vis[[n for n in ids if visible_of[n]]] = True
        nuc[(nuc2d > 0) & (nuc2d == cell_of) & vis[inst]] = 1

    # --- context_map: structure kind per pixel ---
    context_map = np.zeros((H, W), np.uint8)
    if info.get("context_vol") is not None:
        # v4: the compartment kind of every block voxel, mapped to a context (config.KIND_TO_CONTEXT)
        cv = np.asarray(info["context_vol"]).astype(np.int32)
        if cv.any():
            ctx2d = _collapse(cv, opt, shift, n_ext, mask_pct=0.90, periodic=periodic)[crop]
            context_map[...] = np.asarray(ctx2d, np.uint8)
    elif labels3d is not None and (labels3d >= 0).any():
        # shift so structure index 0 is not swallowed as background by mask_collapse (bg -1 -> 0)
        shifted = np.where(labels3d >= 0, labels3d.astype(np.int32) + 1, 0)
        struct2d = _collapse(shifted, opt, shift, n_ext, mask_pct=0.90)[crop]
        for v in np.unique(struct2d):
            if v > 0:
                context_map[struct2d == v] = _context_of_index(int(v) - 1, arch, context_kinds)

    return dict(inst=inst, nuc=nuc, type_map=type_map, context_map=context_map,
                cells=cells, type_names=list(type_names), present=present,
                context_kinds=list(context_kinds))
