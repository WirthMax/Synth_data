"""Signed distances: the language compartments are written in (v4 brief, Stage 1a).

A compartment is a region with a signed distance phi -- negative inside, zero on its boundary,
positive outside, in um -- so "which compartment owns this point" is a sign test, "how deep inside
is it" is a number, and building a region out of others is arithmetic on phi instead of voxel
bookkeeping. The brief's operations are here and nothing more: union, intersection, difference,
offset, shells between two offsets, and the smooth union for joints that must not crease.

Three rules every function here keeps, because the compartments are built from them:
  * POINTS ARE (x, y, z) IN um and arrays are (z, y, x) (CLAUDE.md invariant 3); the lateral
    period is given as the named pair (px, py), never as a tuple in either axis order, because the
    two orders disagree silently on a square tile.
  * NOTHING IS A STAIRCASE IN THETA. A region's size enters counts from volume (N_k = PACK |C_k| /
    sum pi mu), so it must move continuously when a boundary moves: `smooth_volume` counts the
    partial volume of the boundary voxels, and `level_sdf` turns a smooth field thresholded at a
    level into a distance that slides with the level. `mask_sdf` exists only for inputs that ARE
    binary; a thresholded smooth field must not go through it.
  * Exact Euclidean distance is not promised after a union or a difference (the min/max of two
    distances is a bound, exact outside a union and inside an intersection); what is promised is
    the sign, the zero set, and |grad phi| <= 1 wherever the inputs have it. That is what the
    priority map and the soft births need.
"""
import numpy as np
from scipy import ndimage as ndi


def min_image(d, px=None, py=None):
    """Displacements (..., 3) in (x, y, z) wrapped to the nearest periodic image on the lateral
    axes whose period is given (None = open). z is never periodic: the section is cut from bulk."""
    d = np.array(d, np.float64 if np.asarray(d).dtype != np.float32 else np.float32, copy=True)
    if px is not None:
        d[..., 0] -= px * np.round(d[..., 0] / px)
    if py is not None:
        d[..., 1] -= py * np.round(d[..., 1] / py)
    return d


def union(a, b):
    """Inside either: min(phi_a, phi_b)."""
    return np.minimum(a, b)


def intersect(a, b):
    """Inside both: max(phi_a, phi_b)."""
    return np.maximum(a, b)


def difference(a, b):
    """Inside a but not b: max(phi_a, -phi_b). A tube's wall is its outer offset minus its lumen."""
    return np.maximum(a, -b)


def offset(phi, r):
    """The region grown by r um (shrunk for r < 0): phi - r."""
    return phi - r


def shell(phi, inner, outer):
    """The layer between the offsets inner < outer of one region, as a signed distance:
    max(phi - outer, inner - phi). With phi a tube's distance from its centreline (radius 0),
    shell(phi, r_lumen, r_lumen + t) is a wall of thickness t; with phi a sheet's distance from its
    mid-surface, shell(phi, -t/2, t/2) is a septum t thick."""
    return np.maximum(phi - outer, inner - phi)


def smooth_union(a, b, h):
    """-h log(exp(-a/h) + exp(-b/h)): a union without the crease min() leaves where two regions
    meet, for joints that grow out of each other (a process into a body, a branch into a vessel).
    It is never above min(a, b), and exactly h log 2 below it where a = b, so it SWELLS the union
    by up to h log 2 um there; h -> 0 is the plain union. Evaluated as min(a, b) - h log(1 +
    exp(-|a - b| / h)), which neither overflows nor loses the small term."""
    h = max(float(h), 1e-6)
    a = np.asarray(a)
    b = np.asarray(b)
    return np.minimum(a, b) - h * np.log1p(np.exp(-np.abs(a - b) / h))


def smooth_volume(phi, dv, h):
    """The volume of {phi < 0} with the boundary voxels counted by how much of them is inside:
    each voxel adds clip(0.5 - phi / h, 0, 1) x dv, h the voxel's width in phi units (its
    smallest spacing in um for a true distance). Counting whole voxels makes |C_k| -- and with it
    every count from volume -- jump by a voxel each time the boundary crosses a voxel centre; this
    is continuous in anything that moves phi continuously, and for a sphere of radius >= 4 voxels
    lies within 1% of the exact volume."""
    h = max(float(h), 1e-12)
    return float(np.clip(0.5 - np.asarray(phi, np.float64) / h, 0.0, 1.0).sum() * dv)


def level_sdf(psi, level, spacing, periodic=(False, True, True)):
    """A smooth field thresholded at `level` as a signed distance: phi = (level - psi) / |grad psi|
    in um, negative where psi > level. First order, so exact only near the boundary -- which is
    where it is used (the priority map, the edge of the support) -- and continuous in `level`: the
    tissue footprint thresholded at COVER then slides with COVER instead of stepping a voxel at a
    time, as a binary mask's distance transform would. The gradient is a central difference on
    `spacing` (um per axis, array order), wrapped on the periodic axes and one-sided at open ends;
    it is floored at 1e-6 of the field's spread per um so a flat field gives a large distance
    instead of a division by zero."""
    psi = np.asarray(psi, np.float64)
    g2 = np.zeros_like(psi)
    for ax, (s, per) in enumerate(zip(spacing, periodic)):
        if psi.shape[ax] < 2:
            continue
        if per:
            g = (np.roll(psi, -1, ax) - np.roll(psi, 1, ax)) / (2.0 * s)
        else:
            g = np.gradient(psi, s, axis=ax)
        g2 += g * g
    floor = 1e-6 * (float(psi.max() - psi.min()) + 1e-12) / max(float(min(spacing)), 1e-12)
    return ((level - psi) / np.maximum(np.sqrt(g2), floor)).astype(np.float32)


def mask_sdf(mask, spacing, periodic=(False, True, True)):
    """Signed Euclidean distance of a BINARY region (negative inside), in um, half a voxel
    corrected so the zero level sits between the last voxel in and the first out. Periodic axes are
    wrap-padded by half their length before the transform, so a region crossing the tile edge is
    measured across it. For binary inputs only (module docstring): fed a thresholded smooth field
    it is a staircase in the threshold."""
    mask = np.asarray(mask, bool)
    if not mask.any() or mask.all():
        # no boundary to measure from: everywhere outside (or inside) by more than the block
        return np.full(mask.shape, 1e6 if not mask.any() else -1e6, np.float32)
    pad = [(n // 2, n // 2) if per else (0, 0) for n, per in zip(mask.shape, periodic)]
    m = np.pad(mask, pad, mode="wrap") if any(p != (0, 0) for p in pad) else mask
    d_out = ndi.distance_transform_edt(~m, sampling=spacing)
    d_in = ndi.distance_transform_edt(m, sampling=spacing)
    half = 0.5 * float(min(spacing))
    phi = np.where(m, -(d_in - half), d_out - half)
    sl = tuple(slice(p[0], p[0] + n) for p, n in zip(pad, mask.shape))
    return phi[sl].astype(np.float32)
