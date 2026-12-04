import numpy as np
from scipy.spatial.transform import Rotation as R

import config as cfg
from parameter import CellContext
from render import render_marker
import tissue_direction as tdir
from sh_numba import sh_eval_numba
from frame_numba import body_frame_numba

# To prevent rerunning things if they already ran once
_QUAD = None
_FIT_DIRS = None


def _quad():
    global _QUAD
    if _QUAD is None:
        _QUAD = sphere_quadrature()
    return _QUAD

def fit_directions(n_theta=24, n_phi=48):
    """Cached unit directions for the containment tests."""
    global _FIT_DIRS
    if _FIT_DIRS is None or _FIT_DIRS[1] != (n_theta, n_phi):
        _FIT_DIRS = (sphere_quadrature(n_theta, n_phi)[0].astype(np.float64),
                     (n_theta, n_phi))
    return _FIT_DIRS[0]

def _sh_terms(u, L=4, l_min=2):
    """Yield real orthonormal spherical harmonics one at a time, in (l, m) order.
    Assumes `u` is a normalized Cartesian vector array: u[..., 0]=x, u[..., 1]=y, u[..., 2]=z.
    """
    x, y, z = u[..., 0], u[..., 1], u[..., 2]
    xx, yy, zz = x * x, y * y, z * z
    p = np.pi

    if l_min <= 0 <= L:
        yield np.broadcast_to(np.float64(0.5 * np.sqrt(1 / p)), x.shape)
    if l_min <= 1 <= L:
        c = np.sqrt(3 / (4 * p))
        yield c * y; yield c * z; yield c * x
    if l_min <= 2 <= L:
        yield 0.5 * np.sqrt(15 / p) * x * y
        yield 0.5 * np.sqrt(15 / p) * y * z
        yield 0.25 * np.sqrt(5 / p) * (3 * zz - 1.0)
        yield 0.5 * np.sqrt(15 / p) * x * z
        yield 0.25 * np.sqrt(15 / p) * (xx - yy)
    if l_min <= 3 <= L:
        yield 0.25 * np.sqrt(35 / (2 * p)) * y * (3 * xx - yy)
        yield 0.5 * np.sqrt(105 / p) * x * y * z
        yield 0.25 * np.sqrt(21 / (2 * p)) * y * (5 * zz - 1.0)
        yield 0.25 * np.sqrt(7 / p) * z * (5 * zz - 3.0)
        yield 0.25 * np.sqrt(21 / (2 * p)) * x * (5 * zz - 1.0)
        yield 0.25 * np.sqrt(105 / p) * z * (xx - yy)
        yield 0.25 * np.sqrt(35 / (2 * p)) * x * (xx - 3 * yy)
    if l_min <= 4 <= L:
        yield 0.75 * np.sqrt(35 / p) * x * y * (xx - yy)
        yield 0.75 * np.sqrt(35 / (2 * p)) * y * z * (3 * xx - yy)
        yield 0.75 * np.sqrt(5 / p) * x * y * (7 * zz - 1.0)
        yield 0.75 * np.sqrt(5 / (2 * p)) * y * z * (7 * zz - 3.0)
        yield (3 / 16) * np.sqrt(1 / p) * (35 * zz * zz - 30 * zz + 3.0)
        yield 0.75 * np.sqrt(5 / (2 * p)) * x * z * (7 * zz - 3.0)
        yield (3 / 8) * np.sqrt(5 / p) * (xx - yy) * (7 * zz - 1.0)
        yield 0.75 * np.sqrt(35 / (2 * p)) * x * z * (xx - 3 * yy)
        yield (3 / 16) * np.sqrt(35 / p) * (xx * (xx - 3 * yy) - yy * (3 * xx - yy))

def sh_eval(u, c, L=4, l_min=2, dtype=np.float32):
    """sum_j c_j Y_j(u), accumulated term by term so nothing large is materialised."""
    out = np.zeros(u.shape[:-1], dtype)
    sh_terms = list(_sh_terms(u, L, l_min))
    for cj, term in zip(c, sh_terms):
        if cj != 0.0:
            out += (cj * term).astype(dtype, copy=False)
    return out

def sh_basis(u, L=4, l_min=2):
    """Stacked basis, (..., n_lm). Only for small point sets -- see `_sh_terms`."""
    return np.stack(list(_sh_terms(u, L, l_min)), -1)

def sh_degrees(L=4, l_min=2):
    """The degrees of each basis column, so the spectrum can be applied per column."""
    return np.concatenate([np.full(2 * l + 1, l) for l in range(l_min, L + 1)])


def n_sh(L=4, l_min=2):
    """Compute the total number of spherical harmonics for given range of l."""
    return int(sh_degrees(L, l_min).size)


def sphere_quadrature(n_theta=48, n_phi=96):
    """Gauss-Legendre in cos(theta) x uniform in phi. Returns (u [N,3], w [N]), sum(w) = 4 pi."""
    ct, wct = np.polynomial.legendre.leggauss(n_theta)
    st = np.sqrt(np.maximum(1.0 - ct ** 2, 0.0))
    ph = (np.arange(n_phi) + 0.5) * (2.0 * np.pi / n_phi)
    u = np.stack([np.outer(st, np.cos(ph)),
                  np.outer(st, np.sin(ph)),
                  np.repeat(ct[:, None], n_phi, 1)], -1).reshape(-1, 3)
    w = np.repeat(wct[:, None], n_phi, 1).ravel() * (2.0 * np.pi / n_phi)
    return u, w

# finite-difference step shared by _rim_scale and its cached basis
_RIM_EPS = 1e-4


def _sh_eval(u, c, L=4, l_min=2):
    """General SH eval: fused numba kernel for the standard l=2..4 basis, numpy fallback else."""
    if sh_eval_numba is not None and (L, l_min) == (4, 2):
        return sh_eval_numba(u, c)
    return sh_eval(u, c, L, l_min)


class Boundary:
    """Support function r(u) = scale * exp(sum_j c_j Y_j(u)) of one contour.
    """
    __slots__ = ("c", "scale", "L", "l_min")

    def __init__(self, c, scale, L=4, l_min=2):
        self.c = np.ascontiguousarray(c, np.float64)
        self.scale = float(scale)
        self.L, self.l_min = L, l_min

    def __call__(self, u):
        return self.scale * np.exp(_sh_eval(u, self.c, self.L, self.l_min))

    def on_basis(self, B):
        return self.scale * np.exp(B @ self.c)


# Basis matrices on the fixed containment/quadrature directions are identical for every cell, so
# build each once and reuse. Keyed by the direction array's identity (the dir sets are themselves
# cached module globals, so their ids are stable).
_BASIS_BY_ID = {}


def _basis_for(dirs, L, l_min):
    """(B, B_pert) for a cached direction set: B on `dirs`, B_pert on its +/-eps perturbations."""
    key = (id(dirs), L, l_min)
    hit = _BASIS_BY_ID.get(key)
    if hit is None:
        e = np.eye(3) * _RIM_EPS
        p = np.concatenate([dirs[None] + e[:, None, :], dirs[None] - e[:, None, :]])   # (6, n, 3)
        p /= np.linalg.norm(p, axis=-1, keepdims=True)
        hit = _BASIS_BY_ID[key] = (sh_basis(dirs, L, l_min), sh_basis(p, L, l_min))
    return hit


def make_boundary(coeff, R, kappa, beta, L = 4, l_min = 2):
    """Return r(phi): the support function of one contour, volume normalised to (4/3)pi R^3.
Coeff holds all the randomness — one frozen row per cell.
In 2D the boundary is a Fourier series in the angle φ; in 3D it's the same idea with spherical harmonics over directions on the sphere.
The coefficients are amplitudes of global patterns, not points: each one perturbs the radius everywhere at once, at its own angular frequency.
w is a spectral envelope. beta tilts it (how much coarse vs fine detail), and it's then
renormalised so the total is 4πκ² — which makes rough mean exactly "SD of log-radius", independent of beta and L.
Multiplying coeff * w realises one specific cell's amplitudes: to be always positive, defined continuously in every direction.
The only thing left is the size. A quadrature over the sphere measures this shape's volume at scale = 1,
and scale is then set so the volume equals (4/3)πR³. So radius is the equivalent-sphere radius, whatever the roughness.
    """
    # compute the weight for each degree, such that all weights of a degree are equal
    w = sh_degrees(L, l_min).astype(float) ** -float(beta)
    # renormalization factor to ensure the area is correct
    # With this, changing beta only changes the kind of roughness, not the overall size of the cell.
    w = w * (kappa * np.sqrt(4.0 * np.pi) / np.sqrt((w ** 2).sum() + 1e-30))
    c = w * coeff

    # Compute quadrature to pinpoint size and then scale accordingly
    uq, wq = _quad()
    B_quad, _ = _basis_for(uq, L, l_min)
    gq = B_quad @ c
    # volume at scale = 1
    vol = float((np.exp(3.0 * gq) * wq).sum() / 3.0)
    scale = R * ((4.0 * np.pi / 3.0) / max(vol, 1e-30)) ** (1.0 / 3.0)
    return Boundary(c, scale, L, l_min)

def rotation_matrix(polar_deg=0.0, azim_deg=0.0, roll_deg=0.0):
    return R.from_euler('ZYZ', [azim_deg, polar_deg, roll_deg], degrees=True).as_matrix()


def _stretch(elong):
    """Volume-preserving ellipsoid semi-axes for an aspect ratio `elong` = LONG : SHORT.
    A = elong^(2/3) along body-z, B = elong^(-1/3) across, so A / B = elong exactly and
    A * B^2 = 1 always: elongation cannot leak into cell size.

    RENAMED MEANING (2026-11-16): this used to return (elong, elong^-1/2), so the realised
    long:short ratio was elong^1.5 -- ELONG 7 was a 18.5:1 needle and the wide prior's median type
    (ELONG ~6) had a cross-section radius of 0.41 R. Measured on the run13 eval set: median cell
    section diameter 4.7 um, smaller than a real nucleus. A stored ELONG from before that date
    means elong^1.5 in the new units.
    """
    e = float(elong)
    A = e ** (2.0 / 3.0)
    B = e ** (-1.0 / 3.0)
    return np.array([B, B, A])

def body_frame(grid, rot, centre = (0.0, 0.0, 0.0), elong=1.0):
    """Image coordinates -> (rho, phi) in the cell's rotated, un-stretched frame.
    Do this to prevent having to expensively re-derive the cells shape parameters """
    stretch = _stretch(elong)
    if body_frame_numba is not None:
        rot = np.eye(3) if rot is None else rot
        return body_frame_numba(grid, rot, centre, stretch)
    # numpy fallback: 1 centre, 2 rotate so the long axis is body-z, 3 unstretch ellipsoid
    d = (grid - np.asarray(centre, np.float32)).astype(np.float32, copy=False)
    if rot is not None:
        d = d @ np.asarray(rot, np.float32)
    d = d / stretch.astype(np.float32)
    rho = np.sqrt((d * d).sum(-1))
    return rho, d / np.maximum(rho, 1e-6)[..., None]
    


def centred_grid_3d(shape, spacing=1.0):
    """Full grid with the origin at the image centre -- the sandbox case in 3d."""
    nz, ny, nx = shape
    # set up bounding box of size nz, ny, nx but centered at 0,0,0. 
    # The spacing is the distance between pixels in each dimension.
    # Only relevant if the sampling is not isotropic, i.e. distances between 
    # pixels in z direction are larger.
    sz, sy, sx = (spacing,) * 3 if np.isscalar(spacing) else spacing
    z = (np.arange(nz, dtype=np.float32) - (nz - 1) / 2.0) * sz
    y = (np.arange(ny, dtype=np.float32) - (ny - 1) / 2.0) * sy
    x = (np.arange(nx, dtype=np.float32) - (nx - 1) / 2.0) * sx
    Z, Y, X = np.meshgrid(z, y, x, indexing="ij")
    return np.stack([X, Y, Z], -1)


def patch_grid(centre_xyz, reach, shape, spacing=None):
    """Box of half-width `reach` around a centre, clipped to the volume. `reach` is in LATERAL
    voxels; with `spacing` (sz, sy, sx) it is converted to plane indices per axis, so a centre that
    sits outside the block in z (a cell cut far from its middle) gets an EMPTY z-slice when its body
    cannot reach the block, instead of the whole stack. spacing=None is the old isotropic box."""
    nz, ny, nx = shape
    cx, cy, cz = centre_xyz
    if spacing is None:
        rz = ry = rx = reach
    else:
        sz, sy, sx = spacing
        rz, ry, rx = (int(np.ceil(reach / max(float(s), 1e-6))) + 1 for s in (sz, sy, sx))
    cz, cy, cx = int(np.floor(cz)), int(np.floor(cy)), int(np.floor(cx))
    return (slice(max(0, cz - rz), min(nz, cz + rz + 1)),
            slice(max(0, cy - ry), min(ny, cy + ry + 1)),
            slice(max(0, cx - rx), min(nx, cx + rx + 1)))


def mix_harmonics(sh, sh2, corr):
    """Nuclear coefficients correlated with the cell's at level `corr`, without resampling."""
    c = float(np.clip(corr, 0.0, 1.0))
    s = np.sqrt(1.0 - c * c)
    return c * np.asarray(sh, float) + s * np.asarray(sh2, float)

def to_world(offset_body, rot=None, elong=1.0):
    """Body-frame (un-stretched) offset -> world offset: re-apply the stretch, then rotate.

    A body-frame length means the same thing at every orientation only if it is built here
    and mapped out, never added directly in world coordinates.
    """
    o = np.asarray(offset_body, float) * _stretch(elong)
    return o if rot is None else np.asarray(rot, float) @ o

def territory_edge_distance(labels, spacing, periodic=False):
    """Distance (lateral voxels) from every voxel to the nearest CELL BOUNDARY actually realised in
    the packed tissue: a voxel is a boundary voxel if any of its six neighbours carries another
    label (another cell, or the gap), and gets distance 0.

    This is where the plasma membrane really is. The grown contour (r_c x GROW) is only where the
    cell WOULD end if nothing stopped it; in confluent tissue a neighbour stops it long before, so
    a marker localised at tau = 1 on the grown contour lit nothing at cell-cell contacts and
    same-type neighbours were separated by their nuclei alone -- the model then learned "cell =
    region around a nucleus". The block faces are NOT boundaries: a cell cut by the edge of the
    volume continues outside it, so no membrane is drawn along the tile border. One EDT for the
    whole block (~10 ms); every cell reads its own patch of it.

    `periodic` (the partition engine, whose tile wraps in y and x): the lateral faces ARE
    neighbours of each other, so the labels are wrap-padded by up to 128 voxels a side before the
    transform -- exact for every distance under 42 um."""
    if periodic:
        ny, nx = labels.shape[1], labels.shape[2]
        py, px = min(ny, 128), min(nx, 128)
        padded = np.pad(labels, ((0, 0), (py, py), (px, px)), mode="wrap")
        return territory_edge_distance(padded, spacing)[:, py:py + ny, px:px + nx]
    edge = np.zeros(labels.shape, bool)
    for ax in range(labels.ndim):
        a = [slice(None)] * labels.ndim
        b = [slice(None)] * labels.ndim
        a[ax], b[ax] = slice(1, None), slice(None, -1)
        diff = labels[tuple(a)] != labels[tuple(b)]
        edge[tuple(a)] |= diff
        edge[tuple(b)] |= diff
    if not edge.any():
        return np.full(labels.shape, 1e6, np.float32)
    return ndi.distance_transform_edt(~edge, sampling=spacing).astype(np.float32)


def territory_tau(f, edge_dist):
    """tau against the REALISED territory: inside the nucleus the usual radial fraction - 1 (so
    -1 at the centre, 0 at the envelope); outside it the fraction of the way from the nuclear
    envelope to the nearest territory boundary, dn / (dn + de) -- 0 at the envelope, exactly 1 on
    the boundary voxels, wherever the neighbours put them. `f` is a cell_fields dict stamped at
    grow = 1 (so its nuclear edge is the labelled one); `edge_dist` the matching patch of
    territory_edge_distance."""
    psi_n = f["psi_n"]
    dn = np.maximum(psi_n, 0.0)
    return np.where(psi_n < 0.0, f["nuc_r"] - 1.0,
                    dn / np.maximum(dn + edge_dist, 1e-6)).astype(np.float32)


def generate_single_cell_3d(Tape, geom, size=(128, 128, 128), spacing=1.0, L=4, l_min=2, i=0,
                            processes=None):
    """Sandbox: candidate i from the tape, centred in its own image, drawn by the v4 shape grammar
    (geometry.shape) in VOXEL units -- its volume (4/3) pi RADIUS^3 voxels (RADIUS is the
    equivalent-sphere radius here, as it always was in the sandbox), its frame from POLAR / AZIM /
    ROLL, its harmonics and nucleus draws the tape's row i, `processes` an optional
    CellProcesses. Returns the masks and coordinates the notebook plots: cell, nuc, d (rho /
    r_hat, 1 on the free contour), tau (-1 at a nucleus centre, 0 on its envelope, 1 on the
    membrane: the distance-transform tau the brief's Phase 5 uses everywhere), phi and the
    GrammarCell itself."""
    from geometry import shape as grammar
    grid = centred_grid_3d(size, spacing=spacing)
    rot = rotation_matrix(polar_deg=geom.POLAR_DEG.v, azim_deg=geom.AZIM_DEG.v,
                          roll_deg=geom.ROLL_DEG.v)
    vol = 4.0 / 3.0 * np.pi * float(geom.RADIUS.v) ** 3
    r_type, _ = grammar.type_ref_radius(geom, processes, vol)
    off = np.asarray(Tape["u_offdir"][i], float)
    off = np.broadcast_to(off, (3,)) if off.ndim == 0 else off
    cell = grammar.build_cell(0, ("sandbox", int(i)), np.zeros(3), rot, geom, processes, r_type,
                              1.0, Tape["sh"][i], Tape["sh2"][i], off, float(Tape["u_offmag"][i]),
                              target=vol)
    w = grammar.weight_for_volume(cell, vol)
    c = grammar.cost(cell, grid, w_cut=4.0 * w)
    f = grammar.stamp(cell, grid, 1.0)
    inside = c <= w
    nuc = f["nuc"] & inside
    sp = (spacing,) * 3 if np.isscalar(spacing) else tuple(spacing)
    dn = ndi.distance_transform_edt(~nuc, sampling=sp) if nuc.any() else np.full(c.shape, 1e6)
    de = ndi.distance_transform_edt(inside, sampling=sp)
    tau = np.where(nuc, f["nuc_r"] - 1.0, dn / np.maximum(dn + de, 1e-6)).astype(np.float32)
    return dict(cell=inside, nuc=nuc, d=np.sqrt(c / max(w, 1e-12)), tau=tau, phi=f["phi"],
                grammar=cell, w=w)


### Tissue
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter
from scipy import ndimage as ndi
import dataclasses


def vox_to_world(pts_xyz, shape, spacing):
    """(x,y,z) voxel indices -> the world coordinates centred_grid_3d uses."""
    nz, ny, nx = shape
    sz, sy, sx = spacing
    return (np.asarray(pts_xyz, float)
            - np.array([(nx - 1) / 2, (ny - 1) / 2, (nz - 1) / 2])) * np.array([sx, sy, sz])

def nuc_elong_fit(nuc_elong, elong, nuc_frac, slack=0.85):
    """The nucleus's own aspect ratio, pulled just far enough toward the cell's that the stretched
    nucleus still fits inside the stretched cell. Both bodies are volume-preserving ellipsoid
    stretches of their star shapes along the SAME axis, so a nucleus more elongated than its cell
    pokes out at the poles by (e_n / E)^(2/3), and a rounder one out of the flanks by
    (E / e_n)^(1/3); the containment fit in `_cell_fit` compares the two un-stretched radii and
    cannot see either. With c = slack / nuc_frac the room available, the admissible range is
    [E / c^3, E x c^1.5]: at nuc_frac 0.25 that is E/39 .. 6.3 E (free), at nuc_frac 0.7 only
    E/1.8 .. 1.3 E -- a nucleus that fills its cell must share its shape. A smooth clamp of the
    declared value, never a redraw."""
    c = max(float(slack) / max(float(nuc_frac), 1e-6), 1.0)
    return float(np.clip(nuc_elong, elong / c ** 3, elong * c ** 1.5))


def thin(pts, order, min_dist):
    keep = np.ones(len(pts), bool)
    for i, j in cKDTree(pts).query_pairs(float(min_dist), output_type="ndarray"):
        keep[i if order[i] > order[j] else j] = False
    return np.flatnonzero(keep)

def _smooth_z(w, XY_scale_vox=40.0, Z_scale_vox=40.0):
    """Smooth the frozen field and z-score it. The primitive psi and support_mask share."""
    z = gaussian_filter(w.astype(np.float32),
                        (float(Z_scale_vox), float(XY_scale_vox), float(XY_scale_vox)), truncate=3.0)
    return (z - z.mean()) / (z.std() + 1e-12)

def support_mask(w, XY_scale_vox=40.0, Z_scale_vox=40.0, cover=0.75, psi = None):
    """Smooth the frozen field, then threshold at a quantile so `cover` IS the realised fraction."""
    z = _smooth_z(w, XY_scale_vox, Z_scale_vox) if psi is None else np.asarray(psi, np.float32)
    # cover=0 is the empty-tile null: the quantile at 1.0 would otherwise keep the single max voxel,
    # so an honest zero-cell tile needs an explicit all-False support.
    if float(cover) <= 0.0:
        return np.zeros(z.shape, bool)
    return z >= np.quantile(z, 1.0 - float(np.clip(cover, 0.0, 1.0)))


class TapeDict(dict):
    """dict that also allows attribute access, so it works wherever a Tape does."""
    __getattr__ = dict.__getitem__

def build_tissue_V2(tape, ARCH, TG, shape, base_geom, spacing, Panel, CellTypes, Fractions,
                 um_per_vox, L=4, l_min=2, rule=None, pool_bank=None, compositions=None,
                 background=None, recipes=None):
    """Tissue in three phases: TYPE ASSIGNMENT, then geometry, then appearance.

    `compositions` (plan 3.4, flexible mode) switches type assignment from the Fractions/Profile
    prior to a per-context composition; see `assign_types`. None keeps the old behaviour exactly.

    `background` is the tile's hidden shared signal (flexible_types.sample_background): markers no
    channel OWNS but every channel sees a share of. Each is rendered per cell like a real marker,
    at the cell type's own level, and the volumes come back under info["bg_vols"].

    Since v4 (2026-11-27) this is the two halves called in order -- `build_scene` (what is where:
    typing and geometry) and `render_agents` (what each cell looks like in each contrast agent) --
    so a second modality can render the SAME scene without re-running the geometry. The cells'
    own draws (harmonics, nucleus offset, expression spread) come from the scene's per-cell tape,
    keyed by each cell's structure (info["cell_tape"]); the block textures from the main tape.
    """
    labels, nuc_labels, types, info = build_scene(
        tape=tape, ARCH=ARCH, TG=TG, shape=shape, base_geom=base_geom, spacing=spacing,
        CellTypes=CellTypes, Fractions=Fractions, um_per_vox=um_per_vox, L=L, l_min=l_min,
        rule=rule, compositions=compositions, recipes=recipes,
        ecm=(background or {}).get("ecm"))
    out, tau_img = render_agents(
        tape=info.get("cell_tape", tape), labels=labels, types=types, info=info, shape=shape, spacing=spacing,
        Panel=Panel, CellTypes=CellTypes, um_per_vox=um_per_vox, L=L, l_min=l_min,
        pool_bank=pool_bank, background=background)
    return out, labels, nuc_labels, tau_img, types, info


def build_scene(tape, ARCH, TG, shape, base_geom, spacing, CellTypes, Fractions, um_per_vox,
                L=4, l_min=2, rule=None, compositions=None, recipes=None, ecm=None):
    """The scene: compartments, cells, and every cell's realised territory and nucleus.

    Nothing here looks at a marker or a dye -- it is the part of the tissue every modality shares.
    Returns (labels, nuc_labels, types, info): the 3D cell-id volume (0 = no cell), the nucleus
    ids, {cell id: type name}, and the bookkeeping the appearance pass and the labels need
    (geoms, fits, slices, centres, support, the per-cell tape, contexts). Built by the v4 engine
    (geometry.scene_v4: compartments, recipes, counts from volume, the volume-constrained
    partition); `shape` is the render block, which is the lateral period, and `recipes` the
    world's parameter.Recipes (None = class defaults). The legacy MIN_DIST seeding and GROW
    tessellation were removed on 2026-11-29 (no legacy on this branch). `ecm` is the tile's
    extracellular matrix spec (flexible_types.sample_ecm): the matrix is part of the scene every
    modality shares, so its materials come back here too, as info["ecm"].
    """
    if rule is not None:
        raise ValueError("a fixed-mode typing `rule` belonged to the legacy seeding, which is "
                         "gone; express the layout as compartments and recipes "
                         "(parameter.Recipes) instead.")
    from geometry import scene_v4
    return scene_v4.build_scene_v4(
        tape=tape, ARCH=ARCH, TG=TG, shape=shape, spacing=spacing, CellTypes=CellTypes,
        Fractions=Fractions, um_per_vox=um_per_vox, L=L, l_min=l_min,
        compositions=compositions, recipes=recipes, tile_px=int(cfg.TISSUE_VOL[1]), ecm=ecm)


def render_agents(tape, labels, types, info, shape, spacing, Panel, CellTypes, um_per_vox,
                  L=4, l_min=2, pool_bank=None, background=None):
    """The appearance pass: every cell's marker volumes, rendered on its realised territory.

    The cell IS its realised territory: tau runs from the nuclear envelope to the territory
    boundary (territory_tau), and brightness is normalised against an ideal whole cell
    (render.loc_norm), never against the piece of it that happens to lie in the block. Each cell
    is stamped once and every agent -- panel markers, then the hidden background markers -- is
    rendered on that one stamp, in a fixed order that the texture-pool offsets depend on.

    Returns (out, tau_img): {marker: float32 volume} and the tau volume (0 outside cells). Adds
    info["bg_vols"] (one volume per background marker) and info["edge_dist"] (distance to the
    nearest realised territory boundary, lateral voxels) for the image and label stages.
    """
    grid = centred_grid_3d(shape, spacing)
    # the partition engine wraps the tile laterally: a cell crossing the edge is one territory
    # split over both sides, so it is stamped on its UNWRAPPED box (info["boxes_uw"]) and gathered
    # and scattered modulo the tile
    periodic = bool(info.get("periodic_xy", False))
    edge_dist = territory_edge_distance(labels, spacing, periodic=periodic)
    tau_img = np.zeros(shape, np.float32)
    names = list(Panel.Markers)
    out = {m: np.zeros(shape, np.float32) for m in names}
    bg_markers = list(background["markers"]) if background else []
    bg_vols = [np.zeros(shape, np.float32) for _ in bg_markers]
    z_expr = getattr(tape, "z_expr", None)
    boxes = ndi.find_objects(labels)

    from geometry import shape as grammar
    if not periodic:
        raise ValueError("render_agents renders the v4 scene, whose block wraps laterally; "
                         "info['periodic_xy'] is False -- build the scene with build_scene "
                         "(geometry.scene_v4), not by hand.")
    for n in info["labels_present"]:
        ctype = CellTypes[types[n]]
        g = info["geoms"][n]
        i_c = info["cand_idx"][n]
        box = info["boxes_uw"].get(n)
        if box is None:
            continue
        zr, yr, xr = (np.arange(s.start, s.stop) for s in box)
        sl = np.ix_(zr % shape[0], yr % shape[1], xr % shape[2])
        win = labels[sl] == n
        if not win.any():
            continue
        # the cell's grammar (geometry.shape) at the box's world points, in um
        f = grammar.stamp(info["cells"][n],
                          _world_patch(zr, yr, xr, shape, spacing) * np.float32(um_per_vox),
                          um_per_vox)
        f["tau"] = territory_tau(f, edge_dist[sl])
        f["cell"] = win
        tau_img[sl] = np.where(win, f["tau"], tau_img[sl])
        ptape = TapeDict(texture_noise=tape["texture_noise"][(slice(None),) + sl],
                         gate_noise=tape["gate_noise"][(slice(None),) + sl], seed=tape.seed)
        nf = float(g.NUC_FRAC.v)
        r_short = float(info["r_short_vox"][n])
        off = 0
        for c_idx, (name, marker) in enumerate(Panel.Markers.items()):
            lvl = ctype.level(name)
            if lvl > 0.0:
                # cell-to-cell spread of one type's expression: lognormal, mean-preserving, on a
                # frozen (candidate, channel) draw -- so a type's LEVEL stays its mean brightness
                cv = float(marker.cell_cv.v) if getattr(marker, "cell_cv", None) is not None else 0.0
                if cv > 0.0 and z_expr is not None:
                    lvl = lvl * float(np.exp(cv * z_expr[i_c, c_idx % z_expr.shape[1]] - 0.5 * cv * cv))
                img = render_marker(tape=ptape, marker=marker, cell=f, spacing=spacing, geom=g,
                                    um_per_vox=um_per_vox, edge_softness=0.0, pool_offset=off,
                                    pool_bank=pool_bank, nuc_frac=nf, radius_vox=r_short)
                # the level multiplies the rendered volume, which is exactly scaling amp
                if lvl != 1.0:
                    img = img * np.float32(lvl)
                out[name][sl] = np.where(win, img, out[name][sl])
            off += len(marker.noise_components)
        for j, marker in enumerate(bg_markers):
            lvl = float(background["type_level"][types[n]][j])
            if lvl > 0.0:
                cv = float(background["cell_cv"][j])
                if cv > 0.0 and z_expr is not None:
                    lvl = lvl * float(np.exp(cv * z_expr[i_c, (len(names) + j) % z_expr.shape[1]]
                                             - 0.5 * cv * cv))
                img = render_marker(tape=ptape, marker=marker, cell=f, spacing=spacing, geom=g,
                                    um_per_vox=um_per_vox, edge_softness=0.0, pool_offset=off,
                                    pool_bank=pool_bank, nuc_frac=nf, radius_vox=r_short)
                bg_vols[j][sl] = np.where(win, img * np.float32(lvl), bg_vols[j][sl])
            off += len(marker.noise_components)

    info["bg_vols"] = bg_vols
    info["edge_dist"] = edge_dist
    return out, tau_img


def _world_patch(zr, yr, xr, shape, spacing):
    """World coordinates (x, y, z), as centred_grid_3d lays them, at UNWRAPPED block indices (may
    be negative or past the edge): the minimum-image frame of a cell crossing a periodic edge."""
    nz, ny, nx = shape
    sz, sy, sx = spacing
    Z, Y, X = np.meshgrid((zr - (nz - 1) / 2.0) * sz, (yr - (ny - 1) / 2.0) * sy,
                          (xr - (nx - 1) / 2.0) * sx, indexing="ij")
    return np.stack([X, Y, Z], -1).astype(np.float32)


def artifact_priority(cell2d, art2d):
    """Artifacts occlude whatever cell sits underneath them."""
    out = cell2d.copy()
    out[art2d > 0] = art2d[art2d > 0]
    return out


def build_training_mask(combined2d, detach_gate, detach_threshold=0.5, whole_cell_frac=0.5,
                         min_area=50):
    """Cellpose-ready cell-only raster from a combined (cell+artifact, disjoint ids) 2D
    collapse: a cell is dropped -- as a WHOLE object, never partially erased -- if more than
    `whole_cell_frac` of its footprint is covered by an artifact or a sufficiently detached/
    lifted region, or if its area is under `min_area` pixels. Partial erasure was considered and
    rejected: it can split a single cell into two disconnected pieces under one id, which is
    worse training data than dropping it entirely.
    """
    cell2d_only = np.where(combined2d < cfg.ARTIFACT_ID0, combined2d, 0)
    exclude = (combined2d >= cfg.ARTIFACT_ID0) | (detach_gate > detach_threshold)
    out = cell2d_only.copy()
    for cid in np.unique(cell2d_only):
        if cid == 0:
            continue
        m = cell2d_only == cid
        if float(exclude[m].mean()) > whole_cell_frac or int(m.sum()) < min_area:
            out[m] = 0
    return out

