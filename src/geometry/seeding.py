"""Seeds: which cells the tissue holds, where each is born, which type it is, how big it is meant
to be and which way it points (v4 brief, Stage 1a: counts, types, target volumes, arrangements).
Everything is in um; points are (x, y, z), the lateral period is (px, py).

A COMPARTMENT IS A SPAWN FIELD, NOT A CONTAINER (Max, 2026-11-30). Each cellular compartment k
spawns its cells with a probability m_k(x) in [0, 1] -- its MEMBERSHIP (`spawn_fields`) -- that is
1 inside it and 0 outside, and falls from 1 to 0 across a band of width W_k = hypot(BORDER_UM,
BIRTH_EDGE_UM) centred on its boundary. Where compartments meet, the one beneath takes over what the
one above gives up -- a soft priority map, m_k = s_k prod_{h above k} (1 - s_h) with s_k the soft
indicator of k's own region and the last compartment the catch-all -- so the memberships sum to 1
everywhere and the expected density of cells slides from one tissue's to the other's across the
band. The cells are then free (geometry.dropin): the boundary between two tissues is their cells
side by side, a clean line where the band is narrow (an endothelium on its lumen), intermixed where
it is wide (a muscle bundle fraying into its stroma). No kind is a wall (domain.CELL_FREE): a
cell-free band such as the internal elastic lamina only spawns nothing.

COUNT FOLLOWS VOLUME, NOT SPACING. A compartment of volume |C_k| filled to PACK_k by a mix pi_k of
types of mean volume mu_t holds N_k = PACK_k |C_k| / mu_bar_k cells, mu_bar_k = sum_t pi_kt mu_t.
The partition then gives every cell exactly its target V*, and the targets are scaled by one
kappa_k per compartment so they add up to exactly PACK_k |C_k| -- once its births hold at least
one mean cell (`target_volumes`). Below that kappa_k is PACK_k |C_k| / mu_bar_k, so a compartment's
first cell grows in from 0 with its own beta instead of being dealt the whole compartment at beta
0.003, and the share no cell holds is matrix (report 'unfilled'). A type's size is a volume it is
dealt, not the distance to whichever neighbours it happened to get.

THE ARRANGEMENT IS THE TYPE'S (parameter.CellPlacement, Max 2026-11-30), the positional companion
of its ALIGN: myocytes stand in rows wherever they are spawned, fibroblasts scatter, smooth muscle
wraps in layers. The compartment lends the geometry: its frame, its axis, its boundary.
  * random -- the pool candidates as they fall (frozen Poisson seeds); ORDER is the step of the
    two centroidal relaxations the integrator runs (`centroids`).
  * ring -- the pool candidates, each pulled ORDER of the way onto its LAYER: layers parallel to
    the compartment's boundary one cell thickness h apart (`layer_thickness`), counted from a tube
    layer's inner face (concentric rings) or from any other compartment's boundary (RING_LAYERS
    deep); a sheet without an inner face (a septum) has one layer, its mid-surface (`ring_snap`).
  * lattice -- a staggered hexagonal lattice in the cross-section, one per (compartment, type),
    period l along its rows, alternate rows offset by l / 2, anchored at the tile centre so a
    spacing change is a zoom about it. The rows run along the structure's declared axis where the
    compartment has one (a bundle), else along e1 at the anchor (_lattice_axis). One site per cell
    of the type's share: (sqrt 3 / 2) s^2 l = mu_bar / (pi_t PACK), l / s the type's ELONG.

BIRTHS ARE SOFT, so the scene stays piecewise smooth in theta (brief invariant 4). ONE FIXED POOL of
candidates covers the domain, POOL_M per POOL_BIN_UM cube, each with a frozen position and a
frozen rank u in [0, 1), all independent of theta. At a candidate the rank axis is cut into
consecutive intervals, one per (compartment, type) that spawns from the pool -- in priority, then
type order -- each m_k(x) q_k pi_kt long, q_k = PACK_k / (lam mu_bar_k) a number of births PER UNIT
VOLUME (so a compartment that grows with COVER or FRAC never reshuffles who is born). A candidate is
the cell whose interval holds its rank, and its weight ramps to 0 at both ends of the interval
(`_pool_births`): the top by BIRTH_DELTA of the interval's full length, the bottom by BIRTH_DELTA of
the shorter of that and the stack beneath it. So a candidate passing from one compartment or type
to the next as theta moves an edge or a share dies softly in one and is born softly in the other,
and nothing ever appears at full size. A lattice site is thinned by its own frozen uniform v,
cut the same way into intervals of its compartments' memberships (every site inside a compartment
born but the 1% at the top of the ramp, none outside, a random share in the band); compartments
that would lay the same lattice share it, so no site is born twice; where a lattice meets its own
wrap it crossfades into its periodic image like two overlapping spawn fields, at the full density
(lattice_sites). The births also fade off the slab's open z faces (BIRTH_EDGE_UM); at the
boundaries between a ring type's layers the PULL onto a layer fades instead, so a seed never jumps
from one layer to the next.

STRUCTURAL KEYS (brief invariant 3). A pool candidate is ('p', bx, by, bz, m) and draws from
rng_for(seed, 'geometry_v4', 'pool', bx, by, bz); a lattice site is ('l', *kinds, type, i, j, k)
and draws from rng_for(seed, 'geometry_v4', 'lattice', *kinds, type, i, j, k), kinds those of the
compartments that share the lattice (_lattice_groups). Bins are indexed
from the ORIGIN on every axis (the tile centre laterally, the focal plane in z), so two slab depths
or two lateral periods share bit-identical candidates wherever their bins overlap; a candidate keeps
its key (and with it its shape draws) whichever compartment and type it is born as.

What is still discrete in theta (each an allowed or a declared event):
  * the lattice frame's fallback reference axis (+x instead of +z when |e1 . z| > 0.99 at the
    anchor), which turns the whole lattice about e1;
  * a lattice WITHOUT a declared axis (a background or a lobule interior: no comp.chart['axis'])
    runs along e1 at ONE point, the anchor. Where the director there is degenerate (its two
    largest eigenvalues cross as theta moves the prior grain, S = 0) e1 swings and the whole
    lattice turns with it; and e1's sign is the one its frame chose by aligning a headless
    director to a reference (+x for the prior grain), which flips where the director crosses
    perpendicular to it -- every site is then relabelled and draws anew (lattice_sites). A
    bundle's lattice runs along the bundle's declared axis and has neither event;
  * the near-end switch of the headless axis in `orient` when a cell's frozen axis is exactly 90
    degrees from e1 (inherited from legacy tissue_direction.slerp_axis);
  * the lateral period itself (a multiple of 32 px, chosen from the largest cell): a new period
    moves the seam, and the lattice's seam band with it;
  * none from the ring layers: a layer appearing as its compartment grows by a cell thickness ramps
    in with the partial layer's width (ring_snap);
  * Z_TRUNC: the size normal is clipped at +-3 SD -- continuous, listed because it is a kink;
  * kappa's floor at one mean cell -- continuous, a kink where a compartment's births reach it.
"""
import warnings
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial.transform import Rotation

from geometry.domain import CELL_FREE
from geometry.rng import rng_for
from geometry.sdf import min_image
from parameter import CellPlacement, CellShape

# the newborn ramp as a share of a rank interval: a candidate goes from 0 to full weight while the
# interval's end moves by 2% of the interval's full length, so of the births at any density, 2%
# are partial at a time at each end that moves
BIRTH_DELTA = 0.02
# the narrowest spawning edge (Recipe.BORDER_UM = 0: W = BIRTH_EDGE_UM, hypot above it), and the
# fade off the slab's open z faces, um of REAL distance (edge_distance, never a raw phi): about one
# solve voxel (1.3 um), so a boundary crossing a candidate as theta moves never changes a volume
# in one step. Centred on the boundary, a 1.5 um ramp keeps a 1.5 um endothelium's mid-surface at
# membership 1
BIRTH_EDGE_UM = 1.5
# outside a layer of known thickness, ring cells are layered this many cell thicknesses deep from
# their compartment's boundary; deeper they stay where they were born
RING_LAYERS = 4
# the pool's bins: 32 px x 0.325 um laterally and 8 planes x 1.3 um in z, one generator each
POOL_BIN_UM = 10.4
# candidates per bin: 64 / 10.4^3 = 0.057 per um^3. A compartment saturates (q >= 1) only when its
# mean cell is below PACK / 0.057 = 17.6 um^3 at PACK 1 -- under CellShape.VOL's 30 um^3 floor
POOL_M = 64
POOL_LAM = POOL_M / POOL_BIN_UM ** 3
# the per-cell size normal (and the lattice jitter) is clipped at this many SD: an unclipped
# lognormal at VOL_CV 0.5 puts 1.3 cells in 10^4 above 5x their type's volume; clipped, the
# largest is 3.7x
Z_TRUNC = 3.0
# lattice jitter SD at ORDER = 0 as a share of the spacing along each lattice axis: a site then
# strays past half a spacing along a given axis in 9.6% of draws (|eps| > 1.67), along any of the
# three in 26% -- the rows stay readable, the crystal is broken
LATTICE_JITTER = 0.3
# the lattice anchor: the tile centre, which is the domain's origin (the tile is a central crop)
ANCHOR = np.zeros(3)
# midsurface / ring_snap: Newton steps, and the central-difference step of the gradient, um (2
# steps put the ring seeds of a straight 1.5 um endothelium within 2.8e-8 um of its mid radius,
# measured)
_NEWTON_STEPS = 2
_GRAD_H_UM = 0.01
# lattice pre-filter: a site whose ideal position is farther outside its spawn band than this many
# times the largest jitter cannot reach it, as long as |grad phi| <= _LIP (an SDF bound has 1)
_LIP = 2.0
# edge_distance: phi / |grad phi|, the gradient a central difference over this step (um). A fixed
# finite step keeps the distance continuous in theta and in position: across the crease of a min()
# or max() it averages the two sides over +-_EDGE_H_UM instead of jumping from one to the other
_EDGE_H_UM = 0.25
# |grad phi| is clipped into [_G_FLOOR, _G_CAP] before the division. Measured within 1.5 um of the
# edge (h 0.25, 256 px period): a bundle at the Ordered defaults has median 0.29, p1 0.068 (p1 0.075
# at ASPECT 8, ROUGH 0.5), the footprint's first-order level set median 0.56, max 1.36 (1.86 within
# 3 um: it OVERSTATES distance there), tube layers 1.00. The floor only stops a crease where the
# difference cancels from dividing by ~0; the cap stops a jump in phi (the tube chart's s across a
# bend's medial axis reads 3.4-4.2) from pinning a point to the edge
_G_FLOOR = 0.02
_G_CAP = 2.0


@dataclass
class SeedSet:
    """Every cell of the scene before the partition: what it is (key, cid -- the compartment that
    spawned it -- type), where its seed sits (xyz, um), how far it is born (beta in (0, 1]), the
    volume it is dealt (v_star, um^3; the full volume v_full it grows into at beta = 1), its body
    frame as the legacy angles (POLAR_DEG, AZIM_DEG, ROLL_DEG) per row, its frozen nucleus-size
    normal z_nf, its type's arrangement and ORDER, its ring layer spacing (layer_um, NaN unless a
    ring cell). Row n - 1 is cell
    label n. `axis` is the realised long axis (unit, (x, y, z)), `align` the pull a toward the
    compartment's e1 it was turned by, `names` the type names in CellTypes order, `kappa` the
    per-compartment target scale, `report` per-compartment counts."""
    key: list
    cid: np.ndarray
    type: np.ndarray
    xyz: np.ndarray
    beta: np.ndarray
    v_full: np.ndarray
    v_star: np.ndarray
    angles: np.ndarray
    z_nf: np.ndarray
    arrangement: np.ndarray
    order: np.ndarray
    layer_um: np.ndarray
    axis: np.ndarray
    align: np.ndarray
    names: list
    kappa: dict = field(default_factory=dict)
    report: dict = field(default_factory=dict)

    def __len__(self):
        return len(self.key)


def smoothstep(t):
    """0 below 0, 1 above 1, 3t^2 - 2t^3 between: the ramp of every soft birth. Its slope is 0 at
    both ends, so a weight that has just reached 0 or 1 does not kink."""
    t = np.clip(np.asarray(t, np.float64), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def type_volumes(CellTypes, um_per_vox):
    """Each type's mean volume mu (um^3), log-volume SD sigma and long:short ratio, in CellTypes
    order. A type with a CellShape is dealt its VOL with sigma = sqrt(log(1 + VOL_CV^2)), which
    keeps the mean at VOL. A lineage type without one gets the volume its legacy star shape was
    always normalised to, 4/3 pi (RADIUS x um_per_vox)^3, CLIPPED to CellShape.VOL's bounds -- the
    class floor of 30 um^3 is a RADIUS of 5.9 voxels, so a 4-voxel legacy type (9.2 um^3) is dealt
    3.3x its old volume rather than saturating the pool -- and CellShape's default VOL_CV (0.2)."""
    names = list(CellTypes)
    ref = CellShape()
    mu, cv, elong = [], [], []
    for nm in names:
        ct = CellTypes[nm]
        geo = getattr(ct, "Geometry", None)
        if geo is None:
            raise ValueError(f"cell type {nm!r} has no Geometry, so no ELONG or ALIGN. Give it "
                             f"one: CellType(name={nm!r}, Geometry=CellGeometry(ELONG=...), ...).")
        shape = getattr(ct, "Shape", None)
        if shape is not None:
            mu.append(float(shape.VOL.v))
            cv.append(float(shape.VOL_CV.v))
        else:
            r_um = float(geo.RADIUS.v) * float(um_per_vox)
            mu.append(float(np.clip(4.0 / 3.0 * np.pi * r_um ** 3, ref.VOL.lo, ref.VOL.hi)))
            cv.append(float(ref.VOL_CV.v))
        elong.append(float(geo.ELONG.v))
    cv = np.asarray(cv, np.float64)
    sigma = np.sqrt(np.log1p(cv * cv))
    return np.asarray(mu, np.float64), sigma, np.asarray(elong, np.float64), names


def placements(CellTypes, names):
    """Each type's arrangement (str) and ORDER, in `names` order; a type without a Placement is
    CellPlacement() -- random at ORDER 0.5."""
    arr, order = [], []
    for nm in names:
        pl = getattr(CellTypes[nm], "Placement", None) or CellPlacement()
        arr.append(pl.ARRANGE)
        order.append(float(pl.ORDER.v))
    return arr, np.asarray(order, np.float64)


def mix_weights(recipe, names):
    """A recipe's composition pi_k over the types, in `names` order, summing to 1. Types the Mix
    does not name get 0; an EMPTY Mix means every type in equal shares (the recipe did not say)."""
    mix = dict(getattr(recipe, "Mix", None) or {})
    unknown = sorted(set(mix) - set(names))
    if unknown:
        raise ValueError(f"Recipe.Mix names {unknown}, which are not cell types of this world "
                         f"({names}). Key the Mix by CellTypes names.")
    if not mix:
        return np.full(len(names), 1.0 / max(len(names), 1))
    w = np.array([float(getattr(mix[nm], "v", mix[nm])) if nm in mix else 0.0 for nm in names])
    if w.sum() <= 0.0:
        raise ValueError(f"Recipe.Mix {mix} has no positive share, so the compartment has no "
                         f"type to seed. Give at least one type a share > 0.")
    return w / w.sum()


def _bin_range(half, b):
    """Bin indices from the origin covering [-half, half): bin i spans [i b, (i + 1) b)."""
    return range(int(np.floor(-half / b)), int(np.ceil(half / b)))


def pool(seed, domain, u_max=1.0):
    """The frozen candidate pool over the domain: POOL_M candidates per POOL_BIN_UM cube, each with
    a position, a birth rank u, a spare uniform v, a size normal z, a nucleus-size normal z_nf and
    three orientation uniforms o3. It never reads theta, so every compartment and every density
    draws on the same candidates.

    Each bin is ONE generator, rng_for(seed, 'geometry_v4', 'pool', bx, by, bz), drawing xyz, u,
    v, z, z_nf, o3 in that order; key ('p', bx, by, bz, m). Bins are indexed from the origin on
    every axis -- z from the focal plane, so a deeper slab only adds bins, and laterally from the
    tile centre, so a period that grows by any multiple of 32 px keeps every candidate of the
    central tile bit-identical. Candidates outside [-px/2, px/2) x [-py/2, py/2) x (-z_half,
    z_half) are dropped, so the density is exactly lam = POOL_M / POOL_BIN_UM^3 everywhere,
    including the half bins a period of an odd number of bins leaves at its seam. `u_max` drops
    candidates whose rank no interval can reach after their bin has drawn, so it saves memory
    without changing a single draw. At a 512 px period and z_half 60 um: 189k candidates in 0.55 s,
    a third of it building the key list."""
    b, m = POOL_BIN_UM, POOL_M
    hx, hy, hz = 0.5 * float(domain.px), 0.5 * float(domain.py), float(domain.z_half)
    parts = []
    for bz in _bin_range(hz, b):
        for by in _bin_range(hy, b):
            for bx in _bin_range(hx, b):
                g = rng_for(seed, "geometry_v4", "pool", bx, by, bz)
                xyz = (np.array([bx, by, bz], np.float64) + g.random((m, 3))) * b
                u, v = g.random(m), g.random(m)
                z, z_nf = g.standard_normal(m), g.standard_normal(m)
                o3 = g.random((m, 3))
                ok = ((xyz[:, 0] >= -hx) & (xyz[:, 0] < hx) & (xyz[:, 1] >= -hy)
                      & (xyz[:, 1] < hy) & (np.abs(xyz[:, 2]) < hz) & (u < u_max))
                if ok.any():
                    ids = np.column_stack([np.full(m, bx), np.full(m, by), np.full(m, bz),
                                           np.arange(m)])
                    parts.append((xyz[ok], u[ok], v[ok], z[ok], z_nf[ok], o3[ok], ids[ok]))
    if not parts:
        return dict(xyz=np.zeros((0, 3)), u=np.zeros(0), v=np.zeros(0), z=np.zeros(0),
                    z_nf=np.zeros(0), o3=np.zeros((0, 3)), bin=np.zeros((0, 4), np.int64), key=[])
    cols = [np.concatenate(c) for c in zip(*parts)]
    ids = cols[6].astype(np.int64)
    return dict(xyz=cols[0], u=cols[1], v=cols[2], z=cols[3], z_nf=cols[4], o3=cols[5], bin=ids,
                key=[("p",) + tuple(r) for r in ids.tolist()])


def threshold(pack, pi, mu, lam=POOL_LAM):
    """The rank threshold q = PACK / (lam mu_bar): the share of the pool a compartment's births
    take where its membership is 1, so the expected number of births in a volume |C| is lam q |C|
    = PACK |C| / mu_bar = N exactly. q >= 1 means even the whole pool is too sparse: every
    candidate would be born, the count would stop following volume and kappa would inflate every
    cell to make up the volume -- so it raises instead."""
    pi = np.asarray(pi, np.float64)
    pi = pi / max(float(pi.sum()), 1e-12)
    mu_bar = float(pi @ np.asarray(mu, np.float64))
    q = float(pack) / (float(lam) * max(mu_bar, 1e-12))
    if q >= 1.0:
        raise ValueError(
            f"pool saturated: threshold q = {q:.3f} >= 1. The frozen pool holds {lam:.4f} "
            f"candidates per um^3, but PACK {float(pack):.3f} with a mean cell of {mu_bar:.1f} "
            f"um^3 needs {float(pack) / max(mu_bar, 1e-12):.4f}. Raise the mix's volumes (mean VOL >= "
            f"{float(pack) / float(lam):.1f} um^3 at this PACK) or lower PACK. Enlarging the pool "
            f"(seeding.POOL_M / POOL_BIN_UM) also works but changes every stored scene.")
    return q


def border_width(comp):
    """W_k, um: the width of the band over which compartment k's membership falls from 1 to 0,
    hypot(BORDER_UM, BIRTH_EDGE_UM) -- never narrower than the births' own ramp, and smooth in
    BORDER_UM. Cell-free kinds (glass, lumens, the elastic lamina) have the narrowest."""
    rec = comp.recipe
    b = 0.0 if rec is None else float(rec.BORDER_UM.v)
    return float(np.hypot(b, BIRTH_EDGE_UM))


def _frozen(x):
    a = np.array(x, np.float64, copy=True).reshape(-1, 3)
    a.flags.writeable = False
    return a


def spawn_fields(comps, pts):
    """Every compartment's membership at pts, (K, n), comps in priority order: m_k = s_k prod_{h
    above k} (1 - s_h), s_k = smoothstep(1/2 - d_k / W_k) the soft indicator of k's own region (d_k
    its edge_distance, W_k its border_width), the LAST compartment the catch-all (s = 1), as
    priority_at hands it every point no other claims. So the memberships sum to exactly 1, and
    with every band at its narrowest the field is the priority map blurred by a 1.5 um ramp
    centred on each boundary. Points a compartment above has already claimed whole are never
    differentiated again. A compartment's region here is its spawn_phi where it has one (a nested
    tube layer: everything inside its outer face), so a boundary it shares with a compartment
    above is ramped once, not twice (two ramps centred on one face cost a 1.5 um layer 17% of its
    births)."""
    x = np.asarray(pts, np.float64).reshape(-1, 3)
    n, K = len(x), len(comps)
    m = np.zeros((K, n))
    free = np.ones(n)
    act = np.arange(n)
    xa = _frozen(x)
    for k, c in enumerate(comps):
        keep = np.flatnonzero(free[act] > 0.0)
        if not len(keep):
            break
        if len(keep) < len(act):
            act = act[keep]
            xa = _frozen(x[act])
        if k == K - 1:
            s = np.ones(len(act))
        else:
            W = border_width(c)
            phi = c.spawn_phi if c.spawn_phi is not None else c.phi
            d = _edge_from_phi(phi, xa, phi(xa), 0.5 * W)
            s = smoothstep(0.5 - d / W)
        m[k, act] = s * free[act]
        free[act] *= 1.0 - s
    return m


def face_fade(z, z_half):
    """The births' fade off the solve slab's open z faces, over BIRTH_EDGE_UM."""
    return smoothstep((float(z_half) - np.abs(np.asarray(z, np.float64))) / BIRTH_EDGE_UM)


def _edge_from_phi(phi, x, ph, reach):
    """edge_distance from phi values already in hand (ph = phi(x))."""
    ph = np.asarray(ph, np.float64).reshape(-1)
    d = np.where(ph < 0.0, -float(reach), float(reach))
    band = np.flatnonzero(np.abs(ph) < float(reach) * _G_CAP)
    if len(band):
        g = np.linalg.norm(_grad(phi, x[band], h=_EDGE_H_UM), axis=1)
        d[band] = np.clip(ph[band] / np.clip(g, _G_FLOOR, _G_CAP), -float(reach), float(reach))
    return d


def edge_distance(comp, pts, reach=BIRTH_EDGE_UM):
    """How far inside (< 0) or outside (> 0) its own region a point is, in um of REAL distance,
    saturated at +-reach: phi / |grad phi|, the first-order distance to phi's zero level. A
    compartment's phi only promises its sign and |grad phi| <= 1, and builders scale it down to
    keep that promise -- a bundle by its roughness and aspect, to a median |grad phi| of 0.29 at
    its edge at the Ordered defaults -- so a band read on raw phi is that many times too wide (5.4
    um for a 1.5 um ramp, measured). The quotient is the distance the band means, whatever the
    builder's scale: a phi of 0.25 x a true distance gives the true distance back.

    The gradient is a central difference over _EDGE_H_UM, clipped into [_G_FLOOR, _G_CAP], and it
    is only taken where |phi| < reach x _G_CAP; farther out the quotient is past +-reach anyway, so
    the saturated value is the same and continuous across that cut. Exact for a true distance or a
    linear phi, first order elsewhere (measured on a real bundle: marching 0.375-1.125 um in from
    its surface reads the distance to a median 1-5%, where raw phi read 67% short). A crease of the
    compartment's own phi reads deeper than it is within the step of it."""
    x = np.asarray(pts, np.float64).reshape(-1, 3)
    return _edge_from_phi(comp.phi, x, comp.phi(x), reach)


def target_volumes(beta, mu_t, sigma_t, zn, groups, pack_of_group, vol_of_group,
                   mu_bar_of_group):
    """The volume each cell is dealt. V_full = mu exp(sigma clip(z, -3, 3) - sigma^2 / 2) is the
    cell's own size at full birth (mean mu: the -sigma^2/2 keeps a lognormal's mean at its type's
    VOL); kappa_k = PACK_k |C_k| / max(sum_{j in k} beta_j V_full_j, mu_bar_k) scales a
    compartment's targets so they hold exactly PACK_k of it; V* = beta V_full kappa. `groups` is
    each cell's compartment, `pack_of_group` / `vol_of_group` / `mu_bar_of_group` map a
    compartment to its PACK, its volume and its mix's mean cell volume (um^3).

    THE FLOOR AT ONE MEAN CELL is what keeps a birth soft. Without it a compartment's lone newborn
    is dealt PACK |C| whatever its beta -- measured on a 4 um sphere, a cell at beta 0.003 got
    the full 149 um^3 -- so the scene jumped from no cell to a full one. With it, while the births
    hold less than one mean cell, V* = beta V_full PACK |C| / mu_bar ramps from 0 with beta and
    the compartment is under-filled by 1 - sum beta V_full / mu_bar (matrix there); from one mean
    cell on, the targets fill PACK |C| exactly. Large compartments never see the floor.
    Returns (v_star, v_full, {group: kappa})."""
    beta = np.asarray(beta, np.float64)
    sig = np.asarray(sigma_t, np.float64)
    zc = np.clip(np.asarray(zn, np.float64), -Z_TRUNC, Z_TRUNC)
    v_full = np.asarray(mu_t, np.float64) * np.exp(sig * zc - 0.5 * sig * sig)
    groups = np.asarray(groups)
    uniq, inv = np.unique(groups, return_inverse=True)
    held = np.bincount(inv, weights=beta * v_full, minlength=len(uniq))
    want = np.array([float(pack_of_group[g]) * float(vol_of_group[g]) for g in uniq.tolist()])
    floor = np.array([float(mu_bar_of_group[g]) for g in uniq.tolist()])
    k = want / np.maximum(np.maximum(held, floor), 1e-12)
    return beta * v_full * k[inv], v_full, {g: float(kg) for g, kg in zip(uniq.tolist(), k)}


def lattice_spacing(site_um3, elong):
    """A lattice's cross-section spacing s and row period l, um, for one site per `site_um3` of
    volume: (sqrt 3 / 2) s^2 l = site_um3 with l / s the type's ELONG (an oblate type stacks its
    rows closer than its spacing). A type's lattice in a compartment has one site per cell of its
    share, site = mu_bar / (pi_t PACK), so it holds exactly its counts-from-volume N. Myocytes of
    1e4 um^3 at ELONG 5, alone at PACK 0.9: s = 13.7 um, l = 68.5 um."""
    ratio = max(float(elong), 1e-6)
    s = (2.0 * float(site_um3) / (np.sqrt(3.0) * ratio)) ** (1.0 / 3.0)
    return float(s), float(ratio * s)


def lattice_frame(e1):
    """(e1, e2, e3) as rows: e3 is the section normal z made orthogonal to e1 (+x when |e1 . z| >
    0.99, a declared discrete event), e2 = e3 x e1, so the frame is right-handed and e2 lies in the
    section plane whenever e1 does."""
    e1 = np.asarray(e1, np.float64).reshape(3)
    e1 = e1 / max(float(np.linalg.norm(e1)), 1e-12)
    ref = np.array([0.0, 0.0, 1.0]) if abs(e1[2]) <= 0.99 else np.array([1.0, 0.0, 0.0])
    e3 = ref - float(ref @ e1) * e1
    e3 = e3 / max(float(np.linalg.norm(e3)), 1e-12)
    return np.stack([e1, np.cross(e3, e1), e3])


def lattice_sites(seed, key, s, l, axis, domain, order, tag, inside=None):
    """The sites of one lattice over the whole domain, before the spawn fields thin them. `key`
    names the lattice (a tuple, or a compartment whose key is used): _lattice_births keys a
    lattice by the KINDS of the compartments that share it, so the lobules of one host draw one
    lattice, not one each. Staggered hexagonal in the cross-section (e2, e3) at spacing s, period l along e1 =
    `axis`, every other row (odd k) offset by l / 2, anchored at the tile centre: site (i, j, k)
    sits at l (i + k%2 / 2) e1 + s (j + k%2 / 2) e2 + (sqrt 3 / 2) s k e3, so a change of s or l is
    a zoom about the anchor and site (0, 0, 0) never moves.

    `axis` is a DIRECTED vector and its sign matters: e1 -> -e1 flips e2 too (e3, the section
    normal made orthogonal to e1, has no sign) and maps the site (i, j, k) onto (-i - k%2, -j -
    k%2, k) -- the same positions, every one relabelled, so every site draws anew (measured: 2.2%
    of the keys kept, the jittered sites moved by a median 9.3 um). No labelling can avoid that,
    because the flip swaps a site with its turn by 180 degrees about e3, which is a site too; the
    caller must hand over an axis whose sign is continuous in theta (_lattice_axis).

    Per site, ONE generator rng_for(seed, 'geometry_v4', 'lattice', *key, tag, i, j, k) (tag: the
    type's name) draws eps (3 normals, clipped at Z_TRUNC), v, z, z_nf and o3 in that order; the
    jitter is (1 - ORDER) x LATTICE_JITTER x diag(l, s, s) eps in the lattice frame, so ORDER moves
    a site along a fixed direction and never changes its draws or its key ('l', *key, tag, i, j,
    k); v decides which of the lattice's compartments the site is born in, if any
    (`_lattice_births`). Jittered sites are wrapped into the period by min_image.

    The lattice is not commensurate with the period, so where it meets its own wrap two sites can
    sit closer than a spacing or leave a gap. THE SEAM IS A SOFT BORDER BETWEEN THE LATTICE AND ITS
    OWN PERIODIC IMAGE: sites are laid out to f / 2 past each lateral seam, f = min(s, l) one
    spacing, and w_seam (_seam_weight) crossfades them over the band |ideal| in hx +- f / 2, so
    wrapped into the period the lattice and its image overlap there with weights that add up to 1
    at every point. _lattice_births thins a site by v against w_seam x its memberships, exactly as
    two overlapping compartments share a spawning edge, so the band holds a random mix of the two
    lattices at the full density and a site that leaves the band as theta zooms the lattice leaves
    at weight 0. The earlier fade, both sides to 0 at the seam, lost f / l cells per row and f / s
    per column, which kappa then spread over every site of the compartment: the heart tile's
    myocytes were dealt 1.57-1.63x their VOL (2026-12-01; 30 of 54 sites partial on a 320 px
    period). The sites kept are those with an ideal position inside the band's outer edge
    laterally and within the largest jitter of the slab in z; `inside` (pts -> a bound on the
    distance outside the spawn band, um) optionally drops sites farther out than _LIP x the largest
    jitter, which no jitter can bring in."""
    s, l, order = float(s), float(l), float(order)
    e = lattice_frame(axis)
    h = 0.5 * np.sqrt(3.0) * s
    amp = (1.0 - order) * LATTICE_JITTER
    reach = amp * Z_TRUNC * np.sqrt(l * l + 2.0 * s * s)
    f = max(min(s, l), 1e-6)
    hx, hy = 0.5 * float(domain.px) + 0.5 * f, 0.5 * float(domain.py) + 0.5 * f
    hz = float(domain.z_half) + reach
    corners = np.array([[a * hx, b * hy, c * hz]
                        for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)])
    lc = corners @ e.T
    lo, hi = lc.min(0), lc.max(0)
    ir = np.arange(np.floor(lo[0] / l) - 1, np.ceil(hi[0] / l) + 2).astype(np.int64)
    jr = np.arange(np.floor(lo[1] / s) - 1, np.ceil(hi[1] / s) + 2).astype(np.int64)
    idx, ideal = [], []
    for k in range(int(np.floor(lo[2] / h)) - 1, int(np.ceil(hi[2] / h)) + 2):
        odd = k % 2
        I, J = (g.ravel() for g in np.meshgrid(ir, jr, indexing="ij"))
        a = np.stack([l * (I + 0.5 * odd), s * (J + 0.5 * odd), np.full(I.shape, h * k)], 1)
        p = a @ e
        ok = (np.abs(p[:, 0]) < hx) & (np.abs(p[:, 1]) < hy) & (np.abs(p[:, 2]) <= hz)
        if ok.any():
            idx.append(np.column_stack([I[ok], J[ok], np.full(int(ok.sum()), k)]))
            ideal.append(p[ok])
    idx = np.concatenate(idx) if idx else np.zeros((0, 3), np.int64)
    ideal = np.concatenate(ideal) if ideal else np.zeros((0, 3))
    if inside is not None and len(ideal):
        ok = np.asarray(inside(ideal), np.float64) < _LIP * reach + 1e-6
        idx, ideal = idx[ok], ideal[ok]
    n = len(idx)
    eps, o3 = np.zeros((n, 3)), np.zeros((n, 3))
    v, z, z_nf = np.zeros(n), np.zeros(n), np.zeros(n)
    key = tuple(getattr(key, "key", key)) + (tag,)
    for r, (i, j, k) in enumerate(idx.tolist()):
        g = rng_for(seed, "geometry_v4", "lattice", *key, i, j, k)
        eps[r] = g.standard_normal(3)
        v[r], z[r], z_nf[r] = g.random(), g.standard_normal(), g.standard_normal()
        o3[r] = g.random(3)
    eps = np.clip(eps, -Z_TRUNC, Z_TRUNC)
    steps = np.array([l, s, s])
    xyz = min_image(ideal + amp * (eps * steps) @ e, px=domain.px, py=domain.py)
    return dict(xyz=xyz, ideal=ideal, idx=idx, eps=eps, v=v, z=z, z_nf=z_nf, o3=o3,
                w_seam=_seam_weight(ideal, domain.px, domain.py, f),
                keys=[("l",) + key + tuple(r) for r in idx.tolist()])


def _seam_weight(ideal, px, py, f):
    """A lattice site's share of the density by its IDEAL position (lattice_sites): 1 in the
    period's core, crossfading to 0 across the band +-f / 2 about each lateral seam. smoothstep(1/2
    + t) + smoothstep(1/2 - t) = 1, so a site at ideal x = P/2 - d and its overlapping image's site
    at -P/2 - d (wrapped onto the same place) weigh 1 together, and so do the four images at a
    corner (the weight is a product over x and y)."""
    p = np.asarray(ideal, np.float64).reshape(-1, 3)
    f = max(float(f), 1e-6)
    return (smoothstep((0.5 * float(px) + 0.5 * f - np.abs(p[:, 0])) / f)
            * smoothstep((0.5 * float(py) + 0.5 * f - np.abs(p[:, 1])) / f))


def _grad(phi, pts, h=_GRAD_H_UM):
    """Central-difference gradient of phi at pts (n, 3), one batched call."""
    n = len(pts)
    off = np.eye(3) * h
    probe = np.concatenate([pts + off[a] * sgn for a in range(3) for sgn in (1.0, -1.0)])
    f = np.asarray(phi(probe), np.float64).reshape(6, n)
    return np.stack([(f[2 * a] - f[2 * a + 1]) / (2.0 * h) for a in range(3)], 1)


def midsurface(pts, comp, n_steps=_NEWTON_STEPS):
    """Points moved onto a layer's mid surface: the level phi = -thickness / 2 of its band, where a
    shell of thickness t is deepest. Each step is Newton along the UNIT gradient, x <- x - (phi + t
    / 2) grad / |grad|, exact in one step for a band of a true distance (a tube layer is a shell of
    rho - r(s), so its mid level IS the layer's mid radius and the tube chart is not needed). The
    unit gradient also keeps the step right on the band's crease, where a finite difference
    flattens |grad| but not its sign. Continuous in pts: the step vanishes on the mid surface."""
    t = getattr(comp, "thickness_um", None)
    if t is None or float(t) <= 0.0:
        raise ValueError(f"compartment {comp.kind} {comp.key} has no thickness_um, so it has no "
                         f"mid surface. Set thickness_um on the layer.")
    x = np.array(pts, np.float64).reshape(-1, 3)
    for _ in range(int(n_steps)):
        f = np.asarray(comp.phi(x), np.float64) + 0.5 * float(t)
        g = _grad(comp.phi, x)
        g = g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-12)
        x = x - f[:, None] * g
    return x


def layer_thickness(mu, pack, geom):
    """The spacing h of a ring type's layers, um: the short extent of its free shape at its packed
    volume mu / PACK, 2 R_ref min(a) by the shape grammar (geometry.shape; for an ellipsoid, CAPS 0
    and FLAT 1, that is 2 R_p min(E^(2/3), E^(-1/3)) as before Phase 4) -- a ring cell lies with
    its short axis across its layer (a circumferential smooth muscle cell, a flat endothelial
    cell). Smooth muscle of 1000 um^3 at ELONG 8 and PACK 0.85: h = 6.5 um; a flat endothelial
    cell of 500 um^3 at ELONG 0.15 and PACK 0.9: h = 2.9 um. Processes do not set a layer."""
    from geometry import shape
    r, _ = shape.type_ref_radius(geom, None, float(mu) / max(float(pack), 1e-6))
    _, semi, _ = shape.metric(geom.ELONG.v, geom.CAPS.v, geom.FLAT.v)
    return float(2.0 * r * float(np.min(semi)))


def _depth(comp, x, reach):
    """A ring type's depth coordinate in its compartment, um: from a tube layer's INNER face
    (comp.depth, exact on the tube chart), or from any other compartment's boundary (-edge
    distance, first order, saturated at reach)."""
    if comp.depth is not None:
        return np.asarray(comp.depth(x), np.float64)
    return -_edge_from_phi(comp.phi, x, comp.phi(x), reach)


def _depth_dir(comp, x):
    """The unit direction in which _depth grows."""
    g = _grad(comp.depth, x) if comp.depth is not None else -_grad(comp.phi, x)
    return g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-12)


def _move_to_depth(comp, x, cur, goal, reach, n_steps=_NEWTON_STEPS):
    """Newton steps along the depth's unit gradient from depth `cur` to `goal`. A step that would
    carry a point over the depth's ridge (the medial surface of a compartment with no inner face,
    where the gradient turns back) stops at the ridge instead -- bisected to where the gradient
    still points the way it started -- so a seed asked deeper than its compartment reaches
    settles on its medial surface, from whichever side it came."""
    x = np.array(x, np.float64)
    cur = np.array(cur, np.float64)
    live = np.ones(len(x), bool)        # a seed stopped on the ridge stays there: the depth read
    for step in range(int(n_steps)):    # ON the crease is first order only and over-reads it
        rows = np.flatnonzero(live)
        if not len(rows):
            break
        g0 = _depth_dir(comp, x[rows])
        dx = (goal[rows] - cur[rows])[:, None] * g0
        x1 = x[rows] + dx
        over = np.flatnonzero(np.einsum("ij,ij->i", _depth_dir(comp, x1), g0) < 0.0)
        if len(over):
            lo, hi = np.zeros(len(over)), np.ones(len(over))
            for _ in range(6):
                mid = 0.5 * (lo + hi)
                flip = np.einsum("ij,ij->i", _depth_dir(comp, x[rows][over]
                                                         + mid[:, None] * dx[over]),
                                 g0[over]) < 0.0
                hi = np.where(flip, mid, hi)
                lo = np.where(flip, lo, mid)
            x1[over] = x[rows][over] + lo[:, None] * dx[over]
            live[rows[over]] = False
        x[rows] = x1
        if step < int(n_steps) - 1:
            rows = np.flatnonzero(live)
            if len(rows):
                cur[rows] = _depth(comp, x[rows], reach)
    return x


def ring_snap(comp, pts, h, order, n_steps=_NEWTON_STEPS):
    """Ring seeds pulled toward their layer; returns the points.

    The layers are bins of the depth (_depth), h wide (layer_thickness), each seed pulled `order`
    of the way toward its bin's centre: in a tube layer of thickness t the full bins [i h, (i + 1)
    h) from the inner face and one partial bin [floor(t / h) h, t] whose centre is its own middle
    -- so a layer thinner than a cell is ONE ring on its mid radius and a thicker one stacks rings
    from the lumen outwards. In a compartment with no inner face the bins count RING_LAYERS deep
    from its boundary and deeper seeds stay put; a sheet with a thickness but no inner face (a
    septum) has one layer, its mid surface. A seed outside its compartment's inner face belongs
    to the first bin, one past its outer face to the last.

    CONTINUOUS IN POSITION AND IN THETA (review 2026-11-30). Where a seed's depth crosses a bin
    boundary its target jumps by a bin, so the PULL fades to 0 within w = min(BIRTH_EDGE_UM, h / 4)
    of every boundary (not the birth: a faded birth cost the heart's media 25-30% of its cells'
    weight, kappa 1.47); and as the layer grows past a multiple of h, the new boundary's fade and
    the new partial bin's centre ramp in with the partial bin's width r = t - floor(t / h) h over
    the same w, from exactly the state just below the multiple. A step that would cross a
    compartment's medial surface stops on it (_move_to_depth)."""
    x = np.array(pts, np.float64).reshape(-1, 3)
    order = float(order)
    h = max(float(h), 1e-6)
    w = min(BIRTH_EDGE_UM, 0.25 * h)
    t = getattr(comp, "thickness_um", None)
    if t is not None and comp.depth is None:
        mid = midsurface(x, comp)
        return x + order * (mid - x)
    if not len(x):
        return x
    if t is not None:
        t = float(t)
        nfull = int(np.floor(t / h))
        reach = t + h
        d = _depth(comp, x, reach)
        i = np.floor(np.clip(d, 0.0, None) / h)
        a = smoothstep((t - nfull * h) / w) if nfull >= 1 else 1.0
        c_part = 0.5 * (nfull * h + t)
        if nfull >= 1:
            c_part = (1.0 - a) * (nfull - 0.5) * h + a * c_part
        centre = np.where(i >= nfull, c_part, (i + 0.5) * h)
        bounds = h * np.arange(1, nfull + 1)
        strength = np.ones(len(bounds))
        if nfull >= 1:
            strength[-1] = a
    else:
        reach = (RING_LAYERS + 1.0) * h
        d = _depth(comp, x, reach)
        i = np.floor(np.clip(d, 0.0, None) / h)
        centre = np.where(i >= RING_LAYERS, d, (i + 0.5) * h)
        bounds = h * np.arange(1, RING_LAYERS + 1)
        strength = np.ones(len(bounds))
    pull = np.ones(len(x))
    if len(bounds):
        near = smoothstep(np.abs(d[:, None] - bounds[None, :]) / w)
        pull = np.min(1.0 - strength[None, :] * (1.0 - near), axis=1)
    goal = d + order * pull * (centre - d)
    return _move_to_depth(comp, x, d, goal, reach, n_steps)


def hold_depth(comp, pts, depth, layer_um, n_steps=_NEWTON_STEPS):
    """Points moved back along the depth's gradient to the depths they had (`depth`, from
    seed_depth): a relaxed ring seed keeps the place its birth snap gave it across its layer, so
    ORDER stays the share of the way onto the layer however often the seeds are relaxed (re-
    snapping each relaxation compounded it to 1 - (1 - ORDER)^3) and no bin boundary is crossed."""
    x = np.array(pts, np.float64).reshape(-1, 3)
    if not len(x):
        return x
    reach = _ring_reach(comp, layer_um)
    return _move_to_depth(comp, x, _depth(comp, x, reach), np.asarray(depth, np.float64), reach,
                          n_steps)


def _ring_reach(comp, h):
    t = getattr(comp, "thickness_um", None)
    return (float(t) if t is not None else RING_LAYERS * float(h)) + float(h)


def seed_depth(comp, pts, layer_um):
    """A ring seed's depth in its compartment (_depth), the coordinate hold_depth restores."""
    return _depth(comp, np.asarray(pts, np.float64).reshape(-1, 3), _ring_reach(comp, layer_um))


def _unit(v):
    v = np.asarray(v, np.float64)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def slerp_axes(d, n, a):
    """tissue_direction.slerp_axis for many axes at once: each d (n, 3) turned a fraction a of the
    shortest arc toward the NEAR end of the headless axis n, so a = 0 leaves it and a = 1 lands on
    +-n. Bit-for-bit the same formula, so ALIGN means what it meant in legacy."""
    d, n = _unit(d), _unit(n)
    a = np.broadcast_to(np.asarray(a, np.float64), d.shape[:1])
    n = np.where(((d * n).sum(1) < 0.0)[:, None], -n, n)
    g = np.arccos(np.clip((d * n).sum(1), -1.0, 1.0))
    k = _unit(np.cross(d, n))
    t = (a * g)[:, None]
    out = (d * np.cos(t) + np.cross(k, d) * np.sin(t)
           + k * (k * d).sum(1, keepdims=True) * (1.0 - np.cos(t)))
    return np.where(((a <= 0.0) | (g <= 1e-12))[:, None], d, out)


def body_rotation(e1, a, o3):
    """Each cell's body rotation (n, 3, 3), its columns the body x, y, z axes in the world (x, y,
    z); body z is the long axis scene._stretch elongates (the disc normal of an oblate cell).

    The cell's FROZEN frame is scene.rotation_matrix(polar0, azim0, 360 o3[2]) with cos polar0 = 1
    - 2 o3[0] and azim0 = 360 o3[1] -- its long axis uniform on the sphere, as legacy cell_geometry
    draws it, and a frozen roll about it. The pull a (in [0, 1]) turns that long axis a share a of
    the shortest arc toward the near end of the compartment's e1 (slerp_axes, so ALIGN means what
    it meant), and the WHOLE frame is carried by that same rotation: a = 0 is the frozen frame, a
    = 1 a cell lying exactly along e1, and the cross-section turns with the axis instead of being
    re-rolled about it. Legacy wrote the new axis as (polar, azim) and set the roll on top, so at
    an end-on director (e1 = +-z, TILT_DEG 0, the class bound) azim was rounding noise and a TILT
    of 1e-6 degrees turned the body's cross-section by a median 42 degrees (measured). The
    rotation here is continuous in e1 and a, except at the near-end switch."""
    o3 = np.atleast_2d(np.asarray(o3, np.float64))
    n = len(o3)
    R0 = Rotation.from_euler("ZYZ", np.stack([2.0 * np.pi * o3[:, 1],
                                              np.arccos(np.clip(1.0 - 2.0 * o3[:, 0], -1.0, 1.0)),
                                              2.0 * np.pi * o3[:, 2]], 1)).as_matrix()
    d0 = R0[:, :, 2]
    d = slerp_axes(d0, np.broadcast_to(np.asarray(e1, np.float64), d0.shape), a)
    # the shortest-arc rotation taking d0 onto d (Rodrigues without dividing by |v|, so it is I
    # where they coincide); the slerp turns by at most 90 degrees, so 1 + c >= 1
    v = np.cross(d0, d)
    c = (d0 * d).sum(1)
    K = np.zeros((n, 3, 3))
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -v[:, 2], v[:, 1], -v[:, 0]
    K[:, 1, 0], K[:, 2, 0], K[:, 2, 1] = v[:, 2], -v[:, 1], v[:, 0]
    Rs = np.eye(3) + K + (K @ K) / np.maximum(1.0 + c, 1e-12)[:, None, None]
    return Rs @ R0


def angles_of(R):
    """The legacy body angles (POLAR_DEG, AZIM_DEG, ROLL_DEG) per row, (n, 3), of rotations (n, 3,
    3): scene.rotation_matrix of them gives R back (ZYZ, azim first), to 1e-15 away from the pole.
    Where the long axis is +-z the angles are not unique (gimbal lock: scipy sets the roll to 0 and
    puts the turn into azim), and scipy treats a polar angle under ~1e-7 rad as locked, so there
    the angles give R back only to the size of that angle (1.7e-8 measured at 1e-6 degrees) -- a
    bounded rounding, not a jump."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Gimbal lock")
        eul = Rotation.from_matrix(np.asarray(R, np.float64).reshape(-1, 3, 3)).as_euler(
            "ZYZ", degrees=True)
    # a tiny negative angle mod 360 rounds to exactly 360.0; fold it to 0
    wrap = np.mod(eul[:, [0, 2]], 360.0)
    wrap = np.where(wrap >= 360.0, wrap - 360.0, wrap)
    return np.stack([eul[:, 1], wrap[:, 0], wrap[:, 1]], 1)


def orient(e1, a, o3):
    """The legacy body angles (POLAR_DEG, AZIM_DEG, ROLL_DEG) per row, (n, 3), of body_rotation:
    scene.rotation_matrix of them maps body z onto the cell's long axis -- its frozen isotropic
    axis turned toward e1 by a -- and carries its frozen roll (o3[2]) along. The pull a is the
    caller's: ALIGN keeps its legacy meaning when a = gain x type ALIGN x S."""
    return angles_of(body_rotation(e1, a, o3))


def _recipe_of(comp, recipes):
    """The recipe that spawns a compartment's cells, or None for a cell-free one. The
    compartment's own recipe wins; the world's Recipes is read only for a background or bundle that
    carries none."""
    if comp.kind in CELL_FREE:
        return None
    if comp.recipe is not None:
        return comp.recipe
    fallback = {"background": "Background", "bundle": "Bundle"}.get(comp.kind)
    return getattr(recipes, fallback, None) if (recipes is not None and fallback) else None


def _plans(comps, recipes, names, mu, elong, arr, order, vol_c, pi_of, geoms):
    """One plan per cellular compartment -- its recipe, composition, PACK, volume, mean cell and
    pool threshold q -- and one PAIR per (compartment, type) it spawns: a lattice pair (its site
    spacing) or a pool pair (its rank interval per unit membership, q pi_t, and for a ring type its
    layer spacing)."""
    plans, pool_pairs, lattice_pairs = [], [], []
    for pos, comp in enumerate(comps):
        rec = _recipe_of(comp, recipes)
        if rec is None:
            continue
        if comp.cid not in vol_c:
            raise ValueError(f"vol_c has no volume for compartment cid {comp.cid} ({comp.kind} "
                             f"{comp.key}). Pass vol_c = {{cid: smooth volume um^3}} for every "
                             f"cellular compartment (the compartments report's smooth volume).")
        if float(vol_c[comp.cid]) <= 0.0:
            continue
        pi = np.asarray(pi_of[comp.cid], np.float64) if (pi_of and comp.cid in pi_of) \
            else mix_weights(rec, names)
        pi = pi / max(float(pi.sum()), 1e-12)
        pack = float(rec.PACK.v)
        mu_bar = float(pi @ mu)
        pooled = np.array([pi[t] > 0 and arr[t] != "lattice" for t in range(len(names))])
        share = float(pi[pooled].sum())
        q = threshold(pack * share, pi, mu) / share if share > 0 else 0.0
        p = dict(pos=pos, comp=comp, recipe=rec, pi=pi, pack=pack, vol=float(vol_c[comp.cid]),
                 mu_bar=mu_bar, q=q, border=border_width(comp))
        plans.append(p)
        for t in np.flatnonzero(pi > 0):
            pr = dict(plan=p, pos=pos, comp=comp, t=int(t), name=names[t], arr=arr[t],
                      order=float(order[t]))
            if arr[t] == "lattice":
                pr["s"], pr["l"] = lattice_spacing(mu_bar / (pi[t] * pack), elong[t])
                lattice_pairs.append(pr)
            else:
                pr["q"] = q * float(pi[t])
                if arr[t] == "ring":
                    pr["h"] = layer_thickness(mu[t], pack, geoms[t])
                pool_pairs.append(pr)
    return plans, pool_pairs, lattice_pairs


def _pool_births(seed, comps, pairs, domain):
    """The born pool candidates of every pool pair, in pair order (module docstring): at each
    candidate the rank axis is cut into consecutive intervals of length m_k(x) q pi_t, and a
    candidate is the pair whose interval holds its rank u, weighted by the ramps at both of the
    interval's ends and the slab face fade -- a ring pair's at the layer it is pulled onto
    (_ring), not where it was drawn."""
    by_pos = {}
    for pr in pairs:
        by_pos[pr["pos"]] = by_pos.get(pr["pos"], 0.0) + pr["q"]
    P = pool(seed, domain, u_max=max(by_pos.values()))
    x, u = P["xyz"], P["u"]
    n = len(u)
    M = spawn_fields(comps, x) if n else np.zeros((len(comps), 0))
    base = face_fade(x[:, 2], domain.z_half)
    A = np.zeros(n)
    out = []
    for pr in pairs:
        q = pr["q"]
        L = M[pr["pos"]] * q
        inside = (u >= A) & (u < A + L)
        up = smoothstep((A + L - u) / (BIRTH_DELTA * q))
        lo = np.ones(n)
        low = A > 0.0
        lo[low] = smoothstep((u[low] - A[low]) / (BIRTH_DELTA * np.minimum(A[low], q)))
        beta = np.where(inside, up * lo, 0.0) * (1.0 if pr["arr"] == "ring" else base)
        A = A + L
        sel = np.flatnonzero(beta > 0.0)
        out.append(dict(pair=pr, key=[P["key"][i] for i in sel.tolist()], xyz=x[sel].copy(),
                        beta=beta[sel], z=P["z"][sel], z_nf=P["z_nf"][sel], o3=P["o3"][sel]))
    return out


def _ring(comps, b, domain):
    """A ring pair's births pulled onto their layers (ring_snap), faded where the pull leaves them
    under another compartment (their own membership below 1/2 there) and off the slab faces at
    their new place."""
    pr = b["pair"]
    if not len(b["xyz"]):
        return b
    x = ring_snap(pr["comp"], b["xyz"], pr["h"], pr["order"])
    x = min_image(x, px=domain.px, py=domain.py)
    m = spawn_fields(comps, x)[pr["pos"]]
    beta = b["beta"] * smoothstep(2.0 * m) * face_fade(x[:, 2], domain.z_half)
    live = beta > 0.0
    return dict(b, key=[k for k, ok in zip(b["key"], live) if ok], xyz=x[live], beta=beta[live],
                z=b["z"][live], z_nf=b["z_nf"][live], o3=b["o3"][live])


def _lattice_axis(comp):
    """The direction a compartment's lattice rows run along, as a vector whose SIGN is continuous
    in theta (lattice_sites relabels every site when it flips). Wherever the compartment carries
    its structure's DECLARED axis (comp.chart['axis']: a bundle's or a tube's axis_of(st),
    continuous in DIR_DEG and TILT_DEG and never sign-aligned to anything) the rows run along it,
    so a bundle's rows follow its own ellipsoids even when FLOW 'field' turns its cells to the
    local grain. Elsewhere (a background, a lobule interior) it is the compartment's e1 at the
    anchor, whose sign its frame chose by aligning a headless director to a reference: that sign
    flips where the director crosses perpendicular to the reference, a declared event (module
    docstring)."""
    chart = getattr(comp, "chart", None)
    if isinstance(chart, dict) and chart.get("axis") is not None:
        return _unit(np.asarray(chart["axis"], np.float64).reshape(3))
    return np.asarray(comp.frame(ANCHOR[None])[0], np.float64).reshape(-1, 3)[0]


def _lattice_groups(pairs):
    """Lattice pairs that would lay the SAME lattice -- one type, one spacing, one axis, one ORDER:
    the lobule interiors of one host, the instances of one bundle structure -- grouped, in pair
    order. Drawn apart, two such lattices put their sites on the same points and thinned them
    independently, so where the two memberships overlap a site was born twice, two cells on one
    seed (review 2026-11-30)."""
    groups = {}
    for pr in pairs:
        ax = _lattice_axis(pr["comp"])
        key = (pr["name"], round(pr["s"], 9), round(pr["l"], 9), tuple(np.round(ax, 9)),
               round(pr["order"], 9))
        groups.setdefault(key, []).append(pr)
    return list(groups.values())


def _lattice_births(seed, comps, group, domain):
    """The born sites of one lattice (_lattice_groups), its rows along _lattice_axis (one direction
    for the whole lattice: a curved bundle's rows do not follow its curvature; each cell still
    turns to its own local e1), one births entry per compartment that shares it. Each site's v is
    cut into consecutive intervals, one per compartment in priority order, of length its
    membership there times the site's seam share (lattice_sites: where the lattice overlaps its
    own periodic image), exactly as the pool cuts its rank: a site is born in the compartment whose
    interval holds its v -- at most once -- weighted by the ramps at both ends (BIRTH_DELTA of the
    whole unit range at the top, of the stack beneath at the bottom) and the slab face fade. The
    lattice is keyed by the KINDS of its compartments, so it does not
    change when a lobule appears or goes."""
    group = sorted(group, key=lambda pr: pr["pos"])
    pr0 = group[0]
    kinds = tuple(sorted({pr["comp"].kind for pr in group}))

    def inside(q):
        return np.min(np.stack([np.asarray(pr["comp"].phi(q), np.float64)
                                - 0.5 * pr["plan"]["border"] for pr in group]), axis=0)
    L = lattice_sites(seed, kinds, pr0["s"], pr0["l"], _lattice_axis(pr0["comp"]), domain,
                      pr0["order"], pr0["name"], inside=inside)
    x, v = L["xyz"], L["v"]
    n = len(x)
    # the seam crossfade is a share of the density, like a membership (lattice_sites): it thins
    # the sites by v, it does not shrink them
    M = spawn_fields(comps, x) * L["w_seam"][None] if n else np.zeros((len(comps), 0))
    base = face_fade(x[:, 2], domain.z_half) if n else np.zeros(0)
    A = np.zeros(n)
    out = []
    for pr in group:
        m = M[pr["pos"]]
        up = smoothstep((A + m - v) / BIRTH_DELTA)
        lo = np.ones(n)
        low = A > 0.0
        lo[low] = smoothstep((v[low] - A[low]) / (BIRTH_DELTA * np.minimum(A[low], 1.0)))
        beta = np.where((v >= A) & (v < A + m), up * lo, 0.0) * base
        A = A + m
        live = beta > 0.0
        out.append(dict(pair=pr, key=[k for k, ok in zip(L["keys"], live) if ok], xyz=x[live],
                        beta=beta[live], z=L["z"][live], z_nf=L["z_nf"][live], o3=L["o3"][live]))
    return out


def _frames(b, align, gain):
    """Each born cell's orientation input: its compartment's e1 at the seed and the pull a = gain x
    its type's ALIGN x the frame's coherence S there (a = 0 for ORIENT 'random': isotropic)."""
    pr = b["pair"]
    n = len(b["xyz"])
    if pr["plan"]["recipe"].ORIENT == "random" or not n:
        return np.zeros((n, 3)), np.zeros(n)
    fr = pr["comp"].frame(b["xyz"])
    e1 = np.asarray(fr[0], np.float64).reshape(-1, 3)
    S = np.asarray(fr[-1], np.float64).reshape(-1)
    g = float(gain.get(pr["comp"].cid, 1.0)) if isinstance(gain, dict) else float(gain)
    return e1, np.clip(g * float(align[pr["t"]]) * S, 0.0, 1.0)


def seed_cells(seed, comps, recipes, CellTypes, domain, vol_c, align_gain=1.0, pi_of=None):
    """Every cell of the scene: spawn fields, counts from volume, soft births, each type's
    arrangement, orientation and target volume (module docstring). `vol_c` maps each cellular
    compartment's cid to its smooth volume in um^3 -- the |C_k| the targets fill to PACK_k.
    `align_gain` (a number, or {cid: gain}) is the architecture's share of the pull toward e1
    (legacy: TissueArchitecture.ALIGN x the structure's ALIGN), multiplied by the type's ALIGN and
    the frame's coherence S. `pi_of` ({cid: weights in CellTypes order}) overrides a recipe's
    Mix. The type volumes use the block's lateral voxel as um_per_vox. Cell-free kinds,
    compartments without a recipe and compartments of zero volume spawn no cells; every returned
    beta is > 0."""
    comps = sorted(comps, key=lambda c: c.cid)
    mu, sigma, elong, names = type_volumes(CellTypes, um_per_vox=float(domain.block.spacing[2]))
    arr, order = placements(CellTypes, names)
    align = np.array([float(CellTypes[nm].Geometry.ALIGN.v) for nm in names])
    plans, pool_pairs, lattice_pairs = _plans(comps, recipes, names, mu, elong, arr, order,
                                              vol_c, pi_of,
                                              [CellTypes[nm].Geometry for nm in names])
    births = _pool_births(seed, comps, pool_pairs, domain) if pool_pairs else []
    births = [_ring(comps, b, domain) if b["pair"]["arr"] == "ring" else b for b in births]
    for group in _lattice_groups(lattice_pairs):
        births += _lattice_births(seed, comps, group, domain)
    births.sort(key=lambda b: (b["pair"]["pos"], b["pair"]["t"]))
    for b in births:
        b["e1"], b["align"] = _frames(b, align, align_gain)

    def cat(name, shape):
        return np.concatenate([b[name] for b in births]) if births else np.zeros(shape)

    def per(fn, dtype):
        return np.concatenate([np.full(len(b["xyz"]), fn(b["pair"]), dtype=dtype)
                               for b in births]) if births else np.zeros(0, dtype)

    cid = per(lambda pr: pr["comp"].cid, np.int64)
    t = per(lambda pr: pr["t"], np.int64)
    beta, o3, e1, a = cat("beta", 0), cat("o3", (0, 3)), cat("e1", (0, 3)), cat("align", 0)
    xyz = cat("xyz", (0, 3))
    v_star, v_full, kappa = target_volumes(
        beta=beta, mu_t=mu[t], sigma_t=sigma[t], zn=cat("z", 0), groups=cid,
        pack_of_group={p["comp"].cid: p["pack"] for p in plans},
        vol_of_group={p["comp"].cid: p["vol"] for p in plans},
        mu_bar_of_group={p["comp"].cid: p["mu_bar"] for p in plans})
    held = {c: float(v_star[cid == c].sum()) for c in np.unique(cid).tolist()}
    report = {p["comp"].cid: _report(p, births, kappa, held, names) for p in plans}
    R = body_rotation(e1, a, o3) if len(t) else np.zeros((0, 3, 3))
    return SeedSet(key=[k for b in births for k in b["key"]], cid=cid, type=t, xyz=xyz, beta=beta,
                   v_full=v_full, v_star=v_star,
                   angles=angles_of(R) if len(t) else np.zeros((0, 3)), z_nf=cat("z_nf", 0),
                   arrangement=per(lambda pr: pr["arr"], object),
                   order=per(lambda pr: pr["order"], np.float64),
                   layer_um=per(lambda pr: pr.get("h", np.nan), np.float64),
                   axis=R[:, :, 2], align=a, names=names, kappa=kappa, report=report)


def _report(p, births, kappa, held, names):
    """One compartment's counts: the counts-from-volume N against the cells born, how many are
    still ramping in, its kappa (1 = the births hold exactly PACK |C| at their full sizes), the
    share of PACK |C| no cell is dealt (`unfilled`: 0 once the births hold one mean cell,
    target_volumes), which the partition leaves as matrix, and per type its arrangement and
    births."""
    cid = p["comp"].cid
    mine = [b for b in births if b["pair"]["comp"].cid == cid]
    n_born = sum(len(b["xyz"]) for b in mine)
    want = p["pack"] * p["vol"]
    beta = np.concatenate([b["beta"] for b in mine]) if mine else np.zeros(0)
    types = {}
    for b in mine:
        pr = b["pair"]
        types[pr["name"]] = dict(arrangement=pr["arr"], order=pr["order"], share=float(
            p["pi"][pr["t"]]), n_born=len(b["xyz"]), sum_beta=float(b["beta"].sum()),
            **{k: pr[k] for k in ("s", "l", "h", "q") if k in pr})
    return dict(kind=p["comp"].kind, key=p["comp"].key, pack=p["pack"], vol_um3=p["vol"],
                mu_bar_um3=p["mu_bar"], border_um=p["border"], q=p["q"],
                n_expected=want / max(p["mu_bar"], 1e-12), n_born=n_born,
                n_newborn=int((beta < 1.0).sum()), sum_beta=float(beta.sum()),
                kappa=kappa.get(cid, float("nan")),
                unfilled=max(0.0, 1.0 - held.get(cid, 0.0) / max(want, 1e-12)), types=types)


def centroids(owner, grid, xyz, n, px, py):
    """Each cell's centroid: the mean of its voxels taken as minimum-image displacements from its
    OWN seed, so a cell straddling the lateral wrap is averaged across it, not smeared over the
    period. `owner` holds label j + 1 for cell row j (<= 0 is matrix) on `grid` (a dropin.Grid in
    um). The result is seed + mean displacement and is NOT wrapped back into the period, so
    centroid - seed is the move a relaxation step takes. A cell with no voxels keeps its seed."""
    xyz = np.asarray(xyz, np.float64).reshape(-1, 3)
    lab = np.asarray(owner).ravel()
    vox = np.flatnonzero((lab > 0) & (lab <= int(n)))
    j = lab[vox].astype(np.int64) - 1
    iz, iy, ix = np.unravel_index(vox, tuple(grid.shape))
    pts = np.stack([grid.origin[2] + ix * grid.spacing[2], grid.origin[1] + iy * grid.spacing[1],
                    grid.origin[0] + iz * grid.spacing[0]], 1)
    d = min_image(pts - xyz[j], px=px, py=py)
    cnt = np.bincount(j, minlength=int(n)).astype(np.float64)
    mean = np.stack([np.bincount(j, weights=d[:, a], minlength=int(n)) for a in range(3)], 1)
    return xyz[:int(n)] + mean / np.maximum(cnt, 1.0)[:, None]
