"""Compartments: the regions a v4 tissue is made of, before any cell is placed (brief Stage 1a).

A compartment is a region with a signed distance phi in um (negative inside), a frame -- which way
its cells point, and how coherently -- and a recipe saying what it spawns. IT IS WHERE CELLS ARE
BORN, NOT A CONTAINER (Max, 2026-11-30): geometry.seeding turns the compartments into spawn fields
whose edges may overlap, and the partition then lets every cell compete for space with every other,
so a boundary between two tissues is drawn by their cells. No kind is a wall (Max, 2026-12-02):
an elastic lamina is a gap in the births, and its elastin is laid on its cells by the matrix. The
kinds, in priority order (geometry.domain.KIND_ORDER): glass, then each tube from its lumen outwards (lumen,
endothelium, internal elastic lamina, media, adventitia), septa, lobule interiors, bundles, and the
background, which is the tissue footprint minus everything above it. A point belongs to the FIRST
compartment whose phi is negative there, so overlaps never need resolving by hand: a vessel running
through a bundle simply wins its own voxels, and a lumen is never tissue whatever crosses it.

Everything is built natively in um over the periodic slab, from the frozen block fields of the
tape (support3, dir_a..dir_e, struct_noise) and the keyed side streams of geometry.rng. Nothing
here calls tissue_structures.build_architecture, draws from tape.rng, or resamples anything when
theta moves: theta only thresholds, scales and maps frozen draws.

  * The FOOTPRINT is the legacy support field -- support3 smoothed and thresholded at the (1 -
    COVER) quantile -- smoothed PERIODICALLY (the block is the lateral period) and turned into a
    distance by its first-order level set (sdf.level_sdf), so it slides with COVER instead of
    stepping a voxel at a time. Glass is its outside.
  * BUNDLES are unions of det-1 ellipsoids along the structure's axis around keyed centres,
    roughened by the structure's own frozen noise, their common radius solved by bisection on
    the partial-volume size so the bundle holds exactly FRAC of the footprint.
  * TUBES are a persistent walk from a keyed start, low-passed over the tube's own outer radius
    and charted by (s, theta, rho); every wall layer is a shell of rho - r(s) at fixed depths.
  * LOBULES are a volume-exact power diagram of a keyed, soft-born seed pool inside their host
    (a bundle or the whole tissue): each lobule is its metric ball cut by its power planes, and
    the septum the exact band around the planes where two lobules really meet. The lobules claim
    what their births give them and no more, so the host keeps whatever they leave.

Points are (x, y, z) arrays (..., 3) in um and grids (z, y, x) (CLAUDE.md invariant 3); the lateral
period is always passed as the named pair px, py and applied only through sdf.min_image, the
metric minimum image (_MetricImage, which starts from it) or an explicit modulo on the block's
own extent.

Every Gaussian here is either exact on the period (laterally, in Fourier space) or cut where its
tail is below float64 resolution (GAUSS_TAIL), so no smoothing length -- SUPPORT_SCALE, SCALE_UM,
BUMP_SCALE_UM, a tube's outer radius, R_CORR_UM -- steps the field when its kernel gains a tap.

THE DISCRETE EVENTS THAT REMAIN (brief invariant 4 allows an element appearing, a type flip or a
change of contact; everything else here is continuous in theta):
  * the bundle instance count k = clip(round(FRAC |F| / V_inst), 1, N_MAX) -- a bundle appears
    whole, as legacy seed_counts did (its centre is keyed, so the others never move);
  * a tube wall layer whose thickness reaches 0 (IEL_UM, MEDIA_UM, ADVENT_UM at their lower
    bound) is dropped -- a layer vanishing;
  * the tube walk's end jumps when the walk grazes its z limit tangentially (the first exit index
    changes); otherwise the fractional last step moves the end continuously;
  * the tube chart's s and theta jump across the medial axis of a bend (rho never does), and the
    RMF anchor switches its reference from z to x when the start tangent is within 8 degrees of z.
    SINCE THE CROSS-SECTION DEPENDS ON THETA (2026-12-02) THE DEPTH d JUMPS THERE TOO, wherever the
    nearest centreline point switches pass or periodic image: on the half-period plane where a
    tube meets its own image (beyond the outer wall, inside a wide spawning band: on a 52 um
    period an adventitia of BORDER_UM 10 measured a birth-membership step 0.054 -> 0.222), at the
    joint where the walk's blunt caps meet, and on a bend's medial axis outside the wall (review
    2026-12-02). OPEN: the fix is the depth as the minimum over the candidate passes and images,
    each with its own (s, theta) -- a min of continuous functions;
  * frame_from_e1 switches its reference from z to x when |e1 . z| > 0.99, and a headless
    director is sign-aligned (to the structure axis, or to +x) -- a vector flip of an axis that
    has no sign;
  * director_at's slerp takes the near end of the headless director, which switches where the
    director is perpendicular to the axis (legacy blend_axis and slerp_axis do the same);
  * the footprint at COVER exactly 0 or 1 is a constant (all glass / all tissue), not the limit
    of the level set (one voxel at the extremum of the support field differs);
  * lobules: a lobule appearing (born at a weight that ramps up from 0, so it claims ~0 volume
    and its septa ~0 area at birth -- the element appears, the host does not flip), a pool
    candidate whose z bin appears when z_half grows, a lobule switching owner in the solve's
    top-K when more than LOB_K lobules compete, and the solver's voxel staircase (volumes exact
    to its tolerance, not continuously);
  * the tube clamp factor reads the curvature over a window set by the period (a world-level
    constant); a sharper bend entering it is an event of the period, not of theta.
"""
import zlib

import numpy as np
from scipy.signal import fftconvolve
from scipy.spatial import cKDTree

import config as cfg
import tissue_direction as td
from geometry import dropin, sdf
from geometry.domain import CELL_FREE, KIND_ORDER, NOT_TISSUE, BlockField, Compartment
from geometry.partition import TopK, solve_weights
from geometry.rng import rng_for
from parameter import Ordered, Recipes, Vasculature

# a region that is not there: phi this far outside (or inside) everywhere. Finite, so the
# arithmetic of unions, smooth volumes and birth fades never meets an inf
FAR_UM = 1.0e6
DIR_KEYS = ("dir_a", "dir_b", "dir_c", "dir_d", "dir_e")
TUBE_LAYERS = ("endothelium", "iel", "media", "adventitia")
# a Gaussian kernel is cut at this many sigma, NOT at legacy's 3: the cut radius is an integer
# that steps with sigma (a fitted or derived theta), and at 3 sigma every step added two taps of
# 1.1% of the peak -- measured, the footprint boundary moved 0.545 um at SUPPORT_SCALE 10.168
# (radius 30 -> 31) against 0.008-0.015 um for an ordinary step of 0.002, and the prior director
# turned 1.0 degree at the step against 0.03. At 10 sigma the taps a step adds weigh exp(-50) ~
# 2e-22 of the peak, under float64's 2.2e-16, so the field is continuous in sigma to the last bit.
# The lateral axes need no cut at all: they are smoothed exactly on the period, in Fourier space
GAUSS_TAIL = 10.0

# tube centreline. The step is theta-free, so the k-th frozen normal always bends the walk at the
# same arc length; 4096 steps of 1 um reach far past any period the prior makes (P <= ~600 um)
WALK_STEP_UM = 1.0
WALK_N = 4096
# per side, the walk stops after this many periods of path length (laterally there is no edge to
# leave by). Half, not one: a walk of one period per side covers the period twice and comes back
# next to itself -- measured on in-plane walks over a 512 px period, the second pass runs a median
# 20-23 um off the first where it passes the start (p10 8-12, p90 31-32; PERSIST_UM 400 and
# 2000), inside the default 28 um outer radius: a fused double vessel nobody declared. Half a
# period per side is one period of path in all, so an in-plane tube crosses the block about once
# and ENDS INSIDE IT IN TWO BLUNT CAPS (a known limitation). The caps only come back next to each
# other when the tube runs along x or y, where the period's lattice has a vector of that length:
# measured on a 166 um (512 px) period at PERSIST_UM 5000, TILT 90, the ends lie 19 um apart at
# DIR 0 (the walk's z drift) but 77 um apart at DIR 20 and 74 um at DIR 45 (~0.45 P, the minimum
# image of a period-long step along an oblique line), with the gap's midpoint 24 um outside the
# lumen: a vessel that visibly stops twice. Tapering the radius to 0 over the last outer radius of
# each side was weighed and NOT done: on a 160 px period (52 um) the default 28 um outer radius
# would taper the whole walk, and the taper's slope would cost every tube's phi a gradient factor
WALK_PERIODS = 0.5
# the tangent sequence is low-passed over the tube's own outer radius (never less than this): a
# wall cannot follow a bend tighter than its own thickness. Measured on raw walks of 1 um steps at
# PERSIST_UM 400: median curvature radius 17 um, min 5.6 um over 300 um of walk, against an outer
# radius of 28 um at the TubeRecipe defaults -- every default tube would fold or be clamped thin.
# Low-passed, the clamp bound in 0 of 40 default tubes at PERSIST_UM 400 and in 1 of 40 (to 0.97)
# at 100, on a 512 px period
WALK_SMOOTH_MIN_UM = 4.0
# the outer radius is held below this share of the tightest curvature radius of the walk and of
# half the period, so the chart (s, theta, rho) stays one-to-one and the layers never fold
CLAMP_FRAC = 0.9
# r(s) = R_UM (1 + R_WOBBLE g(s)) is floored at this share of R_UM, so a 4 SD dip at R_WOBBLE 0.5
# narrows the lumen instead of turning its radius negative
RADIUS_FLOOR = 0.25
# the radius noise g(s) lives on a fixed arc-length grid this fine, keyed on the tube alone
R_GRID_UM = 1.0
# THE CROSS-SECTION IS NOT A CIRCLE (Max, 2026-12-02: a vessel is a cellular probability field, and
# "in no z plane should it look as cleanly defined" as the circular tube with concentric layers
# did). The lumen radius varies round the vessel as well as along it, log r(s, theta) = log r(s) +
# sum_k a_k(s) cos k theta + b_k(s) sin k theta over the harmonics k = 2..SHAPE_K (k = 1 only moves
# the centre, which the centreline already does), and the wall's thickness by a factor q(s, theta)
# = exp(the same sum over k = 1..WALL_K), every coefficient a unit-variance noise along the walk
# correlated over R_CORR_UM and keyed on the tube alone. Depth past the lumen surface is d = (rho -
# r) / q (tube_depth), so every wall layer is a shell of d and the wall is thicker where q is. The
# harmonics past 2 fall as 1 / k (an oval with a rough edge, not a star); the cells' own shapes add
# everything finer than SHAPE_K
SHAPE_K = 8
WALL_K = 3
# THE LUMINAL SURFACE FOLDS (research 2026-12-02: a fixed arteriole's internal elastic lamina and
# endothelium are corrugated into longitudinal ridges -- spacing ~4-5 um round a 25-70 um vessel,
# amplitude ~0.5 um at physiological size and 4-5 um when constricted, as immersion-fixed tissue
# is; Greensmith 1984, Pitre 2024). A fold field F(s, theta), the harmonics FOLD_K of a unit-
# variance noise weighted by a log-normal band (FOLD_BAND in ln k) round k* = 2 pi r / IEL_WAVE_UM
# and scaled to IEL_WAVE (rms, um), moves the lumen's surface and fades out through the wall:
# d = (x - F h(x)) / q, x = rho - r, h = 1 inside the lumen and (1 - x / D)^2 out to D = twice the
# depth of the IEL's outer face (the folds take the inner media with them), so the media's outer
# edge never folds. F is clipped softly to 0.45 D, which keeps d monotone in rho. The ridges run along the vessel (coefficients correlated over
# FOLD_CORR_UM), so a section shows the same folds in its planes; the cells on them differ
FOLD_K = (4, 64)
FOLD_BAND = 0.2
FOLD_CORR_UM = 100.0
# the clamp and the radius bound read the cross-section's extremes on this many angles
SHAPE_THETA_N = 64
# the chart projects onto the segments of this many nearest vertices, exactly, out to the outer
# radius plus this pad; farther points get rho = reach, a lower bound (their sign is all that
# matters there)
CHART_K = 4
CHART_PAD_UM = 4.0

# lobules: the seed pool bins (32 px x 0.325 um laterally, so they tile every period exactly; z
# bins from z = 0), one candidate per bin; births ramp over BIRTH_DELTA of the rank threshold and
# fade over LOB_EDGE_UM at the host boundary and the slab's open faces
LOB_BIN_UM = 10.4
LOB_EDGE_UM = 5.0
LOB_K = 16
BIRTH_DELTA = 0.02
# the most of its host the lobules may fill (brief: PACK 1). It is a CEILING, not a target: the
# born volumes are scaled DOWN to LOB_PACK |host| when they over-fill it and never up, so a host
# whose births fall short keeps the rest as its own compartment (bundle or background). Scaling
# up, as a partition of the host would, handed the host whole to its first newborn: at the
# 0 <-> 1 birth (LOBULE_UM 129.074 on a 64 px test period) a candidate of birth weight 1.6e-25
# took 79% of the voxels, and with them the host's recipe and context
LOB_PACK = 1.0
LOB_RESOLVE_VOXELS = 8.0

# priority maps and batched evaluations walk a grid in chunks of this many points, so K
# compartments x n points never sits in memory at once
CHUNK = 1 << 18


def _unit(v, axis=-1):
    v = np.asarray(v, np.float64)
    return v / np.maximum(np.linalg.norm(v, axis=axis, keepdims=True), 1e-12)


def _smoothstep(t):
    t = np.clip(np.asarray(t, np.float64), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _tape_array(tape, name):
    """A frozen field off the legacy Tape (attribute and item access both work there), a
    scene.TapeDict, or any plain object a test hands in."""
    try:
        return np.asarray(tape[name])
    except (TypeError, KeyError, IndexError):
        pass
    if not hasattr(tape, name):
        raise KeyError(f"the tape has no '{name}'. Draw it with tape.drawTissueDir(shape=<the "
                       f"block (period) shape>, n_struct=<len(ARCH.Structures)>) before building "
                       f"compartments.")
    return np.asarray(getattr(tape, name))


def grid_points(grid, flat=None):
    """The (x, y, z) um coordinates of a dropin.Grid's voxel centres, (n, 3) in raster order --
    all of them, or only the flat indices given."""
    shape = tuple(grid.shape)
    if flat is None:
        flat = np.arange(int(np.prod(shape)))
    iz, iy, ix = np.unravel_index(np.asarray(flat, np.int64), shape)
    return np.stack([grid.origin[2] + ix * grid.spacing[2],
                     grid.origin[1] + iy * grid.spacing[1],
                     grid.origin[0] + iz * grid.spacing[0]], 1)


def _chunks(grid, chunk=CHUNK):
    n = int(np.prod(grid.shape))
    for a in range(0, n, chunk):
        sl = slice(a, min(a + chunk, n))
        p = grid_points(grid, np.arange(sl.start, sl.stop))
        p.flags.writeable = False
        yield sl, p


def _wrap_xy(pts, px, py):
    """Points folded into [0, px) x [0, py) on the lateral axes (the one-sided form cKDTree's
    boxsize wants); a value that rounds up to the period is folded back to 0."""
    out = np.array(pts, np.float64, copy=True)
    for a, p in ((0, px), (1, py)):
        out[:, a] = np.mod(out[:, a], p)
        out[out[:, a] >= p, a] -= p
    return out


def _as_pts(pts):
    """Points as (n, 3) float64 -- the SAME object when they already are, so the one-slot memos
    below (which key on identity) hit when the priority map hands one array to every compartment."""
    if (isinstance(pts, np.ndarray) and pts.dtype == np.float64 and pts.ndim == 2
            and pts.shape[1] == 3):
        return pts
    return np.asarray(pts, np.float64).reshape(-1, 3)


def _is_frozen(a):
    """A points array nobody can change in place: read-only AND owning its buffer (a read-only
    VIEW of a writeable array still changes when its base does)."""
    return isinstance(a, np.ndarray) and not a.flags.writeable and a.flags.owndata


def _frozen(pts):
    """Points as a read-only (n, 3) float64 array this module owns -- the same object when they
    already are one. The priority map and _realised hand these to every compartment, so the
    memos below hit on identity alone without checksumming the batch K times."""
    a = _as_pts(pts)
    if _is_frozen(a):
        return a
    a = np.array(a, np.float64, copy=True)
    a.flags.writeable = False
    return a


def _content_key(a):
    """What a memo must see unchanged before it may reuse a value computed on the array `a`: its
    shape, and -- unless it is frozen (_is_frozen) -- a CRC-32 of its WHOLE buffer, so an in-place
    edit of any row invalidates the memo (it goes unnoticed with probability 2^-32). Sampling
    every ~n/97-th element, as this used to, returned a stale phi for an edit of an unsampled
    row. 16 ms on the 1.2M points of a full coarse grid, 3.6 ms on a priority-map chunk."""
    if _is_frozen(a):
        return (a.shape, None)
    b = np.ascontiguousarray(a)
    return (b.shape, b.dtype.str, zlib.crc32(memoryview(b).cast("B")) if b.size else 0)


def _cached(cache, pts, fn):
    """One-slot memo on the identity of a points array. Several compartments share one expensive
    evaluation (a tube's five layers one chart, a lobule group one power diagram, glass and
    background one footprint), and the priority map hands every compartment the same array in
    turn. The content key (_content_key) guards against the array having been changed in place
    in between: a frozen array cannot be, any other is checksummed in full."""
    key = _content_key(pts)
    if cache.get("pts") is pts and cache.get("key") == key:
        return cache["val"]
    val = fn(pts)
    cache.clear()
    cache.update(pts=pts, key=key, val=val)
    return val


def _memo(fn):
    """fn with its own one-slot memo (_cached)."""
    cache = {}
    return lambda pts: _cached(cache, pts, fn)


class _SharedField:
    """A BlockField whose .at is memoised on the points array, so every compartment built on the
    footprint samples it once per batch of points."""

    def __init__(self, bf):
        self.bf = bf
        self.at = _memo(bf.at)

    def on(self, grid):
        return self.bf.on(grid)


def _gauss_taps(sigma):
    """The normalised taps of a sampled Gaussian of `sigma` samples, cut at GAUSS_TAIL sigma, so
    a step of the integer cut radius adds taps below float64 resolution. sigma 0 is the identity
    ([1.0]), and the taps tend to it continuously as sigma -> 0."""
    s = max(float(sigma), 0.0)
    r = int(np.ceil(GAUSS_TAIL * s))
    if r == 0:
        return np.ones(1)
    t = np.arange(-r, r + 1, dtype=np.float64)
    k = np.exp(-0.5 * (t / s) ** 2)
    return k / k.sum()


def _smooth1d(x, sigma, mode):
    """x (n[, c]) smoothed along its first axis by _gauss_taps(sigma), its ends extended as
    scipy.ndimage's 'nearest' (the edge sample repeated) or 'reflect' (mirrored, edge included)
    modes do -- by explicit padding, so a kernel longer than the sequence is extended correctly --
    and convolved by FFT, so a long kernel (10 x 283 um of a tube's outer radius in 1 um steps)
    costs no more than a short one."""
    x = np.asarray(x, np.float64)
    k = _gauss_taps(sigma)
    r = (len(k) - 1) // 2
    if r == 0:
        return x.copy()
    pad = [(r, r)] + [(0, 0)] * (x.ndim - 1)
    xp = np.pad(x, pad, mode={"nearest": "edge", "reflect": "symmetric"}[mode])
    return fftconvolve(xp, k.reshape((-1,) + (1,) * (x.ndim - 1)), mode="valid", axes=0)


def _nearest_operator(n, sigma):
    """The (n, n) matrix of a Gaussian of `sigma` planes over n planes whose edge planes extend
    outwards (scipy's mode 'nearest'): each tap that falls off the block is folded onto the edge
    plane it would have read. Built explicitly, so the tap count costs nothing however wide the
    kernel is next to the block (SUPPORT_SCALE_Z 200 is 50 planes of a 24-plane block)."""
    k = _gauss_taps(sigma)
    r = (len(k) - 1) // 2
    t = np.arange(-r, r + 1)
    W = np.zeros((n, n))
    for i in range(n):
        np.add.at(W[i], np.clip(i + t, 0, n - 1), k)
    return W


def periodic_smooth(field, sigma_zyx_vox):
    """A frozen white-noise block smoothed into a correlated field and z-scored: the v4
    counterpart of scene._smooth_z. Lateral axes wrap (the block IS the period, so a structure
    crossing the edge comes back on the other side, with no seam), z extends its edge plane
    (mode 'nearest': the block is cut from bulk and has no other side). Sigmas are (planes,
    voxels, voxels).

    Laterally the Gaussian is applied in Fourier space, exp(-2 pi^2 sigma^2 k^2): EXACT on the
    period, with no cut-off radius to step as sigma moves, however wide the kernel is next to the
    block. In z it is the explicit plane operator of _nearest_operator, cut at GAUSS_TAIL sigma.
    So the field is continuous in every smoothing length (module docstring); legacy's truncation at
    3 sigma stepped it each time sigma crossed (k + 0.5) / 3."""
    f = np.asarray(field, np.float64)
    if f.ndim != 3:
        raise ValueError(f"periodic_smooth takes one (z, y, x) block, got shape {f.shape}. Smooth "
                         f"a stack of blocks (struct_noise) one block at a time.")
    sz, sy, sx = (max(float(s), 0.0) for s in sigma_zyx_vox)
    nz, ny, nx = f.shape
    if sy > 0.0 or sx > 0.0:
        ky = np.fft.fftfreq(ny)[:, None]
        kx = np.fft.rfftfreq(nx)[None, :]
        H = np.exp(-2.0 * np.pi ** 2 * ((sy * ky) ** 2 + (sx * kx) ** 2))
        f = np.fft.irfft2(np.fft.rfft2(f, axes=(1, 2)) * H, s=(ny, nx), axes=(1, 2))
    if sz > 0.0 and nz > 1:
        f = np.tensordot(_nearest_operator(nz, sz), f, axes=(1, 0))
    return ((f - f.mean()) / (f.std() + 1e-12)).astype(np.float32)


def footprint(tape, TG, block_grid, um_per_vox, z_ratio):
    """The tissue footprint as a signed distance in um, and the support-field level it sits at.

    This is the legacy structure-free support -- support3 smoothed over SUPPORT_SCALE lateral
    voxels and SUPPORT_SCALE_Z axial voxels, thresholded at its (1 - COVER) quantile, so COVER IS
    the realised share of the block -- with two changes. The smoothing wraps laterally (legacy
    reflected, so tissue boundaries stepped at the seam of a periodic block), and SUPPORT_SCALE_Z
    is read as LATERAL voxels and divided by z_ratio into planes (legacy applied it to planes four
    times thicker, so the axial correlation was 4x what its comment says). The distance is the
    level set's first-order one (sdf.level_sdf), continuous in COVER: a COVER step of 0.001 moves
    the boundary by a fraction of a voxel, never by a whole one as a thresholded mask would.
    COVER <= 0 is an empty slide (all glass, thr = +inf), COVER >= 1 a slide with no glass in view
    (thr = -inf)."""
    cover = float(TG.COVER.v)
    shape = tuple(block_grid.shape)
    if cover <= 0.0:
        return BlockField(np.full(shape, FAR_UM, np.float32), block_grid), float("inf")
    if cover >= 1.0:
        return BlockField(np.full(shape, -FAR_UM, np.float32), block_grid), float("-inf")
    w = _tape_array(tape, "support3")
    if tuple(w.shape) != shape:
        raise ValueError(f"tape.support3 is {w.shape} but the block is {shape}. Draw the tape at "
                         f"the period shape: tape.drawTissueDir(shape={shape}, ...).")
    sl = float(TG.SUPPORT_SCALE.v)
    psi = periodic_smooth(w, (float(TG.SUPPORT_SCALE_Z.v) / float(z_ratio), sl, sl))
    thr = float(np.quantile(psi, 1.0 - cover))
    phi = sdf.level_sdf(psi, thr, block_grid.spacing, periodic=(False, True, True))
    return BlockField(phi, block_grid), thr


def prior_director(tape, ARCH, block_grid, um_per_vox, z_ratio):
    """The tissue grain that exists before any structure, as a Q-tensor field (6 components xx,
    yy, zz, xy, xz, yz in (x, y, z), tissue_direction's storage) on the block.

    Five frozen white-noise blocks, smoothed periodically over SCALE_UM laterally and SCALE_Z_UM
    axially (in planes of um_per_vox x z_ratio -- legacy divided by um_per_vox alone, so its axial
    correlation was 4x the declared one), combined into an isotropic random Q (td.noise6) of
    weight NOISE_W. It is a Q, never a director, so interpolation between voxels is nematic: a
    director that turns through 180 degrees between two voxels does not average to zero. No CURV
    (the global bend is a structure-era knob), and it consumes no tape draws -- it reads the five
    blocks the tape already holds, on structure-free tiles too."""
    sxy = float(ARCH.SCALE_UM.v) / float(um_per_vox)
    sz = float(ARCH.SCALE_Z_UM.v) / (float(um_per_vox) * float(z_ratio))
    shape = tuple(block_grid.shape)
    c = []
    for k in DIR_KEYS:
        a = _tape_array(tape, k)
        if tuple(a.shape) != shape:
            raise ValueError(f"tape.{k} is {a.shape} but the block is {shape}. Draw the tape at "
                             f"the period shape: tape.drawTissueDir(shape={shape}, ...).")
        c.append(periodic_smooth(a, (sz, sxy, sxy)))
    q, _ = td.noise6(np.stack(c), max(float(ARCH.NOISE_W.v), 1e-6))
    return BlockField(np.moveaxis(q, 0, -1).astype(np.float32), block_grid)


def _slerp_rows(d, v, s):
    """Each row of d (n, 3) turned a fraction s of the way toward the axis v along the shortest
    arc, taking the near end of the headless d first: legacy blend_axis, one point per row."""
    d = _unit(d)
    v = _unit(v)
    dot = d @ v
    un = np.where(dot[:, None] < 0.0, -d, d)
    g = np.arccos(np.clip(np.abs(dot), 0.0, 1.0))
    sg = np.sin(g)
    ok = sg > 1e-9
    t = s * g
    # slerp: un cos t + (v - un cos g) sin t / sin g, exact at t = g
    a = np.where(ok, np.cos(t) - np.cos(g) * np.sin(t) / np.maximum(sg, 1e-12), 1.0)
    b = np.where(ok, np.sin(t) / np.maximum(sg, 1e-12), 0.0)
    return _unit(un * a[:, None] + v[None, :] * b[:, None])


def director_at(Q, pts, axis=None, similarity=0.0):
    """The local director e1 (n, 3) and its coherence S (n,) in [0, 1] at points (n, 3) um.

    Q is interpolated (never the director itself) and decomposed per point; S = gap / (1 + gap)
    of its two largest eigenvalues, the legacy coherence. With an axis, e1 is slerped toward it by
    `similarity` (BaseStructure.SIMILARITY: 0 the prior grain, 1 the declared axis exactly), and
    the coherence with it, S -> s + (1 - s) S -- a director pinned to one axis is perfectly
    coherent, so FLOW 'axis' (S = 1) and SIMILARITY 1 agree. e1 is headless; it is returned
    sign-aligned to the axis (or to +x without one) so neighbouring points agree on a sign."""
    pts = _as_pts(pts)
    q = Q.at(pts)
    n_vec, gap = td.decompose(q.T)
    e1 = _unit(np.asarray(n_vec, np.float64).T)
    S = np.clip(td.coherence(np.maximum(gap, 0.0)), 0.0, 1.0)
    if axis is None:
        ref = np.array([1.0, 0.0, 0.0])
    else:
        ref = _unit(np.asarray(axis, np.float64))
        s = float(np.clip(similarity, 0.0, 1.0))
        if s >= 1.0:
            e1 = np.broadcast_to(ref, e1.shape).copy()
            S = np.ones_like(S)
        elif s > 0.0:
            e1 = _slerp_rows(e1, ref, s)
            S = s + (1.0 - s) * S
    sgn = np.where(e1 @ ref < 0.0, -1.0, 1.0)
    return (e1 * sgn[:, None]).astype(np.float32), S.astype(np.float32)


def frame_from_e1(e1):
    """A right-handed frame around the cells' long axis e1 (n, 3): e3 is the section normal z made
    orthogonal to e1 -- so e2 = e3 x e1 lies in the section plane wherever e1 does, and a lattice
    in (e2, e3) shows its rows in the section -- with +x as the reference instead where e1 is
    within 8 degrees of z (|e1 . z| > 0.99) and z has nothing left to give."""
    e1 = _unit(np.asarray(e1, np.float64).reshape(-1, 3))
    ref = np.where(np.abs(e1[:, 2:3]) > 0.99, np.array([[1.0, 0.0, 0.0]]),
                   np.array([[0.0, 0.0, 1.0]]))
    e3 = _unit(ref - (ref * e1).sum(1, keepdims=True) * e1)
    e2 = np.cross(e3, e1)
    return e1.astype(np.float32), e2.astype(np.float32), e3.astype(np.float32)


def axis_of(st):
    """A structure's declared direction as a unit vector in POINT order (x, y, z): DIR_DEG turns
    +x toward +y in the section plane, TILT_DEG is the polar angle from z (90 in the plane, 0
    straight through the section). tissue_structures._axis_of returns the same vector in array
    order."""
    t, d = np.deg2rad(float(st.TILT_DEG.v)), np.deg2rad(float(st.DIR_DEG.v))
    return _unit(np.array([np.sin(t) * np.cos(d), np.sin(t) * np.sin(d), np.cos(t)]))


def _frame_const(e1, S):
    """A frame that is the same everywhere."""
    e1 = _unit(np.asarray(e1, np.float64))

    def frame(pts):
        n = len(_as_pts(pts))
        a, b, c = frame_from_e1(np.broadcast_to(e1, (n, 3)))
        return a, b, c, np.full(n, float(S), np.float32)
    return frame


def _normal_of(phi, pts, h=0.1):
    """The outward unit normal of a region at points: its phi's central-difference gradient."""
    pts = _as_pts(pts)
    g = np.zeros_like(pts)
    for a in range(3):
        dp = np.zeros(3)
        dp[a] = h
        g[:, a] = (np.asarray(phi(pts + dp), np.float64) - np.asarray(phi(pts - dp), np.float64))
    return _unit(g / (2.0 * h))


def _director_frame(Q, axis=None, similarity=0.0):
    def frame(pts):
        e1, S = director_at(Q, pts, axis=axis, similarity=similarity)
        return (*frame_from_e1(e1), S)
    return frame


def _rule_frame(rule, phi, director, where):
    """The frame of a compartment whose ORIENT rule is not a tube's: the director it lives in
    ('director'), the same frame with no pull ('random', S = 0), or the boundary normal
    ('normal'). The chart rules belong to tube layers only."""
    if rule == "director":
        return director
    if rule == "random":
        def frame(pts):
            a, b, c, S = director(pts)
            return a, b, c, np.zeros_like(S)
        return frame
    if rule == "normal":
        def frame(pts):
            return (*frame_from_e1(_normal_of(phi, pts)),
                    np.ones(len(_as_pts(pts)), np.float32))
        return frame
    raise ValueError(f"{where}: ORIENT {rule!r} needs a tube chart. Use 'director', 'random' or "
                     f"'normal' here; 'axial' / 'circumferential' / 'radial' are for tube layers "
                     f"(TubeRecipe.Layers).")


def _raw_tangents(t0, normals, step_um, persist_um):
    """The walk t_{n+1} = normalise(t_n + sqrt(step / persist) xi_n), xi a 3D standard normal.
    Row n is the direction of step n; row 0 is t0. PERSIST_UM IS the persistence length:
    <t(s) . t(0)> = exp(-s / PERSIST_UM), measured over 200 walks at 100 um as 0.635 / 0.381 /
    0.133 at s = 50 / 100 / 200 against 0.607 / 0.368 / 0.135. The brief's sqrt(2 step /
    persist) is the coefficient of a 2D walk; with a 3D normal it puts two kicks of that size
    across the tangent and halves the persistence (measured 0.34 at s = 50: 46 um, not 100)."""
    c = float(np.sqrt(float(step_um) / max(float(persist_um), 1e-6)))
    cur = [float(x) for x in _unit(np.asarray(t0, np.float64))]
    out = np.empty((len(normals), 3))
    for n, (a, b, d) in enumerate(np.asarray(normals, np.float64).tolist()):
        out[n] = cur
        v0, v1, v2 = cur[0] + c * a, cur[1] + c * b, cur[2] + c * d
        r = max((v0 * v0 + v1 * v1 + v2 * v2) ** 0.5, 1e-12)
        cur = [v0 / r, v1 / r, v2 / r]
    return out


def _truncate(start, tangents, step_um, max_len_um, z_lim):
    """Vertices from `start` along the step directions until the path leaves |z| <= z_lim or its
    length reaches max_len_um, the last step FRACTIONAL so the end slides continuously when either
    limit moves. Raises if the frozen steps run out first."""
    start = np.asarray(start, np.float64)
    if abs(start[2]) > z_lim:
        raise ValueError(f"the walk starts at z = {start[2]:.2f} um, outside its limit "
                         f"|z| <= {z_lim:.2f}. Draw the start inside the block (tube_start).")
    step = float(step_um)
    pos = np.concatenate([start[None], start[None] + np.cumsum(step * tangents, 0)])
    L = np.arange(len(pos)) * step
    bad = (np.abs(pos[:, 2]) > z_lim) | (L > max_len_um)
    if not bad.any():
        raise ValueError(f"{len(tangents)} steps of {step} um do not reach the walk's limits "
                         f"(length {max_len_um:.0f} um, |z| {z_lim:.0f} um). Raise "
                         f"compartments.WALK_N (the keyed normal blocks grow with it).")
    j = int(np.argmax(bad))
    p0, p1 = pos[j - 1], pos[j]
    f = 1.0
    if L[j] > max_len_um:
        f = min(f, (max_len_um - L[j - 1]) / step)
    if abs(p1[2]) > z_lim:
        zt = np.sign(p1[2]) * z_lim
        f = min(f, (zt - p0[2]) / (p1[2] - p0[2]) if p1[2] != p0[2] else 0.0)
    f = float(np.clip(f, 0.0, 1.0))
    if f * step <= 1e-9:
        return pos[:j].copy()
    return np.concatenate([pos[:j], (p0 + f * (p1 - p0))[None]])


def persistent_walk(start, t0, normals, step_um, persist_um, max_len_um, z_lim=np.inf):
    """One side of a tube centreline: a worm-like chain of persistence PERSIST_UM driven by frozen
    normals (n, 3), from `start` along t0, ended by a fractional step at max_len_um of path or at
    |z| = z_lim. A pure map of its normals: identical normals and step give an identical walk, and
    the k-th normal always bends it at arc length k x step whatever theta does. The tube itself
    smooths both sides jointly (tube_centreline); this is the raw walk."""
    return _truncate(start, _raw_tangents(t0, normals, step_um, persist_um), step_um,
                     max_len_um, z_lim)


def _curvature_radius(tangents, step_um):
    """The radius of the circle tangent to two consecutive steps at their midpoints, per joint."""
    d = np.clip((tangents[1:] * tangents[:-1]).sum(1), -1.0, 1.0)
    half = 0.5 * np.arccos(d)
    return 0.5 * float(step_um) / np.maximum(np.tan(half), 1e-12)


def tube_centreline(start, axis, normals_fwd, normals_back, persist_um, smooth_um, max_len_um,
                    z_lim, step_um=WALK_STEP_UM):
    """The whole centreline: both sides of the walk from `start` (+axis and -axis), their tangent
    sequences joined into one and low-passed over smooth_um BEFORE either side is cut to length,
    so the curve is smooth through its start and does not depend on where it ends. Returns
    (poly (m, 3), s (m,) arc length with s = 0 at the start, the start's vertex index, and the
    smallest curvature radius within max_len_um of the start on either side)."""
    N = len(normals_fwd)
    tf = _raw_tangents(axis, normals_fwd, step_um, persist_um)
    tb = _raw_tangents(-np.asarray(axis, np.float64), normals_back, step_um, persist_um)
    seq = np.concatenate([-tb[::-1], tf])
    if smooth_um > 0.0:
        seq = _unit(_smooth1d(seq, float(smooth_um) / float(step_um), "nearest"))
    n_cap = int(min(N, np.ceil(float(max_len_um) / float(step_um)) + 1))
    rc_min = float(_curvature_radius(seq[N - n_cap:N + n_cap], step_um).min())
    fwd = _truncate(start, seq[N:], step_um, max_len_um, z_lim)
    back = _truncate(start, -seq[:N][::-1], step_um, max_len_um, z_lim)
    poly = np.concatenate([back[::-1], fwd[1:]])
    seg = np.linalg.norm(np.diff(poly, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    i0 = len(back) - 1
    return poly, s - s[i0], i0, rc_min


def _reflect(v, x):
    c = float(v @ v)
    return x if c <= 1e-18 else x - (2.0 / c) * float(v @ x) * v


def rmf(poly, i0=0):
    """Rotation-minimising frames (T, N, B), one per SEGMENT of a polyline (m, 3), by double
    reflection (Wang, Juttler, Zheng and Liu 2008). They fix the zero of the tube angle theta
    without the twist a Frenet frame picks up at every inflection. The frame is anchored on
    segment i0 (the one leaving the tube's start, so theta's zero is structural and does not move
    when theta lengthens the walk): N there is z made orthogonal to T, or x where T is within 8
    degrees of z, and it is transported both ways from there."""
    poly = np.asarray(poly, np.float64)
    T = _unit(np.diff(poly, axis=0))
    X = 0.5 * (poly[1:] + poly[:-1])
    m = len(T)
    N = np.zeros_like(T)
    if m == 0:
        return T, N, N.copy()
    i0 = int(np.clip(i0, 0, m - 1))
    ref = np.array([1.0, 0.0, 0.0]) if abs(T[i0, 2]) > 0.99 else np.array([0.0, 0.0, 1.0])
    N[i0] = _unit(ref - float(ref @ T[i0]) * T[i0])
    for order in (range(i0, m - 1), range(i0, 0, -1)):
        for a in order:
            b = a + 1 if order.step == 1 else a - 1
            v1 = X[b] - X[a]
            rL = _reflect(v1, N[a])
            tL = _reflect(v1, T[a])
            N[b] = _unit(_reflect(T[b] - tL, rL))
    B = np.cross(T, N)
    return T, N, B


def tube_chart(pts, chart, px, py, reach=None):
    """A tube's own coordinates at points (n, 3) um: rho (distance to the centreline), s (arc
    length of the nearest centreline point, 0 at the tube's start), theta (angle about the
    centreline from the RMF normal), the unit axial t, radial e_r and circumferential e_c = t x e_r
    there, the foot point on the centreline (in each point's own periodic image), and `far`.

    Exact projection onto segments: the CHART_K nearest vertices are found with a cKDTree that
    wraps the lateral axes (and holds z open by a box wider than any distance it is asked about),
    then each point is projected onto both segments of each and the closest wins. Points farther
    than the chart's reach (chart['reach'], or `reach` -- np.inf for every point, as the matrix
    bias asks) get rho = reach -- a lower bound, so a phi built on it keeps its sign -- and `far`
    True. rho is continuous everywhere; s and theta jump across the medial axis of a bend, which
    the outer-radius clamp keeps outside the wall. Beyond the outer wall the nearest vertices may
    lie on another pass of the walk than the nearest point does, so rho there is exact to within
    half a step (0.5 um), not to rounding."""
    if abs(float(px) - chart["px"]) > 1e-6 or abs(float(py) - chart["py"]) > 1e-6:
        raise ValueError(f"tube chart built on the period ({chart['px']}, {chart['py']}) asked "
                         f"about ({px}, {py}). Build the tube on the domain it is evaluated in.")
    pts = _as_pts(pts)
    n = len(pts)
    V = chart["poly"]
    m = len(V)
    reach = float(chart["reach"] if reach is None else reach)
    out = dict(rho=np.full(n, reach), s=np.zeros(n), theta=np.zeros(n),
               t=np.tile([1.0, 0.0, 0.0], (n, 1)), e_r=np.tile([0.0, 1.0, 0.0], (n, 1)),
               e_c=np.tile([0.0, 0.0, 1.0], (n, 1)), foot=pts.copy(), far=np.ones(n, bool))
    if n == 0 or m < 2:
        return out
    zlo = min(float(V[:, 2].min()), float(pts[:, 2].min()))
    zhi = max(float(V[:, 2].max()), float(pts[:, 2].max()))
    bound = reach + 2.0 * WALK_STEP_UM
    # z is held open by a box no query can wrap across: past twice the z extent when unbounded
    zbox = ((zhi - zlo) + 2.0 * bound + 1.0 if np.isfinite(bound)
            else 2.0 * (zhi - zlo) + 1.0)

    def fold(p):
        q = _wrap_xy(p, px, py)
        q[:, 2] = p[:, 2] - zlo
        return q

    tree = cKDTree(fold(V), boxsize=[float(px), float(py), zbox])
    k = min(CHART_K, m)
    dist, idx = tree.query(fold(pts), k=k, distance_upper_bound=bound)
    dist, idx = dist.reshape(n, k), idx.reshape(n, k)
    near = np.isfinite(dist[:, 0])
    if not near.any():
        return out
    P = pts[near]
    ix = idx[near]
    segs = np.concatenate([ix - 1, ix], 1)
    valid = np.concatenate([ix < m, ix < m], 1) & (segs >= 0) & (segs <= m - 2)
    segs = np.clip(segs, 0, m - 2)
    a = V[segs]                                   # (p, 2k, 3)
    v = V[segs + 1] - a
    d = sdf.min_image(P[:, None, :] - a, px=px, py=py)
    vv = np.maximum((v * v).sum(-1), 1e-18)
    u = np.clip((d * v).sum(-1) / vv, 0.0, 1.0)
    e = d - u[..., None] * v
    rho = np.sqrt((e * e).sum(-1))
    rho = np.where(valid, rho, np.inf)
    best = np.argmin(rho, 1)
    r = np.arange(len(P))
    sb = segs[r, best]
    ub = u[r, best]
    eb = e[r, best]
    rb = rho[r, best]
    T, N, B = chart["T"][sb], chart["N"][sb], chart["B"][sb]
    er = np.where(rb[:, None] > 1e-9, eb / np.maximum(rb, 1e-12)[:, None], N)
    # on the outside of a bend a point can see a VERTEX (its projection clipped to a segment
    # end), where e_r is not quite normal to that segment; the tangent is made orthogonal to the
    # exact e_r so (t, e_r, e_c) stays an orthonormal frame -- a turn of half a joint's bend at
    # most, ~0.01 rad on a smoothed walk of 1 um steps
    T = _unit(T - (T * er).sum(1, keepdims=True) * er)
    ec = np.cross(T, er)
    hit = np.flatnonzero(near)
    within = rb <= reach
    keep = hit[within]
    out["rho"][keep] = rb[within]
    out["s"][keep] = (chart["s"][sb] + ub * np.sqrt(vv[r, best]))[within]
    out["theta"][keep] = np.arctan2((er * B).sum(1), (er * N).sum(1))[within]
    out["t"][keep], out["e_r"][keep], out["e_c"][keep] = T[within], er[within], ec[within]
    out["foot"][keep] = (P - eb)[within]
    out["far"][keep] = False
    return out


def _harmonics(chart, which, s, theta):
    """sum_k a_k(s) cos k theta + b_k(s) sin k theta of a tube's cross-section table `which` ('lr'
    the log-radius harmonics, 'lq' the log wall-thickness harmonics), the coefficients linear in s
    between the R_GRID_UM grid points (s clipped to the grid). Exact zeros when the table is."""
    s = np.asarray(s, np.float64).reshape(-1)
    tab = chart[which]
    out = np.zeros(len(s))
    if not np.any(tab) or not len(s):
        return out
    th = np.asarray(theta, np.float64).reshape(-1)
    sg = chart["s_grid"]
    f = (np.clip(s, sg[0], sg[-1]) - sg[0]) / (sg[1] - sg[0])
    i0 = np.minimum(np.floor(f).astype(np.int64), len(sg) - 2)
    t = f - i0
    ks = np.asarray(chart["k_" + which])
    # cos k theta, sin k theta by the angle-addition recurrence from the first harmonic in the
    # table (the harmonics are consecutive), instead of a trig call per harmonic
    c1, s1 = np.cos(th), np.sin(th)
    ck, sk = np.cos(ks[0] * th), np.sin(ks[0] * th)
    for q in range(len(ks)):
        if q:
            ck, sk = ck * c1 - sk * s1, sk * c1 + ck * s1
        a = tab[q, 0, i0] * (1.0 - t) + tab[q, 0, i0 + 1] * t
        b = tab[q, 1, i0] * (1.0 - t) + tab[q, 1, i0 + 1] * t
        out += a * ck + b * sk
    return out


def tube_radius(chart, s, theta):
    """The lumen radius r(s, theta) um: R_UM (1 + R_WOBBLE g(s)) (floored at RADIUS_FLOOR x R_UM)
    times exp(the log-radius harmonics), scaled by the tube's clamp."""
    s = np.asarray(s, np.float64)
    r = chart["r_scale"] * np.interp(s, chart["s_grid"], chart["r_fac"])
    return r * np.exp(_harmonics(chart, "lr", s, theta)).reshape(np.shape(r))


def wall_scale(chart, s, theta):
    """q(s, theta) > 0: how much thicker than declared the wall is there (every layer at once)."""
    s = np.asarray(s, np.float64)
    return np.exp(_harmonics(chart, "lq", s, theta)).reshape(np.shape(s))


def tube_depth(chart, s, theta, rho):
    """d = (x - F h(x / q)) / q, x = rho - r(s, theta), q = q(s, theta), um: the depth past the
    (folded) lumen surface every wall layer is a shell of (< 0 in the lumen). F the fold field
    (FOLD_K) clipped softly to lim = min(0.45 D q, 0.9 r); h = 1 inside the lumen and (1 - u /
    D)^2 out to D = chart['fold_um'] in DEPTH u = x / q, so a layer face at a given depth folds by
    the same amount whatever the wall's thickness there (faded in um of radius, the thick side of
    a WALL_CV 0.5 wall kept 0.27 um rms of a 0.87 um fold at the lining's outer face, review
    2026-12-02). |F| < 0.45 D q keeps d monotone in rho; |F| < 0.9 r keeps a small lumen open round
    its axis on every ray (unclipped, R_UM 1.5 closed up to 4% of its angles there). The lumen phi
    built on it is exact in sign; its magnitude stretches with q and the folds' slope."""
    r = np.asarray(tube_radius(chart, s, theta), np.float64)
    x = np.asarray(rho, np.float64) - r
    shp = np.shape(x)
    x = x.reshape(-1)
    q = np.asarray(wall_scale(chart, s, theta), np.float64).reshape(-1)
    F = _harmonics(chart, "lf", s, theta)
    if F.any():
        D = float(chart["fold_um"])
        lim = np.maximum(np.minimum(0.45 * D * q, 0.9 * r.reshape(-1)), 1e-12)
        F = lim * np.tanh(F / lim)
        u = x / q
        h = np.where(u <= 0.0, 1.0, (1.0 - np.clip(u / D, 0.0, 1.0)) ** 2)
        x = x - F * h
    return (x / q).reshape(shp)


def _radius_factor(seed, i, tr):
    """1 + R_WOBBLE g(s) on the fixed arc-length grid, g a unit-variance Gaussian-correlated
    noise over R_CORR_UM drawn as ONE fixed block keyed on the tube: the radius at a given s is
    the same whatever length the walk reaches. Unit variance by the kernel's own sum of squares,
    not by the sample's spread, so it is a fixed map of R_CORR_UM."""
    half = int(round(WALK_N * WALK_STEP_UM / R_GRID_UM))
    s_grid = np.arange(-half, half + 1) * R_GRID_UM
    xi = rng_for(seed, "objects", "tube", int(i), "radius").standard_normal(len(s_grid))
    sig = max(float(tr.R_CORR_UM.v) / R_GRID_UM, 1e-6)
    k = _gauss_taps(sig)
    g = _smooth1d(xi, sig, "reflect") / np.sqrt((k * k).sum())
    return s_grid, np.maximum(1.0 + float(tr.R_WOBBLE.v) * g, RADIUS_FLOOR)


def _shape_tables(seed, i, tr, n_s):
    """The cross-section's harmonic coefficients on the arc-length grid (n_s points): {'lr': (SHAPE_K
    - 1, 2, n_s) log-radius cos / sin coefficients of k = 2..SHAPE_K, 'lq': (WALL_K, 2, n_s) log
    wall thickness of k = 1..WALL_K, and their k}. ONE fixed block of normals keyed (seed,
    'objects', 'tube', i, 'shape'), each row smoothed over R_CORR_UM to unit variance as
    _radius_factor's, then scaled: k = 2 by OVAL, k >= 3 by LUMEN_ROUGH x (1 / k) normalised so
    their summed SD is LUMEN_ROUGH, the wall's by WALL_CV x (1 / k) normalised the same way. So the
    log-radius at a point has SD sqrt(OVAL^2 + LUMEN_ROUGH^2), and its k = 2 amplitude is Rayleigh
    of scale OVAL: an aspect ratio exp(2 A), median 1.42 at OVAL 0.15. Theta only scales frozen
    rows; all zeros at OVAL = LUMEN_ROUGH = WALL_CV = 0, the circular tube. Plus the fold field's
    own table (_fold_table: 'lf', 'k_lf')."""
    kr = np.arange(2, SHAPE_K + 1)
    kq = np.arange(1, WALL_K + 1)
    rows = 2 * (len(kr) + len(kq))
    xi = rng_for(seed, "objects", "tube", int(i), "shape").standard_normal((rows, int(n_s)))
    kf = np.arange(FOLD_K[0], FOLD_K[1] + 1)
    sig = max(float(tr.R_CORR_UM.v) / R_GRID_UM, 1e-6)
    k = _gauss_taps(sig)
    g = (_smooth1d(xi.T, sig, "reflect") / np.sqrt((k * k).sum())).T
    rough = 1.0 / kr[1:]
    rough = rough / np.sqrt((rough ** 2).sum())
    amp_r = np.concatenate([[float(tr.OVAL.v)], float(tr.LUMEN_ROUGH.v) * rough])
    wq = 1.0 / kq
    amp_q = float(tr.WALL_CV.v) * wq / np.sqrt((wq ** 2).sum())
    nr = len(kr)
    lr = g[:2 * nr].reshape(nr, 2, -1) * amp_r[:, None, None]
    lq = g[2 * nr:].reshape(len(kq), 2, -1) * amp_q[:, None, None]
    return dict(lr=lr, lq=lq, k_lr=kr, k_lq=kq, **_fold_table(seed, i, tr, int(n_s), kf))


def _fold_table(seed, i, tr, n_s, kf):
    """The fold field's harmonic coefficients (THE LUMINAL SURFACE FOLDS): one fixed block of
    normals keyed (seed, 'objects', 'tube', i, 'folds') over FOLD_K, smoothed along the walk over
    FOLD_CORR_UM to unit variance, weighted by exp(-ln(k / k*)^2 / (2 FOLD_BAND^2)) with k* = 2 pi
    R_UM / IEL_WAVE_UM (the declared radius: the clamp scales the folds' depth, not their count),
    normalised to unit variance and scaled to IEL_WAVE. Harmonics whose weight is under 1e-9 of
    the largest are dropped (their rows are under a nanometre). IEL_WAVE 0 gives an empty table:
    no folds, bit for bit."""
    amp = float(tr.IEL_WAVE.v)
    if amp <= 0.0:
        return dict(lf=np.zeros((0, 2, n_s)), k_lf=np.zeros(0, np.int64))
    kstar = 2.0 * np.pi * float(tr.R_UM.v) / max(float(tr.IEL_WAVE_UM.v), 1e-6)
    w = np.exp(-np.log(kf / kstar) ** 2 / (2.0 * FOLD_BAND ** 2))
    keep = w > 1e-9 * w.max()
    lo, hi = np.flatnonzero(keep)[[0, -1]]
    xi = rng_for(seed, "objects", "tube", int(i), "folds").standard_normal((2 * len(kf), n_s))
    xi = xi.reshape(len(kf), 2, n_s)[lo:hi + 1].reshape(-1, n_s)
    sig = FOLD_CORR_UM / R_GRID_UM
    k = _gauss_taps(sig)
    g = (_smooth1d(xi.T, sig, "reflect") / np.sqrt((k * k).sum())).T.reshape(-1, 2, n_s)
    w = w[lo:hi + 1]
    w = amp * w / np.sqrt((w * w).sum())
    return dict(lf=g * w[:, None, None], k_lf=kf[lo:hi + 1])


def _section_extremes(tab, a, b, R=1.0, thick=0.0):
    """Over arc lengths [a, b] (the interpolated ends and the grid points strictly between) and
    SHAPE_THETA_N angles: (max of r(s, theta) / r_scale, max q, min q, max |d log r / ds|, max |d
    log r / d theta|, max of R r / r_scale + thick q -- the outer wall's radius, taken jointly: two
    separate maxima overstated it by ~5% and clamped 160 px vessels that much thinner, review
    2026-12-02) -- the clamp's, the radius bound's and the lip report's inputs. Continuous
    in a and b -- a grid point enters the set exactly when an end reaches it, carrying the value
    the end already had, where a max over the grid points within a margin of [a, b] steps each
    time an end crosses one -- and in every amplitude (a max over a fixed set of points)."""
    sg = tab["s_grid"]
    inner = sg[(sg > a) & (sg < b)]
    s = np.concatenate([[float(a)], inner, [float(b)]])
    th = np.linspace(-np.pi, np.pi, SHAPE_THETA_N, endpoint=False)
    S, T = np.meshgrid(s, th, indexing="ij")
    ch = dict(tab, r_scale=1.0)
    r = tube_radius(ch, S.ravel(), T.ravel()).reshape(S.shape)
    q = wall_scale(ch, S.ravel(), T.ravel()).reshape(S.shape)
    lr = np.log(np.maximum(r, 1e-300))
    ds = np.abs(np.diff(lr, axis=0)) / np.maximum(np.diff(s)[:, None], 1e-9) if len(s) > 1 else 0.0
    dth = np.abs(np.diff(np.concatenate([lr, lr[:, :1]], 1), axis=1)) / (2.0 * np.pi / len(th))
    return (float(r.max()), float(q.max()), float(q.min()), float(np.max(ds)),
            float(np.max(dth)), float((float(R) * r + float(thick) * q).max()))


def tube_start(seed, i, domain):
    """Where tube i's centreline starts, keyed on the tube: uniform over the lateral period and
    through the render block's thickness, so every tube crosses the section's slab."""
    u = rng_for(seed, "objects", "tube", int(i), "start").random(3)
    zb = 0.5 * domain.block.shape[0] * domain.block.spacing[0]
    return np.array([(u[0] - 0.5) * domain.px, (u[1] - 0.5) * domain.py, (2.0 * u[2] - 1.0) * zb])


def _tube_frame(chart, rule, Q, where):
    if rule == "director":
        if Q is None:
            raise ValueError(f"{where}: ORIENT 'director' reads the prior director; pass Q "
                             f"(compartments.prior_director) to tube_compartments.")
        return _director_frame(Q)

    def frame(pts):
        c = tube_chart(pts, chart, chart["px"], chart["py"])
        t, er, ec = c["t"], c["e_r"], c["e_c"]
        one = np.ones(len(t), np.float32)
        if rule == "axial":
            f = (t, er, ec, one)
        elif rule == "circumferential":
            f = (ec, t, er, one)
        elif rule in ("radial", "normal"):
            f = (er, ec, t, one)
        elif rule == "random":
            f = (t, er, ec, 0.0 * one)
        else:
            raise ValueError(f"{where}: unknown ORIENT {rule!r}.")
        return tuple(np.asarray(x, np.float32) for x in f)
    return frame


def tube_compartments(seed, i, st, tube_recipe, domain, Q=None):
    """Tube i (the i-th structure of ARCH, a Vasculature) as [lumen, endothelium, iel, media,
    adventitia]: one keyed centreline walk, one chart, and each layer a shell of the depth d =
    (rho - r(s, theta)) / q(s, theta) (tube_depth) at its cumulative depth -- the lumen d < 0, the
    endothelium 0 < d < ENDOTHELIUM_UM, and so on outwards. The lumen is an oval with a rough edge
    that changes along the vessel and the wall is thicker on one side than the other (SHAPE_K:
    OVAL, LUMEN_ROUGH, WALL_CV); none of these surfaces is drawn in the labels -- they say where the
    layers' cells are born, and the cells draw the vessel. A layer of zero thickness is left out
    (a vein with no IEL has none).

    The walk starts at a keyed point in the block (tube_start), runs both ways along
    +-axis_of(st), is low-passed over the outer radius (WALK_SMOOTH_MIN_UM, at least) and ends
    where it leaves |z| <= z_half + the outer radius or after WALK_PERIODS x max(px, py) of path
    per side. THE OUTER RADIUS IS CLAMPED (radii and thicknesses all scaled by one factor, reported
    as chart['clamp']) to CLAMP_FRAC of the walk's tightest curvature radius and of half the
    period, so the chart is one-to-one and no layer folds over itself; at the TubeRecipe defaults
    on a 512 px period it bound in 0 of 40 tubes (1 of 40, to 0.97, at PERSIST_UM 100). It does
    bind on a small period: half of a 160 px tile is 26 um, under the default 28 um outer radius.

    Frames follow each layer recipe's ORIENT on the chart: 'axial' e1 = t, 'circumferential'
    e1 = e_c, 'radial' / 'normal' e1 = e_r, all with S = 1; 'director' reads the prior grain Q,
    'random' gives S = 0. The lumen and the IEL hold no cells (recipe None). Every layer carries
    the shared chart plus its own depth_in / depth_out (um of d), so ring seeding can put a
    candidate on the layer's mid-surface d = (depth_in + depth_out) / 2.

    TUBE phi IS A DEPTH, NOT A DISTANCE, unlike a bundle's: |grad d| = |grad(rho - r) - d grad q| /
    q, which r's slope along the walk (|grad s| = 1 / (1 - kappa rho) grows on the inside of a
    bend), its slope round the vessel (1 / rho d r / d theta) and q all move off 1. It is NOT
    scaled to a distance, because a layer is a shell of d whose mid level must stay at -t / 2 for
    seeding.midsurface; chart['lip'] reports sqrt(1 + (max r' / (1 - r_out / rc_min))^2 + (max d
    log r / d theta)^2) / min q over the walk (a report, not a proof: the theta term takes the
    logarithmic slope), and a reader that needs a real distance normalises phi by its gradient
    (seeding.edge_distance does). Measured on circular tubes within 1 um of the lumen wall of
    near-straight tubes, by 0.01 um differences inside one segment: max 1.00 at R_UM 8, R_WOBBLE
    0.1, R_CORR_UM 40; 1.43 at 20 / 0.3 / 10; 3.35 at 40 / 0.5 / 5. On top of that the 1 um
    polyline makes s jump by rho x (a joint's turn) across each joint's inner bisector, so phi
    steps there by r'(s) rho x that turn -- 0.08 um at 20 / 0.3 / 10, under 5e-4 um at the
    TubeRecipe defaults -- which a difference straddling a joint reads as a slope (max 2.9 and 8.3
    in the last two settings). theta is continuous round the centreline (the RMF frame turns
    smoothly along it), so the harmonics add no seam. The walk's ends are blunt caps
    (WALK_PERIODS)."""
    tr = tube_recipe
    th = dict(endothelium=float(tr.ENDOTHELIUM_UM.v), iel=float(tr.IEL_UM.v),
              media=float(tr.MEDIA_UM.v), adventitia=float(tr.ADVENT_UM.v))
    thick = float(sum(th.values()))
    R = float(tr.R_UM.v)
    s_grid, r_fac = _radius_factor(seed, i, tr)
    tab = dict(_shape_tables(seed, i, tr, len(s_grid)), s_grid=s_grid, r_fac=r_fac)
    # the walk's z limit from a bound on the outer radius (a 4 SD wobble along it, 4 SD of the
    # cross-section's amplitude round it), so the blunt end never shows inside the slab
    sd_r = float(np.hypot(float(tr.OVAL.v), float(tr.LUMEN_ROUGH.v)))
    r_bound = (R * (1.0 + 4.0 * float(tr.R_WOBBLE.v)) * np.exp(4.0 * np.sqrt(2.0) * sd_r)
               + thick * np.exp(4.0 * np.sqrt(2.0) * float(tr.WALL_CV.v)))
    z_lim = float(domain.z_half) + r_bound
    max_len = WALK_PERIODS * max(float(domain.px), float(domain.py))
    nf = rng_for(seed, "objects", "tube", int(i), "walk", 0).standard_normal((WALK_N, 3))
    nb = rng_for(seed, "objects", "tube", int(i), "walk", 1).standard_normal((WALK_N, 3))
    axis = axis_of(st)
    start = tube_start(seed, i, domain)
    smooth = max(WALK_SMOOTH_MIN_UM, R + thick)
    poly, s, i0, rc_min = tube_centreline(start, axis, nf, nb, float(tr.PERSIST_UM.v), smooth,
                                          max_len, z_lim)
    # the clamp: the widest outer radius along the walk against its tightest bend and the period.
    # The widest radius is read off the interpolated r(s, theta) over exactly [s.min, s.max]
    # (_section_extremes): a max over the grid points within a margin of the walk flipped as an end
    # crossed one (the end of a max_len walk sits on a grid point to rounding), and r(0) chattered
    # by 0.013 um per MEDIA_UM step of 0.001 where an ordinary step moves it 0.0004 um
    r_max, q_max, q_min, dlr_s, dlr_th, r_out = _section_extremes(tab, s.min(), s.max(), R,
                                                                    thick)
    limit = CLAMP_FRAC * min(rc_min, 0.5 * min(float(domain.px), float(domain.py)))
    f = float(min(1.0, limit / max(r_out, 1e-12)))
    T, N, B = rmf(poly, i0=i0)
    dr = R * f * r_max * dlr_s
    lip = float(np.sqrt(1.0 + (dr / max(1.0 - r_out * f / max(rc_min, 1e-12), 1e-6)) ** 2
                        + dlr_th ** 2) / max(q_min, 1e-6))
    # the chart reaches past the outer wall by the widest layer's half spawning band (+2 um): cut
    # at the fixed CHART_PAD_UM, an adventitia of BORDER_UM 30 stopped spawning 4 um out, a 0.22
    # membership step where its 15 um band should have run on (review 2026-11-30)
    half_band = max([0.5 * float(np.hypot(float(r.BORDER_UM.v), 1.5))
                     for r in tr.Layers.values() if r is not None] or [0.0])
    pad = max(CHART_PAD_UM, half_band + 2.0)
    chart = dict(kind="tube", key=("tube", int(i)), poly=poly, s=s, i0=i0, T=T, N=N, B=B,
                 s_grid=s_grid, r_fac=r_fac, lr=tab["lr"], lq=tab["lq"], k_lr=tab["k_lr"],
                 k_lq=tab["k_lq"], lf=tab["lf"], k_lf=tab["k_lf"],
                 fold_um=2.0 * (th["endothelium"] + th["iel"]) * f,
                 r_scale=R * f, clamp=f, rc_min=rc_min,
                 r_out=r_out * f, wall_um=thick * f, lip=lip, reach=r_out * f + pad,
                 cell_pad=max(CHART_CELL_PAD_UM, pad + 12.0),
                 px=float(domain.px), py=float(domain.py), start=start, axis=axis,
                 smooth_um=smooth, cache={})

    def d_of(pts):
        def ev(p):
            c = tube_chart(p, chart, chart["px"], chart["py"])
            return tube_depth(chart, c["s"], c["theta"], c["rho"]).astype(np.float32)
        return _cached(chart["cache"], pts, ev)

    def layer_phi(a, b):
        return lambda pts: sdf.shell(d_of(pts), a, b).astype(np.float32)

    comps = [Compartment(cid=-1, kind="lumen", key=("tube", int(i), "lumen"),
                         phi=lambda pts: d_of(pts).copy(),
                         frame=_tube_frame(chart, "axial", Q, "lumen"), recipe=None,
                         thickness_um=None, chart=dict(chart, layer="lumen", depth_in=-np.inf,
                                                       depth_out=0.0))]
    depth = 0.0
    for name in TUBE_LAYERS:
        t = th[name] * f
        if th[name] <= 0.0:
            depth += t
            continue
        rec = None if name in CELL_FREE else tr.Layers.get(name)
        if rec is None and name not in CELL_FREE:
            raise KeyError(f"TubeRecipe.Layers has no '{name}' recipe. Give it one, e.g. "
                           f"Layers['{name}'] = Recipe(ORIENT='axial', PACK=0.85).")
        rule = "axial" if rec is None else rec.ORIENT
        comps.append(Compartment(
            cid=-1, kind=name, key=("tube", int(i), name), phi=layer_phi(depth, depth + t),
            frame=_tube_frame(chart, rule, Q, f"tube {i} {name}"), recipe=rec, thickness_um=t,
            chart=dict(chart, layer=name, depth_in=depth, depth_out=depth + t),
            depth=(None if rec is None else _side_of(d_of, depth)),
            spawn_phi=_side_of(d_of, depth + t)))
        depth += t
    return comps


def _side_of(d_of, mid):
    """The tube's depth coordinate offset to a depth: d - mid (tube_depth), um (< 0 on the lumen
    side of it), at every point of the domain, not only the layer's own band: a cellular layer's
    `depth` (mid its inner face), the coordinate its ring cells stack along, and a nested layer's
    spawn_phi (mid its outer face)."""
    return lambda pts: (np.asarray(d_of(pts), np.float64) - float(mid)).astype(np.float32)


def ellipsoid_metric(axis, aspect):
    """The volume-preserving metric of a body ASPECT times longer along `axis` than across it
    (pressure_pack.metric_axes, scene._stretch): x^T A x = (x . a / r_a)^2 + |x_perp|^2 / r_b^2
    with r_a = ASPECT^(2/3), r_b = ASPECT^(-1/3), det A = 1 -- so a unit ball of it has the volume
    of a unit sphere at any aspect, and aspect cannot leak into size."""
    a = _unit(np.asarray(axis, np.float64))
    ra, rb = float(aspect) ** (2.0 / 3.0), float(aspect) ** (-1.0 / 3.0)
    return np.eye(3) / rb ** 2 + (1.0 / ra ** 2 - 1.0 / rb ** 2) * np.outer(a, a)


# THE SLAB A STRUCTURE IS DEFINED IN, um from the focal plane: a bundle's centres are drawn
# through it and its FRAC is measured in it. A constant, so a bundle does not move when the solve
# slab does (the solve slab grows with the biggest cell, a theta); deep enough that a section's
# cells live inside the structures their compartments describe -- a 1.5e4 um^3 myocyte standing on
# end reaches 54 um from the focal plane. 2026-11-30: measured over the solve slab, 15% of a
# section's compartment map moved between a 1.5 and a 3 cell-length slab; measured over the block
# +- SIZE_UM (8 um by default), the heart's myocardial bundle was a 25 um layer that held no
# fascicle and dealt its few myocytes 1.8x their volume
STRUCT_HALF_UM = 64.0


def structure_grid(domain, z_half_um):
    """The grid a structure's volume target is measured on, WHATEVER THE SOLVE SLAB: the block's
    plane spacing in z over |z| <= z_half_um (an even plane count, so its planes are the block's
    own), 4 block voxels (1.3 um) laterally. The solve slab grows with the biggest cell -- a theta
    -- and a bundle measured over it got fatter at the section as the cells grew, and jumped when
    the slab gained a plane (2026-11-30: 15% of the section's compartment map moved between a
    1.5 and a 3 cell-length slab on a flexible world)."""
    bg = domain.block
    sz = float(bg.spacing[0])
    nz = 2 * max(int(np.ceil(float(z_half_um) / sz)), 1)
    return dropin.coarse_grid(tuple(bg.shape), tuple(bg.spacing), (nz - 0.5) * sz, step=4)


def bundle_centres(seed, i, st, k, domain):
    """The first k centres of bundle structure i, each keyed (seed, 'objects', 'bundle', i, c):
    uniform over the lateral period and through the structure slab |z| <= STRUCT_HALF_UM. A theta
    change that adds or removes an instance never moves the others."""
    zb = STRUCT_HALF_UM
    out = np.zeros((int(k), 3))
    for c in range(int(k)):
        u = rng_for(seed, "objects", "bundle", int(i), int(c)).random(3)
        out[c] = [(u[0] - 0.5) * domain.px, (u[1] - 0.5) * domain.py, (2.0 * u[2] - 1.0) * zb]
    return out


class _MetricImage:
    """The periodic image of a displacement that is NEAREST UNDER A METRIC A, not in Euclidean
    distance: argmin over lateral lattice shifts (n_x px, n_y py, 0) of d^T A d.

    The Euclidean minimum image is the wrong one whenever A couples x to y or to z (an axis that
    is oblique in the section, or tilted out of it, with ASPECT > 1): the cost then jumped on the
    lines x = c_x +- px / 2 and y = c_y +- py / 2 of every centre -- measured, a bundle's phi
    jumped by 14.7 um across one at ASPECT 4, DIR 45, and lobule power cells met with no septum
    between them. The minimum over images is continuous (a min of continuous functions) and keeps
    each image's |grad| bound.

    Exact, by a closest-vector solve in a Lagrange-reduced basis (b1, b2) of the lateral lattice
    under A: from the continuous minimiser m* (z coupling included), the optimal m2 is floor(m2*)
    or floor(m2*) + 1 -- in a reduced basis (G11 <= G22, |G12| <= G11 / 2) the optimum lies within
    sqrt(1/4 + 1/3) < 1 of m2* -- and for each the optimal m1 is the rounded conditional minimiser,
    so two candidates per displacement suffice. Checked against a brute force over 31 x 31 images
    on 400 random metrics (ASPECT 1-8, any axis, non-square periods 20-200 um): agrees to 3e-15.
    A diagonal A (an axis along x, y or z, or ASPECT 1) separates per axis, where the Euclidean
    minimum image IS the metric one, and takes that path."""

    def __init__(self, A, px, py):
        self.A = np.asarray(A, np.float64)
        self.px, self.py = float(px), float(py)
        dg = np.abs(np.diag(self.A))
        self.trivial = bool(np.abs(self.A - np.diag(np.diag(self.A))).max()
                            <= 1e-12 * max(float(dg.max()), 1e-30))
        E = np.array([[self.px, 0.0], [0.0, self.py], [0.0, 0.0]])
        G0 = E.T @ self.A @ E
        U = np.eye(2)
        for _ in range(64):
            G = U.T @ G0 @ U
            if G[0, 0] > G[1, 1]:
                U = U[:, ::-1].copy()
                continue
            mu = np.round(G[0, 1] / G[0, 0])
            if mu == 0.0:
                break
            U[:, 1] -= mu * U[:, 0]
        G = U.T @ G0 @ U
        self.B = E @ U
        self.Ms = -np.linalg.solve(G, self.B.T @ self.A)
        self.g = float(G[0, 1] / G[0, 0])

    def cost(self, d):
        return ((d @ self.A) * d).sum(-1)

    def __call__(self, d):
        """(the nearest image (..., 3) of each displacement (..., 3), its cost d^T A d (...))."""
        d0 = sdf.min_image(np.asarray(d, np.float64), px=self.px, py=self.py)
        if self.trivial:
            return d0, self.cost(d0)
        ms = d0 @ self.Ms.T
        f2 = np.floor(ms[..., 1])
        best = bc = None
        for m2 in (f2, f2 + 1.0):
            m1 = np.round(ms[..., 0] - self.g * (m2 - ms[..., 1]))
            dc = d0 + m1[..., None] * self.B[:, 0] + m2[..., None] * self.B[:, 1]
            c = self.cost(dc)
            if best is None:
                best, bc = dc, c
            else:
                pick = c < bc
                best = np.where(pick[..., None], dc, best)
                bc = np.where(pick, c, bc)
        return best, bc


def _metric_min_distance(pts, centres, img):
    """min over centres of the metric distance sqrt(d^T A d), each d the centre's metric-nearest
    periodic image (img: a _MetricImage of A), um."""
    pts = _as_pts(pts)
    best = np.full(len(pts), np.inf)
    # in chunks of points: the image search holds ~6 (n, 3) float64 temporaries per centre, 0.5 GB
    # over a 512 px structure grid at once
    for a in range(0, len(pts), CHUNK):
        p, b = pts[a:a + CHUNK], best[a:a + CHUNK]
        for c in centres:
            np.minimum(b, np.sqrt(np.maximum(img(p - c)[1], 0.0)), out=b)
    return best


def _grad_bound(v, spacing, periodic=(False, True, True)):
    """An upper bound on |grad| of the trilinear interpolant of a block field (1 / um): each
    partial derivative is a convex combination of forward differences along its axis."""
    g2 = 0.0
    for ax, (s, per) in enumerate(zip(spacing, periodic)):
        if v.shape[ax] < 2:
            continue
        dd = (np.roll(v, -1, ax) - v) if per else np.diff(v, axis=ax)
        g2 += (float(np.abs(dd).max()) / float(s)) ** 2
    return float(np.sqrt(g2))


def _bisect_radius(Dc, fc, scale, target, dv, h, iters=60):
    """The radius R at which max(scale (D - R), footprint) holds `target` um^3 of partial volume:
    monotone in R, solved by bisection to 1e-6 relative (or the closest the footprint allows)."""
    def vol(R):
        return sdf.smooth_volume(np.maximum(scale * (Dc - R), fc), dv, h)
    lo = float(Dc.min()) - 2.0 * h / max(scale, 1e-12)
    hi = float(Dc.max()) + 2.0 * h / max(scale, 1e-12)
    if target <= 0.0:
        return lo
    if vol(hi) <= target:
        return hi
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        v = vol(mid)
        if abs(v - target) <= 1e-6 * target:
            return mid
        if v < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def bundle_compartments(seed, i, st, recipe, foot, Q, domain, noise=None):
    """Bundle structure i (an Ordered) as one compartment: the union of k keyed ellipsoids of
    ASPECT along axis_of(st), roughened by its own frozen noise, holding EXACTLY FRAC of the
    footprint's partial volume within the structure slab |z| <= STRUCT_HALF_UM (structure_grid),
    whatever depth the solve slab has.

    k = clip(round(FRAC |F| / V_inst), 1, N_MAX) with V_inst = (4/3) pi SIZE_UM^3, all in um^3 --
    legacy seed_counts divided a voxel COUNT of the block (each voxel Z_RATIO lateral voxels deep)
    by a cube of lateral voxels, so its counts were 4x too low. The distance is
    phi = g (min_c sqrt(d_c^T A d_c) + 0.55 ROUGH rad xi - R): A the det-1 metric
    (ellipsoid_metric), d_c the displacement from centre c to its periodic image NEAREST UNDER A
    (_MetricImage, not the Euclidean minimum image, which put straight seams through an oblique
    bundle), rad the instance's equivalent radius (FRAC |F| / k), xi the periodically
    smoothed struct_noise[i] over
    BUMP_SCALE_UM (clipped at +-2.5 SD, as legacy), and g = r_b / (1 + r_b 0.55 ROUGH rad
    max|grad xi|) the factor that keeps |grad phi| <= 1 -- so phi never claims a point is deeper
    than it is, which the birth fades rely on. R is solved by bisection on sdf.smooth_volume of
    (bundle AND footprint): continuous in every theta that moves it. `noise` is the raw frozen
    block tape.struct_noise[i] (None: no roughening).

    Frame: FLOW 'axis' -> the declared axis everywhere (S = 1); 'field' -> the prior director
    slerped toward the axis by SIMILARITY (director_at). The recipe's ORIENT may also be 'axial'
    (the declared axis), 'normal' (the bundle surface's normal) or 'random' (S = 0). FRAC 0 is
    no bundle at all: []."""
    frac = float(st.FRAC.v)
    if frac <= 0.0:
        return []
    # FRAC is a share of the footprint in the structure slab, where the centres are drawn --
    # never of the solve slab (STRUCT_HALF_UM)
    zb = STRUCT_HALF_UM
    gc = structure_grid(domain, zb)
    P = grid_points(gc)
    dv, h = gc.dv, float(min(gc.spacing))
    fc = foot.at(P)
    F = sdf.smooth_volume(fc, dv, h)
    target = frac * F
    v_inst = 4.0 / 3.0 * np.pi * float(st.SIZE_UM.v) ** 3
    k = int(np.clip(round(target / max(v_inst, 1e-12)), 1, int(round(float(st.N_MAX.v)))))
    centres = bundle_centres(seed, i, st, k, domain)
    axis, asp = axis_of(st), float(st.ASPECT.v)
    rad = (max(target, 0.0) / k * 3.0 / (4.0 * np.pi)) ** (1.0 / 3.0)
    amp = float(st.ROUGH.v) * 0.55 * rad
    xi, gmax = None, 0.0
    if amp > 0.0 and noise is not None:
        bg = domain.block
        upv, zr = float(bg.spacing[2]), float(bg.spacing[0]) / float(bg.spacing[2])
        sb = max(float(st.BUMP_SCALE_UM.v), 1e-6) / upv
        xv = np.clip(periodic_smooth(noise, (sb / zr, sb, sb)), -2.5, 2.5)
        xi = BlockField(xv, bg)
        gmax = _grad_bound(xi.v, bg.spacing)
    rb = asp ** (-1.0 / 3.0)
    scale = rb / (1.0 + rb * amp * gmax)
    px, py = float(domain.px), float(domain.py)
    img = _MetricImage(ellipsoid_metric(axis, asp), px, py)

    def D_raw(pts):
        d = _metric_min_distance(pts, centres, img)
        if xi is not None:
            d = d + amp * xi.at(_as_pts(pts))
        return d

    # memoised: the bundle's own phi, a lobule host built on it and its frame read one evaluation
    D = _memo(D_raw)
    R = _bisect_radius(D_raw(P), fc, scale, target, dv, h)
    del P, fc

    def phi(pts):
        return (scale * (D(pts) - R)).astype(np.float32)

    flow = getattr(st, "FLOW", "field")
    if flow == "axis":
        director = _frame_const(axis, 1.0)
    elif flow == "field":
        director = _director_frame(Q, axis=axis, similarity=float(st.SIMILARITY.v))
    else:
        raise ValueError(f"bundle {i}: FLOW {flow!r}; use 'axis' or 'field'.")
    rule = recipe.ORIENT
    frame = (_frame_const(axis, 1.0) if rule == "axial"
             else _rule_frame(rule, phi, director, f"bundle {i}"))
    chart = dict(kind="bundle", key=("bundle", int(i)), centres=centres, k=k, axis=axis,
                 aspect=asp, metric=ellipsoid_metric(axis, asp), R=float(R), rad=float(rad),
                 scale=float(scale), target_um3=float(target), footprint_um3=float(F),
                 measure_z_half_um=float(zb),
                 frame_of=director)
    return [Compartment(cid=-1, kind="bundle", key=("bundle", int(i)), phi=phi, frame=frame,
                        recipe=recipe, thickness_um=None, chart=chart)]


def _half_grid(g):
    """The lobule grid: the coarse grid at twice its step on every axis (lateral counts stay
    integer, so it still tiles the period exactly)."""
    Nz, Ny, Nx = g.shape
    if Ny % 2 or Nx % 2:
        raise ValueError(f"coarse grid {g.shape} has an odd lateral count; the lobule grid halves "
                         f"it. Use a period that is a multiple of 32 px.")
    nz = max(int(np.ceil(Nz / 2.0)), 1)
    sp = (2.0 * g.spacing[0], 2.0 * g.spacing[1], 2.0 * g.spacing[2])
    return dropin.Grid(shape=(nz, Ny // 2, Nx // 2), spacing=sp,
                       origin=(-(nz - 1) / 2.0 * sp[0], g.origin[1] + 0.5 * g.spacing[1],
                               g.origin[2] + 0.5 * g.spacing[2]),
                       period=g.period)


def lobule_pool(seed, domain):
    """The lobule seed candidates: ONE per bin of LOB_BIN_UM (laterally the period's own 32 px
    bins, in z bins counted from z = 0 out to z_half), each bin its own generator
    rng_for(seed, 'geometry_v4', 'lobule', bx, by, bz) drawing position, rank u and size normal in
    that order. Theta never touches it; a deeper slab only adds bins."""
    nbx = max(int(round(domain.px / LOB_BIN_UM)), 1)
    nby = max(int(round(domain.py / LOB_BIN_UM)), 1)
    wx, wy = domain.px / nbx, domain.py / nby
    nzb = int(np.ceil(float(domain.z_half) / LOB_BIN_UM))
    xyz, u, zv, keys = [], [], [], []
    for bz in range(-nzb, nzb):
        for by in range(nby):
            for bx in range(nbx):
                r = rng_for(seed, "geometry_v4", "lobule", bx, by, bz)
                p = r.random(3)
                xyz.append([-0.5 * domain.px + (bx + p[0]) * wx,
                            -0.5 * domain.py + (by + p[1]) * wy, (bz + p[2]) * LOB_BIN_UM])
                u.append(r.random())
                zv.append(r.standard_normal())
                keys.append(("lobule", bx, by, bz))
    return dict(xyz=np.array(xyz, np.float64).reshape(-1, 3), u=np.array(u), z=np.array(zv),
                keys=keys, v_bin=wx * wy * LOB_BIN_UM)


class _PowerCells:
    """The solved power diagram of the lobule seeds under one metric A, WITH the host as a matrix
    phase of margin 0, evaluated anywhere. Lobule j holds {m_j < 0 and m_j < m_k for every k},
    m_j = c_j - w_j and c_j = d_j^T A d_j with d_j the seed's metric-nearest periodic image
    (_MetricImage): its metric ball c_j < w_j cut by its power planes. One metric for every
    lobule, so every interface IS a plane.

    Per point it returns (a dict of arrays): `owner`, the lobule of smallest margin, matrix or
    not; `ball` (n, L), the conservative distance to each ball, r_b (sqrt(c_j) - sqrt(w_j)) with
    r_b = lambda_max(A)^(-1/2) so |grad| <= 1; `plane` (n, L), the distance to the owner-vs-j
    plane and `near`, its row minimum (the owner's depth in its cell), both measured in the
    metric's own coordinates y = A^(1/2) x and scaled by r_b -- in y every piece is a sphere or a
    plane, so the radical plane of a ball and a newborn's (w -> 0) seed never lies closer to a
    point than that ball does, and a newborn cannot move a lobule's phi as it appears; `sept`, the
    signed distance to the septum, min over j of max(|plane_E| - SEPTUM_UM / 2, ball_o, ball_j)
    with plane_E the EXACT Euclidean plane distance |m_o - m_j| / |2 A (d_o - d_j)| (so a septum
    is exactly SEPTUM_UM thick) and the two balls restricting it to the lens where both lobules
    really reach the plane -- a plane between lobules whose balls do not meet is matrix, not a
    septum, and a newborn's septum grows from nothing with its ball; `normal`, the unit normal of
    the plane that septum term belongs to."""

    def __init__(self, seeds, w, A, px, py, half):
        self.s, self.w = np.asarray(seeds, np.float64), np.asarray(w, np.float64)
        self.A = np.asarray(A, np.float64)
        self.img = _MetricImage(self.A, px, py)
        self.rb = float(1.0 / np.sqrt(np.linalg.eigvalsh(self.A).max()))
        self.sw = np.sqrt(np.maximum(self.w, 0.0))
        self.half = float(half)
        self.cache = {}

    def _eval(self, pts):
        pts = _as_pts(pts)
        n, L = len(pts), len(self.s)
        out = dict(owner=np.zeros(n, np.int64), ball=np.empty((n, L), np.float32),
                   plane=np.full((n, L), FAR_UM, np.float32), near=np.full(n, FAR_UM, np.float32),
                   sept=np.full(n, FAR_UM, np.float32), normal=np.zeros((n, 3), np.float32))
        step = max(256, (1 << 19) // max(L, 1))
        for a in range(0, n, step):
            p = pts[a:a + step]
            r = np.arange(len(p))
            d, c = self.img(p[:, None, :] - self.s[None])          # (m, L, 3), (m, L)
            ad = d @ self.A
            mar = c - self.w[None]
            o = np.argmin(mar, 1)
            ball = self.rb * (np.sqrt(np.maximum(c, 0.0)) - self.sw[None])
            dd = d[r, o][:, None, :] - d                            # d_o - d_j
            g = ad[r, o][:, None, :] - ad                           # A (d_o - d_j)
            gap = np.abs(mar - mar[r, o][:, None])
            pe = gap / np.maximum(2.0 * np.sqrt((g * g).sum(-1)), 1e-12)
            pm = self.rb * gap / np.maximum(2.0 * np.sqrt(np.maximum((g * dd).sum(-1), 0.0)),
                                            1e-12)
            pe[r, o] = np.inf
            pm[r, o] = np.inf
            term = np.maximum(np.maximum(pe - self.half, ball), ball[r, o][:, None])
            term[r, o] = np.inf
            k = np.argmin(term, 1)
            sl = slice(a, a + len(p))
            out["owner"][sl] = o
            out["ball"][sl] = ball
            out["plane"][sl] = np.minimum(pm, FAR_UM)
            out["near"][sl] = np.minimum(pm.min(1), FAR_UM)
            out["sept"][sl] = np.minimum(term[r, k], FAR_UM)
            out["normal"][sl] = _unit(g[r, k])
        return out

    def at(self, pts):
        return _cached(self.cache, pts, self._eval)


def _lobule_solve(cand, born, host_flat, grid, A, target, px, py):
    """Weights of the power diagram that gives each born seed its target volume over the host
    voxels of the lobule grid, the rest of the host left to a matrix phase of margin 0 (the
    host's own compartment): geometry.partition.solve_weights with every lobule a candidate on
    every host voxel (the LOB_K nearest by margin when there are more). Costs are taken to each
    seed's metric-nearest image, like the evaluation (_PowerCells), so the solved cells and the
    evaluated ones are the same cells."""
    s = cand["xyz"][born]
    L = len(s)
    nvox = int(np.prod(grid.shape))
    img = _MetricImage(A, px, py)
    w_g = (np.asarray(target, np.float64) / (4.0 / 3.0 * np.pi)) ** (2.0 / 3.0)
    P = grid_points(grid, host_flat)
    top = TopK(nvox, min(L, LOB_K))
    for j in range(L):
        c = img(P - s[j])[1]
        top.offer(j, host_flat, c, c - w_g[j])
    c0, nb = top.arrays(dtype=np.float64)
    # every lobule starts as its free ball (volume = target: det A = 1), and owning its own seed:
    # w0_j <= half its cost at the nearest other seed
    w0 = w_g.copy()
    if L > 1:
        for j in range(L):
            c = img(s - s[j])[1]
            c[j] = np.inf
            w0[j] = min(w0[j], 0.5 * float(c.min()))
    return solve_weights(c0, nb, target, grid.shape, grid.spacing,
                         lambda w: 2.0 * np.pi * np.sqrt(np.maximum(w, 1e-9)), w0=w0,
                         periodic=(False, True, True), resolve_voxels=LOB_RESOLVE_VOXELS)


def lobule_compartments(seed, lob_recipe, host_phi, host_frame, domain, metric=None):
    """Lobules (fascicles) of a host region: [one interior per born lobule ..., septum].

    Seeds come from the keyed lobule_pool at density 1 / V_lobule, V_lobule = (pi / 6)
    LOBULE_UM^3, each born softly: beta = smoothstep((1 - u / q) / BIRTH_DELTA), q = V_bin /
    V_lobule, times a fade over LOB_EDGE_UM at the host boundary and at the slab's open z faces --
    so a lobule appears small and grows as LOBULE_UM shrinks, it never pops in. Each gets the
    volume V0 = beta V_lobule exp(sigma z - sigma^2 / 2) (sigma from LOBULE_CV), SCALED DOWN ONLY:
    kappa = min(1, LOB_PACK |host| / sum V0), so births that over-fill the host share it exactly
    (PACK 1) and births that fall short keep their own volumes and leave the rest to the host's
    own compartment (the bundle or the background, below the lobules in priority). The power
    diagram of cost (x - s)^T A (x - s) -- A the host's det-1 metric (a bundle's, so fascicles run
    along it) or I -- with the host as a matrix phase of margin 0 is solved for those volumes on a
    grid twice as coarse as the solve grid (geometry.partition.solve_weights). A lobule is then
    its metric ball cut by its power planes (_PowerCells), and a newborn (beta -> 0) claims ~0
    volume and ~0 septum: the first birth no longer hands it the whole host, kind, recipe and
    context with it. With one metric every interface is a plane, so the septum is EXACT: the band
    within SEPTUM_UM / 2 of an interface plane, where both lobules reach it, inside the host.
    Interiors inherit the host's frame; a septum with ORIENT 'normal' points along its
    interface's normal. Septa between lobules only -- neither the host's outer surface nor a
    lobule's face on the host remainder gets one. LobuleRecipe.Septum None makes the septum
    cell-free (recipe None). Returns [] when no lobule is born in the host, and the lobules with
    no septum when one is. chart['solve'] on every lobule compartment holds the solve report:
    vol / target per lobule, v0 (the born volumes), kappa and host_um3."""
    A = np.eye(3) if metric is None else np.asarray(metric, np.float64)
    px, py = float(domain.px), float(domain.py)
    hcache = {}

    def hphi(pts):
        return _cached(hcache, pts, lambda p: np.asarray(host_phi(p), np.float32))

    grid = _half_grid(domain.coarse)
    Pg = grid_points(grid)
    host_flat = np.flatnonzero(np.asarray(host_phi(Pg)) < 0.0)
    del Pg
    if not len(host_flat):
        return []
    cand = lobule_pool(seed, domain)
    v_lob = np.pi / 6.0 * float(lob_recipe.LOBULE_UM.v) ** 3
    q = cand["v_bin"] / v_lob
    if q >= 1.0:
        raise ValueError(f"LOBULE_UM {lob_recipe.LOBULE_UM.v} um makes a lobule smaller than one "
                         f"pool bin ({LOB_BIN_UM} um): every candidate would be born. Raise "
                         f"LOBULE_UM or lower compartments.LOB_BIN_UM.")
    zc = cand["xyz"][:, 2]
    beta = (_smoothstep((1.0 - cand["u"] / q) / BIRTH_DELTA)
            * _smoothstep(-np.asarray(host_phi(cand["xyz"]), np.float64) / LOB_EDGE_UM)
            * _smoothstep((float(domain.z_half) - np.abs(zc)) / LOB_EDGE_UM))
    born = np.flatnonzero(beta > 0.0)
    if not len(born):
        return []
    cv = float(lob_recipe.LOBULE_CV.v)
    sig = float(np.sqrt(np.log1p(cv * cv)))
    V0 = beta[born] * v_lob * np.exp(sig * np.clip(cand["z"][born], -3.0, 3.0) - 0.5 * sig * sig)
    keys = [cand["keys"][j] for j in born]
    host_um3 = len(host_flat) * grid.dv
    kappa = min(1.0, LOB_PACK * host_um3 / max(float(V0.sum()), 1e-30))
    target = kappa * V0
    res = _lobule_solve(cand, born, host_flat, grid, A, target, px, py)
    half = 0.5 * float(lob_recipe.SEPTUM_UM.v)
    cells = _PowerCells(cand["xyz"][born], res["w"], A, px, py, half)
    solve = dict(n=len(born), converged=bool(res["converged"]), steps=int(res["steps"]),
                 vol=res["vol"], target=target, v0=V0, kappa=kappa, host_um3=host_um3,
                 grid=tuple(grid.shape), dv=grid.dv, beta=beta[born])

    def interior_phi(j):
        def phi(pts):
            e = cells.at(pts)
            cell = np.where(e["owner"] == j, -e["near"], e["plane"][:, j])
            return np.maximum(hphi(pts), np.maximum(e["ball"][:, j], cell)).astype(np.float32)
        return phi

    def septum_phi(pts):
        return np.maximum(hphi(pts), cells.at(pts)["sept"]).astype(np.float32)

    comps = []
    for j, key in enumerate(keys):
        comps.append(Compartment(
            cid=-1, kind="lobule", key=key, phi=interior_phi(j), frame=host_frame,
            recipe=lob_recipe.Interior, thickness_um=None,
            chart=dict(kind="lobule", seed=cand["xyz"][born[j]], weight=float(res["w"][j]),
                       metric=A, solve=solve)))
    if len(born) < 2:
        return comps
    srec = lob_recipe.Septum
    if srec is not None and srec.ORIENT == "normal":
        def sframe(pts):
            nrm = cells.at(_as_pts(pts))["normal"]
            return (*frame_from_e1(nrm), np.ones(len(nrm), np.float32))
    else:
        sframe = host_frame
    comps.append(Compartment(cid=-1, kind="septum", key=("septum",), phi=septum_phi, frame=sframe,
                             recipe=srec, thickness_um=2.0 * half,
                             chart=dict(kind="septum", seeds=cells.s, weights=cells.w, metric=A,
                                        solve=solve)))
    return comps


def glass_compartment(foot):
    """Everything outside the tissue footprint: the slide. No cells, no frame to speak of."""
    def phi(pts):
        return -foot.at(_as_pts(pts))
    return Compartment(cid=-1, kind="glass", key=("glass",), phi=phi,
                       frame=_frame_const([1.0, 0.0, 0.0], 0.0), recipe=None, thickness_um=None)


def background_compartment(foot, Q, recipe):
    """The tissue footprint itself; the priority map makes it the footprint MINUS every
    compartment above it, which is what the brief's background is. Its cells follow the prior
    director (ORIENT 'director', the coherence of the prior grain as S), or nothing ('random'),
    or the tissue edge ('normal')."""
    def phi(pts):
        return foot.at(_as_pts(pts))
    return Compartment(cid=-1, kind="background", key=("background",), phi=phi,
                       frame=_rule_frame(recipe.ORIENT, phi, _director_frame(Q), "background"),
                       recipe=recipe, thickness_um=None)


def order_compartments(comps):
    """Sort into KIND_ORDER (DECLARATION ORDER IS PRIORITY), keeping the given order within a kind
    (ARCH order for tubes and bundles), and number them: cid = position."""
    for c in comps:
        if c.kind not in KIND_ORDER:
            raise ValueError(f"compartment kind {c.kind!r} is not in geometry.domain.KIND_ORDER "
                             f"{KIND_ORDER}; add it there, in its priority place.")
    out = sorted(comps, key=lambda c: KIND_ORDER.index(c.kind))
    for n, c in enumerate(out):
        c.cid = n
    return out


def _host(foot, bundles, kind):
    """The region lobules partition, its signed distance and its frame. A bundle host lends its
    DIRECTOR (FLOW and SIMILARITY), not its recipe's ORIENT rule: fascicles run with the grain of
    the bundle even when the bundle's own cells are told to stand on its surface. A point inside
    several bundles takes the first one's (ARCH order, as the priority map does)."""
    if kind == "tissue":
        return (lambda pts: foot.at(_as_pts(pts))), None
    if kind != "bundle":
        raise ValueError(f"LobuleRecipe.HOST = {kind!r}; use 'tissue' or 'bundle'.")
    if not bundles:
        return None, None

    def phi(pts):
        p = _as_pts(pts)
        u = np.min(np.stack([b.phi(p) for b in bundles]), axis=0)
        return np.maximum(u, foot.at(p))

    def frame(pts):
        p = _as_pts(pts)
        fr = [b.chart["frame_of"](p) for b in bundles]
        if len(fr) == 1:
            return fr[0]
        inside = np.stack([b.phi(p) < 0.0 for b in bundles])
        pick = np.where(inside.any(0), np.argmax(inside, 0), 0)
        r = np.arange(len(p))
        return tuple(np.stack([f[q] for f in fr])[pick, r] for q in range(4))
    return phi, frame


def build_compartments(seed, world, tape, domain):
    """Every compartment of one world, in priority order, and a report.

    world needs 'ARCH' (TissueArchitecture: an Ordered is a bundle, a Vasculature a tube, both in
    ARCH order), 'TG' (TissueGeometry: COVER and the support scales) and 'RECIPES' (a
    parameter.Recipes; None or missing -> the class defaults). The tape needs support3, dir_a..dir_e
    and struct_noise (one block per structure) at the block shape. The report holds, per
    compartment, kind, key, the smooth (partial-volume) size of its REALISED region on the coarse
    grid in um^3 -- what counts from volume read as |C_k| -- and its coarse voxel count; plus the
    footprint, the structures' own numbers and the fields (foot, Q) the integrator may reuse."""
    ARCH, TG = world["ARCH"], world["TG"]
    rec = world.get("RECIPES") or Recipes()
    bg = domain.block
    upv = float(bg.spacing[2])
    zr = float(bg.spacing[0]) / upv
    foot_bf, thr = footprint(tape, TG, bg, upv, zr)
    # glass, the background, a lobule host and the bundles' bisection all sample the footprint
    foot = _SharedField(foot_bf)
    Q = prior_director(tape, ARCH, bg, upv, zr)
    structs = list(getattr(ARCH, "Structures", []) or [])
    noise = None
    if any(isinstance(st, Ordered) and float(st.ROUGH.v) > 0.0 for st in structs):
        noise = _tape_array(tape, "struct_noise")
        if noise.shape[0] < len(structs):
            raise ValueError(f"tape.struct_noise holds {noise.shape[0]} blocks for "
                             f"{len(structs)} structures. Re-run tape.drawTissueDir(shape="
                             f"{tuple(bg.shape)}, n_struct={len(structs)}).")
    comps, bundles = [], []
    for i, st in enumerate(structs):
        if isinstance(st, Vasculature):
            comps += tube_compartments(seed, i, st, rec.Tube, domain, Q=Q)
        elif isinstance(st, Ordered):
            b = bundle_compartments(seed, i, st, rec.Bundle, foot, Q, domain,
                                    noise=None if noise is None else noise[i])
            comps += b
            bundles += b
        else:
            raise ValueError(f"structure {i} is a {type(st).__name__}; v4 builds compartments for "
                             f"Ordered (bundle) and Vasculature (tube) only. Express it as one of "
                             f"those, or add its compartment builder to geometry.compartments.")
    if rec.Lobule is not None:
        host_phi, host_frame = _host(foot, bundles, rec.Lobule.HOST)
        if host_phi is not None:
            if host_frame is None:
                host_frame = _rule_frame(rec.Background.ORIENT, host_phi, _director_frame(Q),
                                         "lobule host")
            metric = (bundles[0].chart["metric"] if rec.Lobule.HOST == "bundle" else None)
            comps += lobule_compartments(seed, rec.Lobule, host_phi, host_frame, domain,
                                         metric=metric)
    comps += [glass_compartment(foot), background_compartment(foot, Q, rec.Background)]
    comps = order_compartments(comps)

    cmap = realised_map(comps, domain.coarse)
    vol, nvox = cmap["vol_plane"].sum(0), cmap["nvox_plane"].sum(0)
    gc = domain.coarse
    h = float(min(gc.spacing))
    fvol = sdf.smooth_volume(foot.on(gc), gc.dv, h)
    report = dict(
        compartments=[dict(cid=c.cid, kind=c.kind, key=c.key, vol_um3=float(vol[c.cid]),
                           n_vox=int(nvox[c.cid]), cell_free=c.recipe is None)
                      for c in comps],
        footprint=dict(thr=thr, cover=float(TG.COVER.v), vol_um3=float(fvol)),
        structures={c.chart["key"]: {k: v for k, v in c.chart.items()
                                     if k in ("k", "R", "rad", "clamp", "rc_min", "r_out",
                                              "wall_um", "lip", "target_um3", "smooth_um")}
                    for c in comps if c.chart is not None and c.chart.get("kind") in
                    ("tube", "bundle")},
        # every lobule carries the solve report; a lone lobule has no septum to read it from
        lobules=next((c.chart["solve"] for c in comps if c.kind == "lobule"), None),
        fields=dict(foot=foot_bf, Q=Q), grid=tuple(gc.shape), coarse_map=cmap)
    return comps, report


def _check_order(comps):
    for n, c in enumerate(comps):
        if c.cid != n:
            raise ValueError(f"compartment {n} has cid {c.cid}: pass the list in priority order, "
                             f"as compartments.order_compartments (or build_compartments) "
                             f"returns it.")


def _realised(comps, pts):
    """(owner (n,), phi_real (K, n)) at points: every compartment's realised signed distance,
    max(phi_k, max over higher-priority h of -phi_h), and the first compartment with phi < 0.
    Every compartment is handed one frozen copy of the points, so their shared memos hit on
    identity alone."""
    _check_order(comps)
    pts = _frozen(pts)
    PHI = np.stack([np.asarray(c.phi(pts), np.float32).reshape(-1) for c in comps])
    inside = PHI < 0.0
    own = np.where(inside.any(0), np.argmax(inside, 0), len(comps) - 1)
    if len(comps) > 1:
        PHI[1:] = np.maximum(PHI[1:], np.maximum.accumulate(-PHI[:-1], axis=0))
    return own, PHI


def priority_at(comps, pts):
    """The owning compartment of each point and the signed distance of its REALISED region.

    The owner is the first compartment (lowest cid) with phi < 0; a point no compartment claims --
    only possible exactly on the footprint's zero level, where glass and background are both 0 --
    goes to the last (the background, the catch-all). phi_real = max(phi_k, max over every
    higher-priority h of -phi_h): the region k really gets is phi_k < 0 minus everything above it,
    and this is its signed-distance bound, negative inside, so a birth fade read on it fades at a
    boundary drawn by a lumen or a septum as well as at the compartment's own."""
    own, real = _realised(comps, pts)
    return own.astype(np.int16), real[own, np.arange(real.shape[1])].astype(np.float32)


def realised_map(comps, grid):
    """One pass over a grid giving everything the scene reads off its compartments there: the
    priority map (cid per voxel, int16, as priority_map) and, PER PLANE, each compartment's smooth
    (partial-volume) size and its outright voxel count -- so the volumes of any run of planes (a
    thinner solve slab cut from the same grid) are a sum, not another evaluation of every phi.
    Returns dict(cid (z, y, x), vol_plane (nz, K) um^3, nvox_plane (nz, K))."""
    h = float(min(grid.spacing))
    nz = int(grid.shape[0])
    plane = int(grid.shape[1]) * int(grid.shape[2])
    K = len(comps)
    cid = np.empty(int(np.prod(grid.shape)), np.int16)
    vol = np.zeros((nz, K))
    nvox = np.zeros((nz, K), np.int64)
    for sl, pts in _chunks(grid):
        own, real = _realised(comps, pts)
        cid[sl] = own
        z = np.arange(sl.start, sl.stop) // plane
        share = np.clip(0.5 - real.astype(np.float64) / h, 0.0, 1.0)
        for k in range(K):
            vol[:, k] += np.bincount(z, weights=share[k], minlength=nz)[:nz]
        np.add.at(nvox, (z, own), 1)
    return dict(cid=cid.reshape(tuple(grid.shape)), vol_plane=vol * grid.dv, nvox_plane=nvox)


def realised_volumes(comps, grid):
    """Per compartment (cid order): the smooth (partial-volume) size of its REALISED region on a
    grid in um^3 -- sdf.smooth_volume of phi_real over every voxel, so a boundary voxel is shared
    by the regions on both sides of it and the sizes move continuously with theta -- and the
    number of voxels it owns outright (the priority map's count)."""
    m = realised_map(comps, grid)
    return m["vol_plane"].sum(0), m["nvox_plane"].sum(0)


def priority_map(comps, grid, chunk=CHUNK):
    """cid per voxel of a dropin.Grid (z, y, x), int16: the first compartment with phi < 0.
    EXACTLY ONE per voxel: glass (outside the footprint) and the background (inside it) are
    complements and priority_at hands the zero level to the background."""
    _check_order(comps)
    out = np.empty(int(np.prod(grid.shape)), np.int16)
    for sl, pts in _chunks(grid, chunk):
        out[sl] = priority_at(comps, pts)[0]
    return out.reshape(tuple(grid.shape))


# a tube-wall cell's chart reaches this far past the tube's outer wall (um); its cost is +inf
# beyond, so no cell of the wall reaches farther out than that
CHART_CELL_PAD_UM = 16.0


def tube_coords(chart, pts):
    """A tube's (s, theta, d) at points (_tube_coords, without rho)."""
    return _tube_coords(chart, pts)[:3]


def _tube_coords(chart, pts):
    """A tube's (s, theta, d, rho) at points, d the depth past the lumen surface (tube_depth); NaN
    beyond the outer wall + chart['cell_pad'] (CHART_CELL_PAD_UM, or the widest spawning band + 14
    um), where a wall cell's chart stops.

    PAST THE WALK'S ENDS THE CHART RUNS ON STRAIGHT: a point whose nearest centreline point is an
    end vertex gets s, theta and rho on the end segment's line extended, not on the blunt cap
    around the end vertex. On the cap s stops growing, so a wall cell near the end of a tube
    standing in the slab (walk 52 um per side, slab 92 um, 160 px heart, 2026-11-30) measured
    points 30 um past it as 4 um away and took scattered voxels up to 60 um from its seed."""
    pts = _as_pts(pts)
    t = tube_chart(pts, chart, chart["px"], chart["py"],
                   reach=float(chart["r_out"]) + float(chart["cell_pad"]))
    s, th, rho = t["s"].copy(), t["theta"].copy(), t["rho"].copy()
    V = chart["poly"]
    for end, k, sgn in ((0, 0, -1.0), (len(V) - 1, -1, 1.0)):
        hit = np.flatnonzero(~t["far"] & (np.abs(s - chart["s"][end]) < 1e-9))
        if not len(hit):
            continue
        T, N, B = chart["T"][k], chart["N"][k], chart["B"][k]
        dlt = sdf.min_image(pts[hit] - V[end], px=chart["px"], py=chart["py"])
        along = dlt @ T
        beyond = sgn * along > 0.0
        hit, dlt, along = hit[beyond], dlt[beyond], along[beyond]
        e = dlt - along[:, None] * T
        s[hit] = chart["s"][end] + along
        rho[hit] = np.linalg.norm(e, axis=1)
        th[hit] = np.arctan2(e @ B, e @ N)
    d = tube_depth(chart, np.clip(s, chart["s"][0], chart["s"][-1]), th, rho)
    return tuple(np.where(t["far"], np.nan, v).astype(np.float32) for v in (s, th, d, rho))


def tube_cell_frame(chart, pts):
    """(s, theta, rho, d, t, e_c, e_r) of a tube at a few points (a wall cell's seed): the chart a
    wall cell's shape is laid out in (geometry.dropin.developed), run on straight past the walk's
    ends as tube_coords does."""
    pts = _as_pts(pts)
    t = tube_chart(pts, chart, chart["px"], chart["py"], reach=np.inf)
    s, th, d, rho = (np.asarray(v, np.float64) for v in _tube_coords(chart, pts))
    ok = np.isfinite(s)
    s, th, rho = np.where(ok, s, t["s"]), np.where(ok, th, t["theta"]), np.where(ok, rho, t["rho"])
    d = np.where(ok, d, tube_depth(chart, t["s"], t["theta"], t["rho"]))
    return s, th, rho, d, t["t"], t["e_c"], t["e_r"]


def chart_fields(comps, grid, keys=None):
    """Every tube's (s, theta, d) over a dropin.Grid, each flat float32 (NaN beyond the tube's
    outer wall + its cell_pad): {tube key: (s, theta, d)}, the charts the tube-wall cells read
    their shapes off (geometry.dropin._region_cost) instead of evaluating the chart per cell. Only
    the tubes in `keys` (None = all)."""
    charts = {}
    for c in comps:
        ch = c.chart
        if ch is None or ch.get("kind") != "tube" or ch["key"] in charts:
            continue
        if keys is not None and ch["key"] not in keys:
            continue
        n = int(np.prod(grid.shape))
        out = [np.full(n, np.nan, np.float32) for _ in range(3)]
        for sl, pts in _chunks(grid):
            for a, v in zip(out, tube_coords(ch, pts)):
                a[sl] = v
        charts[ch["key"]] = tuple(out)
    return charts


# radial_field takes the depth's gradient only where |d| < the folds' depth + this (um of depth)
LINING_BAND_UM = 6.0


def radial_field(comps, grid, flat=None):
    """Every voxel's ABLUMINAL direction: the outward normal of the nearest tube's depth levels
    (the one of smallest |d| among the tubes whose chart reaches it), (n_vox, 3) float32 in ARRAY
    order (z, y, x), zeros beyond every tube's reach. The normal is grad d taken in the tube's own
    (rho, theta) -- d_rho e_r + d_theta / rho e_c by central differences of tube_depth, the slope
    along the walk left out (the ridges run along it) -- so it follows the oval and the folds: the
    centreline's radial e_r tilts up to ~70 degrees off a fold's flank and the sided sheets lost
    14-16% of a strongly folded lamina there (review 2026-12-02). The sided sheets (geometry.matrix:
    the lining's basement membrane and elastic lamina) read it to lay themselves on the face of a
    cell away from the lumen -- whatever shape the cells give that face; the field only says
    which side is which. `flat` (flat voxel indices) evaluates it there only, zeros elsewhere: the
    sheets read it only where a lining cell is a candidate."""
    n = int(np.prod(grid.shape))
    out = np.zeros((n, 3), np.float32)
    tubes = {}
    for c in comps:
        ch = c.chart
        if ch is not None and ch.get("kind") == "tube":
            tubes.setdefault(ch["key"], ch)
    if not tubes:
        return out
    h = 0.05
    if flat is None:
        parts = _chunks(grid)
    else:
        flat = np.asarray(flat, np.int64)
        parts = ((flat[a:a + CHUNK], _frozen(grid_points(grid, flat[a:a + CHUNK])))
                 for a in range(0, len(flat), CHUNK))
    for sl, pts in parts:
        best = np.full(len(pts), np.inf)
        o = out[sl]
        for ch in tubes.values():
            t = tube_chart(pts, ch, ch["px"], ch["py"])
            near = np.flatnonzero(~t["far"])
            if not len(near):
                continue
            s, th, rho = t["s"][near], t["theta"][near], t["rho"][near]
            d = np.abs(tube_depth(ch, s, th, rho))
            take = d < best[near]
            if not take.any():
                continue
            idx = near[take]
            s, th, rho = s[take], th[take], rho[take]
            best[idx] = d[take]
            o[idx] = t["e_r"][idx][:, ::-1]
            # the depth's own gradient only within the band the lining can reach (its layer, its
            # bulge into the lumen, the folds' depth and a margin); farther out e_r says the same
            # side, and the gradient there cost 5.9 of a 46 s heart frame (2026-12-02)
            band = np.flatnonzero(d[take] < float(ch["fold_um"]) + LINING_BAND_UM)
            if not len(band):
                continue
            ib, s, th, rho = idx[band], s[band], th[band], rho[band]
            ht = h / np.maximum(rho, 0.5)
            d_r = (tube_depth(ch, s, th, rho + h) - tube_depth(ch, s, th, rho - h)) / (2.0 * h)
            d_t = (tube_depth(ch, s, th + ht, rho) - tube_depth(ch, s, th - ht, rho)) \
                / (2.0 * ht * np.maximum(rho, 0.5))
            g = d_r[:, None] * t["e_r"][ib] + d_t[:, None] * t["e_c"][ib]
            g /= np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-12)
            o[ib] = g[:, ::-1]
        out[sl] = o
    return out


def context_volume(cid_map, comps):
    """The model's context id per voxel, int8: 0 background, 1 + CONTEXT_KINDS.index(name) for the
    kinds config.KIND_TO_CONTEXT maps (bundles and lobules 'ordered'; tube layers and lumens
    'vessel'). Septa and glass are background while the context count stays 3."""
    lut = np.zeros(len(comps), np.int8)
    for c in comps:
        name = cfg.KIND_TO_CONTEXT.get(c.kind)
        if name is not None:
            lut[c.cid] = 1 + cfg.CONTEXT_KINDS.index(name)
    return lut[np.asarray(cid_map, np.int64)]


def support_mask(cid_map, comps):
    """Tissue per voxel: every compartment except glass and lumens (NOT_TISSUE)."""
    lut = np.array([c.kind not in NOT_TISSUE for c in comps], bool)
    return lut[np.asarray(cid_map, np.int64)]


def attractor_distance(comps, pts):
    """The distance (um, >= 0; 0 inside) from points (n, 3) to the nearest tube -- its lumen and
    wall together -- or septum: what the matrix bias decays over. A tube's is read off an
    UNBOUNDED chart, (d - its wall thickness) x q (tube_depth): its layers' own phi pins rho at
    the chart's reach (the outer radius + CHART_PAD_UM), so read through them every voxel more than ~4 um from
    a wall saw the same distance, and the bias stopped decaying there (measured -0.449 for
    MATRIX_BIAS 1 at 8-40 um from the wall, where exp(-d / 5) is 0.137 down to 0.003). A septum's
    is its own phi, a plane distance that has no reach. Like the layers', the tube distance may
    overstate a true distance where the radius wobbles (tube_compartments)."""
    pts = _as_pts(pts)
    d = np.full(len(pts), np.inf)
    seen = set()
    for c in comps:
        if c.kind == "septum":
            d = np.minimum(d, np.asarray(c.phi(pts), np.float64))
        elif c.kind in ("lumen",) + TUBE_LAYERS and c.chart["key"] not in seen:
            seen.add(c.chart["key"])
            ch = c.chart
            t = tube_chart(pts, ch, ch["px"], ch["py"], reach=np.inf)
            q = wall_scale(ch, t["s"], t["theta"])
            d = np.minimum(d, (tube_depth(ch, t["s"], t["theta"], t["rho"]) - ch["wall_um"]) * q)
    return np.maximum(d, 0.0)


def matrix_bias(comps, grid, w_mean, cid_map=None):
    """The matrix's cost m(x) <= 0 per voxel (float32, grid-shaped): -MATRIX_BIAS_k w_mean_k
    exp(-dist / MATRIX_BIAS_UM_k), k the voxel's compartment, w_mean_k its cells' mean target
    weight ({cid: w}) and dist the distance to the nearest tube or septum (attractor_distance, 0
    inside one). It moves WHERE the matrix sits -- toward vessels and septa, where real
    interstitium gathers -- never how much (PACK). Exact zeros when every recipe's MATRIX_BIAS is
    0 (the default)."""
    b = np.zeros(len(comps))
    lam = np.ones(len(comps))
    for c in comps:
        if c.recipe is not None:
            b[c.cid] = float(c.recipe.MATRIX_BIAS.v) * float(w_mean.get(c.cid, 0.0))
            lam[c.cid] = max(float(c.recipe.MATRIX_BIAS_UM.v), 1e-6)
    out = np.zeros(int(np.prod(grid.shape)), np.float32)
    attract = [c for c in comps if c.kind in ("lumen",) + TUBE_LAYERS + ("septum",)]
    if not np.any(b > 0.0) or not attract:
        return out.reshape(tuple(grid.shape))
    cm = priority_map(comps, grid) if cid_map is None else np.asarray(cid_map)
    cm = cm.reshape(-1).astype(np.int64)
    for sl, pts in _chunks(grid):
        d = attractor_distance(comps, pts)
        k = cm[sl]
        out[sl] = (-b[k] * np.exp(-d / lam[k])).astype(np.float32)
    return out.reshape(tuple(grid.shape))
