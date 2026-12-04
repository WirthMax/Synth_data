"""The v4 cell shape grammar (brief Stage 1b): every cell is a BODY, optional PROCESSES and a
NUCLEUS, and the partition sees it only through one cost c_j(x) whose sublevel set {c_j <= w} is
the cell's free shape at weight w. Size lives in the weight alone; the cost carries the shape.

THE BODY is a skeleton -- a point, or a segment along the cell's long axis e1 (body z), bent by
BEND -- swept by a stretched star shape:

    c_body(x) = (rho / r_hat(u_hat))^2 x exp(-2 ROUGH_AX_eff N(x)),   u = (x - pi_K(x)) / a,

pi_K the closest skeleton point, a = (a2, a3, a1) the metric's semi-axes on body (x, y, z) with
a1 a2 a3 = 1, rho = |u|, u_hat its direction, r_hat the unit-volume spherical-harmonic boundary
(ROUGH, BETA) and N a frozen smooth noise along the skeleton. ELONG is the free shape's long:short
ratio; CAPS splits it between the metric (E_m = ELONG^(1 - CAPS)) and the skeleton's half-length
h = R_ref a2 (ELONG - E_m), FLAT is the cross-section's middle:short ratio:

    a1 = E_m^(2/3) F^(1/3),   a2 = E_m^(-1/3) F^(1/3),   a3 = E_m^(-1/3) F^(-2/3).

So at w = R_ref^2 the cell is a capsule (CAPS 1), an ellipsoid (CAPS 0) or between, ELONG:1 in
every case, of volume R_ref^3 (4 pi / 3 + 2 pi a2^2 a3 (ELONG - E_m)). WITH CAPS 0, FLAT 1 AND NO
PROCESSES THIS IS EXACTLY THE STAR CELL THE PARTITION USED BEFORE PHASE 4 (scene._stretch is the
same metric, the same harmonics, u_hat the same un-stretched direction): test_blob_equivalence.
Body axes: z = e1 (the long axis, as scene.body_frame has always had it), x = e2 (the bend and the
FLAT cross-section's middle axis), y = e3 (the flat axis, the one PLANAR squashes).

THE PROCESSES are chains of tapered segments grown as persistent walks (CellProcesses), and

    c_proc(x) = dist(x, seg)^2 / (r(t*) / R_ref)^2,   c = softmin_h(c_body, min_seg c_proc),

h = SOFT R_ref^2, so at w = R_ref^2 a process is exactly as thick as its radius and the soft union
fillets its root into the body. Every draw is keyed by STRUCTURE -- (cell, branch path, step
block) on the "shapes" side stream -- so a branch that exists under two settings of BRANCH or
N_PROC is the same branch in both (test_rng_structural).

THE NUCLEUS follows the brief's rules: radius r_n = NUC_FRAC R_ref sqrt(a2 a3) (the cell's
CROSS-SECTION radius, not its equivalent sphere -- a long cell's nucleus is sized to its width),
semi-axes NUC_ELONG-stretched along e1 and NUC_FLAT-flattened toward the membrane it is pushed to,
offset NUC_AX h along the skeleton and NUC_POS_j x the room toward a frozen side, lobed (LOBES) or
repeated along the skeleton (NUC_COUNT), its outline the legacy harmonics mixed with the cell's
(NUC_CORR). It is clipped to the realised territory by the caller; the brief's d_C-based fit is
Phase 5.

Three choices the brief leaves open, made so the shape stays continuous in theta (invariant 4):
  * a cell's processes scale with its own size, (V / VOL)^(1/3) (CellProcesses);
  * ROUGH_AX fades in with the skeleton's share of the cell's length;
  * LEAD switches on over a ramp of 0.01 above 1 instead of at a hard LEAD > 1.

Everything here is in um, points are (x, y, z) world, and a GrammarCell knows nothing of grids:
geometry.dropin offers its cost to the partition's grids.
"""
import dataclasses
import functools

import numpy as np

import scene
from geometry.rng import rng_for

try:
    from numba import njit, prange
    from sh_numba import _sh_point
except ImportError as e:  # pragma: no cover
    raise ImportError("geometry.shape needs numba (the cell cost runs on every candidate voxel of "
                      "every cell). Install it into the env: conda install -n synmac numba") from e

# the soft union's width, x R_ref^2 (brief constant)
SOFT = 0.08
# a process's radius never tapers below this (brief constant FLOOR), um at the type-mean size
FLOOR_UM = 0.4
# primary processes a cell can grow (N_PROC's upper bound)
N_PRIMARY = 12
# one walk step, um at the type-mean size
STEP_UM = 1.0
# a child branch turns this far off its parent, and stops branching at this depth
BRANCH_DEG = 35.0
MAX_DEPTH = 4
# steps per frozen draw block: step k of a walk reads block k // STEP_BLOCK, so a walk's draws
# never depend on how long theta makes it
STEP_BLOCK = 64
# the bent skeleton's polyline (brief: 17 points)
N_SKEL = 17
# random Fourier modes of the along-skeleton wobble N
N_MODES = 16
# LEAD's switch-on ramp above 1 (CellProcesses.LEAD)
LEAD_RAMP = 0.01
# reference trees that measure a type's expected process volume (keys ("ref", i), seed 0)
N_REF_TREES = 8
# a type whose processes would take more than (1 - BODY_MIN) of its volume keeps this share as body
BODY_MIN = 0.2
# NUC_POS per cell: NUC_POS^(POS_SPREAD^(2u - 1)) (CellGeometry.NUC_POS)
POS_SPREAD = 3.0
# lobed nuclei (CellGeometry.LOBES): lobe and connector radii x r_n, the arc's radius x r_n and
# the chord between neighbouring lobe centres x the lobe diameter
LOBE_R, CONN_R, ARC_R, LOBE_GAP = 0.55, 0.22, 1.0, 1.15


# ---------------------------------------------------------------------------------------------
# the metric and volumes

def metric(elong, caps, flat):
    """(E_m, a, skel): the metric's elongation, its semi-axes on body (x, y, z) = (a2, a3, a1), and
    the skeleton half-length per unit R_ref, a2 (ELONG - E_m). ELONG <= 1 has no skeleton (an
    oblate disc cannot be a capsule) and E_m = ELONG: continuous at 1, where both give E_m = 1."""
    e, c, f = float(elong), float(caps), float(flat)
    em = e ** (1.0 - c) if e > 1.0 else e
    a1 = em ** (2.0 / 3.0) * f ** (1.0 / 3.0)
    a2 = em ** (-1.0 / 3.0) * f ** (1.0 / 3.0)
    a3 = em ** (-1.0 / 3.0) * f ** (-2.0 / 3.0)
    return em, np.array([a2, a3, a1]), a2 * max(e - em, 0.0)


def body_coef(elong, caps, flat):
    """K with V_body = K R_ref^3: the ellipsoid's 4 pi / 3 plus the cylinder 2 pi a2^2 a3 (ELONG -
    E_m) between its two half-caps (the wobble and the bend move it by a few %, which the
    partition's exact volumes absorb)."""
    em, a, skel = metric(elong, caps, flat)
    return 4.0 * np.pi / 3.0 + 2.0 * np.pi * a[0] * a[1] * skel


def _knobs(procs):
    """CellProcesses -> a hashable tuple of floats (None -> None)."""
    if procs is None:
        return None
    d = (float(procs.LEAD_DIR[0].v), float(procs.LEAD_DIR[1].v), float(procs.LEAD_DIR[2].v))
    return (float(procs.N_PROC.v), float(procs.ARBOR.v), float(procs.BRANCH.v),
            float(procs.PROC_W.v), float(procs.TAPER.v), float(procs.PERSIST.v),
            float(procs.POLARITY.v), float(procs.PLANAR.v), float(procs.LEAD.v),
            float(procs.LEAD_W.v)) + d


_KN = ("N_PROC", "ARBOR", "BRANCH", "PROC_W", "TAPER", "PERSIST", "POLARITY", "PLANAR", "LEAD",
       "LEAD_W", "LD0", "LD1", "LD2")


@functools.lru_cache(maxsize=1024)
def _ref_volume_cached(knobs, r_ref, semi, skel):
    vols = []
    for i in range(N_REF_TREES):
        segs = grow_processes(0, ("ref", i), knobs, r_ref=r_ref, size=1.0, h=r_ref * skel,
                              semi=np.asarray(semi))
        vols.append(segment_volume(segs, outside_of=(r_ref, np.asarray(semi), r_ref * skel)))
    return float(np.mean(vols))


def ref_process_volume(knobs, r_ref=1.0, semi=(1.0, 1.0, 1.0), skel=0.0):
    """The expected volume a type-mean cell's processes add to its body at w = R_ref^2, um^3: the
    mean over N_REF_TREES reference trees (seed 0, keys ("ref", i)) of sum pi r^2 l over their
    segments OUTSIDE the body (a segment whose midpoint lies inside the plain ellipsoid-capsule of
    semi-axes R_ref semi about the skeleton does not add -- a branched myocyte's 6 um arm starts
    deep inside its 7 um body, and counting it put the free shape 18% under its volume), branches
    included, overlap between segments ignored. Deterministic, so a type's VOL <-> R_ref map is
    too."""
    if knobs is None or knobs[0] <= 0.0:
        return 0.0
    return _ref_volume_cached(knobs, round(float(r_ref), 4), tuple(round(float(x), 6) for x in semi),
                              round(float(skel), 6))


def segment_volume(segs, outside_of=None, inside=None):
    """sum over segments of pi x mean(r^2) x length (a truncated cone's volume to second order),
    leaving out the segments whose midpoint is inside the body: `inside` a boolean per segment, or
    `outside_of` = (R_ref, semi, h) to test the plain (unwobbled) body about a straight skeleton."""
    if segs is None or not len(segs["ra"]):
        return 0.0
    ln = np.linalg.norm(segs["p1"] - segs["p0"], axis=1)
    ra, rb = segs["ra"], segs["rb"]
    v = np.pi * (ra * ra + ra * rb + rb * rb) / 3.0 * ln
    if outside_of is not None:
        r_ref, semi, h = outside_of
        m = 0.5 * (segs["p0"] + segs["p1"])
        q = np.clip(m[:, 2], -h, h)
        u = (m - np.stack([0.0 * q, 0.0 * q, q], 1)) / np.asarray(semi)[None, :]
        inside = (u * u).sum(1) <= float(r_ref) ** 2
    if inside is not None:
        v = np.where(inside, 0.0, v)
    return float(v.sum())


def type_ref_radius(geom, procs, vol):
    """R_ref of a type-mean cell of volume `vol` (um^3): K R^3 + V_proc(R) = vol, by a fixed point
    (V_proc depends on R only through what the body swallows; 6 iterations reach 1e-6 on the
    gallery). A type whose processes alone would take more than (1 - BODY_MIN) of its volume
    keeps BODY_MIN of it as body, and is returned with clipped=True (its cells' processes then
    come out thinner once the partition holds them to their volumes). Returns (R_ref, clipped)."""
    em, semi, skel = metric(geom.ELONG.v, geom.CAPS.v, geom.FLAT.v)
    k = body_coef(geom.ELONG.v, geom.CAPS.v, geom.FLAT.v)
    kn = _knobs(procs)
    vol = float(vol)
    r = (vol / k) ** (1.0 / 3.0)
    clipped = False
    for _ in range(8):
        body = vol - ref_process_volume(kn, r, semi, skel)
        clipped = body < BODY_MIN * vol
        r_new = (max(body, BODY_MIN * vol) / k) ** (1.0 / 3.0)
        if abs(r_new - r) <= 1e-6 * r:
            r = r_new
            break
        r = r_new
    return float(r), bool(clipped)


def type_volume(geom, procs, r_ref):
    """The inverse: VOL of a type-mean cell of reference radius r_ref (the gallery's R)."""
    em, semi, skel = metric(geom.ELONG.v, geom.CAPS.v, geom.FLAT.v)
    return float(body_coef(geom.ELONG.v, geom.CAPS.v, geom.FLAT.v) * float(r_ref) ** 3
                 + ref_process_volume(_knobs(procs), r_ref, semi, skel))


def type_reach_um(geom, procs, vol):
    """How far a cell of volume `vol` of this type reaches from its centre at w = R_ref^2, um: its
    body's long semi-axis (skeleton + cap, or the widest cross-section axis) and the farthest
    point of its reference trees (tip + radius), so the period and the solve slab can hold it."""
    r, _ = type_ref_radius(geom, procs, vol)
    em, semi, skel = metric(geom.ELONG.v, geom.CAPS.v, geom.FLAT.v)
    body = r * max(skel + semi[2], semi[0], semi[1])
    kn = _knobs(procs)
    if kn is None or kn[0] <= 0.0:
        return float(body)
    reach = 0.0
    for i in range(N_REF_TREES):
        sg = grow_processes(0, ("ref", i), kn, r_ref=r, size=1.0, h=r * skel, semi=semi)
        if sg is not None:
            reach = max(reach, float((np.linalg.norm(sg["p1"], axis=1) + sg["rb"]).max()))
    return float(max(body, reach))


# ---------------------------------------------------------------------------------------------
# processes

def _unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


def _step_draws(seed, key, path, k, cache):
    """The frozen draws of walk step k on branch `path`: (xi (3,), u, axis (3,)), read from block k
    // STEP_BLOCK, which is one generator keyed (cell, "proc", path, block)."""
    b = k // STEP_BLOCK
    hit = cache.get((path, b))
    if hit is None:
        r = rng_for(seed, "shapes", key, "proc", path, b)
        hit = (r.standard_normal((STEP_BLOCK, 3)), r.random(STEP_BLOCK),
               r.standard_normal((STEP_BLOCK, 3)))
        cache[(path, b)] = hit
    i = k % STEP_BLOCK
    return hit[0][i], hit[1][i], hit[2][i]


def _grow(seed, key, path, x, t, L, r0, kn, size, out, depth, cache, birth=1.0):
    """One persistent walk in the brief's frame (e1, e2, e3), appending (p0, p1, r at p0, r at p1,
    depth) per step of `size` x STEP_UM, and recursing into its branches (brief, Stage 1b steps
    4-5). Scale-free: a walk at size s is the walk at size 1 scaled by s (step, persistence,
    radius and floor all carry s; the turn per step and the branch chance per step do not). The
    primary's soft-birth weight `birth` multiplies every radius it and its branches lay, floor
    included (the brief's text, r(s) = max(r0 e^(-TAPER s / L), FLOOR min(1, r0 / FLOOR)) b_j;
    its code folded b_j into r0, which left a half-born process's thin end at the full floor)."""
    planar = kn["PLANAR"]
    step = size * STEP_UM
    floor = FLOOR_UM * size
    turn = np.sqrt(2.0 * STEP_UM / kn["PERSIST"])
    p_branch = kn["BRANCH"] * STEP_UM
    ang = np.radians(BRANCH_DEG)

    def rad(s):
        if r0 <= 0.0:
            return 0.0
        return max(r0 * np.exp(-kn["TAPER"] * s / max(L, 1e-9)), floor * min(1.0, r0 / floor))
    s = 0.0
    k = 0
    while s < L - 1e-9:
        xi, u, ax = _step_draws(seed, key, path, k, cache)
        nt = t + turn * xi
        nt[2] *= 1.0 - planar
        nt = _unit(nt)
        y = x + step * nt
        out.append((x.copy(), y.copy(), birth * rad(s), birth * rad(s + step), depth, path))
        x, t, s = y, nt, s + step
        if depth < MAX_DEPTH and u < p_branch and s < 0.85 * L:
            a = np.cross(t, ax)
            a[2] *= 1.0 - planar
            a = _unit(a)
            ct = t * np.cos(ang) + np.cross(a, t) * np.sin(ang)
            ct[2] *= 1.0 - planar
            _grow(seed, key, path + (k,), x.copy(), _unit(ct), (L - s) * 0.85, rad(s) * 0.8, kn,
                  size, out, depth + 1, cache, birth)
        k += 1


def grow_processes(seed, key, knobs, r_ref, size, h, semi):
    """Every process of one cell, as segment arrays in BODY coordinates (um): p0, p1 (S, 3), ra, rb
    (S,) radii at the two ends at w = R_ref^2, depth (S,), and `primary` (S,) the index j of the
    primary each segment hangs off. `knobs` is _knobs(CellProcesses); `size` the cell's (V /
    VOL)^(1/3); h its skeleton half-length and semi its metric semi-axes (body x, y, z), for the
    roots. Returns None when there are none.

    The brief's rules, steps 1-3: primary j's radius x clip(N_PROC - j, 0, 1); direction a frozen
    normal pulled toward +-e1 by POLARITY and squashed out of the e1-e2 plane by PLANAR; process 0
    blended into the lead (LEAD_DIR, PERSIST x 4, length x LEAD, radius x LEAD_W) over the LEAD
    ramp; rooted at the skeleton's midpoint, or at its end on the process's side when POLARITY >
    0 (a point skeleton's ends are its midpoint, so this is continuous), 0.6 R_ref min(a) along
    its direction, inside the body."""
    if knobs is None:
        return None
    kn = dict(zip(_KN, knobs))
    if kn["N_PROC"] <= 0.0:
        return None
    r = rng_for(seed, "shapes", key, "primaries")
    D = r.standard_normal((N_PRIMARY, 3))
    Z = r.standard_normal(N_PRIMARY)
    lead_dir = _unit(np.array([kn["LD0"], kn["LD1"], kn["LD2"]], float))
    lam = float(np.clip((kn["LEAD"] - 1.0) / LEAD_RAMP, 0.0, 1.0))
    e1 = np.array([1.0, 0.0, 0.0])
    root_in = 0.6 * float(r_ref) * float(np.min(semi))
    out = []
    cache = {}
    for j in range(N_PRIMARY):
        b = float(np.clip(kn["N_PROC"] - j, 0.0, 1.0))
        if b <= 0.0:
            continue
        d = D[j].copy()
        if kn["POLARITY"] > 0.0:
            d = d + kn["POLARITY"] * (1.0 if d[0] >= 0.0 else -1.0) * e1
        d[2] *= 1.0 - kn["PLANAR"]
        d = _unit(d)
        lj, wj, pj = 1.0, 1.0, kn["PERSIST"]
        if j == 0 and lam > 0.0:
            d = _unit((1.0 - lam) * d + lam * lead_dir)
            lj, wj, pj = kn["LEAD"], 1.0 + lam * (kn["LEAD_W"] - 1.0), kn["PERSIST"] * (1.0 + 3.0 * lam)
        base = np.zeros(3)
        if kn["POLARITY"] > 0.0 and h > 0.0:
            base = np.array([np.sign(d[0]) * h, 0.0, 0.0])
        L = kn["ARBOR"] * size * np.exp(0.3 * Z[j]) * lj
        r0 = kn["PROC_W"] * size * wj
        q = dict(kn, PERSIST=pj)
        seg0 = len(out)
        _grow(seed, key, (j,), base + d * root_in, d, L, r0, q, size, out, 0, cache, b)
        out[seg0:] = [sg + (j,) for sg in out[seg0:]]
    if not out:
        return None
    p0 = np.array([s[0] for s in out])
    p1 = np.array([s[1] for s in out])
    # brief frame (e1, e2, e3) -> body (x, y, z) = (e2, e3, e1)
    perm = [1, 2, 0]
    return dict(p0=p0[:, perm].astype(np.float64), p1=p1[:, perm].astype(np.float64),
                ra=np.array([s[2] for s in out], np.float64),
                rb=np.array([s[3] for s in out], np.float64),
                depth=np.array([s[4] for s in out], np.int32),
                path=[s[5] for s in out],
                primary=np.array([s[6] for s in out], np.int32))


# ---------------------------------------------------------------------------------------------
# the cell

@dataclasses.dataclass
class GrammarCell:
    """One cell as the partition sees it: where it is and how it is turned (centre, rot: columns
    the body x, y, z axes in the world), its metric, skeleton, wobble, processes and nucleus, and
    its bookkeeping in the solve (target um^3, the full-size volume its candidate region is sized
    for, its size class, the reach it was offered at, a tube-wall cell's chart)."""
    centre: np.ndarray
    rot: np.ndarray
    semi: np.ndarray            # metric semi-axes on body (x, y, z)
    r_ref: float                # um; w = r_ref^2 is the type-mean free shape
    h: float                    # skeleton half-length along body z, um
    bend_k: float               # the skeleton's x offset is bend_k z^2
    r_unit: object              # scene.Boundary, unit volume
    r_max: float                # max of r_unit over directions (x 1.05)
    rax: float                  # the along-skeleton wobble's effective amplitude
    noise_w: np.ndarray         # (N_MODES, 3) its frequencies on body coordinates, 1/um
    noise_p: np.ndarray         # (N_MODES,) its phases
    n_max: float                # max |N| on the reference surface (box bounds)
    segs: dict = None           # grow_processes, or None
    v_proc: float = 0.0         # its processes' volume at w = r_ref^2
    nuclei: list = None         # nucleus components (_nucleus)
    target: float = 0.0
    key_target: float = None
    group: int = 0
    reach: float = 2.0
    chart: dict = None
    r_short_um: float = 0.0     # the cross-section's short semi-axis at w = r_ref^2
    vol_a: float = 4.0 * np.pi / 3.0  # the body's free volume is vol_a w^(3/2) + vol_b w (caps,
    vol_b: float = 0.0                # cylinder), wobble included (_body_volume_model)

    @property
    def soft_h(self):
        return SOFT * self.r_ref * self.r_ref


def _noise(seed, key, r_ref, semi, corr):
    """The along-skeleton wobble's random Fourier modes: N(p) = sqrt(2 / M) sum cos(w_m . p +
    phi_m), w_m a frozen normal over the correlation lengths (R_ref a2 across, CORR R_ref
    along e1): a stationary Gaussian field of unit variance, smooth in CORR and R_ref."""
    r = rng_for(seed, "shapes", key, "axial")
    w = r.standard_normal((N_MODES, 3))
    ph = r.uniform(0.0, 2.0 * np.pi, N_MODES)
    ell = np.array([r_ref * semi[0], r_ref * semi[0], max(corr, 1e-3) * r_ref])
    return (w / ell[None, :]).astype(np.float64), ph.astype(np.float64)


# quadrature of the cylinder's volume: angles round it, stations along it; and the caps' sphere
# quadrature (24 x 48 Gauss-Legendre x uniform: exact for the l <= 4 harmonics' cubes to ~1e-4)
_N_THETA, _N_ZQ = 48, 17
_CAPS_QUAD = None


def _caps_quad():
    global _CAPS_QUAD
    if _CAPS_QUAD is None:
        _CAPS_QUAD = scene.sphere_quadrature(n_theta=24, n_phi=48)
    return _CAPS_QUAD


def _body_volume_model(cell):
    """(V_caps, V_cyl) of the body's free shape at w = R_ref^2, wobble and along-skeleton noise
    included: the caps by the sphere quadrature, (1/3) sum w_q (R r_hat e^(rax N))^3 on the
    hemisphere at each end, the cylinder by a2 a3 int dz int (1/2) (R r_hat(theta) e^(rax N))^2
    dtheta over the equator's directions. The bend's arc-length gain (~1% at BEND 0.15) is left
    out. Also returns the largest |N| it sampled (0 without the wobble)."""
    uq, wq = _caps_quad()
    R = cell.r_ref
    rq = np.asarray(cell.r_unit(uq), np.float64)
    zc = np.where(uq[:, 2] >= 0.0, cell.h, -cell.h)
    n_abs = 0.0
    if cell.rax > 0.0:
        p = np.stack([cell.bend_k * zc * zc, 0.0 * zc, zc], 1) + R * cell.semi[None, :] * uq
        nq = _noise_at(p, cell.noise_w, cell.noise_p)
        n_abs = float(np.abs(nq).max())
        rq = rq * np.exp(cell.rax * nq)
    v_caps = float((wq * (R * rq) ** 3).sum() / 3.0)
    if cell.h <= 0.0:
        return v_caps, 0.0, n_abs
    th = (np.arange(_N_THETA) + 0.5) * 2.0 * np.pi / _N_THETA
    zq = (np.arange(_N_ZQ) + 0.5) / _N_ZQ * 2.0 * cell.h - cell.h
    eq = np.stack([np.cos(th), np.sin(th), 0.0 * th], 1)
    re = np.asarray(cell.r_unit(eq), np.float64)[None, :] * np.ones((_N_ZQ, 1))
    if cell.rax > 0.0:
        p = (np.stack([cell.bend_k * zq * zq, 0.0 * zq, zq], 1)[:, None, :]
             + R * cell.semi[None, None, :] * eq[None, :, :])
        nc = _noise_at(p.reshape(-1, 3), cell.noise_w, cell.noise_p)
        n_abs = max(n_abs, float(np.abs(nc).max()))
        re = re * np.exp(cell.rax * nc).reshape(re.shape)
    area = 0.5 * (R * re) ** 2 * (2.0 * np.pi / _N_THETA)
    v_cyl = float(cell.semi[0] * cell.semi[1] * area.sum() * (2.0 * cell.h / _N_ZQ))
    return v_caps, v_cyl, n_abs


def _hold_body_volume(cell, k):
    """Rescale a skeleton cell's outline so its body holds K R_ref^3 at w = R_ref^2. The
    harmonics are normalised to unit volume over the whole SPHERE (make_boundary), but a capsule's
    cylinder sees only their equator, whose mean r_hat^2 is a draw of its own: at ROUGH 0.25 a
    smooth muscle cell held 16% and a cardiomyocyte 33% less than its volume before this (and the
    along-skeleton noise adds e^(2 rax^2) on average). The scale s solves s^3 V_caps + s^2 V_cyl
    = K R^3; a point-skeleton cell (V_cyl = 0, rax = 0) has s = 1 exactly, so it stays the star
    cell. Sets vol_a, vol_b (the w^(3/2) and w coefficients) for weight_for_volume."""
    v_caps, v_cyl, n_abs = _body_volume_model(cell)
    # the wobble's bound, with a margin for the directions between the samples
    cell.n_max = 1.2 * n_abs
    R3 = cell.r_ref ** 3
    if cell.h > 0.0 or cell.rax > 0.0:
        target = k * R3
        s = 1.0
        for _ in range(50):
            f = s ** 3 * v_caps + s * s * v_cyl - target
            df = 3.0 * s * s * v_caps + 2.0 * s * v_cyl
            ns = max(s - f / max(df, 1e-30), 0.5 * s)
            if abs(ns - s) <= 1e-12:
                s = ns
                break
            s = ns
        cell.r_unit = scene.Boundary(cell.r_unit.c, cell.r_unit.scale * s, cell.r_unit.L,
                                     cell.r_unit.l_min)
        cell.r_max *= s
        v_caps, v_cyl = v_caps * s ** 3, v_cyl * s * s
    cell.vol_a = v_caps / R3
    cell.vol_b = v_cyl / max(cell.r_ref ** 2, 1e-12)


def build_cell(seed, key, centre, rot, geom, procs, r_type, size, sh, sh2, offdir, offmag,
               target, key_target=None, um_per_vox=1.0, L=4, l_min=2):
    """One GrammarCell. `geom` is the cell's own CellGeometry (NUC_FRAC jittered, NUC_ELONG fitted:
    geometry.scene_v4.cell_geometry_v4), `procs` its type's CellProcesses (or None), r_type its
    type-mean R_ref (type_ref_radius) and `size` its (V_full / VOL)^(1/3): its processes scale by
    `size`, and its R_ref is size x r_type -- or, with processes, the radius whose body plus ITS
    OWN tree (not the type's reference trees) holds V_full = key_target (else target), so a cell
    whose frozen draws gave it long processes keeps its type's body and is simply bigger, instead
    of the partition thinning everything it has. sh, sh2, offdir, offmag are its cell-tape rows
    (body and nucleus harmonics, the nucleus's frozen side and spread draw); everything else it
    draws itself on the "shapes" stream under its structural `key`."""
    em, semi, skel = metric(geom.ELONG.v, geom.CAPS.v, geom.FLAT.v)
    r_unit = scene.make_boundary(coeff=sh, R=1.0, kappa=geom.ROUGH.v, beta=geom.BETA.v, L=L,
                                 l_min=l_min)
    dirs = scene.fit_directions()
    r_max = 1.05 * float(r_unit(dirs).max())
    v_full = float(target if key_target is None else key_target)

    def body(r_ref):
        h = r_ref * skel
        bend_k = float(geom.BEND.v) / (h + r_ref) if h > 0.0 else 0.0
        # ROUGH_AX faded in by the skeleton's share of the cell's half-length
        frac = h / (h + r_ref * semi[2]) if h > 0.0 else 0.0
        rax = float(geom.ROUGH_AX.v) * frac
        nw, nph = _noise(seed, key, r_ref, semi, geom.CORR.v)
        # n_max (the wobble's bound for boxes and the cost's cut) is set by _hold_body_volume
        # from its quadrature samples
        return dict(r_ref=r_ref, h=h, bend_k=bend_k, rax=rax, noise_w=nw, noise_p=nph,
                    n_max=0.0, r_short_um=r_ref * float(semi.min()))

    r_ref = float(size) * float(r_type)
    segs = grow_processes(seed, key, _knobs(procs), r_ref, size, r_ref * skel, semi)
    cell = GrammarCell(centre=np.asarray(centre, np.float64), rot=np.asarray(rot, np.float64),
                       semi=semi, r_unit=r_unit, r_max=r_max, segs=segs, target=float(target),
                       key_target=None if key_target is None else float(key_target),
                       **body(r_ref))
    k = body_coef(geom.ELONG.v, geom.CAPS.v, geom.FLAT.v)
    unit0 = (r_unit.scale, r_max)
    _hold_body_volume(cell, k)

    def outside(c):
        # what the processes add outside the (wobbled) body
        mid = (0.5 * (segs["p0"] + segs["p1"])) @ c.rot.T + c.centre[None, :]
        return segment_volume(segs, inside=body_cost(c, mid) <= c.r_ref * c.r_ref)
    if segs is not None:
        vp = outside(cell)
        r_ref = (max(v_full - vp, BODY_MIN * v_full) / k) ** (1.0 / 3.0)
        for f, v in body(r_ref).items():
            setattr(cell, f, v)
        cell.r_unit = scene.Boundary(cell.r_unit.c, unit0[0], cell.r_unit.L, cell.r_unit.l_min)
        cell.r_max = unit0[1]
        _hold_body_volume(cell, k)
        cell.v_proc = outside(cell)
    cell.nuclei = _nucleus(seed, key, cell, geom, sh, sh2, offdir, offmag, um_per_vox, L, l_min)
    return cell


def plain_cell(centre, rot, elong, r_unit, target, key_target=None):
    """A point-skeleton cell with no processes and no nucleus -- the grammar at its null, the star
    cell (rho / r_hat(u_hat))^2 of metric scene._stretch(elong) -- for tests and tools that pack
    shapes without a type. r_unit is a unit-volume scene.Boundary."""
    em, semi, _ = metric(elong, 0.0, 1.0)
    dirs = scene.fit_directions()
    return GrammarCell(centre=np.asarray(centre, np.float64), rot=np.asarray(rot, np.float64),
                       semi=semi, r_ref=float((float(target) / (4.0 / 3.0 * np.pi)) ** (1 / 3)),
                       h=0.0, bend_k=0.0, r_unit=r_unit,
                       r_max=1.05 * float(r_unit(dirs).max()), rax=0.0,
                       noise_w=np.zeros((N_MODES, 3)), noise_p=np.zeros(N_MODES), n_max=0.0,
                       target=float(target),
                       key_target=None if key_target is None else float(key_target),
                       nuclei=[], r_short_um=0.0)


def _noise_at(pts, nw, nph):
    return np.sqrt(2.0 / N_MODES) * np.cos(pts @ nw.T + nph[None, :]).sum(1)


# ---------------------------------------------------------------------------------------------
# cost kernels

@njit(cache=True, parallel=True, nogil=True, fastmath=True)
def _body_kernel(pts, centre, rot, semi, h, bend_k, c_sh, scale_sh, rax, nw, nph, r_ref, want_dir,
                 w_cut, n_max):
    """c_body at world points (P, 3), and (if want_dir) the un-stretched direction u_hat (P, 3)
    and rho / r_hat (P,). The skeleton projection is closed-form when straight and a polyline of
    N_SKEL points when bent. Where the cost without the along-skeleton wobble is beyond w_cut even
    at the wobble's largest (exp(2 rax n_max) of it), the wobble is not evaluated and the point
    gets that lower bound, which is above w_cut -- every caller drops such points, so the cost is
    exact wherever it can matter (w_cut <= 0: everywhere)."""
    P = pts.shape[0]
    cost = np.empty(P, np.float32)
    dirs = np.zeros((P if want_dir else 1, 3), np.float32)
    dn = np.zeros(P if want_dir else 1, np.float32)
    M = nw.shape[0]
    amp = np.sqrt(2.0 / M)
    sx, sy, sz = semi[0], semi[1], semi[2]
    for i in prange(P):
        dx = pts[i, 0] - centre[0]
        dy = pts[i, 1] - centre[1]
        dz = pts[i, 2] - centre[2]
        bx = dx * rot[0, 0] + dy * rot[1, 0] + dz * rot[2, 0]
        by = dx * rot[0, 1] + dy * rot[1, 1] + dz * rot[2, 1]
        bz = dx * rot[0, 2] + dy * rot[1, 2] + dz * rot[2, 2]
        qx = 0.0
        qz = 0.0
        if h > 0.0:
            if bend_k == 0.0:
                qz = min(max(bz, -h), h)
            else:
                best = 1e30
                for k in range(N_SKEL - 1):
                    za = -h + 2.0 * h * k / (N_SKEL - 1)
                    zb = -h + 2.0 * h * (k + 1) / (N_SKEL - 1)
                    xa = bend_k * za * za
                    xb = bend_k * zb * zb
                    ex = xb - xa
                    ez = zb - za
                    ll = ex * ex + ez * ez
                    t = ((bx - xa) * ex + (bz - za) * ez) / max(ll, 1e-30)
                    t = min(max(t, 0.0), 1.0)
                    px = xa + t * ex
                    pz = za + t * ez
                    dd = (bx - px) * (bx - px) + by * by + (bz - pz) * (bz - pz)
                    if dd < best:
                        best = dd
                        qx = px
                        qz = pz
        ux = (bx - qx) / sx
        uy = by / sy
        uz = (bz - qz) / sz
        rho = np.sqrt(ux * ux + uy * uy + uz * uz)
        inv = 1.0 / max(rho, 1e-6)
        hx = ux * inv
        hy = uy * inv
        hz = uz * inv
        r = scale_sh * np.exp(_sh_point(hx, hy, hz, c_sh))
        c = (rho / max(r, 1e-6)) ** 2
        skip = w_cut > 0.0 and c * np.exp(-2.0 * rax * n_max) > w_cut
        if skip:
            c = c * np.exp(-2.0 * rax * n_max)
        elif rax > 0.0:
            # the wobble is read on the reference surface along the ray, so it modulates the
            # radius like the harmonics do and stays smooth round the caps
            px = qx + r_ref * sx * hx
            py = r_ref * sy * hy
            pz = qz + r_ref * sz * hz
            n = 0.0
            for m in range(M):
                n += np.cos(nw[m, 0] * px + nw[m, 1] * py + nw[m, 2] * pz + nph[m])
            c *= np.exp(-2.0 * rax * amp * n)
        cost[i] = c
        if want_dir:
            dirs[i, 0] = hx
            dirs[i, 1] = hy
            dirs[i, 2] = hz
            dn[i] = rho / max(r, 1e-6)
    return cost, dirs, dn


@njit(cache=True, nogil=True)
def _seg_index(p0, p1, rad_cut, bucket):
    """A bucket grid over the segments' influence boxes (each segment's AABB grown by its cut-off
    radius): (lo (3,), dims (3,), offsets, members) -- CSR lists of the segments whose box
    touches each bucket, so a point looks only at its own bucket's list."""
    S = p0.shape[0]
    lo = np.empty(3)
    hi = np.empty(3)
    for a in range(3):
        lo[a] = 1e30
        hi[a] = -1e30
    for s in range(S):
        for a in range(3):
            lo[a] = min(lo[a], min(p0[s, a], p1[s, a]) - rad_cut[s])
            hi[a] = max(hi[a], max(p0[s, a], p1[s, a]) + rad_cut[s])
    dims = np.empty(3, np.int64)
    for a in range(3):
        dims[a] = max(int(np.ceil((hi[a] - lo[a]) / bucket)), 1)
    nb = dims[0] * dims[1] * dims[2]
    i0 = np.empty((S, 3), np.int64)
    i1 = np.empty((S, 3), np.int64)
    for s in range(S):
        for a in range(3):
            i0[s, a] = max(int((min(p0[s, a], p1[s, a]) - rad_cut[s] - lo[a]) / bucket), 0)
            i1[s, a] = min(int((max(p0[s, a], p1[s, a]) + rad_cut[s] - lo[a]) / bucket),
                           dims[a] - 1)
    count = np.zeros(nb + 1, np.int64)
    for s in range(S):
        for ia in range(i0[s, 0], i1[s, 0] + 1):
            for ib in range(i0[s, 1], i1[s, 1] + 1):
                for ic in range(i0[s, 2], i1[s, 2] + 1):
                    count[(ia * dims[1] + ib) * dims[2] + ic + 1] += 1
    for b in range(nb):
        count[b + 1] += count[b]
    members = np.empty(count[nb], np.int64)
    fill = count[:nb].copy()
    for s in range(S):
        for ia in range(i0[s, 0], i1[s, 0] + 1):
            for ib in range(i0[s, 1], i1[s, 1] + 1):
                for ic in range(i0[s, 2], i1[s, 2] + 1):
                    b = (ia * dims[1] + ib) * dims[2] + ic
                    members[fill[b]] = s
                    fill[b] += 1
    return lo, dims, count, members


@njit(cache=True, parallel=True, nogil=True)
def _proc_kernel(pts, centre, rot, p0, p1, ra, rb, r_ref, lo, dims, offs, members, bucket):
    """min over segments of dist^2 / (r(t*) / R_ref)^2 at world points (P, 3); +inf where no
    segment's influence box reaches (the cost there is above every weight asked for)."""
    P = pts.shape[0]
    cost = np.full(P, np.inf, np.float32)
    r2 = r_ref * r_ref
    for i in prange(P):
        dx = pts[i, 0] - centre[0]
        dy = pts[i, 1] - centre[1]
        dz = pts[i, 2] - centre[2]
        b0 = dx * rot[0, 0] + dy * rot[1, 0] + dz * rot[2, 0]
        b1 = dx * rot[0, 1] + dy * rot[1, 1] + dz * rot[2, 1]
        b2 = dx * rot[0, 2] + dy * rot[1, 2] + dz * rot[2, 2]
        ia = int(np.floor((b0 - lo[0]) / bucket))
        ib = int(np.floor((b1 - lo[1]) / bucket))
        ic = int(np.floor((b2 - lo[2]) / bucket))
        if ia < 0 or ib < 0 or ic < 0 or ia >= dims[0] or ib >= dims[1] or ic >= dims[2]:
            continue
        b = (ia * dims[1] + ib) * dims[2] + ic
        best = np.inf
        for q in range(offs[b], offs[b + 1]):
            s = members[q]
            ex = p1[s, 0] - p0[s, 0]
            ey = p1[s, 1] - p0[s, 1]
            ez = p1[s, 2] - p0[s, 2]
            ll = ex * ex + ey * ey + ez * ez
            t = ((b0 - p0[s, 0]) * ex + (b1 - p0[s, 1]) * ey + (b2 - p0[s, 2]) * ez) / max(ll, 1e-30)
            t = min(max(t, 0.0), 1.0)
            fx = b0 - p0[s, 0] - t * ex
            fy = b1 - p0[s, 1] - t * ey
            fz = b2 - p0[s, 2] - t * ez
            rr = ra[s] + t * (rb[s] - ra[s])
            if rr <= 0.0:
                continue
            c = (fx * fx + fy * fy + fz * fz) * r2 / (rr * rr)
            if c < best:
                best = c
        cost[i] = best
    return cost


def _flat_pts(pts):
    """(n, 3) contiguous float32 or float64 as given (no float64 copy of a float32 patch), and the
    leading shape."""
    p = np.asarray(pts)
    if p.dtype not in (np.float32, np.float64):
        p = p.astype(np.float64)
    return np.ascontiguousarray(p.reshape(-1, 3)), p.shape[:-1]


def body_cost(cell, pts, want_dir=False, w_cut=None):
    """c_body at world points (..., 3); with want_dir also (u_hat (..., 3), rho / r_hat (...)).
    With w_cut, exact wherever it is <= w_cut and some value > w_cut elsewhere (_body_kernel)."""
    flat, shp = _flat_pts(pts)
    c, d, dn = _body_kernel(flat, cell.centre, cell.rot, cell.semi, float(cell.h),
                            float(cell.bend_k), cell.r_unit.c, float(cell.r_unit.scale),
                            float(cell.rax), cell.noise_w, cell.noise_p, float(cell.r_ref),
                            bool(want_dir), -1.0 if w_cut is None else float(w_cut),
                            float(cell.n_max))
    if want_dir:
        return c.reshape(shp), d.reshape(shp + (3,)), dn.reshape(shp)
    return c.reshape(shp)


# bucket edge of the process index, um
_BUCKET_UM = 2.0


def _proc_index(cell, w_cut):
    """The cell's segment index for costs up to w_cut (cached on the cell per w_cut)."""
    cache = cell.__dict__.setdefault("_pidx", {})
    hit = cache.get(float(w_cut))
    if hit is None:
        s = cell.segs
        cut = np.sqrt(max(float(w_cut), 0.0)) * np.maximum(s["ra"], s["rb"]) / max(cell.r_ref, 1e-9)
        hit = _seg_index(s["p0"], s["p1"], cut.astype(np.float64), _BUCKET_UM)
        if len(cache) > 4:
            cache.clear()
        cache[float(w_cut)] = hit
    return hit


def proc_cost(cell, pts, w_cut):
    """min over the cell's process segments of dist^2 / (r / R_ref)^2 at world points, exact
    wherever it is <= w_cut and +inf where no segment reaches that far (None without
    processes)."""
    if cell.segs is None:
        return None
    flat, shp = _flat_pts(pts)
    lo, dims, offs, members = _proc_index(cell, w_cut)
    c = _proc_kernel(flat, cell.centre, cell.rot, cell.segs["p0"], cell.segs["p1"],
                     cell.segs["ra"], cell.segs["rb"], float(cell.r_ref), lo, dims, offs, members,
                     _BUCKET_UM)
    return c.reshape(shp)


def softmin(a, b, h):
    """-h log(exp(-a / h) + exp(-b / h)), stable, exactly a where b is +inf."""
    a = np.asarray(a, np.float32)
    if b is None:
        return a
    b = np.asarray(b, np.float32)
    m = np.minimum(a, b)
    gap = np.abs(a - b)
    gap = np.where(np.isfinite(gap), gap, np.float32(np.inf))
    return (m - np.float32(h) * np.log1p(np.exp(-gap / np.float32(max(h, 1e-12))))).astype(
        np.float32)


def cost(cell, pts, w_cut=None):
    """c_j(x) = softmin_h(c_body, min c_proc) at world points (..., 3). `w_cut` bounds where the
    process term is evaluated exactly (beyond it the cell is costlier than any weight asked for);
    None takes 16 x the cell's full-size weight, four times the widest candidate reach."""
    cb = body_cost(cell, pts, w_cut=w_cut)
    if cell.segs is None:
        return cb
    if w_cut is None:
        w_cut = 16.0 * weight_for_volume(cell, cell.key_target or cell.target)
    return softmin(cb, proc_cost(cell, pts, w_cut), cell.soft_h)


# ---------------------------------------------------------------------------------------------
# volumes, weights and boxes

def _slope_const(cell):
    """B in V(w) ~ A w^(3/2) + B w: the cylinder between the caps plus the processes, whose
    cross-sections both grow linearly in w (radius ~ sqrt(w))."""
    return cell.vol_b + cell.v_proc / max(cell.r_ref ** 2, 1e-12)


def weight_for_volume(cell, v):
    """The weight whose free shape holds volume v by the model V(w) = A w^(3/2) + B w (A, B the
    caps' and the cylinder's and processes' coefficients; exact for a point-skeleton cell without
    processes, A = 4 pi / 3, B = 0: the pre-Phase 4 (v / (4 pi / 3))^(2/3))."""
    v = max(float(v), 0.0)
    A = float(cell.vol_a)
    B = _slope_const(cell)
    x = (v / A) ** (1.0 / 3.0)
    if B <= 0.0:
        return x * x
    for _ in range(40):
        f = A * x ** 3 + B * x * x - v
        df = 3.0 * A * x * x + 2.0 * B * x
        nx = max(x - f / max(df, 1e-30), 0.5 * x)
        if abs(nx - x) <= 1e-10 * max(x, 1e-12):
            x = nx
            break
        x = nx
    return x * x


def free_slope(cells):
    """dV/dw of each cell's unconstrained free shape, as a function of the weights -- the solver's
    slope where a cell has no faces: 1.5 A sqrt(w) + B, 2 pi sqrt(w) for a plain point cell
    (geometry.partition.solve_weights)."""
    B = np.array([_slope_const(c) for c in cells], np.float64)

    A = np.array([float(c.vol_a) for c in cells], np.float64)

    def f(w):
        return 1.5 * A * np.sqrt(np.maximum(w, 1e-9)) + B
    return f


def _skeleton_points(cell):
    """The skeleton's polyline in body coordinates, (N_SKEL, 3) (one point when h = 0)."""
    if cell.h <= 0.0:
        return np.zeros((1, 3))
    z = np.linspace(-cell.h, cell.h, N_SKEL)
    return np.stack([cell.bend_k * z * z, 0.0 * z, z], 1)


def body_half_axes(cell, w):
    """Body-frame half extents of the ellipsoid swept along the skeleton at weight w (the wobble
    at its largest), um, (x, y, z)."""
    grow = np.exp(cell.rax * cell.n_max) if cell.rax > 0.0 else 1.0
    return cell.semi * np.sqrt(max(float(w), 0.0)) * cell.r_max * grow


def body_half_width(cell, w):
    """World half-widths (x, y, z) of the body's free shape {c_body <= w}: the skeleton's reach
    along each world axis plus the swept ellipsoid's."""
    R = cell.rot
    e = body_half_axes(cell, w)
    ell = np.sqrt(((R * e[None, :]) ** 2).sum(1))
    sk = np.abs(_skeleton_points(cell) @ R.T).max(0)
    return sk + ell


def proc_half_width(cell, w):
    """World half-widths (x, y, z) of the processes at weight w, about the centre (0 without)."""
    if cell.segs is None:
        return np.zeros(3)
    s = cell.segs
    rmax = float(np.maximum(s["ra"], s["rb"]).max()) * np.sqrt(max(float(w), 0.0)) / max(
        cell.r_ref, 1e-9)
    ends = np.concatenate([s["p0"], s["p1"]]) @ cell.rot.T
    return np.abs(ends).max(0) + rmax


def half_width(cell, w):
    """World half-widths (x, y, z) of the whole free shape {c <= w} (the soft union only adds
    inside the hull of body and processes, by at most a fillet)."""
    return np.maximum(body_half_width(cell, w), proc_half_width(cell, w))


def segment_boxes(cell, w):
    """Each process segment's world box at weight w about the cell's centre: (lo, hi) (S, 3), the
    segment's two ends +- its cut-off radius sqrt(w) r / R_ref (None without processes)."""
    if cell.segs is None:
        return None
    s = cell.segs
    cut = np.sqrt(max(float(w), 0.0)) * np.maximum(s["ra"], s["rb"]) / max(cell.r_ref, 1e-9)
    a = s["p0"] @ cell.rot.T
    b = s["p1"] @ cell.rot.T
    lo = np.minimum(a, b) - cut[:, None] + cell.centre[None, :]
    hi = np.maximum(a, b) + cut[:, None] + cell.centre[None, :]
    return lo, hi


# ---------------------------------------------------------------------------------------------
# the nucleus

def _ray_room(cell, z_ax, v):
    """How far the free shape at w = R_ref^2 reaches from the skeleton point at axial z_ax along the
    body-frame unit direction v (perpendicular to e1): R_ref r_hat(u_hat) e^(rax N) / |v / a|."""
    q = np.array([cell.bend_k * z_ax * z_ax, 0.0, z_ax])
    u = v / cell.semi
    nu = float(np.linalg.norm(u))
    uh = u / max(nu, 1e-12)
    r = float(cell.r_unit(uh[None, :])[0])
    grow = 1.0
    if cell.rax > 0.0:
        p = q + cell.r_ref * cell.semi * uh
        grow = float(np.exp(cell.rax * _noise_at(p[None, :], cell.noise_w, cell.noise_p)[0]))
    return cell.r_ref * r * grow / max(nu, 1e-12), q


def _nucleus(seed, key, cell, geom, sh, sh2, offdir, offmag, um_per_vox, L, l_min):
    """The nucleus as a list of components in BODY coordinates: ("ell", centre, frame, stretch,
    boundary) -- an outline in its own frame (columns the frame's x, y, z in body coordinates, z
    its long axis), u = frame^T (p - centre) / stretch, psi = |u| - boundary(u_hat) in um -- and
    ("cap", a, b, radius), a lobe's connector. Brief rules: see the module docstring."""
    nf = float(geom.NUC_FRAC.v)
    ne = float(geom.NUC_ELONG.v)
    nflat = float(geom.NUC_FLAT.v)
    r_n = nf * cell.r_ref * float(np.sqrt(cell.semi[0] * cell.semi[1]))
    cn = scene.mix_harmonics(sh, sh2, geom.NUC_CORR.v)
    unit = scene.make_boundary(coeff=cn, R=1.0, kappa=geom.NUC_ROUGH.v, beta=geom.NUC_BETA.v,
                               L=L, l_min=l_min)
    # the frozen side, perpendicular to e1 (body z): the nucleus is pushed radially, and the
    # flatter the cross-section the more toward its flat face (body y): (o_x a3, o_y a2) is the
    # frozen direction itself for a round one and +-e3 for a ribbon, so a flat endothelial
    # cell's nucleus lies against its face instead of being pushed out through its edge
    side = np.array([offdir[0] * cell.semi[1], offdir[1] * cell.semi[0], 0.0], float)
    side = side / np.linalg.norm(side) if np.linalg.norm(side) > 1e-9 else np.array([1.0, 0, 0])
    pos = float(geom.NUC_POS.v)
    pos_j = pos ** (POS_SPREAD ** (2.0 * float(offmag) - 1.0)) if pos > 0.0 else 0.0
    rim = float(geom.RIM.v) * float(um_per_vox)
    # the nucleus's own stretch along (radial, third, e1): NUC_ELONG along e1, NUC_FLAT against
    # the membrane; volume r_n^3 (x the outline's unit volume)
    stretch = np.array([ne ** (-1.0 / 3.0) * nflat ** (-0.5), ne ** (-1.0 / 3.0) * nflat ** 0.5,
                        ne ** (2.0 / 3.0)])
    n_count = int(round(float(geom.NUC_COUNT.v)))
    lobes = int(round(float(geom.LOBES.v)))
    zs = (np.linspace(-0.8, 0.8, n_count) * cell.h) if n_count > 1 else np.array(
        [float(geom.NUC_AX.v) * cell.h])
    r_lobe_dir = np.array([1.0, 0.0, 0.0])
    comps = []
    roll = 0.0
    if lobes > 1:
        # the plane the lobes' arc lies in, a frozen roll about the radial axis
        roll = float(rng_for(seed, "shapes", key, "lobes").uniform(0.0, 2.0 * np.pi))
    for i, z_ax in enumerate(zs):
        v = side if i % 2 == 0 else -side
        e3 = np.array([0.0, 0.0, 1.0])
        t = np.cross(e3, v)
        frame = np.stack([v, t, e3], 1)            # nucleus x = radial, y = third, z = e1
        reach, q = _ray_room(cell, float(z_ax), v)
        ext = r_n * stretch[0] * float(unit(r_lobe_dir[None, :])[0])
        room = reach - ext - rim
        c = q + pos_j * max(room, 0.0) * v
        if lobes <= 1:
            comps.append(("ell", c, frame, stretch * r_n, unit))
            continue
        # k lobes on an arc in the nucleus's (third, e1) plane, turned by a frozen roll about the
        # radial axis, joined by connectors
        rl_ = LOBE_R * r_n
        R_a = ARC_R * r_n
        dth = 2.0 * np.arcsin(min(LOBE_GAP * rl_ / R_a, 1.0))
        th = (np.arange(lobes) - (lobes - 1) / 2.0) * dth
        a_ = np.cos(roll) * t + np.sin(roll) * e3
        b_ = np.cross(v, a_)
        ctr = c - R_a * b_
        cs = [ctr + R_a * (np.cos(x) * b_ + np.sin(x) * a_) for x in th]
        for p in cs:
            comps.append(("ell", p, frame, np.full(3, rl_), unit))
        for p, q2 in zip(cs[:-1], cs[1:]):
            comps.append(("cap", p, q2, CONN_R * r_n))
    return comps


def nucleus_fields(cell, pts):
    """At world points (..., 3): psi_n (um; < 0 inside, the un-stretched distance to the envelope,
    the legacy convention) and nuc_r (the normalised radius of the component that is closest:
    0 at its centre, 1 on its envelope)."""
    flat, shp = _flat_pts(pts)
    b = (flat - cell.centre[None, :]) @ cell.rot
    psi = np.full(len(b), np.inf, np.float32)
    nr = np.full(len(b), np.inf, np.float32)
    for comp in cell.nuclei or []:
        if comp[0] == "ell":
            _, c, frame, st, unit = comp
            u = ((b - c[None, :]) @ frame) / (st[None, :] / float(np.cbrt(np.prod(st))))
            rho = np.sqrt((u * u).sum(1))
            uh = u / np.maximum(rho, 1e-9)[:, None]
            r = float(np.cbrt(np.prod(st))) * np.asarray(unit(uh), np.float64)
            p = (rho - r).astype(np.float32)
            q = (rho / np.maximum(r, 1e-9)).astype(np.float32)
        else:
            _, a, b2, rc = comp
            e = b2 - a
            t = np.clip(((b - a[None, :]) @ e) / max(float(e @ e), 1e-30), 0.0, 1.0)
            d = np.linalg.norm(b - a[None, :] - t[:, None] * e[None, :], axis=1)
            p = (d - rc).astype(np.float32)
            q = (d / max(rc, 1e-9)).astype(np.float32)
        take = p < psi
        psi = np.where(take, p, psi)
        nr = np.where(take, q, nr)
    return psi.reshape(shp), nr.reshape(shp)


def stamp(cell, pts, um_per_vox):
    """What the appearance pass reads of a cell at world points (..., 3) um, in the legacy
    scene.cell_fields keys: nuc (the nucleus, unclipped -- the caller clips it to the territory),
    psi_n (lateral voxels, as territory_tau's edge distance is), nuc_r, phi (the un-stretched
    direction from the skeleton, for marker polarity) and d (rho / r_hat of the body)."""
    _, phi, d = body_cost(cell, pts, want_dir=True)
    psi, nr = nucleus_fields(cell, pts)
    return dict(nuc=psi <= 0.0, psi_n=(psi / np.float32(um_per_vox)).astype(np.float32),
                nuc_r=nr, phi=phi, d=d)


# ---------------------------------------------------------------------------------------------
# isolated cells

def render_isolated(cell, spacing_um, target=None, pad_um=2.0, iters=50):
    """One cell alone on its own grid (isotropic or not: spacing_um = (sz, sy, sx)): the weight
    whose free shape holds `target` um^3 (default cell.target) by bisection on the voxel count --
    monotone in w -- and the cost field, the cell and nucleus masks and the grid's world points.
    Surfaces should be drawn as the level set {cost = w} of the returned field (sub-voxel), not
    of the mask: binary masks break thin processes into dots."""
    target = float(cell.target if target is None else target)
    sz, sy, sx = spacing_um
    dv = sz * sy * sx
    w_hi = 2.25 * weight_for_volume(cell, target)
    for _ in range(6):
        hw = half_width(cell, w_hi) + pad_um
        axes = [np.arange(-np.ceil(hw[a] / s), np.ceil(hw[a] / s) + 1) * s
                for a, s in ((2, sz), (1, sy), (0, sx))]
        Z, Y, X = np.meshgrid(*axes, indexing="ij")
        pts = (np.stack([X, Y, Z], -1) + cell.centre[None, None, None, :]).astype(np.float32)
        c = cost(cell, pts, w_cut=w_hi)
        if float((c <= w_hi).sum()) * dv >= target:
            break
        w_hi *= 2.0
    lo, hi = 0.0, w_hi
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if float((c <= mid).sum()) * dv < target:
            lo = mid
        else:
            hi = mid
    w = 0.5 * (lo + hi)
    psi, _ = nucleus_fields(cell, pts)
    m = c <= w
    return dict(cost=c, w=w, cell=m, nuc=(psi <= 0.0) & m, pts=pts, spacing=(sz, sy, sx),
                volume=float(m.sum()) * dv)


# ---------------------------------------------------------------------------------------------
# the archetype library

def archetype(name):
    """(CellGeometry, CellProcesses or None, R_ref um, VOL um^3) of a config.ARCHETYPES entry: the
    brief's defaults (config.ARCHETYPE_BASE) under the entry's knobs, ROUGH_AX following ROUGH as
    the brief's default does, and VOL from R by the grammar (type_volume)."""
    import config as cfg
    from parameter import CellGeometry, CellProcesses
    a = cfg.ARCHETYPES[name]
    kw = dict(cfg.ARCHETYPE_BASE, **a.get("geom", {}))
    kw.setdefault("ROUGH_AX", kw.get("ROUGH", CellGeometry().ROUGH.v))
    geom = CellGeometry(**kw)
    procs = None
    if a.get("procs"):
        pk = dict(a["procs"])
        if "LEAD_DIR" in pk:
            pk["LEAD_DIR"] = tuple(float(x) for x in pk["LEAD_DIR"])
        procs = CellProcesses(**pk)
    r = float(a["R"])
    return geom, procs, r, type_volume(geom, procs, r)


def archetype_cell_type(name, expression=None, vol_cv=0.2, placement=None):
    """A CellType of the archetype `name`: its geometry and processes, its VOL from the grammar
    (CellShape), the given Expression and Placement."""
    from parameter import CellShape, CellType
    geom, procs, r, vol = archetype(name)
    return CellType(name=name, Geometry=geom, Expression=dict(expression or {}),
                    Shape=CellShape(VOL=vol, VOL_CV=vol_cv), Placement=placement,
                    Processes=procs)
