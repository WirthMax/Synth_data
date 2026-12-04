import dataclasses
import re
from dataclasses import dataclass, field

import config as cfg
import ipywidgets as W
import numpy as np
from render import _filtered
from scipy.special import ndtri

PIN_DEGENERATE = cfg.PIN_DEGENERATE
PIN_GROUNDED = cfg.PIN_GROUNDED
PIN = cfg.PIN
KEEP = cfg.KEEP
DAPI_NAME = cfg.DAPI_NAME
DAPI_DYE = cfg.DAPI_DYE
NUCLEAR_TAU_MAX = cfg.NUCLEAR_TAU_MAX


@dataclass(frozen=True)
class P:
    """One scalar parameter plus the metadata that decides what may be done to it."""

    lo: float | None = None
    hi: float | None = None
    Step: float | None = None
    v: float | None = None
    name: str = None  # Name of the variable
    tf: str = "linear"  # "linear" or "log" interpolation inside [lo, hi]
    note: str = ""
    comment: str = ""

    def __post_init__(self):
        if self.lo is None or self.hi is None:
            raise ValueError(f"a fitted parameter needs bounds: {self}")
        if self.tf == "log" and self.lo <= 0:
            raise ValueError(f"log transform needs lo > 0: {self}")

    def return_Slider(self):
        """Return a Floatslider that can be used to adjust this parameter
        in an interactive plot"""

        return W.FloatSlider(
            min=self.lo,
            max=self.hi,
            step=self.Step,
            value=self.v,
            description=self.note,
            continuous_update=False,
        )


def _as_p(default, value, where):
    """A bare number -> the declared `P` with only its value replaced.

    The RANGE belongs to the class and is a hard boundary, so anything outside it raises here
    """
    if isinstance(value, P):
        return value
    v = float(value)
    if not (default.lo <= v <= default.hi):
        raise ValueError(
            f"{where} = {v} is outside its declared range "
            f"[{default.lo}, {default.hi}]  ({default.comment or default.name})"
        )
    return dataclasses.replace(default, v=v)


def _log_ok(p):
    return p.tf == "log" and p.lo > 0 and p.hi > 0


def to_u(p, v=None):
    """value -> u in [0, 1]."""
    v = p.v if v is None else v
    if _log_ok(p):
        lo, hi, v = np.log(p.lo), np.log(p.hi), np.log(max(float(v), 1e-300))
    else:
        lo, hi, v = p.lo, p.hi, float(v)
    span = hi - lo
    return 0.5 if abs(span) < 1e-300 else float((v - lo) / span)


def from_u(p, u):
    """u in [0, 1] -> value. Clipped, because ParamHolder treats the bounds as hard."""
    u = float(np.clip(u, 0.0, 1.0))
    if _log_ok(p):
        return float(np.exp(np.log(p.lo) + u * (np.log(p.hi) - np.log(p.lo))))
    return float(p.lo + u * (p.hi - p.lo))


def narrow(p, lo, hi, v=None):
    """A copy of p with tighter bounds, and its value pulled inside them."""
    lo, hi = float(lo), float(hi)
    v = p.v if v is None else v
    return dataclasses.replace(p, lo=lo, hi=hi, v=float(np.clip(v, lo, hi)))


def make_nuclear(comp, mu=(-0.85, -0.15), width=(0.25, 0.85)):
    """Force a noise component to live inside the nucleus, by bounds."""
    comp.mu = narrow(comp.mu, mu[0], min(mu[1], NUCLEAR_TAU_MAX), -0.55)
    comp.width = narrow(comp.width, width[0], width[1], 0.55)
    return comp


def dapi_marker(components=None, amp=(1.4, 2.6), strength=(0.6, 1.6), name=DAPI_NAME):
    comps = (
        components
        if components is not None
        else [
            ClusterNoise(
                w=0.8,
                s=1.2,
                mu=-0.55,
                width=0.55,
                sharp=4.0,
                scale=0.30,
                clust=1.2,
                fill=0.45,
                soft=0.30,
            ),
            BlobNoise(w=0.5, s=1.1, mu=-0.60, width=0.65, sharp=3.0, scale=0.40),
        ]
    )
    for c in comps:
        make_nuclear(c)
        c.s = narrow(c.s, strength[0], strength[1], float(np.clip(c.s.v, *strength)))
    m = PanelMarker(
        name=name,
        fluorophore=DAPI_DYE,
        noise_components=comps,
        polarity=P(-2, 2, 0.1, 0.0, "polarity"),
    )
    m.amp = narrow(m.amp, amp[0], amp[1], float(np.clip(m.amp.v, *amp)))
    m.artifact_affinity = narrow(m.artifact_affinity, 0.0, 0.0, 0.0)
    return m


class ParamHolder:
    """Mixin: any field declared with a `P` default may be set with a plain number.

        ClusterNoise(w=.80, fill=.22)      instead of
        ClusterNoise(w=P(0, 1, .05, .80, "weight"), fill=P(.02, 1, .02, .22, "fill frac"))

    The bounds, step, name and comment all come from the class declaration, so an instance only
    ever says WHAT THIS ONE IS -- and cannot silently widen a range by restating it wrongly.
    Passing a `P` explicitly still works if you genuinely need different bounds.
    """

    def __post_init__(self):
        for f in dataclasses.fields(self):
            default, cur = f.default, getattr(self, f.name)
            where = f"{type(self).__name__}.{f.name}"
            if isinstance(default, P):
                if not isinstance(cur, P):
                    setattr(self, f.name, _as_p(default, cur, where))
            elif (
                isinstance(default, tuple)
                and default
                and all(isinstance(x, P) for x in default)
            ):
                setattr(
                    self,
                    f.name,
                    tuple(
                        _as_p(d, c, f"{where}[{i}]")
                        for i, (d, c) in enumerate(zip(default, cur))
                    ),
                )


# 2. Component Dataclasses
@dataclass
class CellGeometry(ParamHolder):
    RADIUS: P = P(
        4.0,
        48.0,
        0.5,
        24.0,
        "radius",
        note="radius",
        comment="equivalent-sphere radius; volume is normalised to (4/3)pi R^3 whatever the roughness.",
    )
    ROUGH: P = P(
        0.0,
        0.50,
        0.01,
        0.25,
        "rough",
        note="rough",
        comment="SD of log-radius: 0.25 ~ +-25% radial wobble. Orthogonal to radius and beta.",
    )
    BETA: P = P(
        0.5,
        4.0,
        0.1,
        1.9,
        "beta",
        note="beta",
        comment="spectral tilt at FIXED total amplitude. Large -> a few fat lobes; "
        "small -> finer crenulation. Does NOT change how rough the cell is.",
    )
    ELONG: P = P(
        0.1,
        15.0,
        0.05,
        1.6,
        "elong",
        note="elong",
        comment="volume-preserving aspect ratio, LONG : SHORT. >1 prolate (rod), 1 = sphere, "
        "<1 oblate. The semi-axes are R x elong^(2/3) along and R x elong^(-1/3) across, so 5 is a "
        "cell 2.9 R long and 0.58 R wide (a cardiomyocyte), 10 is 4.6 R x 0.46 R; 0.15 is a disc "
        "0.56 R thick and 3.8 R across (a flat endothelial or mesothelial cell, its body axis the "
        "disc normal). RENAMED MEANING 2026-11-16: the stretch used to be (elong, elong^-1/2), i.e. "
        "a true ratio of elong^1.5 -- an old ELONG of 7 is 18.5 in these units. See scene._stretch. "
        "Lower bound 0.3 -> 0.1 on 2026-11-30 so a lining can be one line of flat cells; theta "
        "keeps the legacy bounds (config.LEGACY_GEOM_BOUNDS) and the wide prior its own range. "
        "In the v4 shape grammar (geometry.shape) ELONG is the FREE SHAPE's long:short ratio, "
        "split by CAPS between the metric and a skeleton.",
    )
    # the v4 shape grammar's body knobs (geometry.shape; brief Stage 1b). All 0 / 1 is the plain
    # star-shaped ellipsoid above, bit for bit the cost the partition used before Phase 4
    CAPS: P = P(
        0.0, 1.0, 0.05, 0.0, "caps", note="caps",
        comment="how ELONG is made: 0 an ellipsoid (the metric carries all of it, round tapering "
        "ends), 1 a capsule (a segment skeleton carries it, constant cross-section and blunt "
        "ends: a myocyte). The metric takes ELONG^(1 - CAPS), the skeleton the rest, so the free "
        "shape stays ELONG:1 whatever CAPS is. Ignored for ELONG <= 1 (a disc cannot be a "
        "capsule). Orthogonal to ELONG and to size.",
    )
    FLAT: P = P(
        1.0, 8.0, 0.1, 1.0, "flat", note="flat",
        comment="middle : short axis of the cross-section (body x : body y), volume-preserving: "
        "1 a round cross-section, 7 a ribbon 7x wider than thick (an endothelial cell; a "
        "fibroblast ~1.8). The short axis is body y, so a flat cell's ROLL decides which way its "
        "face points.",
    )
    BEND: P = P(
        0.0, 0.5, 0.01, 0.0, "bend", note="bend",
        comment="curvature of the skeleton: it is offset along body x by BEND z^2 / (h_skel + "
        "R_ref), so 0.15 bows a myocyte's ends ~1 um off its axis. Only acts with a skeleton "
        "(CAPS > 0 and ELONG > 1).",
    )
    CORR: P = P(
        0.2, 1.0, 0.05, 0.5, "corr", note="corr",
        comment="correlation length of the along-skeleton wobble, in units of the cell's reference "
        "radius: 0.2 a beaded, knobbly rod, 1 slow swellings over a cell width.",
    )
    ROUGH_AX: P = P(
        0.0, 0.5, 0.01, 0.25, "rough_ax", note="rough ax",
        comment="SD of log-radius of the along-skeleton wobble (same units as ROUGH; the brief's "
        "default is ROUGH, so set the two together). The harmonics of ROUGH vary only round a "
        "long cell's circumference; this adds variation along it. Faded in by the skeleton's "
        "share of the cell's length, h_skel / (h_skel + R_ref a1), so a point-skeleton cell has "
        "none and CAPS 0 -> 0.01 does not switch it on in one step.",
    )

    # 2) NUCLEUS
    NUC_FRAC: P = P(
        0.02,
        0.90,
        0.01,
        0.25,
        "nuc_frac",
        note="nuc frac",
        comment="nucleus : cell radius. In the v4 shape grammar the nucleus's radius is NUC_FRAC x "
        "the cell's CROSS-SECTION radius R_ref sqrt(a2 a3) (geometry.shape), so a round cell's "
        "nucleus holds NUC_FRAC^3 of its volume and a long one's proportionally less: 0.86 a "
        "lymphocyte, 0.45 a myocyte (a nucleus a quarter of its width), 0.12 an adipocyte. Class "
        "bounds 0.10-0.80 -> 0.02-0.90 on 2026-12-04 (brief); theta and the wide prior keep the "
        "legacy bounds (config.LEGACY_GEOM_BOUNDS).",
    )
    NUC_ROUGH: P = P(
        0.0,
        0.50,
        0.01,
        0.50,
        "nuc_rough",
        note="nuc rough",
        comment="nuclear log-radius SD. Orthogonal to radius and beta.",
    )
    NUC_BETA: P = P(
        0.5,
        6.0,
        0.1,
        3.2,
        "nuc_beta",
        note="nuc beta",
        comment="nuclear spectral tilt. Large -> a few fat lobes; small -> finer crenulation.",
    )
    NUC_ELONG: P = P(
        0.1,
        5.0,
        0.05,
        1.6,
        "nuc_elong",
        note="nuc elong",
        comment="volume-preserving aspect ratio (long : short) of the nucleus, along the "
        "CELL's long axis. The value actually used is clamped per cell to what fits inside the "
        "stretched cell (scene.nuc_elong_fit): free at small NUC_FRAC, forced toward the cell's "
        "own ELONG as the nucleus fills it. Lower bound 0.3 -> 0.1 on 2026-11-30 with ELONG's, so "
        "a flat cell's nucleus can be flat enough to fit; theta and the wide prior keep the legacy "
        "bounds (config.LEGACY_GEOM_BOUNDS).",
    )
    NUC_CORR: P = P(
        0.0,
        1.0,
        0.05,
        0.40,
        "nuc_corr",
        note="nuc corr",
        comment="how much the nuclear outline mirrors the cell's",
    )
    NUC_POS: P = P(
        0.0,
        1.0,
        0.05,
        1.0,
        "nuc_pos",
        note="nuc pos",
        comment="radial position of the nucleus, as a share of the room between the skeleton and "
        "the membrane toward a frozen side (geometry.shape). Each cell takes NUC_POS^(3^(2u-1)) "
        "with its own frozen u, so a type's nuclei scatter about NUC_POS -- 0.5 spreads them "
        "from 0.13 to 0.79 of the room -- and the spread closes at both ends: 0 is every nucleus "
        "on the skeleton (trivially recoverable), 1 every nucleus against the membrane (an "
        "adipocyte, a skeletal muscle fibre). REPLACES NUC_OFFSET (2026-12-04, Max), which "
        "scaled a uniform per-cell magnitude and so could never put all of a type's nuclei on "
        "the membrane.",
    )
    NUC_AX: P = P(
        -1.0, 1.0, 0.05, 0.0, "nuc_ax", note="nuc ax",
        comment="axial position of the nucleus along the skeleton, as a share of its half-length: "
        "-0.55 a basal nucleus in a columnar cell. No effect on a point-skeleton cell.",
    )
    NUC_FLAT: P = P(
        1.0, 6.0, 0.1, 1.0, "nuc_flat", note="nuc flat",
        comment="flattening of the nucleus against the membrane it is pushed toward: its radial "
        "axis x NUC_FLAT^(-1/2), the third axis x NUC_FLAT^(1/2), volume kept. 5 is the crescent "
        "of an adipocyte's nucleus, 1 none.",
    )
    LOBES: P = P(
        1.0, 4.0, 1.0, 1.0, "lobes", note="lobes",
        comment="number of nuclear lobes, rounded: k > 1 puts k spheres of 0.55 x the nuclear "
        "radius on an arc, joined by connectors of 0.22 x it (a neutrophil 3, a megakaryocyte 4). "
        "A lobe appearing is a discrete event (allowed by the brief's invariant 4).",
    )
    NUC_COUNT: P = P(
        1.0, 8.0, 1.0, 1.0, "nuc_count", note="nuc count",
        comment="number of nuclei, rounded: n > 1 spaces them along the skeleton at linspace(-0.8, "
        "0.8) x its half-length on alternating sides (skeletal muscle 5, a binucleate myocyte 2). "
        "Discrete, like LOBES.",
    )
    RIM: P = P(
        0.0,
        8.0,
        0.5,
        0.0,
        "rim",
        note="rim",
        comment="minimum cytoplasm between nuclear and plasma membrane, in lateral voxels.",
    )

    # 3) ORIENTATION   (ZYZ: polar+azim aim the long axis, roll spins about it)
    POLAR_DEG: P = P(0.0, 180.0, 5.0, 65.0, "polar_deg", note="polar")
    AZIM_DEG: P = P(0.0, 360.0, 5.0, 25.0, "azim_deg", note="azim")
    ROLL_DEG: P = P(0.0, 360.0, 5.0, 0.0, "roll_deg", note="roll")

    ALIGN: P = P(
        0.0,
        1.0,
        0.05,
        0.0,
        "align",
        note="align",
        comment="how strongly this cell type turns to follow the director, 0 = ignores it \
        entirely, 1 = follows it as far as the field's local coherence allows.",
    )

@dataclass
class BaseNoise(ParamHolder):
    """Base class containing the parameters shared by ALL noise types."""

    scope: str = "base"  # Will be overwritten by subclasses
    w: P = P(0, 1, 0.05, 0.50, "weight")
    s: P = P(0, 2, 0.05, 1.00, "strength")
    mu: P = P(-1, 1, 0.05, -0.50, "mu")
    width: P = P(0.05, 1.5, 0.05, 0.60, "width")
    sharp: P = P(0.5, 10, 0.5, 4.0, "sharp")

    def field_fct(self, ctx):
        raise NotImplementedError(f"{type(self).__name__} defines no field_fct")


@dataclass
class FlatNoise(BaseNoise):
    """No spatial texture at all, used for the fussel that binds uniformly"""

    scope: str = "flat"

    def field_fct(self, ctx):
        return np.ones(ctx.noise.shape, np.float32)


@dataclass
class BlobNoise(BaseNoise):
    scope: str = "blob"
    scale: P = P(0.1, 3, 0.05, 0.40, "grain um")

    def field_fct(self, ctx):
        H = np.exp(-2 * np.pi**2 * ctx.px(self.scale) ** 2 * ctx.f2)
        return np.exp(self.s.v * _filtered(ctx.noise, H))


@dataclass
class ClusterNoise(BaseNoise):
    scope: str = "cluster"
    scale: P = P(0.1, 1.5, 0.05, 0.30, "speckle um")
    clust: P = P(0.5, 8, 0.1, 1.40, "cluster um")
    fill: P = P(0.02, 1, 0.02, 0.35, "fill frac")
    soft: P = P(0.05, 1, 0.05, 0.30, "gate soft")

    def field_fct(self, ctx):
        fine = _filtered(
            ctx.noise, np.exp(-2 * np.pi**2 * ctx.px(self.scale) ** 2 * ctx.f2)
        )
        coarse = _filtered(
            ctx.gate, np.exp(-2 * np.pi**2 * ctx.px(self.clust) ** 2 * ctx.f2)
        )
        fill = float(np.clip(self.fill.v, 1e-3, 1 - 1e-3))
        soft = max(float(self.soft.v), 1e-3)
        # ndtri(1-fill) is the exact Gaussian quantile, so `fill` IS the occupied fraction
        gate = 1.0 / (1.0 + np.exp(-(coarse - ndtri(1.0 - fill)) / soft))
        return (gate * np.exp(self.s.v * fine)).astype(np.float32)


@dataclass
class NetworkNoise(BaseNoise):
    scope: str = "network"
    scale: P = P(0.2, 3, 0.05, 0.70, "mesh um")
    coherence: P = P(0.05, 1, 0.05, 0.30, "coherence")

    def field_fct(self, ctx):
        f0 = 1.0 / ctx.px(self.scale)
        sf = f0 / max(float(self.coherence.v), 1e-3)
        H = np.exp(-((np.sqrt(ctx.f2) - f0) ** 2) / (2 * sf**2))
        return np.exp(self.s.v * _filtered(ctx.noise, H))


@dataclass
class FibreNoise(BaseNoise):
    scope: str = "fibre"
    sharp: P = P(0.5, 10, 0.5, 4.0, "sharp")
    lam: P = P(0.1, 1.5, 0.05, 0.25, "thickness um")
    length: P = P(1, 20, 0.5, 6.0, "length um")

    def field_fct(self, ctx):
        H = np.exp(
            -2
            * np.pi**2
            * (
                ctx.px(self.lam) ** 2 * ctx.fperp2
                + ctx.px(self.length) ** 2 * ctx.fpar2
            )
        )
        return np.exp(self.s.v * _filtered(ctx.noise, H))


@dataclass
class SheetNoise(BaseNoise):
    scope: str = "sheet"
    lam: P = P(0.5, 5, 0.1, 1.90, "band period um")
    coherence: P = P(0.05, 1, 0.05, 0.35, "coherence")
    length: P = P(1.0, 20.0, 0.5, 6.0, "across um")

    def field_fct(self, ctx):
        f0 = 1.0 / ctx.px(self.lam)
        sf = f0 / max(float(self.coherence.v), 1e-3)
        H = np.exp(-((np.sqrt(ctx.fpar2) - f0) ** 2) / (2 * sf**2)) * np.exp(
            -2 * np.pi**2 * ctx.px(self.length) ** 2 * ctx.fperp2
        )
        return np.exp(self.s.v * _filtered(ctx.noise, H))


@dataclass
class PanelMarker(ParamHolder):
    name: str = "Unnamed Marker"
    fluorophore: str = "FITC"
    amp: P = P(
        0.1,
        3,
        0.1,
        2.0,
        "amp",
        comment="mean intensity inside a cell expressing this marker at level 1. "
        "amp x level x E_PER_UNIT = photons per cell.",
    )
    polarity: P = P(
        -2,
        2,
        0.1,
        0.0,
        "polarity",
        comment="von Mises-Fisher lobe strength along pol_dir. 0 = isotropic.",
    )
    pol_dir: tuple[P, P, P] = (
        P(-np.pi, np.pi, 0.1, 0.0, "pol dir x"),
        P(-np.pi, np.pi, 0.1, 1.0, "pol dir y"),
        P(-np.pi, np.pi, 0.1, 2.0, "pol dir z"),
    )
    # A list to hold any combination of noise components
    noise_components: list[BaseNoise] = field(default_factory=list)

    artifact_affinity: P = P(
        0.0,
        2.0,
        0.05,
        0.6,
        "artifact affinity",
        note="art aff",
        comment="how strongly this marker's antibody binds artifacts",
    )
    cell_cv: P = P(
        0.0,
        1.2,
        0.05,
        0.0,
        "cell cv",
        note="cell cv",
        comment="cell-to-cell spread of this marker WITHIN one type: each expressing cell's level "
        "is multiplied by exp(cv x z - cv^2 / 2) on a frozen per-(cell, channel) normal draw, so "
        "the type's LEVEL stays its mean brightness and only the scatter around it grows. 0.3 is "
        "+-30% between neighbours of one type; 0.8 spans about 10x (5-95%), which is what real "
        "nuclei show in one DAPI tile. 0 = every cell of a type exactly as bright as the next "
        "(the generator before 2026-11-16), exp(0) = 1 exactly. Not fitted: nuisance.",
    )
    tissue_bg: P = P(
        0.0,
        1000.0,
        0.05,
        0.0,
        "tissue bg",
        note="tissue bg",
        comment="brightness of the light this channel picks up from ALL tissue, expressing or "
        "not, in the same units as an expression level (x E_PER_UNIT = e- per px of solid "
        "tissue). It stands for everything the blank cycle does NOT remove -- nonspecific "
        "antibody binding plus the unsubtracted share of tissue autofluorescence -- which after "
        "backsub are indistinguishable, so they are one knob. It is projected through the same "
        "PSF as the markers and textured by Detector.TBG_TEX_*, so it follows the cells. 0 = the "
        "old generator (a non-expressed channel is pure clipped read noise: ~50 ADU levels and "
        "~70% zeros inside tissue, against 0-9% zeros on the real staged slide). 3 ~ 180 ADU in "
        "solid tissue, the median real backsub channel. On DAPI this is the blue tissue "
        "autofluorescence that makes real myocardium DAPI read 0.6-0.7 off/on-nucleus. Not "
        "fitted: orthogonal to expression, which adds on top only in expressing cells. The bound "
        "was 60 until 2026-11-16; it is 1000 because the counterstain's background is drawn as a "
        "fraction of the stain (config.DAPI_CONTRAST), and the stain now reaches 800.",
    )

    def __post_init__(self):
        super().__post_init__()
        for noise in self.noise_components:
            assert isinstance(noise, BaseNoise), (
                f"This noise: {type(noise)} is not defined!"
            )


@dataclass
class MarkerPanel:
    """Every marker imaged in one experiment. Shared by all cell types in the image."""

    Markers: dict[str, PanelMarker] = field(default_factory=dict)

    def __post_init__(self):
        # an empty panel is "not configured yet", not an error
        if not self.Markers:
            return
        d = self.Markers.get(DAPI_NAME)
        if d is None:
            raise ValueError(
                f"every panel needs a {DAPI_NAME!r} marker.\
                    Build one with parameter.dapi_marker()."
            )
        if d.fluorophore != DAPI_DYE:
            raise ValueError(
                f"{DAPI_NAME} must use the {DAPI_DYE!r} dye, got {d.fluorophore!r}"
            )
        clash = [
            n
            for n, m in self.Markers.items()
            if n != DAPI_NAME and m.fluorophore == DAPI_DYE
        ]
        if clash:
            raise ValueError(
                f"{DAPI_DYE!r} is reserved for {DAPI_NAME}; also used by {clash}"
            )
        bad = [c.scope for c in d.noise_components if c.mu.hi > NUCLEAR_TAU_MAX]
        if bad:
            raise ValueError(
                f"{DAPI_NAME} must be nuclear: every component needs mu.hi <= "
                f"{NUCLEAR_TAU_MAX} (tau is -1 at the nucleus centre, 0 at the envelope, "
                f"+1 at the membrane). Offending components: {bad}. Use dapi_marker(), which "
                f"narrows the bounds so no prior draw or fit can leave the nucleus."
            )

    @property
    def dapi(self):
        return self.Markers.get(DAPI_NAME)

    @property
    def names(self):
        return list(self.Markers)

    @property
    def fluorophores(self):
        """marker name -> dye, the mapping the optics and the detector need."""
        return {k: m.fluorophore for k, m in self.Markers.items()}

    def n_pools(self):
        """Pools the tape must hold: ONE PER (marker, component) pair, not per component.

        Each marker gets its own consecutive block, so two markers using the same noise kind
        still draw independent frozen fields.
        """
        return sum(len(m.noise_components) for m in self.Markers.values())


AFFINITY_P = P(
    -4.0,
    4.0,
    0.1,
    0.0,
    "affinity",
    note="affinity",
    comment="log-weight for this cell type's preference for a named tissue feature, keyed by \
        FEATURE NAME: \n\
            'S' is orientation coherence (a duct wall, an aligned stroma), \n\
            'ring' is the lumen wall an epithelium lines. \n\
            +2 is a 7x enrichment where the feature is high, -4 effectively excludes it.",
)


@dataclass
class CellShape(ParamHolder):
    """A type's size the v4 way: SIZE IS A VOLUME, and the partition gives every cell exactly the
    volume it was dealt (v4 brief, Stage 1b). It replaces CellGeometry.RADIUS as the size. The
    shape grammar's body and nucleus knobs live on CellGeometry beside ELONG and NUC_FRAC, its
    processes on CellProcesses. A type without one gets VOL from its RADIUS
    (geometry.seeding.type_volumes)."""

    VOL: P = P(30.0, 1.8e6, 1.0, 1000.0, "vol", tf="log", note="vol um3",
               comment="mean cell volume in um^3 (equivalent-sphere radius 1.9-75 um): 200 a "
                       "lymphocyte, 1e4 a cardiomyocyte cross-section chunk, 1e6 an adipocyte. "
                       "The cell count FOLLOWS from it: N = PACK |C| / sum_t pi_t VOL_t. Upper "
                       "bound raised from the brief's 3e5 on 2026-11-27 so 150 um adipocytes fit.")
    VOL_CV: P = P(0.05, 0.5, 0.01, 0.2, "vol cv", note="vol cv",
                  comment="per-cell volume CV: V = VOL exp(sigma z - sigma^2 / 2), sigma = "
                          "sqrt(log(1 + CV^2)), so the mean stays VOL. 0.2 ~ +-20% between "
                          "cells of a type. Orthogonal to VOL.")


@dataclass
class CellProcesses(ParamHolder):
    """A type's processes: dendrites, a fibroblast's two tails, a macrophage's pseudopods, a
    branched myocyte's side arm (v4 brief, Stage 1b; geometry.shape grows them). Each cell grows
    up to 12 primary processes as persistent walks from its body, branching as it goes, every draw
    addressed by (cell, branch path, step) so changing BRANCH or N_PROC leaves every branch that
    exists in both settings exactly where it was. A process is a chain of 1 um tapered segments;
    its cost is the distance to the chain over its local radius, soft-unioned with the body.

    LENGTHS SCALE WITH THE CELL: ARBOR, PROC_W and PERSIST are the type-mean cell's, and a cell of
    volume V carries them x (V / VOL)^(1/3) -- the same tree scaled -- so a cell 20% smaller than
    its type's mean has processes 7% shorter and thinner. (Not in the brief: absolute lengths
    would hand a small cell's whole volume to its processes.)

    None on a CellType is no processes at all, exactly the same cell as N_PROC 0."""

    N_PROC: P = P(0.0, 12.0, 0.1, 0.0, "n_proc", note="n proc",
                  comment="expected number of primary processes: the j-th fades in (radius x 0 "
                          "-> 1) between N_PROC = j and j + 1, so 0 is none, 2.5 two processes and "
                          "a half-thick third.")
    ARBOR: P = P(3.0, 150.0, 1.0, 20.0, "arbor", tf="log", note="arbor um",
                 comment="length of a primary process, um, before its frozen spread exp(0.3 z): "
                         "9 a macrophage's pseudopod, 70 a Purkinje cell's dendrite.")
    BRANCH: P = P(0.0, 0.12, 0.005, 0.0, "branch", note="branch /um",
                  comment="branching probability per um of process (to depth 4, never in a "
                          "branch's last 15%): 0.035 a pyramidal cell's sparse tree, 0.11 a "
                          "Purkinje fan. A child turns 35 deg about a frozen axis, runs 0.85 of "
                          "what its parent had left at 0.8 of its radius. A branch appearing is a "
                          "discrete event (brief invariant 4).")
    PROC_W: P = P(0.3, 7.0, 0.05, 1.0, "proc_w", tf="log", note="proc w um",
                  comment="radius of a primary process at its root, um: 0.7 microglia, 2.4 a "
                          "macrophage's pseudopod, 6 a branched myocyte's arm.")
    TAPER: P = P(0.0, 2.5, 0.05, 1.0, "taper", note="taper",
                 comment="radius decay along a process, r(s) = PROC_W exp(-TAPER s / L), floored at "
                         "0.4 um: 0 a cylinder, 1 ends at 37% of its root width.")
    PERSIST: P = P(8.0, 400.0, 1.0, 40.0, "persist", tf="log", note="persist um",
                   comment="persistence length of a process's walk, um: 14 a wandering "
                           "pseudopod, 400 straight. Each 1 um step turns by sqrt(2 / PERSIST) "
                           "x a frozen normal.")
    POLARITY: P = P(0.0, 5.0, 0.1, 0.0, "polarity", note="polarity",
                    comment="pull of the processes toward +-e1 (the cell's long axis): 0 they leave "
                            "in all directions, 4 a bipolar fibroblast's two tails off its ends. "
                            "With a skeleton they also root at its ends.")
    PLANAR: P = P(0.0, 0.98, 0.01, 0.0, "planar", note="planar",
                  comment="confinement of the processes to the cell's e1-e2 plane (body z-x): the "
                          "e3 (body y) part of every direction x (1 - PLANAR). 0.97 a Purkinje "
                          "cell's flat fan.")
    LEAD: P = P(1.0, 3.0, 0.01, 1.0, "lead", note="lead",
                comment="process 0 as the dominant one: its length x LEAD, persistence x 4, radius x "
                        "LEAD_W, direction LEAD_DIR. Switched on over 1 <= LEAD <= 1.01 (a steep "
                        "ramp, not the brief's hard LEAD > 1, so it stays continuous): 2.6 a "
                        "pyramidal cell's apical dendrite, 1.01 a branched myocyte's one arm at "
                        "its own length.")
    LEAD_W: P = P(1.0, 2.0, 0.05, 1.0, "lead_w", note="lead w",
                  comment="radius factor of the lead process (1.8 an apical dendrite).")
    LEAD_DIR: tuple = (P(-1.0, 1.0, 0.05, 1.0, "lead e1"), P(-1.0, 1.0, 0.05, 0.0, "lead e2"),
                       P(-1.0, 1.0, 0.05, 0.0, "lead e3"))


PLACEMENTS = ("random", "lattice", "ring")


@dataclass
class CellPlacement(ParamHolder):
    """HOW A TYPE'S CELLS SIT RELATIVE TO EACH OTHER, the positional companion of
    CellGeometry.ALIGN (which only turns them): scattered, on a grid, or in rings (Max,
    2026-11-30). A property of the TYPE, not of the compartment it is spawned in -- myocytes stand
    in rows wherever they are, fibroblasts scatter, smooth muscle wraps in layers -- so two types
    sharing one compartment can be ordered differently (a myocyte lattice with fibroblasts strewn
    between). The compartment lends the geometry the order refers to: its frame for the lattice
    rows, its boundary for the rings (geometry.seeding).

      * random -- frozen Poisson seeds, made regular by ORDER x two centroidal (Lloyd) steps;
      * lattice -- a staggered hexagonal grid in the compartment's cross-section, rows along its
        axis, one site per cell of the type's share; ORDER sets how little the sites are jittered;
      * ring -- layers parallel to the compartment's boundary, one cell-thickness apart (a tube
        wall: concentric rings; a thin layer: its mid-surface): seeds are pulled ORDER of the way
        onto their layer, then relaxed along it.

    None on a CellType means CellPlacement() -- random at ORDER 0.5."""

    ARRANGE: str = "random"          # one of PLACEMENTS; str, so theta never sees it
    ORDER: P = P(0.0, 1.0, 0.05, 0.5, "order", note="order",
                 comment="how far the arrangement is realised, 0-1. random: the step of each of "
                         "the 2 centroidal relaxations (0 = Poisson, 1 = two full Lloyd steps, "
                         "blue noise). lattice: the jitter is (1 - ORDER) x 0.3 of the spacing "
                         "(1 = a perfect crystal). ring: the share of the way a seed is pulled "
                         "onto its layer, and the Lloyd step along it. Orthogonal to ALIGN, which "
                         "turns cells without moving them.")

    def __post_init__(self):
        super().__post_init__()
        if self.ARRANGE not in PLACEMENTS:
            raise ValueError(f"CellPlacement.ARRANGE = {self.ARRANGE!r}; use one of "
                             f"{PLACEMENTS}.")


@dataclass
class CellType(ParamHolder):
    """A cell type is its shape plus HOW MUCH of each panel marker it expresses.

    `Expression` maps a marker name to a level: 0 is negative, 1 is the panel's nominal
    brightness, above 1 is bright. A level multiplies the rendered volume, which is exactly
    equivalent to scaling `PanelMarker.amp` but cannot run out of `amp`'s declared bounds.
    Markers missing from `Expression` are treated as not expressed.
    """

    name: str = "Unnamed"
    Color: str = "black"
    Geometry: CellGeometry = field(default_factory=CellGeometry)
    Expression: dict[str, P] = field(default_factory=dict)
    # preference for named tissue features, keyed by FEATURE NAME ("S", "ring", ...). A structure
    # publishes features through BaseStructure.features; adding one is a change in ONE place.
    Affinity: dict[str, P] = field(default_factory=dict)
    # the v4 size (VOL, VOL_CV); None derives it from Geometry.RADIUS (geometry.seeding). LAST, and
    # None by default, so every existing positional construction and every theta walk is unchanged
    Shape: "CellShape | None" = None
    # how the type's cells sit (random / lattice / ring, and how ordered); None = CellPlacement()
    Placement: "CellPlacement | None" = None
    # the type's processes (geometry.shape); None = none, the same cell as N_PROC 0
    Processes: "CellProcesses | None" = None

    def __post_init__(self):
        super().__post_init__()
        self.Affinity = {
            k: _as_p(AFFINITY_P, v, f"{type(self).__name__}.Affinity.{k}")
            for k, v in (self.Affinity or {}).items()
        }

    def level(self, marker_name):
        p = self.Expression.get(marker_name)
        return 0.0 if p is None else float(p.v if hasattr(p, "v") else p)

    def expressed(self, thresh=1e-3):
        return [k for k in self.Expression if self.level(k) > thresh]

    def affinity(self, feature_name):
        """This type's log-weight preference for a named tissue feature; 0.0 if unset."""
        p = self.Affinity.get(feature_name)
        return 0.0 if p is None else float(p.v)


@dataclass
class ArtifactMap(ParamHolder):
    """Artifact map. Artifacts only appear where there is tissue for them to stick to."""

    MIN_DIST: P = P(
        2.0,
        200.0,
        1.0,
        12.0,
        "art min dist",
        note="min dist",
        comment="hard-core spacing between artifacts, voxels. Sets a ceiling on how "
        "many can be placed.",
    )
    SUPPORT_SCALE: P = P(
        2.0,
        200.0,
        1.0,
        30.0,
        "art support scale",
        note="support",
        comment="correlation length of the artifact-support field.",
    )
    SUPPORT_SCALE_Z: P = P(
        1.0,
        200.0,
        1.0,
        25.0,
        "art support scale z",
        note="support z",
        comment="axial correlation length (Barely relevant).",
    )
    COVER: P = P(
        0.05,
        1.0,
        0.05,
        0.60,
        "art cover",
        note="cover",
        comment="fraction of the field where artifacts are allowed, as a quantile. "
        "1.0 = anywhere there is tissue.",
    )


@dataclass
class Fussel(ParamHolder):
    """A lint fibre or eyelash lying on the plate, coated in non-specifically bound antibody."""

    N: P = P(
        0.0,
        4.0,
        1.0,
        1.0,
        "n fussel",
        note="n fibres",
        comment="how many fibres to place.",
    )
    WIDTH_UM: P = P(
        0.4,
        12.0,
        0.1,
        2.0,
        "fussel width",
        tf="log",
        note="width um",
        comment="fibre diameter.",
    )
    WIDTH_SIGMA: P = P(
        0.0,
        0.6,
        0.05,
        0.25,
        "fussel width sd",
        note="width sd",
        comment="lognormal spread of width between fibres:",
    )
    P_END_INSIDE: P = P(
        0.0,
        1.0,
        0.05,
        0.95,
        "fussel end inside",
        note="end inside",
        comment="Per end probability, that the fibre terminates inside the frame instead "
        "of running off the edge.",
    )
    END_TRIM: P = P(
        0.05,
        0.45,
        0.05,
        0.30,
        "fussel end trim",
        note="end trim",
        comment="how far in an inside-terminating end may sit, as a fraction of the "
        "chord. Capped below 0.5 so the two ends can never cross and leave "
        "nothing to draw.",
    )
    WOBBLE_UM: P = P(
        0.0,
        20.0,
        0.5,
        6.0,
        "fussel wobble",
        note="wobble um",
        comment="RMS lateral deviation from the straight entry-to-exit chord. 6 um on a "
        "52 um frame is a clear worm; 0 is a straight.",
    )
    BETA: P = P(
        0.5,
        4.0,
        0.1,
        2.0,
        "fussel beta",
        note="beta",
        comment="spectral tilt of the wobble at FIXED RMS -- high = one long smooth bend, "
        "low = kinked.",
    )
    Z_FRAC: P = P(
        0.0,
        1.0,
        0.05,
        0.15,
        "fussel z",
        note="z frac",
        comment="axial centre toward the coverslip, as a fraction of the half-section. "
        "1.0 is the coverslip itself."
    )
    Z_WOBBLE_FRAC: P = P(
        0.0,
        1.0,
        0.05,
        0.90,
        "fussel z wobble",
        note="z wobble",
        comment="axial meander along the fibre, as a fraction of the room below it.",
    )
    MU: P = P(
        0.0,
        0.3,
        0.05,
        0.0,
        "fussel mu",
        note="mu",
        comment="Centre of the expression band in the blob's tau",
    )
    WIDTH: P = P(
        1.25,
        1.5,
        0.05,
        1.40,
        "fussel band",
        note="band",
        comment="width.",
    )
    SHARP: P = P(
        0.5,
        10.0,
        0.5,
        8.0,
        "fussel band sharp",
        note="band sharp",
        comment="Sharpness of the cutoff.",
    )
    GAIN: P = P(
        0.5,
        500.0,
        0.5,
        60.0,
        "fussel gain",
        tf="log",
        note="gain",
        comment="brightness as a multiple of the contaminated marker's own amp.",
    )
    GAIN_SIGMA: P = P(
        0.0,
        1.0,
        0.05,
        0.30,
        "fussel gain sd",
        note="gain sd",
        comment="lognormal brightness spread between fibres.",
    )


@dataclass
class Aggregate(ParamHolder):
    """Precipitated conjugated antibody: a small, bright, roughly circular blob.
    """

    N: P = P(
        0.0,
        32.0,
        1.0,
        6.0,
        "n aggregates",
        note="n aggs",
        comment="how many to place in the frame.",
    )
    DIAM_UM: P = P(
        0.3,
        4.0,
        0.1,
        1.0,
        "agg diameter",
        tf="log",
        note="diam um",
        comment="median Aggregate diameter.",
    )
    DIAM_SIGMA: P = P(
        0.0,
        1.0,
        0.05,
        0.45,
        "agg diameter sd",
        note="diam sd",
        comment="lognormal size spread.",
    )
    ROUGH: P = P(
        0.0,
        0.30,
        0.01,
        0.12,
        "agg rough",
        note="rough",
        comment="SD of log-radius: 0.25 ~ +-25% radial wobble. Orthogonal to radius and beta.",
    )
    MU: P = P(
        -1.0,
        1.0,
        0.05,
        0.0,
        "agg mu",
        note="mu",
        comment="centre of the expression band in the blob's tau.",
    )
    WIDTH: P = P(
        0.05,
        1.5,
        0.05,
        1.20,
        "agg band",
        note="band",
        comment="width of that band. Wide, so the blob is solid rather than a shell.",
    )
    SHARP: P = P(
        0.5,
        10.0,
        0.5,
        6.0,
        "agg band sharp",
        note="band sharp",
        comment="Sharpness of the cutoff.",
    )
    GAIN: P = P(
        1.0,
        5000.0,
        1.0,
        150.0,
        "agg gain",
        tf="log",
        note="gain",
        comment="Brightness as a multiple of the marker's amp.",
    )
    GAIN_SIGMA: P = P(
        0.0,
        1.5,
        0.05,
        0.70,
        "agg gain sd",
        note="gain sd",
        comment="lognormal brightness spread.",
    )
    SPILL: P = P(
        0.0,
        0.3,
        0.01,
        0.0,
        "agg spill",
        note="spill",
        comment="fraction leaking into the OTHER antibody channels (bleed-through, or a "
        "clump carrying two conjugates).",
    )


@dataclass
class ArtifactMask(ParamHolder):
    """How to build the 2D artifact mask from  the 3D labels."""

    MASK_PCT: P = P(
        0.50,
        0.999,
        0.005,
        0.95,
        "art mask pct",
        note="mask pct",
        comment="coverage quantile for the artifact's own 2D footprint.",
    )
    DILATE_PX: P = P(
        0.0,
        10.0,
        1.0,
        2.0,
        "art dilate",
        note="dilate px",
        comment="grow the reported extent by this much.",
    )
    
    
@dataclass
class Detachment(ParamHolder):
    """Tissue that came loose from the slide and flaps, so it images out of focus."""

    SCALE_VOX: P = P(
        2.0,
        200.0,
        1.0,
        20.0,
        "detach scale",
        note="scale",
        comment="correlation length of the frozen lift field, voxels. \
            Keep it BELOW TissueGeometry.SUPPORT_SCALE.",
    )
    EDGE_WIDTH_UM: P = P(
        0.5,
        30.0,
        0.5,
        3.0,
        "detach edge width",
        note="edge um",
        comment="how far in from the tissue border the edge bias still reaches in  microns. ",
    )
    EDGE_BIAS: P = P(
        0.0,
        6.0,
        0.1,
        2.5,
        "detach edge bias",
        note="edge bias",
        comment="how many SDs the edge bump adds to the gate before thresholding. \
            0 = edges are no likelier to lift than the middle.",
    )
    COVER: P = P(
        0.0,
        1.0,
        0.02,
        0.10,
        "detach cover",
        note="cover",
        comment="fraction of the off the tissue that comes off the slide, as a quantile.",
    )
    SOFT: P = P(
        0.05,
        1.0,
        0.05,
        0.25,
        "detach soft",
        note="soft",
        comment="softness of the gate, the same setting ClusterNoise.soft is.",
    )
    ELEVATION_UM: P = P(
        0.0,
        8.0,
        0.1,
        8.0,
        "detach elevation",
        note="elev um",
        comment="how far the fully-detached part of the flap lifts in microns.",
    )



@dataclass
class Cycle(ParamHolder):
    """Residual misregistration between imaging cycles. MACSIMA does not take the whole panel at
    once -- it images the markers in rounds (cycles), one to three markers per cycle, and stitches
    and registers the cycles to each other afterwards. Registration gets them to about a pixel; a
    small lateral shift survives, the SAME for every channel acquired in one cycle, DIFFERENT
    between cycles, and zero for the reference cycle (the one carrying the nuclear counterstain,
    which registration aligns to). This is lateral only -- a rigid translation of each channel, NOT
    a focus/defocus/z change. It acts after the camera, on the already-noisy frame, because real
    registration resamples images that have already been acquired."""

    SHIFT_PX: P = P(
        0.0,
        3.0,
        0.1,
        1.0,
        "cycle shift",
        note="cycle shift",
        comment="SD of the per-cycle (dy, dx) shift, PER AXIS, in pixels of the final frame. The "
        "reference cycle (DAPI) is always 0 whatever this is. 0 = perfect registration; ~1 px is a "
        "typical residual after a good stitch; 3 px is a visibly bad one. Orthogonal to blur -- the "
        "channel moves rigidly, it does not smear.",
    )


@dataclass
class Artifacts(ParamHolder):
    """Everything about artifacts, hung off the world as `AR` so config.PIN's `^AR\\.` reaches
    all of it."""

    Map: ArtifactMap = field(default_factory=ArtifactMap)
    Fussel: Fussel = field(default_factory=Fussel)
    Aggregate: Aggregate = field(default_factory=Aggregate)
    Mask: ArtifactMask = field(default_factory=ArtifactMask)
    Detachment: Detachment = field(default_factory=Detachment)
    Cycle: Cycle = field(default_factory=Cycle)


@dataclass
class Detector(ParamHolder):
    """Everything that happens AFTER the optics. Not a property of any cell."""

    AF_SCALE_UM: P = P(
        1.0,
        100.0,
        1.0,
        25.0,
        "af scale",
        note="af scale",
        comment="spatial scale of the autofluorescence field, in microns",
    )
    AF_CV: P = P(
        0.0,
        1.5,
        0.05,
        0.45,
        "af cv",
        note="af cv",
        comment="relative SD of the autofluorescence field. 0 = perfectly flat",
    )
    ILLUM_CV: P = P(
        0.0,
        0.5,
        0.01,
        0.06,
        "illum cv",
        note="illum cv",
        comment="random flat-field non-uniformity, as a fraction",
    )
    VIGNETTE: P = P(
        0.0,
        0.6,
        0.05,
        0.18,
        "vignette",
        note="vignette",
        comment="radial illumination falloff at the frame corners, as a fraction",
    )
    E_PER_UNIT: P = P(
        1.0,
        2000.0,
        10.0,
        120.0,
        "e per unit",
        note="e/unit",
        comment="photoelectrons per unit of marker amplitude. THIS sets the "
        "shot-noise level: doubling it halves the relative noise.",
    )
    READ_E: P = P(
        0.0,
        50.0,
        0.5,
        20.0,
        "read noise",
        note="read e-",
        comment="camera read noise, electrons RMS. Dominates where the signal is dark, and -- "
        "because the staged pipeline subtracts an independent blank (BG_SUBTRACT) -- it is what "
        "mostly sets the empty-tile floor the per-channel normalisation then reveals. 20 e- ~ "
        "12 ADU single-frame at ADU_PER_E 0.5, matching the measured MACSIMA slide; the backsub "
        "difference of two such frames is ~sqrt(2)x that, rectified at 0.",
    )
    DARK_E: P = P(
        0.0,
        200.0,
        1.0,
        5.0,
        "dark",
        note="dark e-",
        comment="dark current + stray light, in electrons",
    )
    ADU_PER_E: P = P(
        0.05,
        10.0,
        0.05,
        0.5,
        "adu per e",
        note="adu/e-",
        comment="digitiser conversion gain",
    )
    OFFSET_ADU: P = P(
        0.0, 2000.0, 10.0, 100.0, "offset", note="offset", comment="camera black level"
    )
    BG_SUBTRACT: P = P(
        0.0,
        1.0,
        1.0,
        1.0,
        "bg subtract",
        note="backsub",
        comment="mimic the MACSIMA staged pipeline: subtract an independent blank (bleach/"
        "autofluorescence reference) cycle from each non-DAPI marker and clip at 0. 1 = staged "
        "domain (pedestal removed, empty tiles are near-zero with sparse speckle, matching "
        "*_backsub.ome.tif); 0 = raw pedestal frame, bit-for-bit the old camera. DAPI is the "
        "registration target and is never subtracted.",
    )
    BG_DRIFT: P = P(
        0.0,
        0.5,
        0.01,
        0.10,
        "bg drift",
        note="bleach drift",
        comment="fractional autofluorescence mismatch (bleach / illumination drift) between the "
        "blank and marker cycles: the blank is brighter by this factor, so AF over-subtracts. "
        "Together with BG_MARGIN_ADU it sets the empty-tile zero fraction (~60% at 0.08). "
        "Orthogonal to BG_SHIFT_PX, which sets the residual's texture not its mean.",
    )
    BG_SHIFT_PX: P = P(
        0.0,
        4.0,
        0.1,
        1.0,
        "bg shift",
        note="bg misreg px",
        comment="registration offset (pixels) of the blank's AF vs the marker's, random direction "
        "per channel. Turns a smooth AF field into a short-correlation residual; 0 = the AF "
        "cancels perfectly (floor is pure read/shot difference, nearly white).",
    )
    BG_MARGIN_ADU: P = P(
        0.0,
        50.0,
        1.0,
        6.0,
        "bg margin",
        note="over-sub adu",
        comment="constant ADU over-subtracted after the blank, standing in for a slightly "
        "conservative background estimate. Raises the empty-tile zero fraction; 6 ADU ~ 62% "
        "zeros here. Orthogonal to the noise magnitude (READ_E).",
    )
    HOT_RATE: P = P(
        0.0,
        1e-3,
        1e-5,
        7e-5,
        "hot rate",
        note="hot frac",
        comment="fraction of pixels that read out a spurious hot charge this frame (defective / "
        "transient / cosmic-ray-like). On the marker frame only, so they survive backsub as the "
        "heavy upper tail. 7e-5 ~ the 0.007% measured on the real slide; 0 = none.",
    )
    HOT_E: P = P(
        0.0,
        5000.0,
        10.0,
        500.0,
        "hot e",
        note="hot e-",
        comment="electrons a hot pixel dumps. 500 e- ~ 250 ADU at ADU_PER_E 0.5, a spike well "
        "above the ~8 ADU empty floor that normalises toward 1.0. Orthogonal to HOT_RATE.",
    )
    READ_SMOOTH_PX: P = P(
        0.0,
        2.0,
        0.1,
        0.5,
        "read smooth",
        note="read corr px",
        comment="Gaussian sigma (px) applied to the read-noise fields (variance-preserving) so the "
        "empty floor is slightly spatially correlated rather than pure white; 0.5 ~ the lag-1 0.15 "
        "measured on the staged slide, 0 = white. Only active under BG_SUBTRACT.",
    )
    TBG_TEX_UM: P = P(
        0.3,
        10.0,
        0.1,
        1.5,
        "tissue bg texture",
        note="tbg tex um",
        comment="correlation length (um) of the texture on the tissue background "
        "(PanelMarker.tissue_bg). ONE field shared by every channel, because it is the tissue's "
        "own structure (myofibrils, organelles, ECM) that every wavelength sees. 1.5 um ~ the "
        "sarcomere-scale mottling of real myocardium DAPI; much above the cell size it degenerates "
        "into a flat-field. Orthogonal to TBG_TEX_CV (contrast) and to AF_SCALE_UM, which is the "
        "untextured slide-wide AF that the blank does subtract.",
    )
    TBG_TEX_CV: P = P(
        0.0,
        1.5,
        0.05,
        0.5,
        "tissue bg contrast",
        note="tbg tex cv",
        comment="relative SD of that texture: 0 = a smooth tissue silhouette, 0.5 = clearly "
        "mottled, > 1 rectifies at 0 into speckle. Orthogonal to the level, which is per channel.",
    )
    DAPI_OFFSET_ADU: P = P(
        0.0,
        2000.0,
        1.0,
        10.0,
        "dapi offset",
        note="dapi offset",
        comment="black level left in the DAPI channel of the STAGED output. DAPI is never "
        "background-subtracted, but the staged image is offset-corrected: bare glass reads 6-20 "
        "ADU on the real slide (median ~10), not the 100 ADU camera pedestal. Only used under "
        "BG_SUBTRACT; with BG_SUBTRACT 0 the DAPI keeps OFFSET_ADU like every channel.",
    )
    BIT_DEPTH: int = 16


# Optics:
@dataclass(frozen=True)
class Optics:
    """Known Physical properties of the detector (Macsima) and the experiment."""

    um_per_px: float = 0.325
    um_per_pz: float = 0.325

    focal_um: float = 0.0

    # VERIFY
    # Numerical Aperture (NA)
    na: float = 0.45  # or 0.75

    wavelength_um: float = 0.530  # fallback

    # different refractive index of tissue and medium. VERIFY
    n_immersion: float = 1.0
    n_sample: float = 1.33

    # Thickness of the section
    section_um: float = 4.0
    # Depth of the section CENTRE below the coverslip
    depth_um: float = 2.0

    @property
    def sample_depth_um(self):
        """Depth of the section centre below the coverslip."""
        return max(self.depth_um, self.section_um / 2)

    @property
    def tan_theta(self):
        return float(np.tan(np.arcsin(np.clip(self.na / self.n_immersion, 0.0, 0.999))))


@dataclass
class Tissue:
    Panel: MarkerPanel = field(default_factory=MarkerPanel)
    CellTypes: dict[str, CellType] = field(default_factory=dict)
    # Tissue params...


@dataclass
class TissueGeometry(ParamHolder):
    """How cells are laid out in the volume. Lengths in VOXELS, like CellGeometry."""

    MIN_DIST: P = P(
        2.0,
        60.0,
        0.5,
        11.0,
        "min dist",
        note="min dist",
        comment="hard-core spacing: no two centres closer than this. Roughly "
        "1.2-1.8 x radius; too large and few candidates survive.",
    )
    SUPPORT_SCALE: P = P(
        2.0,
        200.0,
        1.0,
        40.0,
        "support scale",
        note="support",
        comment="correlation length of the tissue-support field. Keep >> cell size "
        "or the support boundary starts looking like a cell edge.",
    )
    SUPPORT_SCALE_Z: P = P(
        1.0,
        200.0,
        1.0,
        25.0,
        "support scale z",
        note="support z",
        comment="AXIAL correlation length, separately.",
    )
    COVER: P = P(
        0.0,
        1.0,
        0.05,
        0.75,
        "cover",
        note="cover",
        comment="fraction of the volume that is tissue. Applied as a quantile of "
        "the support field, so it maps monotonically onto realised cover. The null "
        "case COVER=0 is a genuinely empty tile (no tissue, no cells) -- support_mask "
        "returns all-False, so no candidate survives.",
    )
    GROW: P = P(
        1.0,
        3.0,
        0.05,
        1.35,
        "grow",
        note="grow",
        comment="how far a cell may claim, in units of its own boundary. 1 = free "
        "shapes with gaps between them; ~2 = confluent.",
    )
    SIZE_SIGMA: P = P(
        0.0,
        0.6,
        0.01,
        0.15,
        "size sigma",
        note="size sd",
        comment="lognormal spread of cell size: r = RADIUS * exp(sigma * z).",
    )
    NUC_FRAC_SIGMA: P = P(
        0.0,
        0.6,
        0.01,
        0.15,
        "nuc frac sigma",
        note="nucfrac sd",
        comment="spread of the nucleus:cell ratio. Keep > 0, or nuclear size "
        "predicts cell size exactly and the segmentation is invertible.",
    )
    SLAB: P = P(
        8.0,
        600.0,
        1.0,
        24.0,
        "slab",
        tf="log",
        note="slab",
        comment="thickness, in LATERAL voxels, of the tissue the section is cut out of: cell "
        "centres are seeded through a slab this thick centred on the block (scene.seed_positions). "
        "The block itself is only 24 voxels (7.8 um) deep, and 24 -- every centre inside it, every "
        "cell bigger than that showing its nucleus -- is the old generator. A slab of the section "
        "plus twice the cell's reach is a true cut through bulk: caps, off-centre cuts and "
        "nucleus-free profiles at their geometric frequency. Beyond that it only wastes "
        "candidates: the cell count in the section falls as 1 / SLAB at fixed N_CAND.",
    )
    SIZE_COUPLE: P = P(
        0.0,
        1.0,
        0.05,
        0.0,
        "size couple",
        note="size cpl",
        comment="how far the hard-core spacing follows each cell's OWN type radius: the exclusion "
        "radius is MIN_DIST x (R_type / geometric-mean R)^SIZE_COUPLE. 0 = one spacing for every "
        "cell, so every realised cell is about MIN_DIST across whatever its RADIUS (the old "
        "generator, exactly). 1 = spacing proportional to radius: big cells with small ones "
        "packed between them. The thinning then removes big types more often than small ones, so "
        "the realised type counts are no longer the composition pi -- which is why the bundle "
        "stores the realised composition as the target.",
    )
    AXIS_ALIGN: P = P(
        0.0,
        1.0,
        0.05,
        0.0,
        "axis align",
        note="axis align",
        comment="how strongly every cell's long axis turns toward ONE tile-wide direction "
        "(AXIS_AZIM_DEG, AXIS_POLAR_DEG), times the type's own CellGeometry.ALIGN. 0 = isotropic "
        "(the null: no grain at all). 1 with a type ALIGN of 1 = perfectly parallel cells: a "
        "muscle or nerve bundle, seen lengthwise at polar 90 and as a field of cross-sections at "
        "polar 0. This is the grain of a tile with NO structure in it; inside a structure the "
        "local director is applied on top.",
    )
    AXIS_AZIM_DEG: P = P(0.0, 180.0, 5.0, 0.0, "axis azim", note="axis azim",
                         comment="in-plane direction of the tile grain, +x toward +y.")
    AXIS_POLAR_DEG: P = P(0.0, 90.0, 5.0, 90.0, "axis polar", note="axis polar",
                          comment="polar angle of the tile grain: 90 lies in the section plane, "
                          "0 runs straight through it.")
    NEIGH_RADIUS: P = P(
        2.0,
        100.0,
        1.0,
        24.0,
        "neigh radius",
        note="neigh r",
        comment="radius of the neighbour graph, voxels -- what 'nearby' means for "
        "neighbourhood-dependent marker expression.",
    )


A_ABSENT = -6.0
PROFILE_P = P(
    -6.0,
    6.0,
    0.5,
    0.0,
    "profile",
    note="profile",
    comment="log-weight for one cell type inside this structure. 0 leaves the global "
    "Fractions alone, +2 is a 7x enrichment, -6 is effectively excluded. It is "
    "a TILT, not an override: the weight is multiplied in by the structure's "
    "soft membership, so it fades out across the boundary instead of stepping.",
)


@dataclass
class BaseStructure(ParamHolder):
    """One kind of organised tissue placed into the random background.

    A structure owns everything about itself: how much of the tissue it is, how many instances,
    what shape they are, which way they point, how hard its cells follow that, and which cell
    types live in it. An ordered bundle of muscle and a vessel with an epithelial wall are two
    subclasses of this, and a new kind is a new subclass.

    An instance's long axis is its director. The axis is drawn frozen,
    slerped toward (DIR_DEG, TILT_DEG) by SIMILARITY, and the body is then elongated along it.

    Size is declared and count is derived, (we know how big a vessel is, not how many fit in a tile).
    """

    kind: str = "base"
    name: str = "structure"

    FRAC: P = P(
        0.0,
        1.0,
        0.01,
        0.10,
        "frac",
        note="frac",
        comment="this structure's share of the Tissue. \
            At COVER 0.90, FRAC 0.10 is 9% of the image.",
    )
    SIZE_UM: P = P(
        1.0,
        60.0,
        0.5,
        8.0,
        "size um",
        tf="log",
        note="size um",
        comment="equivalent-sphere radius of one instance in microns.",
    )
    N_MAX: P = P(
        1.0,
        32.0,
        1.0,
        24.0,
        "n max",
        note="n max",
        comment="a CAP on the instance count, not a target.",
    )
    FLOW: str = "field"
    """Which metric this structure grows along.

    "field" -- the geodesic under the shared prior director, so the structure snakes with the
               tissue grain. Costs a Dijkstra solve (~0.7 s, downsampled).
    "axis"  -- a uniform metric along this structure's own (DIR_DEG, TILT_DEG).
    """

    ASPECT: P = P(
        1.0, 8.0, 0.1, 1.0, "aspect", note="aspect",
        comment="anisotropy of this structure's growth metric, and so the axis ratio of the shape \
            it settles into. Growth is cheap along the local director and expensive across \
            it, so the equilibrium shape is the Wulff shape of that metric: an ellipsoid of \
            exactly this ratio under a uniform field, and a body that snakes along the \
            streamlines under a curved one.",
    )

    STIFF: P = P(
        0.2, 5.0, 0.1, 1.0, "stiff", note="stiff",
        comment="how hard this structure resists being dented, relative to the others.",
    )

    ANISO: P = P(
        0.2, 5.0, 0.1, 1.0, "aniso", note="aniso",
        comment="how much stiffer this structure is across its own grain than along it.",
    )

    ROUGH: P = P(
        0.0, 0.6, 0.01, 0.25, "rough", note="rough",
        comment="boundary raggedness as a fraction of the structure's own radius, so the knob is \
            size invariant: 0.3 looks equally ragged on a small structure and a large one.",
    )

    BUMP_SCALE_UM: P = P(
        1.0, 12.0, 0.5, 3.0, "bump scale", note="bump um",
        comment="correlation length of the roughness field in microns -- how big the boundary's \
            wobbles are, where ROUGH is how deep.",
    )

    SIZE_SIGMA: P = P(
        0.0,
        0.6,
        0.01,
        0.15,
        "size sigma",
        note="size sd",
        comment="lognormal spread of size BETWEEN instances.",
    )
    SPREAD: P = P(
        0.0,
        2.5,
        0.05,
        1.10,
        "spread",
        note="spread",
        comment="how far instance seeds scatter from the frame centre, as a fraction of \
            the frame. 0 stacks every instance on one spot; 1 spreads them over \
            the frame; above 1 seeds land outside it, so the tile shows only part \
            of a structure",
    )
    EDGE_UM: P = P(
        0.1, 6.0, 0.1, 1.0, "edge um", note="edge um",
        comment="softness of the membership boundary in microns.",
    )
    DENSITY: P = P(
        0.1, 10.0, 0.1, 1.0, "density", tf="log", note="density",
        comment="how tightly this structure's own cells are packed, relative to the tissue's  \
            uniform average if the whole tissue were built at TissueGeometry.MIN_DIST.",
    )

    W: P = P(
        0.0,
        10.0,
        0.1,
        4.5,
        "w",
        note="w",
        comment="weight of this structure's director term, on the same scale as NOISE_W.",
    )
    ALIGN: P = P(
        0.0,
        1.0,
        0.05,
        1.0,
        "align",
        note="align",
        comment="how strongly cells turn to follow the director. The effective \
            pull is this x TissueArchitecture.ALIGN x the type's own \
            CellGeometry.ALIGN x the local coherence S.",
    )
    SIMILARITY: P = P(
        0.0, 1.0, 0.05, 0.80, "similarity", note="similar",
        comment="how strongly this structure follows its DECLARED direction rather than the \
            prior flow, as a blend between them. Only relevant for FLOW='field'.",
    )


    DIR_DEG: P = P(
        -90.0,
        90.0,
        5.0,
        0.0,
        "dir deg",
        note="dir",
        comment="the structure's declared direction, measured +x toward +y \
            (the same convention as render.direction and CellGeometry.AZIM_DEG).",
    )
    TILT_DEG: P = P(
        0.0,
        90.0,
        5.0,
        90.0,
        "tilt deg",
        note="tilt",
        comment="the polar angle of that direction: 90 lies in the section plane, 0 \
            runs straight through it.",
    )
    Profile: dict[str, P] = field(default_factory=dict)

    def __post_init__(self):
        super().__post_init__()
        self.Profile = {
            k: _as_p(PROFILE_P, v, f"{type(self).__name__}.Profile.{k}")
            for k, v in (self.Profile or {}).items()
        }

    def log_weights(self, type_names):
        """This structure's log-weight per type, in the caller's order."""
        if not self.Profile:
            return np.zeros(len(type_names))
        return np.array(
            [
                float(self.Profile[t].v) if t in self.Profile else A_ABSENT
                for t in type_names
            ],
            float,
        )


@dataclass
class Ordered(BaseStructure):
    """An aligned bundle: cardiomyocytes, smooth muscle, a fibrous stroma running one way.

    Cells point along the instance's own long axis. With SIMILARITY at 1 and N above 1 this is
    several parallel bundles; at 0 it is several bundles each going its own way.
    """

    kind: str = "ordered"
    name: str = "ordered"
    SIZE_UM: P = P(
        3.0,
        600.0,
        0.5,
        13.0,
        "size um",
        tf="log",
        note="size um",
        comment="equivalent-sphere radius of one bundle in microns",
    )
    ASPECT: P = P(
        1.0, 8.0, 0.1, 3.0, "aspect", note="aspect",
        comment="a fibre bundle is a rod, so the default here is elongated",
    )
    ANISO: P = P(
        0.2, 5.0, 0.1, 3.0, "aniso", note="aniso",
        comment="a bundle of rods is the case the anisotropy was written for, so unlike the \
            BaseStructure default this one is not 1: a vessel pushing on the bundle's flank has \
            to splay the fibres and meets twice the resistance it would meet at the bundle's end.",
    )
    # a bundle follows the tissue grain, and points along it -- the BaseStructure default
    FLOW: str = "field"


@dataclass
class Vasculature(BaseStructure):
    """A vessel or duct: a lumen with a wall of cells around it.
    The center of the lumen is a void, so the wall is the only tissue. 
    The wall's cells point along it.
    """

    kind: str = "vessel"
    name: str = "vessel"
    SIZE_UM: P = P(
        1.5,
        35.0,
        0.5,
        6.0,
        "size um",
        tf="log",
        note="size um",
        comment="equivalent-sphere radius of one vessel in microns.",
    )
    ASPECT: P = P(
        1.0, 8.0, 0.1, 4.0, "aspect", note="aspect",
        comment="a vessel is a tube, so this wants to be well above 1.",
    )
    
    # a duct runs straight; also the free, exact case
    FLOW: str = "axis"           

    WALL_IN: P = P(
        0.1,
        0.9,
        0.05,
        0.55,
        "wall in",
        note="wall in",
        comment="inner radius of the wall as a fraction of the territory's, so the \
        wall is the shell between it and 1.",
    )
    PHASE_DEG: P = P(
        0.0,
        90.0,
        5.0,
        90.0,
        "phase deg",
        note="phase",
        comment="how cells sit against the wall: 0 = radial (pointing at the \
        lumen), 90 = tangential (lining it, the epithelial case).",
    )
    PHASE_TILT_DEG: P = P(
        0.0,
        90.0,
        5.0,
        0.0,
        "phase tilt",
        note="phase tilt",
        comment="the second half of the phase pair: having picked radial vs \
        circumferential in the wall plane, this tilts that axis \
        toward the duct's own axis. ",
    )


@dataclass
class TissueArchitecture(ParamHolder):
    """How the tissue is organised: a random background flow, with structures placed on top.
    """

    ALIGN: P = P(
        0.0,
        1.0,
        0.05,
        1.0,
        "align",
        note="align",
        comment="Global master gain on the orientation coupling.",
    )
    NOISE_W: P = P(
        0.0,
        3.0,
        0.1,
        1.0,
        "noise w",
        note="noise w",
        comment="weight of the random background flow.",
    )
    SCALE_UM: P = P(
        3.0,
        18.0,
        0.5,
        8.0,
        "scale um",
        note="scale",
        comment="lateral correlation length of that flow in microns.",
    )
    SCALE_Z_UM: P = P(
        1.0,
        18.0,
        0.5,
        6.0,
        "scale z um",
        note="scale z",
        comment="axial correlation length of the flow, separately",
    )
    TANGENCY: P = P(
        0.0,
        4.0,
        0.1,
        0.0,
        "tangency",
        note="tangency",
        comment="weight of the outer margin term, which lines cells up along the "
        "loose tissue's own outline.",
    )
    TANGENCY_Z_DEG: P = P(
        0.0,
        90.0,
        5.0,
        0.0,
        "tangency z",
        note="tang z",
        comment="tilts the margin axis out of the section plane. 0 lies along "
        "the edge in the plane; 90 runs up it.",
    )
    BAND: P = P(
        0.2,
        2.0,
        0.05,
        0.6,
        "band",
        note="band",
        comment="how far the margin term reaches, in units of the potential's own "
        "realised SD.",
    )
    CURV: P = P(
        -3.0, 3.0, 0.1, 0.0, "curv", note="curv",
        comment="how fast the prior fields grain turns, degrees per micron.",
    )
    COMPACT: P = P(
        0.0, 3.0, 0.1, 0.0, "compact", note="compact",
        comment="how much the loose tissue coalesces into one block rather than scattering.",
    )
    MARGIN_UM: P = P(
        0.0, 4.0, 0.1, 1.0, "margin um", note="margin",
        comment="the guaranteed stromal collar in microns",
    )
    EDGE_NOISE: P = P(
        0.0, 12.0, 0.5, 5.0, "edge noise", note="edge noise",
        comment="how far the tissue outline deviates from a plain distance offset in voxels.",
    )
    EDGE_SCALE_UM: P = P(
        1.0, 16.0, 0.5, 4.0, "edge scale", note="edge um",
        comment="correlation length of that edge noise, microns.",
    )
    LIC_STRETCH: P = P(
        0.0, 8.0, 0.5, 3.0, "lic stretch", note="lic",
        comment="how far the edge noise is smeared along the flow, in units of its own scale.",
    )
    MIN_ISLAND: P = P(
        0.0, 0.01, 0.0005, 0.002, "min island", note="min isle",
        comment="dissolve tissue islands below this fraction of the frame and regrow the same \
            number of voxels onto the surviving tissue, so coverage stays exact.",
    )
    CONTACT: P = P(
        0.0, 1.0, 0.05, 1.0, "contact", note="contact",
        comment="how two structures share the patch where they touch, blending the additively \
            weighted (Apollonius) rule at 0 into the power (Laguerre) rule at 1.",
    )

    Structures: list = field(default_factory=list)

    def __post_init__(self):
        super().__post_init__()
        for s in self.Structures:
            assert isinstance(s, BaseStructure), (
                f"{type(s)} is not a tissue structure -- subclass BaseStructure."
            )


# v4 compartment recipes (brief Stage 1a). A COMPARTMENT is a region -- the background, a bundle, a
# tube wall layer, a lobule interior or septum -- and its RECIPE says what it spawns: which types in
# which shares, how much of it is cells (the rest is matrix), how sharp its spawning edge is, and
# what the matrix is made of. Phase 3 runs on class defaults plus the heart preset (config.HEART); recipe
# priors come with the theta schema (Phase 11/12), so none of these is in theta yet.
MIX_P = P(0.0, 1.0, 0.01, 0.0, "mix", note="mix",
          comment="one cell type's share of a compartment's CELLS (pi_k,t), before "
                  "normalisation over the types the recipe names.")
ORIENT_RULES = ("director", "axial", "circumferential", "radial", "normal", "random")


@dataclass
class MatrixRecipe(ParamHolder):
    """What a compartment's matrix is made of. Carried from Phase 3 on, read from Phase 7 (collagen
    LIC field, GAG, plasma); until then matrix is simply the voxels no cell owns."""

    COLLAGEN: P = P(0.0, 1.0, 0.01, 0.1, "collagen", note="collagen",
                    comment="collagen volume fraction of the matrix; 0 a myxoid or empty "
                            "interstitium, 0.6 a fibrous septum.")
    FILL: P = P(0.0, 1.0, 0.01, 0.5, "fill", note="fill",
                comment="quantile of the fibre field the collagen occupies: low = a few thick "
                        "bundles, high = a felt. Orthogonal to COLLAGEN.")
    GAG: P = P(0.0, 1.0, 0.01, 0.1, "gag", note="gag",
               comment="ground-substance (glycosaminoglycan) density between the fibres; myxoid "
                       "blue-grey in H&E.")
    PLASMA: P = P(0.0, 1.0, 0.01, 0.0, "plasma", note="plasma",
                  comment="plasma protein density; lumens and oedema.")


@dataclass
class Recipe(ParamHolder):
    """What a compartment SPAWNS: which types in which shares (Mix), how many (PACK), which way
    they point (ORIENT), how sharply its spawning stops at its edge (BORDER_UM), the sheath around
    its cells (ENDO_UM) and the matrix between them. How the cells are ordered is their TYPE's
    (CellType.Placement), not the compartment's.

    A COMPARTMENT IS WHERE CELLS ARE BORN, NOT A CONTAINER (Max, 2026-11-30): its cells are seeded
    inside it and then compete for space with every other cell of the tissue, so where two
    compartments meet the boundary is simply the cells of one next to the cells of the other --
    never a cut through them. No kind is a wall (Max, 2026-12-02).

    COUNT FOLLOWS VOLUME: N = PACK |C| / sum_t pi_t VOL_t, and every target is scaled so the
    targets sum to exactly PACK |C|. PACK is the volume held by cells AFTER the endomysial sheath
    is carved out (Max, 2026-11-29): the targets are inflated by the sheath before the solve."""

    ORIENT: str = "director"         # one of ORIENT_RULES: the cells' e1 rule (brief Stage 1b)
    PACK: P = P(0.05, 1.0, 0.01, 0.75, "pack", note="pack",
                comment="share of the compartment's volume dealt to its cells; the rest is "
                        "matrix. 1 is confluent (the slowest solve). Orthogonal to VOL (size) and "
                        "to the types' ORDER. Heart muscle 0.85-0.95, loose stroma 0.3-0.5.")
    BORDER_UM: P = P(0.0, 50.0, 0.5, 0.0, "border um", note="border um",
                     comment="width of the compartment's spawning edge, um: the chance that a "
                             "cell here is one of ITS cells falls from 1 to 0 across a band this "
                             "wide centred on its boundary, while the compartment beneath it "
                             "takes over, so their cells intermix over the band. 0 = the sharpest "
                             "edge the soft births allow (a 1.5 um ramp, seeding.BIRTH_EDGE_UM): a "
                             "clean line of one tissue's cells against the other's, as an "
                             "endothelium lines its lumen; 15 = a ragged edge a cell wide, as "
                             "a muscle bundle frays into its stroma. Either way the cells are "
                             "whole: the edge decides only where they are born.")
    ENDO_UM: P = P(0.0, 3.0, 0.1, 0.0, "endo um", note="endo um",
                   comment="endomysial sheath, um: voxels within ENDO_UM / 2 of a cell-cell "
                           "interface become matrix. 0 = none. Heart 0.5-2. Below the 1.3 um "
                           "solve voxel only the block evaluation resolves it.")
    MATRIX_BIAS: P = P(0.0, 1.0, 0.05, 0.0, "matrix bias", note="m bias",
                       comment="pull of the matrix toward tubes and septa, as a fraction of the "
                               "compartment's mean target weight: m(x) = -MATRIX_BIAS w_bar "
                               "exp(-d / MATRIX_BIAS_UM). Moves WHERE the matrix is, never how "
                               "much (that is PACK). 0 (default) = matrix wherever cells leave it.")
    MATRIX_BIAS_UM: P = P(0.5, 30.0, 0.5, 5.0, "m bias um", tf="log", note="m bias um",
                          comment="decay length of MATRIX_BIAS, um (the brief's lambda).")
    Mix: dict = field(default_factory=dict)
    Matrix: MatrixRecipe = field(default_factory=MatrixRecipe)

    def __post_init__(self):
        super().__post_init__()
        if self.ORIENT not in ORIENT_RULES:
            raise ValueError(f"Recipe.ORIENT = {self.ORIENT!r}; use one of {ORIENT_RULES}.")
        self.Mix = {k: _as_p(MIX_P, v, f"Recipe.Mix.{k}") for k, v in (self.Mix or {}).items()}


@dataclass
class TubeRecipe(ParamHolder):
    """A vessel as a tube compartment: a centreline walk with a lumen and wall layers at fixed
    depths -- lumen | endothelium | internal elastic lamina | media | adventitia -- each a shell of
    the depth past the lumen surface (brief Stage 1a). It REPLACES Vasculature's carving.

    A VESSEL IS A CELLULAR PROBABILITY FIELD, NOT A GEOMETRIC WALL (Max, 2026-12-02: "the second
    option"; "in no z plane should it look as cleanly defined" as the circular tube did). The
    layers say only where each layer's cells are BORN (Recipe, seeding); the cells are free, so the
    lumen's edge is the endothelium's own faces, the line between endothelium and media is where
    those cells meet, and nothing in the labels is a cylinder. The cross-section itself is an oval
    with a rough edge that changes along the vessel (OVAL, LUMEN_ROUGH) and the wall is thicker on
    one side (WALL_CV). The lumen spawns no cells and is not tissue; the lining bulges into it as
    far as its cells are thick, so a lumen stays open by the lining's own flatness (an oblate
    endothelial type, ORIENT 'radial'). The IEL band spawns no cells either, and its elastin is
    laid on the endothelium's abluminal faces (geometry.matrix.lamina_sheet), so it is as wavy as
    they are. Until 2026-12-02 the IEL was a hard wall at a fixed depth of a circular tube."""

    R_UM: P = P(1.5, 75.0, 0.5, 8.0, "lumen um", tf="log", note="lumen um",
                comment="mean lumen radius, um: 3 a capillary (those come from the Phase 5 "
                        "second pass), 8-25 an arteriole, 50+ an artery.")
    R_WOBBLE: P = P(0.0, 0.5, 0.01, 0.1, "lumen wobble", note="lumen wob",
                    comment="relative SD of the lumen radius along the centreline, correlated "
                            "over R_CORR_UM; 0 a perfect cylinder (the brief's r(s)).")
    R_CORR_UM: P = P(5.0, 500.0, 1.0, 40.0, "lumen corr um", tf="log", note="lumen corr",
                     comment="correlation length along the centreline of the radius wobble and "
                             "of the cross-section's shape (OVAL, LUMEN_ROUGH, WALL_CV), um.")
    OVAL: P = P(0.0, 0.6, 0.01, 0.15, "lumen oval", note="lumen oval",
                comment="SD of the log-radius's second harmonic round the vessel (its cos and "
                        "sin coefficients each): how oval the cross-section is, as a fixed or "
                        "partly collapsed vessel is. Its amplitude A is Rayleigh of scale OVAL, "
                        "the aspect exp(2 A): median 1.42 at 0.15, 2.2 at 0.35. 0 = round. "
                        "Orthogonal to R_WOBBLE (along the vessel) and LUMEN_ROUGH (finer).")
    LUMEN_ROUGH: P = P(0.0, 0.3, 0.01, 0.05, "lumen rough", note="lumen rough",
                       comment="SD of the log-radius in harmonics 3-8 round the vessel, falling "
                               "as 1 / k: lobes and dents of the lumen several cells wide. The "
                               "cells' own shapes add everything finer. 0 = an exact oval.")
    WALL_CV: P = P(0.0, 0.5, 0.01, 0.2, "wall cv", note="wall cv",
                   comment="SD of the log wall thickness round the vessel (harmonics 1-3, "
                           "falling as 1 / k): every layer is exp(+-WALL_CV) thicker on one side "
                           "than declared, thinner on the other. 0 = concentric layers.")
    ENDOTHELIUM_UM: P = P(0.3, 5.0, 0.1, 1.5, "endothelium um", note="endoth um",
                          comment="endothelial layer thickness, um. Real ~0.5; the default 1.5 "
                                  "because a 1.3 um solve voxel cannot hold a thinner layer yet. "
                                  "Distinct from Recipe.ENDO_UM (the endomysium).")
    IEL_UM: P = P(0.0, 3.0, 0.1, 0.8, "iel um", note="iel um",
                  comment="internal elastic lamina, um: the thickness of its elastin, laid on "
                          "the endothelium's abluminal faces, and of the band between "
                          "endothelium and media where no cell is born. Arterioles ~0.3, "
                          "arteries 1-10. 0 = none (veins, capillaries).")
    IEL_WAVE: P = P(0.0, 5.0, 0.05, 0.8, "iel wave um", note="iel wave",
                    comment="rms amplitude of the folds of the luminal surface, um: the "
                            "endothelium and its lamina corrugate into ridges along the vessel, "
                            "fading out through the inner media. ~0.5 at physiological size, "
                            "4-5 constricted (immersion-fixed FFPE arterioles are contracted). "
                            "0 = no folds.")
    IEL_WAVE_UM: P = P(2.0, 40.0, 0.5, 5.0, "iel wave spacing", tf="log", note="iel wave sp",
                       comment="spacing of those folds round the vessel, um: 4-5 in arterioles "
                               "(~18 round a 25 um lumen), tens of um in large arteries.")
    MEDIA_UM: P = P(0.0, 80.0, 0.5, 8.0, "media um", note="media um",
                    comment="media thickness, um (smooth muscle, circumferential). 0 = no media.")
    ADVENT_UM: P = P(0.0, 120.0, 0.5, 10.0, "advent um", note="advent um",
                     comment="adventitia thickness, um (fibroblasts; collagen-rich from Phase 7).")
    PERSIST_UM: P = P(10.0, 5000.0, 1.0, 400.0, "persist um", tf="log", note="persist um",
                      comment="centreline persistence length, um: t_{n+1} = normalise(t_n + "
                              "sqrt(ds / L_p) xi), so <t_0 . t_s> = exp(-s / L_p) in 3D (the "
                              "brief's sqrt(2 ds / L_p) is the 2D coefficient and halves it; "
                              "measured by the compartments build, 2026-11-29). 5000 is "
                              "effectively straight; the outer wall is clamped so it never folds.")
    Layers: dict = field(default_factory=lambda: {
        "endothelium": Recipe(ORIENT="axial", PACK=0.9),
        "media": Recipe(ORIENT="circumferential", PACK=0.85),
        "adventitia": Recipe(ORIENT="axial", PACK=0.45, BORDER_UM=10.0)})


@dataclass
class LobuleRecipe(ParamHolder):
    """Lobules or fascicles: a coarse volume-exact partition of a HOST region (the tissue, or a
    bundle) into lobules of LOBULE_UM, each wrapped in a septum sheet SEPTUM_UM thick (brief
    Stage 1a). Interiors inherit the host's frame (fascicles follow the bundle director)."""

    HOST: str = "bundle"             # 'tissue' or 'bundle'
    LOBULE_UM: P = P(50.0, 500.0, 1.0, 80.0, "lobule um", tf="log", note="lobule um",
                     comment="equivalent-sphere diameter of one lobule / fascicle, um (brief: "
                             "50-500); it sets the count from the host volume.")
    LOBULE_CV: P = P(0.0, 0.5, 0.01, 0.2, "lobule cv", note="lobule cv",
                     comment="volume CV of the lobules.")
    SEPTUM_UM: P = P(0.5, 30.0, 0.5, 4.0, "septum um", note="septum um",
                     comment="septum thickness, um: the band within SEPTUM_UM / 2 of a lobule "
                             "interface.")
    Interior: Recipe = field(default_factory=lambda: Recipe(PACK=0.9))
    Septum: "Recipe | None" = None   # None = cell-free septa


@dataclass
class Recipes(ParamHolder):
    """Every compartment kind's recipe for one world (world["RECIPES"]). Glass, lumens and the IEL
    hold no cells and have none. Lobule = None: no lobules."""

    Background: Recipe = field(default_factory=lambda: Recipe(ORIENT="director", PACK=0.75))
    Bundle: Recipe = field(default_factory=lambda: Recipe(ORIENT="director", PACK=0.85,
                                                         BORDER_UM=10.0))
    Tube: TubeRecipe = field(default_factory=TubeRecipe)
    Lobule: "LobuleRecipe | None" = None




@dataclass
class CellContext:
    """What a rule may look at when deciding one cell's type.
    """

    label: int
    # candidate index in the tape
    index: int
    # voxel coords
    centre: np.ndarray
    # labels within NEIGH_RADIUS
    neigh_labels: list
    # label -> type name, for cells already assigned
    types: dict
    # field readings at `centre`: n, S, ring, theta, and m (membership per structure).
    # Empty when the tissue has no architecture.
    feat: dict = field(default_factory=dict)

    def n_neighbours(self):
        return len(self.neigh_labels)

    def neighbour_types(self):
        return [self.types[j] for j in self.neigh_labels if j in self.types]


def get_all_parameters(obj, prefix=""):
    """Recursively fetches all P instances from dataclasses, dicts, and lists."""
    params = {}

    if isinstance(obj, P):
        return {prefix: obj} if prefix else {}

    if isinstance(obj, dict):
        for key, value in obj.items():
            new_prefix = f"{prefix}.{key}" if prefix else key
            params.update(get_all_parameters(value, new_prefix))

    elif isinstance(obj, (list, tuple)):
        # Handle lists by appending the index to the prefix (e.g., noise_components[0])
        for i, item in enumerate(obj):
            new_prefix = f"{prefix}[{i}]"
            params.update(get_all_parameters(item, new_prefix))

    elif dataclasses.is_dataclass(obj):
        for f in dataclasses.fields(obj):
            attr = getattr(obj, f.name)
            new_prefix = f"{prefix}.{f.name}" if prefix else f.name

            if isinstance(attr, P):
                params[new_prefix] = attr
            else:
                params.update(get_all_parameters(attr, new_prefix))

    return params


DEFAULT_PIN = (r"noise_components\[0\]\.w$",) + (r"^DET\.",)
_IDX = re.compile(r"^(.+?)\[(\d+)\]$")


def _step(obj, name, idx):
    obj = obj[name] if isinstance(obj, dict) else getattr(obj, name)
    return obj if idx is None else obj[idx]


def _split(part):
    m = _IDX.match(part)
    return (m.group(1), int(m.group(2))) if m else (part, None)


def _resolve(root, path):
    """Walk to the parent of `path` and return (parent, attr_name, index_or_None)."""
    parts = path.split(".")
    cur = root
    for part in parts[:-1]:
        name, idx = _split(part)
        cur = _step(cur, name, idx)
    name, idx = _split(parts[-1])
    return cur, name, idx


def get_p(root, path):
    """The `P` object living at `path`."""
    parent, name, idx = _resolve(root, path)
    return _step(parent, name, idx)


def set_p(root, path, newp):
    """Replace the `P` at `path` in place. Handles tuple fields (pol_dir) by rebuilding them."""
    parent, name, idx = _resolve(root, path)
    if idx is None:
        if isinstance(parent, dict):
            parent[name] = newp
        else:
            setattr(parent, name, newp)
        return
    seq = parent[name] if isinstance(parent, dict) else getattr(parent, name)
    if isinstance(seq, tuple):
        lst = list(seq)
        lst[idx] = newp
        seq = tuple(lst)
        if isinstance(parent, dict):
            parent[name] = seq
        else:
            setattr(parent, name, seq)
    else:
        seq[idx] = newp


_ROLE_IDX = re.compile(r"^[A-Za-z_]+\d+$")


def path_role(path):
    """Strip the per-instance identifier (marker/cell-type/structure index) from a theta path,
    so statistics keyed on the result accumulate across different panels/populations instead of
    one literal composition: `PANEL.Markers.M25.noise_components[2].scale` becomes
    `PANEL.Markers.*.noise_components[*].scale`.

    A path segment only gets replaced when it is letters followed by digits with nothing else
    (`M25`, `T012`, `s1`) -- a name with no trailing digits (`DAPI`, `ARCH`, `NUC_OFFSET`) is a
    fixed identity, not an arbitrary index (DAPI's prior is narrowed and it behaves differently
    from a generic antibody marker, so it must stay its own role). List indices (`[2]`) always
    become `[*]`, since they enumerate noise components within one marker, not instances.
    """
    out = []
    for part in path.split("."):
        name, idx = _split(part)
        if _ROLE_IDX.match(name):
            name = "*"
        out.append(f"{name}[*]" if idx is not None else name)
    return ".".join(out)


def fitted_paths(root, pin=DEFAULT_PIN, keep=None):
    """Sorted, deterministic list of the paths that go into theta."""
    paths = sorted(get_all_parameters(root))
    if pin:
        paths = [p for p in paths if not any(re.search(pat, p) for pat in pin)]
    if keep:
        paths = [p for p in paths if any(re.search(pat, p) for pat in keep)]
    return paths


def sample_prior(rng, paths):
    """Uniform in NORMALISED space, i.e. uniform in value, or log-uniform where tf='log'."""
    return rng.random(len(paths))


def bounds(root, paths):
    """(lo, hi) per path in raw units -- for reporting predictions in physical terms."""
    ps = [get_p(root, p) for p in paths]
    return (np.array([p.lo for p in ps], float), np.array([p.hi for p in ps], float))


def set_vector(root, paths, u):
    """Write u back into the tree, in place. Returns `root` for chaining."""
    u = np.asarray(u, float).ravel()
    if u.size != len(paths):
        raise ValueError(
            f"theta has {u.size} entries but {len(paths)} paths were given"
        )
    for path, ui in zip(paths, u):
        p = get_p(root, path)
        set_p(root, path, dataclasses.replace(p, v=from_u(p, ui)))
    return root


NOISE_KINDS = (BlobNoise, ClusterNoise, NetworkNoise, FibreNoise, SheetNoise)

DEVICE_DETECTOR = Detector(
    E_PER_UNIT=120.0,
    READ_E=20.0,
    DARK_E=5.0,
    ADU_PER_E=0.5,
    OFFSET_ADU=100.0,
    AF_SCALE_UM=25.0,
    AF_CV=0.45,
    ILLUM_CV=0.06,
    VIGNETTE=0.18,
    BG_SUBTRACT=1.0,
    BG_DRIFT=0.10,
    BG_SHIFT_PX=1.0,
    BG_MARGIN_ADU=6.0,
    HOT_RATE=7e-5,
    HOT_E=500.0,
    READ_SMOOTH_PX=0.5,
    TBG_TEX_UM=1.5,
    TBG_TEX_CV=0.5,
    DAPI_OFFSET_ADU=10.0,
)
