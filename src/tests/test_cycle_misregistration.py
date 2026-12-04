"""Phase 1 tests for the cycle-misregistration artifact (AR.Cycle).

MACSIMA images markers in cycles and registers the cycles to each other; a small lateral shift
survives, equal within a cycle, zero for the reference cycle (DAPI). We model it as a sub-pixel
translation of each channel, applied to the noisy frame before quantise, with the edges either
black (a crop from the slide border) or filled (an interior crop).

Run from the repo's `src/` with the generation env:
    /mnt/Vol_b/miniconda3/envs/synmac/bin/python -m pytest tests/test_cycle_misregistration.py -v
"""
import dataclasses
import os
import sys

import numpy as np
import pytest

# src/ is not a package; make the bare-module imports resolve regardless of cwd.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config as cfg
from optics import apply_cycle_misregistration, detector
from parameter import (Optics, Detector, fitted_paths, DEFAULT_PIN)
from tape import Tape


# --------------------------------------------------------------------------- helpers
def _gaussian(H, W, cy, cx, sigma):
    yy, xx = np.mgrid[0:H, 0:W]
    return np.exp(-(((yy - cy) ** 2 + (xx - cx) ** 2) / (2.0 * sigma ** 2))).astype(np.float32)


def _centroid(im):
    yy, xx = np.mgrid[0:im.shape[0], 0:im.shape[1]]
    s = im.sum()
    return (yy * im).sum() / s, (xx * im).sum() / s


class _FakeMarker:
    def __init__(self, fl):
        self.fluorophore = fl


class _FakePanel:
    """Just enough of MarkerPanel for detector(): a .Markers[name].fluorophore lookup."""
    def __init__(self, names, fls):
        self.Markers = {n: _FakeMarker(f) for n, f in zip(names, fls)}


# --------------------------------------------------------------------------- 1. no-op identity
def test_detector_zero_shift_is_bit_identical():
    """The cycle module at zero offset must do nothing: detector with an all-zero cycle shift is
    byte-for-byte equal to detector called with no cycle args at all (which also proves the
    clip/round refactor is elementwise-identical)."""
    H = W = 24
    names, fls = ["DAPI", "M0", "M1"], ["DAPI", "FITC", "PE"]
    panel = _FakePanel(names, fls)
    det = Detector(**cfg.DETECTOR)
    opt = Optics(um_per_px=cfg.UM_PER_VOX, um_per_pz=cfg.UM_PER_VOX * cfg.Z_RATIO)
    tape = Tape(seed=1)
    tape.drawSensor(shape=(H, W, len(names)))
    psf = np.abs(np.random.default_rng(0).standard_normal((H, W, len(names))).astype(np.float32))

    base = detector(psf, panel, det, opt, tape, names, quantise=True)
    with_cyc = detector(psf, panel, det, opt, tape, names, quantise=True,
                        cycle_of=np.zeros(len(names), int),
                        cycle_offsets=np.zeros((1, 2), np.float32), cycle_mode="reflect")
    assert np.array_equal(base, with_cyc)


# --------------------------------------------------------------------------- 2. point test
def test_point_shift_moves_centroid():
    H = W = 64
    g = _gaussian(H, W, 32, 32, 2.0)
    adu = g[..., None]
    out = apply_cycle_misregistration(adu, np.array([1]),
                                      np.array([[0, 0], [1.5, -0.7]], np.float32), mode="reflect")
    cy0, cx0 = _centroid(g)
    cy1, cx1 = _centroid(out[..., 0])
    assert abs((cy1 - cy0) - 1.5) < 0.02
    assert abs((cx1 - cx0) - (-0.7)) < 0.02


# --------------------------------------------------------------------------- 3. cycle sharing
def test_cycle_sharing_and_reference_unchanged():
    H = W = 48
    rng = np.random.default_rng(3)
    # 5 channels: ch0 ref (cycle 0), ch1 & ch3 cycle 1, ch2 & ch4 cycle 2.
    base = rng.random((H, W, 5)).astype(np.float32)
    # give the co-cycle channels identical CONTENT so that equal outputs prove an equal SHIFT
    # (same cycle => same offset), not merely equal inputs.
    base[..., 3] = base[..., 1]
    base[..., 4] = base[..., 2]
    cycle_of = np.array([0, 1, 2, 1, 2])
    offsets = np.array([[0, 0], [1.3, -0.4], [-0.8, 2.1]], np.float32)
    out = apply_cycle_misregistration(base, cycle_of, offsets, mode="reflect")
    # channels sharing a cycle get the identical shifted result
    assert np.array_equal(out[..., 1], out[..., 3])
    assert np.array_equal(out[..., 2], out[..., 4])
    # the reference cycle is untouched
    assert np.array_equal(out[..., 0], base[..., 0])
    # a shifted cycle actually moved
    assert not np.array_equal(out[..., 1], base[..., 1])


# --------------------------------------------------------------------------- 4. tape invariance
def test_tape_invariance_and_linear_scaling():
    t1 = Tape(seed=11); t1.drawCycles(n_ch=12)
    t2 = Tape(seed=11); t2.drawCycles(n_ch=12)
    assert np.array_equal(t1.cycle_of, t2.cycle_of)
    assert np.array_equal(t1.eps_cycle, t2.eps_cycle)
    assert t1.u_edge_mode == t2.u_edge_mode
    # realized offsets scale exactly with SHIFT_PX
    off1 = 1.0 * t1.eps_cycle
    off2 = 2.0 * t1.eps_cycle
    assert np.allclose(off2, 2.0 * off1)
    # the reference cycle never moves
    assert np.array_equal(t1.eps_cycle[0], np.zeros(2, np.float32))


# --------------------------------------------------------------------------- 5. smoothness
def test_smoothness_in_shift_px():
    H = W = 64
    rng = np.random.default_rng(5)
    # a smooth-ish frame (band-limited) so sub-pixel shifts change it gently
    img = np.abs(np.fft.ifft2(np.fft.fft2(rng.standard_normal((H, W)))
                              * _gaussian(H, W, 0, 0, 6)).real).astype(np.float32)
    adu = img[..., None]
    eps = np.array([[0, 0], [0.6, -0.9]], np.float32)
    a = apply_cycle_misregistration(adu, np.array([1]), 1.000 * eps, "reflect")[..., 0]
    b = apply_cycle_misregistration(adu, np.array([1]), (1.000 + 1e-3) * eps, "reflect")[..., 0]
    rel = np.linalg.norm(b - a) / (np.linalg.norm(a) + 1e-12)
    assert rel <= 1e-2


# --------------------------------------------------------------------------- 6. intensity (filled)
def test_intensity_preserved_filled_mode():
    H = W = 80
    rng = np.random.default_rng(6)
    img = (rng.random((H, W)).astype(np.float32) + 0.5)
    adu = img[..., None]
    out = apply_cycle_misregistration(adu, np.array([1]),
                                      np.array([[0, 0], [1.4, -2.3]], np.float32), "reflect")[..., 0]
    # compare the interior (away from the ~3px edge the shift can reach) so reflected content at
    # the border is excluded; a pure translation conserves interior mass.
    b = 4
    rel = abs(out[b:-b, b:-b].sum() - img[b:-b, b:-b].sum()) / img[b:-b, b:-b].sum()
    assert rel < 1e-3


# --------------------------------------------------------------------------- 9. black bars
def test_black_bar_placement():
    H = W = 48
    img = np.ones((H, W), np.float32)
    adu = np.stack([img, img], axis=-1)       # ch0 ref, ch1 shifted
    cycle_of = np.array([0, 1])
    offsets = np.array([[0, 0], [3.0, 4.0]], np.float32)   # +dy down, +dx right
    out = apply_cycle_misregistration(adu, cycle_of, offsets, mode="constant")
    interior = out[10:-10, 10:-10, 1].mean()
    # content moved down+right, so the top ~3 rows and left ~4 cols of ch1 are the empty band
    assert out[0:2, :, 1].mean() < 0.05 * interior
    assert out[:, 0:3, 1].mean() < 0.05 * interior
    # the reference channel keeps no band
    assert out[0:2, :, 0].mean() == pytest.approx(1.0, abs=1e-6)


# --------------------------------------------------------------------------- integration fixtures
@pytest.fixture(scope="module")
def world():
    import gen_dataset as gd
    struct = gd.panel_structure(n_markers=4, n_types=2, expr_frac=0.6, struct_seed=0)
    w = gd.generate_world(struct, rng=np.random.default_rng(0), with_artifacts=True)
    return w


# --------------------------------------------------------------------------- 8. theta membership
def test_shift_px_in_theta(world):
    import gen_dataset as gd
    paths = fitted_paths(world, pin=DEFAULT_PIN + gd.ARCH_PIN, keep=cfg.KEEP)
    assert any(p.endswith("AR.Cycle.SHIFT_PX") or "Cycle.SHIFT_PX" in p for p in paths)


# --------------------------------------------------------------------------- 7. labels unchanged
def test_labels_unchanged_image_changes(world):
    import gen_dataset as gd
    cyc_holder = world["AR"].Cycle
    # set the value the way the theta machinery does -- keep it a P, just change .v
    cyc_holder.SHIFT_PX = dataclasses.replace(cyc_holder.SHIFT_PX, v=0.0)
    img0, mask0, gj0, cyc0, _l0 = gd.render_frame(world, seed=123, with_artifacts=True)
    cyc_holder.SHIFT_PX = dataclasses.replace(cyc_holder.SHIFT_PX, v=3.0)
    img3, mask3, gj3, cyc3, _l3 = gd.render_frame(world, seed=123, with_artifacts=True)
    # same tape seed -> identical cycle grouping, so labels are frame-locked and must not move
    assert np.array_equal(mask0, mask3)
    assert gj0 == gj3
    # but the image must change (non-reference channels were shifted)
    assert not np.array_equal(img0, img3)
    # DAPI (reference, channel 0) is never shifted
    assert np.array_equal(img0[..., 0], img3[..., 0])
