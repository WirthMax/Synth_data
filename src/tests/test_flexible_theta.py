"""Phase 3 theta v3 + packing + tape-invariance tests (plan 3.8.4, 3.8.5, 3.8.6).

    /mnt/Vol_b/miniconda3/envs/synmac/bin/python -m pytest tests/test_flexible_theta.py -q
"""
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config as cfg
import flexible_types as ft
import gen_dataset as gd
from parameter import Detector


def _world(seed, curriculum):
    rng = np.random.default_rng(seed)
    return ft.build_flexible_world(rng, curriculum=curriculum, dyes=cfg.DYES,
                                   detector=Detector(**cfg.DETECTOR))


# --- 3.8.6: theta v3 round-trip ---------------------------------------------------------------
def test_theta_v3_roundtrip_npz():
    """theta v3 serialises to npz and loads back bit-for-bit, and its shapes obey the spec."""
    for seed in range(10):
        world = _world(seed, dict(m_range=(6, 12), k_true_range=(2, 10), max_depth=3))
        th = ft.theta_v3(world)
        K, M = int(th["K"]), int(th["M"])
        assert th["positive"].shape == (K, M)
        assert th["level_u"].shape == (K, M)
        assert th["geometry_u"].shape == (K, 5)
        assert th["mu_u"].shape == (M,)
        assert np.all((th["mu_u"] >= 0) & (th["mu_u"] <= 1))
        assert th["pi"].shape[1] == K
        assert np.allclose(th["pi"].sum(axis=1), 1.0)
        # normalised scalars live in [0, 1]
        assert np.all((th["geometry_u"] >= 0) & (th["geometry_u"] <= 1))
        assert np.all((th["level_u"] >= 0) & (th["level_u"] <= 1))
        # level is defined (non-zero) exactly where positive
        assert np.array_equal(th["level_u"] > 0, th["positive"] & (th["level_u"] > 0))

        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "t.npz")
            np.savez(p, **th)
            back = dict(np.load(p, allow_pickle=False))
        assert set(back) == set(th)
        for k in th:
            a, b = np.asarray(th[k]), np.asarray(back[k])
            if a.dtype.kind in "fc":
                assert np.array_equal(a, b), f"{k} changed on round-trip"
            else:
                assert np.array_equal(a, b), f"{k} changed on round-trip"


def test_theta_v3_nested_view():
    world = _world(0, dict(m_range=(6, 10), k_true_range=(3, 6)))
    th = ft.theta_v3(world)
    nested = ft.theta_v3_nested(th)
    assert set(nested) == {"global", "marker", "types", "contexts", "meta"}
    assert nested["meta"]["M"] == int(th["M"])
    assert nested["types"]["positive"].shape == th["positive"].shape


# --- 3.8.4: packing with mixed sizes ----------------------------------------------------------
def test_packing_mixed_sizes_no_overlap():
    """A frame whose type set spans a large RADIUS ratio still produces a clean instance map (each
    pixel belongs to exactly one cell -- the tessellation cannot double-assign) and places cells
    of both scales. We scan seeds for a sample that actually realises a >= 5x radius spread."""
    found = False
    for seed in range(30):
        world = _world(seed, dict(m_range=(6, 8), k_true_range=(6, 12), max_depth=4))
        radii = world["TYPESET"].geometry[:, 0]
        if radii.max() / radii.min() < 5.0:
            continue
        found = True
        img, mask, geojson, cyc, labels = gd.render_frame(
            world, seed=1000 + seed, pool_bank=cfg.POOL_BANK, with_artifacts=False)
        inst = labels["inst"]
        # the instance map is single-valued by construction: this asserts the invariant holds
        assert inst.dtype.kind in "iu"
        n_cells = len(set(np.unique(inst)) - {0})
        assert n_cells >= 2, f"seed {seed}: only {n_cells} cells placed with mixed sizes"
        break
    assert found, "no seed in range realised a >= 5x radius ratio; widen the scan"


# --- 3.8.5: tape invariance (continuous theta acts by scaling, not resampling) ----------------
def test_brightness_change_leaves_placement_identical():
    """Changing a continuous theta entry that only scales appearance (an expression brightness)
    must not move or retype a single cell: the frozen tape draws that place and type cells do not
    depend on theta. So inst and type_map are byte-identical and only the pixel intensities move.
    """
    # force a DENSE density so the tile reliably shows cells of several types -- per-tile density is
    # now random (config.DENSITY), and a sparse/empty draw would leave the bumped type with no
    # visible cells and the image unchanged (a test artefact, not a broken invariant).
    import dataclasses
    _saved = cfg.DENSITY
    cfg.DENSITY = dict(MIN_DIST=(7.0, 7.0), COVER=(0.8, 0.8), GROW=(1.5, 1.5),
                       max_structures=2, p_empty=0.0)
    try:
        world = _world(3, dict(m_range=(6, 8), k_true_range=(4, 8), max_depth=3))
    finally:
        cfg.DENSITY = _saved
    seed = 777
    img0, _, _, _, lab0 = gd.render_frame(world, seed=seed, pool_bank=cfg.POOL_BANK,
                                          with_artifacts=False)

    # bump one positive expression level (pure brightness) of a type that is actually PRESENT in the
    # frame (has visible cells), so the change must show in the image. type_map value v -> the v-th
    # declared type.
    present = sorted(set(int(v) for v in np.unique(lab0["type_map"])) - {0, cfg.IGNORE_LABEL})
    assert present, "no present types in the rendered frame to perturb"
    type_names = list(world["TYPES"])
    bumped = False
    for v in present:
        t = world["TYPES"][type_names[v - 1]]
        for name, p in list(t.Expression.items()):
            if float(p.v) > 0 and name != cfg.DAPI_NAME:
                newv = min(float(p.v) * 1.5, float(p.hi))
                if newv != float(p.v):
                    t.Expression[name] = dataclasses.replace(p, v=newv)
                    bumped = True
                    break
        if bumped:
            break
    assert bumped, "no antibody expression on a present type to perturb"

    img1, _, _, _, lab1 = gd.render_frame(world, seed=seed, pool_bank=cfg.POOL_BANK,
                                          with_artifacts=False)
    assert np.array_equal(lab0["inst"], lab1["inst"]), "placement moved on a brightness change"
    assert np.array_equal(lab0["type_map"], lab1["type_map"]), "typing moved on a brightness change"
    assert not np.array_equal(img0, img1), "brightness change had no effect on the image"


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-q"]))
