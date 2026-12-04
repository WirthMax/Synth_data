"""Phase 3.0 / 3.8.1: the type_mode flag, the curriculum schedule, the flexible draw entry point,
and a fixed-mode determinism guard.

    /mnt/Vol_b/miniconda3/envs/synmac/bin/python -m pytest tests/test_type_mode.py -q
"""
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config as cfg
import gen_dataset as gd


def test_type_mode_default_flexible():
    # flexible is the default now: the v3 model trains on it, and the old flat-theta model that
    # needed fixed mode has been removed.
    assert cfg.GENERATOR["type_mode"] == "flexible"


def test_curriculum_endpoints_and_monotonic():
    start, final = cfg.curriculum_at(0.0), cfg.curriculum_at(1.0)
    assert start["k_true_range"] == (2, 8)
    assert final["k_true_range"] == (1, 30)
    assert start["max_depth"] == 1 and final["max_depth"] == 4
    assert start["min_level_diff"] == 0.6 and final["min_level_diff"] == 0.3
    assert start["m_range"] == (20, 40) and final["m_range"] == (8, 40)
    # min_level_diff shrinks monotonically as the prior widens
    ds = [cfg.curriculum_at(t)["min_level_diff"] for t in np.linspace(0, 1, 6)]
    assert all(a >= b - 1e-9 for a, b in zip(ds, ds[1:]))


def test_draw_flexible_returns_storable_theta():
    cur = dict(m_range=(6, 10), k_true_range=(3, 6), max_depth=3, min_level_diff=0.4)
    i, img, theta, mask, geojson, cyc, labels = gd.draw_flexible(0, seed=42, curriculum=cur)
    assert img.dtype == np.uint16 and img.shape[-1] == int(theta["M"])
    # channel_offsets came from the render side-channel, one row per channel
    assert theta["channel_offsets"].shape == (int(theta["M"]), 2)
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "s.npz")
        np.savez(p, **theta)
        back = dict(np.load(p, allow_pickle=False))
    assert np.array_equal(back["positive"], theta["positive"])


def test_draw_flexible_reproducible():
    cur = dict(m_range=(6, 10), k_true_range=(3, 6), max_depth=3)
    a = gd.draw_flexible(1, seed=7, curriculum=cur)
    b = gd.draw_flexible(1, seed=7, curriculum=cur)
    assert np.array_equal(a[1], b[1]), "same seed gave different images"
    assert np.array_equal(a[2]["geometry_u"], b[2]["geometry_u"])


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-q"]))
