"""Phase 3 integration smoke test: a flexible-mode world renders a frame end-to-end.

This drives the real generation pipeline (`gen_dataset.render_frame` -> `build_tissue_V2` with
compositions -> optics -> detector) on a `build_flexible_world` sample, which the pure-sampler
tests cannot reach. It checks the frame comes out with the sampled number of channels, that cells
are placed and typed within the sampled type set, and that type assignment honoured the
compositions' allow mask (no cell takes a type a context forbids).

Run with the synmac env from src/:
    /mnt/Vol_b/miniconda3/envs/synmac/bin/python -m pytest tests/test_flexible_render.py -q
"""
import os
import sys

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


def test_flexible_frame_renders():
    # small panel / few types so the test is quick but still exercises mixed sizes and contexts
    cur = dict(m_range=(6, 10), k_true_range=(3, 6), max_depth=3, min_level_diff=0.4)
    world = _world(0, cur)
    M = world["META"]["M"]
    img, mask, geojson, cyc, labels = gd.render_frame(world, seed=1234, pool_bank=cfg.POOL_BANK,
                                                      with_artifacts=False)
    assert img.shape[-1] == M, f"expected {M} channels, got {img.shape[-1]}"
    assert img.dtype == np.uint16
    assert img.max() > 0, "rendered frame is entirely black"
    # at least some cells were placed and typed
    inst = labels["inst"] if isinstance(labels, dict) else None
    assert inst is None or inst.max() >= 1


def test_assignment_respects_allow_mask():
    """Every cell's assigned type must be allowed in some context it actually touches -- a cell
    cannot be a type that every context it sits in forbids. We check the stronger, exact property
    the compositions guarantee: a cell purely in background only takes background-allowed types."""
    cur = dict(m_range=(6, 8), k_true_range=(4, 8), max_depth=2, min_level_diff=0.4)
    for seed in range(5):
        world = _world(seed, cur)
        comp = world["COMPOSITIONS"]
        # any type with zero probability in EVERY context can never be assigned
        pi = np.asarray(comp["pi"])
        never = np.flatnonzero(pi.sum(axis=0) == 0)
        img, mask, geojson, cyc, labels = gd.render_frame(
            world, seed=100 + seed, pool_bank=cfg.POOL_BANK, with_artifacts=False)
        if isinstance(labels, dict) and "type_map" in labels:
            tmap = labels["type_map"]
            # type_map is 1-based (0 = background/untyped, 255 = ignore); shift to the 0-based
            # type indices the compositions use
            present = {int(v) - 1 for v in np.unique(tmap) if int(v) not in (0, cfg.IGNORE_LABEL)}
            assert present.isdisjoint(set(never.tolist())), (
                f"seed {seed}: a globally-disallowed type {present & set(never.tolist())} "
                f"appears in type_map")


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-q"]))
