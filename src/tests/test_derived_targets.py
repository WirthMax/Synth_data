"""Phase 2.3 tests: derived training targets (flows, fractions, pure locations).

    /mnt/Vol_b/miniconda3/envs/synmac/bin/python -m pytest tests/test_derived_targets.py -v
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config as cfg
from derived_targets import (cell_mask, instance_flows, type_fractions,
                             context_fractions, pure_locations)


# --------------------------------------------------------------------------- flows
def test_flows_unit_norm_and_zero_outside():
    H = W = 64
    yy, xx = np.mgrid[0:H, 0:W]
    disk = ((yy - 32) ** 2 + (xx - 32) ** 2) <= 11 ** 2
    inst = np.zeros((H, W), np.int32)
    inst[disk] = 1

    flow = instance_flows(inst, {1})
    norm = np.sqrt(flow[0] ** 2 + flow[1] ** 2)

    # zero everywhere outside the (visible) cell
    assert np.all(flow[:, ~disk] == 0.0)
    # inside, the flow never exceeds unit length, and the vast majority of pixels are unit-norm --
    # only the flat ridge near the centre is sub-unit (the "non-flat" exception in the spec)
    assert norm[disk].max() <= 1.0 + 1e-6
    assert (norm[disk] > 0.999).mean() > 0.9
    # flow points INWARD (up the distance field, toward the centre): a pixel right of centre flows
    # left (flow_x < 0), a pixel below centre flows up (flow_y < 0)
    assert flow[1, 32, 40] < 0
    assert flow[0, 40, 32] < 0


def test_flows_only_for_visible_instances():
    inst = np.zeros((40, 40), np.int32)
    inst[5:15, 5:15] = 1       # visible
    inst[25:28, 25:28] = 2     # present in inst but we call it NOT visible
    flow = instance_flows(inst, {1})
    assert np.any(flow[:, inst == 1] != 0)
    assert np.all(flow[:, inst == 2] == 0.0)


# --------------------------------------------------------------------------- fractions
def _type_map_fixture():
    tm = np.zeros((16, 16), np.uint8)       # stride 4 -> 4x4 blocks
    tm[0:4, 0:4] = 0                        # block (0,0): all background
    tm[0:4, 4:8] = 1                        # block (0,1): all type 1
    tm[4:8, 0:4] = cfg.IGNORE_LABEL         # block (1,0): all ignore
    tm[4:8, 4:6] = 1; tm[4:8, 6:8] = 2      # block (1,1): half type1 half type2
    tm[8:12, 8:12] = cfg.IGNORE_LABEL       # block (2,2): start all ignore,
    tm[8:12, 8:10] = 1                      #   then left half type1 -> denom excludes ignore
    return tm


def test_type_fractions_sum_to_one_and_ignore_handling():
    tm = _type_map_fixture()
    frac, valid = type_fractions(tm, k_true=2, stride=4)     # classes 0,1,2
    assert frac.shape == (3, 4, 4)
    # fractions sum to 1 in every valid block
    s = frac.sum(0)
    assert np.allclose(s[valid], 1.0, atol=1e-6)
    # the all-ignore block is not valid
    assert valid[1, 0] == False
    # all-background and all-type1 blocks
    assert frac[0, 0, 0] == 1.0 and frac[1, 0, 1] == 1.0
    # half/half block
    assert np.isclose(frac[1, 1, 1], 0.5) and np.isclose(frac[2, 1, 1], 0.5)
    # ignore removed from the denominator: 8 type1 px out of 8 non-ignore -> 1.0
    assert np.isclose(frac[1, 2, 2], 1.0) and valid[2, 2]


def test_context_fractions_sum_to_one():
    cm = np.zeros((16, 16), np.uint8)
    cm[:8, :8] = 0; cm[:8, 8:] = 1; cm[8:, :8] = 2; cm[8:, 8:] = 1
    frac, valid = context_fractions(cm, n_contexts=3, stride=4)
    assert np.all(valid)
    assert np.allclose(frac.sum(0), 1.0, atol=1e-6)


def test_fractions_at_both_strides():
    tm = _type_map_fixture()
    for s in (4, 16):
        frac, valid = type_fractions(tm, k_true=2, stride=s)
        assert np.allclose(frac.sum(0)[valid], 1.0, atol=1e-6)


# --------------------------------------------------------------------------- pure locations
def test_pure_locations():
    tm = _type_map_fixture()
    pure = pure_locations(tm, k_true=2, stride=4, thresh=0.8)
    assert pure[0, 0] == 0          # all background -> dominant class 0
    assert pure[0, 1] == 1          # all type 1
    assert pure[1, 0] == -1         # all ignore -> not pure
    assert pure[1, 1] == -1         # 50/50 -> below threshold
    assert pure[2, 2] == 1          # 100% type1 among non-ignore


# --------------------------------------------------------------------------- integration
def test_integration_on_real_labels():
    path = "../data/p2_check.labels.npz"
    if not os.path.exists(path):
        pytest.skip("p2_check dataset not present")
    z = np.load(path, allow_pickle=True)
    inst = z["inst_000000"]; tm = z["type_map_000000"]; cm = z["context_map_000000"]
    cells = z["cells_000000"]; k_true = len(z["type_names_000000"])
    vis_ids = {int(r["id"]) for r in cells if r["visible"]}

    # cell mask matches the visible ids
    cmask = cell_mask(inst, vis_ids)
    assert cmask.dtype == bool and cmask.sum() > 0

    # flows: unit norm on the bulk of visible-cell pixels, zero outside
    flow = instance_flows(inst, vis_ids)
    norm = np.sqrt(flow[0] ** 2 + flow[1] ** 2)
    assert np.all(flow[:, ~cmask] == 0.0)
    assert (norm[cmask] > 0.99).mean() > 0.8

    # fractions sum to 1 in valid blocks, at both strides, for types and contexts
    for s in (4, 16):
        tf, tv = type_fractions(tm, k_true, s)
        assert np.allclose(tf.sum(0)[tv], 1.0, atol=1e-5)
        cf, cv = context_fractions(cm, 1 + len(cfg.CONTEXT_KINDS), s)
        assert np.allclose(cf.sum(0)[cv], 1.0, atol=1e-5)
