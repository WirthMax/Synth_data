"""Structural RNG: draws are addressed by structure, not by order (v4 invariant 3).

Phase 1 covers the primitive itself: same key -> same draws, different key -> different draws,
canonical keys (numpy and python ints agree), and refusal of keys that cannot be hashed stably.
The behavioural checks the brief asks for: changing BRANCH or N_PROC leaves every shared branch's
walk unchanged (Phase 4, geometry.shape.grow_processes); P_CAP comes with the second pass (Phase
5).

Run from src/tests/ with synmac:
    /mnt/Vol_b/miniconda3/envs/synmac/bin/python -m pytest -q --import-mode=importlib test_rng_structural.py
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from geometry.rng import SIDE_STREAMS, rng_for, side_rng


def test_same_key_same_draws():
    a = rng_for(7, "shapes", 12, (0, 3), 5).standard_normal(16)
    b = rng_for(7, "shapes", 12, (0, 3), 5).standard_normal(16)
    assert np.array_equal(a, b)


def test_numpy_and_python_ints_agree():
    a = rng_for(7, "shapes", np.int64(12), (np.int32(0), 3)).random(8)
    b = rng_for(7, "shapes", 12, (0, 3)).random(8)
    assert np.array_equal(a, b)


def test_keys_streams_and_seeds_separate():
    base = rng_for(7, "shapes", 12, (0, 3)).random(8)
    for other in (rng_for(7, "shapes", 12, (0, 4)), rng_for(7, "shapes", 13, (0, 3)),
                  rng_for(7, "objects", 12, (0, 3)), rng_for(8, "shapes", 12, (0, 3)),
                  rng_for(7, "shapes", 12, 0, 3)):        # nesting is part of the key
        assert not np.array_equal(base, other.random(8))


def test_tuple_and_list_nesting_agree():
    assert np.array_equal(rng_for(1, "rbc", (1, 2)).random(4), rng_for(1, "rbc", [1, 2]).random(4))


def test_refuses_unstable_keys():
    for bad in (0.5, np.float32(1.0), True, None, {1: 2}):
        with pytest.raises(TypeError):
            rng_for(1, "shapes", bad)
    with pytest.raises(KeyError):
        rng_for(1, "no_such_stream", 1)


def test_stream_ids_unique_and_clear_of_legacy():
    ids = list(SIDE_STREAMS.values())
    assert len(ids) == len(set(ids))
    assert min(ids) > 7003, "7001-7003 belong to the legacy tape"


def test_side_rng_matches_tape_pattern():
    assert np.array_equal(side_rng(5, "materials").random(4),
                          np.random.default_rng([5, SIDE_STREAMS["materials"]]).random(4))


def _tree(**kw):
    from geometry import shape as G
    base = dict(N_PROC=4.0, ARBOR=30.0, BRANCH=0.04, PROC_W=1.2, TAPER=1.0, PERSIST=30.0,
                POLARITY=0.0, PLANAR=0.3, LEAD=1.0, LEAD_W=1.0, LD0=1.0, LD1=0.0, LD2=0.0)
    base.update(kw)
    kn = tuple(base[k] for k in G._KN)
    segs = G.grow_processes(17, ("cell", 5), kn, r_ref=5.0, size=1.0, h=0.0, semi=np.ones(3))
    by = {}
    for i, p in enumerate(segs["path"]):
        by.setdefault(p, []).append(i)
    return segs, by


def test_branch_change_keeps_shared_branches():
    """Doubling BRANCH adds branches; every branch path present under both keeps its walk point
    for point, and every primary keeps its whole trunk."""
    a, pa = _tree(BRANCH=0.04)
    b, pb = _tree(BRANCH=0.08)
    shared = set(pa) & set(pb)
    assert len(pb) > len(pa) and len(shared) >= 4
    for p in shared:
        n = min(len(pa[p]), len(pb[p]))
        assert np.array_equal(a["p0"][pa[p][:n]], b["p0"][pb[p][:n]]), p
        assert np.array_equal(a["p1"][pa[p][:n]], b["p1"][pb[p][:n]]), p
    for j in range(4):
        assert len(pa[(j,)]) == len(pb[(j,)])


def test_nproc_change_keeps_shared_primaries():
    """N_PROC 2 -> 3.5 grows two more primaries; the first two are the same trees."""
    a, pa = _tree(N_PROC=2.0)
    b, pb = _tree(N_PROC=3.5)
    assert {p[0] for p in pa} == {0, 1} and {p[0] for p in pb} == {0, 1, 2, 3}
    for p in pa:
        assert np.array_equal(a["p1"][pa[p]], b["p1"][pb[p]]), p
        assert np.array_equal(a["ra"][pa[p]], b["ra"][pb[p]]), p


def test_arbor_change_keeps_the_walk():
    """A longer ARBOR walks further along the same turns: the shared steps of every primary's trunk
    are the same points (the draws are keyed by step, not by how many steps theta asks for)."""
    a, pa = _tree(ARBOR=20.0, BRANCH=0.0)
    b, pb = _tree(ARBOR=35.0, BRANCH=0.0)
    for j in range(4):
        n = len(pa[(j,)])
        assert len(pb[(j,)]) > n
        assert np.array_equal(a["p1"][pa[(j,)]], b["p1"][pb[(j,)][:n]])
