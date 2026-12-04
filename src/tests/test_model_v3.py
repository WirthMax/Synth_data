"""Phase 4.11: the required invariances of the v3 inversion model, on random inputs (no dataset
needed). The v3 model is torch-only and runs in the synmodel env, which has NO scipy -- so this is
a STANDALONE SCRIPT, not a pytest module (pytest would import src/__init__.py -> scene -> scipy and
fail at collection). Run it directly:

    /mnt/Vol_b/miniconda3/envs/synmodel/bin/python tests/test_model_v3.py
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model_v3 import ModelV3

ATOL = 2e-3


def _model(K=8):
    torch.manual_seed(0)
    # double precision so permutation/padding differences are pure reordering, not fp drift
    return ModelV3(K=K, T=3).double().eval()


def _fixed_inputs(B=2, M=6, H=64, W=64, K=8, seed=1):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(B, M, H, W, generator=g, dtype=torch.double)
    strength = torch.randn(B, M, generator=g, dtype=torch.double)
    tags = torch.randn(B, M, 32, generator=g, dtype=torch.double) / np.sqrt(32)
    N4 = (H // 4) * (W // 4)
    seeds = torch.stack([torch.randperm(N4, generator=g)[:K] for _ in range(B)])
    n_seeds = torch.full((B,), K, dtype=torch.long)
    return x, strength, tags, seeds, n_seeds


def _slot_set(out):
    """The slot outputs that must be INVARIANT to channel order/padding (the set of types)."""
    s = out["slots"][-1]
    return [s["existence"], s["geometry"]["mu"], s["alpha"]]


# --- 4.11.1: channel permutation --------------------------------------------------------------
def test_channel_permutation():
    m = _model()
    x, strength, tags, seeds, n_seeds = _fixed_inputs()
    B, M = x.shape[:2]
    present = torch.ones(B, M, dtype=torch.bool)
    with torch.no_grad():
        base = m(x, present=present, strength=strength, tags=tags, seeds=seeds, n_seeds=n_seeds)
        perm = torch.randperm(M)
        po = m(x[:, perm], present=present[:, perm], strength=strength[:, perm], tags=tags[:, perm],
               seeds=seeds, n_seeds=n_seeds)

    # global and the type-slot SET are unchanged
    assert torch.allclose(base["global_mu"], po["global_mu"], atol=ATOL)
    for a, b in zip(_slot_set(base), _slot_set(po)):
        assert torch.allclose(a, b, atol=ATOL)
    # per-marker outputs permute with the channels
    assert torch.allclose(base["marker"]["noise_mu"][:, perm], po["marker"]["noise_mu"], atol=ATOL)
    assert torch.allclose(base["marker"]["mu"][:, perm], po["marker"]["mu"], atol=ATOL)
    # expression permutes along the marker axis
    be, pe = base["slots"][-1]["expression"]["positive"], po["slots"][-1]["expression"]["positive"]
    assert torch.allclose(be[:, :, perm], pe, atol=ATOL)


# --- 4.11.2: padding with absent markers ------------------------------------------------------
def test_padding_invariance():
    m = _model()
    x, strength, tags, seeds, n_seeds = _fixed_inputs()
    B, M, H, W = x.shape
    P = 5
    xpad = torch.cat([x, torch.randn(B, P, H, W, dtype=torch.double)], dim=1)
    spad = torch.cat([strength, torch.randn(B, P, dtype=torch.double)], dim=1)
    tpad = torch.cat([tags, torch.randn(B, P, 32, dtype=torch.double) / np.sqrt(32)], dim=1)
    present = torch.cat([torch.ones(B, M, dtype=torch.bool),
                         torch.zeros(B, P, dtype=torch.bool)], dim=1)
    with torch.no_grad():
        base = m(x, present=torch.ones(B, M, dtype=torch.bool), strength=strength, tags=tags,
                 seeds=seeds, n_seeds=n_seeds)
        pad = m(xpad, present=present, strength=spad, tags=tpad, seeds=seeds, n_seeds=n_seeds)

    assert torch.allclose(base["global_mu"], pad["global_mu"], atol=ATOL)
    for a, b in zip(_slot_set(base), _slot_set(pad)):
        assert torch.allclose(a, b, atol=ATOL)
    # the real markers' per-marker outputs are unchanged by the fake ones
    assert torch.allclose(base["marker"]["noise_mu"], pad["marker"]["noise_mu"][:, :M], atol=ATOL)
    be = base["slots"][-1]["expression"]["positive"]
    pe = pad["slots"][-1]["expression"]["positive"][:, :, :M]
    assert torch.allclose(be, pe, atol=ATOL)


# --- 4.11.3: seed permutation -> slot permutation ---------------------------------------------
def test_seed_permutation_equivariance():
    m = _model()
    x, strength, tags, seeds, n_seeds = _fixed_inputs()
    B, M = x.shape[:2]
    present = torch.ones(B, M, dtype=torch.bool)
    K = seeds.shape[1]
    sigma = torch.randperm(K)
    with torch.no_grad():
        base = m(x, present=present, strength=strength, tags=tags, seeds=seeds, n_seeds=n_seeds)
        pe = m(x, present=present, strength=strength, tags=tags, seeds=seeds[:, sigma], n_seeds=n_seeds)

    for key_fn in (lambda o: o["slots"][-1]["existence"],
                   lambda o: o["slots"][-1]["geometry"]["mu"],
                   lambda o: o["slots"][-1]["alpha"],
                   lambda o: o["slots"][-1]["expression"]["positive"]):
        a, b = key_fn(base), key_fn(pe)
        assert torch.allclose(a[:, sigma], b, atol=ATOL), "slot outputs did not follow the seeds"


# --- 4.11.4: runs for a range of M and seed counts without NaN --------------------------------
def test_runs_without_nan():
    torch.manual_seed(0)
    m = ModelV3(K=30, T=3).eval()
    B, H, W = 1, 64, 64
    N4 = (H // 4) * (W // 4)
    for M in (1, 2, 8, 40):
        x = torch.randn(B, M, H, W)
        for J in (1, 30):
            seeds = torch.stack([torch.randperm(N4)[:30] for _ in range(B)])
            n_seeds = torch.full((B,), J, dtype=torch.long)
            with torch.no_grad():
                out = m(x, tags=torch.randn(B, M, 32) / np.sqrt(32), seeds=seeds, n_seeds=n_seeds)
            for v in (out["global_mu"], out["marker"]["noise_mu"], out["dense"]["cell"],
                      out["slots"][-1]["existence"], out["slots"][-1]["geometry"]["mu"],
                      out["slots"][-1]["alpha"], out["slots"][-1]["expression"]["level_mu"]):
                assert not torch.isnan(v).any(), f"NaN at M={M}, J={J}"


if __name__ == "__main__":
    tests = [test_channel_permutation, test_padding_invariance,
             test_seed_permutation_equivariance, test_runs_without_nan]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS  {t.__name__}")
        except Exception as e:
            failed += 1
            print(f"FAIL  {t.__name__}: {type(e).__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    raise SystemExit(1 if failed else 0)
