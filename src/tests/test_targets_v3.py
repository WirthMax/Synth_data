"""Phase 6.1 end-to-end: real generated bundles -> target builder -> collate -> ModelV3 ->
total_loss. Standalone script (synmodel env, no scipy). Expects bundles already written by
make_flexible_bundles.py (run in synmac) into the dir given by $FLEX_BUNDLES.

    FLEX_BUNDLES=<dir> /mnt/Vol_b/miniconda3/envs/synmodel/bin/python tests/test_targets_v3.py
"""
import glob
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import targets_v3 as T
import losses_v3 as L
from model_v3 import ModelV3

BDIR = os.environ.get("FLEX_BUNDLES")
K_SLOTS = 12
N_GLOBAL = 16

# this is a cross-env script (needs synmodel + generated bundles); if pytest collects it without
# FLEX_BUNDLES set (e.g. the synmac generation suite), skip rather than fail.
try:
    import pytest
    if BDIR is None:
        pytest.skip("set FLEX_BUNDLES and run with synmodel: python tests/test_targets_v3.py",
                    allow_module_level=True)
except ImportError:
    pass


def _load():
    paths = sorted(glob.glob(os.path.join(BDIR, "bundle_*.npz")))
    assert paths, f"no bundles in {BDIR}"
    return [dict(np.load(p, allow_pickle=True)) for p in paths]


def test_build_sample_targets_shapes():
    for b in _load():
        s = T.build_sample_targets(b, k_slots=K_SLOTS, n_global=N_GLOBAL)
        J, M = s["J"], s["M"]
        N4 = s["type"]["Mgt"].shape[1]
        assert s["type"]["Mgt"].shape == (J, N4)
        assert s["type"]["positive"].shape == (J, M)
        assert s["type"]["geometry"].shape == (J, 5)
        assert s["type"]["pi"].shape == (T.N_CONTEXT, J)
        assert s["type"]["frac16"].shape[0] == 1 + J
        assert s["type"]["seed_frac"].shape == (K_SLOTS, J)
        assert s["dense"]["structure"].shape[0] == T.N_CONTEXT
        assert torch.isfinite(s["type"]["Mgt"]).all()
        # Mgt is a fraction in [0,1] (an empty tile has J=0, so nothing to bound)
        if J > 0:
            assert float(s["type"]["Mgt"].min()) >= 0 and float(s["type"]["Mgt"].max()) <= 1 + 1e-6


def test_seed_frac_from():
    b = _load()[0]
    s = T.build_sample_targets(b, k_slots=K_SLOTS, n_global=N_GLOBAL)
    Mgt = s["type"]["Mgt"]
    N4 = Mgt.shape[1]
    seeds = torch.randint(0, N4, (K_SLOTS,))
    sf = T.seed_frac_from(seeds, Mgt, K_SLOTS)
    assert sf.shape == (K_SLOTS, s["J"])
    assert torch.allclose(sf[0], Mgt[:, seeds[0]])


def test_augment_bundle_consistent():
    """Flip + rot90 of a bundle: four quarter turns are the identity, the stride-4 type fractions
    built from the augmented bundle are the augmented fractions of the original, the offsets turn
    exactly as losses_v3.augment_geometric turns them, and the ref flag follows its channel."""
    b = _load()[0]
    for flip in (False, True):
        a = b
        for _ in range(4):
            a = T.augment_bundle(a, k_rot=1, flip=False)
        assert np.array_equal(a["inst"], b["inst"]) and np.array_equal(a["image"], b["image"])
        a = T.augment_bundle(b, k_rot=1, flip=flip)
        t0 = T.build_sample_targets(b, k_slots=K_SLOTS, n_global=N_GLOBAL)
        t1 = T.build_sample_targets(a, k_slots=K_SLOTS, n_global=N_GLOBAL)
        h4 = b["frac4"].shape[1]
        m0 = t0["type"]["Mgt"].reshape(-1, h4, h4)
        if flip:
            m0 = torch.flip(m0, dims=[-1])
        assert torch.equal(torch.rot90(m0, 1, dims=[-2, -1]), t1["type"]["Mgt"].reshape(-1, h4, h4))
        ref = L.augment_geometric({"offsets": torch.as_tensor(b["th_channel_offsets"])}, 1, flip)
        assert torch.allclose(ref["offsets"], torch.as_tensor(a["th_channel_offsets"]))
        assert torch.equal(t0["marker"]["ref"], t1["marker"]["ref"])
        assert float(t1["marker"]["ref"].sum()) == 1.0
    img = T.augment_bundle(b, k_rot=2, flip=True)["image"]
    assert np.array_equal(img, np.rot90(b["image"][:, ::-1], 2, axes=(0, 1)))


def test_end_to_end_loss_backprop():
    samples = [T.build_sample_targets(b, k_slots=K_SLOTS, n_global=N_GLOBAL) for b in _load()]
    tile, present, tgt = T.collate_v3(samples)
    B, M, H, W = tile.shape
    assert H % 32 == 0 and W % 32 == 0

    torch.manual_seed(0)
    model = ModelV3(n_global=N_GLOBAL, n_marker_noise=4, K=K_SLOTS, T=3)
    tile.requires_grad_(True)
    N4 = (H // 4) * (W // 4)
    seeds = torch.stack([torch.randperm(N4)[:K_SLOTS] for _ in range(B)])
    n_seeds = torch.full((B,), K_SLOTS, dtype=torch.long)
    out = model(tile, present=present, seeds=seeds, n_seeds=n_seeds)

    # fill seed_frac from the model's seeds, as the training step will
    for b in range(B):
        tgt["type"][b]["seed_frac"] = T.seed_frac_from(seeds[b], tgt["type"][b]["Mgt"], K_SLOTS)

    total, log = L.total_loss(out, tgt, step=10, total_steps=1000)
    assert torch.isfinite(total), f"loss not finite: {total}"
    total.backward()
    assert tile.grad is not None and torch.isfinite(tile.grad).all()
    print("  end-to-end total_loss =", round(float(total), 3),
          "| J per sample:", [s["J"] for s in samples])


if __name__ == "__main__":
    if not BDIR:
        print("set FLEX_BUNDLES to the bundle dir"); raise SystemExit(2)
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t(); print(f"PASS  {t.__name__}")
        except Exception as e:
            failed += 1
            import traceback; print(f"FAIL  {t.__name__}: {type(e).__name__}: {e}")
            traceback.print_exc()
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    raise SystemExit(1 if failed else 0)
