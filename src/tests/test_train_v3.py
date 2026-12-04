"""Phase 6.2/6.3 core: a few real training steps actually reduce the loss, and the eval
diagnostics return finite numbers. Standalone script (synmodel env). Needs bundles from
make_flexible_bundles.py in $FLEX_BUNDLES.

    FLEX_BUNDLES=<dir> /mnt/Vol_b/miniconda3/envs/synmodel/bin/python tests/test_train_v3.py
"""
import glob
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import targets_v3 as T
import train_v3 as TR
from model_v3 import ModelV3

BDIR = os.environ.get("FLEX_BUNDLES")
K_SLOTS, N_GLOBAL = 12, 16

# cross-env script: skip under pytest collection (e.g. synmac generation suite) when unconfigured.
try:
    import pytest
    if BDIR is None:
        pytest.skip("set FLEX_BUNDLES and run with synmodel: python tests/test_train_v3.py",
                    allow_module_level=True)
except ImportError:
    pass


def _batch():
    bundles = [dict(np.load(p, allow_pickle=True))
               for p in sorted(glob.glob(os.path.join(BDIR, "bundle_*.npz")))]
    samples = [T.build_sample_targets(b, k_slots=K_SLOTS, n_global=N_GLOBAL) for b in bundles]
    return T.collate_v3(samples)


def test_train_step_reduces_loss():
    torch.manual_seed(0)
    tile, present, tgt = _batch()
    model = ModelV3(n_global=N_GLOBAL, n_marker_noise=4, K=K_SLOTS, T=3)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.05)
    gen = torch.Generator().manual_seed(0)
    losses = []
    for step in range(6):
        log = TR.train_step(model, opt, tile, present, tgt, step, total_steps=1000,
                            gen=gen, device="cpu")
        losses.append(log["loss/total"])
        assert np.isfinite(log["loss/total"])
    print("  losses:", [round(x, 1) for x in losses])
    assert losses[-1] < losses[0], f"loss did not decrease: {losses[0]:.1f} -> {losses[-1]:.1f}"


def test_evaluate_runs():
    torch.manual_seed(0)
    tile, present, tgt = _batch()
    model = ModelV3(n_global=N_GLOBAL, n_marker_noise=4, K=K_SLOTS, T=3)
    m = TR.evaluate_v3(model, tile, present, tgt, device="cpu")
    # `_per_tile` is the list of per-sample instance records the caller pools over the whole eval
    # set (train_v3.pool_instance_metrics); everything else is a scalar mean over the batch
    per_tile = m.pop("_per_tile")
    assert isinstance(per_tile, list)
    print("  metrics:", {k: round(v, 3) for k, v in m.items()})
    for k, v in m.items():
        assert np.isfinite(v), f"{k} not finite"
    assert 0 <= m["recovered_rate"] <= 1 and 0 <= m["cell_iou"] <= 1


if __name__ == "__main__":
    if not BDIR:
        print("set FLEX_BUNDLES"); raise SystemExit(2)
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
