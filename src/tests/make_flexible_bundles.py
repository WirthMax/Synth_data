"""Generate a few real flexible-mode training bundles and save them as npz (synmac env). Used by
test_targets_v3.py (synmodel) for the real end-to-end Phase 6.1 check.

    /mnt/Vol_b/miniconda3/envs/synmac/bin/python tests/make_flexible_bundles.py <outdir> [n]
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import flexible_bundle as fb


def main(outdir, n=3):
    os.makedirs(outdir, exist_ok=True)
    cur = dict(m_range=(6, 10), k_true_range=(4, 8), max_depth=3, min_level_diff=0.4)
    for i in range(n):
        b = fb.build_bundle(i, seed=100 + i, curriculum=cur, with_artifacts=False)
        np.savez(os.path.join(outdir, f"bundle_{i:03d}.npz"), **b)
        print(f"wrote bundle_{i:03d}  M={int(b['th_M'])} K={int(b['th_K'])} "
              f"present={int(b['present'].sum())}")


if __name__ == "__main__":
    out = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    main(out, n)
