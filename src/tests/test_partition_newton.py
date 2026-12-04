"""Newton step counts of the partition solver across PACK (v4 Stage 1c, brief test table).

One mixed setting -- big cells elongated 4:1, small round cells, size ratio 4 -- swept over
PACK 0.5 ... 1.0 on the same seeds. Pass: <= 30 Newton steps for every PACK <= 0.95. The count at
PACK = 1 (full confluence, no matrix: the hardest case, ~22 steps in the 2D prototype) is printed,
not bounded. Runs the solver at its defaults (dead band + excess guard, as test_partition_volumes).

Run from src/tests/ with synmac:
    /mnt/Vol_b/miniconda3/envs/synmac/bin/python -m pytest -q --import-mode=importlib test_partition_newton.py -s
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from geometry.partition import solve_weights
from test_partition_volumes import _setting_2d

PACKS = (0.5, 0.7, 0.85, 0.95, 1.0)


def test_newton_steps_across_pack():
    steps = {}
    for pack in PACKS:
        s = _setting_2d(pack, 4.0, 4.0, seed=77)
        res = solve_weights(s["c0"], s["nb"], s["target"], s["shape"], s["spacing"],
                            s["free_slope"], periodic=True)
        steps[pack] = res["steps"]
        absv = np.abs(res["vol"] - s["target"]) / float(np.prod(s["spacing"]))
        # accuracy is test_partition_volumes' job; here it is reported, so a stall at the voxel
        # floor (a solve that stops early) is visible next to its step count
        print(f"\n  PACK {pack}: {s['n']} cells, {res['steps']} Newton steps, converged "
              f"{res['converged']}, max rel err {100 * res['err']:.2f}% ({absv.max():.1f} vox)")
    assert all(steps[p] <= 30 for p in PACKS if p <= 0.95), steps
