"""Plan 3.8.7: a visual sheet of 12 random flexible-mode tiles with their type maps, for the user
to eyeball. Writes docs/figures/flexible_types_examples.png. Display only -- not a pass/fail test.

    /mnt/Vol_b/miniconda3/envs/synmac/bin/python tests/make_flexible_figure.py
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors as mcolors

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config as cfg
import flexible_types as ft
import gen_dataset as gd
from parameter import Detector


def _rgb(img):
    """A quick RGB composite: DAPI (ch found via the panel order) in blue, two bright antibody
    channels in red/green, each percentile-stretched. Display only."""
    H, W, M = img.shape
    x = img.astype(np.float32)
    # rank channels by brightness; DAPI is usually bright but put it on blue regardless
    order = np.argsort(x.reshape(-1, M).max(0))[::-1]
    r = x[..., order[0]] if M > 0 else np.zeros((H, W), np.float32)
    g = x[..., order[1]] if M > 1 else np.zeros((H, W), np.float32)
    b = x[..., order[2]] if M > 2 else np.zeros((H, W), np.float32)
    out = np.stack([r, g, b], -1)
    for c in range(3):
        hi = np.percentile(out[..., c], 99.5)
        out[..., c] = np.clip(out[..., c] / (hi + 1e-6), 0, 1)
    return out


def main(seed0=0, n=12, out=None):
    out = out or os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__)))), "docs", "figures", "flexible_types_examples.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)

    # a qualitative map for the type ids; 0 (background) black, 255 (ignore) grey
    base = plt.get_cmap("tab20")(np.linspace(0, 1, 20))
    lut = np.vstack([[0, 0, 0, 1], base])            # index 0 = background
    cmap = mcolors.ListedColormap(lut)

    ncol = 6
    nrow = 2 * ((n + ncol - 1) // ncol)
    fig, ax = plt.subplots(nrow, ncol, figsize=(2.1 * ncol, 2.2 * nrow))
    cur = dict(m_range=(8, 16), k_true_range=(4, 12), max_depth=4, min_level_diff=0.3)
    for s in range(n):
        world = ft.build_flexible_world(np.random.default_rng(seed0 + s), curriculum=cur,
                                        dyes=cfg.DYES, detector=Detector(**cfg.DETECTOR))
        img, mask, geojson, cyc, labels = gd.render_frame(
            world, seed=10_000 + s, pool_bank=cfg.POOL_BANK, with_artifacts=False)
        tmap = labels["type_map"].astype(float)
        disp = np.where(tmap == cfg.IGNORE_LABEL, np.nan, tmap)   # ignore -> grey via set_bad

        r, c = 2 * (s // ncol), s % ncol
        a0, a1 = ax[r, c], ax[r + 1, c]
        a0.imshow(_rgb(img)); a0.set_axis_off()
        a0.set_title(f"M={world['META']['M']}  K={world['META']['K']}", fontsize=8)
        cm = cmap.copy(); cm.set_bad((0.5, 0.5, 0.5, 1.0))
        a1.imshow(disp, cmap=cm, vmin=0, vmax=20, interpolation="nearest"); a1.set_axis_off()
    for j in range(n, ncol * (nrow // 2)):             # blank any unused cells
        r, c = 2 * (j // ncol), j % ncol
        ax[r, c].set_axis_off(); ax[r + 1, c].set_axis_off()
    fig.suptitle("flexible-mode tiles (top: image composite, bottom: type map)", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    fig.savefig(out, dpi=130)
    print("wrote", out)


if __name__ == "__main__":
    main()
