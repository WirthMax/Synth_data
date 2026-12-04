"""Visual check for the cycle-misregistration artifact. Renders one tissue frame with artifacts
at SHIFT_PX=0 and SHIFT_PX=3 (same tape seed, so the only difference is the per-cycle shift) and
overlays a single shifted channel from both -- red = registered, green = misregistered. The
coloured fringes along structure edges are the residual shift. Saves to
docs/figures/cycle_misregistration_check.png.

    /mnt/Vol_b/miniconda3/envs/synmac/bin/python tests/make_cycle_figure.py
"""
import dataclasses
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import gen_dataset as gd


def _norm(x):
    x = x.astype(np.float32)
    lo, hi = np.percentile(x, 1), np.percentile(x, 99.5)
    return np.clip((x - lo) / (hi - lo + 1e-6), 0, 1)


def main():
    struct = gd.panel_structure(n_markers=6, n_types=3, expr_frac=0.6, struct_seed=1)
    world = gd.generate_world(struct, rng=np.random.default_rng(1), with_artifacts=True)
    holder = world["AR"].Cycle

    holder.SHIFT_PX = dataclasses.replace(holder.SHIFT_PX, v=0.0)
    img0, _, _, cyc0 = gd.render_frame(world, seed=321, with_artifacts=True)
    holder.SHIFT_PX = dataclasses.replace(holder.SHIFT_PX, v=3.0)
    img3, _, _, cyc3 = gd.render_frame(world, seed=321, with_artifacts=True)

    # pick the non-reference channel with the largest realized shift
    mag = np.linalg.norm(cyc3["channel_offsets"], axis=1)
    c = int(np.argmax(mag))
    dy, dx = cyc3["channel_offsets"][c]
    names = world["PANEL"].names

    rgb = np.zeros((img0.shape[0], img0.shape[1], 3), np.float32)
    rgb[..., 0] = _norm(img0[..., c])   # registered  -> red
    rgb[..., 1] = _norm(img3[..., c])   # shifted      -> green

    fig, ax = plt.subplots(1, 3, figsize=(13, 4.6))
    ax[0].imshow(_norm(img0[..., c]), cmap="gray"); ax[0].set_title(f"{names[c]} @ SHIFT_PX=0")
    ax[1].imshow(_norm(img3[..., c]), cmap="gray"); ax[1].set_title(f"{names[c]} @ SHIFT_PX=3")
    ax[2].imshow(rgb)
    ax[2].set_title(f"overlay: red=registered, green=shifted\n"
                    f"cycle {cyc3['cycle_of'][c]}, (dy,dx)=({dy:+.2f},{dx:+.2f}) px")
    for a in ax:
        a.set_xticks([]); a.set_yticks([])
    fig.tight_layout()

    out = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                       "docs", "figures", "cycle_misregistration_check.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=120)
    print("wrote", out)
    print(f"channel {names[c]} cycle {cyc3['cycle_of'][c]} shift (dy,dx)=({dy:+.3f},{dx:+.3f})")


if __name__ == "__main__":
    main()
