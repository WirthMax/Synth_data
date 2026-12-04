"""The instance head on a larger input (run16, 512 px regions): the covering window grid, the stitch
of window maps back to the input, the per-window instance truth, and that a 160 px tile is still
the one-window old path. Standalone script (synmodel env, torch only), like test_model_v3.py:

    /mnt/Vol_b/miniconda3/envs/synmodel/bin/python tests/test_windows_v3.py
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from losses_v3 import window_targets
from model_v3 import INST_WIN, ModelV3, decode_queries, decode_region, stitch_windows, window_grid


def test_grid_covers_with_overlap():
    assert window_grid(160, 160) == [(0, 0)]
    for S in (192, 320, 512, 1024):
        g = window_grid(S, S)
        ys = sorted({y for y, _ in g})
        assert all(y % 4 == 0 for y in ys), ys
        assert ys[0] == 0 and ys[-1] == S - INST_WIN, ys
        gaps = np.diff(ys)
        assert (gaps <= INST_WIN - 32).all() or len(ys) == 2, (S, ys)
        cover = np.zeros((S, S), int)
        for y, x in g:
            cover[y:y + INST_WIN, x:x + INST_WIN] += 1
        assert cover.min() >= 1, S
    assert len(window_grid(512, 512)) == 16


def test_stitch_takes_the_nearest_window():
    win = torch.tensor([(0, y, x) for y, x in window_grid(512, 512)])
    vals = torch.arange(len(win), dtype=torch.float32)[:, None, None, None].expand(-1, 1, INST_WIN, INST_WIN)
    out = stitch_windows(vals.contiguous(), win, 1, 512, 512)[0, 0]
    cen = win[:, 1:].float() + (INST_WIN - 1) / 2.0
    for y, x in ((0, 0), (150, 140), (260, 400), (511, 511), (300, 170)):
        inside = [(i, max(abs(cen[i, 0] - y), abs(cen[i, 1] - x)).item()) for i, (_, y0, x0) in
                  enumerate(win.tolist()) if y0 <= y < y0 + INST_WIN and x0 <= x < x0 + INST_WIN]
        assert int(out[y, x]) == min(inside, key=lambda t: t[1])[0], (y, x)
    one = torch.randn(1, 3, INST_WIN, INST_WIN)
    assert torch.equal(stitch_windows(one, torch.tensor([[0, 0, 0]]), 1, INST_WIN, INST_WIN)[0], one[0])


def test_window_targets():
    gt = torch.zeros(320, 320, dtype=torch.long)
    gt[10:40, 10:40] = 1                 # whole inside window (0, 0)
    gt[150:170, 50:90] = 2               # cut by the window edge at y = 160: 10 rows of 40 px inside
    gt[158:200, 100:103] = 3             # cut to a 2 x 3 = 6 px sliver inside window (0, 0)
    gt[200:220, 200:220] = 4             # outside window (0, 0)
    nuc = gt > 0
    ign = torch.zeros_like(nuc)
    tt = dict(inst_j=torch.tensor([0, 1, 2, 3]), inst_ctx=torch.tensor([0, 1, 0, 1]))
    g, nu, ig, t2 = window_targets(gt, nuc, ign, tt, 0, 0, INST_WIN)
    assert int(g.max()) == 2 and set(torch.unique(g).tolist()) == {0, 1, 2}
    assert t2["inst_j"].tolist() == [0, 1] and t2["inst_ctx"].tolist() == [0, 1]
    assert bool(ig[158:160, 100:103].all()) and int(ig.sum()) == 6           # the sliver is ignore
    # a window that is the whole input changes nothing
    g, nu, ig, t2 = window_targets(gt[:160, :160], nuc[:160, :160], ign[:160, :160],
                                   dict(inst_j=torch.tensor([0, 1, 2]), inst_ctx=torch.tensor([0, 1, 0])),
                                   0, 0, INST_WIN)
    assert torch.equal(g, gt[:160, :160]) and not bool(ig.any()) and t2["inst_j"].tolist() == [0, 1, 2]


def test_tile_is_one_window_and_region_runs():
    torch.manual_seed(0)
    m = ModelV3(K=6, T=2, n_queries=24, use_flow=False).eval()
    with torch.no_grad():
        x = torch.rand(1, 4, INST_WIN, INST_WIN)
        o = m(x, tags=torch.zeros(1, 4, 32))
        assert o["inst"]["win"].tolist() == [[0, 0, 0]] and o["inst"]["cell"].shape == (1, 24, 160, 160)
        lab, nl, pr = decode_region(o["inst"], 0, INST_WIN, INST_WIN, exist_thr=0.0)
        ref = decode_queries(o["inst"], 0, exist_thr=0.0)
        assert np.array_equal(lab, ref[0]) and np.array_equal(nl, ref[1])
        x = torch.rand(2, 4, 320, 320)
        o = m(x, tags=torch.zeros(2, 4, 32))
        assert o["inst"]["exist"].shape[0] == 2 * len(window_grid(320, 320))
        assert torch.isfinite(o["marker"]["mu"]).all()
        lab, nl, pr = decode_region(o["inst"], 1, 320, 320, exist_thr=0.0, min_area=0, overlap_thr=0.0)
        assert lab.shape == (320, 320)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
