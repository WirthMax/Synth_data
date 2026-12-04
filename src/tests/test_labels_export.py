"""Phase 2 tests for exact label export (labels_export.build_frame_labels).

Run from src/ with the generation env:
    /mnt/Vol_b/miniconda3/envs/synmac/bin/python -m pytest tests/test_labels_export.py -v
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config as cfg
from labels_export import build_frame_labels


def _paint(canvas, cid, top, left, h, w):
    """Paint an h x w block of instance id `cid`; returns pixel count."""
    canvas[top:top + h, left:left + w] = cid
    return h * w


def _synthetic():
    """A 2D instance map with cells of controlled size and type, no 3D volumes needed."""
    H = W = 64
    inst = np.zeros((H, W), np.int32)
    types, r_short, centres = {}, {}, {}
    #  id : (type, area)  -- T0 present (3 visible), T1 not present (2 visible), T2 invisible only
    spec = {1: ("T0", (3, 3, 10, 10)),   # 100 px visible
            2: ("T0", (3, 20, 10, 10)),  # visible
            3: ("T0", (3, 40, 10, 10)),  # visible  -> T0 has 3 visible => present
            4: ("T0", (20, 3, 2, 2)),    # 4 px  -> invisible (below min_area 15)
            5: ("T1", (20, 20, 8, 8)),   # visible
            6: ("T1", (20, 40, 8, 8)),   # visible  -> T1 has 2 visible => NOT present
            7: ("T2", (40, 3, 2, 2))}    # 4 px  -> invisible, T2 has 0 visible
    for cid, (t, (top, left, h, w)) in spec.items():
        _paint(inst, cid, top, left, h, w)
        types[cid] = t
        # a cell whose nominal cross-section (pi 6^2 = 113 px) matches the painted blocks: since
        # cfg.VIS["min_frac"] a cell must show >= 8% of its own cross-section to count as visible
        r_short[cid] = 6.0
        centres[cid] = (0.0, 0.0, 0.0)
    info = dict(r_short_vox=r_short, centres_vox=centres, arch=None)
    type_names = ["T0", "T1", "T2"]
    return inst, types, info, type_names


def test_sliver_of_a_big_cell_is_invisible():
    """An 8 x 8 = 64 px profile is a visible cell for a small type and a sliver of a big one:
    at RADIUS 24 the cross-section is pi 24^2 = 1810 px and 8% of it is 145 px."""
    inst, types, info, type_names = _synthetic()
    info["r_short_vox"][5] = 24.0
    out = build_frame_labels(cell2d=inst, nuc_labels3d=None, field=None, types=types, info=info,
                             type_names=type_names, opt=None)
    cells = {int(r["id"]): r for r in out["cells"]}
    assert cells[5]["visible"] == False and cells[6]["visible"] == True
    assert (out["type_map"][inst == 5] == 255).all()        # ignore, not background


def test_visibility_present_and_ignore():
    inst, types, info, type_names = _synthetic()
    out = build_frame_labels(cell2d=inst, nuc_labels3d=None, field=None, types=types, info=info,
                             type_names=type_names, opt=None)
    cells = {int(r["id"]): r for r in out["cells"]}

    # visibility: the two 4-px cells are invisible, the rest visible
    assert cells[4]["visible"] == False and cells[7]["visible"] == False
    assert all(cells[i]["visible"] for i in (1, 2, 3, 5, 6))

    # present: T0 (3 visible) present; T1 (2 visible) and T2 (0) not present
    assert out["present"].tolist() == [True, False, False]

    tm = out["type_map"]
    # visible cells of the present type T0 (idx 1) carry their type index
    for i in (1, 2, 3):
        assert set(np.unique(tm[inst == i]).tolist()) == {1}
    # invisible cells OR non-present types -> ignore
    for i in (4, 5, 6, 7):
        assert set(np.unique(tm[inst == i]).tolist()) == {cfg.IGNORE_LABEL}
    # background stays 0
    assert tm[inst == 0].max() == 0


def test_type_map_agrees_with_inst_and_table():
    inst, types, info, type_names = _synthetic()
    out = build_frame_labels(cell2d=inst, nuc_labels3d=None, field=None, types=types, info=info,
                             type_names=type_names, opt=None)
    present = out["present"]
    for r in out["cells"]:
        vals = np.unique(out["type_map"][inst == r["id"]]).tolist()
        if r["visible"] and present[r["type_idx"] - 1]:
            assert vals == [r["type_idx"]]
        else:
            assert vals == [cfg.IGNORE_LABEL]


def test_inst_matches_input_and_no_mutation():
    inst, types, info, type_names = _synthetic()
    inst_copy = inst.copy()
    out = build_frame_labels(cell2d=inst, nuc_labels3d=None, field=None, types=types, info=info,
                             type_names=type_names, opt=None)
    # inst export equals the input instance map, and the input was not mutated
    assert np.array_equal(out["inst"], inst.astype(np.uint32))
    assert np.array_equal(inst, inst_copy)
    assert out["inst"].dtype == np.uint32


# ---------- integration: one full render exercises nuc + context + optics ----------
@pytest.fixture(scope="module")
def rendered():
    import gen_dataset as gd
    struct = gd.panel_structure(n_markers=5, n_types=4, expr_frac=0.6, struct_seed=3)
    w = gd.generate_world(struct, rng=np.random.default_rng(3), with_artifacts=True)
    img, mask, gj, cyc, L = gd.render_frame(w, seed=77, with_artifacts=True)
    return img, L


def test_full_render_label_consistency(rendered):
    img, L = rendered
    inst, tm, cm, nuc = L["inst"], L["type_map"], L["context_map"], L["nuc"]
    # type_map agrees with inst + cells table at every present pixel
    present = L["present"]
    for r in L["cells"]:
        vals = np.unique(tm[inst == r["id"]]).tolist()
        expect = [r["type_idx"]] if (r["visible"] and present[r["type_idx"] - 1]) else [cfg.IGNORE_LABEL]
        assert vals == expect
    # context_map values are valid context ids (0..len(CONTEXT_KINDS))
    assert cm.max() <= len(cfg.CONTEXT_KINDS)
    # nucleus pixels sit only on visible cells (and inside some cell)
    vis_ids = {int(r["id"]) for r in L["cells"] if r["visible"]}
    nuc_on_cells = inst[nuc > 0]
    assert np.all(nuc_on_cells > 0)
    assert set(np.unique(nuc_on_cells).tolist()).issubset(vis_ids)


def test_render_determinism_image_unchanged(rendered):
    import gen_dataset as gd
    img0, _ = rendered
    struct = gd.panel_structure(n_markers=5, n_types=4, expr_frac=0.6, struct_seed=3)
    w = gd.generate_world(struct, rng=np.random.default_rng(3), with_artifacts=True)
    img1, _, _, _, _ = gd.render_frame(w, seed=77, with_artifacts=True)
    # exporting labels is a pure readout: the rendered image is unchanged / deterministic
    assert np.array_equal(img0, img1)
