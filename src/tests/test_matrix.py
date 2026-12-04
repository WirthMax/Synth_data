"""The endomysial sheath (v4 Phase 3, geometry/matrix.py): the first-order interface distance, the
carve width, the cell-cell area and the capped inflation.

Run from src/tests/ with synmac:
    /mnt/Vol_b/miniconda3/envs/synmac/bin/python -m pytest -q --import-mode=importlib test_matrix.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from geometry import matrix, partition

SP = (1.3, 0.65, 0.65)      # um per voxel (z, y, x)
SHAPE = (6, 40, 40)


def _two_cells(tilt=0.0):
    """Two cells with equal round metrics and equal weights on a periodic box: their interface is
    the plane bisecting their seeds (x = 0 for tilt 0), at distance |x| from any voxel. c0, nb in
    the partition layout, both cells candidates everywhere."""
    nz, ny, nx = SHAPE
    Z, Y, X = np.meshgrid(*[(np.arange(n) - (n - 1) / 2.0) * s for n, s in zip(SHAPE, SP)],
                          indexing="ij")
    a = np.array([-6.0, 0.0, 0.0])
    b = np.array([6.0, tilt * 6.0, 0.0])
    ca = (X - a[0]) ** 2 + (Y - a[1]) ** 2 + (Z - a[2]) ** 2
    cb = (X - b[0]) ** 2 + (Y - b[1]) ** 2 + (Z - b[2]) ** 2
    c0 = np.stack([ca.ravel(), cb.ravel()], 1).astype(np.float32)
    nb = np.tile(np.array([[0, 1]], np.int32), (c0.shape[0], 1))
    w = np.array([1e4, 1e4])              # both own everything they win: no matrix
    owner, _ = partition.assign(c0, nb, w, 2, float(np.prod(SP)))
    return c0, nb, w, owner, X, Y, Z, a, b


def test_interface_distance_is_the_plane_distance():
    c0, nb, w, owner, X, Y, Z, a, b = _two_cells()
    d = matrix.interface_distance(c0, nb, w, owner, SHAPE, SP, periodic=(False, False, False))
    exact = np.abs(X)                     # the bisecting plane is x = 0
    near = exact < 4.0
    assert np.abs(d[near] - exact[near]).max() < 0.05, np.abs(d[near] - exact[near]).max()


def test_interface_distance_tilted_plane():
    c0, nb, w, owner, X, Y, Z, a, b = _two_cells(tilt=0.5)
    d = matrix.interface_distance(c0, nb, w, owner, SHAPE, SP, periodic=(False, False, False))
    n = (b - a) / np.linalg.norm(b - a)
    mid = 0.5 * (a + b)
    exact = np.abs((X - mid[0]) * n[0] + (Y - mid[1]) * n[1] + (Z - mid[2]) * n[2])
    near = exact < 3.0
    assert np.abs(d[near] - exact[near]).max() < 0.05


def test_carve_width_and_area():
    c0, nb, w, owner, X, Y, Z, a, b = _two_cells()
    d = matrix.interface_distance(c0, nb, w, owner, SHAPE, SP, periodic=(False, False, False))
    endo = 2.0
    out = matrix.carve(owner, d, np.array([endo, endo])).reshape(SHAPE)
    gap_cols = np.flatnonzero((out[:, 20, :] < 0).all(0))
    width = len(gap_cols) * SP[2]
    assert abs(width - endo) <= SP[2] + 1e-6, width
    area = matrix.cell_cell_area(owner, SHAPE, SP, 2, periodic=(False, False, False))
    plane = SHAPE[0] * SP[0] * SHAPE[1] * SP[1]
    assert np.allclose(area, plane)


def test_inflate_caps_only_the_inflation():
    t = np.array([40.0, 40.0, 10.0])
    area = np.array([20.0, 20.0, 10.0])
    out, lost = matrix.inflate(t, area, np.ones(3), group=np.array([0, 0, 1]),
                               group_volume={0: 90.0, 1: 100.0})
    assert out[2] == 15.0                               # room: the full ENDO / 2 x area
    assert np.isclose(out[:2].sum(), 0.99 * 90.0)       # capped at 99% of its compartment
    assert np.all(out[:2] >= t[:2])                     # never below the cells' own targets
    assert 0.0 < lost < 1.0
