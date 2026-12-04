"""SDF primitives (v4 Phase 3, geometry/sdf.py): signs, zero sets, periodicity, and the two
continuity promises compartments rely on -- smooth_volume and level_sdf do not step when a boundary
moves by less than a voxel.

Run from src/tests/ with synmac:
    /mnt/Vol_b/miniconda3/envs/synmac/bin/python -m pytest -q --import-mode=importlib test_sdf.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from geometry import sdf

SP = (1.3, 0.65, 0.65)          # um per voxel, (z, y, x): the 512 px solve grid at h = 2


def _grid(shape=(24, 64, 64), spacing=SP):
    """Voxel centres in um as (z, y, x) arrays, centred on the block."""
    ax = [(np.arange(n) - (n - 1) / 2.0) * s for n, s in zip(shape, spacing)]
    return np.meshgrid(*ax, indexing="ij")


def _sphere(c_xyz, r, shape=(24, 64, 64), spacing=SP):
    Z, Y, X = _grid(shape, spacing)
    return np.sqrt((X - c_xyz[0]) ** 2 + (Y - c_xyz[1]) ** 2 + (Z - c_xyz[2]) ** 2) - r


def test_min_image_wraps_lateral_only():
    d = np.array([[30.0, -25.0, 40.0], [-10.0, 10.0, -40.0]])
    out = sdf.min_image(d, px=40.0, py=40.0)
    assert np.allclose(out, [[-10.0, 15.0, 40.0], [-10.0, 10.0, -40.0]])
    assert np.allclose(sdf.min_image(d), d)                  # open axes are left alone


def test_boolean_operations_signs():
    a = _sphere((-3.0, 0.0, 0.0), 6.0)
    b = _sphere((3.0, 0.0, 0.0), 6.0)
    ins_a, ins_b = a < 0, b < 0
    assert np.array_equal(sdf.union(a, b) < 0, ins_a | ins_b)
    assert np.array_equal(sdf.intersect(a, b) < 0, ins_a & ins_b)
    assert np.array_equal(sdf.difference(a, b) < 0, ins_a & ~ins_b)
    assert np.array_equal(sdf.offset(a, 1.0) < 0, a < 1.0)


def test_shell_is_the_layer_between_offsets():
    rho = _sphere((0.0, 0.0, 0.0), 0.0)              # distance from a point
    wall = sdf.shell(rho, 4.0, 6.0)
    inside = wall < 0
    assert np.array_equal(inside, (rho > 4.0) & (rho < 6.0))
    # half the thickness deep at the mid radius
    mid = np.abs(rho - 5.0) < 0.05
    assert np.allclose(wall[mid], -1.0, atol=0.06)


def test_smooth_union_bounds():
    a = _sphere((-3.0, 0.0, 0.0), 6.0)
    b = _sphere((3.0, 0.0, 0.0), 6.0)
    for h in (0.25, 1.0):
        s = sdf.smooth_union(a, b, h)
        assert np.all(s <= np.minimum(a, b) + 1e-6)
        assert np.all(s >= np.minimum(a, b) - h * np.log(2.0) - 1e-6)
    eq = np.isclose(a, b)
    assert np.allclose(sdf.smooth_union(a, b, 1.0)[eq], a[eq] - np.log(2.0), atol=1e-6)
    assert np.allclose(sdf.smooth_union(a, b, 1e-9), np.minimum(a, b))


def test_smooth_volume_accurate_and_continuous():
    dv = float(np.prod(SP))
    h = min(SP)
    exact = lambda r: 4.0 / 3.0 * np.pi * r ** 3
    # radius 4 voxels of the COARSEST axis and up: within 1% of the exact volume
    for r in (5.2, 7.0, 9.5):
        v = sdf.smooth_volume(_sphere((0.3, -0.2, 0.1), r), dv, h)
        assert abs(v / exact(r) - 1.0) < 0.01, (r, v / exact(r))
    # a boundary moved by 1/100 of a voxel, five times over: every step moves the volume by about
    # the exact amount (whole-voxel counts move by however many voxel centres it happened to cross)
    r, dr = 7.0, 0.0065
    dexact = 4.0 * np.pi * r ** 2 * dr
    v = [sdf.smooth_volume(_sphere((0.3, -0.2, 0.1), r + k * dr), dv, h) for k in range(6)]
    steps = np.diff(v)
    assert np.all((steps > 0.8 * dexact) & (steps < 1.2 * dexact)), (steps / dexact)


def test_level_sdf_slides_with_the_level():
    Z, Y, X = _grid()
    psi = -np.sqrt(X ** 2 + Y ** 2 + (0.5 * Z) ** 2)       # smooth, max at the centre
    phi = sdf.level_sdf(psi, -8.0, SP)
    assert np.array_equal(phi < 0, psi > -8.0)
    # near the boundary, in the mid plane, it is the distance to the level set (|grad psi| = 1)
    mid = (np.abs(Z) < 0.7) & (np.abs(psi + 8.0) < 1.0)
    assert np.allclose(phi[mid], -(psi[mid] + 8.0), atol=0.05)
    # continuous in the level: raising it by 1/100 voxel moves phi up by delta / |grad psi|
    # (1 in the mid plane, 2 at the poles of this field), never by a voxel
    delta = 0.0065
    d = sdf.level_sdf(psi, -8.0 + delta, SP) - phi
    near = np.abs(phi) < 3.0
    assert d[near].min() > 0.0 and d[near].max() < 3.0 * delta, (d[near].min(), d[near].max())


def test_mask_sdf_binary_and_periodic():
    shape = (8, 64, 64)
    sp = (1.3, 0.65, 0.65)
    Z, Y, X = _grid(shape, sp)
    true = np.sqrt(X ** 2 + Y ** 2 + Z ** 2) - 9.0
    phi = sdf.mask_sdf(true < 0, sp)
    assert np.array_equal(phi < 0, true < 0)
    edge = np.abs(true) < 2.0
    assert np.abs(phi[edge] - true[edge]).max() < 0.7       # about one voxel, as any EDT
    # a slab on the x = 0 edge: two voxels to its left ACROSS THE WRAP, a periodic distance sees
    # it there; an open one has to go the long way round, 59 voxels
    m = np.zeros(shape, bool)
    m[:, :, :4] = True
    per = sdf.mask_sdf(m, sp, periodic=(False, True, True))
    opn = sdf.mask_sdf(m, sp, periodic=(False, False, False))
    assert np.isclose(per[0, 0, 62], 2 * sp[2] - 0.5 * sp[2], atol=1e-5)
    assert np.isclose(opn[0, 0, 62], 59 * sp[2] - 0.5 * sp[2], atol=1e-5)
    assert np.all(sdf.mask_sdf(np.zeros(shape, bool), sp) > 1e5)
    assert np.all(sdf.mask_sdf(np.ones(shape, bool), sp) < -1e5)
