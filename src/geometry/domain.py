"""The v4 scene's domain and the few data structures every Stage 1 module shares.

THE RENDER BLOCK IS THE LATERAL PERIOD (Max, 2026-11-29): P = max(tile, 2 x the largest cell
diameter), a multiple of 32 px, so a long myocyte or a big adipocyte is never cut by its own image
across the wrap; the image tile is a central crop taken after the optics. Every block-shaped frozen
field on the tape (support3, dir_a..dir_e, struct_noise) is therefore drawn at the period's shape
and is periodic in y and x with exactly the block's lateral extent. In z the block is the
TISSUE_VOL planes around the focal plane, and the SOLVE runs on a thicker slab |z| <= z_half,
because cells reaching the section as caps have their centres well above or below it.

Everything here is in um: points (x, y, z), grids (z, y, x) as geometry.dropin.Grid (which is
unit-agnostic), periods named px, py.
"""
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from geometry import dropin

# DECLARATION ORDER IS PRIORITY: where two compartments claim a point, the earlier kind owns it.
# Glass first (no tissue), then a tube from its lumen outwards, septa before the lobules they wrap,
# lobules before the bundles that host them, and the background last -- it is the footprint minus
# everything above.
KIND_ORDER = ("glass", "lumen", "endothelium", "iel", "media", "adventitia", "septum", "lobule",
              "bundle", "background")
# NO KIND IS A WALL (Max, 2026-12-02: "the second option", a vessel as a cellular probability
# field). Every compartment only says where cells are BORN (geometry.seeding); the cells then share
# the tissue with every other cell, glass and lumens included, so every boundary in the labels --
# a lumen's edge, the line between endothelium and media -- is drawn by cells. A cell-free kind
# spawns nothing: the internal elastic lamina's band is a gap in the births between the endothelium
# and the media, and the lamina itself is laid on the endothelium's outer face by the matrix
# (geometry.matrix.lamina_sheet), so it follows those cells, not a cylinder. Until 2026-12-02 the
# lamina was a hard wall at a fixed depth of a circular tube, and every plane of a vessel showed a
# perfect ring of endothelium on it
CELL_FREE = frozenset(("glass", "lumen", "iel"))
NOT_TISSUE = frozenset(("glass", "lumen"))


@dataclass
class Domain:
    """The solve and render domain in um. `block` is the render block (the period laterally, the
    TISSUE_VOL planes in z, centred on z = 0); `coarse` the solve grid over |z| <= z_half."""
    px: float
    py: float
    z_half: float
    block: dropin.Grid
    coarse: dropin.Grid
    tile_px: int


def make_domain(block_shape, um_per_vox, z_ratio, z_half_um, tile_px, coarse_budget=1.2e6):
    """Both grids of a domain, in um. The block's voxels are (z_ratio, 1, 1) x um_per_vox; the
    coarse grid keeps the block's plane spacing in z over the slab and the finest lateral step of
    1, 2 or 4 block voxels that keeps it under `coarse_budget` voxels (geometry.dropin.coarse_grid,
    which is unit-agnostic)."""
    nz, ny, nx = (int(v) for v in block_shape)
    if ny % 32 or nx % 32:
        raise ValueError(f"block {block_shape} is not a multiple of 32 px laterally -- the period "
                         f"must be (the model's coarsest stride, and the pool's bins tile it). "
                         f"Round the period up with domain.period_px.")
    sp = (float(z_ratio) * um_per_vox, float(um_per_vox), float(um_per_vox))
    block = dropin.block_grid((nz, ny, nx), sp)
    coarse = dropin.coarse_grid((nz, ny, nx), sp, 2.0 * float(z_half_um), budget=coarse_budget)
    return Domain(px=nx * sp[2], py=ny * sp[1], z_half=float(z_half_um), block=block,
                  coarse=coarse, tile_px=int(tile_px))


def period_px(tile_px, d_max_um, um_per_vox):
    """The lateral period in px: max(tile, 2 x the largest cell diameter), rounded UP to a multiple
    of 32 px (the brief's field-of-view rule)."""
    need = max(float(tile_px), 2.0 * float(d_max_um) / float(um_per_vox))
    return int(32 * np.ceil(need / 32.0 - 1e-9))


class BlockField:
    """A block-shaped (z, y, x[, c]) frozen field evaluated anywhere in um: trilinear, wrapped
    laterally on the block's own period, LINEAR between block planes and CLAMPED outside them in z
    (extruded through the slab, as the legacy seed filter read it, but without the nearest-plane
    step a seed moving in z would otherwise feel)."""

    def __init__(self, values, block_grid):
        self.v = np.asarray(values, np.float32)
        self.g = block_grid
        if tuple(self.v.shape[:3]) != tuple(block_grid.shape):
            raise ValueError(f"field {self.v.shape} does not match the block {block_grid.shape}; "
                             f"draw it at the block (period) shape.")

    def at(self, pts):
        pts = np.asarray(pts, np.float64).reshape(-1, 3)
        nz, ny, nx = self.g.shape
        f = [(pts[:, 2 - a] - self.g.origin[a]) / self.g.spacing[a] for a in range(3)]
        fz = np.clip(f[0], 0.0, nz - 1.0)
        iz0 = np.minimum(np.floor(fz).astype(np.int64), max(nz - 2, 0))
        tz = fz - iz0 if nz > 1 else np.zeros_like(fz)
        iz1 = np.minimum(iz0 + 1, nz - 1)
        out = 0.0
        iy0 = np.floor(f[1]).astype(np.int64)
        ix0 = np.floor(f[2]).astype(np.int64)
        ty, tx = f[1] - iy0, f[2] - ix0
        for iz, wz in ((iz0, 1.0 - tz), (iz1, tz)):
            for iy, wy in ((iy0 % ny, 1.0 - ty), ((iy0 + 1) % ny, ty)):
                for ix, wx in ((ix0 % nx, 1.0 - tx), ((ix0 + 1) % nx, tx)):
                    w = (wz * wy * wx).astype(np.float32)
                    val = self.v[iz, iy, ix]
                    out = out + (w[:, None] * val if val.ndim == 2 else w * val)
        return np.asarray(out, np.float32)

    def on(self, grid):
        """The field on another grid (z, y, x[, c])."""
        Z, Y, X = np.meshgrid(*[grid.origin[a] + np.arange(grid.shape[a]) * grid.spacing[a]
                                for a in range(3)], indexing="ij")
        vals = self.at(np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1))
        return vals.reshape(tuple(grid.shape) + vals.shape[1:])


@dataclass
class Compartment:
    """One region of the tissue: where it is (phi, um, < 0 inside), which way its cells point
    (frame: pts -> (e1, e2, e3) unit vectors (n, 3) each, and a coherence S (n,) in [0, 1]), and
    what it spawns (recipe; None for a cell-free kind). `key` is structural -- ('tube', i, 'media'),
    ('bundle', i), ('background',) -- never a running index, so draws keyed on it survive a theta
    change that adds or removes another compartment. `thickness_um` is set for layers and sheets
    (a ring arrangement layers across it); `chart` carries a tube's centreline data;
    `depth` on a tube's cellular layers: pts -> um from the layer's inner (lumen-side) face, so a
    ring arrangement stacks its rings from the lumen outwards; `spawn_phi` (None = phi) the region
    whose soft indicator its spawn field multiplies into the priority product
    (geometry.seeding.spawn_fields): a nested layer's is everything inside its OUTER face, because
    the layers within claim the rest -- its own inner face would ramp the same boundary twice."""
    cid: int
    kind: str
    key: tuple
    phi: Callable
    frame: Callable
    recipe: object = None
    thickness_um: float = None
    chart: dict = field(default=None)
    depth: Callable = None
    spawn_phi: Callable = None
