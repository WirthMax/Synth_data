"""A 3D scene as a file PowerPoint can insert: binary glTF 2.0 (.glb). Display only.

The notebooks look at geometry through plotly figures -- `viewer3d.scene3d`, `plot.
plot_surface_rgb_html` -- and the figure is the thing worth putting on a slide. So this module
reads the geometry straight out of the figure rather than re-marching the volumes: what lands in
the file is exactly what the notebook showed -- the same triangles, the same per-type colours, the
same translucent membranes over opaque nuclei -- and any figure exports the same way. In a
notebook it is one line under the viewer cell:

    save_glb(fig, "../renders/tissue_block.glb")

and in PowerPoint: Insert > 3D Models > This Device.

Why .glb and not the other formats PowerPoint takes (.obj, .stl, .fbx, .ply, .3mf): it is ONE
self-contained file that carries colour AND transparency per material. STL has no colour at all,
and OBJ keeps its colours in a sidecar .mtl that is lost the moment the .obj is copied on its own.

What carries over, by trace type:
  Mesh3d      as it is.
  Surface     the parametric grid, each quad split into two triangles, coloured by its colourscale.
  Volume      the nested iso-shells plotly.js actually draws for it (`surface_count` of them),
              each a translucent closed surface -- so a raymarched marker volume becomes the same
              stack of shells on the slide. Isosurface traces go the same way.
  lines       the per-cell wireframe `edges=True` draws, the section box: no surface, skipped and
              listed.
The focal plane is a mesh but an overlay, and is left out unless asked for (`exclude=()`).

Frames: plotly's (x, y, z) is (col, row, depth) with depth up; glTF is Y-up and a viewer opens
looking down -Z. The scene is rotated so the slide opens on the SAME view the notebook camera
showed (`view="viewer"`), or en face the way the section is imaged (`view="top"`). It is a pure
rotation (determinant +1), so the outward winding survives, and the model is centred on its
bounding box so PowerPoint's rotate handle turns it about its middle. One file unit is one plot
unit: microns when the figure was built with `opt=`, voxels without. glTF calls its unit a metre;
PowerPoint scales a model to fit its frame on insert anyway.

Transparent materials render correctly in PowerPoint (confirmed on the scene3d exports,
2026-12-02). Per-vertex colour (only a Mesh3d with more than MAX_MATERIALS face colours uses it)
has not been looked at there yet, hence its VERIFY.
"""

import json
import re
import struct
from pathlib import Path

import numpy as np

from viewer3d import DEFAULT_CAMERA


#: above this many distinct face colours in one Mesh3d, one material per colour stops being sane
#: (marker-RGB colouring gives nearly every triangle its own) and the colour moves onto the
#: vertices instead -- at the price of unsharing them, three vertices per triangle
MAX_MATERIALS = 64

#: a colourscale-coloured Surface is quantised to this many colours, one material each, rather
#: than taking the vertex-colour path: materials are what PowerPoint is known to render, and 32
#: steps of a smooth scale do not band visibly on a curved, lit surface
SCALE_LEVELS = 32

#: name -> (eye, up), both in plotly's (x, y, z) = (col, row, depth). The eye is the direction
#: from the scene towards the camera, exactly as plotly's `camera.eye`.
VIEWS = {
    "viewer": (DEFAULT_CAMERA, (0.0, 0.0, 1.0)),       # what scene3d opens on
    "top": ((0.0, 0.0, -1.0), (0.0, -1.0, 0.0)),       # en face, laid out like imshow: row 0 at
                                                       # the top, col increasing to the right
    "side": ((0.0, -1.0, 0.0), (0.0, 0.0, 1.0)),       # edge-on, depth up
}

# plotly.js's named opacity scales for Volume, as (position, opacity) ramps
_OPACITYSCALES = {"uniform": ((0.0, 1.0), (1.0, 1.0)), "max": ((0.0, 0.0), (1.0, 1.0)),
                  "min": ((0.0, 1.0), (1.0, 0.0)),
                  "extremes": ((0.0, 1.0), (0.5, 0.0), (1.0, 1.0))}

# a Mesh3d with neither `color` nor `facecolor` is drawn by plotly from its intensity colourscale,
# which has no single colour to carry over
_FALLBACK = "#9aa4b2"

_GLB_MAGIC, _CHUNK_JSON, _CHUNK_BIN = 0x46546C67, 0x4E4F534A, 0x004E4942
_FLOAT, _UINT = 5126, 5125
_ARRAY_BUFFER, _ELEMENT_ARRAY_BUFFER = 34962, 34963

_RGB_FN = re.compile(r"rgba?\(([^)]*)\)", re.IGNORECASE)


def _rgba(colour):
    """Any colour plotly accepts on a trace -> (r, g, b, a) in sRGB [0, 1]."""
    if isinstance(colour, (tuple, list, np.ndarray)):
        c = [float(v) for v in colour]
        if max(c[:3]) > 1.0:
            c[:3] = [v / 255.0 for v in c[:3]]
        return tuple(c[:3]) + ((c[3],) if len(c) > 3 else (1.0,))
    s = str(colour).strip()
    m = _RGB_FN.fullmatch(s)
    if m:
        v = [float(t) for t in m.group(1).split(",")]
        return (v[0] / 255.0, v[1] / 255.0, v[2] / 255.0, v[3] if len(v) > 3 else 1.0)
    from matplotlib.colors import to_rgba
    try:
        return tuple(float(t) for t in to_rgba(s))
    except ValueError as e:
        raise ValueError(f"cannot read the colour {colour!r} off the figure. Give the trace a hex "
                         f"('#AB63FA'), 'rgb(r, g, b)' or a CSS colour name, the way scene3d's "
                         f"colours= does.") from e


def _linear(c):
    """sRGB -> linear light. glTF material and vertex colours are LINEAR, so a hex colour written
    as-is renders visibly paler on the slide than it did in the notebook."""
    c = np.asarray(c, np.float32)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(np.float32)


def _colourscale(cs, t, reverse=False):
    """A plotly colourscale read at positions `t` in [0, 1] -> (n, 4) sRGB + alpha, interpolated
    channel by channel, alpha included, as plotly.js does. The alpha matters: plot.py and
    viewer3d.CHANNEL_SCALES fade a marker to rgba(0,0,0,0) at its low end on purpose, so the dim
    shells of overlaid channels composite instead of occluding each other."""
    if cs is None or isinstance(cs, str):
        from plotly.colors import get_colorscale
        cs = get_colorscale(cs or "Plasma")                # plotly's default sequential scale
    pos = np.array([float(p) for p, _ in cs])
    col = np.array([_rgba(c) for _, c in cs], np.float64)
    t = np.clip(np.asarray(t, np.float64), 0.0, 1.0)
    if reverse:
        t = 1.0 - t
    return np.stack([np.interp(t, pos, col[:, c]) for c in range(4)], -1).astype(np.float32)


def _opacityscale(osc, t):
    if osc is None or isinstance(osc, str):
        osc = _OPACITYSCALES[osc or "uniform"]
    pos, op = np.asarray(osc, np.float64).T
    return np.interp(np.asarray(t, np.float64), pos, op).astype(np.float32)


def _view_rotation(view):
    """The rotation taking plotly (x, y, z) to glTF (right, up, towards the camera) for a view.

    Rows are the camera's right, up and backward axes, so the glTF viewer's default front camera
    (on +Z, Y up) sees what a plotly camera at `eye` with that `up` saw. Built as up x forward, so
    the determinant is +1 and the triangle winding -- hence which side is outside -- is kept.
    """
    if isinstance(view, str):
        if view not in VIEWS:
            raise ValueError(f"unknown view {view!r}. Use one of {sorted(VIEWS)}, or pass a "
                             f"plotly-style camera eye (x, y, z) such as {DEFAULT_CAMERA}.")
        eye, up = VIEWS[view]
    else:
        eye, up = view, (0.0, 0.0, 1.0)
    f = np.asarray(eye, np.float64)
    f = f / (np.linalg.norm(f) + 1e-12)
    u = np.asarray(up, np.float64)
    u = u - (u @ f) * f
    if np.linalg.norm(u) < 1e-6:
        # looking straight along the up hint (a custom eye down the depth axis): fall back to
        # the image convention, row 0 at the top
        u = np.array([0.0, -1.0, 0.0]) - (-f[1]) * f
    u = u / (np.linalg.norm(u) + 1e-12)
    return np.stack([np.cross(u, f), u, f])


def _outward(xyz, faces):
    """Wind a closed surface outward, by measuring: its divergence-theorem volume is positive
    exactly when it is (the same test as viewer3d._orient, in the plotly frame). An iso-shell
    around a hollow high region winds its inner wall towards the hollow, which is right. An open
    surface has no outside and its sign is noise -- harmless, every material being double-sided."""
    t = xyz[faces]
    vol = float(np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum())
    return faces[:, ::-1] if vol < 0.0 else faces


def _alpha(trace, name, opacity):
    own = 1.0 if trace.opacity is None else float(trace.opacity)
    if isinstance(opacity, dict):
        return float(opacity.get(name, own))
    return own if opacity is None else float(opacity)


def _mesh3d_mesh(t):
    if t.x is None or t.i is None:
        return "mesh3d without explicit i/j/k triangles"
    xyz = np.stack([np.asarray(t.x, np.float64), np.asarray(t.y, np.float64),
                    np.asarray(t.z, np.float64)], 1)
    faces = np.stack([np.asarray(t.i), np.asarray(t.j), np.asarray(t.k)], 1).astype(np.int64)
    if t.facecolor is not None and len(t.facecolor) == len(faces):
        names, idx = np.unique(np.asarray(t.facecolor, dtype=str), return_inverse=True)
    else:
        names, idx = np.array([t.color or _FALLBACK]), np.zeros(len(faces), np.int64)
    lut = np.array([_rgba(c) for c in names], np.float32)
    return xyz, faces, lut, np.asarray(idx).ravel(), [str(c) for c in names]


def _surface_mesh(t):
    """A go.Surface -- a parametric (row, col) grid -- as triangles: every grid quad split in two,
    coloured by the colourscale at the quad's mean `surfacecolor` (z when there is none, as plotly
    does), quantised to SCALE_LEVELS. Zero-area triangles -- a sphere's poles, where a whole row of
    the grid collapses to one point -- and any touching a NaN gap are dropped."""
    z = np.asarray(t.z, np.float64)
    x = np.asarray(t.x, np.float64) if t.x is not None else np.arange(z.shape[1], dtype=np.float64)
    y = np.asarray(t.y, np.float64) if t.y is not None else np.arange(z.shape[0], dtype=np.float64)
    if x.ndim == 1:
        x = np.broadcast_to(x[None, :], z.shape)
    if y.ndim == 1:
        y = np.broadcast_to(y[:, None], z.shape)
    xyz = np.stack([x.ravel(), y.ravel(), z.ravel()], 1)
    g = np.arange(z.size).reshape(z.shape)
    a, b, c, d = g[:-1, :-1].ravel(), g[1:, :-1].ravel(), g[1:, 1:].ravel(), g[:-1, 1:].ravel()
    faces = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)]).astype(np.int64)
    tri = xyz[faces]
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    ok = np.isfinite(area)
    ok &= area > 1e-12 * max(float(area[ok].max()) if ok.any() else 0.0, 1e-30)
    faces = faces[ok]
    if not len(faces):
        return "no triangles"
    s = np.asarray(t.surfacecolor if t.surfacecolor is not None else t.z, np.float64).ravel()
    lo = float(t.cmin) if t.cmin is not None else float(np.nanmin(s))
    hi = float(t.cmax) if t.cmax is not None else float(np.nanmax(s))
    sf = s[faces].mean(1)
    sf = np.where(np.isfinite(sf), sf, lo)
    idx = np.rint(np.clip((sf - lo) / max(hi - lo, 1e-12), 0.0, 1.0)
                  * (SCALE_LEVELS - 1)).astype(np.int64)
    lut = _colourscale(t.colorscale, np.arange(SCALE_LEVELS) / (SCALE_LEVELS - 1), t.reversescale)
    return xyz, _outward(xyz, faces), lut, idx, [f"step {j}" for j in range(SCALE_LEVELS)]


def _volume_mesh(t, shells=None):
    """A go.Volume (or go.Isosurface) as the nested shells plotly.js draws for it: `surface_count`
    isosurfaces evenly spaced from isomin to isomax, each coloured by the colourscale at its level
    (over cmin..cmax, which default to the iso range) and made translucent by the colourscale's
    own alpha there -- or by `opacityscale` when the trace sets one, which plotly.js lets REPLACE
    the colourscale alpha rather than multiply it (viewer3d's volume mode sets both). The trace's
    `opacity` is applied on top, like any other trace. A shell that comes out invisible
    (alpha < 1e-3) is not written.

    The lattice is rebuilt from the flat x/y/z/value by sorting each coordinate, so it does not
    matter which axis the caller made vary fastest. Each shell is closed against a padding below
    the data minimum: where plotly, with caps off, would leave a shell open at the edge of the
    grid, the file has a lid. The marker volumes here are cropped round the cell with a margin
    and zero outside it, so their shells never reach the edge anyway.
    """
    from skimage.measure import marching_cubes
    x, y, z, v = (np.asarray(a, np.float64).ravel() for a in (t.x, t.y, t.z, t.value))
    axes = [np.unique(a) for a in (x, y, z)]
    vmin, vmax = float(np.nanmin(v)), float(np.nanmax(v))
    grid = np.full([len(a) for a in axes], vmin - 1.0, np.float32)
    grid[tuple(np.searchsorted(a, c) for a, c in zip(axes, (x, y, z)))] = \
        np.where(np.isfinite(v), v, vmin - 1.0)
    grid = np.pad(grid, 1, constant_values=vmin - 1.0)
    lo = float(t.isomin) if t.isomin is not None else vmin
    hi = float(t.isomax) if t.isomax is not None else vmax
    n = int(shells or (t.surface.count if t.surface is not None and t.surface.count else 2))
    levels = np.linspace(lo, hi, n)
    c_lo = float(t.cmin) if t.cmin is not None else lo
    c_hi = float(t.cmax) if t.cmax is not None else hi
    tc = np.clip((levels - c_lo) / max(c_hi - c_lo, 1e-12), 0.0, 1.0)
    lut = _colourscale(t.colorscale, tc, t.reversescale)
    if t.opacityscale is not None:
        lut[:, 3] = _opacityscale(t.opacityscale, tc)

    parts, idx = [], []
    for j, lev in enumerate(levels):
        if lut[j, 3] < 1e-3 or not (grid.min() < lev < grid.max()):
            continue
        try:
            vert, f, _, _ = marching_cubes(grid, float(lev), allow_degenerate=False)
        except (ValueError, RuntimeError):
            continue
        vert = vert - 1.0                                      # undo the pad
        xyz = np.stack([np.interp(vert[:, k], np.arange(len(axes[k])), axes[k])
                        for k in range(3)], 1)
        parts.append((xyz, _outward(xyz, f.astype(np.int64))))
        idx.append(np.full(len(f), j, np.int64))
    if not parts:
        return "no visible iso-shell between isomin and isomax"
    offs = np.cumsum([0] + [len(p[0]) for p in parts])[:-1]
    xyz = np.concatenate([p[0] for p in parts])
    faces = np.concatenate([p[1] + o for p, o in zip(parts, offs)])
    return xyz, faces, lut, np.concatenate(idx), [f"iso {lv:.4g}" for lv in levels]


def _compact(lut, idx, names):
    """Only the colours some face uses, each once -- so a solid colourscale is one material, not
    SCALE_LEVELS identical ones."""
    used = np.unique(idx)
    _, first, inv = np.unique(np.round(lut[used], 5), axis=0, return_index=True,
                              return_inverse=True)
    remap = np.zeros(len(lut), np.int64)
    remap[used] = np.asarray(inv).ravel()
    return lut[used][first], remap[idx], [names[used[k]] for k in first]


def figure_meshes(fig, exclude=("focal plane",), opacity=None, shells=None):
    """The surfaces of a plotly figure as plain arrays, plus a list of what was left out and why.

    Returns ``(meshes, left_out)``. Each mesh is a dict: "name", "xyz" (N, 3) in plotly's
    (x, y, z), "faces" (F, 3), "lut" (K, 4) the distinct colours as sRGB + alpha, "idx" (F,) each
    face's row in the lut, "colours" (K,) a label per colour for the material names.

    Hidden traces (`visible=False` or `"legendonly"`) and any trace NAMED in `exclude` are left
    out, so are line traces. `opacity` overrides the figure's: one float for every trace, or a
    dict {trace name: alpha} for some. `shells` overrides every Volume's `surface_count` -- fewer
    shells, a lighter file and a sparser stack.
    """
    meshes, left_out = [], []
    for n, t in enumerate(fig.data):
        name = t.name or f"{t.type} {n}"
        if t.visible in (False, "legendonly"):
            left_out.append(f"{name} (hidden)")
            continue
        if name in exclude:
            left_out.append(f"{name} (excluded)")
            continue
        if t.type == "mesh3d":
            if t.color is None and t.facecolor is None:
                left_out.append(f"{name} colour (no color/facecolor on the trace, drawn grey)")
            got = _mesh3d_mesh(t)
        elif t.type == "surface":
            got = _surface_mesh(t)
        elif t.type in ("volume", "isosurface"):
            got = _volume_mesh(t, shells)
        else:
            left_out.append(f"{name} ({t.type}, no surface)")
            continue
        if isinstance(got, str) or not len(got[1]):
            left_out.append(f"{name} ({got if isinstance(got, str) else 'no triangles'})")
            continue
        xyz, faces, lut, idx, names = got
        lut = np.array(lut, np.float32)
        lut[:, 3] *= _alpha(t, name, opacity)
        lut, idx, names = _compact(lut, idx, names)
        meshes.append(dict(name=name, xyz=xyz, faces=faces, lut=lut, idx=idx, colours=names))
    return meshes, left_out


def _vertex_normals(v, f):
    """Area-weighted vertex normals: the cross product's length is twice the triangle's area, so
    summing it unnormalised weights each face by its area. A marching-cubes surface is a sampled
    smooth body, so smooth normals are the honest shading; flat ones show the voxel lattice."""
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    nrm = np.zeros(v.shape, np.float64)
    for c in range(3):
        for a in range(3):
            nrm[:, c] += np.bincount(f[:, a], weights=fn[:, c], minlength=len(v))
    ln = np.linalg.norm(nrm, axis=1, keepdims=True)
    # an isolated or fully degenerate vertex has no normal; glTF demands unit length anyway
    return np.where(ln > 1e-12, nrm / np.maximum(ln, 1e-12), [0.0, 0.0, 1.0]).astype(np.float32)


def write_glb(meshes, path, view="viewer", scale=1.0, centre=True, max_materials=MAX_MATERIALS):
    """Write `figure_meshes`-style meshes as one binary glTF 2.0 file. Returns the path.

    One glTF mesh and node per figure trace, named after it ("cells", "nuclei", "Red Channel"),
    so PowerPoint's selection pane and any 3D tool see the same parts the plotly legend did.
    Within a trace, one primitive per colour with its own material -- per cell TYPE in an
    instance-coloured tissue, per shell in a marker volume -- until more than `max_materials`
    colours, then vertex colours (see MAX_MATERIALS). Materials are matte (metallic 0, roughness
    0.8), close to plotly's flat look, and double-sided, because a translucent membrane in the
    viewer shows its far side too.
    """
    rot = _view_rotation(view)
    xyz_all = [(m["xyz"] @ rot.T) * float(scale) for m in meshes]
    if centre and xyz_all:
        lo = np.min([x.min(0) for x in xyz_all], 0)
        hi = np.max([x.max(0) for x in xyz_all], 0)
        xyz_all = [x - (lo + hi) / 2.0 for x in xyz_all]

    blob = bytearray()
    views, accessors, materials, gmeshes = [], [], [], []
    mat_of = {}

    def put(arr, target, kind, comp, bounds=False):
        # every component here is 4 bytes, so 4-byte padding keeps each view aligned
        arr = np.ascontiguousarray(arr)
        views.append(dict(buffer=0, byteOffset=len(blob), byteLength=int(arr.nbytes),
                          target=target))
        blob.extend(arr.tobytes())
        blob.extend(b"\0" * (-len(blob) % 4))
        acc = dict(bufferView=len(views) - 1, componentType=comp, count=int(arr.shape[0]),
                   type=kind)
        if bounds:
            acc["min"] = [float(v) for v in arr.min(0)]
            acc["max"] = [float(v) for v in arr.max(0)]
        accessors.append(acc)
        return len(accessors) - 1

    def material(rgba, label, vertex=False):
        key = (tuple(np.round(rgba, 4).tolist()), vertex)
        if key not in mat_of:
            base = [1.0, 1.0, 1.0, 1.0] if vertex else \
                [float(c) for c in _linear(rgba[:3])] + [float(rgba[3])]
            mat_of[key] = len(materials)
            materials.append(dict(
                name=label,
                pbrMetallicRoughness=dict(baseColorFactor=base, metallicFactor=0.0,
                                          roughnessFactor=0.8),
                # BLEND renders as intended in PowerPoint (checked 2026-12-02)
                alphaMode="BLEND" if rgba[3] < 1.0 - 1e-6 else "OPAQUE",
                doubleSided=True))
        return mat_of[key]

    for m, xyz in zip(meshes, xyz_all):
        faces, idx, lut = m["faces"], m["idx"], m["lut"]
        prims = []
        if len(lut) <= max_materials:
            for c in np.unique(idx):
                f = faces[idx == c]
                used, inv = np.unique(f, return_inverse=True)
                f_loc = inv.reshape(f.shape)
                v = xyz[used]
                prims.append(dict(
                    attributes=dict(
                        POSITION=put(v.astype(np.float32), _ARRAY_BUFFER, "VEC3", _FLOAT, True),
                        NORMAL=put(_vertex_normals(v, f_loc), _ARRAY_BUFFER, "VEC3", _FLOAT)),
                    indices=put(f_loc.astype(np.uint32).ravel(), _ELEMENT_ARRAY_BUFFER,
                                "SCALAR", _UINT),
                    material=material(lut[c], f"{m['name']} {m['colours'][c]}")))
        else:
            # colour per face can only ride on vertices if no vertex is shared between faces
            v = xyz[faces].reshape(-1, 3)
            f_loc = np.arange(len(v), dtype=np.int64).reshape(-1, 3)
            rgba = np.repeat(lut[idx], 3, 0)
            col = np.concatenate([_linear(rgba[:, :3]), rgba[:, 3:]], 1).astype(np.float32)
            prims.append(dict(
                attributes=dict(
                    POSITION=put(v.astype(np.float32), _ARRAY_BUFFER, "VEC3", _FLOAT, True),
                    NORMAL=put(_vertex_normals(v, f_loc), _ARRAY_BUFFER, "VEC3", _FLOAT),
                    # VERIFY: that PowerPoint honours COLOR_0 (glTF requires it to)
                    COLOR_0=put(col, _ARRAY_BUFFER, "VEC4", _FLOAT)),
                indices=put(f_loc.astype(np.uint32).ravel(), _ELEMENT_ARRAY_BUFFER,
                            "SCALAR", _UINT),
                material=material(np.array([1.0, 1.0, 1.0, float(lut[:, 3].min())]),
                                  f"{m['name']} vertex colour", vertex=True)))
        gmeshes.append(dict(name=m["name"], primitives=prims))

    nodes = [dict(name=g["name"], mesh=k) for k, g in enumerate(gmeshes)]
    gltf = dict(asset=dict(version="2.0", generator="Synthetic_data_test export3d"),
                scene=0, scenes=[dict(nodes=list(range(len(nodes))))], nodes=nodes,
                meshes=gmeshes, materials=materials, accessors=accessors, bufferViews=views,
                buffers=[dict(byteLength=len(blob))])

    js = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    js += b" " * (-len(js) % 4)                    # the JSON chunk is padded with SPACES
    total = 12 + 8 + len(js) + 8 + len(blob)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "wb") as fh:
        fh.write(struct.pack("<III", _GLB_MAGIC, 2, total))
        fh.write(struct.pack("<II", len(js), _CHUNK_JSON))
        fh.write(js)
        fh.write(struct.pack("<II", len(blob), _CHUNK_BIN))
        fh.write(bytes(blob))
    return p


def save_glb(fig, path, view="viewer", scale=1.0, exclude=("focal plane",), opacity=None,
             shells=None, verbose=True):
    """Save the surfaces of a plotly figure (`viewer3d.scene3d`, `plot.plot_surface_rgb_html`,
    ...) as a .glb PowerPoint can insert.

    `view` is which side the slide opens on: "viewer" (the notebook's default camera), "top" (en
    face, as the section is imaged), "side" (edge-on, depth up), or a plotly-style camera eye
    (x, y, z). PowerPoint can still rotate it freely; this only picks the starting pose.
    `scale` multiplies the coordinates (microns with `opt=`, voxels without). `exclude`,
    `opacity` and `shells` are as in `figure_meshes`.
    """
    p = Path(path)
    if p.suffix.lower() != ".glb":
        raise ValueError(f"save_glb writes binary glTF, so the file must end in .glb, not "
                         f"{p.suffix or 'nothing'!r} -- e.g. {p.with_suffix('.glb')}.")
    meshes, left_out = figure_meshes(fig, exclude=exclude, opacity=opacity, shells=shells)
    if not meshes:
        raise ValueError(f"nothing to export: the figure has no visible surface (left out: "
                         f"{', '.join(left_out) or 'nothing'}). Mesh3d, Surface, Volume and "
                         f"Isosurface traces export; lines and scatter points do not.")
    write_glb(meshes, p, view=view, scale=scale)
    if verbose:
        parts = "; ".join(f"{m['name']} {len(m['faces']):,} faces, {len(m['lut'])} colour"
                          f"{'s' if len(m['lut']) != 1 else ''}" for m in meshes)
        print(f"wrote {p}  ({p.stat().st_size / 1e6:.2f} MB, view={view!r}): {parts}")
        if left_out:
            print(f"  left out: {', '.join(left_out)}")
    return p
