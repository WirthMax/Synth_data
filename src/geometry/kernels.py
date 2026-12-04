"""numba kernels for the v4 scene's inner loops: the ownership pass (`assign_owner`), the voxel-face
sweep of the Hessian (`hessian_faces`), the sheath's interface distance (`interface_delta`), the
candidate bookkeeping (`box_points`, `region_select`, `topk_offer`) and the extracellular matrix
(`sheet_density`, `fibre_splat`). The first six each reproduce the numpy expressions they replace
in geometry.partition / matrix / dropin EXACTLY -- same arithmetic
precision, same tie rule, same summation order -- so a scene is bit-identical whichever path runs
(measured 2026-11-30: owners, volumes, Hessians, all 678k sheath distances and every candidate
array of a 160 px heart scene equal; the partition unit tests print the same numbers). They exist
only for speed: the numpy forms build (voxels x candidates) temporaries on every call, and a solve
calls the ownership pass up to twenty times per Newton step -- 108 of the 168 s a 160 px heart
scene took. The cell's cost itself stays on the existing body-frame and harmonic kernels.

No fastmath anywhere: the margins carry +inf in empty candidate slots, and fastmath assumes there
are none.

The extracellular matrix's two kernels (`sheet_density`, the basement membranes and the internal
elastic lamina from the same candidate arrays; `fibre_splat`, the collagen fibres' walks) have no
numpy twin: they were written
for numba, and geometry.matrix raises with the fix if numba is missing.

Import guard: without numba every kernel is None and the callers use their numpy expressions.
"""
import numpy as np

try:
    from numba import njit, prange

    @njit(cache=True, parallel=True)
    def assign_owner(c0, nb, wf):
        """owner[v] = the candidate with the smallest c0 - wf (first one on a tie), or -1 where
        that margin is not below 0 (the matrix wins) or the voxel has no candidate. wf is the
        weight vector in c0's dtype -- partition.assign's `w[nb].astype(c0.dtype)`."""
        n_vox, k = c0.shape
        owner = np.empty(n_vox, np.int32)
        for v in prange(n_vox):
            best = np.inf
            kb = -1
            for s in range(k):
                j = nb[v, s]
                if j < 0:
                    continue
                m = c0[v, s] - wf[j]
                if m < best:
                    best = m
                    kb = j
            owner[v] = kb if best < 0 else -1
        return owner

    @njit(cache=True, inline="always")
    def _margin(c0, nb, w, p, cell):
        # c_cell(p) - w_cell in float64 (c0 promoted, as numpy does); 0 for the matrix; NaN when
        # the cell is not one of p's candidates
        if cell < 0:
            return 0.0
        for s in range(nb.shape[1]):
            if nb[p, s] == cell:
                return np.float64(c0[p, s]) - w[cell]
        return np.nan

    @njit(cache=True, inline="always")
    def _next(p, dim, st, per):
        # the +1 neighbour of voxel p along an axis (dim, stride); -1 off an open face
        if (p // st) % dim == dim - 1:
            return p - (dim - 1) * st if per else -1
        return p + st

    @njit(cache=True, parallel=True)
    def hessian_faces(c0, nb, w, owner, shape, periodic, dv, n, ndim):
        """The face sweep of partition.hessian. Returns (I, J, V, kind, bounds): one row per face
        between different owners, axis by axis and in raster order within an axis (the order
        numpy's expressions produce, so the caller's sums are bit-identical); kind 1 = a cell-cell
        face (I, J, V), 2 = a face against the matrix (I = the cell, V its diagonal term), 0 = not
        measurable; rows bounds[a]:bounds[a + 1] belong to axis a. `shape` and `periodic` are
        3-tuples (z, y, x); a 2-D grid comes as (1, ny, nx) with ndim = 2. Parallel over raster
        chunks: a counting pass sizes each chunk's rows, a second fills them."""
        nz, ny, nx = shape
        n_vox = nz * ny * nx
        d = float(ndim)
        dims = (nz, ny, nx)
        strides = (ny * nx, nx, 1)
        nch = 256 if n_vox >= 256 else 1
        chunk = (n_vox + nch - 1) // nch
        ub = np.zeros((3, nch), np.int64)
        for c in prange(nch):
            lo = c * chunk
            hi = min(n_vox, lo + chunk)
            for ax in range(3):
                k = 0
                for p in range(lo, hi):
                    q = _next(p, dims[ax], strides[ax], periodic[ax])
                    if q >= 0 and owner[p] != owner[q]:
                        k += 1
                ub[ax, c] = k
        start = np.zeros((3, nch), np.int64)
        bounds = np.zeros(4, np.int64)
        tot = 0
        for ax in range(3):
            bounds[ax] = tot
            for c in range(nch):
                start[ax, c] = tot
                tot += ub[ax, c]
        bounds[3] = tot
        I = np.empty(tot, np.int64)
        J = np.empty(tot, np.int64)
        V = np.empty(tot, np.float64)
        kind = np.zeros(tot, np.int8)
        for c in prange(nch):
            lo = c * chunk
            hi = min(n_vox, lo + chunk)
            for ax in range(3):
                f = start[ax, c]
                for p in range(lo, hi):
                    q = _next(p, dims[ax], strides[ax], periodic[ax])
                    if q < 0:
                        continue
                    i = owner[p]
                    j = owner[q]
                    if i == j:
                        continue
                    dp = _margin(c0, nb, w, p, i) - _margin(c0, nb, w, p, j)
                    dq = _margin(c0, nb, w, q, i) - _margin(c0, nb, w, q, j)
                    g = abs(dq - dp)
                    if np.isfinite(g) and g > 1e-12:
                        val = dv / g / d
                        if i >= 0 and j >= 0:
                            kind[f] = 1
                            I[f] = i
                            J[f] = j
                        else:
                            kind[f] = 2
                            I[f] = i if i >= 0 else j
                            J[f] = -1
                        V[f] = val
                    f += 1
        return I, J, V, kind, bounds

    @njit(cache=True, parallel=True)
    def interface_delta(c0, nb, w, wf, owner, shape, periodic, spacing):
        """matrix.interface_distance's delta at every voxel: for a voxel owned by cell i with a
        runner-up cell j (the two smallest CELL margins c - w in c0's precision, the first one
        kept on a tie), (m_j - m_i) / |grad((c_j - w_j) - (c_i - w_i))|, the gradient by central
        differences of the float64 margins where both neighbours have both cells as candidates,
        one-sided where one does; +inf where there is no runner-up or no gradient."""
        nz, ny, nx = shape
        n_vox = nz * ny * nx
        k = c0.shape[1]
        dims = (nz, ny, nx)
        strides = (ny * nx, nx, 1)
        delta = np.full(n_vox, np.inf)
        for v in prange(n_vox):
            i = owner[v]
            if i < 0:
                continue
            m1 = np.inf
            m2 = np.inf
            k1 = -1
            k2 = -1
            for s in range(k):
                jj = nb[v, s]
                if jj < 0:
                    continue
                m = c0[v, s] - wf[jj]
                if m < m1:
                    m2 = m1
                    k2 = k1
                    m1 = m
                    k1 = jj
                elif m < m2:
                    m2 = m
                    k2 = jj
            if k2 < 0 or not np.isfinite(m2):
                continue
            j = k2
            g2 = 0.0
            for ax in range(3):
                dim = dims[ax]
                if dim < 2:
                    continue
                st = strides[ax]
                h = spacing[ax]
                c = (v // st) % dim
                if c == dim - 1:
                    qp = v - (dim - 1) * st if periodic[ax] else -1
                else:
                    qp = v + st
                if c == 0:
                    qm = v + (dim - 1) * st if periodic[ax] else -1
                else:
                    qm = v - st
                dpl = np.nan
                dmi = np.nan
                if qp >= 0:
                    dpl = _margin(c0, nb, w, qp, j) - _margin(c0, nb, w, qp, i)
                if qm >= 0:
                    dmi = _margin(c0, nb, w, qm, j) - _margin(c0, nb, w, qm, i)
                d0 = _margin(c0, nb, w, v, j) - _margin(c0, nb, w, v, i)
                cen = (dpl - dmi) / (2.0 * h)
                fwd = (dpl - d0) / h
                bwd = (d0 - dmi) / h
                if np.isfinite(cen):
                    g = cen
                elif np.isfinite(fwd):
                    g = fwd
                else:
                    g = bwd
                if np.isfinite(g):
                    g2 += g * g
            gn = np.sqrt(g2)
            if gn > 1e-12:
                delta[v] = (np.float64(m2) - np.float64(m1)) / gn
        return delta

    @njit(cache=True)
    def box_points(lo, cnt, origin, spacing, shape):
        """dropin.patch's points and their flat grid index for the box of cnt[a] grid lines from
        index lo[a] (unwrapped) per axis (z, y, x): pts (nz, ny, nx, 3) float32 as (x, y, z), each
        coordinate origin[a] + i x spacing[a] in float64 then cast, as numpy's meshgrid + astype
        does; flat (n,) int64 with every index wrapped onto the grid."""
        nz, ny, nx = cnt[0], cnt[1], cnt[2]
        pts = np.empty((nz, ny, nx, 3), np.float32)
        flat = np.empty(nz * ny * nx, np.int64)
        n0, n1, n2 = shape[0], shape[1], shape[2]
        q = 0
        for a in range(nz):
            iz = lo[0] + a
            z = np.float32(origin[0] + iz * spacing[0])
            wz = iz % n0
            for b in range(ny):
                iy = lo[1] + b
                y = np.float32(origin[1] + iy * spacing[1])
                wy = iy % n1
                for c in range(nx):
                    ix = lo[2] + c
                    pts[a, b, c, 0] = np.float32(origin[2] + ix * spacing[2])
                    pts[a, b, c, 1] = y
                    pts[a, b, c, 2] = z
                    flat[q] = (wz * n1 + wy) * n2 + ix % n2
                    q += 1
        return pts, flat

    @njit(cache=True)
    def region_select(c, flat, thr):
        """dropin._offer_region's mask: the voxels with cost <= thr (float32, as numpy compares a
        float32 array with a Python float). Returns the kept (flat, cost)."""
        n = len(c)
        keep = np.empty(n, np.bool_)
        k = 0
        for i in range(n):
            ok = c[i] <= thr
            keep[i] = ok
            if ok:
                k += 1
        fo = np.empty(k, np.int64)
        co = np.empty(k, np.float32)
        q = 0
        for i in range(n):
            if keep[i]:
                fo[q] = flat[i]
                co[q] = c[i]
                q += 1
        return fo, co

    @njit(cache=True)
    def topk_offer(kb, nb, cb, cell, flat, cost, keys):
        """partition.TopK.offer for one population: each voxel's worst slot (the first largest
        key) is replaced when this cell's key there is smaller."""
        k = kb.shape[1]
        for i in range(len(flat)):
            f = flat[i]
            key = keys[i]
            s = 0
            worst = kb[f, 0]
            for t in range(1, k):
                if kb[f, t] > worst:
                    worst = kb[f, t]
                    s = t
            if key < worst:
                nb[f, s] = cell
                cb[f, s] = cost[i]
                kb[f, s] = key

    @njit(cache=True, inline="always")
    def _nbr(v, ax, step, dims, strides, periodic):
        # the neighbour of voxel v one step (+1 / -1) along axis ax; -1 off an open face
        dim = dims[ax]
        st = strides[ax]
        c = (v // st) % dim
        if step > 0:
            if c == dim - 1:
                return v - (dim - 1) * st if periodic[ax] else -1
            return v + st
        if c == 0:
            return v + (dim - 1) * st if periodic[ax] else -1
        return v - st

    @njit(cache=True, inline="always")
    def _diff_grad(c0, nb, w, v, a, b, dims, strides, periodic, spacing):
        # (m_a - m_b) at voxel v and its gradient (z, y, x), um^2 and um: central differences
        # where both neighbours carry both cells, one-sided where one does, 0 where neither
        # (b = -1 is the matrix, margin 0)
        d0 = _margin(c0, nb, w, v, a) - _margin(c0, nb, w, v, b)
        gz = 0.0
        gy = 0.0
        gx = 0.0
        for ax in range(3):
            if dims[ax] < 2:
                continue
            qp = _nbr(v, ax, 1, dims, strides, periodic)
            qm = _nbr(v, ax, -1, dims, strides, periodic)
            dp = np.nan
            dm = np.nan
            if qp >= 0:
                dp = _margin(c0, nb, w, qp, a) - _margin(c0, nb, w, qp, b)
            if qm >= 0:
                dm = _margin(c0, nb, w, qm, a) - _margin(c0, nb, w, qm, b)
            h = spacing[ax]
            cen = (dp - dm) / (2.0 * h)
            fwd = (dp - d0) / h
            bwd = (d0 - dm) / h
            g = cen if np.isfinite(cen) else (fwd if np.isfinite(fwd) else bwd)
            if not np.isfinite(g):
                g = 0.0
            if ax == 0:
                gz = g
            elif ax == 1:
                gy = g
            else:
                gx = g
        return d0, gz, gy, gx

    @njit(cache=True, inline="always")
    def _box3_cdf(x, a, b, c):
        # P(n . U <= x) for U uniform in a voxel whose extents along a plane's normal are a, b, c:
        # the CDF of the sum of three centred uniforms of those widths (the integral of a
        # quadratic B-spline), exact to rounding
        half = 0.5 * (a + b + c)
        if x <= -half:
            return 0.0
        if x >= half:
            return 1.0
        tot = 0.0
        for e1 in range(2):
            for e2 in range(2):
                for e3 in range(2):
                    y = x + half - e1 * a - e2 * b - e3 * c
                    if y > 0.0:
                        if (e1 + e2 + e3) % 2:
                            tot -= y * y * y
                        else:
                            tot += y * y * y
        return tot / (6.0 * a * b * c)

    @njit(cache=True, parallel=True)
    def sheet_density(c0, nb, w, wf, endo, t_c, sided, junction, side, shape, periodic,
                      spacing, min_w, side_lo, side_hi):
        """geometry.matrix's sheets (basement membranes, the internal elastic lamina): at every
        voxel, the volume share of the sheets of its two best cells (the two smallest CELL
        margins in c0's precision, as interface_delta picks them). Cell c's surface is where the
        first-order signed distance g_c = min(-m_c / |grad m_c|, (m_o - m_c) / |grad(m_o - m_c)| -
        endo_c / 2) crosses 0 (o the other of the two; positive inside c), and its sheet is a slab
        t_c[c] um thick centred on it. A voxel's share is EXACT for a locally flat slab: P(|g_c +
        n . U| <= t_c / 2) for U uniform in the voxel, the difference of two CDFs of three boxes of
        widths |n_a| spacing_a convolved (each at least min_w um) -- so a sheet integrates to t_c
        per um^2 at any orientation, any offset between the 1.3 um planes and any thickness, and a
        share never exceeds 1 (the thin-sheet density t_c x pdf did, by 2.5x for a 0.8 um lamina
        across a 0.325 um voxel). A surface whose closer side is a cell-cell contact with no
        sheath (endo_c 0) carries no sheet unless the cell's `junction` is set and the other
        cell's is not -- a basement membrane faces the matrix, not a junction, but the lining's
        membrane and its elastic lamina run between the endothelium and the media, and never
        between two lining cells (per cell, not per pair, a lining two cells deep or a junction
        tilted off radial grew a second lamina inside the intima: 35% of the heart tile's lamina,
        review 2026-12-02). A `sided` cell lays its sheet only on the faces whose outward normal n
        points along the voxel's `side` direction ((n_vox, 3), z y x; the wall's outward normal,
        compartments.radial_field): weight smoothstep((n . side - side_lo) / (side_hi -
        side_lo)), so an endothelial cell's sheets are on its abluminal face and none on the face
        toward the lumen."""
        nz, ny, nx = shape
        n_vox = nz * ny * nx
        k = c0.shape[1]
        dims = (nz, ny, nx)
        strides = (ny * nx, nx, 1)
        out = np.zeros(n_vox, np.float32)
        for v in prange(n_vox):
            m1 = np.inf
            m2 = np.inf
            k1 = -1
            k2 = -1
            for s in range(k):
                jj = nb[v, s]
                if jj < 0:
                    continue
                m = c0[v, s] - wf[jj]
                if m < m1:
                    m2 = m1
                    k2 = k1
                    m1 = m
                    k1 = jj
                elif m < m2:
                    m2 = m
                    k2 = jj
            if k1 < 0:
                continue
            acc = 0.0
            for which in range(2):
                c = k1 if which == 0 else k2
                o = k2 if which == 0 else k1
                if c < 0 or t_c[c] <= 0.0:
                    continue
                g = np.inf
                nzv = 0.0
                nyv = 0.0
                nxv = 0.0
                contact = False
                d0, gz, gy, gx = _diff_grad(c0, nb, w, v, c, -1, dims, strides, periodic,
                                            spacing)
                gn = np.sqrt(gz * gz + gy * gy + gx * gx)
                if gn > 1e-12 and np.isfinite(d0):
                    g = -d0 / gn
                    nzv, nyv, nxv = gz / gn, gy / gn, gx / gn
                if o >= 0:
                    e0, hz, hy, hx = _diff_grad(c0, nb, w, v, o, c, dims, strides, periodic,
                                                spacing)
                    hn = np.sqrt(hz * hz + hy * hy + hx * hx)
                    if hn > 1e-12 and np.isfinite(e0):
                        gcc = e0 / hn - 0.5 * endo[c]
                        if gcc < g:
                            g = gcc
                            nzv, nyv, nxv = -hz / hn, -hy / hn, -hx / hn
                            # a junction cell's sheet runs along its contacts with cells that
                            # are NOT junction cells (the lining against the media), never
                            # between two of its own kind
                            contact = endo[c] <= 0.0 and not (junction[c] and not junction[o])
                if contact or not np.isfinite(g):
                    continue
                wt = 1.0
                if sided[c]:
                    q = nzv * side[v, 0] + nyv * side[v, 1] + nxv * side[v, 2]
                    u = min(max((q - side_lo) / (side_hi - side_lo), 0.0), 1.0)
                    wt = u * u * (3.0 - 2.0 * u)
                    if wt <= 0.0:
                        continue
                a = max(abs(nzv) * spacing[0], min_w)
                b = max(abs(nyv) * spacing[1], min_w)
                cc = max(abs(nxv) * spacing[2], min_w)
                h = 0.5 * t_c[c]
                acc += wt * (_box3_cdf(g + h, a, b, cc) - _box3_cdf(g - h, a, b, cc))
            out[v] = acc
        return out

    @njit(cache=True)
    def fibre_splat(starts, lengths, phases, dirs, normals, mask, spacing, step_um, amp_um,
                    period_um, out):
        """geometry.matrix.collagen's fibres: each walks both ways from its start ((n, 3) voxel
        coordinates, z y x) along the headless direction field `dirs` ((z, y, x, 3) unit vectors,
        um components in array order), lengths[f] / 2 of path each way in steps of step_um. A step
        that would leave the mask SLIDES: its component into the nearest cell (`normals`, the
        outward surface normal, (z, y, x, 3); 0 far from cells) is removed and the step retried,
        so a fibre that meets a cell runs along it, as endomysial collagen does; it STOPS only if
        the slide is blocked too, or at the block's open z faces -- it never runs through a cell.
        Every step adds one point, trilinear, to `out` (y and x wrap), offset across the fibre in
        the section plane by amp_um sin(2 pi s / period_um + phases[f]) -- the crimp. Serial: the
        splats of different fibres meet."""
        nz, ny, nx = mask.shape
        for f in range(starts.shape[0]):
            n_steps = int(0.5 * lengths[f] / step_um)
            z0 = starts[f, 0]
            y0 = starts[f, 1]
            x0 = starts[f, 2]
            qz = min(max(int(np.floor(z0 + 0.5)), 0), nz - 1)
            qy = int(np.floor(y0 + 0.5)) % ny
            qx = int(np.floor(x0 + 0.5)) % nx
            if not mask[qz, qy, qx]:
                continue
            for sgn in (1.0, -1.0):
                pz = z0
                py = y0
                px = x0
                dz = sgn * dirs[qz, qy, qx, 0]
                dy = sgn * dirs[qz, qy, qx, 1]
                dx = sgn * dirs[qz, qy, qx, 2]
                s = 0.0
                for kk in range(n_steps + 1):
                    if kk > 0:
                        tz = pz + step_um * dz / spacing[0]
                        ty = py + step_um * dy / spacing[1]
                        tx = px + step_um * dx / spacing[2]
                        if tz < -0.5 or tz > nz - 0.5:
                            break
                        rz = min(max(int(np.floor(tz + 0.5)), 0), nz - 1)
                        ry = int(np.floor(ty + 0.5)) % ny
                        rx = int(np.floor(tx + 0.5)) % nx
                        if not mask[rz, ry, rx]:
                            # slide: drop the component into the cell, at the current voxel
                            cz = min(max(int(np.floor(pz + 0.5)), 0), nz - 1)
                            cy = int(np.floor(py + 0.5)) % ny
                            cx = int(np.floor(px + 0.5)) % nx
                            nnz = normals[cz, cy, cx, 0]
                            nny = normals[cz, cy, cx, 1]
                            nnx = normals[cz, cy, cx, 2]
                            dn = dz * nnz + dy * nny + dx * nnx
                            if dn >= 0.0 or nnz * nnz + nny * nny + nnx * nnx < 0.25:
                                break
                            dz -= dn * nnz
                            dy -= dn * nny
                            dx -= dn * nnx
                            ln = np.sqrt(dz * dz + dy * dy + dx * dx)
                            if ln < 0.2:
                                break
                            dz /= ln
                            dy /= ln
                            dx /= ln
                            tz = pz + step_um * dz / spacing[0]
                            ty = py + step_um * dy / spacing[1]
                            tx = px + step_um * dx / spacing[2]
                            if tz < -0.5 or tz > nz - 0.5:
                                break
                            rz = min(max(int(np.floor(tz + 0.5)), 0), nz - 1)
                            ry = int(np.floor(ty + 0.5)) % ny
                            rx = int(np.floor(tx + 0.5)) % nx
                            if not mask[rz, ry, rx]:
                                break
                        pz = tz
                        py = ty
                        px = tx
                        s += sgn * step_um
                        ez = dirs[rz, ry, rx, 0]
                        ey = dirs[rz, ry, rx, 1]
                        ex = dirs[rz, ry, rx, 2]
                        if ez * dz + ey * dy + ex * dx < 0.0:
                            ez, ey, ex = -ez, -ey, -ex
                        dz, dy, dx = ez, ey, ex
                    elif sgn < 0.0:
                        continue                    # the start is splatted once
                    # the in-plane direction across the fibre, (z, y, x) = (0, d_x, -d_y)
                    ln = np.sqrt(dx * dx + dy * dy)
                    if ln > 0.1:
                        oy = dx / ln
                        ox = -dy / ln
                    else:
                        oy = 0.0
                        ox = 1.0
                    a = amp_um * np.sin(2.0 * np.pi * s / period_um + phases[f])
                    sz = min(max(pz, 0.0), nz - 1.0)
                    sy = py + a * oy / spacing[1]
                    sx = px + a * ox / spacing[2]
                    iz = int(np.floor(sz))
                    fz = sz - iz
                    iz1 = min(iz + 1, nz - 1)
                    yf = np.floor(sy)
                    fy = sy - yf
                    iy = int(yf) % ny
                    iy1 = (iy + 1) % ny
                    xf = np.floor(sx)
                    fx = sx - xf
                    ix = int(xf) % nx
                    ix1 = (ix + 1) % nx
                    out[iz, iy, ix] += (1 - fz) * (1 - fy) * (1 - fx)
                    out[iz, iy, ix1] += (1 - fz) * (1 - fy) * fx
                    out[iz, iy1, ix] += (1 - fz) * fy * (1 - fx)
                    out[iz, iy1, ix1] += (1 - fz) * fy * fx
                    out[iz1, iy, ix] += fz * (1 - fy) * (1 - fx)
                    out[iz1, iy, ix1] += fz * (1 - fy) * fx
                    out[iz1, iy1, ix] += fz * fy * (1 - fx)
                    out[iz1, iy1, ix1] += fz * fy * fx
        return out

except ImportError:  # numba missing -> geometry.partition uses numpy
    assign_owner = None
    hessian_faces = None
    interface_delta = None
    box_points = None
    region_select = None
    topk_offer = None
    sheet_density = None
    fibre_splat = None
