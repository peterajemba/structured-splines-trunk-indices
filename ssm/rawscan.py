"""Closed surface from a raw multi-view scan (V2-B12).

Some scanners (in the IEEE IC 3DBP set, the Vitus) export the raw sensor
patches: many overlapping open meshes, with gaps where no sensor saw the
body (under the arms, the crotch, the top of the shoulders). Plane sections of
such a file are many short, doubled pieces, not one loop per body part, so the
mesh pipeline cannot use it as it is.

This module rebuilds one closed surface from the patch points:

1. mark the voxels (size `voxel` mm) that hold a scan point;
2. close small gaps between patches (3-D closing, radius `close_r` voxels);
3. fill each horizontal slice of voxels inside its closed outline, after a
   wider 2-D closing in that slice (radius `slice_r`) that bridges the open
   gaps a sensor left; a slice whose outline is still open stays a shell;
4. smooth the filled solid (Gaussian, `sigma` voxels) and take its 0.5 level
   surface by marching tetrahedra (6 tetrahedra per cube on the cube's main
   diagonal, so neighbouring cubes agree and the surface is closed and
   manifold).

The surface lies about half a voxel outside the scan points, the same at every
height, which moves the centre line and the angles by much less than the
repeat-scan scatter. Nothing here is from the thesis; it replaces the thesis's
point-cloud route (Ch. 8: ordering by angle and SMLS filling of holes in each
section), which needs a trunk-only cloud with the arms already removed.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

# cube corners: index i + 2 j + 4 k for offsets (i, j, k)
_CORNER = np.array([[i, j, k] for k in (0, 1) for j in (0, 1) for i in (0, 1)])
# Kuhn split of a cube into six tetrahedra along the diagonal 0 -> 7
_TETS = np.array([[0, 1, 3, 7], [0, 1, 5, 7], [0, 2, 3, 7], [0, 2, 6, 7], [0, 4, 5, 7], [0, 4, 6, 7]])


def _ball(r, dim):
    g = np.indices((2 * r + 1,) * dim) - r
    return (g ** 2).sum(axis=0) <= r * r


def star_fill(comp, n_bins=72):
    """Fill a slice outline that a sensor left open: about the outline's
    centroid, take the farthest outline voxel in each of n_bins angle bins,
    join empty bins by linear interpolation in angle, and fill everything
    inside. This is the thesis's linear hole fill (Sec. 8.2) done on voxels."""
    ij = np.argwhere(comp)
    c = ij.mean(axis=0)
    d = ij - c
    ang = np.arctan2(d[:, 1], d[:, 0])
    r = np.hypot(d[:, 0], d[:, 1])
    b = ((ang + np.pi) / (2 * np.pi) * n_bins).astype(int) % n_bins
    rmax = np.full(n_bins, np.nan)
    np.fmax.at(rmax, b, r)
    ok = np.isfinite(rmax)
    if ok.sum() < 3:
        return comp
    x = np.arange(n_bins)
    rr = np.interp(x, x[ok], rmax[ok], period=n_bins)
    g = np.argwhere(np.ones_like(comp))
    dg = g - c
    bg = ((np.arctan2(dg[:, 1], dg[:, 0]) + np.pi) / (2 * np.pi) * n_bins).astype(int) % n_bins
    inside = np.hypot(dg[:, 0], dg[:, 1]) <= rr[bg] + 0.5
    out = comp.copy()
    out[g[inside, 0], g[inside, 1]] = True
    return out


def solid_from_points(P, voxel=4.0, close_r=2, slice_r=3, pad=6, min_extent=40.0, fill_pockets=False):
    """Boolean voxel solid (nx, ny, nz) and its origin (mm) from points P (n, 3) in mm."""
    lo = P.min(axis=0) - pad * voxel
    idx = np.floor((P - lo) / voxel).astype(np.int64)
    shape = idx.max(axis=0) + pad + 1
    occ = np.zeros(shape, bool)
    occ[idx[:, 0], idx[:, 1], idx[:, 2]] = True
    occ = ndimage.binary_closing(occ, structure=_ball(close_r, 3), iterations=1)
    b2 = _ball(slice_r, 2)
    solid = occ.copy()
    for k in range(occ.shape[2]):
        s = occ[:, :, k]
        if not s.any():
            continue
        c = ndimage.binary_closing(s, structure=b2)
        lab, n = ndimage.label(c)
        out = s.copy()
        for i, sl in enumerate(ndimage.find_objects(lab), start=1):
            comp = lab[sl] == i
            f = ndimage.binary_fill_holes(comp)
            ext = voxel * max(comp.shape)
            if ext >= min_extent:
                st = star_fill(comp)
                # an open outline fills little: use the star fill instead
                if f.sum() - comp.sum() < 0.5 * (st.sum() - comp.sum()):
                    f = st
            out[sl] |= f
        solid[:, :, k] = out
    if fill_pockets:  # pockets sealed inside the body give inner surfaces
        solid = ndimage.binary_fill_holes(solid)
    return solid, lo


def _march_tets(F, iso=0.5):
    """Triangles of the iso surface of grid field F by marching tetrahedra.
    Returns vertices (in grid units) and triangles; vertices on a grid edge are
    shared, so the mesh is connected."""
    inside = F > iso
    nx, ny, nz = F.shape
    # cubes whose corners are not all on one side
    cnt = np.zeros((nx - 1, ny - 1, nz - 1), np.int8)
    for i, j, k in _CORNER:
        cnt += inside[i:nx - 1 + i, j:ny - 1 + j, k:nz - 1 + k]
    cubes = np.argwhere((cnt > 0) & (cnt < 8))
    lin = lambda p: (p[..., 0] * ny + p[..., 1]) * nz + p[..., 2]  # noqa: E731
    Ff, In = F.ravel(), inside.ravel()
    corner = cubes[:, None, :] + _CORNER[None]  # (c, 8, 3)
    cid = lin(corner)  # (c, 8)
    tet = cid[:, _TETS].reshape(-1, 4)  # (c*6, 4) grid point ids
    ins = In[tet]
    n_in = ins.sum(axis=1)
    keep = (n_in > 0) & (n_in < 4)
    tet, ins, n_in = tet[keep], ins[keep], n_in[keep]
    tris = []
    # sort each tet's corners: inside ones first
    order = np.argsort(~ins, axis=1, kind="stable")
    t = np.take_along_axis(tet, order, axis=1)
    out_tris = []
    m1 = n_in == 1  # one inside: one triangle (0-1, 0-2, 0-3)
    m3 = n_in == 3  # three inside: one triangle (3-0, 3-1, 3-2)
    m2 = n_in == 2  # two inside: quad (0-2, 0-3, 1-3, 1-2)
    for mask, pairs in ((m1, [(0, 1), (0, 2), (0, 3)]), (m3, [(0, 3), (1, 3), (2, 3)]),
                        (m2, [(0, 2), (0, 3), (1, 3), (1, 2)])):
        tt = t[mask]
        if not len(tt):
            continue
        ids = np.stack([np.sort(tt[:, [a, b]], axis=1) for a, b in pairs], axis=1)  # (m, p, 2)
        out_tris.append((mask, ids, tt))
    allpairs = np.concatenate([ids.reshape(-1, 2) for _, ids, _ in out_tris])
    uniq, inv = np.unique(allpairs, axis=0, return_inverse=True)
    inv = inv.ravel()
    # vertex positions by linear interpolation along each grid edge
    pa, pb = uniq[:, 0], uniq[:, 1]
    fa, fb = Ff[pa], Ff[pb]
    w = (iso - fa) / (fb - fa)
    ga = np.stack(np.unravel_index(pa, F.shape), axis=1).astype(float)
    gb = np.stack(np.unravel_index(pb, F.shape), axis=1).astype(float)
    V = ga + (gb - ga) * w[:, None]
    pos = 0
    for mask, ids, tt in out_tris:
        m, p = ids.shape[:2]
        v = inv[pos:pos + m * p].reshape(m, p)
        pos += m * p
        if p == 3:
            tri = v
            src = tt
        else:
            tri = np.concatenate([v[:, [0, 1, 2]], v[:, [0, 2, 3]]])
            src = np.concatenate([tt, tt])
        # orient outward: normal along (outside corners - inside corners)
        a, b, c = V[tri[:, 0]], V[tri[:, 1]], V[tri[:, 2]]
        nrm = np.cross(b - a, c - a)
        g = np.stack(np.unravel_index(src.ravel(), F.shape), axis=1).reshape(-1, 4, 3).astype(float)
        fin = In[src]
        cin = (g * fin[..., None]).sum(1) / np.maximum(fin.sum(1), 1)[:, None]
        cout = (g * ~fin[..., None]).sum(1) / np.maximum((~fin).sum(1), 1)[:, None]
        flip = np.einsum("ij,ij->i", nrm, cout - cin) < 0
        tri[flip] = tri[flip][:, [0, 2, 1]]
        tris.append(tri)
    T = np.concatenate(tris)
    # drop degenerate triangles (two corners on one vertex)
    ok = (T[:, 0] != T[:, 1]) & (T[:, 1] != T[:, 2]) & (T[:, 0] != T[:, 2])
    return V, T[ok]


def densify(V, F, spacing):
    """The vertices plus points spread over each triangle so that no triangle
    leaves a gap wider than `spacing` (barycentric grid of n steps per edge,
    n from the triangle's longest edge)."""
    V = np.asarray(V, float)
    if F is None or not len(F):
        return V
    A, B, C = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    L = np.max([np.linalg.norm(B - A, axis=1), np.linalg.norm(C - B, axis=1), np.linalg.norm(A - C, axis=1)], axis=0)
    n = np.ceil(L / spacing).astype(int)
    out = [V]
    for k in np.unique(n[n > 1]):
        sel = n == k
        ij = np.array([(i, j) for i in range(k + 1) for j in range(k + 1 - i)], float) / k
        u, v = ij[:, 0], ij[:, 1]
        a, b, c = A[sel], B[sel], C[sel]
        P = a[:, None] + (b - a)[:, None] * u[None, :, None] + (c - a)[:, None] * v[None, :, None]
        out.append(P.reshape(-1, 3))
    return np.concatenate(out)


def surface_from_points(P, voxel=4.0, close_r=2, slice_r=3, sigma=1.0, F=None, fill_pockets=False):
    """Closed surface (vertices in mm, triangles) rebuilt from raw scan points.
    With the patches' triangles F, points are first spread over the triangles
    so that sparse patches leave no false gaps."""
    P = densify(P, F, 0.5 * voxel)
    solid, lo = solid_from_points(P, voxel, close_r, slice_r, fill_pockets=fill_pockets)
    F = ndimage.gaussian_filter(solid.astype(np.float32), sigma)
    F = F + 1e-6  # no grid value exactly on the level
    V, T = _march_tets(F, 0.5)
    return lo + V * voxel, T


def surface_poisson(V, F, depth=9, down=2.0):
    """Closed surface from raw scan patches by screened Poisson reconstruction
    (Kazhdan and Hoppe 2013, via Open3D). The patches' own triangles give the
    point normals: their winding points outward on the Vitus patches (about
    87 % of normals face away from the local trunk axis, as on a closed MOVE4D
    mesh, the rest being the inner sides of arms and legs). Points are thinned
    to one per `down` mm; `depth` 9 gives a grid of about 4 mm over a whole
    body. Poisson fills sensor gaps with a smooth surface and does not need
    gaps closed first, so it keeps the crotch and the armpits where they are.
    Only the largest connected piece is kept."""
    import open3d as o3d  # optional: only the Poisson route needs it
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(np.asarray(V, float)),
                                  o3d.utility.Vector3iVector(np.asarray(F, np.int32)))
    m.compute_vertex_normals()
    pc = o3d.geometry.PointCloud(m.vertices)
    pc.normals = m.vertex_normals
    if down:
        pc = pc.voxel_down_sample(down)
    out, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pc, depth=depth)
    lab, cnt, _ = out.cluster_connected_triangles()
    lab = np.asarray(lab)
    keep = int(np.argmax(np.asarray(cnt)))
    out.remove_triangles_by_mask(lab != keep)
    out.remove_unreferenced_vertices()
    return np.asarray(out.vertices), np.asarray(out.triangles, np.int64)
