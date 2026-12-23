"""Low-level geometry: plane sections of meshes and point clouds, section frames,
polygon area and centroid, principal-axes alignment.

Thesis mapping: Sec. 3.4.1 and 4.2.1 (cross-sections), Sec. 8.3.1 (cross-
sectioning of scans), Sec. 3.6 / 8.3.2 (ordering of section points).
"""

from __future__ import annotations

import numpy as np

AP_AXIS = np.array([0.0, 1.0, 0.0])  # anterior-posterior reference (D1)
VERTICAL = np.array([0.0, 0.0, 1.0])


# ---------------------------------------------------------------- frames
def section_frame(normal, ap_ref=AP_AXIS):
    """Orthonormal in-plane frame (e1 lateral, e2 AP) for a plane with `normal`.

    e2 is the AP reference projected onto the plane, e1 = e2 x n. For a
    horizontal plane (n = +z) this gives e1 = +x and e2 = +y (D1).
    """
    n = np.asarray(normal, float)
    n = n / np.linalg.norm(n)
    a = np.asarray(ap_ref, float)
    e2 = a - (a @ n) * n
    nrm = np.linalg.norm(e2)
    if nrm < 1e-9:  # AP parallel to normal: fall back to x
        a = np.array([1.0, 0.0, 0.0])
        e2 = a - (a @ n) * n
        nrm = np.linalg.norm(e2)
    e2 = e2 / nrm
    e1 = np.cross(e2, n)
    return e1, e2, n


def to_plane(points, origin, e1, e2):
    d = np.asarray(points, float) - origin
    return np.column_stack([d @ e1, d @ e2])


def from_plane(uv, origin, e1, e2):
    uv = np.asarray(uv, float)
    return origin + uv[:, :1] * e1 + uv[:, 1:2] * e2


# ------------------------------------------------------------- polygons
def polygon_area_centroid(uv):
    """Signed-area-free area and area centroid of a closed polygon (ordered)."""
    x, y = uv[:, 0], uv[:, 1]
    xs, ys = np.roll(x, -1), np.roll(y, -1)
    cross = x * ys - xs * y
    a = 0.5 * cross.sum()
    if abs(a) < 1e-12:
        return 0.0, uv.mean(axis=0)
    cx = ((x + xs) * cross).sum() / (6 * a)
    cy = ((y + ys) * cross).sum() / (6 * a)
    return abs(a), np.array([cx, cy])


def order_by_angle(uv, center=None):
    """Order points by polar angle about `center` (star-shaped sections)."""
    c = uv.mean(axis=0) if center is None else center
    ang = np.arctan2(uv[:, 1] - c[1], uv[:, 0] - c[0])
    return np.argsort(ang, kind="stable")


def canonical_loop(uv, center):
    """Counter-clockwise order, starting at the point nearest the +e2 (front)
    half-axis through `center` (thesis Sec. 5.2 starts numbering at a fixed
    angle; D13). Makes the spline parametrisation symmetric for symmetric
    sections, so a symmetric object gets zero indices."""
    uv = np.asarray(uv, float)
    x, y = uv[:, 0], uv[:, 1]
    if 0.5 * (x * np.roll(y, -1) - np.roll(x, -1) * y).sum() < 0:
        uv = uv[::-1]
    rel = uv - center
    ang = np.arctan2(rel[:, 1], rel[:, 0])
    start = int(np.argmin(np.abs(np.angle(np.exp(1j * (ang - np.pi / 2))))))
    return np.roll(uv, -start, axis=0)


def resample_closed(uv, n):
    """Resample a closed polyline to n points equally spaced in arc length."""
    pts = np.vstack([uv, uv[:1]])
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    t = np.linspace(0, s[-1], n, endpoint=False)
    return np.column_stack([np.interp(t, s, pts[:, 0]), np.interp(t, s, pts[:, 1])])


def maximal_diameter(uv):
    """Greatest distance between two points (thesis footnote, Sec. 3.5.2)."""
    from scipy.spatial import ConvexHull

    try:
        hv = uv[ConvexHull(uv).vertices]
    except Exception:
        hv = uv
    d = np.linalg.norm(hv[:, None, :] - hv[None, :, :], axis=2)
    return float(d.max())


def transform_ends(ends, R=None, t=None, S=None):
    """Apply x -> R (S x) + t to end planes [(point, normal), ...]."""
    if ends is None:
        return None
    out = []
    for p, m in ends:
        p, m = np.asarray(p, float).copy(), np.asarray(m, float).copy()
        if S is not None:
            p = p * np.asarray(S, float)
            m = m / np.asarray(S, float)
        if R is not None:
            p, m = np.asarray(R, float) @ p, np.asarray(R, float) @ m
        if t is not None:
            p = p + np.asarray(t, float)
        out.append((p, m / np.linalg.norm(m)))
    return out


def default_ends(surface):
    """Horizontal end planes at the lowest and highest surface points."""
    P = surface.V if isinstance(surface, Mesh) else surface.P
    z0, z1 = float(P[:, 2].min()), float(P[:, 2].max())
    return [(np.array([0.0, 0.0, z0]), np.array([0.0, 0.0, 1.0])),
            (np.array([0.0, 0.0, z1]), np.array([0.0, 0.0, -1.0]))]


def get_ends(surface):
    e = getattr(surface, "ends", None)
    return e if e is not None else default_ends(surface)


# ----------------------------------------------------------------- mesh
class Mesh:
    """Triangle mesh with cached unique edges for fast plane sectioning."""

    def __init__(self, vertices, faces, ends=None):
        self.V = np.asarray(vertices, float)
        self.F = np.asarray(faces, np.int64)
        # optional end planes [(point, inward normal), (point, inward normal)]:
        # the lower and upper clipping planes of the region to model (V2-E1)
        self.ends = ends
        e = np.concatenate([self.F[:, [0, 1]], self.F[:, [1, 2]], self.F[:, [2, 0]]])
        e.sort(axis=1)
        uniq, inv = np.unique(e, axis=0, return_inverse=True)
        self.edges = uniq
        m = len(self.F)
        self.face_edges = inv.reshape(3, m).T  # (m, 3) edge ids per face

    @property
    def scale(self):
        return float(np.ptp(self.V, axis=0).max())

    def transformed(self, R=None, t=None, S=None):
        V = self.V.copy()
        if S is not None:
            V = V * np.asarray(S, float)
        if R is not None:
            V = V @ np.asarray(R, float).T
        if t is not None:
            V = V + np.asarray(t, float)
        return Mesh(V, self.F, transform_ends(self.ends, R, t, S))

    def volume(self):
        """Divergence-theorem volume (needs a closed, consistently oriented mesh)."""
        a, b, c = self.V[self.F[:, 0]], self.V[self.F[:, 1]], self.V[self.F[:, 2]]
        return float(abs(np.einsum("ij,ij->i", a, np.cross(b, c)).sum()) / 6.0)

    def section_loops(self, origin, normal):
        """Intersect with a plane; return a list of ordered closed 3-D loops."""
        n = np.asarray(normal, float)
        n = n / np.linalg.norm(n)
        o = np.asarray(origin, float)
        d = (self.V - o) @ n
        # nudge vertices lying exactly on the plane
        eps = 1e-9 * max(self.scale, 1.0)
        d = np.where(np.abs(d) < eps, eps, d)
        da, db = d[self.edges[:, 0]], d[self.edges[:, 1]]
        cross = (da * db) < 0
        if not cross.any():
            return []
        eid = np.nonzero(cross)[0]
        t = da[eid] / (da[eid] - db[eid])
        Pa, Pb = self.V[self.edges[eid, 0]], self.V[self.edges[eid, 1]]
        pts = Pa + (Pb - Pa) * t[:, None]
        pos = -np.ones(len(self.edges), np.int64)
        pos[eid] = np.arange(len(eid))
        fe = self.face_edges
        fc = cross[fe]
        faces = np.nonzero(fc.sum(axis=1) == 2)[0]
        segs = []
        for f in faces:
            ee = fe[f][fc[f]]
            segs.append((pos[ee[0]], pos[ee[1]]))
        # chain segments into loops
        adj = {}
        for a, b in segs:
            adj.setdefault(a, []).append(b)
            adj.setdefault(b, []).append(a)
        seen = set()
        loops = []
        for start in adj:
            if start in seen:
                continue
            loop = [start]
            seen.add(start)
            prev, cur = None, start
            while True:
                nxt = [q for q in adj[cur] if q != prev and q not in seen]
                if not nxt:
                    break
                prev, cur = cur, nxt[0]
                seen.add(cur)
                loop.append(cur)
            if len(loop) >= 3:
                loops.append(pts[np.array(loop)])
        return loops


class PointCloud:
    """Unstructured surface samples (what a range scanner gives)."""

    def __init__(self, points, ends=None):
        self.P = np.asarray(points, float)
        self.ends = ends

    def transformed(self, R=None, t=None, S=None):
        P = self.P.copy()
        if S is not None:
            P = P * np.asarray(S, float)
        if R is not None:
            P = P @ np.asarray(R, float).T
        if t is not None:
            P = P + np.asarray(t, float)
        return PointCloud(P, transform_ends(self.ends, R, t, S))

    @property
    def scale(self):
        return float(np.ptp(self.P, axis=0).max())

    def section_points(self, origin, normal, half_width, radius=None):
        """Points within a slab of +-half_width about the plane, projected onto it.

        `radius` keeps only points within that in-plane distance of `origin`
        (used for planes perpendicular to a curved centroid line).
        """
        n = np.asarray(normal, float)
        n = n / np.linalg.norm(n)
        d = (self.P - origin) @ n
        m = np.abs(d) <= half_width
        Q = self.P[m] - np.outer(d[m], n)
        if radius is not None and len(Q):
            Q = Q[np.linalg.norm(Q - origin, axis=1) <= radius]
        return Q


# ------------------------------------------------------------ alignment
def principal_axes_alignment(points):
    """Rotation R and centre so that (p - centre) @ R.T puts the largest-variance
    axis on z, the smallest on y (AP) and the middle on x (lateral).

    Signs are fixed so the result is a proper rotation and the third moment
    along z is non-negative (Sec. 8 / review step 1: 'principal axes').
    """
    P = np.asarray(points, float)
    c = P.mean(axis=0)
    X = P - c
    w, U = np.linalg.eigh(np.cov(X.T))
    order = np.argsort(w)  # small, middle, large
    ez, ex, ey = U[:, order[2]], U[:, order[1]], U[:, order[0]]
    if ((X @ ez) ** 3).mean() < 0:
        ez = -ez
    R = np.vstack([ex, ey, ez])
    if np.linalg.det(R) < 0:
        R[1] = -R[1]
    return R, c
