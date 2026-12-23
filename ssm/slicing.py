"""Equal-volume ("regular") cross-sections (volume constancy).

Thesis mapping: Sec. 3.3.2 (volume decomposition), Sec. 3.4.1 Definitions 1-2
(regular set of cross-sections; centroid line), Sec. 4.2.1 A.

Two modes:
* "parallel": horizontal planes at equal-volume heights (what a torso scan in
  the standing frame gives; D3).
* "centroid_line": planes perpendicular to the centroid line at equal-volume
  arc lengths. Definition 1 allows non-parallel planes and Definition 2 builds
  the centroid line from them; we iterate (parallel start, then perpendicular
  re-slicing) because the thesis gives no algorithm (D4). With planes
  perpendicular to the centroid line, V(s) = integral of A(s) ds is exact to
  first order (Pappus), so equal-volume arc positions follow from A(s).

Section j is placed at the middle of the j-th of h equal-volume segments, i.e.
at volume fraction (j + 1/2)/h (D2).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.interpolate import make_smoothing_spline

from .geometry import (Mesh, PointCloud, canonical_loop, from_plane, get_ends, order_by_angle,
                       polygon_area_centroid, section_frame, to_plane)
from .holes import fill_holes


@dataclass
class Section:
    origin: np.ndarray  # a point on the plane
    e1: np.ndarray  # lateral in-plane axis
    e2: np.ndarray  # AP in-plane axis
    n: np.ndarray  # plane normal (centroid-line tangent or +z)
    uv: np.ndarray  # ordered closed polygon in (e1, e2) coordinates
    area: float
    centroid: np.ndarray  # 3-D area centroid
    holes_filled: int = 0
    meta: dict = field(default_factory=dict)

    def to_world(self, uv):
        return from_plane(uv, self.origin, self.e1, self.e2)


class SurfaceSectioner:
    """Uniform interface over meshes and point clouds."""

    def __init__(self, surface, slab=None, hole_fill=None):
        self.surface = surface
        self.hole_fill = hole_fill
        if isinstance(surface, PointCloud):
            # slab half-width: about the median nearest-neighbour spacing (D9)
            from scipy.spatial import cKDTree
            P = surface.P
            sub = P[:: max(1, len(P) // 5000)]
            d, _ = cKDTree(P).query(sub, k=2)
            self.slab = slab or max(0.75 * float(np.median(d[:, 1])), 0.004 * surface.scale)

    def section(self, origin, normal, max_offset=None):
        e1, e2, n = section_frame(normal)
        o = np.asarray(origin, float)
        s = self.surface
        if isinstance(s, Mesh):
            loops = s.section_loops(o, n)
            if not loops:
                return None
            best, bd = None, np.inf
            for L in loops:
                uv = to_plane(L, o, e1, e2)
                a, c = polygon_area_centroid(uv)
                d = np.linalg.norm(c)
                if d < bd:
                    best, bd = (uv, a, c), d
            uv, a, c = best
        else:
            # perpendicular planes cut far parts of a bent body: keep points
            # within 0.6 x object size of the plane origin (D9)
            radius = 0.6 * s.scale if max_offset is not None else None
            Q = s.section_points(o, n, self.slab, radius)
            if len(Q) < 8:
                return None
            uv = to_plane(Q, o, e1, e2)
            uv = uv[order_by_angle(uv)]
            nh = 0
            if self.hole_fill:
                uv, nh = fill_holes(uv, method=self.hole_fill)
            a, c = polygon_area_centroid(uv)
            bd = np.linalg.norm(c)
        if max_offset is not None and bd > max_offset:
            return None
        uv = canonical_loop(uv, c)
        sec = Section(o, e1, e2, n, uv, a, from_plane(c[None], o, e1, e2)[0])
        if not isinstance(s, Mesh):
            sec.holes_filled = nh
        return sec


def _z_range(surface, use_ends=False):
    if use_ends and getattr(surface, "ends", None) is not None:
        e = surface.ends
        return float(e[0][0][2]), float(e[1][0][2])
    P = surface.V if isinstance(surface, Mesh) else surface.P
    return float(P[:, 2].min()), float(P[:, 2].max())


def limit_normal(o, n, ends, R, margin=0.95):
    """End-plane guard (V2-E1): tilt a section normal towards the nearer end
    plane just enough that a section of radius R about `o` cannot cross that
    plane. Returns None if `o` lies outside the region between the ends.

    For an end plane with point p and inward normal m, a plane through o with
    unit normal n meets it inside radius R only if R sin(angle(n, m)) > d,
    d = (o - p) . m. So angle(n, m) is capped at asin(margin d / R).
    """
    n = np.asarray(n, float) / np.linalg.norm(n)
    o = np.asarray(o, float)
    if ends is None:
        return n
    for p, m in ends:
        d = float((o - p) @ m)
        if d <= 0:
            return None
        sgn = 1.0 if n @ m >= 0 else -1.0
        ns = sgn * n
        beta = np.arccos(np.clip(ns @ m, -1, 1))
        alpha = np.arcsin(min(1.0, margin * d / max(R, 1e-12)))
        if beta > alpha:
            w = ns - (ns @ m) * m
            nw = np.linalg.norm(w)
            w = w / nw if nw > 1e-12 else np.zeros(3)
            ns = np.cos(alpha) * m + np.sin(alpha) * w
            n = sgn * ns
    return n


def _section_radius(sec):
    return float(np.linalg.norm(sec.uv - (sec.uv.mean(axis=0)), axis=1).max())


def _equal_volume_positions(pos, area, h):
    """Positions of the h equal-volume mid-sections from sampled A(pos)."""
    vol = np.concatenate([[0], np.cumsum(0.5 * (area[1:] + area[:-1]) * np.diff(pos))])
    targets = (np.arange(h) + 0.5) / h * vol[-1]
    return np.interp(targets, vol, pos), float(vol[-1])


def parallel_sections(sectioner, h, n_fine=256, guard_ends=False):
    """Horizontal equal-volume sections between the end planes (or the surface's
    lowest and highest points when it has none)."""
    z0, z1 = _z_range(sectioner.surface, use_ends=guard_ends)
    ends = get_ends(sectioner.surface) if guard_ends else None
    dz = (z1 - z0) / n_fine
    zs = z0 + (np.arange(n_fine) + 0.5) * dz
    areas, R = [], 0.0
    for z in zs:
        sec = sectioner.section([0, 0, z], [0, 0, 1])
        areas.append(sec.area if sec is not None else 0.0)
        if sec is not None:
            R = max(R, _section_radius(sec))
    pos = np.concatenate([[z0], zs, [z1]])
    area = np.concatenate([[0.0], areas, [0.0]])
    # flat end caps: extend the end areas to the boundary (D2)
    area[0], area[-1] = area[1], area[-2]
    zh, vol = _equal_volume_positions(pos, area, h)
    secs = []
    for z in zh:
        o = np.array([0.0, 0.0, z])
        n = np.array([0.0, 0.0, 1.0])
        if ends is not None:
            n = limit_normal(o, n, ends, 1.05 * R)
            if n is None:
                continue
        sec = sectioner.section(o, n)
        if sec is not None:
            secs.append(sec)
    return secs, {"volume": vol, "positions": zh}


class CentroidLine:
    """Smooth 3-D curve through section centroids, parametrised by arc length."""

    def __init__(self, C, lam=None, method="gcv", n_knots=4, bw=0.06):
        C = np.asarray(C, float)
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))])
        keep = np.concatenate([[True], np.diff(s) > 1e-9])
        C, s = C[keep], s[keep]
        if method == "gcv":  # first rebuild (V1): GCV smoothing spline
            self.splines = [make_smoothing_spline(s, C[:, i], lam=lam) for i in range(3)]
        elif method == "local":  # V2: local quadratic smoother (same as indices_v2)
            from scipy.interpolate import CubicHermiteSpline
            from .indices_v2 import local_poly
            L = s[-1]
            P, D = local_poly(s / L, C, bw)
            self.splines = [CubicHermiteSpline(s, P[:, i], D[:, i] / L) for i in range(3)]
        else:  # least-squares cubic spline with few knots
            from scipy.interpolate import LSQUnivariateSpline
            nk = int(max(0, min(n_knots, len(s) - 5)))
            kn = np.linspace(s[0], s[-1], nk + 2)[1:-1]
            self.splines = [LSQUnivariateSpline(s, C[:, i], kn, k=3) for i in range(3)]
        # re-measure arc length on the smoothed curve
        ss = np.linspace(0, s[-1], 2000)
        P = self._raw(ss)
        arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
        self._s_raw, self._arc = ss, arc
        self.length = float(arc[-1])

    def _raw(self, s):
        return np.column_stack([sp(s) for sp in self.splines])

    def _raw_d(self, s):
        return np.column_stack([sp.derivative()(s) for sp in self.splines])

    def point_tangent(self, a):
        """Point and unit tangent at arc length a (linear extension beyond ends)."""
        a = np.atleast_1d(np.asarray(a, float))
        ac = np.clip(a, 0, self.length)
        s = np.interp(ac, self._arc, self._s_raw)
        P, T = self._raw(s), self._raw_d(s)
        T = T / np.linalg.norm(T, axis=1, keepdims=True)
        P = P + (a - ac)[:, None] * T
        return P, T


def _monotone(secs, ends):
    """Keep sections whose centroids move steadily from the lower end to the
    upper one (V2-E2, added for real scans, Dec 2026). Near an end the guard
    tilts sections, and on a whole-body scan a tilted cut can put its centroid
    back below the previous one; a centre line fitted through such points
    folds back on itself and the angles wrap past 180 deg. Centroids outside
    the end planes are dropped too."""
    if not secs:
        return secs
    C = np.array([r.centroid for r in secs])
    if ends is not None:
        (p0, m0), (p1, m1) = ends
        inside = ((C - p0) @ m0 > 0) & ((C - p1) @ m1 > 0)
        u = np.asarray(p1, float) - np.asarray(p0, float)
    else:
        inside = np.ones(len(C), bool)
        u = C[-1] - C[0]
    u = u / (np.linalg.norm(u) or 1.0)
    proj = C @ u
    keep, best = [], -np.inf
    for k in range(len(secs)):
        if inside[k] and proj[k] > best:
            keep.append(k)
            best = proj[k]
    return [secs[k] for k in keep] if len(keep) >= 6 else secs


def centroid_line_sections(sectioner, h, n_fine=200, iterations=3, extend=0.35,
                           offset_frac=0.1, guard_ends=False, line_fit="gcv", line_opts=None):
    """Regular sections perpendicular to an iteratively estimated centroid line.

    1. Horizontal equal-volume sections; keep the central 15-85 % by volume
       (horizontal cuts near tilted ends are partial and pull the line off).
    2. Repeat: re-slice perpendicular to the current line over an extended
       arc-length range; refit the line through the centroids of full-size
       sections (area >= 60 % of the median).
    3. Sample A(s) along the final line and place h sections at equal volume.

    guard_ends=True (V2-E1) tilts sections near the end planes so they never
    cut through them (see limit_normal); sections beyond the ends are dropped.
    """
    secs, _ = parallel_sections(sectioner, 60, n_fine=n_fine, guard_ends=guard_ends)
    C = np.array([s.centroid for s in secs])
    R = 1.05 * max(_section_radius(s) for s in secs)
    C = C[int(0.15 * len(C)):int(np.ceil(0.85 * len(C)))]
    scale = sectioner.surface.scale
    off = offset_frac * scale
    line = CentroidLine(C, method=line_fit, **(line_opts or {}))
    ends = get_ends(sectioner.surface) if guard_ends else None

    def cut(p, t):
        if ends is not None:
            t = limit_normal(p, t, ends, R)
            if t is None:
                return None
        return sectioner.section(p, t, max_offset=off)

    def sample(line):
        L = line.length
        a = np.linspace(-extend * L, (1 + extend) * L, n_fine)
        P, T = line.point_tangent(a)
        res = [cut(p, t) for p, t in zip(P, T)]
        return a, res

    for _ in range(iterations):
        a, res = sample(line)
        areas = np.array([r.area if r is not None else 0.0 for r in res])
        good = areas >= 0.6 * np.median(areas[areas > 0])
        good_secs = _monotone([r for r, g in zip(res, good) if g], ends)
        if ends is not None:
            R = 1.05 * max(_section_radius(r) for r in good_secs)
        line = CentroidLine(np.array([r.centroid for r in good_secs]), method=line_fit, **(line_opts or {}))
    a, res = sample(line)
    areas = np.array([r.area if r is not None else 0.0 for r in res])
    ah, vol = _equal_volume_positions(a, areas, h)
    Ph, Th = line.point_tangent(ah)
    out = []
    for p, t in zip(Ph, Th):
        sec = cut(p, t)
        if sec is not None:
            out.append(sec)
    if guard_ends and out:
        # V2: drop partial sections (a cut that grazes an end cap of a scan
        # picks up cap points; area well below the rest gives it away)
        med = np.median([s.area for s in out])
        out = [s for s in out if s.area >= 0.6 * med]
    return out, {"volume": vol, "positions": ah, "line": line}
