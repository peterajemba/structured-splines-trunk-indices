"""Closed (periodic) B-spline fitting of a cross-section and dominant points.

Thesis mapping: Sec. 3.3.1 (B-spline basis, eqs. 12-13), Sec. 3.4.2 (fitting a
section with c control points of order k, eqs. 16-21, Theorem 4), Sec. 3.5.1
(control points as the natural dominant points), Sec. 4.2.4 B (curvature-based
limiting of candidates).

Order convention (D5): "order k" = polynomial degree k - 1, as in the thesis
(order 4 = cubic). Models are labelled h x c x k.
"""

from __future__ import annotations

import numpy as np
from scipy.interpolate import BSpline

from .geometry import resample_closed


def periodic_knots(c, order):
    p = order - 1
    return np.arange(-p, c + p + 1, dtype=float) / c


def periodic_design(t, c, order):
    """Design matrix (m x c) of a uniform periodic B-spline with c control points."""
    p = order - 1
    knots = periodic_knots(c, order)
    t = np.mod(np.asarray(t, float), 1.0)
    if p == 0:
        idx = np.minimum((t * c).astype(int), c - 1)
        B = np.zeros((len(t), c))
        B[np.arange(len(t)), idx] = 1.0
        return B
    D = BSpline.design_matrix(t, knots, p).toarray()  # (m, c + p)
    B = D[:, :c].copy()
    B[:, :p] += D[:, c:c + p]
    return B


def chord_parameters(uv):
    pts = np.vstack([uv, uv[:1]])
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])[:-1]
    return s / (s[-1] + seg[-1])


class ClosedBSpline:
    """Least-squares closed B-spline with c control points (Sec. 3.4.2, 'second
    method': c << m control points fitted to m ordered section points)."""

    def __init__(self, uv, c, order=3, min_samples_per_cp=4):
        uv = np.asarray(uv, float)
        if len(uv) < min_samples_per_cp * c:
            uv = resample_closed(uv, min_samples_per_cp * c)
        self.c, self.order = int(c), int(order)
        t = chord_parameters(uv)
        B = periodic_design(t, self.c, self.order)
        Q, *_ = np.linalg.lstsq(B, uv, rcond=None)
        self.ctrl = Q  # (c, 2) control points = dominant points (D6)
        self.residual = float(np.sqrt(np.mean(np.sum((B @ Q - uv) ** 2, axis=1))))

    def evaluate(self, t):
        return periodic_design(t, self.c, self.order) @ self.ctrl

    def sample(self, n):
        return self.evaluate(np.arange(n) / n)

    def curvature(self, n):
        """Signed curvature at n uniform parameter values (finite differences)."""
        t = np.arange(n) / n
        h = 1.0 / (8 * n)
        p0, pm, pp = self.evaluate(t), self.evaluate(t - h), self.evaluate(t + h)
        d1 = (pp - pm) / (2 * h)
        d2 = (pp - 2 * p0 + pm) / h**2
        num = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
        den = np.maximum(np.linalg.norm(d1, axis=1) ** 3, 1e-12)
        return num / den, p0


class InterpClosedSpline:
    """Closed spline of the given order interpolating on-curve dominant points
    (chord-length parameters, periodic). Used by the "uniform" and "optimal"
    modes, where the dominant points lie on the section itself (V2-D2)."""

    def __init__(self, D, order=3, uv=None):
        from scipy.interpolate import make_interp_spline

        D = np.asarray(D, float)
        P = np.vstack([D, D[:1]])
        seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
        x = np.concatenate([[0], np.cumsum(seg)]) / max(seg.sum(), 1e-300)
        self.order = int(order)
        self.spl = make_interp_spline(x, P, k=self.order - 1, bc_type="periodic")
        self.ctrl = D
        self.residual = float("nan") if uv is None else curve_distance(uv, self.sample(max(8 * len(D), 512)))

    def evaluate(self, t):
        return self.spl(np.mod(np.asarray(t, float), 1.0))

    def sample(self, n):
        return self.evaluate(np.arange(n) / n)


def curve_distance(uv, curve):
    """RMS distance from the section points to a densely sampled model curve
    (point-to-segment), the common fit-error measure for all modes."""
    uv = np.asarray(uv, float)
    a = np.asarray(curve, float)
    b = np.roll(a, -1, axis=0)
    from scipy.spatial import cKDTree

    tree = cKDTree(a)
    _, idx = tree.query(uv, k=2)
    best = np.full(len(uv), np.inf)
    for col in range(2):
        for off in (0, -1):
            j = (idx[:, col] + off) % len(a)
            A, B = a[j], b[j]
            d = B - A
            t = np.clip(np.einsum("ij,ij->i", uv - A, d) / np.maximum(np.einsum("ij,ij->i", d, d), 1e-300), 0, 1)
            dist = np.linalg.norm(uv - (A + t[:, None] * d), axis=1)
            best = np.minimum(best, dist)
    return float(np.sqrt(np.mean(best**2)))


def _turning(P, win=3):
    d = np.diff(np.vstack([P[-1:], P, P[:1]]), axis=0)
    ang = np.arctan2(d[:, 1], d[:, 0])
    turn = np.abs(np.angle(np.exp(1j * (ang[1:] - ang[:-1]))))
    k = np.ones(2 * win + 1)
    return np.convolve(np.concatenate([turn[-win:], turn, turn[:win]]), k, "valid")


def _dp_polygon(Q, c, Lb):
    """Min integral-square-error polygon with exactly c vertices through the open
    point chain Q[0..m-1] (Q[-1] == Q[0]), edges spanning at most Lb samples.
    Returns (vertex indices into Q[:-1], total error). Perez & Vidal, Pattern
    Recognition Letters 15, 1994, with a band limit for speed."""
    m = len(Q)
    x, y = Q[:, 0], Q[:, 1]
    cs = lambda v: np.concatenate([[0.0], np.cumsum(v)])
    Sx, Sy, Sxx, Syy, Sxy = cs(x), cs(y), cs(x * x), cs(y * y), cs(x * y)
    j = np.arange(m)[:, None]
    l = np.arange(1, Lb + 1)[None, :]
    i = j - l
    valid = i >= 0
    ic = np.where(valid, i, 0)
    jj = np.broadcast_to(j, ic.shape)
    dx, dy = x[jj] - x[ic], y[jj] - y[ic]
    c0 = x[ic] * dy - y[ic] * dx
    cnt = (jj - ic + 1).astype(float)
    SX = Sx[jj + 1] - Sx[ic]
    SY = Sy[jj + 1] - Sy[ic]
    SXX = Sxx[jj + 1] - Sxx[ic]
    SYY = Syy[jj + 1] - Syy[ic]
    SXY = Sxy[jj + 1] - Sxy[ic]
    num = dy**2 * SXX + dx**2 * SYY - 2 * dx * dy * SXY - 2 * c0 * (dy * SX - dx * SY) + cnt * c0**2
    E = np.where(valid, np.maximum(num, 0) / np.maximum(dx**2 + dy**2, 1e-300), np.inf)
    D = np.full(m, np.inf)
    D[0] = 0.0
    args = np.zeros((c, m), np.int32)
    for k in range(c):
        cand = np.where(valid, D[ic], np.inf) + E
        a = np.argmin(cand, axis=1)
        D = cand[np.arange(m), a]
        args[k] = a + 1
    jv, verts = m - 1, []
    for k in range(c - 1, -1, -1):
        jv = jv - args[k, jv]
        verts.append(jv)
    return np.array(verts[::-1]), float(D[m - 1])


def optimal_dominant_points(uv, c, n=None, band=4.0, passes=2):
    """c on-curve dominant points minimising the integral square error of the
    polygon through them (V2-D2). The closed curve is cut at its sharpest turn;
    a second pass restarts at a vertex of the first solution and the better
    result is kept."""
    n = int(n or max(4 * c, 256))
    P = resample_closed(np.asarray(uv, float), n)
    Lb = max(2, int(np.ceil(band * n / c)))
    st = int(np.argmax(_turning(P)))
    best = None
    for _ in range(passes):
        Q = np.vstack([np.roll(P, -st, axis=0), P[st:st + 1]])
        v, err = _dp_polygon(Q, c, Lb)
        v = np.sort((v + st) % n)
        if best is None or err < best[1]:
            best = (v, err)
        st = int(best[0][len(best[0]) // 2])
    return P[best[0]], best[1]


def periodic_design_knots(t, knots, order):
    """Design matrix of a periodic B-spline with non-uniform knots in [0, 1)
    (one control point per knot)."""
    p = order - 1
    kn = np.sort(np.asarray(knots, float))
    c = len(kn)
    ext = np.concatenate([kn[c - p:] - 1.0, kn, kn[:p + 1] + 1.0]) if p > 0 else np.concatenate([kn, kn[:1] + 1.0])
    t0 = kn[0]
    tt = t0 + np.mod(np.asarray(t, float) - t0, 1.0)
    tt = np.minimum(tt, t0 + 1.0 - 1e-12)
    D = BSpline.design_matrix(tt, ext, p).toarray()
    B = D[:, :c].copy()
    B[:, :p] += D[:, c:c + p]
    return B


class AdaptiveClosedBSpline:
    """Least-squares closed B-spline whose c knots are placed by error
    equidistribution (V2-D2): the classic answer to the free-knot problem
    (de Boor, A Practical Guide to Splines, ch. XII). Each pass estimates the
    local error constant on every knot interval, e_i ~ C_i h_i^k, and moves the
    knots so that every interval carries the same predicted error
    (density ~ C_i^(1/k)), damped towards uniform. The best of `iters` passes
    is kept. Control points are the dominant points, as in D6."""

    def __init__(self, uv, c, order=3, iters=5, damp=0.35, min_samples_per_cp=6):
        uv = np.asarray(uv, float)
        if len(uv) < min_samples_per_cp * c:
            uv = resample_closed(uv, min_samples_per_cp * c)
        self.c, self.order = int(c), int(order)
        t = chord_parameters(uv)
        knots = np.arange(c) / c
        best = None
        for it in range(iters + 1):
            B = periodic_design_knots(t, knots, order)
            Q, *_ = np.linalg.lstsq(B, uv, rcond=None)
            r = np.sum((B @ Q - uv) ** 2, axis=1)
            rms = float(np.sqrt(r.mean()))
            if best is None or rms < best[0]:
                best = (rms, knots.copy(), Q)
            if it == iters:
                break
            # local error per knot interval
            h = np.diff(np.concatenate([knots, knots[:1] + 1.0]))
            seg = np.searchsorted(knots, np.mod(t - knots[0], 1.0) + knots[0], side="right") - 1
            seg = np.mod(seg, c)
            e = np.bincount(seg, weights=r, minlength=c) / np.maximum(np.bincount(seg, minlength=c), 1)
            e = np.sqrt(np.maximum(e, 1e-30))
            C = e / np.maximum(h, 1e-12) ** order
            rho = C ** (1.0 / order)
            rho = np.convolve(np.concatenate([rho[-1:], rho, rho[:1]]), np.ones(3) / 3, "valid")
            rho = (1 - damp) * rho / rho.mean() + damp
            # new knots: equal shares of the cumulative density (piecewise constant on intervals)
            cum = np.concatenate([[0], np.cumsum(rho * h)])
            target = np.arange(c) / c * cum[-1]
            grid = np.concatenate([knots, knots[:1] + 1.0])
            knots = np.interp(target, cum, grid)
            knots = np.mod(knots, 1.0)
            knots = np.sort(knots)
            if np.min(np.diff(np.concatenate([knots, knots[:1] + 1]))) < 1e-6:
                break
        self.residual, self.knots, self.ctrl = best

    def evaluate(self, t):
        return periodic_design_knots(t, self.knots, self.order) @ self.ctrl

    def sample(self, n):
        return self.evaluate(np.arange(n) / n)


def dominant_points(uv, c, order=3, mode="control"):
    """Return (dominant points (c x 2), fitted spline).

    mode="control"   : the c control points of the LSQ closed B-spline (D6;
                       Sec. 3.5.1 "control points ... are a natural set of
                       dominant points").
    mode="curvature" : c points on the fitted curve placed by curvature-weighted
                       arc length, so points crowd where curvature is high. This
                       is a deterministic stand-in for the thesis's combinatorial
                       search over high-curvature candidates (Sec. 3.5.3, 4.2.4;
                       D7), which the text does not specify enough to rebuild.
    """
    if mode == "adaptive":
        sp = AdaptiveClosedBSpline(uv, c, order)
        return sp.ctrl.copy(), sp
    if mode in ("uniform", "optimal"):
        sp = None
    else:
        sp = ClosedBSpline(uv, c, order)
    if mode == "control":
        return sp.ctrl.copy(), sp
    if mode == "curvature":
        n = max(20 * c, 400)
        k, P = sp.curvature(n)
        seg = np.linalg.norm(np.diff(np.vstack([P, P[:1]]), axis=0), axis=1)
        w = seg * (1.0 + np.abs(k) / max(np.mean(np.abs(k)), 1e-12))
        cw = np.concatenate([[0], np.cumsum(w)])[:-1]
        targets = np.arange(c) / c * (cw[-1] + w[-1])
        idx = np.searchsorted(cw, targets, side="right") - 1
        return P[np.clip(idx, 0, n - 1)], sp
    if mode == "uniform":
        D = resample_closed(np.asarray(uv, float), c)
        return D, InterpClosedSpline(D, order, uv)
    if mode == "optimal":
        D, _ = optimal_dominant_points(uv, c)
        return D, InterpClosedSpline(D, order, uv)
    raise ValueError(f"unknown mode {mode!r}")
