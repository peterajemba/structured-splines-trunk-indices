"""Hole detection and filling in an ordered cross-section (SMLS).

Thesis mapping: Sec. 8.2 (SMLS: Bezier first pass, MLS projection second pass,
eqs. 1-2 of Ch. 8), Sec. 8.3.2 (a hole is a gap longer than MD + 2 sigma).

Rebuilt choices (D9): the MLS second pass fits a weighted quadratic to the
real points on both sides of the gap, in a frame aligned with the gap chord,
with Gaussian weights of width 2*MD, and moves each Bezier point onto it.
The thesis's "PSEL" iteration (method 2) is replaced by spacing the new points
at MD along the Bezier curve (its method 1).
"""

from __future__ import annotations

import numpy as np


def gap_stats(uv):
    d = np.linalg.norm(np.diff(np.vstack([uv, uv[:1]]), axis=0), axis=1)
    return d, float(np.mean(d)), float(np.std(d))


def detect_holes(uv, k_sigma=2.0, robust=True):
    """Indices i such that the gap uv[i] -> uv[i+1] (cyclic) is a hole.

    Threshold MD + k*sigma (Sec. 8.3.2). With robust=True, MD and sigma are
    taken from the median and MAD so a large hole does not hide itself by
    inflating sigma (D9).
    """
    d, md, sd = gap_stats(uv)
    if robust:
        md = float(np.median(d))
        sd = float(1.4826 * np.median(np.abs(d - md)))
        sd = max(sd, 0.05 * md)
    return np.nonzero(d > md + k_sigma * sd)[0], md


def _line_intersection(p1, p2, p3, p4):
    d1, d2 = p2 - p1, p4 - p3
    den = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(den) < 1e-12:
        return None
    t = ((p3[0] - p1[0]) * d2[1] - (p3[1] - p1[1]) * d2[0]) / den
    return p1 + t * d1


def bezier_fill(p1, p2, p3, p4, md):
    """First pass (eqs. 1-2 of Ch. 8): asymptotes p1p2 and p3p4 meet at p5;
    p6, p7 are midpoints of p2p5 and p3p5; cubic Bezier p2, p6, p7, p3."""
    gap = np.linalg.norm(p3 - p2)
    p5 = _line_intersection(p1, p2, p3, p4)
    if p5 is None or np.linalg.norm(p5 - (p2 + p3) / 2) > 2.0 * gap:
        # near-parallel asymptotes: use tangent-length control points instead
        t2 = (p2 - p1) / max(np.linalg.norm(p2 - p1), 1e-12)
        t3 = (p3 - p4) / max(np.linalg.norm(p3 - p4), 1e-12)
        p6, p7 = p2 + t2 * gap / 3, p3 + t3 * gap / 3
    else:
        p6, p7 = (p2 + p5) / 2, (p3 + p5) / 2
    cpd = np.linalg.norm(p6 - p2) + np.linalg.norm(p7 - p6) + np.linalg.norm(p3 - p7)
    n_int = max(int(round(cpd / md)) - 1, 1)
    t = np.arange(1, n_int + 1) / (n_int + 1)
    t = t[:, None]
    B = (1 - t) ** 3 * p2 + 3 * (1 - t) ** 2 * t * p6 + 3 * (1 - t) * t**2 * p7 + t**3 * p3
    return B


def mls_project(new_pts, support, p2, p3, md):
    """Second pass: project points onto a weighted quadratic fitted to support."""
    chord = p3 - p2
    L = np.linalg.norm(chord)
    if L < 1e-12:
        return new_pts
    ex = chord / L
    ey = np.array([-ex[1], ex[0]])
    mid = (p2 + p3) / 2
    su, sv = (support - mid) @ ex, (support - mid) @ ey
    nu, nv = (new_pts - mid) @ ex, (new_pts - mid) @ ey
    h = 2.0 * md + 0.25 * L
    out = []
    for u0, v0 in zip(nu, nv):
        w = np.exp(-((su - u0) ** 2) / h**2)
        A = np.column_stack([np.ones_like(su), su - u0, (su - u0) ** 2])
        W = np.sqrt(w)[:, None]
        coef, *_ = np.linalg.lstsq(A * W, sv * W[:, 0], rcond=None)
        vfit = coef[0]
        # keep the Bezier shape where the quadratic is unreliable (weights tiny)
        out.append(mid + u0 * ex + vfit * ey if w.sum() > 1e-6 else mid + u0 * ex + v0 * ey)
    return np.array(out)


def fill_holes(uv, method="smls", k_sigma=2.0, n_support=6):
    """Return the ordered section with holes filled, and the number of holes.

    method: "linear" (straight line), "bezier" (first pass only) or "smls".
    """
    uv = np.asarray(uv, float)
    holes, md = detect_holes(uv, k_sigma)
    if len(holes) == 0:
        return uv.copy(), 0
    n = len(uv)
    hole_set = set(holes.tolist())
    pieces = []
    for i in range(n):
        pieces.append(uv[i:i + 1])
        if i in hole_set:
            p1, p2 = uv[(i - 1) % n], uv[i]
            p3, p4 = uv[(i + 1) % n], uv[(i + 2) % n]
            if method == "linear":
                L = np.linalg.norm(p3 - p2)
                m = max(int(round(L / md)) - 1, 1)
                t = (np.arange(1, m + 1) / (m + 1))[:, None]
                new = p2 + t * (p3 - p2)
            else:
                new = bezier_fill(p1, p2, p3, p4, md)
                if method == "smls":
                    idx = [(i - j) % n for j in range(n_support)] + \
                          [(i + 1 + j) % n for j in range(n_support)]
                    new = mls_project(new, uv[idx], p2, p3, md)
            pieces.append(new)
    return np.vstack(pieces), len(holes)
