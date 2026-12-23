"""Cropping helpers (thesis Sec. 8.3.1: plane and box clipping, Sutherland-Hodgman
polygon clipping).

Only the general tools are rebuilt. The armpit search of Sec. 8.3.3 (user-picked
regions, convexity threshold, the "+-20 units" window) depends on real scans and
an operator, so it is not implemented yet (see SPEC.md, gap G3).
"""

from __future__ import annotations

import numpy as np


def clip_points_box(P, lo, hi):
    """Keep 3-D points inside an axis-aligned box (plane/box clipping tools)."""
    P = np.asarray(P, float)
    m = np.all((P >= np.asarray(lo)) & (P <= np.asarray(hi)), axis=1)
    return P[m]


def clip_points_halfspace(P, origin, normal):
    """Keep points with (p - origin) . normal >= 0."""
    P = np.asarray(P, float)
    return P[(P - origin) @ np.asarray(normal, float) >= 0]


def sutherland_hodgman(subject, clip):
    """Clip a 2-D polygon `subject` by a convex polygon `clip` (both ordered,
    clip counter-clockwise). Returns the clipped polygon (possibly empty)."""

    def inside(p, a, b):
        return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) >= 0

    def intersect(p, q, a, b):
        d1, d2 = q - p, b - a
        den = d1[0] * d2[1] - d1[1] * d2[0]
        if abs(den) < 1e-15:
            return q
        t = ((a[0] - p[0]) * d2[1] - (a[1] - p[1]) * d2[0]) / den
        return p + t * d1

    out = [np.asarray(p, float) for p in subject]
    clip = [np.asarray(p, float) for p in clip]
    for i in range(len(clip)):
        a, b = clip[i], clip[(i + 1) % len(clip)]
        inp, out = out, []
        if not inp:
            break
        s = inp[-1]
        for e in inp:
            if inside(e, a, b):
                if not inside(s, a, b):
                    out.append(intersect(s, e, a, b))
                out.append(e)
            elif inside(s, a, b):
                out.append(intersect(s, e, a, b))
            s = e
    return np.array(out)
