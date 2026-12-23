"""Rotation-minimising frames and section orientation (redeveloped method, V2).

Rotation-minimising frames (RMF) carry a reference direction along a curve
without adding any spin of their own, so an in-plane angle measured against
them is a true twist about the curve and not an artefact of how the frame was
built. The double-reflection method is from W. Wang, B. Juttler, D. Zheng and
Y. Liu, "Computation of rotation minimizing frames", ACM TOG 27(1), 2008.
"""

from __future__ import annotations

import numpy as np


def rmf(points, tangents, r0):
    """Rotation-minimising reference vectors along a polyline.

    points (n,3), unit tangents (n,3), r0: initial reference (projected onto the
    plane normal to tangents[0]). Returns (n,3) unit vectors r_i with r_i . t_i = 0.
    """
    x = np.asarray(points, float)
    t = np.asarray(tangents, float)
    t = t / np.linalg.norm(t, axis=1, keepdims=True)
    r = np.asarray(r0, float) - (np.asarray(r0, float) @ t[0]) * t[0]
    r = r / np.linalg.norm(r)
    out = [r]
    for i in range(len(x) - 1):
        v1 = x[i + 1] - x[i]
        c1 = v1 @ v1
        if c1 < 1e-18:
            rl, tl = r, t[i]
        else:
            rl = r - (2.0 / c1) * (v1 @ r) * v1
            tl = t[i] - (2.0 / c1) * (v1 @ t[i]) * v1
        v2 = t[i + 1] - tl
        c2 = v2 @ v2
        r = rl if c2 < 1e-18 else rl - (2.0 / c2) * (v2 @ rl) * v2
        r = r - (r @ t[i + 1]) * t[i + 1]
        r = r / np.linalg.norm(r)
        out.append(r)
    return np.array(out)


def polygon_moments(uv):
    """Area, centroid and central second moments (Ixx, Iyy, Ixy) of a simple
    closed polygon, by Green's theorem (exact for the polygon)."""
    x, y = uv[:, 0], uv[:, 1]
    xn, yn = np.roll(x, -1), np.roll(y, -1)
    cr = x * yn - xn * y
    A = 0.5 * cr.sum()
    cx = ((x + xn) * cr).sum() / (6 * A)
    cy = ((y + yn) * cr).sum() / (6 * A)
    Ixx = ((x * x + x * xn + xn * xn) * cr).sum() / 12 - A * cx * cx
    Iyy = ((y * y + y * yn + yn * yn) * cr).sum() / 12 - A * cy * cy
    Ixy = ((x * yn + 2 * x * y + 2 * xn * yn + xn * y) * cr).sum() / 24 - A * cx * cy
    if A < 0:
        A, Ixx, Iyy, Ixy = -A, -Ixx, -Iyy, -Ixy
    return A, np.array([cx, cy]), Ixx, Iyy, Ixy


def orientation(uv):
    """Major-axis angle (radians, in (-pi/2, pi/2]) and anisotropy in [0, 1].

    Uses the second moments of area: angle = 0.5 atan2(2 Ixy, Ixx - Iyy);
    anisotropy = sqrt((Ixx - Iyy)^2 + 4 Ixy^2) / (Ixx + Iyy), 0 for a circle.
    """
    A, c, Ixx, Iyy, Ixy = polygon_moments(np.asarray(uv, float))
    ang = 0.5 * np.arctan2(2 * Ixy, Ixx - Iyy)
    an = np.hypot(Ixx - Iyy, 2 * Ixy) / max(Ixx + Iyy, 1e-300)
    return float(ang), float(an), A, c
