"""Pose standard (V2-P1): a pelvis-anchored body frame.

Choice: Z stays the scanner's vertical (gravity, as in a standing scan); the
frame is turned about Z so that X lies along the pelvis's lateral (major)
axis, and moved so the pelvis centroid sits on the Z axis. The twist, bend and
tilt of the trunk are then measured relative to the pelvis, which is how
clinicians read trunk rotation and lean, and how the two-part torso model is
built (the pelvis is the fixed base).

Alternatives considered (SPEC.md, B3): the raw scanner frame (indices then
change with how the subject stood: a 20 deg turn added 19 deg of twist in the
first rebuild); principal axes of the whole torso (rotation-invariant, but it
tilts the frame of a bent trunk and hides most of the bend); a best-fit
mirror-symmetry plane (good for asymmetry, but it is pulled by the deformity it
should measure); anatomical landmarks (best clinically, needs landmark
detection, which these synthetic and public meshes do not provide).
"""

from __future__ import annotations

import numpy as np

from .frames import orientation
from .slicing import SurfaceSectioner, _z_range


def pelvis_frame(surface, frac=0.12, n=8):
    """Rotation R (about Z) and translation t such that x -> R x + t puts the
    pelvis lateral axis on +X (the smaller turn of the two choices, so the
    subject keeps facing roughly +Y) and the pelvis centroid on the Z axis."""
    z0, z1 = _z_range(surface, use_ends=True)
    sec = SurfaceSectioner(surface)
    zs = z0 + (np.arange(n) + 0.5) / n * frac * (z1 - z0)
    s2 = c2 = 0.0
    cen = []
    for z in zs:
        S = sec.section([0, 0, z], [0, 0, 1])
        if S is None:
            continue
        a, an, A, c = orientation(S.uv)
        w = an * A
        s2 += w * np.sin(2 * a)
        c2 += w * np.cos(2 * a)
        cen.append(S.centroid)
    if not cen:
        raise ValueError("no pelvis sections found")
    ang = 0.5 * np.arctan2(s2, c2)
    ca, sa = np.cos(-ang), np.sin(-ang)
    R = np.array([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1.0]])
    g = R @ np.mean(cen, axis=0)
    t = np.array([-g[0], -g[1], 0.0])
    return R, t, float(np.degrees(ang))


def apply_pelvis_frame(surface, **kw):
    R, t, ang = pelvis_frame(surface, **kw)
    return surface.transformed(R=R, t=t), {"R": R, "t": t, "pelvis_axis_deg": ang}
