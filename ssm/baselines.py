"""Simple baselines the V2 indices are compared against (V2 point 5).

Both work on the raw surface in the pelvis frame (pose.py) with plain
horizontal sections, and use none of the structured splines machinery:

* principal-axes angles: split the torso at mid-height. For each half the
  long axis is the first principal axis of its horizontal-section centroids
  (the principal axes of the raw surface points are dominated by the
  shoulder width and do not follow the trunk), and the horizontal major axis
  is the principal axis of its surface points projected on the floor. The
  baseline reports the change, upper half minus lower half, in the long
  axis's coronal angle (bend) and sagittal angle (tilt), and in the
  horizontal major axis (twist).
* surface asymmetry map: mirror each horizontal section about the pelvis
  mid-sagittal plane (x -> -x) and measure, at each angle around the section,
  how far the mirrored contour lies from the original. Gives a height x angle
  map in mm, summarised as RMS and maximum. It flags asymmetry but has no
  direction or angle, so it is scored by how well it ranks deformation size.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from .frames import orientation
from .geometry import resample_closed
from .slicing import SurfaceSectioner, _z_range


def horizontal_sections(surface, n=40, margin=0.02):
    z0, z1 = _z_range(surface, use_ends=True)
    dz = (z1 - z0) * margin
    zs = np.linspace(z0 + dz, z1 - dz, n)
    sec = SurfaceSectioner(surface)
    out = []
    for z in zs:
        S = sec.section([0, 0, z], [0, 0, 1])
        if S is not None and len(S.uv) >= 8:
            out.append((z, S))
    return out


def _angle(v, i, j):
    """Angle in degrees of vector v in the (i, j) plane measured from axis j."""
    return float(np.degrees(np.arctan2(v[i], v[j])))


def _wrap90(a):
    return (a + 90.0) % 180.0 - 90.0


def pca_angles(surface, n=40):
    """Principal-axes baseline. Returns twist, bend, tilt in degrees."""
    secs = horizontal_sections(surface, n)
    zs = np.array([z for z, _ in secs])
    zm = 0.5 * (zs.min() + zs.max())
    halves = []
    for lower in (True, False):
        pts = [S.to_world(resample_closed(S.uv, 64)) for z, S in secs if (z < zm) == lower]
        P = np.vstack(pts)
        C = P - P.mean(axis=0)
        G = np.array([S.centroid for z, S in secs if (z < zm) == lower])
        G = G - G.mean(axis=0)
        w, V = np.linalg.eigh(G.T @ G)
        v = V[:, -1] * np.sign(V[2, -1])
        # horizontal major axis from the in-plane second moments of the half
        H = C[:, :2]
        w2, V2 = np.linalg.eigh(H.T @ H)
        a = np.degrees(np.arctan2(V2[1, 1], V2[0, 1]))
        halves.append((v, a))
    (vl, al), (vu, au) = halves
    return {
        "twist": float(_wrap90(au - al)),
        "bend": _angle(vu, 0, 2) - _angle(vl, 0, 2),
        "tilt": _angle(vu, 1, 2) - _angle(vl, 1, 2),
    }


def asymmetry_map(surface, n=40, n_angles=72):
    """Mirror asymmetry about the plane x = 0 of the pelvis frame.

    Returns the map (n levels x n_angles, mm), the level heights, and the RMS
    and maximum over the map."""
    secs = horizontal_sections(surface, n)
    M = np.full((len(secs), n_angles), np.nan)
    bins = np.linspace(-np.pi, np.pi, n_angles + 1)
    for r, (z, S) in enumerate(secs):
        P = S.to_world(resample_closed(S.uv, 720))[:, :2]
        Q = P * np.array([-1.0, 1.0])
        d, _ = cKDTree(P).query(Q)
        ang = np.arctan2(P[:, 1], P[:, 0])
        idx = np.clip(np.digitize(ang, bins) - 1, 0, n_angles - 1)
        for b in range(n_angles):
            m = idx == b
            if m.any():
                M[r, b] = d[m].mean()
    vals = M[np.isfinite(M)]
    return {
        "map": M,
        "z": np.array([z for z, _ in secs]),
        "rms": float(np.sqrt(np.mean(vals ** 2))),
        "max": float(vals.max()),
    }
