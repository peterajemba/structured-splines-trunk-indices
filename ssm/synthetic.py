"""Synthetic test objects: deformable elliptical frustums (thesis Sec. 3.6.1,
Sec. 5.4.1, Figs. 3.5 and 5.2).

The thesis gives no dimensions or deformation formulas for its frustums. This
module uses (D10-D12):

* elliptical cross-sections whose semi-axes shrink linearly from base to top;
* twist: the cross-section is rotated about the axis by an angle that grows
  linearly from 0 at the base to `twist_deg` at the top (Table 3.1 "x-z");
* bend: the axis is a circular arc in the lateral (x-z) plane whose tangent
  turns from vertical at the base by `bend_deg` at the top, bending to +x
  (the subject's right) (Table 3.1 "x-y"); cross-sections stay
  perpendicular to the arc, like a bent rod.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry import Mesh, PointCloud


@dataclass
class FrustumSpec:
    a0: float = 150.0  # base lateral semi-axis (mm, torso-like; D10)
    b0: float = 100.0  # base AP semi-axis
    a1: float = 100.0  # top lateral semi-axis
    b1: float = 66.7  # top AP semi-axis
    height: float = 400.0  # arc length of the axis
    twist_deg: float = 0.0
    bend_deg: float = 0.0
    n_levels: int = 161
    n_theta: int = 256


def frustum_frame(spec: FrustumSpec, s):
    """Axis point, lateral e1, AP e2 and tangent at normalised height s in [0,1]."""
    s = np.asarray(s, float)
    beta = np.radians(spec.bend_deg)
    L = spec.height
    if abs(beta) < 1e-12:
        c = np.column_stack([0 * s, 0 * s, L * s])
        t = np.tile([0.0, 0.0, 1.0], (len(s), 1))
    else:
        R = L / beta
        c = np.column_stack([R * (1 - np.cos(beta * s)), 0 * s, R * np.sin(beta * s)])
        t = np.column_stack([np.sin(beta * s), 0 * s, np.cos(beta * s)])
    e2 = np.tile([0.0, 1.0, 0.0], (len(s), 1))
    e1 = np.cross(e2, t)
    return c, e1, e2, t


def frustum_ring(spec: FrustumSpec, s, theta):
    """Surface points of the ring at height s for parameter angles theta."""
    c, e1, e2, _ = frustum_frame(spec, np.atleast_1d(s))
    c, e1, e2 = c[0], e1[0], e2[0]
    a = spec.a0 + (spec.a1 - spec.a0) * s
    b = spec.b0 + (spec.b1 - spec.b0) * s
    phi = np.radians(spec.twist_deg) * s
    u0, v0 = a * np.cos(theta), b * np.sin(theta)
    u = u0 * np.cos(phi) - v0 * np.sin(phi)
    v = u0 * np.sin(phi) + v0 * np.cos(phi)
    return c + np.outer(u, e1) + np.outer(v, e2)


def make_frustum(spec: FrustumSpec | None = None, **kw) -> Mesh:
    """Closed triangle mesh of a (twisted, bent) elliptical frustum."""
    spec = spec or FrustumSpec(**kw)
    if kw and spec is not None:
        for k, v in kw.items():
            setattr(spec, k, v)
    nl, nt = spec.n_levels, spec.n_theta
    theta = np.linspace(0, 2 * np.pi, nt, endpoint=False)
    rings = [frustum_ring(spec, s, theta) for s in np.linspace(0, 1, nl)]
    V = np.vstack(rings)
    c0, *_ = frustum_frame(spec, np.array([0.0]))
    c1, *_ = frustum_frame(spec, np.array([1.0]))
    V = np.vstack([V, c0, c1])
    bottom, top = len(V) - 2, len(V) - 1
    F = []
    for i in range(nl - 1):
        for j in range(nt):
            a = i * nt + j
            b = i * nt + (j + 1) % nt
            c = (i + 1) * nt + j
            d = (i + 1) * nt + (j + 1) % nt
            F.append((a, b, d))
            F.append((a, d, c))
    for j in range(nt):
        F.append((bottom, (j + 1) % nt, j))
        F.append((top, (nl - 1) * nt + j, (nl - 1) * nt + (j + 1) % nt))
    _, _, _, t0 = frustum_frame(spec, np.array([0.0]))
    _, _, _, t1 = frustum_frame(spec, np.array([1.0]))
    ends = [(c0[0], t0[0]), (c1[0], -t1[0])]
    return Mesh(V, np.array(F), ends)


def sample_frustum_points(spec: FrustumSpec, n_levels=400, n_theta=360,
                          noise=0.0, rng=None, hole=None):
    """Dense surface samples (a synthetic range scan), optionally with noise and
    a missing patch.

    hole = (s_lo, s_hi, theta_lo_deg, theta_hi_deg): samples whose height s and
    parameter angle theta fall inside are removed (an occlusion).
    """
    rng = np.random.default_rng(rng)
    theta = np.linspace(0, 2 * np.pi, n_theta, endpoint=False)
    pts = []
    for s in np.linspace(0.0, 1.0, n_levels):
        ring = frustum_ring(spec, s, theta)
        if hole is not None:
            s0, s1, t0, t1 = hole
            if s0 <= s <= s1:
                th = np.degrees(theta)
                keep = ~((th >= t0) & (th <= t1))
                ring = ring[keep]
        pts.append(ring)
    P = np.vstack(pts)
    if noise > 0:
        P = P + rng.normal(0, noise, P.shape)
    return PointCloud(P)


# Table 3.1 models (twist from "x-z", bend from "x-y"; D11)
TABLE31_MODELS = {
    1: (0.0, 0.0),
    2: (30.0, 0.0),
    3: (0.0, 30.0),
    4: (30.0, 30.0),
    5: (60.0, 30.0),
    6: (30.0, 60.0),
}

# Table 3.1 as printed: entry [i][j] = (twist, bend, tilt) percent change of
# model i against template model j (lower triangle).
TABLE31_THESIS = {
    (2, 1): (15, 0, 7),
    (3, 1): (0, 15, 7), (3, 2): (15, 15, 15),
    (4, 1): (15, 15, 15), (4, 2): (0, 15, 7), (4, 3): (15, 0, 7),
    (5, 1): (30, 15, 22), (5, 2): (15, 15, 15), (5, 3): (30, 0, 15), (5, 4): (15, 0, 7),
    (6, 1): (15, 30, 22), (6, 2): (0, 30, 15), (6, 3): (15, 15, 15), (6, 4): (0, 15, 7),
    (6, 5): (15, 15, 15),
}


# =====================================================================
# Redeveloped synthetic shapes (V2): general tubes and the two-part torso
# =====================================================================

def smoothstep(x, a, b):
    """0 below a, 1 above b, C1-smooth cubic in between."""
    u = np.clip((np.asarray(x, float) - a) / (b - a), 0.0, 1.0)
    return u * u * (3 - 2 * u)


@dataclass
class TorsoSpec:
    """Peter's two-part torso model (Dec 2026), as a deformable tube.

    Normalised height s in [0, 1] runs from the bottom of the pelvis to the
    shoulder clipping plane along the axis (arc length `height`):

    * pelvis   0.00-0.25: short upright elliptical cylinder / wedge, widest at
      the hips, tapering slightly towards the top of the pelvis;
    * abdomen  0.25-0.44: narrower flexible connector;
    * ribcage  0.44-1.00: inverted elliptical frustum (ovoid), narrow at the
      waist, widest at the shoulders.

    Semi-axes a (lateral) and b (AP) are blended smoothly between the parts;
    sections are superellipses |u/a|^p + |v/b|^p = 1 (p = 2 is an ellipse;
    p > 2 is boxier, like a real torso).

    Deformation (all angles in degrees, ground truth for the indices):
    * bend: coronal tangent angle rises 0 -> bend_deg over `bend_zone` and
      stays there (the ribcage leans rigidly to the subject's right for +);
      with s_curve=True the upper trunk then turns back by s_ratio x bend_deg
      over `s_zone` (a double curve: 0 -> +bend -> -bend/2 for s_ratio 1.5,
      so the largest coronal change is the upper, reversed one);
    * tilt: same in the sagittal plane (+ = forward);
    * twist: in-plane rotation about the axis, 0 -> twist_deg over
      `twist_zone`, counter-clockwise seen from above for +, measured against
      a rotation-minimising frame (no frame spin).
    The pelvis is never deformed, as in a standing subject.
    """
    height: float = 520.0
    pelvis_top: float = 0.25
    rib_bottom: float = 0.44
    hip_a: float = 175.0
    hip_b: float = 115.0
    pelvis_top_a: float = 160.0
    pelvis_top_b: float = 105.0
    abdomen_a: float = 140.0
    abdomen_b: float = 98.0
    waist_rib_a: float = 145.0
    waist_rib_b: float = 103.0
    shoulder_a: float = 185.0
    shoulder_b: float = 115.0
    exponent: float = 2.4
    twist_deg: float = 0.0
    bend_deg: float = 0.0
    tilt_deg: float = 0.0
    s_curve: bool = False
    bend_zone: tuple = (0.25, 0.70)
    s_zone: tuple = (0.62, 1.0)
    s_ratio: float = 1.5  # upper curve reverses 1.5x the lower one (0 -> +b -> -b/2)
    twist_zone: tuple = (0.25, 0.85)
    n_levels: int = 181
    n_theta: int = 256

    def semi_axes(self, s):
        s = np.asarray(s, float)
        pt, rb = self.pelvis_top, self.rib_bottom
        # piecewise profiles
        pel_a = self.hip_a + (self.pelvis_top_a - self.hip_a) * np.clip(s / pt, 0, 1)
        pel_b = self.hip_b + (self.pelvis_top_b - self.hip_b) * np.clip(s / pt, 0, 1)
        u = np.clip((s - rb) / (1 - rb), 0, 1)
        egg = np.sin(0.5 * np.pi * u) ** 0.8  # ovoid: widens quickly, then levels
        rib_a = self.waist_rib_a + (self.shoulder_a - self.waist_rib_a) * egg
        rib_b = self.waist_rib_b + (self.shoulder_b - self.waist_rib_b) * egg
        w1 = smoothstep(s, pt - 0.04, pt + 0.04)  # pelvis -> abdomen
        w2 = smoothstep(s, rb - 0.04, rb + 0.04)  # abdomen -> ribcage
        a = (1 - w1) * pel_a + w1 * ((1 - w2) * self.abdomen_a + w2 * rib_a)
        b = (1 - w1) * pel_b + w1 * ((1 - w2) * self.abdomen_b + w2 * rib_b)
        return a, b

    def angles(self, s):
        """Ground-truth coronal (bend), sagittal (tilt) and twist angles (deg)."""
        z0, z1 = self.bend_zone
        r = smoothstep(s, z0, z1)
        if self.s_curve:
            r = r - self.s_ratio * smoothstep(s, *self.s_zone)
        phi = self.bend_deg * r
        psi = self.tilt_deg * smoothstep(s, z0, z1)
        th = self.twist_deg * smoothstep(s, *self.twist_zone)
        return phi, psi, th


def tube_centerline(angles_fn, height, n):
    """Centre line from coronal/sagittal tangent angles: t ~ (tan phi, tan psi, 1),
    so atan2(t_x, t_z) = phi and atan2(t_y, t_z) = psi exactly."""
    s = np.linspace(0, 1, n)
    phi, psi, th = angles_fn(s)
    t = np.column_stack([np.tan(np.radians(phi)), np.tan(np.radians(psi)), np.ones(n)])
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    ds = height / (n - 1)
    c = np.vstack([[0, 0, 0], np.cumsum(0.5 * (t[1:] + t[:-1]) * ds, axis=0)])
    return s, c, t, np.radians(th)


def make_torso(spec: TorsoSpec | None = None, **kw) -> Mesh:
    """Closed mesh of the two-part torso with end planes at the pelvis bottom
    and the shoulder clipping plane (perpendicular to the axis there)."""
    from .frames import rmf

    spec = spec or TorsoSpec()
    for k, v in kw.items():
        setattr(spec, k, v)
    nl, nt = spec.n_levels, spec.n_theta
    s, c, t, th = tube_centerline(spec.angles, spec.height, nl)
    r1 = rmf(c, t, np.array([1.0, 0.0, 0.0]))
    r2 = np.cross(t, r1)
    a, b = spec.semi_axes(s)
    theta = np.linspace(0, 2 * np.pi, nt, endpoint=False)
    p = 2.0 / spec.exponent
    cu = np.sign(np.cos(theta)) * np.abs(np.cos(theta)) ** p
    sv = np.sign(np.sin(theta)) * np.abs(np.sin(theta)) ** p
    rings = []
    for i in range(nl):
        u0, v0 = a[i] * cu, b[i] * sv
        u = u0 * np.cos(th[i]) - v0 * np.sin(th[i])
        v = u0 * np.sin(th[i]) + v0 * np.cos(th[i])
        rings.append(c[i] + np.outer(u, r1[i]) + np.outer(v, r2[i]))
    V = np.vstack(rings + [c[:1], c[-1:]])
    bottom, top = len(V) - 2, len(V) - 1
    F = []
    for i in range(nl - 1):
        for j in range(nt):
            q0 = i * nt + j
            q1 = i * nt + (j + 1) % nt
            q2 = (i + 1) * nt + j
            q3 = (i + 1) * nt + (j + 1) % nt
            F.append((q0, q1, q3))
            F.append((q0, q3, q2))
    for j in range(nt):
        F.append((bottom, (j + 1) % nt, j))
        F.append((top, (nl - 1) * nt + j, (nl - 1) * nt + (j + 1) % nt))
    ends = [(c[0], t[0]), (c[-1], -t[-1])]
    return Mesh(V, np.array(F), ends)


def torso_truth(spec: TorsoSpec):
    """Ground-truth signed ranges (twist, bend, tilt) in degrees, using the same
    'largest signed change, upper minus lower' rule as the V2 indices."""
    from .indices_v2 import signed_range

    s = np.linspace(0.05, 0.95, 1801)  # same inner 90 % as the index
    phi, psi, th = spec.angles(s)
    return {"twist": signed_range(th)[0], "bend": signed_range(phi)[0],
            "tilt": signed_range(psi)[0]}


def torso_truth_split(spec: TorsoSpec, split=None):
    """Ground truth for the split indices: the same signed ranges below and
    above the waist. The waist level is found from the model's own section
    areas with the same rule as the estimate (indices_v2.waist_level), unless
    `split` gives it."""
    from .indices_v2 import signed_range, waist_level

    s = np.linspace(0.0, 1.0, 2001)
    a, b = spec.semi_axes(s)
    sw = waist_level(s, a * b) if split is None else float(split)
    phi, psi, th = spec.angles(s)
    out = {"split_level": sw}
    for part, (lo, hi) in (("lower", (0.05, sw)), ("upper", (sw, 0.95))):
        m = (s >= lo) & (s <= hi)
        out[part] = {"twist": signed_range(th[m])[0], "bend": signed_range(phi[m])[0],
                     "tilt": signed_range(psi[m])[0]}
    return out

