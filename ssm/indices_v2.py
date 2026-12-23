"""Redefined deformation indices (V2, December 2026).

These replace the thesis's length-based twist / bend / tilt (Sec. 3.4.3), whose
exact formulas are not recoverable from the text. Each index is an angle in
degrees with a stated geometric meaning, computed from the structured splines
model (the h model curves, one per regular cross-section), in the body frame
set by the pose standard (pose.py): Z vertical, X the pelvis lateral axis
(+X = subject's right), Y = Z x X (+Y = front).

Definitions (full statements and invariance sketches in SPEC.md, B1):

* centroid line g(s): local quadratic (kernel) fit through the area centroids
  of the h model curves, s = normalised arc length; t(s) its unit tangent.
* coronal angle  phi(s) = atan2(t . X, t . Z)  (lean to the subject's right +)
* sagittal angle psi(s) = atan2(t . Y, t . Z)  (lean forward +)
* axial angle theta(s): major-axis angle (second moments of area) of model
  curve s, measured in its section plane from the pelvis lateral axis X
  projected onto that plane; counter-clockwise seen from above +.
* BEND  = signed range of phi, TILT = signed range of psi, TWIST = signed
  range of theta, where the signed range of f is f(s2) - f(s1) for the pair
  s1 < s2 with the largest |f(s2) - f(s1)| (the Cobb-angle construction:
  the angle between the two most tilted levels), taken over the inner
  90 % of the centroid line (the end 5 % at each end are left out).
* Two curves (SPEC B11): each angle also as its two opposite curves,
  ANGLE_pos = largest rise and ANGLE_neg = largest fall of the profile going
  up the trunk, both sizes >= 0. The signed range is the larger of the two,
  with its sign; the pair does not flip sign on near-straight trunks.
"""

from __future__ import annotations

import numpy as np
from scipy.interpolate import LSQUnivariateSpline

from .frames import orientation, polygon_moments, rmf
from .indices import classify

X_AX, Y_AX, Z_AX = np.eye(3)


def signed_range(f):
    """Largest |f[k] - f[i]| over i < k, returned signed (upper minus lower),
    with the indices (i, k). O(n)."""
    f = np.asarray(f, float)
    best, bi, bk = 0.0, 0, 0
    imin = imax = 0
    for k in range(1, len(f)):
        if f[k] - f[imin] > abs(best):
            best, bi, bk = f[k] - f[imin], imin, k
        if f[k] - f[imax] < -abs(best):
            best, bi, bk = f[k] - f[imax], imax, k
        if f[k] < f[imin]:
            imin = k
        if f[k] > f[imax]:
            imax = k
    return float(best), bi, bk


def two_curves(f):
    """The two opposite curves of a profile f (two curves, Dec 2026).

    rise = largest f[k] - f[i] over i < k (the profile's biggest increase going
    up the trunk), fall = largest f[i] - f[k] over i < k (its biggest
    decrease). Both are >= 0 and keep their direction from scan to scan, so a
    near-straight trunk with two small opposite curves gives two small numbers
    instead of one signed range that can take either sign. The signed range
    is whichever of the two is larger, with its sign. Returns
    (rise, fall, (i_rise, k_rise), (i_fall, k_fall)). O(n)."""
    f = np.asarray(f, float)
    rise = fall = 0.0
    ri = rk = fi = fk = 0
    imin = imax = 0
    for k in range(1, len(f)):
        if f[k] - f[imin] > rise:
            rise, ri, rk = float(f[k] - f[imin]), imin, k
        if f[imax] - f[k] > fall:
            fall, fi, fk = float(f[imax] - f[k]), imax, k
        if f[k] < f[imin]:
            imin = k
        if f[k] > f[imax]:
            imax = k
    return rise, fall, (ri, rk), (fi, fk)


def _lsq(s, y, n_knots, w=None):
    n_knots = int(max(0, min(n_knots, len(s) - 5)))
    knots = np.linspace(s[0], s[-1], n_knots + 2)[1:-1]
    return LSQUnivariateSpline(s, y, knots, w=w, k=3)


def local_poly(s, Y, bw, w=None, degree=2):
    """Kernel-weighted local polynomial fit of Y (n, m) against s, evaluated at
    every s (Gaussian kernel, standard deviation `bw` in units of s).
    Returns (value, first derivative). Degree 2 keeps the derivative free of
    first-order bias at the ends, where the window is one-sided."""
    s = np.asarray(s, float)
    Y = np.asarray(Y, float)
    one = Y.ndim == 1
    if one:
        Y = Y[:, None]
    w = np.ones_like(s) if w is None else np.asarray(w, float)
    val = np.empty_like(Y)
    der = np.empty_like(Y)
    for j, s0 in enumerate(s):
        d = s - s0
        k = w * np.exp(-0.5 * (d / bw) ** 2)
        V = np.vander(d, degree + 1, increasing=True)
        A = V.T @ (k[:, None] * V)
        B = V.T @ (k[:, None] * Y)
        beta = np.linalg.lstsq(A, B, rcond=None)[0]
        val[j], der[j] = beta[0], beta[1]
    if one:
        return val[:, 0], der[:, 0]
    return val, der


def section_shapes(sections, curves_uv, return_inside=False):
    """Per section: 3-D area centroid, major-axis angle in the section frame,
    anisotropy, area."""
    G, ang, an, area, inside = [], [], [], [], []
    for sec, uv in zip(sections, curves_uv):
        a, aniso, A, c = orientation(uv)
        G.append(sec.to_world(c[None])[0])
        ang.append(a)
        an.append(aniso)
        area.append(A)
        lo, hi = np.min(uv, axis=0), np.max(uv, axis=0)
        inside.append(bool(np.all(c >= lo) and np.all(c <= hi)))
    out = (np.array(G), np.array(ang), np.array(an), np.array(area))
    return out + (np.array(inside),) if return_inside else out


def broken_sections(area, inside, G=None, aniso=None, window=7, frac=0.4, jump=5.0):
    """Sections whose model curve is not a sound outline of the trunk, left
    out of the centre line and the angles:
      * the area centroid falls outside the curve's own bounding box (a
        folded or self-crossing curve);
      * the area is below `frac` of the running median area of its
        neighbours, or not finite;
      * the curve has collapsed to a line (anisotropy 0.99 or more);
      * the centroid lies further from the median of its neighbours'
        centroids than `jump` median section spacings and a quarter of the
        typical section width.
    A large unfilled hole in a scan is the usual cause."""
    area = np.asarray(area, float)
    n = len(area)
    h = window // 2
    med = np.array([np.median(area[max(0, i - h): i + h + 1]) for i in range(n)])
    bad = (~np.asarray(inside, bool)) | ~np.isfinite(area) | (area < frac * med)
    if aniso is not None:
        bad |= np.asarray(aniso, float) >= 0.99
    if G is not None and n >= 5:
        G = np.asarray(G, float)
        nb = np.array([np.median(np.delete(G[max(0, i - h): i + h + 1], min(i, h), axis=0), axis=0)
                       for i in range(n)])
        d = np.linalg.norm(G - nb, axis=1)
        step = np.median(np.linalg.norm(np.diff(G, axis=0), axis=1))
        # a quarter of the section's typical width as a floor: sections can
        # sit close together (adaptive levels), and a real bend then moves a
        # centroid many spacings without anything being wrong
        floor = 0.25 * np.sqrt(np.median(area[np.isfinite(area)])) if np.isfinite(area).any() else 0.0
        bad |= ~np.isfinite(d) | (d > max(jump * step, floor, 1e-9))
    return bad


def waist_level(s, area, search=(0.2, 0.7), band=0.03):
    """Normalised level of the waist: the middle of the run of sections whose
    area is within `band` (fraction) of the smallest area inside `search`.
    The middle of the band, not the single smallest section, because the
    abdomen is often a near-constant plateau and noise would move a plain
    argmin from one end of it to the other."""
    s = np.asarray(s, float)
    area = np.asarray(area, float)
    m = (s >= search[0]) & (s <= search[1])
    if m.sum() < 3:
        return 0.5
    a = area[m]
    amin = a.min()
    near = s[m][a <= amin * (1 + band)]
    return float(0.5 * (near.min() + near.max()))


def deformation_angles(sections, curves_uv, n_knots=6, min_aniso=0.02,
                       smoother="local", bw=0.06, twist_ref="rmf", trim=0.05,
                       split="waist"):
    """V2 indices. `curves_uv[j]` is the model curve of section j sampled in
    that section's (e1, e2) coordinates.

    Besides the whole-trunk indices, the result holds "lower" and "upper"
    (split V2): the same three signed ranges taken separately below and above
    the split level. split="waist" (default) puts it at the waist found from
    the section areas (waist_level); a number puts it at that normalised
    level; None leaves the split out."""
    G, alpha, an, area, inside = section_shapes(sections, curves_uv, return_inside=True)
    bad = broken_sections(area, inside, G=G, aniso=an)
    n_broken = int(bad.sum())
    if n_broken and (~bad).sum() >= 6:
        G, alpha, an, area = G[~bad], alpha[~bad], an[~bad], area[~bad]
        sections = [sec for sec, b in zip(sections, bad) if not b]
    seg = np.linalg.norm(np.diff(G, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    L = float(s[-1])
    s = s / L
    keep = np.concatenate([[True], np.diff(s) > 1e-9])
    G, alpha, an, area, s = G[keep], alpha[keep], an[keep], area[keep], s[keep]
    secs = [sec for sec, k in zip(sections, keep) if k]
    if smoother == "local":
        P, T = local_poly(s, G, bw)
    else:
        sp = [_lsq(s, G[:, i], n_knots) for i in range(3)]
        P = np.column_stack([f(s) for f in sp])
        T = np.column_stack([f.derivative()(s) for f in sp])
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    phi = np.degrees(np.arctan2(T @ X_AX, T @ Z_AX))
    psi = np.degrees(np.arctan2(T @ Y_AX, T @ Z_AX))
    # axial angle against a reference direction in each section plane:
    # "projected" (V2 default): the pelvis lateral axis X projected onto the
    # section plane; "rmf": a rotation-minimising frame carried up the centre
    # line from X. The RMF picks up a geometric twist (holonomy) when the line
    # curves in two planes at once (sagittal posture plus a coronal bend), so
    # it reports twist that no section actually has relative to the pelvis.
    if twist_ref == "rmf":
        refs = rmf(P, T, X_AX)
    else:
        refs = np.repeat(X_AX[None], len(secs), axis=0)
    gam = []
    for sec, rr in zip(secs, refs):
        rp = rr - (rr @ sec.n) * sec.n
        gam.append(np.arctan2(rp @ sec.e2, rp @ sec.e1))
    th2 = np.unwrap(2.0 * (alpha - np.array(gam)))
    w = np.clip(an / 0.1, 0.0, 1.0) + 1e-6
    ok = an >= min_aniso
    if ok.sum() >= 6 and smoother == "local":
        theta = np.degrees(0.5 * local_poly(s, th2, bw, w=np.where(ok, w, 0.0) + 1e-9)[0])
    elif ok.sum() >= 6:
        th_sp = _lsq(s[ok], th2[ok], n_knots, w=w[ok])
        theta = np.degrees(0.5 * th_sp(s))
    else:
        theta = np.full_like(s, np.nan)
    theta = theta - theta[0]

    # twist about the pelvis vertical: the major axis of each section, in the
    # world, projected onto the horizontal plane and measured about Z from the
    # pelvis lateral axis X. Same doubled-angle unwrap and smoothing as theta.
    mv = np.array([np.cos(a) * sec.e1 + np.sin(a) * sec.e2 for a, sec in zip(alpha, secs)])
    tv2 = np.unwrap(2.0 * np.arctan2(mv[:, 1], mv[:, 0]))
    if ok.sum() >= 6:
        theta_v = np.degrees(0.5 * local_poly(s, tv2, bw, w=np.where(ok, w, 0.0) + 1e-9)[0])
        theta_v = theta_v - theta_v[0]
    else:
        theta_v = np.full_like(s, np.nan)
    # Cobb-style ranges over the inner part of the trunk: the first and last
    # `trim` of arc length are left out, where the one-sided fits are least
    # certain (end sections of a scan are the noisiest)
    inner = np.nonzero((s >= trim) & (s <= 1 - trim))[0]
    i0 = int(inner[0]) if len(inner) else 0

    def rng(f):
        if len(inner) > 2:
            v, a, b = signed_range(f[inner])
            return v, a + i0, b + i0
        return signed_range(f)

    tw, ti, tk = rng(theta) if np.isfinite(theta).all() else (np.nan, 0, 0)
    bd, bi, bk = rng(phi)
    tl, li, lk = rng(psi)
    out = {
        "twist": tw, "bend": bd, "tilt": tl,
        "net": {"twist": float(theta[-1] - theta[0]), "bend": float(phi[-1] - phi[0]),
                "tilt": float(psi[-1] - psi[0])},
        "levels": {"twist": (s[ti], s[tk]), "bend": (s[bi], s[bk]), "tilt": (s[li], s[lk])},
        "profile": {"s": s, "phi": phi, "psi": psi, "theta": theta, "anisotropy": an,
                    "centroids": G},
        "length": L,
        "low_anisotropy_sections": int((~ok).sum()),
        "broken_sections_left_out": n_broken,
    }
    def rng_or_nan(f):
        return rng(f)[0] if np.isfinite(f).all() else float("nan")

    # two curves (Dec 2026): each angle also as its two opposite curves, the
    # largest rise ("_pos") and the largest fall ("_neg") of the profile going
    # up the trunk, both as sizes >= 0 (SPEC B11)
    def curves(f, idx):
        if len(idx) < 3 or not np.isfinite(f[idx]).all():
            return float("nan"), float("nan")
        r, fl, _, _ = two_curves(f[idx])
        return r, fl

    whole = inner if len(inner) > 2 else np.arange(len(s))
    for name, f in (("twist", theta), ("bend", phi), ("tilt", psi)):
        out[name + "_pos"], out[name + "_neg"] = curves(f, whole)

    # secondary twist index: the same signed range of the turn about the
    # pelvis vertical (SPEC B8); the primary twist above is about the trunk's
    # own centre line
    out["twist_vertical"] = rng_or_nan(theta_v)
    out["profile"]["theta_vertical"] = theta_v

    # corrected twist (companion theory paper, TBME-03691-2026): theta_c = theta - int t_y dphi.
    # The integral is the twist a rigid side bend adds to theta on a trunk
    # that leans front to back; theta_c is unchanged by any rigid side bend.
    # Reported beside theta, never in its place.
    ty = T @ Y_AX
    ph = np.radians(phi)
    coupling = np.degrees(np.concatenate([[0.0], np.cumsum(0.5 * (ty[1:] + ty[:-1]) * np.diff(ph))]))
    theta_c = theta - coupling
    out["twist_c"] = rng_or_nan(theta_c)
    out["twist_c_pos"], out["twist_c_neg"] = curves(theta_c, whole)
    out["net"]["twist_c"] = float(theta_c[-1] - theta_c[0])
    out["net"]["coupling"] = float(coupling[-1])
    out["coupling_range"] = rng_or_nan(coupling)
    out["profile"]["theta_c"] = theta_c
    out["profile"]["coupling"] = coupling

    out["class"] = classify(tw if np.isfinite(tw) else 0.0, bd, tl)
    if split is not None:
        sw = waist_level(s, area) if split == "waist" else float(split)
        out["split_level"] = sw
        for part, (lo, hi) in (("lower", (trim, sw)), ("upper", (sw, 1 - trim))):
            idx = np.nonzero((s >= lo) & (s <= hi))[0]
            res = {}
            for name, f in (("twist", theta), ("bend", phi), ("tilt", psi), ("twist_vertical", theta_v),
                            ("twist_c", theta_c)):
                if len(idx) < 3 or not np.isfinite(f[idx]).all():
                    res[name] = float("nan")
                else:
                    res[name] = signed_range(f[idx])[0]
                if name != "twist_vertical":
                    res[name + "_pos"], res[name + "_neg"] = curves(f, idx)
            out[part] = res
    return out
