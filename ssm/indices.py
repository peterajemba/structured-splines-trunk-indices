"""Twist, bend and tilt deformation indices and the nine deformity classes.

Thesis mapping: Sec. 3.4.3 A-D (absolute origin, corresponding segments,
eqs. 22-24, tracking against a template), Sec. 4.3.2 (aggregation in w
horizontal sections per quadrant, w = 3), Sec. 4.3.3 (eqs. 9-11 with
alternative J forms), Sec. 4.4.1 and Table 4.2 (classes).

The index equations survive the PDF extraction only in part. What is legible:
* k_b = w * max(|g_z|, |h_z|), k_t uses the y components, k_a the x components;
* J_z = (g_z - h_z)^2, alternatives |g_z - h_z| and (g_z - h_z)^3;
* G^i, H^i are the "absolute lengths" of the centroids of the i-th left and
  right segments; positive deformity = rotation to the right or front.

Rebuilt formula (D14-D16), for component q in {x, y, z} and corresponding
pairs i = 1..n (n = w for back scans, 2w for full torsos):

    d_q^i = R_q^i - M(L^i)_q        (M mirrors the left centroid across the
                                      sagittal plane: x -> -x)
    Psi_q = sign(sum_i d_q^i) * sum_i |d_q^i| / (n * Lmax_q)

with Lmax_q the largest |component| over all segment centroids, measured from
the absolute origin. sum |d| equals sum sqrt(J) with J = d^2, which reads as
the legible fragment of eq. 22. Indices are reported x100 ("points").

Component-to-index map (D15): bend <- z (k_b uses z), twist <- y (k_t uses
y), tilt <- x (k_a uses x).
"""

from __future__ import annotations

import numpy as np

INDEX_COMPONENT = {"tilt": 0, "twist": 1, "bend": 2}

# Table 4.2: class -> signs of (bend, tilt, twist); +1 positive, -1 negative
CLASS_TABLE = {
    1: (+1, +1, +1), 2: (+1, +1, -1), 3: (+1, -1, +1), 4: (+1, -1, -1),
    5: (-1, +1, +1), 6: (-1, +1, -1), 7: (-1, -1, +1), 8: (-1, -1, -1),
}


def classify(twist, bend, tilt, zero_tol=0.0):
    """Class 0-8 from index signs (Table 4.2). Zero counts as positive unless
    all three are zero (Sec. 4.4.1)."""
    vals = (bend, tilt, twist)
    if all(abs(v) <= zero_tol for v in vals):
        return 0
    neg = [v < -zero_tol for v in vals]
    return 1 + 4 * neg[0] + 2 * neg[1] + neg[2]


def segment_centroids(sections, dominant_world, w=3, halves=("front", "back"), tol=1e-4):
    """Centroids of dominant points per (band, half, side).

    Each section is split by its own centroid along its lateral axis e1
    (left/right) and AP axis e2 (front/back) (D13). A point lying on a split
    line (within tol x section size) counts half to each side, so symmetric
    sections give exactly mirror-image segments. Bands are w equal groups of
    consecutive sections from the bottom.
    Returns dict[(band, half, side)] -> 3-D centroid (world coordinates).
    """
    h = len(sections)
    acc = {}
    for j, (sec, D) in enumerate(zip(sections, dominant_world)):
        band = min(j * w // h, w - 1)
        rel = D - sec.centroid
        u, v = rel @ sec.e1, rel @ sec.e2
        t = tol * max(np.abs(u).max(), np.abs(v).max(), 1e-12)
        wr = np.where(u > t, 1.0, np.where(u < -t, 0.0, 0.5))
        wf = np.where(v > t, 1.0, np.where(v < -t, 0.0, 0.5))
        for half, hw in (("front", wf), ("back", 1 - wf)):
            if half not in halves:
                continue
            for side, sw in (("right", wr), ("left", 1 - wr)):
                wt = hw * sw
                if wt.sum() > 0:
                    a = acc.setdefault((band, half, side), [np.zeros(3), 0.0])
                    a[0] += (wt[:, None] * D).sum(axis=0)
                    a[1] += wt.sum()
    return {k: v[0] / v[1] for k, v in acc.items()}


def absolute_origin(sections):
    """Absolute origin (D12): mean of the section centroids, i.e. the mid-point
    of the centroid line weighted by equal volumes. For a symmetric object this
    lies on the plane of symmetry, as Sec. 3.4.3 A requires."""
    return np.mean([s.centroid for s in sections], axis=0)


def deformation_indices(sections, dominant_world, w=3, halves=("front", "back"),
                        form="thesis", origin=None):
    """Return dict with twist, bend, tilt (x100, signed) and diagnostics."""
    seg = segment_centroids(sections, dominant_world, w, halves)
    O = absolute_origin(sections) if origin is None else np.asarray(origin, float)
    pairs = []
    for band in range(w):
        for half in halves:
            L, R = seg.get((band, half, "left")), seg.get((band, half, "right"))
            if L is None or R is None:
                continue
            pairs.append((band, half, L - O, R - O))
    if not pairs:
        raise ValueError("no corresponding segment pairs")
    Ls = np.array([p[2] for p in pairs])
    Rs = np.array([p[3] for p in pairs])
    M = Ls * np.array([-1.0, 1.0, 1.0])  # mirror across the sagittal plane
    d = Rs - M  # (n, 3)
    Lmax = np.maximum(np.abs(Ls).max(axis=0), np.abs(Rs).max(axis=0))
    Lmax = np.maximum(Lmax, 1e-12)
    n = len(pairs)
    if form == "thesis":
        mag = np.abs(d).sum(axis=0) / (n * Lmax)
        sgn = np.where(d.sum(axis=0) >= 0, 1.0, -1.0)
        vals = sgn * mag
    elif form == "rms":
        vals = np.sign(d.sum(axis=0) + 1e-300) * np.sqrt((d**2).mean(axis=0)) / Lmax
    elif form == "signed":
        vals = d.sum(axis=0) / (n * Lmax)
    elif form == "angle":
        # mean rotation (degrees) of the left->right centroid line: top view for
        # twist, frontal view for bend; tilt = sagittal rotation of the
        # back->front line (D17). Reported in degrees, not x100.
        v = Rs - Ls
        tw = np.degrees(np.arctan2(v[:, 1], v[:, 0])).mean()
        bd = np.degrees(np.arctan2(-v[:, 2], v[:, 0])).mean()
        segd = segment_centroids(sections, dominant_world, w, ("front", "back"))
        tl = []
        for band in range(w):
            for side in ("left", "right"):
                F, B = segd.get((band, "front", side)), segd.get((band, "back", side))
                if F is not None and B is not None:
                    u = F - B
                    tl.append(np.degrees(np.arctan2(-u[2], u[1])))
        tl = float(np.mean(tl)) if tl else 0.0
        vals = np.array([tl, tw, bd]) / 100.0
    elif form == "axis":
        # Direct geometric reference, not in the thesis (D18): twist = mean
        # in-plane rotation of each section's principal (major) axis; bend and
        # tilt = mean rotation of the section normals in the frontal (x-z) and
        # sagittal (y-z) planes. Degrees.
        tw_s, bd_s, tl_s = [], [], []
        for sec in sections:
            uv = sec.uv - sec.uv.mean(axis=0)
            ev, evec = np.linalg.eigh(uv.T @ uv)
            a = evec[:, -1]
            ang = np.degrees(np.arctan2(a[1], a[0]))
            ang = (ang + 90.0) % 180.0 - 90.0
            tw_s.append(ang)
            nrm = sec.n if sec.n[2] >= 0 else -sec.n
            bd_s.append(np.degrees(np.arctan2(nrm[0], nrm[2])))
            tl_s.append(np.degrees(np.arctan2(nrm[1], nrm[2])))
        vals = np.array([np.mean(tl_s), np.mean(tw_s), np.mean(bd_s)]) / 100.0
    elif form == "cube":
        vals = (d**3).sum(axis=0) / (n * Lmax**3)
    else:
        raise ValueError(form)
    out = {name: 100.0 * float(vals[c]) for name, c in INDEX_COMPONENT.items()}
    # how far the sign can be trusted: |sum d| / sum |d| (1 = all pairs agree)
    agree = np.abs(d.sum(axis=0)) / np.maximum(np.abs(d).sum(axis=0), 1e-12)
    out["sign_agreement"] = {name: float(agree[c]) for name, c in INDEX_COMPONENT.items()}
    out["n_pairs"] = n
    out["pair_differences"] = d
    out["origin"] = O
    out["Lmax"] = Lmax
    out["class"] = classify(out["twist"], out["bend"], out["tilt"])
    return out


def band_indices(sections, dominant_world, w=3, halves=("front", "back")):
    """Per-band (twist, bend, tilt) for status diagrams (Fig. 3.9 / 4.8): one
    set per band, using that band's pairs only and the global normaliser."""
    full = deformation_indices(sections, dominant_world, w, halves)
    d, Lmax = full["pair_differences"], full["Lmax"]
    per = len(halves)
    out = []
    for b in range(w):
        db = d[b * per:(b + 1) * per]
        row = {}
        for name, c in INDEX_COMPONENT.items():
            row[name] = 100.0 * float(np.sign(db[:, c].sum() + 1e-300) *
                                      np.abs(db[:, c]).sum() / (len(db) * Lmax[c]))
        out.append(row)
    return out


def change_vs_template(idx, template):
    """Signed change in (twist, bend, tilt) relative to a template (Sec. 3.4.3 D)."""
    return {k: idx[k] - template[k] for k in ("twist", "bend", "tilt")}
