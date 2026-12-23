"""Public body-shape data: the MakeHuman base mesh and its macro targets.

Source: the MakeHuman 1.x system assets (base mesh `base.obj` and the
`universal-<gender>-young-<muscle>-<weight>.target` shape targets), released
under CC0 1.0 (public domain dedication; see data/makehuman/LICENSE.ASSETS.md).
They are synthetic, artist-made body shapes with no person behind them, so
they carry no patient data. `experiments/fetch_makehuman.py` downloads them.

Conventions after loading: millimetres, Z up, +X the subject's right, +Y the
subject's front (MakeHuman: decimetres, y up, facing +z, subject's left +x).

The torso is the whole body mesh with two horizontal end planes: the lower one
just above the crotch (the first level where the section through the body
centre is a single loop), the upper one just below the armpits (the last level
before the arm loops join the trunk loop). Sections always keep the loop
nearest the body axis, so the arms and legs are never measured.

Known deformations with ground truth (applied to the whole body, about the
body axis, with a smooth ramp between two heights and rigid above):

* axial twist by `twist_deg` about a vertical axis through the lower-end
  centroid (or, with twist_axis="centroid", each level about its own
  centroid);
* coronal bend by `bend_deg`: each level is turned about the front-back axis
  by phi(z) and carried along the bent centre line c'(z) = (sin phi, 0, cos phi),
  the same construction as the synthetic two-part torso, so the
  rotation-minimising frame and the ground truth match the V2 definitions.
"""

from __future__ import annotations

import os

import numpy as np

from .geometry import Mesh
from .synthetic import smoothstep

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "makehuman")

MACRO = [f"universal-{g}-young-{m}muscle-{w}weight"
         for g in ("female", "male") for m in ("min", "average", "max")
         for w in ("min", "average", "max")]

# MakeHuman (x, y, z) -> ours (-x, z, y), times 100 (dm -> mm)
_R = np.array([[-1.0, 0, 0], [0, 0, 1.0], [0, 1.0, 0]])


def load_obj(path):
    V, groups, cur = [], {}, None
    with open(path) as fh:
        for line in fh:
            if line.startswith("v "):
                V.append([float(x) for x in line.split()[1:4]])
            elif line.startswith("g "):
                cur = line.split()[1]
            elif line.startswith("f "):
                groups.setdefault(cur, []).append([int(w.split("/")[0]) - 1 for w in line.split()[1:]])
    return np.array(V), groups


def load_target(path):
    idx, d = [], []
    with open(path) as fh:
        for line in fh:
            p = line.split()
            if len(p) == 4 and not line.startswith("#"):
                idx.append(int(p[0]))
                d.append([float(x) for x in p[1:]])
    return np.array(idx, int), np.array(d).reshape(-1, 3)


def body_mesh(target=None, data_dir=DATA_DIR):
    """Body-group mesh (triangulated quads) in our convention, optionally
    with one macro target applied at full weight."""
    V, groups = load_obj(os.path.join(data_dir, "base.obj"))
    V = V.copy()
    if target:
        idx, d = load_target(os.path.join(data_dir, target + ".target"))
        if len(idx):
            V[idx] += d
    faces = []
    for f in groups["body"]:
        for k in range(1, len(f) - 1):
            faces.append([f[0], f[k], f[k + 1]])
    F = np.array(faces)
    used = np.unique(F)
    remap = -np.ones(len(V), int)
    remap[used] = np.arange(len(used))
    V = (V[used] @ _R.T) * 100.0
    return Mesh(V, remap[F])


def _loops_at(mesh, z):
    loops = mesh.section_loops(np.array([0, 0, z]), np.array([0, 0, 1.0]))
    out = []
    for L in loops:
        uv = L[:, :2]
        x, y = uv[:, 0], uv[:, 1]
        a = 0.5 * (x @ np.roll(y, -1) - y @ np.roll(x, -1))
        out.append((abs(a), uv.mean(axis=0), uv))
    return out


def torso_range(mesh, step=5.0, margin=15.0, top_margin=None):
    """Lower and upper end heights (mm): above the crotch, below the armpits.
    top_margin (default: margin) is the gap kept below the armpit level; real
    scans, where an arm often nearly touches the trunk, use 40 mm."""
    zmin, zmax = mesh.V[:, 2].min(), mesh.V[:, 2].max()
    H = zmax - zmin
    zs = np.arange(zmin + 0.35 * H, zmin + 0.85 * H, step)
    single, arms = [], []
    for z in zs:
        lo = [L for L in _loops_at(mesh, z) if L[0] > 500.0]
        central = [L for L in lo if abs(L[1][0]) < 40.0]
        single.append(len(central) == 1)
        # arms are separate when a loop lies well off to each side (both arms:
        # on real scans one arm can meet the trunk lower than the other)
        arms.append(any(L[1][0] > 120.0 for L in lo) and any(L[1][0] < -120.0 for L in lo))
    single = np.array(single)
    arms = np.array(arms)
    i0 = int(np.argmax(single))  # first single central loop above the legs
    # last level, above the waist, where the arms are still separate loops
    mid = len(zs) // 2
    j = mid + int(np.argmax(~arms[mid:])) - 1 if (~arms[mid:]).any() else len(zs) - 1
    z0 = zs[i0] + margin
    z1 = zs[max(j, i0 + 1)] - (margin if top_margin is None else top_margin)
    return float(z0), float(z1)


def clear_top(mesh, z1, step=5.0, margin=15.0, min_area=500.0):
    """Upper end level for a deformed body: z1, or lower if an arm now touches
    the trunk there. Scans down from z1 + margin for the first level where the
    trunk and both arms are separate loops (three loops) and keeps the same
    margin below it, as torso_range does for the undeformed body."""
    z = z1 + margin
    while z > z1 - 300.0:
        if sum(L[0] > min_area for L in _loops_at(mesh, z)) >= 3:
            return float(min(z1, z - margin))
        z -= step
    return float(z1)


def torso_from_body(mesh, z_range=None):
    z0, z1 = z_range or torso_range(mesh)
    up = np.array([0, 0, 1.0])
    return Mesh(mesh.V, mesh.F, ends=[(np.array([0, 0, z0]), up), (np.array([0, 0, z1]), -up)])


def _rotate_about(P, C, T, ang):
    """Rotate points P (n, 3) by angles ang (n,) about the lines through C
    (n, 3) with unit directions T (n, 3) (Rodrigues)."""
    v = P - C
    c, s = np.cos(ang)[:, None], np.sin(ang)[:, None]
    k = T
    return C + v * c + np.cross(k, v) * s + k * np.sum(k * v, axis=1, keepdims=True) * (1 - c)


def twist_about_centreline(V, line, za, zb, twist_deg):
    """Turn every vertex about the trunk's own centre line: a vertex at height
    z is turned about the line's point at that height, about the line's local
    tangent there, by twist_deg x a smooth ramp of z from za to zb. Above the
    line's top the turn is rigid with the top point and tangent; below its
    bottom nothing moves. This is the twist of the anatomical model (each
    section turning in its own plane), as opposed to a turn about one
    vertical axis. Matching by height, not by nearest point, keeps the map
    smooth: nearest points jump between segments on the inside of the
    sagittal curve and fold the surface of heavier bodies."""
    from .indices_v2 import local_poly

    L = np.asarray(line, float)
    seg = np.linalg.norm(np.diff(L, axis=0), axis=1)
    sl = np.concatenate([[0], np.cumsum(seg)])
    sl /= sl[-1]
    Ls, Tl = local_poly(sl, L, 0.06)
    Tl /= np.linalg.norm(Tl, axis=1, keepdims=True)
    o = np.argsort(Ls[:, 2])
    zl = Ls[o, 2]
    z = np.clip(V[:, 2], zl[0], zl[-1])
    C = np.column_stack([np.interp(z, zl, Ls[o, k]) for k in range(3)])
    T = np.column_stack([np.interp(z, zl, Tl[o, k]) for k in range(3)])
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    r = np.radians(twist_deg) * smoothstep(z, za, zb)
    r[V[:, 2] < zl[0]] = 0.0
    return _rotate_about(V, C, T, r)


def deform_body(mesh, z0, z1, twist_deg=0.0, bend_deg=0.0, zone=(0.2, 0.8), twist_axis="vertical",
                centreline=None):
    """Apply a known axial twist and coronal bend between the end heights.

    The ramp runs over `zone` (fractions of z0..z1); below it nothing moves,
    above it the body turns rigidly. The axis is the vertical line through
    the mean of the end-section centroids. Ends move with the body."""
    V = mesh.V.copy()
    H = z1 - z0
    za, zb = z0 + zone[0] * H, z0 + zone[1] * H
    # body axis: centroid of the lower end section
    lo = [L for L in _loops_at(mesh, z0) if L[0] > 500.0]
    ax = min(lo, key=lambda L: np.linalg.norm(L[1]))[1]
    V[:, :2] -= ax
    # twist: "vertical" turns every level about one vertical axis through the
    # lower-end centroid, the way the upper body turns on the pelvis;
    # "centroid" turns each level about its own trunk centroid. Either way a
    # trunk with its natural sagittal curve gains some sideways lean, so the
    # deformation is not a pure twist of the V2 centre line (SPEC.md B1).
    if twist_deg and twist_axis == "centreline":
        if centreline is None:
            raise ValueError("twist_axis='centreline' needs the centre line (n, 3 points, upward)")
        cl = np.asarray(centreline, float).copy()
        cl[:, :2] -= ax
        V = twist_about_centreline(V, cl, za, zb, twist_deg)
    elif twist_deg and twist_axis == "vertical":
        r = np.radians(twist_deg) * smoothstep(V[:, 2], za, zb)
        c, s = np.cos(r), np.sin(r)
        x, y = V[:, 0].copy(), V[:, 1].copy()
        V[:, 0], V[:, 1] = c * x - s * y, s * x + c * y
    elif twist_deg:
        zg = np.arange(z0 - 30.0, z1 + 30.0, 5.0)
        cen = []
        for z in zg:
            lo = [L for L in _loops_at(mesh, z) if L[0] > 500.0]
            cen.append(min(lo, key=lambda L: np.linalg.norm(L[1] - ax))[1] - ax if lo else [np.nan, np.nan])
        cen = np.array(cen)
        ok = np.isfinite(cen[:, 0])
        cx = np.interp(V[:, 2], zg[ok], cen[ok, 0])
        cy = np.interp(V[:, 2], zg[ok], cen[ok, 1])
        r = np.radians(twist_deg) * smoothstep(V[:, 2], za, zb)
        c, s = np.cos(r), np.sin(r)
        x, y = V[:, 0] - cx, V[:, 1] - cy
        V[:, 0], V[:, 1] = cx + c * x - s * y, cy + s * x + c * y
    ends = [(np.array([0, 0, z0]), np.array([0, 0, 1.0])), (np.array([0, 0, z1]), np.array([0, 0, -1.0]))]
    if bend_deg:
        zz = np.linspace(min(V[:, 2].min(), z0) - 1, V[:, 2].max() + 1, 4001)
        ph = np.radians(bend_deg) * smoothstep(zz, za, zb)
        dz = zz[1] - zz[0]
        cx = np.concatenate([[0], np.cumsum(0.5 * (np.sin(ph[1:]) + np.sin(ph[:-1])) * dz)])
        cz = np.concatenate([[0], np.cumsum(0.5 * (np.cos(ph[1:]) + np.cos(ph[:-1])) * dz)])
        k0 = np.searchsorted(zz, za)
        cx -= cx[k0]
        cz += za - cz[k0]
        # points below za stay put; each level z keeps its offset from (0, y, z)
        p = np.interp(V[:, 2], zz, ph)
        X = np.interp(V[:, 2], zz, cx)
        Z = np.interp(V[:, 2], zz, cz)
        below = V[:, 2] < za
        x = V[:, 0].copy()
        V[:, 0] = np.where(below, x, X + np.cos(p) * x)
        V[:, 2] = np.where(below, V[:, 2], Z - np.sin(p) * x)
        # upper end plane moves with the body
        pe = np.radians(bend_deg)
        Xe, Ze = np.interp(z1, zz, cx), np.interp(z1, zz, cz)
        ends[1] = (np.array([Xe, 0, Ze]), -np.array([np.sin(pe), 0, np.cos(pe)]))
    V[:, :2] += ax
    for e in ends:
        e[0][:2] += ax
    return Mesh(V, mesh.F, ends=ends)
