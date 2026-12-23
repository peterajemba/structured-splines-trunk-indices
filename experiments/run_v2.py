"""V2 experiments (December 2026): redefined indices, two-part torso, pose
standard, dominant-point search speed, baselines and public body shapes.

Usage:  python experiments/run_v2.py [part ...]
parts:  frustums torso invariance bodies speed   (default: all)
Results go to results/v2/ (JSON, CSV) and results/v2/figures/.
"""
import os
import sys
import time
from multiprocessing import Pool

from common import ROOT, save_json  # noqa: F401  (sets sys.path)

import numpy as np
from scipy.stats import spearmanr

from ssm import SSMConfig, build_model, v2_config
from ssm.baselines import asymmetry_map, pca_angles
from ssm.bodies import MACRO, body_mesh, clear_top, deform_body, torso_from_body, torso_range
from ssm.geometry import Mesh
from ssm.bspline import curve_distance, dominant_points
from ssm.geometry import PointCloud
from ssm.indices_v2 import deformation_angles
from ssm.pose import apply_pelvis_frame
from ssm.indices_v2 import local_poly, signed_range
from ssm.synthetic import (TABLE31_MODELS, FrustumSpec, TorsoSpec, make_frustum, make_torso, smoothstep,
                           torso_truth, torso_truth_split)

OUT = os.path.join(ROOT, "results", "v2")
os.makedirs(OUT, exist_ok=True)
H = C = 60
KEYS = ("twist", "bend", "tilt")
WORKERS = 3


def v2(surface, **kw):
    M = build_model(surface, v2_config(h=H, c=C, n_fine=120, **kw))
    a = M.angles
    r = {k: float(a[k]) for k in KEYS}
    r["twist_vertical"] = float(a["twist_vertical"])
    if "lower" in a:
        r["split_level"] = float(a["split_level"])
        for part in ("lower", "upper"):
            r[part] = {k: float(a[part][k]) for k in KEYS + ("twist_vertical",)}
    return r, M


def v1(surface):
    M = build_model(surface, SSMConfig(h=H, c=C, n_fine=120))
    return {k: float(M.indices[k]) for k in KEYS}


def baselines(surface):
    s, _ = apply_pelvis_frame(surface)
    p = pca_angles(s)
    a = asymmetry_map(s)
    return p, {"rms": a["rms"], "max": a["max"]}, a


def save(name, obj):
    import json

    def conv(o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        raise TypeError(type(o))
    with open(os.path.join(OUT, name), "w") as f:
        json.dump(obj, f, indent=1, default=conv)


# ---------------------------------------------------------------- frustums
def frustums():
    out = {}
    for m, (tw, bd) in TABLE31_MODELS.items():
        r, M = v2(make_frustum(FrustumSpec(twist_deg=tw, bend_deg=bd)))
        full = deformation_angles(M.sections, M.curves_uv, trim=0.0)
        out[f"M{m}"] = {"applied": {"twist": tw, "bend": bd, "tilt": 0.0}, "v2": r,
                        "v2_whole_length": {k: float(full[k]) for k in KEYS}}
        print("frustum", m, r, flush=True)
    save("frustums_v2.json", out)
    return out


# ---------------------------------------------------------------- torso grid
def torso_specs():
    specs = []
    for tw in (0, 15, 30, 45, 60):
        for bd in (0, 10, 20, 30, 40, 50):
            specs.append(dict(twist_deg=tw, bend_deg=bd))
    for tl in (10, 20, 30):
        specs.append(dict(tilt_deg=tl))
        specs.append(dict(twist_deg=30, bend_deg=20, tilt_deg=tl))
    for bd in (10, 20, 30):
        specs.append(dict(bend_deg=bd, s_curve=True))
    return specs


def _torso_case(kw):
    spec = TorsoSpec(**kw)
    mesh = make_torso(spec)
    t0 = time.perf_counter()
    r2, M = v2(mesh)
    dt = time.perf_counter() - t0
    r1 = v1(mesh)
    p, a, _ = baselines(mesh)
    return {"spec": kw, "truth": torso_truth(spec), "truth_split": torso_truth_split(spec), "v2": r2,
            "v1_thesis": r1, "pca": p,
            "asym": a, "seconds_v2": dt}


def metrics(rows, est):
    """MAE (deg) where the index is meant to be in degrees, crosstalk (mean |x|
    on components with zero truth), Spearman rank correlation with truth."""
    out = {}
    for k in KEYS:
        t = np.array([r["truth"][k] for r in rows])
        e = np.array([r[est][k] for r in rows])
        nz = np.abs(t) > 1e-6
        out[k] = {
            "mae_deg": float(np.mean(np.abs(e - t))),
            "crosstalk": float(np.mean(np.abs(e[~nz]))) if (~nz).any() else None,
            "spearman": float(spearmanr(t, e).correlation) if np.ptp(t) > 0 and np.ptp(e) > 0 else None,
        }
    return out


def split_metrics(rows):
    """MAE and crosstalk of the split (lower / upper) V2 indices against the
    split ground truth, and the waist-level error."""
    out = {"split_level_abs_error": float(np.mean([abs(r["v2"]["split_level"] - r["truth_split"]["split_level"])
                                                   for r in rows]))}
    for part in ("lower", "upper"):
        out[part] = {}
        for k in KEYS:
            t = np.array([r["truth_split"][part][k] for r in rows])
            e = np.array([r["v2"][part][k] for r in rows])
            z = np.abs(t) < 0.05
            out[part][k] = {"mae_deg": float(np.mean(np.abs(e - t))),
                            "max_abs_error_deg": float(np.max(np.abs(e - t))),
                            "crosstalk": float(np.mean(np.abs(e[z]))) if z.any() else None}
    return out


def torso():
    with Pool(WORKERS) as pool:
        rows = pool.map(_torso_case, torso_specs())
    for r in rows:
        print("torso", r["spec"], {k: round(r["v2"][k], 1) for k in KEYS}, flush=True)
    summ = {e: metrics(rows, e) for e in ("v2", "pca")}
    summ["v1_thesis"] = {k: {"spearman": metrics(rows, "v1_thesis")[k]["spearman"],
                             "crosstalk_units": metrics(rows, "v1_thesis")[k]["crosstalk"]} for k in KEYS}
    # asymmetry: rank correlation with deformation size
    size = np.array([abs(r["truth"]["twist"]) + abs(r["truth"]["bend"]) for r in rows])
    rms = np.array([r["asym"]["rms"] for r in rows])
    summ["asym"] = {"spearman_rms_vs_twist_plus_bend": float(spearmanr(size, rms).correlation),
                    "rms_when_only_tilt": float(np.mean([r["asym"]["rms"] for r in rows
                                                         if r["truth"]["twist"] == 0 and r["truth"]["bend"] == 0]))}
    summ["v2_split"] = split_metrics(rows)
    tv = np.array([r["v2"]["twist_vertical"] for r in rows])
    tt = np.array([r["truth"]["twist"] for r in rows])
    bent = np.array([(r["truth"]["bend"] != 0 or r["truth"]["tilt"] != 0) for r in rows])
    summ["twist_vertical"] = {"mae_deg": float(np.mean(np.abs(tv - tt))),
                              "mae_deg_straight": float(np.mean(np.abs(tv - tt)[~bent])),
                              "mae_deg_bent_or_tilted": float(np.mean(np.abs(tv - tt)[bent])),
                              "max_abs_error_deg": float(np.max(np.abs(tv - tt)))}
    save("torso_grid.json", {"rows": rows, "summary": summ})
    return rows, summ


# ---------------------------------------------------------------- invariance
def sample_mesh(mesh, n=60000, noise=0.0, rng=0, drop_caps=True):
    """Point cloud sampled from a mesh surface. drop_caps leaves out the
    flat end caps that close the synthetic torsos (no scanner sees them: the
    neck, arms and legs are open); with noise, cap points sit inside the end
    sections and throw their centroids off."""
    rng = np.random.default_rng(rng)
    V, F = mesh.V, mesh.F
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    f = rng.choice(len(F), n, p=area / area.sum())
    u, v = rng.random(n), rng.random(n)
    m = u + v > 1
    u[m], v[m] = 1 - u[m], 1 - v[m]
    P = a[f] + u[:, None] * (b[f] - a[f]) + v[:, None] * (c[f] - a[f])
    if drop_caps and mesh.ends:
        for p0, n0 in mesh.ends:
            P = P[(P - np.asarray(p0)) @ np.asarray(n0) > 0.5]
    if noise:
        P = P + rng.normal(0, noise, P.shape)
    return PointCloud(P, ends=mesh.ends)


def rotz(deg):
    a = np.radians(deg)
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])


def invariance():
    spec = TorsoSpec(twist_deg=30, bend_deg=30, tilt_deg=10)
    mesh = make_torso(spec)
    out = {"truth": torso_truth(spec), "truth_split": torso_truth_split(spec)}
    cases = {
        "original": (mesh, {}),
        "translated (+500,-200,+80) mm": (mesh.transformed(t=np.array([500.0, -200, 80])), {}),
        "turned 20 deg about vertical": (mesh.transformed(R=rotz(20)), {}),
        "turned 90 deg about vertical": (mesh.transformed(R=rotz(90)), {}),
        "turned 20 deg, scanner frame (no pose standard)": (mesh.transformed(R=rotz(20)), {"align": "none"}),
        "uniform scale x0.8": (mesh.transformed(S=np.array([0.8, 0.8, 0.8])), {}),
        "non-uniform scale x(1.2,1,1)": (mesh.transformed(S=np.array([1.2, 1.0, 1.0])), {}),
        "mirrored left-right": (mirror(mesh), {}),
        "no end-plane guard": (mesh, {"guard_ends": False}),
        "h=30 sections": (mesh, {"h": 30}),
        "h=120 sections": (mesh, {"h": 120}),
        "c=30 dominant points": (mesh, {"c": 30}),
    }
    for sd in (0.0, 1.0, 3.0):
        for seed in range(5):
            cases[f"point cloud, noise sd {sd:g} mm, draw {seed + 1}"] = (sample_mesh(mesh, noise=sd, rng=seed), {})
    for name, (s, kw) in cases.items():
        cfg = dict(h=H, c=C, n_fine=120)
        cfg.update(kw)
        try:
            M = build_model(s, v2_config(**cfg))
            out[name] = {k: float(M.angles[k]) for k in KEYS}
            out[name]["lower"] = {k: float(M.angles["lower"][k]) for k in KEYS}
            out[name]["upper"] = {k: float(M.angles["upper"][k]) for k in KEYS}
            out[name]["split_level"] = float(M.angles["split_level"])
        except Exception as e:  # report, don't hide
            out[name] = {"error": repr(e)}
        print("inv", name, out[name], flush=True)
    save("invariance_v2.json", out)
    return out


def mirror(mesh):
    from ssm.geometry import Mesh
    S = np.diag([-1.0, 1, 1])
    ends = [(S @ p, S @ n) for p, n in mesh.ends]
    return Mesh(mesh.V @ S, mesh.F[:, ::-1], ends=ends)


# ---------------------------------------------------------------- bodies
# (twist, bend, twist axis): "vertical" turns every level about one vertical
# axis through the pelvis; "centreline" turns each section about the trunk's
# own centre line (the anatomical model). Keys: "tw,bd" for vertical (as in
# the first V2 runs), "tw,bd,cl" for centre line.
DEFS = [(0, 0, "vertical"), (20, 0, "vertical"), (0, 20, "vertical"), (20, 20, "vertical"),
        (20, 0, "centreline"), (20, 20, "centreline")]


def dkey(tw, bd, axis="vertical"):
    return f"{tw},{bd}" + (",cl" if axis == "centreline" else "")


def centreline_lean(P, sw, trim=0.05, bw=0.06):
    """Signed coronal-lean ranges (whole, lower, upper) of a centre line given
    by points P, with the same smoother and rule as the V2 bend index."""
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    s /= s[-1]
    _, T = local_poly(s, P, bw)
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    phi = np.degrees(np.arctan2(T[:, 0], T[:, 2]))
    out = {}
    for name, (lo, hi) in (("whole", (trim, 1 - trim)), ("lower", (trim, sw)), ("upper", (sw, 1 - trim))):
        m = (s >= lo) & (s <= hi)
        out[name] = signed_range(phi[m])[0]
    return out


def input_frame_centroids(M):
    return M.centre_line()


def twisted_centreline_check(m, z0, z1, M0, twist_deg=20.0, zone=(0.2, 0.8)):
    """Geometric check of the twist-to-bend coupling: turn the undeformed
    body's own V2 centre-line points with the same vertical-axis twist as
    deform_body and measure how much sideways lean that gives the line
    itself, without re-slicing or re-fitting the surface."""
    from ssm.bodies import _loops_at

    P = input_frame_centroids(M0)
    lo = [L for L in _loops_at(m, z0) if L[0] > 500.0]
    ax = min(lo, key=lambda L: np.linalg.norm(L[1]))[1]
    Hh = z1 - z0
    za, zb = z0 + zone[0] * Hh, z0 + zone[1] * Hh
    Q = P.copy()
    Q[:, :2] -= ax
    r = np.radians(twist_deg) * smoothstep(Q[:, 2], za, zb)
    x, y = Q[:, 0].copy(), Q[:, 1].copy()
    Q[:, 0], Q[:, 1] = np.cos(r) * x - np.sin(r) * y, np.sin(r) * x + np.cos(r) * y
    Q[:, :2] += ax
    sw = M0.angles["split_level"]
    g0, g1 = centreline_lean(P, sw), centreline_lean(Q, sw)
    return {k: float(g1[k] - g0[k]) for k in g0}


def _body_case(target):
    m = body_mesh(target)
    z0, z1 = torso_range(m)
    out = {"target": target, "z_range": (z0, z1), "cases": {}}
    line = None
    for tw, bd, axis in DEFS:
        ref = None
        if tw or bd:
            s = deform_body(m, z0, z1, tw, bd, twist_axis=axis, centreline=line)
            if axis == "centreline":
                # turning about the curved centre line moves the arms up and
                # down; keep the upper end below where an arm meets the trunk,
                # and compare with the undeformed body cut at the same level
                z1c = clear_top(Mesh(s.V, s.F), z1)
                if z1c < z1 - 1.0:  # same deformation, upper end plane moved down
                    s.ends = [s.ends[0], (np.array([0, 0, z1c]), np.array([0, 0, -1.0]))]
                    ref = (z1c, v2(torso_from_body(m, (z0, z1c)))[0])
        else:
            s = torso_from_body(m, (z0, z1))
        try:
            r2, M = v2(s)
            if not (tw or bd):
                out["twist_geometric_lean_change"] = twisted_centreline_check(m, z0, z1, M)
                line = input_frame_centroids(M)
        except Exception as e:
            r2 = {"error": repr(e)}
        p, a, _ = baselines(s)
        out["cases"][dkey(tw, bd, axis)] = {"v2": r2, "pca": p, "asym": a}
        if ref is not None:
            out["cases"][dkey(tw, bd, axis)]["upper_end_lowered_to"] = ref[0]
            out["cases"][dkey(tw, bd, axis)]["v2_reference_same_ends"] = ref[1]
    return out


def body_split_summary(rows):
    """Split indices on the public bodies: undeformed lower/upper values, the
    change each deformation makes per segment, and the geometric check."""
    ok = [r for r in rows if "error" not in r["cases"]["0,0"]["v2"]]
    out = {"split_level": {"mean": float(np.mean([r["cases"]["0,0"]["v2"]["split_level"] for r in ok])),
                           "range": (float(min(r["cases"]["0,0"]["v2"]["split_level"] for r in ok)),
                                     float(max(r["cases"]["0,0"]["v2"]["split_level"] for r in ok)))}}
    und = {}
    for part in ("lower", "upper"):
        v = np.array([[r["cases"]["0,0"]["v2"][part][k] for k in KEYS] for r in ok])
        und[part] = {"mean": dict(zip(KEYS, v.mean(axis=0))), "sd": dict(zip(KEYS, v.std(axis=0))),
                     "range": {k: (float(v[:, i].min()), float(v[:, i].max())) for i, k in enumerate(KEYS)}}
    whole_tilt = np.array([r["cases"]["0,0"]["v2"]["tilt"] for r in ok])
    und["sign_of_tilt"] = {
        "whole_positive": int((whole_tilt > 0).sum()), "whole_negative": int((whole_tilt < 0).sum()),
        "lower_positive": int(sum(r["cases"]["0,0"]["v2"]["lower"]["tilt"] > 0 for r in ok)),
        "upper_negative": int(sum(r["cases"]["0,0"]["v2"]["upper"]["tilt"] < 0 for r in ok)), "n": len(ok)}
    out["undeformed"] = und
    ch = {}
    for tw, bd, axis in DEFS[1:]:
        key = dkey(tw, bd, axis)
        ch[key] = {}
        for part in ("lower", "upper"):
            ks = KEYS + ("twist_vertical",)
            dl = np.array([[r["cases"][key]["v2"][part][k] - r["cases"]["0,0"]["v2"][part][k] for k in ks]
                           for r in ok if "error" not in r["cases"][key]["v2"]])
            ch[key][part] = {"mean_change": dict(zip(ks, dl.mean(axis=0))),
                             "sd_change": dict(zip(ks, dl.std(axis=0)))}
    out["change"] = ch
    geo = [r["twist_geometric_lean_change"] for r in ok if "twist_geometric_lean_change" in r]
    idx = [{"whole": r["cases"]["20,0"]["v2"]["bend"] - r["cases"]["0,0"]["v2"]["bend"],
            "lower": r["cases"]["20,0"]["v2"]["lower"]["bend"] - r["cases"]["0,0"]["v2"]["lower"]["bend"],
            "upper": r["cases"]["20,0"]["v2"]["upper"]["bend"] - r["cases"]["0,0"]["v2"]["upper"]["bend"]}
           for r in ok if "twist_geometric_lean_change" in r]
    out["twist_20_geometric_check"] = {
        p: {"centre_line_lean_change_mean": float(np.mean([g[p] for g in geo])),
            "index_bend_change_mean": float(np.mean([i[p] for i in idx])),
            "mean_abs_difference": float(np.mean([abs(g[p] - i[p]) for g, i in zip(geo, idx)]))}
        for p in ("whole", "lower", "upper")}
    return out


def bodies():
    targets = [t for t in MACRO if "averagemuscle-averageweight" not in t]
    targets = [None] + targets
    with Pool(WORKERS) as pool:
        rows = pool.map(_body_case, targets)
    # change from each body's own undeformed values
    summ = {}
    for est in ("v2", "pca"):
        d = {}
        for tw, bd, axis in DEFS[1:]:
            key = dkey(tw, bd, axis)
            dl = []
            for r in rows:
                b, x = r["cases"]["0,0"][est], r["cases"][key][est]
                if est == "v2" and "v2_reference_same_ends" in r["cases"][key]:
                    b = r["cases"][key]["v2_reference_same_ends"]
                if "error" in b or "error" in x:
                    continue
                ks = KEYS + (("twist_vertical",) if est == "v2" else ())
                dl.append([x[k] - b[k] for k in ks])
            ks = KEYS + (("twist_vertical",) if est == "v2" else ())
            dl = np.array(dl)
            d[key] = {"mean_change": dict(zip(ks, dl.mean(axis=0))),
                      "sd_change": dict(zip(ks, dl.std(axis=0))), "n": len(dl)}
        base = np.array([[r["cases"]["0,0"][est][k] for k in KEYS] for r in rows
                         if "error" not in r["cases"]["0,0"][est]])
        d["undeformed"] = {"mean": dict(zip(KEYS, base.mean(axis=0))), "sd": dict(zip(KEYS, base.std(axis=0))),
                           "range": {k: (float(base[:, i].min()), float(base[:, i].max())) for i, k in enumerate(KEYS)}}
        summ[est] = d
    summ["v2_split"] = body_split_summary(rows)
    summ["asym_rms"] = {key: float(np.mean([r["cases"][key]["asym"]["rms"] for r in rows]))
                        for key in [dkey(*d) for d in DEFS]}
    for r in rows:
        print("body", r["target"], {k: {kk: round(vv, 1) for kk, vv in v["v2"].items() if kk in KEYS} for k, v in r["cases"].items()},
              flush=True)
    save("bodies.json", {"rows": rows, "summary": summ})
    return rows, summ


# ---------------------------------------------------------------- speed
def speed():
    spec = TorsoSpec(twist_deg=30, bend_deg=30, tilt_deg=10)
    mesh = make_torso(spec)
    M = build_model(mesh, v2_config(h=30, c=60, n_fine=120))
    uvs = [s.uv for s in M.sections[2:-2:3]]
    rows = []
    for c in (16, 32, 64, 128):
        for mode in ("control", "curvature", "uniform", "optimal", "adaptive"):
            ts, es = [], []
            for uv in uvs:
                t0 = time.perf_counter()
                D, sp = dominant_points(uv, c, 3, mode)
                ts.append(time.perf_counter() - t0)
                es.append(curve_distance(uv, sp.sample(max(8 * c, 512))))
            rows.append({"c": c, "mode": mode, "ms_per_section": 1e3 * float(np.median(ts)),
                         "rms_error_mm": float(np.mean(es))})
            print("speed", rows[-1], flush=True)
    full = {}
    for name, cfg in (("V1 thesis rebuild", SSMConfig(h=180, c=180, n_fine=200)),
                      ("V2", v2_config(h=180, c=180, n_fine=200))):
        t0 = time.perf_counter()
        Mf = build_model(mesh, cfg)
        full[name] = {"total_s": time.perf_counter() - t0, "stages_s": Mf.timings}
        print("full", name, full[name], flush=True)
    save("speed.json", {"dominant": rows, "full_model_180x180": full})
    return rows, full


if __name__ == "__main__":
    parts = sys.argv[1:] or ["frustums", "torso", "invariance", "bodies", "speed"]
    for p in parts:
        t0 = time.time()
        globals()[p]()
        print(f"== {p} done in {time.time() - t0:.0f} s", flush=True)
