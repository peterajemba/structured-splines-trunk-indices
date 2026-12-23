"""Robustness and repeatability of the V2 angles (step 2 of the December 2026 plan).

Subjects: three synthetic two-part torsos and five public MakeHuman bodies
(CC0). For each subject the angles of the clean mesh are the reference, and
each condition below is run against it:

  noise    point clouds sampled from the surface (without the flat end caps
           of the synthetic torsos, which no scanner sees), Gaussian noise sd 0, 1, 2,
           3, 5 mm, five draws each (sd 0 shows the effect of sampling alone)
  holes    point clouds (noise 1 mm) with surface patches removed: three
           small holes (radius 25 mm) filled by SMLS, two large holes (radius
           50 mm) filled by SMLS and left unfilled; five draws each
  ends     the end levels moved, as a stand-in for arm position (raised arms
           lift the armpit level where the upper end is set) and for where
           the operator sets the lower end: top +-15, +-30 mm, bottom +-15 mm.
           The bodies are not rigged, so the arms themselves do not move.
  pose     rigid repositioning in the scanner: turn about the vertical up to
           15 deg, lean up to 3 deg, shift up to 100 mm (five draws)
  sway     small real changes of posture: vertical twist +-2 deg, bend
           +-1 deg (a true change of shape, so the angles should follow it)
  repeat   a simulated repeat scan: random pose, sway (twist sd 1.5 deg, bend
           sd 1 deg), top-end level sd 10 mm and a point cloud with 1 mm
           noise; eight draws. Its within-subject SD gives the repeatability
           coefficient RC = 2.77 x SD (95% of repeat differences below RC).

Usage:  python experiments/run_robustness_v2.py
Writes results/v2/robustness_v2.json.
"""
import os
import sys
from functools import lru_cache
from multiprocessing import Pool

from common import ROOT  # noqa: F401  (sets sys.path)

import numpy as np
from matplotlib.path import Path as MPath

from ssm import build_model, v2_config
from ssm.bodies import _loops_at, body_mesh, deform_body, torso_from_body, torso_range
from ssm.geometry import PointCloud
from ssm.synthetic import TorsoSpec, make_torso

from run_v2 import H, C, save, sample_mesh

WORKERS = 3
TORSOS = [dict(), dict(twist_deg=30, bend_deg=20), dict(twist_deg=30, bend_deg=20, tilt_deg=10)]
BODIES = [None, "universal-female-young-minmuscle-minweight", "universal-female-young-averagemuscle-maxweight",
          "universal-male-young-maxmuscle-averageweight", "universal-male-young-minmuscle-maxweight"]
SUBJECTS = [("torso", i) for i in range(len(TORSOS))] + [("body", i) for i in range(len(BODIES))]
NAMES = [f"{p}{k}" for p in ("", "lower_", "upper_") for k in ("twist", "bend", "tilt", "twist_vertical")]


def flat(a):
    out = {}
    for p, d in (("", a), ("lower_", a.get("lower", {})), ("upper_", a.get("upper", {}))):
        for k in ("twist", "bend", "tilt", "twist_vertical"):
            out[p + k] = float(d.get(k, np.nan))
    return out


def angles(surface, **kw):
    cfg = dict(h=H, c=C, n_fine=120)
    cfg.update(kw)
    M = build_model(surface, v2_config(**cfg))
    return flat(M.angles)


def rot(yaw, roll, pitch):
    a, b, c = np.radians([yaw, roll, pitch])
    Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    Rx = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    Ry = np.array([[np.cos(c), 0, np.sin(c)], [0, 1, 0], [-np.sin(c), 0, np.cos(c)]])
    return Rz @ Rx @ Ry


# ------------------------------------------------------------ subjects
@lru_cache(maxsize=None)
def body(i):
    m = body_mesh(BODIES[i])
    z0, z1 = torso_range(m)
    return m, z0, z1


@lru_cache(maxsize=None)
def trunk_polygons(i, margin=40.0, step=5.0, pad=8.0):
    """The trunk loop at each height (5 mm steps), for cropping point clouds
    of a whole body to its trunk: arms, hands and legs at the same height are
    separate loops and are left out."""
    m, z0, z1 = body(i)
    zs = np.arange(z0 - margin, z1 + margin + step, step)
    polys = []
    for z in zs:
        lo = [L for L in _loops_at(m, z) if L[0] > 500.0]
        if not lo:
            polys.append(None)
            continue
        L = min(lo, key=lambda L: np.linalg.norm(L[1]))
        polys.append(MPath(L[2]))
    return zs, polys, pad


def crop_to_trunk(i, P):
    zs, polys, pad = trunk_polygons(i)
    k = np.rint((P[:, 2] - zs[0]) / (zs[1] - zs[0])).astype(int)
    keep = np.zeros(len(P), bool)
    for j in np.unique(k):
        if j < 0 or j >= len(zs) or polys[j] is None:
            continue
        m = k == j
        keep[m] = polys[j].contains_points(P[m, :2], radius=2 * pad) | polys[j].contains_points(P[m, :2], radius=-2 * pad)
    return P[keep]


def subject_mesh(kind, i, twist=0.0, bend=0.0, dz_top=0.0, dz_bottom=0.0):
    """Clean trunk surface of a subject, optionally with a small real change
    of posture and moved end levels."""
    if kind == "torso":
        kw = dict(TORSOS[i])
        kw["twist_deg"] = kw.get("twist_deg", 0.0) + twist
        kw["bend_deg"] = kw.get("bend_deg", 0.0) + bend
        mesh = make_torso(TorsoSpec(**kw))
        if dz_top or dz_bottom:
            (p0, n0), (p1, n1) = mesh.ends
            mesh.ends = [(p0 + dz_bottom * n0, n0), (p1 - dz_top * n1, n1)]
        return mesh
    m, z0, z1 = body(i)
    z0, z1 = z0 + dz_bottom, z1 + dz_top
    if twist or bend:
        return deform_body(m, z0, z1, twist, bend)
    return torso_from_body(m, (z0, z1))


def cloud(kind, i, surface, noise, rng, holes=None):
    rng = np.random.default_rng(rng)
    if kind == "torso":
        P = sample_mesh(surface, n=60000, noise=0.0, rng=rng).P
        # the synthetic torso is closed by flat end caps; a scanner sees no
        # caps (the neck, arms and legs are open), so their points are dropped
        for p0, n0 in surface.ends:
            P = P[(P - p0) @ n0 > 0.5]
    else:
        P = crop_to_trunk(i, sample_mesh(surface, n=240000, noise=0.0, rng=rng, drop_caps=False).P)
    if holes:
        n_h, r = holes
        z = P[:, 2]
        zlo, zhi = np.quantile(z, [0.1, 0.9])
        cand = np.flatnonzero((z > zlo) & (z < zhi))
        for c in P[rng.choice(cand, n_h, replace=False)]:
            P = P[np.linalg.norm(P - c, axis=1) > r]
    if noise:
        P = P + rng.normal(0, noise, P.shape)
    return PointCloud(P, ends=surface.ends)


# ------------------------------------------------------------ conditions
def conditions():
    out = [("reference", "mesh", {})]
    for sd in (0, 1, 2, 3, 5):
        for d in range(5):
            out.append(("noise", f"sd {sd} mm", dict(noise=sd, seed=d)))
    for name, holes, fill in (("3 small, filled", (3, 25.0), "smls"), ("2 large, filled", (2, 50.0), "smls"),
                              ("2 large, not filled", (2, 50.0), None)):
        for d in range(5):
            out.append(("holes", name, dict(noise=1.0, seed=100 + d, holes=holes, fill=fill)))
    for dz in (-30, -15, 15, 30):
        out.append(("ends", f"top {dz:+d} mm", dict(dz_top=dz)))
    for dz in (-15, 15):
        out.append(("ends", f"bottom {dz:+d} mm", dict(dz_bottom=dz)))
    for d in range(5):
        out.append(("pose", "rigid", dict(pose_seed=200 + d)))
    for tw, bd in ((2, 0), (-2, 0), (0, 1), (0, -1)):
        out.append(("sway", f"twist {tw:+d}, bend {bd:+d}", dict(twist=tw, bend=bd)))
    for d in range(8):
        out.append(("repeat", "simulated repeat scan", dict(repeat_seed=300 + d)))
    return out


def run_case(args):
    (kind, i), (group, name, p) = args
    p = dict(p)
    try:
        if "repeat_seed" in p:
            g = np.random.default_rng(p["repeat_seed"] + 1000 * i + (0 if kind == "torso" else 50000))
            tw, bd, dz = g.normal(0, 1.5), g.normal(0, 1.0), g.normal(0, 10.0)
            if kind == "torso":  # the synthetic surface ends at its end planes: move inward only
                dz = -abs(dz)
            s0 = subject_mesh(kind, i, twist=tw, bend=bd, dz_top=dz)
            pc = cloud(kind, i, s0, 1.0, int(g.integers(1 << 30)))
            pc = pc.transformed(R=rot(g.uniform(-15, 15), g.uniform(-3, 3), g.uniform(-3, 3)),
                                t=g.uniform(-100, 100, 3))
            truth = dict(twist=tw, bend=bd, dz_top=dz)
            return {"kind": kind, "i": i, "group": group, "name": name, "params": truth, "seed": p["repeat_seed"],
                    "angles": angles(pc)}
        if kind == "torso" and (p.get("dz_top", 0) > 0 or p.get("dz_bottom", 0) < 0):
            return {"kind": kind, "i": i, "group": group, "name": name, "params": p, "skipped": True}
        s = subject_mesh(kind, i, twist=p.get("twist", 0.0), bend=p.get("bend", 0.0),
                         dz_top=p.get("dz_top", 0.0), dz_bottom=p.get("dz_bottom", 0.0))
        kw = {}
        if "pose_seed" in p:
            g = np.random.default_rng(p["pose_seed"] + 1000 * i)
            s = s.transformed(R=rot(g.uniform(-15, 15), g.uniform(-3, 3), g.uniform(-3, 3)),
                              t=g.uniform(-100, 100, 3))
        if "noise" in p:
            s = cloud(kind, i, s, p["noise"], p["seed"] + 1000 * i, holes=p.get("holes"))
            if p.get("holes"):
                kw["hole_fill"] = p["fill"]
        return {"kind": kind, "i": i, "group": group, "name": name, "params": p, "angles": angles(s, **kw)}
    except Exception as e:  # report, don't hide
        return {"kind": kind, "i": i, "group": group, "name": name, "params": p, "error": repr(e)}


# ------------------------------------------------------------ summary
def summarize(rows):
    ref = {(r["kind"], r["i"]): r["angles"] for r in rows if r["group"] == "reference" and "angles" in r}
    summ = {}
    keys = []
    for r in rows:
        if r["group"] != "reference" and (r["group"], r["name"]) not in keys:
            keys.append((r["group"], r["name"]))
    for group, name in keys:
        rs = [r for r in rows if r["group"] == group and r["name"] == name]
        fails = sum("error" in r for r in rs)
        rs = [r for r in rs if not r.get("skipped")]
        per = {}
        for subj in ref:
            v = [r["angles"] for r in rs if (r["kind"], r["i"]) == subj and "angles" in r]
            if v:
                per[subj] = v
        d = {"n_runs": len(rs), "failures": fails, "by_angle": {}}
        for k in NAMES:
            bias, var, mx = [], [], []
            for subj, v in per.items():
                x = np.array([a[k] for a in v], float) - ref[subj][k]
                x = x[np.isfinite(x)]
                if not len(x):
                    continue
                bias.append(abs(x.mean()))
                mx.append(np.abs(x).max())
                if len(x) > 1:
                    var.append(x.var(ddof=1))
            sd = float(np.sqrt(np.mean(var))) if var else float("nan")
            d["by_angle"][k] = {"mean_abs_bias": float(np.mean(bias)) if bias else float("nan"),
                                "within_sd": sd, "rc": 2.77 * sd if var else float("nan"),
                                "max_abs_change": float(np.max(mx)) if mx else float("nan")}
        for kind in ("torso", "body"):
            vs = {k: [] for k in NAMES}
            for subj, v in per.items():
                if subj[0] != kind:
                    continue
                for k in NAMES:
                    x = np.array([a[k] for a in v], float) - ref[subj][k]
                    if len(x) > 1:
                        vs[k].append(np.nanvar(x, ddof=1))
            d[f"within_sd_{kind}"] = {k: float(np.sqrt(np.mean(vs[k]))) if vs[k] else float("nan") for k in NAMES}
        if group == "repeat":
            # the simulated repeat scans include a known real change of
            # posture (sway); what is left after taking it off is the error
            # of the method itself. Twist sway is about the vertical, so it
            # is compared with both twists; bend sway with bend.
            res = {}
            for k, t in (("twist", "twist"), ("twist_vertical", "twist"), ("bend", "bend")):
                for kind in ("torso", "body"):
                    var = []
                    for subj, v in per.items():
                        if subj[0] != kind:
                            continue
                        rr = [r for r in rs if (r["kind"], r["i"]) == subj and "angles" in r]
                        x = np.array([r["angles"][k] - ref[subj][k] - r["params"][t] for r in rr], float)
                        x = x[np.isfinite(x)]
                        if len(x) > 1:
                            var.append(x.var(ddof=1))
                    sd = float(np.sqrt(np.mean(var))) if var else float("nan")
                    res[f"{k}_{kind}"] = {"within_sd": sd, "rc": 2.77 * sd}
            d["method_error_after_sway"] = res
        summ[f"{group}: {name}"] = d
    return summ


def main():
    import json
    tasks = [(subj, cond) for subj in SUBJECTS for cond in conditions()]
    print(len(tasks), "runs", flush=True)
    # rows are also appended to a log as they finish, so a stopped run resumes
    logp = os.path.join(ROOT, "results", "v2", "robustness_v2_rows.jsonl")
    rows, done = [], set()
    if os.path.exists(logp):
        for line in open(logp):
            r = json.loads(line)
            rows.append(r)
            done.add((r["kind"], r["i"], r["group"], r["name"], json.dumps(r["params"] if r["group"] != "repeat" else r["name"] + str(r.get("seed")), sort_keys=True)))
    def key(t):
        (kind, i), (group, name, p) = t
        return (kind, i, group, name, json.dumps(p if group != "repeat" else name + str(p["repeat_seed"]), sort_keys=True))
    todo = [t for t in tasks if key(t) not in done]
    print(len(todo), "to run", flush=True)
    with Pool(WORKERS) as pool, open(logp, "a") as log:
        for n, r in enumerate(pool.imap_unordered(run_case, todo, chunksize=1)):
            rows.append(r)
            log.write(json.dumps(r) + "\n")
            log.flush()
            if n % 25 == 0:
                print(n, r["kind"], r["i"], r["group"], r["name"], "error" in r, flush=True)
    rows.sort(key=lambda r: (r["kind"], r["i"]))
    summ = summarize(rows)
    save("robustness_v2.json", {"subjects": {"torsos": TORSOS, "bodies": [b or "base" for b in BODIES]},
                                "rows": rows, "summary": summ})
    for k, v in summ.items():
        print(k, "fail", v["failures"], {a: round(v["by_angle"][a]["rc"], 1) for a in ("twist", "bend", "tilt",
                                                                                     "lower_bend", "upper_bend")})


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "summary":
        import json
        d = json.load(open(os.path.join(ROOT, "results", "v2", "robustness_v2.json")))
        print(json.dumps(summarize(d["rows"]), indent=1)[:4000])
    else:
        main()
