"""Repeatability of the V2 indices on real repeat body scans (Dec 2026).

Data: IEEE IC 3DBP (IEEE DataPort, DOI 10.21227/2akb-0v63, CC BY-NC-SA 4.0,
non-commercial research only; kept private, not redistributed). Each person
was scanned twice (or more) on each of 8 devices: 4 phone apps and 4 body
scanners. Here each scan's trunk is cut out (above the crotch, below the
armpits, as for the public MakeHuman bodies, but 40 mm below the armpit level
because on real scans an arm often nearly touches the trunk), the V2 model is built, and the
two repeats of each person on each device are compared.

Repeatability coefficient RC = 2.77 x within-person SD, SD_w = sqrt(mean(d^2)/2)
over the repeat pairs. RC is given for the signed angles and for their sizes
(|angle|): on real bodies the side and front-back profiles of the trunk often
have two curves of similar size, and the signed range then takes either sign.

Usage: python -I experiments/run_ieee_repeat.py DATA_DIR [device ...] [--add] [--poisson]
       (--add keeps the rows of the other devices already in the CSV)
       python -I experiments/run_ieee_repeat.py --summary   (summary only, from the rows)
DATA_DIR holds one folder per device (Station_Processor_Date). Per-scan rows
go to results/v2/ieee_scans_v2.csv; the summary to results/v2/ieee_repeat_v2.json.
"""
import csv
import os
import sys
import time
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import RESULTS, save_json  # noqa: E402  (sets sys.path)

import numpy as np  # noqa: E402

from ssm import build_model, v2_config  # noqa: E402
from ssm.bodies import torso_from_body, torso_range  # noqa: E402
import ssm.scans as scans  # noqa: E402
from ssm.scans import KIND, device_of, load_scan, scan_index  # noqa: E402

H = C = 60
ANGLES = ("twist", "bend", "tilt")
KEYS = [p + k for p in ("", "lower_", "upper_") for k in ANGLES] + ["twist_vertical"]
# two curves (SPEC B11): each angle's largest rise (_pos) and largest fall
# (_neg) going up the trunk, both sizes >= 0
CURVE_KEYS = [p + k + c for p in ("", "lower_", "upper_") for k in ANGLES for c in ("_pos", "_neg")]
PAIR = {"SS20": ("R1S1", "R2S1")}  # SS20 repeats are R1/R2, each with sub-scans S1-S3
SIMULATED_RC = {"twist": 4.8, "bend": 5.2, "lower_bend": 2.1}  # B9, pooled simulated repeat scans
SIMULATED_RC_BODY = {"twist": 5.3, "bend": 6.1, "lower_bend": 2.5}
WORKERS = 3
MISREAD_DEG = 45.0
# repeat pairs whose two files are byte-identical in the download (md5 checked
# on 13 Dec 2026): the same scan filed twice, so not a repeat; left out of RC
DUPLICATE_PAIRS = {("SS20", "IEEEP1_05")}
TOP_MARGIN = 40.0  # mm below the level where both arms are still separate


def flat(a):
    out = {}
    for p, d in (("", a), ("lower_", a.get("lower", {})), ("upper_", a.get("upper", {}))):
        for k in ("twist", "bend", "tilt", "twist_vertical") + tuple(a + c for a in ANGLES for c in ("_pos", "_neg")):
            if p + k in KEYS + CURVE_KEYS:
                out[p + k] = float(d.get(k, np.nan))
    return out


def one_scan(job):
    device, subject, rep, path = job
    t0 = time.perf_counter()
    row = {"device": device, "subject": subject, "repeat": rep, "file": os.path.basename(path)}
    try:
        m = load_scan(path, device)
        row["height_mm"] = float(m.V[:, 2].max())
        row["n_vertices"] = len(m.V)
        z0, z1 = torso_range(m, top_margin=TOP_MARGIN)
        row["z0"], row["z1"] = z0, z1
        M = build_model(torso_from_body(m, (z0, z1)), v2_config(h=H, c=C, n_fine=120))
        row.update(flat(M.angles))
        row["broken_sections"] = int(M.angles.get("broken_sections_left_out", 0))
        row["error"] = ""
    except Exception as e:  # recorded, not hidden
        row["error"] = repr(e)[:200]
    row["seconds"] = round(time.perf_counter() - t0, 2)
    return row


def jobs(data_dir, devices):
    out = []
    for d in sorted(os.listdir(data_dir)):
        dev = device_of(d)
        if devices and dev not in devices:
            continue
        r1, r2 = PAIR.get(dev, ("R1", "R2"))
        for subj, reps in scan_index(os.path.join(data_dir, d)).items():
            if r1 in reps and r2 in reps:
                out += [(dev, subj, r1, reps[r1]), (dev, subj, r2, reps[r2])]
    return out


def rc(d):
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    if len(d) < 2:
        return None
    sdw = float(np.sqrt(np.mean(d ** 2) / 2))
    return {"n_pairs": len(d), "sd_within": sdw, "rc": 2.77 * sdw,
            "median_abs_diff": float(np.median(np.abs(d))), "max_abs_diff": float(np.max(np.abs(d)))}


def summarise(rows):
    by = {}
    for r in rows:
        by.setdefault(r["device"], {}).setdefault(r["subject"], {})[r["repeat"]] = r
    out = {}
    for dev, subs in sorted(by.items()):
        r1, r2 = PAIR.get(dev, ("R1", "R2"))
        pairs = [(s[r1], s[r2]) for s in subs.values() if r1 in s and r2 in s]
        dup = [(a, b) for a, b in pairs if (dev, a["subject"]) in DUPLICATE_PAIRS]
        pairs = [p for p in pairs if (dev, p[0]["subject"]) not in DUPLICATE_PAIRS]
        good = [(a, b) for a, b in pairs if not a["error"] and not b["error"]]
        mis = [p for p in good if misread(p[0]) or misread(p[1])]
        res = {"kind": KIND.get(dev, ""), "subjects": len(pairs), "pairs_used": len(good),
               "duplicate_pairs_left_out": len(dup),
               "pairs_with_misread": len(mis), "signed_without_misreads": {},
               "scans_failed": sum(bool(x["error"]) for p in pairs for x in p),
               "scans_with_broken_sections": sum(int(x.get("broken_sections") or 0) > 0 for p in good for x in p),
               "signed": {}, "size": {}, "sign_flips": {}, "mean_size": {}}
        for k in KEYS:
            a = np.array([p[0][k] for p in good], float)
            b = np.array([p[1][k] for p in good], float)
            res["signed"][k] = rc(b - a)
            res["size"][k] = rc(np.abs(b) - np.abs(a))
            ok = [p for p in good if not (misread(p[0]) or misread(p[1]))]
            res["signed_without_misreads"][k] = rc([p[1][k] - p[0][k] for p in ok])
            big = (np.abs(a) > 2) & (np.abs(b) > 2)
            res["sign_flips"][k] = {"pairs_both_over_2deg": int(big.sum()),
                                    "flipped": int((np.sign(a[big]) != np.sign(b[big])).sum())}
            res["mean_size"][k] = float(np.mean(np.abs(np.r_[a, b]))) if len(a) else None
        res["curves"], res["curves_without_misreads"], res["mean_curve"] = {}, {}, {}
        for k in CURVE_KEYS:
            if not good or good[0][0].get(k) in ("", None):
                continue
            a = np.array([p[0][k] for p in good], float)
            b = np.array([p[1][k] for p in good], float)
            res["curves"][k] = rc(b - a)
            res["curves_without_misreads"][k] = rc([p[1][k] - p[0][k] for p in ok])
            res["mean_curve"][k] = float(np.nanmean(np.r_[a, b]))
        out[dev] = res
    pooled = {"signed": {}, "size": {}}
    for k in KEYS:
        for mode in ("signed", "size"):
            ds = []
            for r in rows_pairs(rows):
                a, b = r
                ds.append(b[k] - a[k] if mode == "signed" else abs(b[k]) - abs(a[k]))
            pooled[mode][k] = rc(ds)
    pooled["curves"] = {k: rc([b[k] - a[k] for a, b in rows_pairs(rows)])
                        for k in CURVE_KEYS if rows and rows[0].get(k) not in ("", None)}
    return {"devices": out, "pooled": pooled, "simulated_rc_pooled": SIMULATED_RC,
            "simulated_rc_body_group": SIMULATED_RC_BODY}


def misread(r, limit=MISREAD_DEG):
    """Whole-trunk twist or bend over `limit`: not a plausible standing
    posture of these adult volunteers, so a failure of the cut or the slicing."""
    return abs(r["twist"]) > limit or abs(r["bend"]) > limit


def rows_pairs(rows):
    by = {}
    for r in rows:
        by.setdefault((r["device"], r["subject"]), {})[r["repeat"]] = r
    for (dev, _), s in by.items():
        r1, r2 = PAIR.get(dev, ("R1", "R2"))
        if r1 in s and r2 in s and not s[r1]["error"] and not s[r2]["error"]:
            yield s[r1], s[r2]


FIELDS = ["device", "subject", "repeat", "file", "height_mm", "n_vertices", "z0", "z1"] + KEYS + CURVE_KEYS + \
         ["broken_sections", "error", "seconds"]


def read_rows(path):
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            for k in FIELDS:
                if k in KEYS + CURVE_KEYS + ["height_mm", "z0", "z1", "seconds"] and r.get(k) not in (None, ""):
                    r[k] = float(r[k])
            rows.append(r)
    return rows


def main():
    if sys.argv[1] == "--summary":  # summary again from the per-scan rows
        save_json("ieee_repeat_v2.json", summarise(read_rows(os.path.join(RESULTS, "ieee_scans_v2.csv"))))
        return
    args = sys.argv[1:]
    add = "--add" in args  # keep the rows of other devices already in the CSV
    if "--poisson" in args:  # raw scans through the Poisson fit (B13), not the voxel rebuild
        scans.METHOD = "poisson"
    args = [a for a in args if a not in ("--add", "--poisson")]
    data_dir = args[0]
    devices = set(args[1:])
    todo = jobs(data_dir, devices)
    # big files first so the pool finishes evenly
    todo.sort(key=lambda j: -os.path.getsize(j[3]))
    path = os.path.join(RESULTS, "ieee_scans_v2.csv")
    # rows are also written as they come, so a stopped run resumes where it was
    part = path + ".partial"
    rows = []
    if os.path.exists(part):
        rows = [r for r in read_rows(part) if r["device"] in {j[0] for j in todo}]
        seen = {(r["device"], r["subject"], r["repeat"]) for r in rows}
        todo = [j for j in todo if (j[0], j[1], j[2]) not in seen]
        print(f"resuming: {len(rows)} scans already read", flush=True)
    t0 = time.time()
    with open(part, "a", newline="") as fp, Pool(WORKERS, maxtasksperchild=20) as pool:
        wp = csv.DictWriter(fp, fieldnames=FIELDS, extrasaction="ignore")
        if fp.tell() == 0:
            wp.writeheader()
        for i, r in enumerate(pool.imap_unordered(one_scan, todo, chunksize=1)):
            rows.append(r)
            wp.writerow({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
            fp.flush()
            if (i + 1) % 25 == 0:
                print(f"{i + 1}/{len(todo)} scans, {time.time() - t0:.0f}s", flush=True)
    if add and os.path.exists(path):
        done = {r["device"] for r in rows}
        rows += [r for r in read_rows(path) if r["device"] not in done]
    rows.sort(key=lambda r: (r["device"], r["subject"], r["repeat"]))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
    save_json("ieee_repeat_v2.json", summarise(rows))
    os.remove(part)
    print("done", len(rows), f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
