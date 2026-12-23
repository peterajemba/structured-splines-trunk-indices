"""Control for B12: does the surface rebuild itself add repeat scatter?

Runs the clean meshes of MOVE4D and SS20 through the same rebuild as the raw
Vitus scans (ssm/rawscan.py, with points spread over each triangle to 2 mm, about
the Vitus point spacing: 4 mm voxels, closing, slice fill, smoothing,
marching tetrahedra), then the same two-curve repeatability as
run_ieee_repeat.py. If the rebuilt MOVE4D and SS20 repeat about as well as
read directly, the extra scatter of Vitus comes from the scans, not the rebuild.

Writes results/v2/rebuild_control_scans.csv (per scan, private, gitignored)
and results/v2/rebuild_control.json (summary numbers only).

Usage: python -I experiments/check_rebuild_control.py DATA_DIR [--people N] [--poisson] [DEVICE ...]
(--people N: only the first N people of each device, by ID; the rebuilt
meshes take about 2 minutes a scan)
"""

from __future__ import annotations

import csv
import os
import sys
import time
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import run_ieee_repeat as rr  # noqa: E402
from common import RESULTS, save_json  # noqa: E402

import ssm.scans as scans  # noqa: E402


def main():
    args = sys.argv[1:]
    n_people = None
    if "--people" in args:
        i = args.index("--people")
        n_people = int(args[i + 1])
        del args[i:i + 2]
    poisson = "--poisson" in args  # the Poisson fit (B13) instead of the voxel rebuild (B12)
    args = [a for a in args if a != "--poisson"]
    data_dir = args[0]
    devices = set(args[1:]) or {"MOVE4D", "SS20"}
    scans.RAW.update(devices)  # read these through the rebuild too (inherited by the workers)
    if poisson:
        scans.METHOD = "poisson"
    else:
        scans.DENSIFY.update(devices)  # their meshes are sparser than Vitus: points spread to 2 mm
    tag = "rebuild_control_poisson" if poisson else "rebuild_control"
    todo = rr.jobs(data_dir, devices)
    if n_people:
        keep = {(d, s) for d in devices for s in sorted({j[1] for j in todo if j[0] == d})[:n_people]}
        todo = [j for j in todo if (j[0], j[1]) in keep]
    todo.sort(key=lambda j: -os.path.getsize(j[3]))
    rows, t0 = [], time.time()
    with Pool(rr.WORKERS, maxtasksperchild=20) as pool:
        for i, r in enumerate(pool.imap_unordered(rr.one_scan, todo, chunksize=1)):
            rows.append(r)
            if (i + 1) % 50 == 0:
                print(f"{i + 1}/{len(todo)} scans, {time.time() - t0:.0f}s", flush=True)
    rows.sort(key=lambda r: (r["device"], r["subject"], r["repeat"]))
    with open(os.path.join(RESULTS, tag + "_scans.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rr.FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
    rebuilt = rr.summarise(rows)
    done = {(r["device"], r["subject"]) for r in rows}
    direct = rr.summarise([r for r in rr.read_rows(os.path.join(RESULTS, "ieee_scans_v2.csv"))
                           if (r["device"], r["subject"]) in done])
    out = {"note": "same scans read directly (direct) and through the surface rebuild for raw scans (rebuilt): "
                    + ("Poisson fit (B13)" if poisson else "voxel rebuild (B12)"),
           "direct": direct["devices"], "rebuilt": rebuilt["devices"]}
    save_json(tag + ".json", out)
    for dev in sorted(devices):
        for name, d in (("direct", direct["devices"][dev]), ("rebuilt", rebuilt["devices"][dev])):
            c = d["curves"]
            worst = {q: max(c[q + "_pos"]["rc"], c[q + "_neg"]["rc"]) for q in ("twist", "bend", "tilt", "lower_tilt")}
            med = {q: d["signed"][q]["median_abs_diff"] for q in ("twist", "bend", "lower_tilt")}
            print(dev, name, "misread pairs", d["pairs_with_misread"],
                  "curves RC", {k: round(v, 1) for k, v in worst.items()},
                  "median |diff|", {k: round(v, 2) for k, v in med.items()})
    print("done", f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
