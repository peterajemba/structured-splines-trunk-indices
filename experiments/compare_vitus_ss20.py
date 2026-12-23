"""Vitus against SS20 on the same people (V2-B12).

Both scanners measured the same 61 volunteers on the same day (IEEE IC 3DBP,
part 1), each twice. For every angle this gives:

- each device's own repeatability (RC, as in run_ieee_repeat.py);
- agreement between the devices, single scan against single scan
  (Vitus R1 against SS20 R1S1): bias, SD of the differences, 95% limits of
  agreement (bias +/- 1.96 SD) and Pearson r over people;
- the SD that repeat scatter alone would give between the devices,
  sqrt(SDw_Vitus^2 + SDw_SS20^2); SD beyond that is a lasting per-person
  difference between the devices (their poses, or how each sees the body).

Reads results/v2/ieee_scans_v2.csv (per-scan rows, private, not in git) and
writes results/v2/vitus_ss20.json (summary numbers only).

Usage: python -I experiments/compare_vitus_ss20.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import RESULTS, save_json  # noqa: E402  (sets sys.path)

import numpy as np  # noqa: E402
from run_ieee_repeat import CURVE_KEYS, DUPLICATE_PAIRS, KEYS, misread, read_rows  # noqa: E402

DEV = {"Vitus": ("R1", "R2"), "SS20": ("R1S1", "R2S1")}
SHOW = ["twist", "bend", "lower_bend", "upper_bend", "lower_tilt", "upper_tilt",
        "twist_pos", "twist_neg", "bend_pos", "bend_neg", "lower_bend_pos", "lower_bend_neg",
        "upper_bend_pos", "upper_bend_neg"]


def sd_within(a, b):
    d = np.asarray(b, float) - np.asarray(a, float)
    d = d[np.isfinite(d)]
    return float(np.sqrt(np.mean(d ** 2) / 2)) if len(d) > 1 else np.nan


def main():
    rows = read_rows(os.path.join(RESULTS, "ieee_scans_v2.csv"))
    by = {}
    for r in rows:
        if r["device"] in DEV:
            by.setdefault(r["subject"], {}).setdefault(r["device"], {})[r["repeat"]] = r
    people = []
    for subj, d in sorted(by.items()):
        if all(dev in d and all(k in d[dev] for k in DEV[dev]) for dev in DEV):
            scans = [d[dev][k] for dev in DEV for k in DEV[dev]]
            if not any(s["error"] for s in scans):
                people.append((subj, d))
    clean = [(s, d) for s, d in people
             if not any(misread(d[dev][k]) for dev in DEV for k in DEV[dev])]
    out = {"people_both_devices": len(people), "people_without_misreads": len(clean),
           "misread_scans": {dev: sum(misread(d[dev][k]) for _, d in people for k in DEV[dev])
                             for dev in DEV},
           "levels_mm": {}, "angles": {}}
    # people whose scans misread on one device: does the other misread too?
    # (printed with IDs, saved as counts: subject IDs stay out of the repository)
    bad = {dev: {s for s, d in people if any(misread(d[dev][k]) for k in DEV[dev])} for dev in DEV}
    out["misread_people"] = {dev: len(v) for dev, v in bad.items()}
    out["misread_on_both"] = len(bad["Vitus"] & bad["SS20"])
    for lvl in ("z0", "z1"):
        v = np.array([d["Vitus"]["R1"][lvl] for _, d in clean], float)
        s = np.array([d["SS20"]["R1S1"][lvl] for _, d in clean], float)
        out["levels_mm"][lvl] = {"mean_vitus_minus_ss20": float(np.mean(v - s)), "sd": float(np.std(v - s, ddof=1))}
    for k in [k for k in SHOW if k in KEYS + CURVE_KEYS]:
        res = {}
        sdw = {}
        for dev, (a, b) in DEV.items():
            pairs = [(d[dev][a][k], d[dev][b][k]) for s, d in clean if (dev, s) not in DUPLICATE_PAIRS]
            sdw[dev] = sd_within([p[0] for p in pairs], [p[1] for p in pairs])
            res[dev] = {"rc": 2.77 * sdw[dev], "mean": float(np.nanmean([x for p in pairs for x in p]))}
        v = np.array([d["Vitus"]["R1"][k] for _, d in clean], float)
        s = np.array([d["SS20"]["R1S1"][k] for _, d in clean], float)
        ok = np.isfinite(v) & np.isfinite(s)
        dd = v[ok] - s[ok]
        vm = np.array([np.mean([d["Vitus"][r][k] for r in DEV["Vitus"]]) for _, d in clean], float)[ok]
        sm = np.array([np.mean([d["SS20"][r][k] for r in DEV["SS20"]]) for _, d in clean], float)[ok]
        sd_d = float(np.std(dd, ddof=1))
        expect = float(np.hypot(sdw["Vitus"], sdw["SS20"]))
        res["between"] = {
            "n": int(ok.sum()), "bias": float(np.mean(dd)), "sd": sd_d,
            "loa": [float(np.mean(dd) - 1.96 * sd_d), float(np.mean(dd) + 1.96 * sd_d)],
            "r_single": float(np.corrcoef(v[ok], s[ok])[0, 1]),
            "r_mean_of_repeats": float(np.corrcoef(vm, sm)[0, 1]),
            "sd_from_repeat_scatter": expect,
            "sd_lasting_per_person": float(np.sqrt(max(sd_d ** 2 - expect ** 2, 0.0))),
        }
        out["angles"][k] = res
    save_json("vitus_ss20.json", out)
    print(f"{len(clean)} people (of {len(people)}); misread scans {out['misread_scans']}")
    print(f"levels Vitus-SS20: {out['levels_mm']}")
    print(f"misread people: { {k: sorted(v) for k, v in bad.items()} }; on both: {sorted(bad['Vitus'] & bad['SS20'])}")
    print(f"{'angle':16s} {'RC V':>6s} {'RC S':>6s} {'bias':>6s} {'sd':>6s} {'exp':>6s} {'r':>5s} {'r2':>5s}")
    for k, r in out["angles"].items():
        b = r["between"]
        print(f"{k:16s} {r['Vitus']['rc']:6.1f} {r['SS20']['rc']:6.1f} {b['bias']:6.1f} {b['sd']:6.1f} "
              f"{b['sd_from_repeat_scatter']:6.1f} {b['r_single']:5.2f} {b['r_mean_of_repeats']:5.2f}")


if __name__ == "__main__":
    main()
