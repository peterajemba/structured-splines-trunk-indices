"""Figures 1-5 of the paper, drawn from the results files in results/v2
and written to results/v2/paper_figures/ as PDF and PNG (300 dpi).

Fig. 5 needs results/v2/ieee_repeat_v2.json, which run_ieee_repeat.py
writes from the IEEE IC 3DBP scans (not included here). Only summary
statistics of those scans are drawn. Width: CMPB double column, 190 mm.
"""
import json
import os

from common import ROOT  # noqa: F401  (sets sys.path and the Agg backend)

import matplotlib.pyplot as plt
import numpy as np

from ssm.bodies import body_mesh
from ssm.frames import rmf
from ssm.indices_v2 import two_curves
from ssm.model import build_model, v2_config
from ssm.pose import apply_pelvis_frame
from ssm.synthetic import TorsoSpec, make_torso

V2DIR = os.path.join(ROOT, "results", "v2")
OUT = os.path.join(V2DIR, "paper_figures")
os.makedirs(OUT, exist_ok=True)

# reference categorical palette (dataviz skill), with markers as a second cue
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID = "#191919", "#5c5c5c", "#e6e6e6"
KEYS = ("twist", "bend", "tilt")
IN_A1, IN_A2 = 3.5, 7.16  # TBME
IN_B1, IN_B2 = 90 / 25.4, 190 / 25.4  # CMPB
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.5, "lines.linewidth": 1.5,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300,
})


def load(name):
    with open(os.path.join(V2DIR, name)) as f:
        return json.load(f)



def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)



def panel(ax, letter):
    ax.set_title(f"({letter})", loc="left", fontsize=8, color=INK)



def _equal3d(ax, V):
    r = np.ptp(V, axis=0).max() / 2
    c = (V.max(axis=0) + V.min(axis=0)) / 2
    ax.set_xlim(c[0] - r, c[0] + r)
    ax.set_ylim(c[1] - r, c[1] + r)
    ax.set_zlim(c[2] - r, c[2] + r)
    ax.set_box_aspect((1, 1, 1), zoom=1.35)
    ax.set_axis_off()



def _model(surface, h=60, c=60):
    return build_model(surface, v2_config(h=h, c=c, n_fine=120))


# ------------------------------------------------------------------ figures

def b_fig1_pipeline():
    """(a) body mesh in the pelvis frame with sections and centerline; (b)
    one section with its spline and dominant points; (c) the three profiles
    with the two bend curves marked."""
    m = body_mesh(None)
    from ssm.bodies import torso_from_body
    t = torso_from_body(m)
    s, _ = apply_pelvis_frame(t)
    M = _model(s, h=60, c=24)
    a = M.angles
    pr = a["profile"]
    P = np.array(pr["centroids"])
    fig = plt.figure(figsize=(IN_B2, 2.9))
    ax = fig.add_subplot(1, 3, 1, projection="3d")
    V = s.V
    ax.plot_trisurf(V[:, 0], V[:, 1], V[:, 2], triangles=s.F, color="#cce3fd", alpha=0.25,
                    edgecolor="none", linewidth=0, shade=False)
    for sec in M.sections[::5]:
        loop = sec.to_world(np.vstack([sec.uv, sec.uv[:1]]))
        ax.plot(loop[:, 0], loop[:, 1], loop[:, 2], color=BLUE, lw=0.7)
    ax.plot(P[:, 0], P[:, 1], P[:, 2], color=INK, lw=1.5)
    ax.view_init(elev=10, azim=-62)
    _equal3d(ax, V)
    ax.set_title("(a)", loc="left", fontsize=8)
    j = int(np.argmin(np.abs(np.array([sec.centroid[2] for sec in M.sections]) -
                             np.median([sec.centroid[2] for sec in M.sections]))))
    sec = M.sections[j]
    a2 = fig.add_subplot(1, 3, 2)
    uv = np.vstack([sec.uv, sec.uv[:1]])
    cv = np.vstack([M.curves_uv[j], M.curves_uv[j][:1]])
    a2.plot(uv[:, 0], uv[:, 1], color=INK2, lw=2.4, alpha=0.35, label="Section outline")
    a2.plot(cv[:, 0], cv[:, 1], color=BLUE, lw=1.0, label="Closed B-spline")
    D = M.dominant_uv[j]
    a2.plot(D[:, 0], D[:, 1], "o", color=ORANGE, ms=3.2, mec="white", mew=0.4, label="Dominant points")
    a2.set_aspect("equal")
    a2.set_xlabel("Lateral (mm)")
    a2.set_ylabel("Front-back (mm)")
    a2.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.3), fontsize=6.5, ncol=1, handlelength=1.4)
    a2.set_title("(b)", loc="left", fontsize=8)
    a3 = fig.add_subplot(1, 3, 3)
    ss = np.array(pr["s"])
    for key, col, lab, mk in (("theta", BLUE, r"Twist $\theta$", None), ("phi", ORANGE, r"Bend $\varphi$", None),
                              ("psi", AQUA, r"Tilt $\psi$", None)):
        a3.plot(ss, pr[key], color=col, label=lab)
    inner = (ss >= 0.05) & (ss <= 0.95)
    a3.axvspan(0, 0.05, color=GRID, lw=0)
    a3.axvspan(0.95, 1, color=GRID, lw=0)
    if "split_level" in a:
        a3.axvline(a["split_level"], color=INK2, lw=0.8, ls=(0, (2, 2)))
        a3.text(a["split_level"], a3.get_ylim()[1] if False else max(np.max(pr["psi"]), 5), " waist",
                fontsize=6.5, color=INK2, va="top")
    a3.set_xlabel("Level along the centerline $s$")
    a3.set_ylabel("Angle (deg)")
    a3.legend(frameon=False, loc="lower left", fontsize=6.5)
    a3.set_title("(c)", loc="left", fontsize=8)
    fig.tight_layout(w_pad=1.2)
    save(fig, "paperB_fig1_pipeline")



def b_fig2_torso_grid():
    d = load("torso_grid.json")["rows"]
    fig, axes = plt.subplots(1, 3, figsize=(IN_B2, 2.5))
    for ax, k, letter in zip(axes, KEYS, "abc"):
        t = np.array([r["truth"][k] for r in d])
        lo, hi = min(t.min(), -5) - 2, max(t.max(), 5) + 5
        ax.plot([lo, hi], [lo, hi], color=INK2, lw=0.8, ls=(0, (3, 3)), zorder=1)
        th = [(r.get("v1_thesis") or {}).get(k, np.nan) for r in d]
        if np.isfinite(th).any():
            ax.scatter(t, th, s=12, marker="^", color=AQUA, edgecolor="white", lw=0.5, label="Thesis indices",
                       zorder=2)
        ax.scatter(t, [r["pca"][k] for r in d], s=14, marker="s", color=ORANGE, edgecolor="white", lw=0.5,
                   label="Principal axes", zorder=2)
        ax.scatter(t, [r["v2"][k] for r in d], s=16, marker="o", color=BLUE, edgecolor="white", lw=0.5,
                   label="This method", zorder=3)
        ax.set_xlabel(f"Built-in {k} (deg)")
        ax.set_ylabel(f"Measured {k} (deg)")
        panel(ax, letter)
    axes[0].legend(frameon=False, loc="upper left")
    fig.tight_layout()
    save(fig, "paperB_fig2_torso_grid")



def b_fig3_bodies():
    s = load("bodies.json")["summary"]
    cases = [("20,0", "20° twist"), ("0,20", "20° side bend")]
    fig, axes = plt.subplots(1, 2, figsize=(IN_B2 * 0.75, 2.4), sharey=True)
    x = np.arange(3)
    for ax, (key, title), letter in zip(axes, cases, "ab"):
        for off, est, col, lab, hatch in ((-0.19, "v2", BLUE, "This method", None),
                                          (0.19, "pca", ORANGE, "Principal axes", "////")):
            m = [s[est][key]["mean_change"][k] for k in KEYS]
            sd = [s[est][key]["sd_change"][k] for k in KEYS]
            ax.bar(x + off, m, 0.36, color=col if hatch is None else "white", edgecolor=col if hatch else "white",
                   hatch=hatch, lw=1.0, label=lab)
            ax.errorbar(x + off, m, yerr=sd, fmt="none", ecolor=INK2, elinewidth=0.8, capsize=2)
        tw, bd = (float(v) for v in key.split(","))
        ax.scatter(x, [tw, bd, 0], marker="_", s=260, color=INK, lw=1.6, zorder=4, label="Applied")
        ax.set_xticks(x, [k.capitalize() for k in KEYS])
        ax.axhline(0, color=INK2, lw=0.6)
        ax.set_title(f"({letter}) {title}", loc="left", fontsize=8)
    axes[0].set_ylabel("Change from undeformed body (deg)")
    fig.legend(*axes[1].get_legend_handles_labels(), frameon=False, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout()
    save(fig, "paperB_fig3_bodies")



def b_fig4_robustness():
    s = load("robustness_v2.json")["summary"]
    rows = [("noise: sd 1 mm", "Noise 1 mm"), ("noise: sd 3 mm", "Noise 3 mm"), ("noise: sd 5 mm", "Noise 5 mm"),
            ("holes: 3 small, filled", "3 small holes, filled"), ("holes: 2 large, filled", "2 large holes, filled"),
            ("holes: 2 large, not filled", "2 large holes, not filled"), ("pose: rigid", "Moved in scanner"),
            ("repeat: simulated repeat scan", "Simulated repeat scan")]
    fig, axes = plt.subplots(1, 3, figsize=(IN_B2, 2.6), sharey=True)
    y = np.arange(len(rows))[::-1]
    for ax, k, letter in zip(axes, KEYS, "abc"):
        for kind, col, mk, lab, off in (("torso", BLUE, "o", "Synthetic torsos", 0.13),
                                        ("body", ORANGE, "s", "Public bodies", -0.13)):
            v = [max(s[key][f"within_sd_{kind}"][k], 0.02) for key, _ in rows]
            ax.scatter(v, y + off, s=16, marker=mk, color=col, edgecolor="white", lw=0.5, label=lab, zorder=3)
        ax.set_xscale("log")
        ax.set_xlim(0.015, 30)
        ax.set_xticks([0.1, 1, 10], ["0.1", "1", "10"])
        ax.axvline(1.0, color=INK2, lw=0.6, ls=(0, (3, 3)), zorder=1)
        ax.set_xlabel(f"Within-subject SD, {k} (deg)")
        panel(ax, letter)
    axes[0].set_yticks(y, [lab for _, lab in rows])
    fig.legend(*axes[2].get_legend_handles_labels(), frameon=False, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout()
    save(fig, "paperB_fig4_robustness")



def b_fig5_repeat():
    """RC of each curve (P, N) against the signed range, by device; devices
    with misreads are drawn without the misread pairs (dagger)."""
    r = load("ieee_repeat_v2.json")["devices"]
    order = ["eM+", "3DLOOK", "3Davatarbody", "SS@Home", "MOVE4D", "Vitus", "SS20", "PortalMX"]
    panels = [("twist", "Twist"), ("bend", "Bend"), ("lower_tilt", "Lower-trunk tilt")]
    fig, axes = plt.subplots(1, 3, figsize=(IN_B2, 2.7), sharey=True)
    y = np.arange(len(order))[::-1]
    for ax, (k, title), letter in zip(axes, panels, "abc"):
        for i, d in enumerate(order):
            v = r[d]
            mis = v["pairs_with_misread"] > 0
            cv = v["curves_without_misreads"] if mis else v["curves"]
            sg = v["signed_without_misreads"] if mis else v["signed"]
            p, nn = cv[k + "_pos"]["rc"], cv[k + "_neg"]["rc"]
            sr = sg[k]["rc"]
            ax.plot([min(p, nn), max(p, nn, sr)], [y[i], y[i]], color=GRID, lw=2.5, zorder=1)
            ax.scatter(p, y[i] + 0.12, s=16, marker="o", color=BLUE, edgecolor="white", lw=0.5, zorder=3,
                       label="Rise curve P" if i == 0 else None)
            ax.scatter(nn, y[i] - 0.12, s=16, marker="s", color=ORANGE, edgecolor="white", lw=0.5, zorder=3,
                       label="Fall curve N" if i == 0 else None)
            ax.scatter(sr, y[i], s=22, marker="D", facecolor="none", edgecolor=INK, lw=0.9, zorder=2,
                       label="Signed range" if i == 0 else None)
        ax.set_xscale("log")
        ax.set_xlim(0.08, 100)
        ax.set_xticks([0.1, 1, 10, 100], ["0.1", "1", "10", "100"])
        ax.set_xlabel(f"RC, {title.lower()} (deg)")
        panel(ax, letter)
    lab = []
    for d in order:
        v = r[d]
        tag = "app" if "app" in v["kind"] else "scanner"
        lab.append(f"{d}{' †' if v['pairs_with_misread'] > 0 else ''} ({tag})")
    axes[0].set_yticks(y, lab)
    fig.legend(*axes[2].get_legend_handles_labels(), frameon=False, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout()
    save(fig, "paperB_fig5_repeat")


if __name__ == "__main__":
    import sys
    names = sys.argv[1:] or ["b_fig1_pipeline", "b_fig2_torso_grid", "b_fig3_bodies", "b_fig4_robustness", "b_fig5_repeat"]
    for n in names:
        globals()[n]()
