"""The structured splines model pipeline (thesis Fig. 3.1, Definition 3).

surface -> (optional alignment) -> h regular cross-sections -> closed B-spline
of order k with c control points per section -> h x c dominant points ->
twist / bend / tilt indices.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field, asdict

import numpy as np

from .bspline import dominant_points
from .geometry import Mesh, PointCloud, principal_axes_alignment
from .indices import deformation_indices
from .indices_v2 import deformation_angles
from .shape_context import shape_matching_error
from .slicing import SurfaceSectioner, centroid_line_sections, parallel_sections


@dataclass
class SSMConfig:
    h: int = 180  # cross-sections
    c: int = 180  # dominant points per section
    k: int = 3  # B-spline order (degree k-1), D5
    w: int = 3  # horizontal bands per quadrant (Sec. 4.3.2)
    slicing: str = "centroid_line"  # or "parallel" (D3, D4)
    dominant: str = "control"  # "curvature" (D6, D7); V2: "adaptive", "uniform", "optimal"
    form: str = "thesis"  # index form (D14)
    halves: tuple = ("front", "back")  # ("back",) for back-only scans
    align: str = "none"  # "none" (standing frame), "pca", V2: "pelvis"
    guard_ends: bool = False  # V2-E1: keep sections from crossing the end planes
    line_fit: str = "gcv"  # centroid-line fit while slicing: "gcv" (V1), "lsq" (V2) or "local"
    line_opts: dict | None = None  # e.g. {"n_knots": 4} or {"bw": 0.1}
    iterations: int = 3  # centroid-line refits
    hole_fill: str | None = None  # None, "linear", "bezier", "smls" (point clouds)
    n_fine: int = 200  # sampling of A(s) for equal-volume positions
    error_sections: int = 0  # >0: shape-context error on that many sections


def v2_config(**kw) -> "SSMConfig":
    """The redeveloped defaults (Dec 2026): pelvis frame, end-plane guard,
    adaptive-knot dominant points. Indices: model.angles (indices_v2)."""
    cfg = SSMConfig(align="pelvis", guard_ends=True, dominant="adaptive", line_fit="lsq",
                    line_opts={"n_knots": 3}, iterations=5)
    for k, v in kw.items():
        setattr(cfg, k, v)
    return cfg


@dataclass
class StructuredSplinesModel:
    config: SSMConfig
    sections: list
    dominant: np.ndarray  # (h, c, 3) world coordinates: the h x c model
    dominant_uv: np.ndarray  # (h, c, 2) in-section coordinates
    indices: dict
    fit_residual: float
    shape_error: float | None
    timings: dict = field(default_factory=dict)
    slicing_info: dict = field(default_factory=dict)
    curves_uv: list = field(default_factory=list)  # model curve per section
    angles: dict | None = None  # V2 indices (degrees)

    def centre_line(self):
        """The V2 centre-line points (profile centroids) in the frame of the
        surface the model was built from; the angles profile itself is in
        the pose-standard frame."""
        P = np.array(self.angles["profile"]["centroids"], float)
        al = self.slicing_info.get("alignment")
        if al is None:
            return P
        R, t = np.array(al["R"]), np.array(al["t_or_centre"])
        if al["mode"] == "pca":  # p' = R (p - c)
            return P @ R + t
        return (P - t) @ R  # p' = R p + t

    def summary(self):
        i = self.indices
        return {"twist": round(i["twist"], 3), "bend": round(i["bend"], 3),
                "tilt": round(i["tilt"], 3), "class": i["class"],
                "h": len(self.sections), "c": self.config.c, "k": self.config.k,
                "fit_rms": round(self.fit_residual, 4),
                "shape_error": None if self.shape_error is None else round(self.shape_error, 5),
                "seconds": round(sum(self.timings.values()), 3)}


def _apply_alignment(surface, mode):
    if mode == "none":
        return surface, None
    if mode == "pca":
        P = surface.V if isinstance(surface, Mesh) else surface.P
        R, c = principal_axes_alignment(P)
        return surface.transformed(R=R, t=-R @ c), (R, c)
    if mode == "pelvis":
        from .pose import pelvis_frame
        R, t, _ = pelvis_frame(surface)
        return surface.transformed(R=R, t=t), (R, t)
    raise ValueError(mode)


def build_model(surface, config: SSMConfig | None = None, **kw) -> StructuredSplinesModel:
    cfg = config or SSMConfig()
    for k_, v in kw.items():
        setattr(cfg, k_, v)
    t0 = time.perf_counter()
    surface, align = _apply_alignment(surface, cfg.align)
    sectioner = SurfaceSectioner(surface, hole_fill=cfg.hole_fill)
    if cfg.slicing == "parallel":
        secs, info = parallel_sections(sectioner, cfg.h, n_fine=cfg.n_fine, guard_ends=cfg.guard_ends)
    elif cfg.slicing == "centroid_line":
        secs, info = centroid_line_sections(sectioner, cfg.h, n_fine=cfg.n_fine,
                                            guard_ends=cfg.guard_ends, line_fit=cfg.line_fit,
                                            line_opts=cfg.line_opts, iterations=cfg.iterations)
    else:
        raise ValueError(cfg.slicing)
    t1 = time.perf_counter()
    dom_uv, dom_w, res, fits, curves = [], [], [], [], []
    for s in secs:
        D, sp = dominant_points(s.uv, cfg.c, cfg.k, cfg.dominant)
        dom_uv.append(D)
        dom_w.append(s.to_world(D))
        res.append(sp.residual)
        fits.append(sp)
        curves.append(sp.sample(max(4 * cfg.c, 256)))
    t2 = time.perf_counter()
    idx = deformation_indices(secs, dom_w, cfg.w, cfg.halves, cfg.form)
    t3 = time.perf_counter()
    ang = deformation_angles(secs, curves)
    t3b = time.perf_counter()
    err = None
    if cfg.error_sections:
        pick = np.linspace(0, len(secs) - 1, cfg.error_sections).round().astype(int)
        err = float(np.mean([shape_matching_error(secs[j].uv, fits[j].sample(4 * cfg.c), cfg.c)
                             for j in pick]))
    t4 = time.perf_counter()
    info = dict(info)
    info.pop("line", None)
    if align is not None:
        info["alignment"] = {"mode": cfg.align, "R": np.asarray(align[0]).tolist(),
                             "t_or_centre": np.asarray(align[1]).tolist()}
    return StructuredSplinesModel(
        cfg, secs, np.array(dom_w), np.array(dom_uv), idx, float(np.mean(res)), err,
        {"sectioning": t1 - t0, "splines": t2 - t1, "indices": t3 - t2,
         "angles_v2": t3b - t3, "shape_error": t4 - t3b},
        info, curves, ang)


def config_dict(cfg: SSMConfig):
    return asdict(cfg)
