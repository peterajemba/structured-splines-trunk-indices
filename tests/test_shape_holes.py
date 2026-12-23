import numpy as np

from ssm.bspline import ClosedBSpline
from ssm.holes import detect_holes, fill_holes
from ssm.shape_context import shape_matching_error


def ellipse(theta, a=150.0, b=100.0):
    return np.column_stack([a * np.cos(theta), b * np.sin(theta)])


def test_shape_error_zero_for_identical_and_grows_with_fewer_points():
    uv = ellipse(np.linspace(0, 2 * np.pi, 600, endpoint=False))
    uv[:, 0] += 20 * np.cos(5 * np.linspace(0, 2 * np.pi, 600, endpoint=False))
    assert shape_matching_error(uv, uv, 64) < 1e-12
    e = [shape_matching_error(uv, ClosedBSpline(uv, c, 3).sample(256), 64) for c in (6, 12, 48)]
    assert e[0] > e[-1]


def test_hole_detected_and_smls_beats_linear():
    th = np.linspace(0, 2 * np.pi, 180, endpoint=False)
    keep = ~((np.degrees(th) > 30) & (np.degrees(th) < 70))
    uv = ellipse(th[keep])
    holes, _ = detect_holes(uv)
    assert len(holes) == 1
    truth = ellipse(np.linspace(0, 2 * np.pi, 5000, endpoint=False))
    err = {}
    for m in ("linear", "smls"):
        filled, n = fill_holes(uv, method=m)
        new = filled[~np.isin(filled, uv).all(axis=1)]
        d = np.min(np.linalg.norm(new[:, None] - truth[None], axis=2), axis=1)
        err[m] = np.sqrt(np.mean(d**2))
    assert err["smls"] < err["linear"]
