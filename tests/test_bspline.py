import numpy as np

from ssm.bspline import ClosedBSpline, dominant_points, periodic_design


def ellipse(n, a=3.0, b=2.0):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.column_stack([a * np.cos(t), b * np.sin(t)])


def test_partition_of_unity_and_periodicity():
    for order in (2, 3, 4):
        B = periodic_design(np.linspace(0, 1, 97), 10, order)
        assert np.allclose(B.sum(axis=1), 1.0)
        assert np.allclose(B[0], B[-1])  # t=0 and t=1 coincide


def test_fit_converges_with_more_control_points():
    uv = ellipse(800)
    r = [ClosedBSpline(uv, c, 3).residual for c in (8, 16, 32, 64)]
    assert all(a > b for a, b in zip(r, r[1:]))
    assert r[-1] < 1e-3


def test_dominant_points_shape():
    for mode in ("control", "curvature"):
        D, sp = dominant_points(ellipse(400), 12, 3, mode)
        assert D.shape == (12, 2)
