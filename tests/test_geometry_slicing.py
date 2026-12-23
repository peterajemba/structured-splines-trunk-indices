import numpy as np

from ssm.clipping import sutherland_hodgman
from ssm.geometry import polygon_area_centroid
from ssm.slicing import SurfaceSectioner, parallel_sections
from ssm.synthetic import FrustumSpec, make_frustum


def test_polygon_area_centroid_square():
    sq = np.array([[0, 0], [2, 0], [2, 2], [0, 2]], float)
    a, c = polygon_area_centroid(sq)
    assert np.isclose(abs(a), 4.0) and np.allclose(c, [1, 1])


def test_mesh_volume_matches_frustum_formula():
    spec = FrustumSpec(n_theta=512, n_levels=81)
    mesh = make_frustum(spec)
    # elliptical frustum with linearly varying semi-axes: V = pi h/3 (a0b0 +
    # a1b1 + (a0b1 + a1b0)/2)
    a0, b0, a1, b1, h = spec.a0, spec.b0, spec.a1, spec.b1, spec.height
    v = np.pi * h / 3 * (a0 * b0 + a1 * b1 + (a0 * b1 + a1 * b0) / 2)
    assert abs(mesh.volume() - v) / v < 2e-3


def test_parallel_sections_are_equal_volume():
    mesh = make_frustum(FrustumSpec(twist_deg=30))
    secs, info = parallel_sections(SurfaceSectioner(mesh), 10, n_fine=200)
    z = np.array([s.origin[2] for s in secs])
    assert np.all(np.diff(z) > 0)
    # sections are closer together near the narrow top
    assert np.diff(z)[-1] > np.diff(z)[0]
    assert abs(info["volume"] - mesh.volume()) / mesh.volume() < 0.01


def test_sutherland_hodgman_overlap():
    a = np.array([[0, 0], [2, 0], [2, 2], [0, 2]], float)
    b = a + 1.0
    out = np.array(sutherland_hodgman(a, b))
    area, _ = polygon_area_centroid(out)
    assert np.isclose(abs(area), 1.0)
