"""Tests for the V2 redevelopment: angle indices, frames, end guard, pose,
dominant-point search, baselines and the public-body loader."""
import os

import numpy as np
import pytest

from ssm import build_model, v2_config
from ssm.baselines import asymmetry_map, pca_angles
from ssm.bspline import ClosedBSpline, curve_distance, dominant_points, optimal_dominant_points
from ssm.frames import orientation, rmf
from ssm.geometry import get_ends
from ssm.indices_v2 import local_poly, signed_range, two_curves
from ssm.pose import apply_pelvis_frame, pelvis_frame
from ssm.slicing import limit_normal
from ssm.synthetic import TorsoSpec, make_torso, torso_truth

FAST = dict(h=30, c=40, n_fine=80)


def rotz(deg):
    a = np.radians(deg)
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])


def test_signed_range():
    assert signed_range([0, 1, 5, 2])[0] == 5
    assert signed_range([5, 1, 0, 2])[0] == -5
    assert signed_range([0, 4, -2])[0] == -6
    assert signed_range([3, 3, 3])[0] == 0


def test_two_curves():
    r, f, _, _ = two_curves([0, 4, 1, 3])  # up 4, down 3
    assert (r, f) == (4, 3)
    assert two_curves([5, 1, 0, 2])[:2] == (2, 5)
    assert two_curves([3, 3, 3])[:2] == (0, 0)
    rng = np.random.default_rng(1)
    for _ in range(200):
        x = rng.normal(size=12)
        r, f, _, _ = two_curves(x)
        assert signed_range(x)[0] == pytest.approx(r if r >= f else -f)


def test_two_curves_do_not_flip_on_near_straight_profile():
    # two small opposite curves of nearly equal size: the signed range takes
    # either sign as the sizes swap, the two curves move only a little
    s = np.linspace(0, 1, 100)
    a = 3.0 * np.sin(np.pi * s) + 0.2 * s
    b = 3.0 * np.sin(np.pi * s) - 0.2 * s
    assert np.sign(signed_range(a)[0]) != np.sign(signed_range(b)[0])
    ca, cb = np.array(two_curves(a)[:2]), np.array(two_curves(b)[:2])
    assert np.abs(ca - cb).max() < 0.5


def test_two_curves_of_bent_torso():
    spec = TorsoSpec(n_levels=121, n_theta=160, bend_deg=30)
    a = build_model(make_torso(spec), v2_config(**FAST)).angles
    big = max(a["bend_pos"], a["bend_neg"])
    assert big == pytest.approx(abs(a["bend"]), abs=1e-9)
    assert min(a["bend_pos"], a["bend_neg"]) < 3
    for part in ("lower", "upper"):
        assert np.isfinite(a[part]["bend_pos"]) and np.isfinite(a[part]["bend_neg"])


def test_local_poly_exact_on_quadratic():
    s = np.linspace(0, 1, 50)
    y = 2 + 3 * s - 4 * s ** 2
    v, d = local_poly(s, y, 0.1)
    assert np.allclose(v, y, atol=1e-8) and np.allclose(d, 3 - 8 * s, atol=1e-6)


def test_rmf_straight_line_does_not_spin():
    P = np.column_stack([np.zeros(20), np.zeros(20), np.linspace(0, 1, 20)])
    T = np.tile([0, 0, 1.0], (20, 1))
    r = rmf(P, T, np.array([1.0, 0, 0]))
    assert np.allclose(r, [1, 0, 0], atol=1e-12)


def test_orientation_of_rotated_ellipse():
    t = np.linspace(0, 2 * np.pi, 400, endpoint=False)
    for deg in (0, 25, -60):
        a = np.radians(deg)
        uv = np.column_stack([150 * np.cos(t), 90 * np.sin(t)]) @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
        ang, an, A, c = orientation(uv)
        assert np.degrees(ang) == pytest.approx(deg, abs=0.05)
        assert an > 0.4


def test_limit_normal_keeps_section_off_end_plane():
    ends = [(np.zeros(3), np.array([0, 0, 1.0])), (np.array([0, 0, 500.0]), np.array([0, 0, -1.0]))]
    n = np.array([np.sin(np.radians(70)), 0, np.cos(np.radians(70))])
    m = limit_normal(np.array([0, 0, 50.0]), n, ends, 200.0)
    # a plane through o with normal m stays above z = 0 within radius 200
    assert 200.0 * np.sqrt(1 - m[2] ** 2) < 50.0 + 1e-9
    assert limit_normal(np.array([0, 0, -10.0]), n, ends, 200.0) is None


@pytest.mark.parametrize("kw", [dict(), dict(twist_deg=30), dict(bend_deg=30), dict(tilt_deg=20),
                                dict(twist_deg=30, bend_deg=20, tilt_deg=10)])
def test_torso_angles_recovered(kw):
    spec = TorsoSpec(n_levels=121, n_theta=160, **kw)
    M = build_model(make_torso(spec), v2_config(**FAST))
    truth = torso_truth(spec)
    for k in ("twist", "bend", "tilt"):
        assert M.angles[k] == pytest.approx(truth[k], abs=1.5), k


def test_pose_standard_makes_angles_rotation_invariant():
    spec = TorsoSpec(n_levels=121, n_theta=160, twist_deg=20, bend_deg=20)
    mesh = make_torso(spec)
    a = build_model(mesh, v2_config(**FAST)).angles
    b = build_model(mesh.transformed(R=rotz(35), t=np.array([300.0, -100, 40])), v2_config(**FAST)).angles
    for k in ("twist", "bend", "tilt"):
        assert b[k] == pytest.approx(a[k], abs=1e-3)


def test_pelvis_frame_finds_turn():
    mesh = make_torso(TorsoSpec(n_levels=81, n_theta=128))
    _, _, ang = pelvis_frame(mesh.transformed(R=rotz(25)))
    assert ang == pytest.approx(25, abs=0.2)
    s, info = apply_pelvis_frame(mesh.transformed(R=rotz(25)))
    assert get_ends(s)[0][1] == pytest.approx([0, 0, 1], abs=1e-9)


def test_mirror_flips_bend_and_twist_not_tilt():
    from ssm.geometry import Mesh
    spec = TorsoSpec(n_levels=121, n_theta=160, twist_deg=20, bend_deg=20, tilt_deg=10)
    mesh = make_torso(spec)
    S = np.diag([-1.0, 1, 1])
    mir = Mesh(mesh.V @ S, mesh.F[:, ::-1], ends=[(S @ p, S @ n) for p, n in mesh.ends])
    a = build_model(mesh, v2_config(**FAST)).angles
    b = build_model(mir, v2_config(**FAST)).angles
    assert b["twist"] == pytest.approx(-a["twist"], abs=0.05)
    assert b["bend"] == pytest.approx(-a["bend"], abs=0.05)
    assert b["tilt"] == pytest.approx(a["tilt"], abs=0.05)


def test_adaptive_beats_uniform_knots_on_grooved_section():
    t = np.linspace(0, 2 * np.pi, 800, endpoint=False)
    uv = np.column_stack([170 * np.sign(np.cos(t)) * np.abs(np.cos(t)) ** 0.8,
                          110 * np.sign(np.sin(t)) * np.abs(np.sin(t)) ** 0.8])
    uv[:, 1] += 14 * np.exp(-(np.angle(np.exp(1j * (t + np.pi / 2))) / 0.12) ** 2)
    e = {}
    for mode in ("control", "adaptive"):
        D, sp = dominant_points(uv, 32, 3, mode)
        assert len(D) == 32
        e[mode] = curve_distance(uv, sp.sample(512))
    assert e["adaptive"] < e["control"]


def test_optimal_polygon_returns_c_points():
    t = np.linspace(0, 2 * np.pi, 300, endpoint=False)
    uv = np.column_stack([150 * np.cos(t), 100 * np.sin(t)])
    D, sp = optimal_dominant_points(uv, 24)
    assert len(D) == 24


def test_baselines_zero_on_neutral_and_see_twist():
    neutral, _ = apply_pelvis_frame(make_torso(TorsoSpec(n_levels=81, n_theta=128)))
    p = pca_angles(neutral)
    assert max(abs(p[k]) for k in p) < 0.01
    assert asymmetry_map(neutral)["rms"] < 0.05
    tw, _ = apply_pelvis_frame(make_torso(TorsoSpec(n_levels=81, n_theta=128, twist_deg=30)))
    assert pca_angles(tw)["twist"] > 10
    assert asymmetry_map(tw)["rms"] > 5


DATA = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "makehuman", "base.obj")


@pytest.mark.skipif(not os.path.exists(DATA), reason="MakeHuman data not fetched")
def test_public_body_loads_and_is_symmetric():
    from ssm.bodies import body_mesh, torso_from_body, torso_range
    m = body_mesh(None)
    z0, z1 = torso_range(m)
    assert 300 < z1 - z0 < 600
    a = build_model(torso_from_body(m, (z0, z1)), v2_config(**FAST)).angles
    assert abs(a["twist"]) < 1 and abs(a["bend"]) < 1


# ---- split (lower / upper trunk) indices, December 2026
def test_waist_level_is_middle_of_plateau():
    from ssm.indices_v2 import waist_level
    s = np.linspace(0, 1, 101)
    area = np.where((s > 0.3) & (s < 0.5), 1.0, 2.0)
    assert waist_level(s, area) == pytest.approx(0.4, abs=0.011)


@pytest.mark.parametrize("kw", [dict(twist_deg=30, bend_deg=20, tilt_deg=10), dict(tilt_deg=20)])
def test_split_angles_recovered(kw):
    from ssm.synthetic import torso_truth_split
    spec = TorsoSpec(n_levels=121, n_theta=160, **kw)
    a = build_model(make_torso(spec), v2_config(**FAST)).angles
    t = torso_truth_split(spec)
    assert a["split_level"] == pytest.approx(t["split_level"], abs=0.03)
    for part in ("lower", "upper"):
        for k in ("twist", "bend", "tilt"):
            assert a[part][k] == pytest.approx(t[part][k], abs=2.5), (part, k)  # coarse h=30 here


@pytest.mark.skipif(not os.path.exists(DATA), reason="MakeHuman data not fetched")
def test_public_body_split_tilt_signs():
    """Lower trunk leans back to forward (lumbar curve, +), upper trunk forward
    to back (thoracic curve, -) on the neutral public body."""
    from ssm.bodies import body_mesh, torso_from_body, torso_range
    m = body_mesh(None)
    z0, z1 = torso_range(m)
    a = build_model(torso_from_body(m, (z0, z1)), v2_config(**FAST)).angles
    assert a["lower"]["tilt"] > 5 and a["upper"]["tilt"] < -5


# ---- twist about the pelvis vertical (secondary) and centre-line body twist
def test_vertical_twist_matches_on_straight_torso():
    spec = TorsoSpec(n_levels=121, n_theta=160, twist_deg=30)
    a = build_model(make_torso(spec), v2_config(**FAST)).angles
    assert a["twist_vertical"] == pytest.approx(30, abs=1.5)
    assert a["twist"] == pytest.approx(30, abs=1.5)


@pytest.mark.skipif(not os.path.exists(DATA), reason="MakeHuman data not fetched")
def test_centreline_twist_of_public_body_reads_little_bend():
    """Turning each section about the trunk's own centre line (the anatomical
    twist) leans the centre line far less than a turn about the vertical."""
    from ssm.bodies import body_mesh, deform_body, torso_from_body, torso_range
    m = body_mesh(None)
    z0, z1 = torso_range(m)
    M0 = build_model(torso_from_body(m, (z0, z1)), v2_config(**FAST))
    line = M0.centre_line()
    a = build_model(deform_body(m, z0, z1, 20, 0, twist_axis="centreline", centreline=line),
                    v2_config(**FAST)).angles
    v = build_model(deform_body(m, z0, z1, 20, 0), v2_config(**FAST)).angles
    assert a["twist"] - M0.angles["twist"] == pytest.approx(20, abs=3)
    assert abs(a["bend"] - M0.angles["bend"]) < abs(v["bend"] - M0.angles["bend"]) - 3


def test_broken_sections_guard_flags_only_the_broken_section():
    """A section whose curve has collapsed (centroid thrown far off) is left
    out; a smoothly bending line of sections is left alone."""
    from ssm.indices_v2 import broken_sections
    z = np.arange(40) * 10.0
    G = np.column_stack([0.002 * (z - 200) ** 2, np.zeros_like(z), z])
    area = np.full(40, 6e4)
    inside = np.ones(40, bool)
    aniso = np.full(40, 0.4)
    assert not broken_sections(area, inside, G=G, aniso=aniso).any()
    G2 = G.copy()
    G2[17] = [-3e5, -5e3, 1e5]
    bad = broken_sections(area, inside, G=G2, aniso=aniso)
    assert bad[17] and bad.sum() == 1
    aniso2 = aniso.copy()
    aniso2[5] = 1.0
    assert broken_sections(area, inside, G=G, aniso=aniso2)[5]
