import numpy as np
import pytest

from ssm import build_model, classify
from ssm.indices import deformation_indices
from ssm.synthetic import FrustumSpec, make_frustum


def test_table_4_4_classes():
    # (bend, tilt, twist) as printed in thesis Table 4.4 and its classes
    rows = [((24, 42, 36), 1), ((-19, 27, 16), 5), ((32, -60, -43), 4), ((25, -45, 37), 3)]
    for (bend, tilt, twist), cls in rows:
        assert classify(twist, bend, tilt) == cls
    assert classify(0, 0, 0) == 0


@pytest.fixture(scope="module")
def undeformed():
    return build_model(make_frustum(FrustumSpec()), h=30, c=30, k=3, n_fine=100)


def test_symmetric_object_gives_zero(undeformed):
    for f in ("thesis", "angle", "axis", "rms", "signed"):
        I = deformation_indices(undeformed.sections, undeformed.dominant, 3, ("front", "back"), f)
        assert max(abs(I[n]) for n in ("twist", "bend", "tilt")) < 1e-3, f


@pytest.fixture(scope="module")
def m5():
    return make_frustum(FrustumSpec(twist_deg=60, bend_deg=30))


def test_twist_and_bend_detected(m5):
    M = build_model(m5, h=30, c=30, k=3, n_fine=100)
    I = deformation_indices(M.sections, M.dominant, 3, ("front", "back"), "axis")
    assert 20 < I["twist"] < 32 and 9 < I["bend"] < 16


def test_translation_and_uniform_scale_invariance(m5):
    base = build_model(m5, h=30, c=30, k=3, n_fine=100).indices
    for mesh in (m5.transformed(t=np.array([300.0, -50, 20])),
                 m5.transformed(S=np.array([0.5, 0.5, 0.5]))):
        I = build_model(mesh, h=30, c=30, k=3, n_fine=100).indices
        for n in ("twist", "bend", "tilt"):
            assert abs(I[n] - base[n]) < 0.05 * max(1.0, abs(base[n])), n
