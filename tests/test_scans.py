"""IEEE IC 3DBP loader: units, axes and file naming."""
import numpy as np

from ssm.scans import load_scan, scan_index
from ssm.synthetic import TorsoSpec, make_torso


def _write_obj(path, V, F):
    with open(path, "w") as f:
        for v in V:
            f.write("v %.6f %.6f %.6f\n" % tuple(v))
        for t in F:
            f.write("f %d/1 %d/1 %d/1\n" % tuple(t + 1))


def test_axes_and_units(tmp_path):
    m = make_torso(TorsoSpec())  # mm, Z up
    V = m.V.copy()
    V[:, 2] += 500.0
    # eM+: cm, Z up, X front-back, Y across: ours (x, y, z) = (y, -x, z) * 10
    em = np.c_[-V[:, 1], V[:, 0], V[:, 2]] / 10.0
    # Y-up devices (mm): ours = (x, -z, y)
    yup = np.c_[V[:, 0], V[:, 2], -V[:, 1]]
    # Vitus: metres, X up, Z across: ours = (z, -y, x) * 1000
    vit = np.c_[V[:, 2], -V[:, 1], V[:, 0]] / 1000.0
    for name, dev, W in (("em.obj", "eM+", em), ("y.obj", "MOVE4D", yup), ("v.obj", "Vitus", vit)):
        p = tmp_path / name
        if dev == "Vitus":  # a raw scan: dense points; the faces are not used
            from ssm.rawscan import densify
            W = densify(W * 1000.0, m.F, 2.0) / 1000.0
        _write_obj(p, W, m.F)
        s = load_scan(str(p), dev)
        assert abs(s.V[:, 2].min()) < 1e-6
        # Vitus files are rebuilt from points on a 4 mm grid (B12): sizes to
        # within a few voxels; the others are read as they are
        tol = 15.0 if dev == "Vitus" else 1e-3
        np.testing.assert_allclose(np.ptp(s.V, axis=0), np.ptp(m.V, axis=0), rtol=1e-6, atol=tol)
        assert abs(np.median(s.V[:, 0])) < 20 and abs(np.median(s.V[:, 1])) < 20


def test_scan_index(tmp_path):
    for n in ("IEEEP2_01_R1_MOVE4D_IBV_20191030_faceless.obj", "IEEEP2_01_R2_MOVE4D_IBV_20191030_faceless.obj",
              "IEEEP1_05_R1S2_SS20_SizeStream_20181130_faceless.obj", "notes.txt"):
        (tmp_path / n).write_text("")
    idx = scan_index(str(tmp_path))
    assert set(idx["IEEEP2_01"]) == {"R1", "R2"}
    assert set(idx["IEEEP1_05"]) == {"R1S2"}


def test_monotone_drops_backward_centroids():
    from types import SimpleNamespace

    from ssm.slicing import _monotone
    z = [10, 20, 30, 40, 50, 45, 60, 70, 80, 75]
    secs = [SimpleNamespace(centroid=np.array([0.0, 0.0, v])) for v in z]
    up = np.array([0, 0, 1.0])
    ends = [(np.array([0, 0, 0.0]), up), (np.array([0, 0, 78.0]), -up)]
    kept = [s.centroid[2] for s in _monotone(secs, ends)]
    assert kept == [10, 20, 30, 40, 50, 60, 70, 75]
