"""B12: closed surface rebuilt from raw, open scan patches."""

import numpy as np

from ssm.bodies import _loops_at
from ssm.geometry import Mesh
from ssm.rawscan import star_fill, surface_from_points


def _cylinder_patches(R=120.0, h=400.0, gap_deg=40.0, step=2.0):
    """Points of an upright cylinder as two overlapping patches, with an open
    vertical slit (no points) of gap_deg on one side, like a sensor gap."""
    pts = []
    for z in np.arange(0, h, step):
        for a in np.arange(0, 360, step / R * 180 / np.pi):
            if abs(((a + 180) % 360) - 180) < gap_deg / 2:
                continue
            for dr in (0.0, 1.5):  # doubled patch, 1.5 mm apart
                r = R + dr
                pts.append((r * np.cos(np.radians(a)), r * np.sin(np.radians(a)), z))
    return np.array(pts)


def test_star_fill_closes_open_ring():
    g = np.indices((61, 61)) - 30
    r = np.hypot(g[0], g[1])
    ang = np.degrees(np.arctan2(g[1], g[0]))
    ring = (np.abs(r - 25) < 1.0) & (np.abs(ang) > 25)  # open on one side
    f = star_fill(ring)
    assert f[30, 30] and f[30 + 20, 30]  # centre and inside filled
    assert abs(f.sum() - np.pi * 25.5 ** 2) / (np.pi * 25.5 ** 2) < 0.08


def test_surface_from_open_patches_is_closed_and_right_size():
    P = _cylinder_patches()
    V, T = surface_from_points(P)
    e = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), axis=1)
    _, c = np.unique(e, axis=0, return_counts=True)
    assert (c == 2).all()  # closed, manifold
    m = Mesh(V, T)
    loops = [L for L in _loops_at(m, 200.0) if L[0] > 500]
    assert len(loops) == 1  # one loop, slit closed, no doubled pieces
    area = loops[0][0]
    true = np.pi * 120.75 ** 2
    assert abs(area - true) / true < 0.08  # about half a voxel outside


def _cylinder_patch_mesh(R=120.0, h=400.0, gap_deg=40.0, step=4.0):
    """An open cylinder patch with a vertical slit, as triangles wound so that
    their normals point outward, like a raw scanner patch."""
    angs = np.radians(np.arange(gap_deg / 2, 360 - gap_deg / 2 + 1e-9, step / R * 180 / np.pi))
    zs = np.arange(0, h + 1e-9, step)
    V = np.array([(R * np.cos(a), R * np.sin(a), z) for z in zs for a in angs])
    na = len(angs)
    T = []
    for i in range(len(zs) - 1):
        for j in range(na - 1):
            a, b, c, d = i * na + j, i * na + j + 1, (i + 1) * na + j, (i + 1) * na + j + 1
            T += [(a, b, d), (a, d, c)]  # counter-clockwise seen from outside
    return V, np.array(T)


def test_poisson_fit_closes_a_slit_and_keeps_size():
    import pytest
    pytest.importorskip("open3d")
    from ssm.rawscan import surface_poisson
    V, F = _cylinder_patch_mesh()
    W, T = surface_poisson(V, F, depth=8, down=0)
    loops = [L for L in _loops_at(Mesh(W, T), 200.0) if L[0] > 500]
    assert len(loops) == 1  # the slit is bridged
    true = np.pi * 120.0 ** 2
    assert abs(loops[0][0] - true) / true < 0.05
