"""Loading the IEEE IC 3DBP body scans (Dec 2026).

Each device writes OBJ files in its own units and axes. load_scan returns a
triangle Mesh in our convention: mm, Z up (feet at z=0), X across the body,
Y front-back, centred on the trunk. The front direction is not checked, so
signs of the angles are not comparable across devices; repeatability uses
only differences between repeat scans of the same person on the same device.
"""
import os
import re

import numpy as np

from .geometry import Mesh

# device folder prefix -> (scale to mm, matrix taking (x, y, z) to ours)
_YUP = np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])  # (x, -z, y)
DEVICES = {
    "3DLOOK": (1.0, _YUP),
    "3Davatarbody": (1.0, _YUP),
    "MOVE4D": (1.0, _YUP),
    "PortalMX": (1.0, _YUP),
    "SS20": (1.0, _YUP),
    "SS@Home": (1.0, _YUP),
    "Vitus": (1000.0, np.array([[0, 0, 1.0], [0, -1.0, 0], [1.0, 0, 0]])),  # (z, -y, x)
    "eM+": (10.0, np.array([[0, 1.0, 0], [-1.0, 0, 0], [0, 0, 1.0]])),  # (y, -x, z)
}
KIND = {"3DLOOK": "phone app", "3Davatarbody": "phone app", "SS@Home": "phone app", "eM+": "phone app",
        "MOVE4D": "scanner", "PortalMX": "scanner", "SS20": "scanner", "Vitus": "scanner"}


# devices whose files are raw, overlapping sensor patches (see ssm/rawscan.py)
RAW = {"Vitus"}
# rebuild options; empty = the defaults used for the Vitus run of 13 Dec 2026
# (B12; the tighter test also used close_r=1, slice_r=1, fill_pockets=True
# and a looser star-fill rule, see SPEC)
REBUILD = {}
# "voxel" (B12, own code) or "poisson" (B13, needs the open3d package)
METHOD = "voxel"
DENSIFY = set()  # rebuilt devices whose meshes are too sparse to use the vertices alone


def device_of(folder):
    return os.path.basename(folder.rstrip("/")).split("_")[0]


def read_obj(path):
    """Vertices (n, 3) and triangles (m, 3), 0-based; polygons are fanned."""
    V, F = [], []
    with open(path, "rb") as fh:
        for line in fh:
            if line.startswith(b"v "):
                p = line.split()
                V.append((float(p[1]), float(p[2]), float(p[3])))
            elif line.startswith(b"f "):
                ids = [int(w.split(b"/")[0]) for w in line.split()[1:]]
                for k in range(1, len(ids) - 1):
                    F.append((ids[0], ids[k], ids[k + 1]))
    V = np.asarray(V, float)
    F = np.asarray(F, np.int64)
    F = np.where(F < 0, F + len(V), F - 1)  # OBJ allows negative indices
    return V, F


def load_scan(path, device):
    scale, R = DEVICES[device]
    V, F = read_obj(path)
    V = (V @ R.T) * scale
    if device in RAW:
        # raw sensor patches, not one surface: rebuild a closed one (B12)
        if METHOD == "poisson":
            from .rawscan import surface_poisson
            V, F = surface_poisson(V, F)
        else:
            from .rawscan import surface_from_points
            # Vitus patch vertices are dense (median edge 3.8 mm) and are used as
            # they are; a sparser mesh (DENSIFY) is first spread over its triangles
            V, F = surface_from_points(V, F=F if device in DENSIFY else None, **REBUILD)
    # keep only faces used once each; drop vertices no face uses
    used = np.unique(F)
    remap = -np.ones(len(V), np.int64)
    remap[used] = np.arange(len(used))
    V, F = V[used], remap[F]
    V[:, 2] -= V[:, 2].min()
    H = V[:, 2].max()
    # centre on the trunk: the largest loop at a few heights near mid-trunk
    m = Mesh(V, F)
    cs = []
    for f in (0.55, 0.6, 0.65):
        loops = m.section_loops(np.array([0, 0, f * H]), np.array([0, 0, 1.0]))
        if loops:
            L = max(loops, key=lambda L: abs(_area(L[:, :2])))
            cs.append(L[:, :2].mean(axis=0))
    c = np.median(cs, axis=0) if cs else np.median(V[:, :2], axis=0)
    V[:, :2] -= c
    return Mesh(V, F)


def _area(uv):
    x, y = uv[:, 0], uv[:, 1]
    return 0.5 * (x @ np.roll(y, -1) - y @ np.roll(x, -1))


_NAME = re.compile(r"^(?P<subj>.+?)_(?P<rep>R\d+(?:S\d+)?)_")


def scan_index(device_dir):
    """{subject: {repeat: path}} for one device folder."""
    out = {}
    for f in sorted(os.listdir(device_dir)):
        if not f.lower().endswith(".obj"):
            continue
        m = _NAME.match(f)
        if m:
            out.setdefault(m["subj"], {})[m["rep"]] = os.path.join(device_dir, f)
    return out

