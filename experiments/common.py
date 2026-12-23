"""Shared helpers for the experiment scripts."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
RESULTS = os.path.join(ROOT, "results", "v2")
os.makedirs(RESULTS, exist_ok=True)

import matplotlib  # noqa: E402

matplotlib.use("Agg")


def save_json(name, obj):
    def conv(o):
        import numpy as np
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        raise TypeError(type(o))
    with open(os.path.join(RESULTS, name), "w") as f:
        json.dump(obj, f, indent=1, default=conv)


def save_csv(name, header, rows):
    import csv
    with open(os.path.join(RESULTS, name), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
