"""Shape-context matching error between a section f and its spline S_k.

Thesis mapping: Sec. 3.5.2 and 4.2.3, eqs. 25-26 (Ch. 3) / 6-7 (Ch. 4):
5 log-distance x 12 angle bins (S = 60), maximal diameter as the radial upper
bound, chi-square point cost, and the mean of row minima of the c x c cost
matrix. A bipartite (Hungarian) variant is offered because the text also calls
the result a "bipartite match" (D8).
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from .geometry import maximal_diameter, resample_closed

N_R, N_THETA = 5, 12


def shape_contexts(P, r_max, n_r=N_R, n_theta=N_THETA):
    """Normalised log-polar histograms (len(P) x n_r*n_theta).

    Radial edges r_max * 2**[-n_r .. 0] (lower bound inferred, D8); points
    nearer than r_max/2**n_r fall in the first ring.
    """
    P = np.asarray(P, float)
    d = P[None, :, :] - P[:, None, :]
    r = np.linalg.norm(d, axis=2)
    th = np.mod(np.arctan2(d[..., 1], d[..., 0]), 2 * np.pi)
    edges = r_max * 2.0 ** np.arange(-n_r + 1, 1)  # n_r upper edges
    rb = np.searchsorted(edges, r, side="left")
    tb = np.minimum((th / (2 * np.pi) * n_theta).astype(int), n_theta - 1)
    n = len(P)
    H = np.zeros((n, n_r * n_theta))
    mask = (~np.eye(n, dtype=bool)) & (rb < n_r)
    rows = np.repeat(np.arange(n)[:, None], n, axis=1)[mask]
    bins = (rb * n_theta + tb)[mask]
    np.add.at(H, (rows, bins), 1.0)
    H /= np.maximum(H.sum(axis=1, keepdims=True), 1.0)
    return H


def chi2_cost(H1, H2):
    a, b = H1[:, None, :], H2[None, :, :]
    s = a + b
    with np.errstate(invalid="ignore", divide="ignore"):
        c = np.where(s > 0, (a - b) ** 2 / s, 0.0)
    return 0.5 * c.sum(axis=2)


def shape_matching_error(f_uv, s_uv, c, method="rowmin"):
    """epsilon_sc between section f and fitted curve S_k using c points each.

    Both curves are resampled to c points equally spaced in arc length (D8; the
    thesis picks c points of f at random, which makes the score noisy).
    """
    f = resample_closed(np.asarray(f_uv, float), c)
    s = resample_closed(np.asarray(s_uv, float), c)
    r_max = maximal_diameter(f)
    C = chi2_cost(shape_contexts(f, r_max), shape_contexts(s, r_max))
    if method == "rowmin":
        return float(C.min(axis=1).mean())
    if method == "hungarian":
        r, k = linear_sum_assignment(C)
        return float(C[r, k].mean())
    raise ValueError(method)
