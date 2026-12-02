"""Exploratory check of a first-order account (not preregistered; 2026-12-02). CPU only, published files only.

First-order model: y_t(d_i) ~= alpha * d_i^T g_t, i.e. y_t = alpha * D_A^T c_t in direction-set coordinates. The
anchor fit with U recovers the component of c_t in U; the error on target directions is driven by D_A^T w_t, where
w_t is the part of c_t outside U. Prediction quality should therefore track the share of the *effect* variance that
U captures, i.e. gradient capture measured in the metric M = D_A D_A^T:

    x_M(U) = mean_t || D_A^T P_U c_t ||^2 / || D_A^T c_t ||^2       (P_U = U U^T, c_t = training gradients)

x_M reduces to x_grad when D_A D_A^T is isotropic, and is maximized by the top eigenvectors of M (direction geometry,
dirPC2) when the gradients are isotropic. Reported: Spearman(y, x) within random subspaces for x_grad, x_dir, x_M;
R^2 of a cubic spline in each x over random + fit-matched subspaces; x_M and y of the named candidates, with the
residual from the spline fit in x_M (flagged when outside the fitted x_M range).
y comes from the published p3q_principle.json rows (same order as frozen rand / fitm), so no effect is recomputed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from p3k_common import captured, top_k
from p3k_v4_explore_fit_vs_prediction import training_gradients


def ranks(a):
    return np.argsort(np.argsort(a, kind="stable"), kind="stable").astype(float)


def spearman(x, y):
    return float(np.corrcoef(ranks(x), ranks(y))[0, 1])


def spline_fit(x, y):
    knots = np.quantile(x, [.25, .5, .75])
    B = lambda v: np.stack([v, v ** 2, v ** 3] + [np.clip(v - k, 0, None) ** 3 for k in knots], 1)
    X = np.c_[np.ones(len(x)), B(x)]
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    r = y - X @ b
    sd = r.std(ddof=X.shape[1])
    return float(1 - r.var() / y.var()), (lambda v: float(np.r_[1, B(np.array([v]))[0]] @ b)), sd


def x_metric(U, C, DA):
    E = DA.T @ C                      # effects of all directions under the first-order model (n x N)
    EU = DA.T @ (U @ (U.T @ C))
    return float(np.mean(np.sum(EU ** 2, 0) / np.sum(E ** 2, 0)))


def main():
    ap = argparse.ArgumentParser()
    for k in ("grad_dir", "dirs", "plan3", "eligible3", "frozen", "principle", "out"):
        ap.add_argument(f"--{k}", required=True)
    a = ap.parse_args()
    fr = dict(np.load(Path(a.frozen) / "frozen_v4.npz"))
    pr = json.load(open(a.principle))
    _, C, _, _, DA = training_gradients(a)
    assert np.allclose(DA, fr["DA"], atol=1e-5)
    U_all = list(fr["rand"]) + list(fr["fitm"])
    nr = len(fr["rand"])
    y = np.r_[pr["rows"]["y_rand"], pr["rows"]["y_fitm"]]
    assert np.allclose(pr["rows"]["x_rand"], [captured(U, C) for U in fr["rand"]], atol=1e-8), "row order differs"
    X = {"x_grad": np.array([captured(U, C) for U in U_all]),
         "x_dir": np.array([captured(U, DA) for U in U_all]),
         "x_M": np.array([x_metric(U, C, DA) for U in U_all])}
    out = {"within_random_spearman": {k: spearman(v[:nr], y[:nr]) for k, v in X.items()},
           "spline_R2_rand_plus_fitm": {}, "ranges": {k: [float(v.min()), float(v.max())] for k, v in X.items()}}
    fits = {}
    for k, v in X.items():
        R2, f, sd = spline_fit(v, y)
        out["spline_R2_rand_plus_fitm"][k] = R2
        fits[k] = (f, sd)
    named = {nm[2:]: fr[nm] for nm in fr if nm.startswith("U_")}
    named["dirPC2"] = top_k(DA, 2)
    f, sd = fits["x_M"]
    lo, hi = out["ranges"]["x_M"]
    out["named"] = {}
    for nm, U in named.items():
        if nm not in pr["y_named"]:
            continue
        xm = x_metric(U, C, DA)
        out["named"][nm] = {"y": pr["y_named"][nm], "x_grad": captured(U, C), "x_dir": captured(U, DA), "x_M": xm,
                            "resid_xM_sd": (pr["y_named"][nm] - f(xm)) / sd, "inside_xM_range": bool(lo <= xm <= hi)}
    xs = np.array([r["x_M"] for r in out["named"].values()])
    ys = np.array([r["y"] for r in out["named"].values()])
    out["named_spearman_y_xM"] = spearman(xs, ys)
    out["named_spearman_y_xgrad"] = spearman(np.array([r["x_grad"] for r in out["named"].values()]), ys)
    out["rows"] = {k: v.tolist() for k, v in X.items()}
    out["rows"]["y"] = y.tolist()
    out["rows"]["n_rand"] = nr
    Path(a.out).write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: out[k] for k in ("within_random_spearman", "spline_R2_rand_plus_fitm", "ranges",
                                         "named_spearman_y_xM", "named_spearman_y_xgrad")}, default=float))
    print({nm: (round(r["y"], 3), round(r["x_grad"], 3), round(r["x_M"], 3), round(r["resid_xM_sd"], 2), r["inside_xM_range"])
           for nm, r in out["named"].items()})


if __name__ == "__main__":
    main()
