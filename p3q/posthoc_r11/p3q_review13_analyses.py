"""Exploratory analyses requested by external review 13 (2026-12-02; not preregistered). CPU only, measured effects only.

(1) Residual effect energy r_M(U) = mean_j ||D_A^T (I - U U^T) g_j||^2 / ||D_A^T g_j||^2 over training gradients, the
    quantity that Proposition 1 bounds directly (it is not 1 - x_M in general). Spearman with the prediction score
    within random subspaces, spline R^2 over random + fit-matched subspaces, and values for named candidates.
(2) Leave-one-domain-out: for each of the six domains d, F_{-d} = top-2 of the training gradients outside domain d,
    used to predict the test tasks of domain d with the frozen anchor sets and targets. Compared with F (all training
    domains) and the primary human candidate on the same tasks; task bootstrap stratified by V/N (B 2000, seed fixed).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from p3k_common import top_k
from p3k_v4_explore_fit_vs_prediction import training_gradients
from p3k_v4_predict import predict, zcorr

B, SEED = 2000, 20261222


def ranks(a):
    return np.argsort(np.argsort(a, kind="stable"), kind="stable").astype(float)


def spearman(x, y):
    return float(np.corrcoef(ranks(x), ranks(y))[0, 1])


def spline_R2(x, y):
    knots = np.quantile(x, [.25, .5, .75])
    X = np.c_[np.ones(len(x)), x, x ** 2, x ** 3] + 0
    X = np.c_[X, np.stack([np.clip(x - k, 0, None) ** 3 for k in knots], 1)]
    r = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    return float(1 - r.var() / y.var())


def r_metric(U, C, DA):
    E = DA.T @ C
    R = DA.T @ (C - U @ (U.T @ C))
    return float(np.mean(np.sum(R ** 2, 0) / np.sum(E ** 2, 0)))


def main():
    ap = argparse.ArgumentParser()
    for k in ("grad_dir", "dirs", "plan3", "eligible3", "plan4", "frozen", "pred", "eff_dir", "principle", "out"):
        ap.add_argument(f"--{k}", required=True)
    a = ap.parse_args()
    fr = dict(np.load(Path(a.frozen) / "frozen_v4.npz"))
    meta = json.load(open(Path(a.frozen) / "frozen_v4.json"))
    P = json.load(open(a.pred))
    pr = json.load(open(a.principle))
    valid3, C, _, _, DA = training_gradients(a)
    assert np.allclose(DA, fr["DA"], atol=1e-5)
    plan3, plan4 = json.load(open(a.plan3)), json.load(open(a.plan4))
    out = {}

    # (1) residual effect energy
    U_all = list(fr["rand"]) + list(fr["fitm"])
    nr = len(fr["rand"])
    y = np.r_[pr["rows"]["y_rand"], pr["rows"]["y_fitm"]]
    rM = np.array([r_metric(U, C, DA) for U in U_all])
    named = {nm[2:]: fr[nm] for nm in fr if nm.startswith("U_")}
    named["dirPC2"] = top_k(DA, 2)
    out["r_M"] = {"within_random_spearman_with_S": spearman(rM[:nr], y[:nr]),
                  "spline_R2_rand_plus_fitm": spline_R2(rM, y), "range": [float(rM.min()), float(rM.max())],
                  "named": {nm: {"r_M": r_metric(U, C, DA), "y": pr["y_named"].get(nm)} for nm, U in named.items()
                            if nm in pr["y_named"]}}
    out["r_M"]["named_spearman_with_S"] = spearman(
        np.array([v["r_M"] for v in out["r_M"]["named"].values()]), np.array([v["y"] for v in out["r_M"]["named"].values()]))

    # (2) leave-one-domain-out
    nd = DA.shape[1]
    tasks = P["valid"]
    Y = {}
    for t in tasks:
        yy = np.full(nd, np.nan)
        for m in "AB":
            j = json.load(open(Path(a.eff_dir) / f"eff_{t}_{m}.json"))
            yy[j["dir_index"]] = j["y"]
        Y[t] = yy
    sets = {t: [np.array(s, int) for s in meta["anchors"][t]["sets"]] for t in tasks}
    tm = {t: np.array(P["pred"][t]["targets_main"], int) for t in tasks}
    z = lambda U, t: float(np.mean([zcorr(predict(DA, U, s, Y[t][s], tm[t]), Y[t][tm[t]]) for s in sets[t]]))
    cond = lambda U, t: float(np.median([np.linalg.cond(DA[:, s].T @ U) for s in sets[t]]))
    rows = []
    for d in sorted({plan4[t]["domain"] for t in tasks}):
        keep = [i for i, t in enumerate(valid3) if plan3[t]["domain"] != d]
        F_d = top_k(C[:, keep], 2)
        for t in tasks:
            if plan4[t]["domain"] != d:
                continue
            rows.append({"task": t, "domain": d, "n_train_used": len(keep), "z_F_minus_d": z(F_d, t),
                         "z_F": z(fr["U_F"], t), "z_H_VA_sun": z(fr["U_H_VA_sun"], t), "cond_F_minus_d": cond(F_d, t)})
    isV = np.array([r["task"][0] == "V" for r in rows])
    S = lambda v: float((v[isV].mean() + v[~isV].mean()) / 2)
    cols = {k: np.array([r[k] for r in rows]) for k in ("z_F_minus_d", "z_F", "z_H_VA_sun")}
    rng = np.random.default_rng(SEED)
    iV, iN = np.where(isV)[0], np.where(~isV)[0]

    def boot(diff):
        b = np.empty(B)
        for k in range(B):
            idx = np.r_[rng.choice(iV, len(iV)), rng.choice(iN, len(iN))]
            m = isV[idx]
            b[k] = (diff[idx[m]].mean() + diff[idx[~m]].mean()) / 2
        return {"S": S(diff), "ci95": [float(np.quantile(b, .025)), float(np.quantile(b, .975))],
                "p_one_sided": float(np.mean(b <= 0))}

    out["lodo"] = {"S": {k: S(v) for k, v in cols.items()},
                   "F_minus_d_vs_H_VA_sun": boot(cols["z_F_minus_d"] - cols["z_H_VA_sun"]),
                   "F_minus_d_vs_F": boot(cols["z_F_minus_d"] - cols["z_F"]),
                   "by_kind": {k: {c: float(v[isV if k == "V" else ~isV].mean()) for c, v in cols.items()} for k in "VN"},
                   "cond_median": float(np.median([r["cond_F_minus_d"] for r in rows])), "rows": rows}
    Path(a.out).write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({"r_M": {k: v for k, v in out["r_M"].items() if k != "named"},
                      "lodo": {k: v for k, v in out["lodo"].items() if k != "rows"}}, default=float, indent=1))


if __name__ == "__main__":
    main()
