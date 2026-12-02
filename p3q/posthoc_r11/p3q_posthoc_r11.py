"""P3 post-hoc analyses requested by external review 11 (not preregistered; descriptive / exploratory). CPU only.
Run once per model (Llama v4.1, Qwen v5.1) on the published files.

(1) C2 and C1 within V tasks only and within N tasks only (same statistics as p3q_principle.py, bootstrap within kind).
    x = training-gradient capture of all training tasks (as registered); x_kind (capture of same-kind training
    gradients) is reported as a sensitivity check.
(2) Two-factor description over the random + fit-matched subspaces:
    x_grad = captured(U, C_all), x_dir = captured(U, D_A) (share of the steering-direction set's geometry in U).
    y ~ spline(x_grad) [+ x_dir]; R^2, partial R^2 of x_dir, bootstrap CI of the x_dir slope (subspaces resampled);
    residuals of named candidates under the one- and two-factor fits.
(3) Dynamic-range diagnostics by kind: effect SD, even/odd reliability, signal SD, and the reliability ceiling of
    the prediction correlation (sqrt of the Spearman-Brown reliability of the target effects).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from p3k_common import captured, top_k
from p3k_v4_explore_fit_vs_prediction import training_gradients
from p3k_v4_predict import predict, zcorr

B, SEED_C2, SEED_C1, SEED_2F = 2000, 20261218, 20261219, 20261221


def ranks(a):
    return np.argsort(np.argsort(a, kind="stable"), kind="stable").astype(float)


def spearman(x, y):
    return float(np.corrcoef(ranks(x), ranks(y))[0, 1])


def spline_basis(x, knots):
    """Truncated-power cubic spline basis (without intercept)."""
    cols = [x, x ** 2, x ** 3] + [np.clip(x - k, 0, None) ** 3 for k in knots]
    return np.stack(cols, 1)


def ols(X, y):
    X1 = np.c_[np.ones(len(y)), X]
    b = np.linalg.lstsq(X1, y, rcond=None)[0]
    r = y - X1 @ b
    return b, r, 1 - r.var() / y.var()


def main():
    ap = argparse.ArgumentParser()
    for k in ("grad_dir", "dirs", "plan3", "eligible3", "frozen", "pred", "eff_dir", "out"):
        ap.add_argument(f"--{k}", required=True)
    a = ap.parse_args()
    fz = Path(a.frozen)
    fr = dict(np.load(fz / "frozen_v4.npz"))
    meta = json.load(open(fz / "frozen_v4.json"))
    P = json.load(open(a.pred))
    _, C_all, C_V, C_N, DA = training_gradients(a)
    assert np.allclose(DA, fr["DA"], atol=1e-5), "DA differs from the frozen file"
    assert abs(captured(fr["U_F"], C_all) - meta["train_capture"]["F"]) < 1e-6
    nd = DA.shape[1]

    tasks = P["valid"]
    Y, halves = {}, {}
    for t in tasks:
        y, ye, yo = np.full(nd, np.nan), np.full(nd, np.nan), np.full(nd, np.nan)
        for m in "AB":
            j = json.load(open(Path(a.eff_dir) / f"eff_{t}_{m}.json"))
            y[j["dir_index"]], ye[j["dir_index"]], yo[j["dir_index"]] = j["y"], j["y_even"], j["y_odd"]
        Y[t], halves[t] = y, (ye, yo)
    sets = {t: [np.array(s, int) for s in meta["anchors"][t]["sets"]] for t in tasks}
    tm = {t: np.array(P["pred"][t]["targets_main"], int) for t in tasks}
    isV = np.array([t[0] == "V" for t in tasks])

    def zrow(U):
        return np.array([np.mean([zcorr(predict(DA, U, s, Y[t][s], tm[t]), Y[t][tm[t]]) for s in sets[t]])
                         for t in tasks])

    Zr = np.stack([zrow(U) for U in fr["rand"]])
    Zf = np.stack([zrow(U) for U in fr["fitm"]])
    named = {nm[2:]: fr[nm] for nm in fr if nm.startswith("U_")}
    named["dirPC2"] = top_k(DA, 2)
    Zn = {nm: zrow(U) for nm, U in named.items()}
    Ur = list(fr["rand"]) + list(fr["fitm"])
    xg = np.array([captured(U, C_all) for U in Ur])
    xV = np.array([captured(U, C_V) for U in Ur])
    xN = np.array([captured(U, C_N) for U in Ur])
    xd = np.array([captured(U, DA) for U in Ur])
    nr = len(fr["rand"])
    score = lambda Z: (Z[..., isV].mean(-1) + Z[..., ~isV].mean(-1)) / 2
    out = {"n_tasks": len(tasks), "n_V": int(isV.sum()), "n_N": int((~isV).sum())}

    # (1) C2 / C1 within kind
    by_kind = {}
    for kind, mask, xk in (("V", isV, xV), ("N", ~isV, xN)):
        idx_k = np.where(mask)[0]
        yr, yf = Zr[:, idx_k].mean(1), Zf[:, idx_k].mean(1)
        r2 = np.random.default_rng(SEED_C2)
        d = np.empty(B)
        for b in range(B):
            i = r2.choice(idx_k, len(idx_k))
            d[b] = Zf[:, i].mean() - Zr[:, i].mean()
        r1 = np.random.default_rng(SEED_C1)
        rho = {"x_all": np.empty(B), "x_kind": np.empty(B)}
        for b in range(B):
            i = r1.choice(idx_k, len(idx_k))
            k = r1.integers(0, nr, nr)
            yb = Zr[k][:, i].mean(1)
            rho["x_all"][b] = spearman(xg[:nr][k], yb)
            rho["x_kind"][b] = spearman(xk[:nr][k], yb)
        by_kind[kind] = {
            "C2": {"delta_fit": float(yf.mean() - yr.mean()), "ci95": [float(np.quantile(d, .025)), float(np.quantile(d, .975))],
                   "ci_lower_gt0": bool(np.quantile(d, .025) > 0), "fitm_mean_y": float(yf.mean()),
                   "rand_mean_y": float(yr.mean()), "rand_q95_y": float(np.quantile(yr, .95))},
            "C1": {xn: {"spearman": spearman((xg if xn == "x_all" else xk)[:nr], yr),
                        "ci95": [float(np.quantile(v, .025)), float(np.quantile(v, .975))]} for xn, v in rho.items()},
            "y_named": {nm: float(z[idx_k].mean()) for nm, z in Zn.items()},
            "F_percentile_in_fitm": float(np.mean(yf < Zn["F"][idx_k].mean()) * 100)}
    out["by_kind"] = by_kind

    # (2) two-factor description (all tasks, registered score)
    y = np.r_[score(Zr), score(Zf)]
    knots = np.quantile(xg, [.25, .5, .75])
    X1 = spline_basis(xg, knots)
    b1, res1, R2_1 = ols(X1, y)
    X2 = np.c_[X1, xd]
    b2, res2, R2_2 = ols(X2, y)
    rng = np.random.default_rng(SEED_2F)
    slope = np.empty(B)
    for b in range(B):
        k = rng.integers(0, len(y), len(y))
        slope[b] = ols(X2[k], y[k])[0][-1]
    sd1, sd2 = res1.std(ddof=X1.shape[1] + 1), res2.std(ddof=X2.shape[1] + 1)
    resid = {}
    for nm, U in named.items():
        g, dd = captured(U, C_all), captured(U, DA)
        yn = float(score(Zn[nm]))
        p1 = b1[0] + spline_basis(np.array([g]), knots)[0] @ b1[1:]
        p2 = b2[0] + np.r_[spline_basis(np.array([g]), knots)[0], dd] @ b2[1:]
        resid[nm] = {"y": yn, "x_grad": g, "x_dir": dd, "resid_1f_sd": float((yn - p1) / sd1),
                     "resid_2f_sd": float((yn - p2) / sd2), "inside_x_dir_range": bool(xd.min() <= dd <= xd.max())}
    out["two_factor"] = {
        "R2_grad_spline": float(R2_1), "R2_grad_spline_plus_dir": float(R2_2),
        "partial_R2_dir": float((R2_2 - R2_1) / (1 - R2_1)), "slope_dir": float(b2[-1]),
        "slope_dir_ci95": [float(np.quantile(slope, .025)), float(np.quantile(slope, .975))],
        "x_dir_range": [float(xd.min()), float(xd.max())], "x_grad_range": [float(xg.min()), float(xg.max())],
        "corr_xgrad_xdir": float(np.corrcoef(xg, xd)[0, 1]),
        "within_random": {"spearman_y_xdir": spearman(xd[:nr], y[:nr]), "spearman_y_xgrad": spearman(xg[:nr], y[:nr]),
                          "partial_spearman_y_xdir_given_xgrad": None},
        "named": resid}
    # partial Spearman within random: residualize ranks
    ry, rg, rd = ranks(y[:nr]), ranks(xg[:nr]), ranks(xd[:nr])
    e = lambda v: v - np.polyval(np.polyfit(rg, v, 1), rg)
    out["two_factor"]["within_random"]["partial_spearman_y_xdir_given_xgrad"] = float(np.corrcoef(e(ry), e(rd))[0, 1])

    # (3) dynamic range by kind
    dyn = {}
    for kind, mask in (("V", isV), ("N", ~isV)):
        rows = []
        for t in np.array(tasks)[mask]:
            ye, yo = halves[t]
            r = float(np.corrcoef(ye[tm[t]], yo[tm[t]])[0, 1])
            rel = 2 * r / (1 + r) if r > 0 else 0.0
            nv = np.var(ye - yo, ddof=1) / 4
            rows.append({"effect_sd": float(np.std(Y[t], ddof=1)), "r_even_odd_targets": r, "reliability_sb": rel,
                         "signal_sd": float(np.sqrt(max(np.var(Y[t], ddof=1) - nv, 0))), "noise_sd": float(np.sqrt(nv)),
                         "ceiling_r": float(np.sqrt(rel)), "ceiling_z": float(np.arctanh(min(np.sqrt(rel), .999)))})
        dyn[kind] = {k: float(np.median([r[k] for r in rows])) for k in rows[0]}
        idx_k = np.where(mask)[0]
        dyn[kind]["F_z"] = float(Zn["F"][idx_k].mean())
        dyn[kind]["best_named_z"] = max((float(z[idx_k].mean()), nm) for nm, z in Zn.items())
    out["dynamic_range"] = dyn
    Path(a.out).write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: out[k] for k in ("by_kind", "dynamic_range")}, default=float)[:3000])
    print(json.dumps({k: v for k, v in out["two_factor"].items() if k != "named"}, default=float))
    print({nm: (round(r["resid_1f_sd"], 2), round(r["resid_2f_sd"], 2)) for nm, r in resid.items()})


if __name__ == "__main__":
    main()
