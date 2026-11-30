"""P3 second-model replication v5.1 (Qwen2.5-7B-Instruct): registered principle tests (design 00_研究計画/34_… §5.2-§5.3).
Run after the v4.1-style verdict (p3k_v4_predict.py --phase final via p3q_predict.py). CPU only.

y(U) = prediction score of subspace U on the fresh tasks: per task, mean over the 3 anchor sets of Fisher z of
       corr(prediction, measured) on the main targets; then V and N means averaged with equal weight.
x(U) = capture of the training-task gradients (same definition and data as p3k_v4_freeze.py).

C2 (primary):   Delta_fit = mean_y(fit-matched 200) - mean_y(random 1000); V/N-stratified task bootstrap
                (B 2000, seed 20261218); pass if the 95% CI lower bound > 0. Strong-effect criterion (reported only):
                mean_y(fit-matched) > 95th percentile of y(random).
C1 (secondary): Spearman(x, y) within the random subspaces; double bootstrap (tasks V/N-stratified + random subspaces
                with replacement; B 2000, seed 20261219); pass if the 95% CI lower bound > 0.
C3 (descriptive): percentile of F among the fit-matched subspaces.
F > dirPC2 (secondary): dirPC2 = top-2 left singular vectors of D_A (no gradients); boot_p of p3k_v4_predict.
Measurement diagnostics (not used for any decision): even/odd reliability and tau, effect spread, anchor conditioning.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from p3k_common import captured, top_k
from p3k_v4_explore_fit_vs_prediction import training_gradients
from p3k_v4_predict import boot_p, predict, zcorr

B, SEED_C2, SEED_C1, SEED_PC = 2000, 20261218, 20261219, 20261220


def ranks(a: np.ndarray) -> np.ndarray:
    return np.argsort(np.argsort(a, kind="stable"), kind="stable").astype(float)


def spearman(x, y) -> float:
    return float(np.corrcoef(ranks(x), ranks(y))[0, 1])


def main():
    ap = argparse.ArgumentParser()
    for k in ("grad_dir", "dirs", "plan3", "eligible3", "frozen", "eff_dir", "out"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--selftest_shuffle", action="store_true", help="shuffle effects across directions (null check)")
    a = ap.parse_args()
    fz = Path(a.frozen)
    fr = dict(np.load(fz / "frozen_v4.npz"))
    meta = json.load(open(fz / "frozen_v4.json"))
    P = json.load(open(fz / "predictions_v4.json"))
    _, C_all, _, _, DA = training_gradients(a)
    assert np.allclose(DA, fr["DA"], atol=1e-5), "DA differs from the frozen file"
    assert abs(captured(fr["U_F"], C_all) - meta["train_capture"]["F"]) < 1e-6, "training capture of F differs"
    nd = DA.shape[1]

    tasks = P["valid"]
    Y, halves = {}, {}
    rng0 = np.random.default_rng(0)
    for t in tasks:
        y, ye, yo = np.full(nd, np.nan), np.full(nd, np.nan), np.full(nd, np.nan)
        for m in "AB":
            j = json.load(open(Path(a.eff_dir) / f"eff_{t}_{m}.json"))
            y[j["dir_index"]], ye[j["dir_index"]], yo[j["dir_index"]] = j["y"], j["y_even"], j["y_odd"]
        assert not np.isnan(y).any(), t
        if a.selftest_shuffle:
            y = rng0.permutation(y)
        Y[t], halves[t] = y, (ye, yo)
    sets = {t: [np.array(s, int) for s in meta["anchors"][t]["sets"]] for t in tasks}
    tm = {t: np.array(P["pred"][t]["targets_main"], int) for t in tasks}
    isV = np.array([t[0] == "V" for t in tasks])

    def zrow(U) -> np.ndarray:   # per-task z (n_tasks,)
        return np.array([np.mean([zcorr(predict(DA, U, s, Y[t][s], tm[t]), Y[t][tm[t]]) for s in sets[t]])
                         for t in tasks])

    Zr = np.stack([zrow(U) for U in fr["rand"]])          # 1000 x n_tasks
    Zf = np.stack([zrow(U) for U in fr["fitm"]])          # 200 x n_tasks
    xr = np.array([captured(U, C_all) for U in fr["rand"]])
    xf = np.array([captured(U, C_all) for U in fr["fitm"]])
    named = {nm[2:]: fr[nm] for nm in fr if nm.startswith("U_")}
    named["dirPC2"] = top_k(DA, 2)
    Zn = {nm: zrow(U) for nm, U in named.items()}
    xn = {nm: captured(U, C_all) for nm, U in named.items()}
    score = lambda Z: (Z[..., isV].mean(-1) + Z[..., ~isV].mean(-1)) / 2

    yr, yf = score(Zr), score(Zf)
    yn = {nm: float(score(z)) for nm, z in Zn.items()}
    iV, iN = np.where(isV)[0], np.where(~isV)[0]

    # C2
    r2 = np.random.default_rng(SEED_C2)
    d_obs = float(yf.mean() - yr.mean())
    d_b = np.empty(B)
    for b in range(B):
        idx = np.r_[r2.choice(iV, len(iV)), r2.choice(iN, len(iN))]
        m = isV[idx]
        yrb = (Zr[:, idx[m]].mean(1) + Zr[:, idx[~m]].mean(1)) / 2
        yfb = (Zf[:, idx[m]].mean(1) + Zf[:, idx[~m]].mean(1)) / 2
        d_b[b] = yfb.mean() - yrb.mean()
    c2 = {"delta_fit": d_obs, "ci95": [float(np.quantile(d_b, .025)), float(np.quantile(d_b, .975))],
          "pass": bool(np.quantile(d_b, .025) > 0),
          "strong": {"fitm_mean_y": float(yf.mean()), "rand_q95_y": float(np.quantile(yr, .95)),
                     "pass": bool(yf.mean() > np.quantile(yr, .95))},
          "rand_mean_y": float(yr.mean())}

    # C1
    r1 = np.random.default_rng(SEED_C1)
    rho_obs = spearman(xr, yr)
    rho_b = np.empty(B)
    for b in range(B):
        idx = np.r_[r1.choice(iV, len(iV)), r1.choice(iN, len(iN))]
        m = isV[idx]
        k = r1.integers(0, len(xr), len(xr))
        yb = (Zr[k][:, idx[m]].mean(1) + Zr[k][:, idx[~m]].mean(1)) / 2
        rho_b[b] = spearman(xr[k], yb)
    c1 = {"spearman": rho_obs, "ci95": [float(np.quantile(rho_b, .025)), float(np.quantile(rho_b, .975))],
          "pass": bool(np.quantile(rho_b, .025) > 0), "x_range_rand": [float(xr.min()), float(xr.max())]}

    # C3
    c3 = {"F_y": yn["F"], "F_percentile_in_fitm": float(np.mean(yf < yn["F"])) * 100,
          "fitm_y_range": [float(yf.min()), float(yf.max())], "fitm_x_range": [float(xf.min()), float(xf.max())],
          "not_exceptional": bool(5 <= np.mean(yf < yn["F"]) * 100 <= 95)}

    # F > dirPC2 (same statistic as the primary contrasts)
    pc = boot_p({t: float(Zn["F"][i] - Zn["dirPC2"][i]) for i, t in enumerate(tasks)}, np.random.default_rng(SEED_PC))
    pc["pass"] = bool(pc["p_one_sided"] < 0.05)

    # descriptive: line over random + fit-matched, residuals of named candidates
    xa, ya = np.r_[xr, xf], np.r_[yr, yf]
    b1, b0 = np.polyfit(xa, ya, 1)
    sd = float((ya - (b0 + b1 * xa)).std(ddof=2))
    line = {"b0": float(b0), "b1": float(b1), "r_pearson": float(np.corrcoef(xa, ya)[0, 1]), "resid_sd": sd,
            "resid_z": {nm: float((yn[nm] - (b0 + b1 * xn[nm])) / sd) for nm in named}}

    # common profile (same kind, leave-one-out, 1 coefficient), descriptive
    cp = []
    for i, t in enumerate(tasks):
        prof = np.mean([Y[s] / np.std(Y[s]) for s in tasks if s != t and s[0] == t[0]], 0)
        zs = []
        for s in sets[t]:
            c = np.linalg.lstsq(prof[s][:, None], Y[t][s], rcond=None)[0][0]
            zs.append(zcorr(prof[tm[t]] * c, Y[t][tm[t]]))
        cp.append(np.mean(zs))
    cp = np.array(cp)

    # measurement diagnostics (not used for any decision)
    diag = {}
    for t in tasks:
        ye, yo = halves[t]
        nv = np.var(ye - yo, ddof=1) / 4
        cond = lambda U: float(np.median([np.linalg.cond(DA[:, s].T @ U) for s in sets[t]]))
        diag[t] = {"r_even_odd": float(np.corrcoef(ye, yo)[0, 1]),
                   "tau": float(np.sqrt(nv / max(np.var(Y[t], ddof=1) - nv, 1e-12))),
                   "effect_sd": float(np.std(Y[t], ddof=1)),
                   "cond_F": cond(fr["U_F"]), "cond_H_VA_sun": cond(fr["U_H_VA_sun"]),
                   "cond_rand_median": float(np.median([cond(U) for U in fr["rand"][:50]]))}
    agg = {k: float(np.median([d[k] for d in diag.values()])) for k in next(iter(diag.values()))}

    principle = "REPLICATED" if c2["pass"] else "NOT_CONFIRMED"
    out = {"design": "00_研究計画/34_第二モデル再現設計_Qwen_v5.1_20261130.md §5.2-§5.3",
           "n_tasks": len(tasks), "n_V": int(isV.sum()), "n_N": int((~isV).sum()),
           "principle": principle, "C2": c2, "C1": c1, "C3": c3, "F_vs_dirPC2": pc,
           "y_named": yn, "x_named": xn, "line_descriptive": line,
           "common_profile_descriptive": {"V": float(cp[isV].mean()), "N": float(cp[~isV].mean()),
                                          "S": float((cp[isV].mean() + cp[~isV].mean()) / 2)},
           "diagnostics_median": agg, "diagnostics_per_task": diag,
           "rows": {"x_rand": xr.tolist(), "y_rand": yr.tolist(), "x_fitm": xf.tolist(), "y_fitm": yf.tolist()},
           "selftest_shuffle": bool(a.selftest_shuffle)}
    Path(a.out).write_text(json.dumps(out, indent=1, default=float))
    print(principle, json.dumps({k: out[k] for k in ("C2", "C1", "C3", "F_vs_dirPC2")}, default=float)[:2500])


if __name__ == "__main__":
    main()
