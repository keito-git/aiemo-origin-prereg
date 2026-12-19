#!/usr/bin/env python3
"""
explore_v7_review.py - exploratory analyses requested by the external review of the P4 manuscript (2026-12-19).
NOT preregistered. Uses only the full-data figure exports (confirm_v7_figdata_<model>.json) and the
preregistered summaries (confirm_v7_summary_<model>.json); no new model runs.

A. Out-of-sample R^2 of the calibrated prediction for emotion directions (and held-out bank labels).
B. Split of each weight change into a gain part along beta and a part orthogonal to beta.
C. Valence grouping of the emotion residuals (GoEmotions sentiment groups, Demszky et al. 2020):
   C1 share of residual variance explained by the group means,
   C2 leave-one-emotion-out prediction of a residual from the other emotions of its group,
       on full data and across text halves (learn on half A of the others, test on half B of the target),
       with a permutation null that shuffles the group labels.
D. Model x valence interaction between Gemma and Llama (and Mistral) per attribute, with a bootstrap over emotions.
Usage: python explore_v7_review.py <results_dir>   -> writes <results_dir>/explore_v7_review.json
"""
from __future__ import annotations

import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

V4 = ["V", "C", "D", "G"]
MODELS = ["gemma", "mistral", "llama"]
POS = ["admiration", "amusement", "approval", "caring", "excitement", "gratitude", "joy", "love", "optimism"]
NEG = ["anger", "annoyance", "disappointment", "disapproval", "disgust", "fear", "sadness"]
AMB = ["confusion", "curiosity", "realization", "surprise"]
GROUP = {**{e: "pos" for e in POS}, **{e: "neg" for e in NEG}, **{e: "amb" for e in AMB}}
RNG = np.random.default_rng(20261219)
N_PERM, N_BOOT = 10000, 10000


def r2(y: np.ndarray, yhat: np.ndarray) -> float:
    return float(1 - np.sum((y - yhat) ** 2) / np.sum((y - y.mean(0)) ** 2))


def loo_group_pred(R: np.ndarray, groups: list[str], src: np.ndarray | None = None) -> np.ndarray:
    """Predict row i by the mean of rows j != i with the same group (rows taken from src if given)."""
    src = R if src is None else src
    out = np.zeros_like(R)
    g = np.array(groups)
    for i in range(len(R)):
        m = (g == g[i]) & (np.arange(len(R)) != i)
        out[i] = src[m].mean(0)
    return out


def main() -> None:
    rdir = Path(sys.argv[1])
    res: dict = {}
    resid_by_model = {}
    for key in MODELS:
        d = json.loads((rdir / f"confirm_v7_figdata_{key}.json").read_text())
        summ = json.loads((rdir / f"confirm_v7_summary_{key}.json").read_text())[key]
        sd = np.array(d["sd_bank"])
        beta = np.array([summ["gates"]["beta0"][v] for v in V4])
        fam = {f: d["families"][f] for f in ("emotion", "subreddit", "20ng")}
        th = {f: np.array([r["theta"] for r in rows]) for f, rows in fam.items()}
        pr = {f: np.array([r["pred"] for r in rows]) for f, rows in fam.items()}
        out: dict = {}
        # A. out-of-sample R^2 per attribute and pooled in SD units
        for f in fam:
            out[f"R2_{f}"] = {v: r2(th[f][:, j], pr[f][:, j]) for j, v in enumerate(V4)}
            out[f"R2_{f}"]["pooled_sd"] = r2((th[f] / sd).ravel(), (pr[f] / sd).ravel())
        # B. gain along beta vs orthogonal part (both in SD units of the bank)
        bb = beta @ beta
        for f in fam:
            k_t, k_p = th[f] @ beta / bb, pr[f] @ beta / bb
            o_t, o_p = th[f] - np.outer(k_t, beta), pr[f] - np.outer(k_p, beta)
            out[f"gain_{f}"] = {"r2_gain": r2(k_t, k_p), "mean_gain": float(k_t.mean()),
                                "mse_gain_sd": float(np.mean(((k_t - k_p)[:, None] * beta / sd) ** 2)),
                                "mse_orth_sd": float(np.mean(((o_t - o_p) / sd) ** 2))}
        # C. valence grouping of emotion residuals
        labels = [r["label"] for r in fam["emotion"]]
        groups = [GROUP[e] for e in labels]
        R = np.array([r["std_resid"] for r in fam["emotion"]])
        resid_by_model[key] = (labels, R)
        gm = np.array([R[np.array(groups) == GROUP[e]].mean(0) for e in labels])
        out["C1_group_r2"] = {v: r2(R[:, j], gm[:, j]) for j, v in enumerate(V4)}
        out["C1_group_r2"]["pooled"] = r2(R.ravel(), gm.ravel())
        base = float(np.mean(R ** 2))
        loo = loo_group_pred(R, groups)
        out["C2_full"] = {"nmse_shared": base, "nmse_loo_group": float(np.mean((R - loo) ** 2))}
        hA = np.array(d["half_residuals"]["eA"]); hB = np.array(d["half_residuals"]["eB"])
        cross = 0.5 * (np.mean((hB - loo_group_pred(hB, groups, src=hA)) ** 2)
                       + np.mean((hA - loo_group_pred(hA, groups, src=hB)) ** 2))
        base_h = 0.5 * (np.mean(hA ** 2) + np.mean(hB ** 2))
        null = []
        for _ in range(N_PERM):
            gp = list(RNG.permutation(groups))
            null.append(0.5 * (np.mean((hB - loo_group_pred(hB, gp, src=hA)) ** 2)
                               + np.mean((hA - loo_group_pred(hA, gp, src=hB)) ** 2)))
        null = np.array(null)
        out["C2_cross_half"] = {"nmse_shared": float(base_h), "nmse_loo_group": float(cross),
                                "relative_change": float(cross / base_h - 1),
                                "perm_p": float((np.sum(null <= cross) + 1) / (N_PERM + 1)),
                                "perm_null_median": float(np.median(null))}
        # per-attribute cross-half version
        out["C2_cross_half_by_attr"] = {}
        for j, v in enumerate(V4):
            a = 0.5 * (np.mean((hB[:, j] - loo_group_pred(hB, groups, src=hA)[:, j]) ** 2)
                       + np.mean((hA[:, j] - loo_group_pred(hA, groups, src=hB)[:, j]) ** 2))
            b = 0.5 * (np.mean(hA[:, j] ** 2) + np.mean(hB[:, j] ** 2))
            out["C2_cross_half_by_attr"][v] = {"nmse_shared": float(b), "nmse_loo_group": float(a)}
        res[key] = out
    # D. valence slope (pos=+1, neg=-1, ambiguous excluded) and model x valence interaction
    labels = resid_by_model["gemma"][0]
    for key in MODELS:
        assert resid_by_model[key][0] == labels
    val = np.array([1.0 if GROUP[e] == "pos" else (-1.0 if GROUP[e] == "neg" else np.nan) for e in labels])
    keep = ~np.isnan(val)
    x = val[keep]

    def slope(Rm: np.ndarray, xx: np.ndarray) -> np.ndarray:
        xc = xx - xx.mean()
        return (xc @ (Rm - Rm.mean(0))) / (xc @ xc)

    D: dict = {}
    for key in MODELS:
        D[f"slope_{key}"] = dict(zip(V4, slope(resid_by_model[key][1][keep], x).round(4).tolist()))
    idx = np.arange(keep.sum())
    pos_i, neg_i = idx[x > 0], idx[x < 0]
    for a, b in combinations(MODELS, 2):
        Ra, Rb = resid_by_model[a][1][keep], resid_by_model[b][1][keep]
        obs = slope(Ra, x) - slope(Rb, x)
        boots = []
        for _ in range(N_BOOT):  # stratified bootstrap over emotions, same emotions in both models
            s = np.concatenate([RNG.choice(pos_i, len(pos_i)), RNG.choice(neg_i, len(neg_i))])
            boots.append(slope(Ra[s], x[s]) - slope(Rb[s], x[s]))
        boots = np.array(boots)
        D[f"diff_{a}_minus_{b}"] = {v: {"diff": float(obs[j]), "ci95": np.percentile(boots[:, j], [2.5, 97.5]).round(4).tolist(),
                                        "p_two_sided": float(min(1.0, 2 * min(np.mean(boots[:, j] <= 0), np.mean(boots[:, j] >= 0))))}
                                    for j, v in enumerate(V4)}
    res["D_valence_interaction"] = D
    (rdir / "explore_v7_review.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
