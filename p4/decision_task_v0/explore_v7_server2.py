#!/usr/bin/env python3
"""
explore_v7_server2.py - exploratory analyses for the second external review (NOT preregistered).

1. Valence structure of the higher-order response. For the 20 emotions and the 20 S1 subreddits, the signed
   departure r(a) = (theta(a) - a * theta_lin) / s at a = 0.5, 1, 2 (no calibration, so it is purely higher order).
   Valence slope per attribute and strength, the slope divided by a^3, the scaling exponent p in r(a) ~ a^p from a
   regression of r(a) on r(1), cross-strength prediction of the emotion pattern, and the Gemma-Llama contrast per
   strength (computed later from the per-model outputs).
2. Gain vs relative-weight components of the calibrated residual. e = theta - theta_hat in raw units is split into
   e_gain = (e.beta / beta.beta) beta and e_orth = e - e_gain, each standardized by the bank SD. For each component:
   share of variance explained by the valence-group means and leave-one-emotion-out cross-half group transfer.
3. Predictors of a held-out emotion's residual (cross-half: residuals of half A of other emotions predict half B of
   the target and vice versa; full-bank calibration): grand mean of others, valence-group mean, nearest emotion by
   direction cosine, cosine-weighted mean, nearest by first-order prediction, cosine-weighted within the valence
   group, and the target's own other half (same-emotion transfer under the same condition).
Usage: python explore_v7_server2.py <results_dir> <model_key> -> <results_dir>/explore_v7_server2_<model>.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from confirm_v7_analyze import GROUP, MODELS, calib, frame_stats, theta, wsd

V4 = ["V", "C", "D", "G"]
RNG = np.random.default_rng(20261220)


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def slope(R, x):
    xc = x - x.mean()
    return (xc @ (R - R.mean(0))) / (xc @ xc)


def r2(y, yh):
    return float(1 - np.sum((y - yh) ** 2) / np.sum((y - y.mean(0)) ** 2))


def main() -> None:
    rdir, key = Path(sys.argv[1]), sys.argv[2]
    stem = rdir / f"confirm_v7_{key}_L{MODELS[key]}"
    d = json.loads(stem.with_suffix(".json").read_text()); Y = dict(np.load(stem.with_suffix(".npz")))
    G = np.load(f"{stem}_grad.npy").astype(float); Vd = np.load(f"{stem}_dirs.npy").astype(float)
    summ = json.loads((rdir / f"confirm_v7_summary_{key}.json").read_text())[key]
    beta = np.array([summ["gates"]["beta0"][v] for v in V4])
    names = d["dir_names"]; ix = {n: i for i, n in enumerate(names)}
    items = d["items"]; Dm = np.array([[it[k] for k in d["vars"]] for it in items], float)
    frames = np.array([it["frame"] for it in items]); nF = len(np.unique(frames))
    y0 = Y["y0"].astype(float)
    yp = np.array([Y[f"{n}|+1"] for n in names], float); ym = np.array([Y[f"{n}|-1"] for n in names], float)
    lin = (G @ Vd.T).T
    XtX, Xty = frame_stats(Dm, frames, y0, yp, ym)
    _, Xty_l = frame_stats(Dm, frames, y0, y0 + lin, y0 - lin)
    w = np.ones(nF)
    TH, TL = theta(XtX, Xty, w), theta(XtX, Xty_l, w)
    lab = d["labels"]; E = list(lab["e"])
    fam = {p: np.array([ix[f"{p}F:{x}"] for x in lab[p]]) for p in "est"}
    bank = np.concatenate([fam["s"], fam["t"]])
    sd = wsd(TH[bank], np.ones(len(bank)))
    (a0, b0), _ = calib(TL[bank], TH[bank], np.ones(len(bank)))
    grp = np.array([GROUP[e] for e in E])
    val = np.array([1.0 if g == "pos" else (-1.0 if g == "neg" else np.nan) for g in grp]); keep = ~np.isnan(val)
    out: dict = {"model": key, "dirs_entry_keys": sorted(d["dirs"]["points"].keys()) if isinstance(d["dirs"].get("points"), dict) else None}

    # ---------- 1. higher-order response at three strengths
    def theta_at(n, s):
        if s == "1":
            return TH[ix[n]]
        A_, B_ = frame_stats(Dm, frames, y0, Y[f"{n}|x{s}|+1"][None].astype(float), Y[f"{n}|x{s}|-1"][None].astype(float))
        return theta(A_, B_, w)[0]

    strengths = ("0.5", "1", "2")
    dep = {}
    for p, ls_ in (("e", E), ("s", d["s1_subreddits"])):
        dep[p] = {s: np.array([(theta_at(f"{p}F:{x}", s) - float(s) * TL[ix[f"{p}F:{x}"]]) / sd for x in ls_])
                  for s in strengths}
    o1: dict = {}
    for s in strengths:
        a = float(s)
        sl = slope(dep["e"][s][keep], val[keep])
        o1[f"valence_slope_x{s}"] = dict(zip(V4, sl.round(4).tolist()))
        o1[f"valence_slope_over_a3_x{s}"] = dict(zip(V4, (sl / a ** 3).round(4).tolist()))
        o1[f"group_r2_x{s}"] = r2(dep["e"][s][keep] - dep["e"][s][keep].mean(0),
                                  np.array([dep["e"][s][keep][val[keep] == v].mean(0) for v in val[keep]]) - dep["e"][s][keep].mean(0))
    # scaling exponent: regress r(a) on r(1) through the origin, slope = a^p
    for p in "es":
        for s in ("0.5", "2"):
            x1, xa = dep[p]["1"].ravel(), dep[p][s].ravel()
            k = (x1 @ xa) / (x1 @ x1)
            o1[f"exponent_{p}_x{s}"] = float(np.log(k) / np.log(float(s))) if k > 0 else None
            o1[f"pattern_corr_{p}_x{s}_vs_x1"] = float(np.corrcoef(x1, xa)[0, 1])
    # cross-strength prediction of the emotion pattern: cubic scaling of r(1) vs linear scaling vs no scaling
    for s in ("0.5", "2"):
        a = float(s); y = dep["e"][s]
        o1[f"predict_x{s}_from_x1"] = {f"p{q}": float(np.mean((y - a ** q * dep["e"]["1"]) ** 2) / np.mean(y ** 2))
                                      for q in (1, 2, 3, 4)}
    # emotion-specific pattern beyond the subreddit mean, per strength (valence slope of the excess)
    out["higher_order"] = o1
    out["departure_emotion"] = {s: dep["e"][s].round(5).tolist() for s in strengths}
    out["emotion_labels"] = E

    # ---------- 2. gain vs relative-weight components of the calibrated residual
    e_raw = TH[fam["e"]] - (a0 + b0 * TL[fam["e"]])
    kgain = e_raw @ beta / (beta @ beta)
    comp = {"total": e_raw / sd, "gain": np.outer(kgain, beta) / sd, "orth": (e_raw - np.outer(kgain, beta)) / sd}
    halves = {}
    for h in "AB":
        ii = np.array([ix[f"e{h}:{x}"] for x in E])
        eh = TH[ii] - (a0 + b0 * TL[ii]); kh = eh @ beta / (beta @ beta)
        halves[h] = {"total": eh / sd, "gain": np.outer(kh, beta) / sd, "orth": (eh - np.outer(kh, beta)) / sd}
    o2: dict = {}
    for c in ("total", "gain", "orth"):
        R = comp[c]
        gm = np.array([R[grp == g].mean(0) for g in grp])
        hA, hB = halves["A"][c], halves["B"][c]

        def loo(src, i):
            m = (grp == grp[i]) & (np.arange(len(E)) != i)
            return src[m].mean(0)
        pB = np.array([loo(hA, i) for i in range(len(E))]); pA = np.array([loo(hB, i) for i in range(len(E))])
        base = 0.5 * (np.mean(hA ** 2) + np.mean(hB ** 2))
        o2[c] = {"nmse_full": float(np.mean(R ** 2)), "group_r2": r2(R.ravel(), gm.ravel()),
                 "cross_half_shared": float(base),
                 "cross_half_group_loo": float(0.5 * (np.mean((hB - pB) ** 2) + np.mean((hA - pA) ** 2))),
                 "cross_half_own": float(0.5 * (np.mean((hB - hA) ** 2) + np.mean((hA - hB) ** 2)))}
    out["components"] = o2

    # ---------- 3. predictors of a held-out emotion's residual (cross-half)
    hA, hB = halves["A"]["total"], halves["B"]["total"]
    cosF = unit(Vd[fam["e"]]) @ unit(Vd[fam["e"]]).T
    tl = TL[fam["e"]] / sd; cosL = unit(tl) @ unit(tl).T
    n = len(E); idx = np.arange(n)

    def pred(src, i, how):
        o = idx != i
        if how == "grand":
            return src[o].mean(0)
        if how == "group":
            return src[o & (grp == grp[i])].mean(0)
        if how == "nearest_dir":
            j = idx[o][np.argmax(cosF[i, o])]; return src[j]
        if how == "weighted_dir":
            ww = np.clip(cosF[i, o], 0, None); return (ww @ src[o]) / ww.sum()
        if how == "nearest_lin":
            j = idx[o][np.argmax(cosL[i, o])]; return src[j]
        if how == "weighted_dir_in_group":
            m = o & (grp == grp[i]); ww = np.clip(cosF[i, m], 0, None) + 1e-12; return (ww @ src[m]) / ww.sum()
        raise ValueError(how)
    o3 = {"shared": float(0.5 * (np.mean(hA ** 2) + np.mean(hB ** 2))),
          "own_other_half": float(0.5 * (np.mean((hB - hA) ** 2) + np.mean((hA - hB) ** 2)))}
    for how in ("grand", "group", "nearest_dir", "weighted_dir", "nearest_lin", "weighted_dir_in_group"):
        pB = np.array([pred(hA, i, how) for i in range(n)]); pA = np.array([pred(hB, i, how) for i in range(n)])
        o3[how] = float(0.5 * (np.mean((hB - pB) ** 2) + np.mean((hA - pA) ** 2)))
    # does valence add beyond direction similarity? regress target residual on the two predictions (pooled, cross-half)
    Xw = np.concatenate([np.array([pred(hA, i, "weighted_dir") for i in range(n)]),
                         np.array([pred(hB, i, "weighted_dir") for i in range(n)])]).ravel()
    Xg = np.concatenate([np.array([pred(hA, i, "group") for i in range(n)]),
                         np.array([pred(hB, i, "group") for i in range(n)])]).ravel()
    yy = np.concatenate([hB, hA]).ravel()
    X = np.column_stack([Xw, Xg]); coef = np.linalg.lstsq(X, yy, rcond=None)[0]
    bs = []
    for _ in range(10000):  # bootstrap over emotions (both halves of an emotion kept together)
        s = RNG.integers(0, n, n); rows = np.concatenate([s, s + n])
        Xs = X.reshape(2 * n, 4, 2)[rows].reshape(-1, 2); ys = yy.reshape(2 * n, 4)[rows].ravel()
        bs.append(np.linalg.lstsq(Xs, ys, rcond=None)[0])
    bs = np.array(bs)
    o3["joint_coef_weighted_dir_group"] = coef.round(4).tolist()
    o3["joint_ci95_weighted_dir"] = np.percentile(bs[:, 0], [2.5, 97.5]).round(4).tolist()
    o3["joint_ci95_group"] = np.percentile(bs[:, 1], [2.5, 97.5]).round(4).tolist()
    o3["mean_cos_within_group"] = float(np.mean([cosF[i, j] for i in range(n) for j in range(n) if i != j and grp[i] == grp[j]]))
    o3["mean_cos_between_group"] = float(np.mean([cosF[i, j] for i in range(n) for j in range(n) if grp[i] != grp[j]]))
    out["held_out_predictors"] = o3
    (rdir / f"explore_v7_server2_{key}.json").write_text(json.dumps(out, indent=1))
    print(key, json.dumps({k: out[k] for k in ("higher_order", "components", "held_out_predictors", "dirs_entry_keys")})[:4000], flush=True)


if __name__ == "__main__":
    main()
