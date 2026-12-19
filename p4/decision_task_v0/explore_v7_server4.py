#!/usr/bin/env python3
"""
explore_v7_server4.py - follow-up analyses for the third external review (NOT preregistered).

1. Held-out comparison of direction similarity, valence group and both. For each target emotion, the cosine-weighted
   and the group predictions (from the other half of the other emotions, as in explore_v7_server2.py) are combined
   with coefficients fitted on the other emotions only; the predictions of those training emotions are themselves
   computed without the target. Scaled single predictors are fitted the same way. Errors are cross-half, relative
   to the shared prediction, with a bootstrap over emotions for the differences.
2. Is the similarity gain larger for emotions? Subreddits are subsampled to 20 labels (2,000 draws) and the
   reduction of the cosine-weighted predictor is computed inside each subset. Effective neighbour numbers
   (sum w)^2 / sum w^2 of the positive-cosine weights are reported for both families.
3. Valence at fixed similarity. Pair-level regression over emotion pairs of the cross-half agreement of residuals
   (mean over attributes of r_A,i * r_B,j, averaged over both orientations) on the direction cosine and a
   same-group indicator, with a bootstrap over emotions. Also top-k neighbour means (k = 1..4) inside vs outside
   the valence group with the mean cosine of the neighbours used.
4. Gain / orthogonal split of the uncalibrated departure at x0.5, x1, x2: share of variance explained by the
   valence groups for each part.
Usage: python explore_v7_server4.py <results_dir> <model_key> -> <results_dir>/explore_v7_server4_<model>.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from confirm_v7_analyze import GROUP, MODELS, calib, frame_stats, theta, wsd

V4 = ["V", "C", "D", "G"]
RNG = np.random.default_rng(20261223)


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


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
    lab = d["labels"]; E, S = list(lab["e"]), list(lab["s"])
    fam = {p: np.array([ix[f"{p}F:{x}"] for x in lab[p]]) for p in "est"}
    bank = np.concatenate([fam["s"], fam["t"]])
    sd = wsd(TH[bank], np.ones(len(bank)))
    (a0, b0), (al, bl) = calib(TL[bank], TH[bank], np.ones(len(bank)))
    nS = len(S)
    grp = np.array([GROUP[e] for e in E])

    def halves(p):
        o = []
        for h in "AB":
            ii = np.array([ix[f"{p}{h}:{x}"] for x in lab[p]])
            a_, b_ = (a0, b0) if p == "e" else (al[:nS], bl[:nS])
            o.append((TH[ii] - (a_ + b_ * TL[ii])) / sd)
        return o
    hA, hB = halves("e")
    n = len(E); idx = np.arange(n)
    cosE = unit(Vd[fam["e"]]) @ unit(Vd[fam["e"]]).T
    out: dict = {"model": key}

    # ---------- 1. held-out combination
    def p_w(src, i, excl):
        m = ~np.isin(idx, excl); ww = np.clip(cosE[i, m], 0, None)
        return (ww @ src[m]) / ww.sum() if ww.sum() > 0 else np.zeros(4)

    def p_g(src, i, excl):
        m = ~np.isin(idx, excl) & (grp == grp[i])
        return src[m].mean(0) if m.any() else np.zeros(4)

    def feats(i, excl):
        """Predictions for emotion i (both orientations): target half B from A and half A from B."""
        fw = np.concatenate([p_w(hA, i, excl), p_w(hB, i, excl)])
        fg = np.concatenate([p_g(hA, i, excl), p_g(hB, i, excl)])
        return fw, fg, np.concatenate([hB[i], hA[i]])
    err = {k: np.zeros(n) for k in ("shared", "w_raw", "g_raw", "w_fit", "g_fit", "both_fit")}
    coefs = []
    for i in range(n):
        Xw, Xg, yy = [], [], []
        for j in idx[idx != i]:
            fw, fg, yj = feats(j, [i, j]); Xw.append(fw); Xg.append(fg); yy.append(yj)
        Xw, Xg, yy = np.concatenate(Xw), np.concatenate(Xg), np.concatenate(yy)
        cw = (Xw @ yy) / (Xw @ Xw); cg = (Xg @ yy) / (Xg @ Xg)
        cb = np.linalg.lstsq(np.column_stack([Xw, Xg]), yy, rcond=None)[0]; coefs.append(cb)
        fw, fg, yi = feats(i, [i])
        err["shared"][i] = np.mean(yi ** 2)
        err["w_raw"][i] = np.mean((yi - fw) ** 2); err["g_raw"][i] = np.mean((yi - fg) ** 2)
        err["w_fit"][i] = np.mean((yi - cw * fw) ** 2); err["g_fit"][i] = np.mean((yi - cg * fg) ** 2)
        err["both_fit"][i] = np.mean((yi - cb[0] * fw - cb[1] * fg) ** 2)
    rel = {k: float(v.mean() / err["shared"].mean()) for k, v in err.items()}
    bs = {k: [] for k in ("both_minus_w", "both_minus_g", "w_minus_g")}
    for _ in range(10000):
        s = RNG.integers(0, n, n); den = err["shared"][s].mean()
        bs["both_minus_w"].append((err["both_fit"][s].mean() - err["w_fit"][s].mean()) / den)
        bs["both_minus_g"].append((err["both_fit"][s].mean() - err["g_fit"][s].mean()) / den)
        bs["w_minus_g"].append((err["w_fit"][s].mean() - err["g_fit"][s].mean()) / den)
    out["heldout_combination"] = {
        "relative_error": rel,
        "diff_ci95": {k: [round(float((err[a].mean() - err[b].mean()) / err["shared"].mean()), 4)]
                      + np.percentile(v, [2.5, 97.5]).round(4).tolist()
                      for (k, v), (a, b) in zip(bs.items(), (("both_fit", "w_fit"), ("both_fit", "g_fit"), ("w_fit", "g_fit")))},
        "coef_both_median": np.median(np.array(coefs), 0).round(3).tolist(),
        "coef_both_range": [np.array(coefs).min(0).round(3).tolist(), np.array(coefs).max(0).round(3).tolist()]}

    # ---------- 2. subreddit subsampling and effective neighbours
    sA, sB = halves("s")
    cosS = unit(Vd[fam["s"]]) @ unit(Vd[fam["s"]]).T

    def red_w(rA, rB, C):
        m = len(rA); er, sh = [], []
        for i in range(m):
            o = np.arange(m) != i; ww = np.clip(C[i, o], 0, None)
            if ww.sum() == 0:
                pB = pA = np.zeros(4)
            else:
                pB = (ww @ rA[o]) / ww.sum(); pA = (ww @ rB[o]) / ww.sum()
            er.append(0.5 * (np.mean((rB[i] - pB) ** 2) + np.mean((rA[i] - pA) ** 2)))
            sh.append(0.5 * (np.mean(rB[i] ** 2) + np.mean(rA[i] ** 2)))
        return 1 - np.mean(er) / np.mean(sh)

    def eff_n(C):
        m = len(C); v = []
        for i in range(m):
            ww = np.clip(C[i, np.arange(m) != i], 0, None)
            v.append(ww.sum() ** 2 / (ww ** 2).sum() if ww.sum() > 0 else 0.0)
        return float(np.mean(v))
    redE = red_w(hA, hB, cosE)
    sub = []
    for _ in range(2000):
        k = RNG.choice(nS, n, replace=False)
        sub.append(red_w(sA[k], sB[k], cosS[np.ix_(k, k)]))
    sub = np.array(sub)
    bsE = []
    for _ in range(2000):
        s = RNG.integers(0, n, n)
        # resample emotions (duplicates allowed); a duplicate never predicts itself
        rA_, rB_, C_ = hA[s], hB[s], cosE[np.ix_(s, s)].copy()
        same = s[:, None] == s[None, :]; C_[same] = 0.0
        bsE.append(red_w(rA_, rB_, C_))
    bsE = np.array(bsE)
    diff = bsE - RNG.choice(sub, len(bsE))
    out["similarity_gain_vs_subreddits"] = {
        "reduction_emotion": float(redE), "reduction_emotion_ci95": np.percentile(bsE, [2.5, 97.5]).round(3).tolist(),
        "reduction_subreddit20_median": float(np.median(sub)),
        "reduction_subreddit20_q": np.percentile(sub, [2.5, 97.5]).round(3).tolist(),
        "share_subsets_at_or_above_emotion": float(np.mean(sub >= redE)),
        "diff_ci95": np.percentile(diff, [2.5, 97.5]).round(3).tolist(),
        "eff_neighbours_emotion": eff_n(cosE), "eff_neighbours_subreddit20_mean":
            float(np.mean([eff_n(cosS[np.ix_(k, k)]) for k in [RNG.choice(nS, n, replace=False) for _ in range(200)]])),
        "eff_neighbours_emotion_other_groups": float(np.mean([
            (lambda ww: ww.sum() ** 2 / (ww ** 2).sum() if ww.sum() > 0 else 0.0)(np.clip(cosE[i, grp != grp[i]], 0, None))
            for i in range(n)])),
        "n_positive_other_group_candidates_mean": float(np.mean([(cosE[i, grp != grp[i]] > 0).sum() for i in range(n)])),
        "n_positive_same_group_candidates_mean": float(np.mean([(cosE[i, (grp == grp[i]) & (idx != i)] > 0).sum() for i in range(n)]))}

    # ---------- 3. valence at fixed similarity
    pairs = [(i, j) for i in range(n) for j in range(n) if i != j]
    agree = np.array([0.5 * (np.mean(hA[i] * hB[j]) + np.mean(hB[i] * hA[j])) for i, j in pairs])
    pc = np.array([cosE[i, j] for i, j in pairs]); ps = np.array([float(grp[i] == grp[j]) for i, j in pairs])
    X = np.column_stack([np.ones(len(pairs)), pc, ps])
    coef = np.linalg.lstsq(X, agree, rcond=None)[0]
    pi_, pj_ = np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs])
    bc = []
    for _ in range(10000):
        cnt = np.bincount(RNG.integers(0, n, n), minlength=n).astype(float)
        wts = cnt[pi_] * cnt[pj_]; m = wts > 0
        Xw_ = X[m] * np.sqrt(wts[m])[:, None]; yw_ = agree[m] * np.sqrt(wts[m])
        if np.linalg.matrix_rank(Xw_) == 3:
            bc.append(np.linalg.lstsq(Xw_, yw_, rcond=None)[0])
    bc = np.array(bc)
    topk = {}
    for k in (1, 2, 3, 4):
        res = {}
        for where in ("same", "other"):
            e_, c_ = [], []
            for i in range(n):
                m = (idx != i) & ((grp == grp[i]) if where == "same" else (grp != grp[i]))
                cand = idx[m][np.argsort(-cosE[i, m])][:k]
                pB, pA = hA[cand].mean(0), hB[cand].mean(0)
                e_.append(0.5 * (np.mean((hB[i] - pB) ** 2) + np.mean((hA[i] - pA) ** 2))); c_.append(cosE[i, cand].mean())
            res[where] = {"rel_error": float(np.mean(e_) / err["shared"].mean()), "mean_cos": float(np.mean(c_))}
        topk[f"k{k}"] = res
    out["valence_at_fixed_similarity"] = {
        "pair_coef_intercept_cos_same": coef.round(5).tolist(),
        "pair_ci95_cos": np.percentile(bc[:, 1], [2.5, 97.5]).round(5).tolist(),
        "pair_ci95_same": np.percentile(bc[:, 2], [2.5, 97.5]).round(5).tolist(),
        "n_boot_ok": int(len(bc)), "topk": topk}

    # ---------- 4. gain / orth split of the departure by strength
    o4 = {}
    for s_ in ("0.5", "1", "2"):
        a = float(s_); rows = []
        for e in E:
            nme = f"eF:{e}"; i = ix[nme]
            if s_ == "1":
                th = TH[i]
            else:
                A_, B_ = frame_stats(Dm, frames, y0, Y[f"{nme}|x{s_}|+1"][None].astype(float), Y[f"{nme}|x{s_}|-1"][None].astype(float))
                th = theta(A_, B_, w)[0]
            rows.append(th - a * TL[i])
        R = np.array(rows); k_ = R @ beta / (beta @ beta)
        parts = {"total": R / sd, "gain": np.outer(k_, beta) / sd, "orth": (R - np.outer(k_, beta)) / sd}
        o4[f"x{s_}"] = {c: {"group_r2": r2(P.ravel(), np.array([P[grp == g].mean(0) for g in grp]).ravel()),
                            "msq": float(np.mean(P ** 2))} for c, P in parts.items()}
    out["departure_split_by_strength"] = o4
    (rdir / f"explore_v7_server4_{key}.json").write_text(json.dumps(out, indent=1))
    print(key, json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
