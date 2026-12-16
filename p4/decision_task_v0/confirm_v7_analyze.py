#!/usr/bin/env python3
"""
confirm_v7_analyze.py - analysis of confirm_v7_run.py (prereg v8 draft, 24_事前登録_v8_draft; DRAFT until published).
Per model:
  fits    y = b0 + beta.D + gamma a + theta.(a D) from per-frame sufficient statistics (16 frames; the two position
          swaps of a frame stay together), so frame resampling only re-sums 10 x 10 matrices. The same fit on
          y0 +/- G v gives the first-order prediction theta_lin.
  calib   theta_j ~ a_j + b_j theta_lin,j per variable on the full-set bank (subreddit S + 20NG T; no emotion).
          Bank labels are predicted leave-one-label-out, and the A / B half-set directions of a bank label use the
          coefficients fitted without that label. Errors are standardized per variable by the bank SD before
          squaring; NMSE = mean over V, C, D, G (gain reported separately).
  gates   G1 beta_V > 0 and beta_C < 0; G2 theta_V(points) > 0 (95% frame-bootstrap bounds); G3a median r(dy, a G v)
          over S and T full-set directions >= .80; G3b held-out r(pred, measured) >= .90 for V, C, D and G.
  H1      split-half r(A, B) over labels, emotion and subreddit (report).
  H2      R = NMSE_E / NMSE_S and D = sqrt(NMSE_E) - sqrt(NMSE_S). within: upper bounds R < DELTA and D < EPS;
          worse: lower bounds R > DELTA and D > EPS; else undecided. p_within = P(R >= DELTA or D >= EPS),
          p_worse = P(R <= DELTA or D <= EPS); H2 p = the smaller one.
  H3a     r(A, B) of emotion residuals minus that of subreddit residuals, V, C, D, G (Holm within the 4).
  H3b     additive prediction with texts and frames separated: residuals of A directions measured on frames
          0-7 (calibrated on the bank measured on frames 0-7) predict residuals of B directions measured on frames
          8-15, and the reverse; the reduction of NMSE_B from adding the same label's A residual ("label"), and from
          adding the A mean of the sentiment group without the label itself ("group", reported). Test: label
          reduction > 0 for emotions and larger than the same reduction for subreddits.
  H3c     sqrt(NMSE_B common) - sqrt(NMSE_B with label) >= EPS / 2 for emotions (size criterion; not a test).
  S       S1 strength (if run with x0.5 / x2), S2 effect-size matched E vs S, S3 emotion-balanced subreddits (if a
          label list is given), S4 frame-split calibration, S6 similarity by pair type, S7 instruction delta-beta,
          T vs S ratio.
Resampling: frames, then labels within each family (F, A, B of a label move together); every quantity (theta,
beta, calibration, SD, group means) is re-estimated in each replicate. B = 10,000, seed 20270205. Holm over
{H2, H3a, H3b} per model, one-sided alpha .05.
Usage: python confirm_v7_analyze.py <results_dir> [models...]  ->  <results_dir>/confirm_v7_summary.json
       python confirm_v7_analyze.py --synthetic   (checks on simulated data)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

MODELS = {"gemma": 21, "mistral": 16, "llama": 16}
V4 = ("V", "C", "D", "G")
DELTA, EPS, ALPHA, B, SEED = 2.2, 0.10, 0.05, 10000, 20270205
G3A_MIN, G3B_MIN = 0.80, 0.90
GROUP = {**{e: "pos" for e in ("admiration", "amusement", "approval", "caring", "desire", "excitement",
                               "gratitude", "joy", "love", "optimism", "pride", "relief")},
         **{e: "neg" for e in ("anger", "annoyance", "disappointment", "disapproval", "disgust", "embarrassment",
                               "fear", "grief", "nervousness", "remorse", "sadness")},
         **{e: "amb" for e in ("confusion", "curiosity", "realization", "surprise")}}
READING = {
    ("within", "none"): "shared predictive principle supported",
    ("within", "weak"): "accurate shared explanation with additional structure (weak evidence)",
    ("within", "strong"): "accurate shared explanation with additional structure",
    ("worse", "weak"): "shared principle insufficient; stable emotion-related residual (weak evidence)",
    ("worse", "strong"): "shared principle insufficient; stable emotion-related residual",
    ("worse", "none"): "limit of the predictive principle confirmed; cause not identified",
    ("undecided", "weak"): "additional structure supported (weak); non-inferiority of prediction undecided",
    ("undecided", "strong"): "additional structure supported; non-inferiority of prediction undecided",
    ("undecided", "none"): "no conclusion",
}


def design(Dm):
    n = len(Dm)
    return [np.column_stack([np.ones(n), Dm, np.full(n, a), a * Dm]) for a in (0, 1, -1)]


def frame_stats(Dm, frames, y0, yp, ym):
    """Per-frame X'X (F, 10, 10) and X'y (F, ndir, 10) for the stacked fit over a = 0, +1, -1."""
    Xs = design(Dm); fr = np.unique(frames)
    XtX = np.array([sum(X[frames == f].T @ X[frames == f] for X in Xs) for f in fr])
    Xty = np.array([(Xs[0][frames == f].T @ y0[frames == f])[None, :]
                    + yp[:, frames == f] @ Xs[1][frames == f] + ym[:, frames == f] @ Xs[2][frames == f] for f in fr])
    return XtX, Xty


def theta(XtX, Xty, w):
    """Weighted solve over frames; returns (ndir, 5) = theta V C D G and gain, and beta (V C D G)."""
    A = np.tensordot(w, XtX, 1); Bv = np.tensordot(w, Xty, 1)
    b = np.linalg.solve(A, Bv.T).T
    beta, th = b[:, 1:5], b[:, 6:10]
    gain = (th * beta).sum(1) / (beta * beta).sum(1)
    return np.column_stack([th, gain]), beta[0]


def r_cols(A, Bm):
    a = A - A.mean(0); b = Bm - Bm.mean(0)
    return (a * b).sum(0) / np.sqrt((a * a).sum(0) * (b * b).sum(0))


def calib(xb, yb, w):
    """Per-variable y = a + b x on the bank with weights w: full-bank (a, b) and leave-one-point-out (a_i, b_i)
    with all the weight of point i removed."""
    def coef(sw, sx, sy, sxx, sxy):
        bb = (sw * sxy - sx * sy) / (sw * sxx - sx * sx)
        return (sy - bb * sx) / sw, bb
    W = w[:, None]
    tot = [W.sum(0), (W * xb).sum(0), (W * yb).sum(0), (W * xb * xb).sum(0), (W * xb * yb).sum(0)]
    full = coef(*tot)
    loo = coef(tot[0] - W, tot[1] - W * xb, tot[2] - W * yb, tot[3] - W * xb * xb, tot[4] - W * xb * yb)
    return full, loo


def wsd(y, w):
    m = (w[:, None] * y).sum(0) / w.sum()
    return np.sqrt((w[:, None] * (y - m) ** 2).sum(0) / w.sum())


def holm(ps: dict) -> dict:
    keys = sorted(ps, key=ps.get); m = len(keys); adj = {}; prev = 0.0
    for i, k in enumerate(keys):
        prev = max(prev, min(1.0, (m - i) * ps[k])); adj[k] = prev
    return adj


def analyze(d: dict, Y: dict, G: np.ndarray, V: np.ndarray, rng, s3_labels=None) -> dict:
    names = d["dir_names"]; ix = {n: i for i, n in enumerate(names)}
    items = d["items"]; Dm = np.array([[it[k] for k in d["vars"]] for it in items], float)
    frames = np.array([it["frame"] for it in items])
    fr = np.unique(frames); nF = len(fr)
    h1 = (fr < fr[nF // 2]).astype(float); h2 = 1.0 - h1  # frames 0-7 / 8-15
    y0 = Y["y0"].astype(float)
    yp = np.array([Y[f"{n}|+1"] for n in names], float); ym = np.array([Y[f"{n}|-1"] for n in names], float)
    lin = (G.astype(float) @ V.astype(float).T).T  # (ndir, items)
    XtX, Xty = frame_stats(Dm, frames, y0, yp, ym)
    _, Xty_l = frame_stats(Dm, frames, y0, y0 + lin, y0 - lin)
    lab = d["labels"]; E, S, T = lab["e"], lab["s"], lab["t"]
    idx = lambda pre, h, ls: np.array([ix[f"{pre}{h}:{x}"] for x in ls])
    eF, eA, eB = (idx("e", h, E) for h in "FAB")
    sF, sA, sB = (idx("s", h, S) for h in "FAB")
    tF = idx("t", "F", T)
    grp = np.array([GROUP[e] for e in E])
    s3 = None if s3_labels is None else np.array([x in set(s3_labels) for x in S])

    def bank_fit(TH, TL, ls, lt):
        """Calibration on the resampled bank; returns sd, full coefs, LOO predictions per bank row, and a function
        giving the coefficients for subreddit label positions (LOO) or the full bank (None)."""
        rows = np.concatenate([sF[ls], tF[lt]])
        u, inv, cnt = np.unique(rows, return_inverse=True, return_counts=True)
        xb, yb = TL[u], TH[u]; w = cnt.astype(float)
        sd = wsd(yb, w)
        (a0, b0), (al, bl) = calib(xb, yb, w)
        loo_pred = (al + bl * xb)[inv]
        pos = {k: i for i, k in enumerate(u)}

        def coefs_for_s(sidx):  # sidx: indices into S labels
            j = np.array([pos[sF[k]] for k in sidx])
            return al[j], bl[j]
        return sd, (a0, b0), rows, TH[rows], loo_pred, coefs_for_s

    def resid(TH, TL, ii, ab, sd):
        a, b = ab
        return (TH[ii] - (a + b * TL[ii])) / sd

    def nmse(R):
        return float(np.mean(R[:, :4] ** 2))

    def additive(TH1, TL1, TH2, TL2, le, ls, lt):
        """A on frame half 1, B on frame half 2. Returns reductions of NMSE_B (label, group for emotions; label for
        subreddits) and the common NMSE_B."""
        sd1, ab1, *_, cs1 = bank_fit(TH1, TL1, ls, lt)
        sd2, ab2, *_, cs2 = bank_fit(TH2, TL2, ls, lt)
        RA = resid(TH1, TL1, eA[le], ab1, sd1)[:, :4]; RB = resid(TH2, TL2, eB[le], ab2, sd2)[:, :4]
        g = grp[le]
        gm = np.array([RA[(g == g[i]) & (le != le[i])].mean(0) if np.any((g == g[i]) & (le != le[i])) else np.zeros(4)
                       for i in range(len(le))])
        SA = resid(TH1, TL1, sA[ls], cs1(ls), sd1)[:, :4]; SB = resid(TH2, TL2, sB[ls], cs2(ls), sd2)[:, :4]
        ce, cs = np.mean(RB ** 2), np.mean(SB ** 2)
        return np.array([ce - np.mean((RB - RA) ** 2), ce - np.mean((RB - gm) ** 2), cs - np.mean((SB - SA) ** 2), ce,
                         np.mean((RB - RA) ** 2)])

    def stats(wf, le, ls, lt, full=False):
        TH, beta = theta(XtX, Xty, wf); TL, _ = theta(XtX, Xty_l, wf)
        out = {"beta": beta, "points_V": TH[ix["points"], 0]}
        out["h1_e"] = r_cols(TH[eA[le]], TH[eB[le]]); out["h1_s"] = r_cols(TH[sA[ls]], TH[sB[ls]])
        sd, ab, rows, yrows, loo_pred, cs = bank_fit(TH, TL, ls, lt)
        isS = np.r_[np.ones(len(ls), bool), np.zeros(len(lt), bool)]
        Rb = (yrows - loo_pred) / sd
        Re = resid(TH, TL, eF[le], ab, sd)
        out["mse"] = np.array([nmse(Re), nmse(Rb[isS]), nmse(Rb[~isS])])
        out["gain_mse"] = np.array([np.mean(Re[:, 4] ** 2), np.mean(Rb[isS, 4] ** 2)])
        # H3a: half-set residuals (emotion: full bank; subreddit: without its own label)
        out["h3a"] = (r_cols(resid(TH, TL, eA[le], ab, sd), resid(TH, TL, eB[le], ab, sd))
                      - r_cols(resid(TH, TL, sA[ls], cs(ls), sd), resid(TH, TL, sB[ls], cs(ls), sd)))[:4]
        # H3b / H3c: texts and frames separated, both orientations averaged
        T1, L1 = theta(XtX, Xty, wf * h1), theta(XtX, Xty_l, wf * h1)[0]
        T2, L2 = theta(XtX, Xty, wf * h2), theta(XtX, Xty_l, wf * h2)[0]
        out["h3b"] = (additive(T1[0], L1, T2[0], L2, le, ls, lt) + additive(T2[0], L2, T1[0], L1, le, ls, lt)) / 2
        if full:
            out["TH"], out["TL"], out["sd"], out["ab"] = TH, TL, sd, ab
            out["r_e"] = r_cols(TH[eF[le]], ab[0] + ab[1] * TL[eF[le]])
            out["r_heldout"] = r_cols(yrows, loo_pred)
            out["Rb"], out["isS"] = Rb, isS
            # S4: calibrate on one frame half, predict the other (emotions and held-out subreddits)
            s4 = []
            for (Ta, La), (Tb, Lb) in (((T1[0], L1), (T2[0], L2)), ((T2[0], L2), (T1[0], L1))):
                sdA, abA, rowsA, _, _, csA = bank_fit(Ta, La, ls, lt)
                e_err = nmse((Tb[eF[le]] - (abA[0] + abA[1] * Lb[eF[le]])) / sdA)
                a_s, b_s = csA(ls)
                s_err = nmse((Tb[sF[ls]] - (a_s + b_s * Lb[sF[ls]])) / sdA)
                s4.append([e_err, s_err])
            out["s4"] = np.mean(s4, 0)
            if s3 is not None:
                ms3 = Rb[isS][s3[ls]]
                out["s3"] = np.array([out["mse"][0], nmse(ms3)])
        return out

    ar = lambda n: np.arange(n)
    full = stats(np.ones(nF), ar(len(E)), ar(len(S)), ar(len(T)), full=True)
    reps = []
    for _ in range(B):
        wf = np.bincount(rng.integers(0, nF, nF), minlength=nF).astype(float)
        while wf[h1 > 0].sum() == 0 or wf[h2 > 0].sum() == 0:
            wf = np.bincount(rng.integers(0, nF, nF), minlength=nF).astype(float)
        reps.append(stats(wf, rng.integers(0, len(E), len(E)), rng.integers(0, len(S), len(S)),
                          rng.integers(0, len(T), len(T))))
    stack = lambda k: np.array([r[k] for r in reps])
    pct = lambda x, q: np.nanpercentile(x, q, axis=0)

    # gates
    bs = stack("beta"); pv = stack("points_V")
    rdy = [d["dirs"][n]["r_dy_linear"] for n in names if n[:2] in ("sF", "tF")]
    gates = {"G1": bool(pct(bs[:, 0], 2.5) > 0 and pct(bs[:, 1], 97.5) < 0), "G2": bool(pct(pv, 2.5) > 0),
             "G3a": bool(np.median(rdy) >= G3A_MIN), "G3a_median_r_dy": round(float(np.median(rdy)), 3),
             "G3b": bool(np.all(full["r_heldout"][:4] >= G3B_MIN)),
             "G3b_heldout_r": dict(zip(V4, np.round(full["r_heldout"][:4], 3)))}

    # H2
    mse = stack("mse"); R = mse[:, 0] / mse[:, 1]; Dd = np.sqrt(mse[:, 0]) - np.sqrt(mse[:, 1])
    p_within = float(np.mean((R >= DELTA) | (Dd >= EPS)))
    p_worse = float(np.mean((R <= DELTA) | (Dd <= EPS)))
    # H3a
    h3 = stack("h3a"); p3a = {v: float(np.mean(h3[:, j] <= 0)) for j, v in enumerate(V4)}; p3a_adj = holm(p3a)
    # H3b
    hb = stack("h3b")
    p3b = float(np.mean((hb[:, 0] <= 0) | (hb[:, 0] - hb[:, 2] <= 0)))
    fam = holm({"H2": min(p_within, p_worse), "H3a": min(p3a_adj.values()), "H3b": p3b})
    order = sorted(fam, key=fam.get)
    lvl = {k: ALPHA / (3 - order.index(k)) for k in fam}  # Holm step level for one-sided bounds
    q = 100 * lvl["H2"]
    bnd = {"R": [round(float(pct(R, q)), 3), round(float(pct(R, 100 - q)), 3)],
           "D": [round(float(pct(Dd, q)), 4), round(float(pct(Dd, 100 - q)), 4)]}
    if fam["H2"] < ALPHA:
        h2_call = "within" if p_within <= p_worse else "worse"
    else:
        h2_call = "undecided"
    h3a_sig, h3b_sig = fam["H3a"] < ALPHA, fam["H3b"] < ALPHA
    fb = full["h3b"]
    h3c = bool(np.sqrt(fb[3]) - np.sqrt(fb[4]) >= EPS / 2)
    h3_call = "strong" if (h3a_sig and h3b_sig and h3c) else "weak" if (h3a_sig or h3b_sig) else "none"
    g3_ok = gates["G3a"] and gates["G3b"]
    reading = READING[(h2_call, h3_call)] if g3_ok else "validity of the shared predictive principle insufficient"
    gates_ok = gates["G1"] and gates["G2"]

    # S2: effect-size matched (point estimate, pair bootstrap)
    TH, TL, sd = full["TH"], full["TL"], full["sd"]
    size = {k: float(np.linalg.norm(TL[k, :4])) for k in list(eA) + list(eB) + list(sA) + list(sB)}
    cal_w = 0.1 * np.std(list(size.values()))
    Rb, isS = full["Rb"], full["isS"]
    a0, b0 = full["ab"]
    err = lambda k: float(np.mean(((TH[k] - (a0 + b0 * TL[k])) / sd)[:4] ** 2))
    free = set(list(sA) + list(sB)); pairs = []
    for k in sorted(list(eA) + list(eB), key=lambda k: size[k]):
        best = min(free, key=lambda s: abs(size[s] - size[k]), default=None)
        if best is not None and abs(size[best] - size[k]) <= cal_w:
            pairs.append((k, best)); free.remove(best)
    pe = np.array([err(a) for a, _ in pairs]); ps_ = np.array([err(b) for _, b in pairs])
    prng = np.random.default_rng(SEED + 2)
    s2bs = [np.mean(pe[i] - ps_[i]) for i in (prng.integers(0, len(pe), len(pe)) for _ in range(2000))]

    # S1: strength (if present)
    s1 = {}
    for s in ("0.5", "2"):
        ks = [n for n in names if f"{n}|x{s}|+1" in Y]
        if not ks:
            continue
        for fam_pre in ("e", "s"):
            kk = [n for n in ks if n[0] == fam_pre]
            vals = []
            for n in kk:
                yps, yms = Y[f"{n}|x{s}|+1"].astype(float), Y[f"{n}|x{s}|-1"].astype(float)
                sc = float(s)
                XtXs, Xtys = frame_stats(Dm, frames, y0, yps[None], yms[None])
                th_s = theta(XtXs, Xtys, np.ones(nF))[0][0] / sc
                vals.append(np.mean(((th_s - TL[ix[n]]) / sd)[:4] ** 2))
            s1[f"x{s}_{fam_pre}"] = round(float(np.mean(vals)), 4)
    for fam_pre, ii in (("e", eF), ("s", sF)):
        s1[f"x1_{fam_pre}"] = round(float(np.mean([np.mean(((TH[k] - TL[k]) / sd)[:4] ** 2) for k in ii])), 4)

    # S6: similarity by pair type
    Fset = np.concatenate([eF, sF]); typ = np.array(["e"] * len(eF) + ["s"] * len(sF))
    P = TH[Fset][:, :4]; P = (P - P.mean(0)) / P.std(0)
    U = V[Fset] / np.linalg.norm(V[Fset], axis=1, keepdims=True)
    GV = G.astype(float) @ V[Fset].astype(float).T
    iu = np.triu_indices(len(Fset), 1)
    prof, cos, sens = np.corrcoef(P)[iu], (U @ U.T)[iu], np.corrcoef(GV.T)[iu]
    pt = np.array(["".join(sorted(a + b)) for a, b in zip(typ[iu[0]], typ[iu[1]])])
    s6 = {k: {"r_cos": round(float(np.corrcoef(cos[pt == k], prof[pt == k])[0, 1]), 3),
              "r_sens": round(float(np.corrcoef(sens[pt == k], prof[pt == k])[0, 1]), 3)} for k in ("ee", "ss", "es")}
    bi = np.array(d["beta_noint"][1:])
    hbf = full["h3b"]
    return {
        "gates": gates, "gates_G1_G2_pass": gates_ok,
        "H1": {"emotion": dict(zip(V4, np.round(full["h1_e"][:4], 3))), "subreddit": dict(zip(V4, np.round(full["h1_s"][:4], 3))),
               "e_minus_s_ci95_uncorrected": {v: list(np.round(pct(stack("h1_e")[:, j] - stack("h1_s")[:, j], [2.5, 97.5]), 3))
                                              for j, v in enumerate(V4)}},
        "H2": {"nmse_E_S_T": [round(float(x), 4) for x in full["mse"]], "R": round(float(full["mse"][0] / full["mse"][1]), 3),
               "D": round(float(np.sqrt(full["mse"][0]) - np.sqrt(full["mse"][1])), 4), "bounds_holm_level": bnd,
               "p_within": p_within, "p_worse": p_worse, "delta": DELTA, "eps": EPS, "call": h2_call,
               "gain_nmse_E_S": [round(float(x), 4) for x in full["gain_mse"]],
               "r_emotion": dict(zip(V4, np.round(full["r_e"][:4], 3))),
               "ratio_T_S": round(float(full["mse"][2] / full["mse"][1]), 3)},
        "H3a": {"diff": dict(zip(V4, np.round(full["h3a"], 3))), "p": p3a, "p_holm_within": p3a_adj, "sig": h3a_sig},
        "H3b": {"reduction_label_E": round(float(hbf[0]), 4), "reduction_group_E": round(float(hbf[1]), 4),
                "reduction_label_S": round(float(hbf[2]), 4), "nmse_B_common_E": round(float(hbf[3]), 4),
                "p": p3b, "sig": h3b_sig},
        "H3c": {"rmse_reduction": round(float(np.sqrt(hbf[3]) - np.sqrt(hbf[4])), 4), "criterion": EPS / 2, "met": h3c},
        "holm_family": fam, "H3_call": h3_call, "reading": reading if gates_ok else "not tested (G1/G2 failed)",
        "S1_strength_nonlinearity": s1,
        "S2_effect_size_matched": {"n_pairs": len(pairs), "nmse_e": round(float(pe.mean()), 4),
                                   "nmse_s": round(float(ps_.mean()), 4),
                                   "diff_ci95": [round(float(x), 4) for x in np.percentile(s2bs, [2.5, 97.5])]},
        "S3_balanced_subreddits": None if "s3" not in full else
        {"nmse_E": round(float(full["s3"][0]), 4), "nmse_S_balanced": round(float(full["s3"][1]), 4),
         "R": round(float(full["s3"][0] / full["s3"][1]), 3)},
        "S4_frame_split": {"nmse_E": round(float(full["s4"][0]), 4), "nmse_S": round(float(full["s4"][1]), 4),
                           "R": round(float(full["s4"][0] / full["s4"][1]), 3)},
        "S6_similarity": s6,
        "S7_instruct_delta_beta": {k: list(np.round(np.array(v["beta"][1:]) - bi, 3)) for k, v in d["instruct"].items()},
    }


def synthetic(emotion_extra: float, seed: int = 0):
    """Simulated run: y responds linearly to G v (plus noise); emotions get an extra, replicable term if asked."""
    rng = np.random.default_rng(seed)
    E = sorted(GROUP)[:21]; S = [f"s{i}" for i in range(60)]; T = [f"t{i}" for i in range(19)]
    items = [{"id": i, "frame": i // 162, "swap": i % 2, "dV": rng.integers(-1, 2), "dC": rng.integers(-1, 2),
              "dD": rng.integers(-1, 2), "dG": rng.integers(-1, 2)} for i in range(2592)]
    Dm = np.array([[it[k] for k in ("dV", "dC", "dD", "dG")] for it in items], float)
    dim = 64; beta = np.array([1.0, -1.0, 0.5, 0.8])
    Wg = rng.standard_normal((4, dim)) * 0.3
    G = (Dm @ Wg + 0.3 * rng.standard_normal((len(items), dim))).astype(np.float32)
    names, vecs = ["points"], [Wg[0] * 3]
    for pre, ls in (("e", E), ("s", S), ("t", T)):
        for x in ls:
            core = rng.standard_normal(dim)
            for h in "FAB":
                names.append(f"{pre}{h}:{x}"); vecs.append(core + (0.3 if h != "F" else 0.15) * rng.standard_normal(dim))
    for i in range(20):
        names.append(f"iso{i}"); vecs.append(rng.standard_normal(dim))
    V = np.array(vecs, np.float32)
    y0 = Dm @ beta + 0.3 * rng.standard_normal(len(items))
    Y = {"y0": y0}
    extra = {x: rng.standard_normal(4) for x in E}
    dirs = {}
    for n, v in zip(names, V):
        lin = G @ v
        add = Dm @ extra[n[3:]] * emotion_extra if n[0] == "e" and n[1] in "FAB" else 0.0
        for a in (1, -1):
            Y[f"{n}|{a:+d}"] = y0 + a * (lin + add) + 0.2 * rng.standard_normal(len(items))
        dirs[n] = {"r_dy_linear": 0.95}
    d = {"dir_names": names, "items": items, "vars": ["dV", "dC", "dD", "dG"], "labels": {"e": E, "s": S, "t": T},
         "dirs": dirs, "beta_noint": [0, *beta], "instruct": {}}
    return d, Y, G, V


def main() -> None:
    global B
    if sys.argv[1] == "--synthetic":
        B = int(sys.argv[2]) if len(sys.argv) > 2 else 200
        for extra in (0.0, 0.5):
            out = analyze(*synthetic(extra), np.random.default_rng(SEED), s3_labels=[f"s{i}" for i in range(30)])
            keep = ("gates", "H2", "H3a", "H3b", "H3c", "H3_call", "reading", "S2_effect_size_matched",
                    "S3_balanced_subreddits", "S4_frame_split")
            print("emotion_extra", extra, json.dumps({k: out[k] for k in keep}, default=float))
        return
    rdir = Path(sys.argv[1]); keys = sys.argv[2:] or list(MODELS); out = {}
    s3p = rdir / "confirm_v7_s3_labels.json"
    s3 = json.loads(s3p.read_text())["labels"] if s3p.exists() else None
    for key in keys:
        stem = rdir / f"confirm_v7_{key}_L{MODELS[key]}"
        d = json.loads(stem.with_suffix(".json").read_text()); Y = dict(np.load(stem.with_suffix(".npz")))
        G = np.load(f"{stem}_grad.npy"); V = np.load(f"{stem}_dirs.npy")
        out[key] = analyze(d, Y, G, V, np.random.default_rng(SEED), s3_labels=s3)
        print(key, out[key]["gates"], out[key]["H2"]["call"], out[key]["H3_call"], out[key]["reading"], flush=True)
    (rdir / "confirm_v7_summary.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
