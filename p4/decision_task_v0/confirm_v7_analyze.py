#!/usr/bin/env python3
"""
confirm_v7_analyze.py - analysis of confirm_v7_run.py (prereg v9 draft, 26_事前登録_v9_draft; DRAFT until published).
Per model:
  fits    theta from y = b0 + beta.D + gamma a + theta.(a D) on the steered runs (a = 0, +1, -1), from per-frame
          sufficient statistics; the no-intervention beta comes from a separate fit of y0 only. The same fit on
          y0 +/- G v gives the first-order prediction theta_lin. gain k = theta.beta0 / beta0.beta0.
  calib   theta_j ~ a_j + b_j theta_lin,j per variable on the full-set bank (subreddit S + 20NG T; no emotion).
          Bank labels are predicted leave-one-label-out; the A / B directions of a subreddit label use the
          coefficients fitted without that label. Errors are standardized per variable by the bank SD before
          squaring; NMSE = mean over V, C, D, G.
  gates   G1 beta0_V > 0 and beta0_C < 0; G2 theta_V(points) > 0 (one-sided 97.5% bootstrap bounds); G3a median
          r(dy, a G v) over S and T full-set directions >= .80; G3b held-out r(pred, measured) >= .90 for V, C, D, G
          on S (S + T and held-out NMSE / RMSE reported). A model failing a gate gets "not_tested" for H2 and H3;
          its numbers are kept under "reference".
  H2      R = NMSE_E / NMSE_S, D = sqrt(NMSE_E) - sqrt(NMSE_S). Intersection-union tests:
          p_within = max(P*(R >= DELTA), P*(D >= EPS)), p_worse = max(P*(R <= DELTA), P*(D <= EPS)), where P* is
          the bootstrap proportion (the inversion of the one-sided percentile interval, so p and interval agree).
          p_H2 = min(1, 2 min(p_within, p_worse)); the direction with the smaller p is the call if p_H2 survives Holm.
  H3a     per variable j (V, C, D, G): p_j = max(P*(rE_j <= 0), P*(rE_j - rS_j <= 0)), rE / rS = r(A, B) of
          emotion / subreddit residuals. Supported if at least one variable survives Holm.
  H3b     additive prediction with texts and frames separated, four orientations averaged (A on frames 0-7 -> B on
          8-15, B 8-15 -> A 0-7, A 8-15 -> B 0-7, B 0-7 -> A 8-15). Common predictions on each side are calibrated
          on the bank measured on that side's frames; both residuals are standardized by the learning side's bank
          SD. Reductions of NMSE on the evaluation side from adding the same label's learning-side residual.
          p = max(P*(redE <= 0), P*(redE - redS <= 0)). Reported: relative reduction, group-mean version, and a
          shuffled-label control (emotion names permuted, 200 permutations, full data).
  H3c     point estimate sqrt(NMSE_common) - sqrt(NMSE_label) >= .05 for emotions (size criterion, not a test).
  H3 call strong: H3a, H3b, H3c; weak (and which part): H3a and H3b without H3c, or only H3a, or only H3b;
          none: neither H3a nor H3b.
  Holm    one family per model: {H2, H3a_V, H3a_C, H3a_D, H3a_G, H3b}; order by unadjusted p.
  S       S1 strength (raw symmetric residual RMS at x0.5, x1, x2 on the same directions), S2 effect-size matched
          (label-LOO calibration for subreddits, bootstrap over emotion labels), S3 balanced subreddits (evaluation
          only, and recalibrated with the 30), S4 frame-split calibration, S5 kernel ridge on direction vectors
          (lambda by inner leave-one-label-out), S6 similarity by pair type, S7 instruction delta-beta, T vs S ratio.
Resampling: frames stratified by half (8 from frames 0-7, 8 from 8-15), then labels within each family (F, A, B
of a label together); every quantity is re-estimated in each replicate. B = 10,000, seed 20270205. Replicates
with non-finite statistics are dropped and counted; if fewer than 95% are valid, H2 and H3 are "undecided".
Usage: python confirm_v7_analyze.py <results_dir> [models...]  ->  <results_dir>/confirm_v7_summary.json
       python confirm_v7_analyze.py --synthetic [B] [scenario ...]   (scenario checks on simulated data)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

MODELS = {"gemma": 21, "mistral": 16, "llama": 16}
V4 = ("V", "C", "D", "G")
DELTA, EPS, ALPHA, B, SEED = 2.2, 0.10, 0.05, 10000, 20270205
G3A_MIN, G3B_MIN, H3C_MIN, VALID_MIN = 0.80, 0.90, 0.05, 0.95
LAMBDAS = (1e-3, 1e-2, 1e-1, 1, 10, 100)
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
GATE_READING = {"G1": "baseline decision structure not met; not testable",
                "G2": "positive control of steering not confirmed; not testable",
                "G3": "validity of the shared predictive principle insufficient; not testable"}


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


def frame_stats0(Dm, frames, y):
    X = np.column_stack([np.ones(len(Dm)), Dm]); fr = np.unique(frames)
    return (np.array([X[frames == f].T @ X[frames == f] for f in fr]),
            np.array([X[frames == f].T @ y[frames == f] for f in fr]))


def theta(XtX, Xty, w):
    """Weighted solve over frames; theta (ndir, 4)."""
    b = np.linalg.solve(np.tensordot(w, XtX, 1), np.tensordot(w, Xty, 1).T).T
    return b[:, 6:10]


def beta0(S0, w):
    return np.linalg.solve(np.tensordot(w, S0[0], 1), np.tensordot(w, S0[1], 1))[1:5]


def r_cols(A, Bm):
    a = A - A.mean(0); b = Bm - Bm.mean(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (a * b).sum(0) / np.sqrt((a * a).sum(0) * (b * b).sum(0))


def calib(xb, yb, w):
    """Per-variable y = a + b x with weights w: full (a, b) and leave-one-point-out (all weight of a point removed)."""
    def coef(sw, sx, sy, sxx, sxy):
        with np.errstate(invalid="ignore", divide="ignore"):
            bb = (sw * sxy - sx * sy) / (sw * sxx - sx * sx)
            return (sy - bb * sx) / sw, bb
    W = w[:, None]
    tot = [W.sum(0), (W * xb).sum(0), (W * yb).sum(0), (W * xb * xb).sum(0), (W * xb * yb).sum(0)]
    return coef(*tot), coef(tot[0] - W, tot[1] - W * xb, tot[2] - W * yb, tot[3] - W * xb * xb, tot[4] - W * xb * yb)


def wsd(y, w):
    m = (w[:, None] * y).sum(0) / w.sum()
    return np.sqrt((w[:, None] * (y - m) ** 2).sum(0) / w.sum())


def holm(ps: dict) -> dict:
    keys = sorted(ps, key=lambda k: (ps[k], list(ps).index(k))); m = len(keys); adj = {}; prev = 0.0
    for i, k in enumerate(keys):
        prev = max(prev, min(1.0, (m - i) * ps[k])); adj[k] = prev
    return adj


def krr(Xtr, Ytr, Xte, lam):
    mu = Xtr.mean(0); ym = Ytr.mean(0)
    K = (Xtr - mu) @ (Xtr - mu).T
    a = np.linalg.solve(K + lam * np.trace(K) / len(K) * np.eye(len(K)), Ytr - ym)
    return (Xte - mu) @ (Xtr - mu).T @ a + ym


def analyze(d: dict, Y: dict, G: np.ndarray, V: np.ndarray, rng, s3_labels=None, n_boot=None) -> dict:
    n_boot = n_boot or B
    names = d["dir_names"]; ix = {n: i for i, n in enumerate(names)}
    items = d["items"]; Dm = np.array([[it[k] for k in d["vars"]] for it in items], float)
    frames = np.array([it["frame"] for it in items])
    fr = np.unique(frames); nF = len(fr)
    half1 = np.flatnonzero(fr < fr[nF // 2]); half2 = np.flatnonzero(fr >= fr[nF // 2])
    h1 = np.zeros(nF); h1[half1] = 1; h2 = 1 - h1
    y0 = Y["y0"].astype(float)
    yp = np.array([Y[f"{n}|+1"] for n in names], float); ym = np.array([Y[f"{n}|-1"] for n in names], float)
    lin = (G.astype(float) @ V.astype(float).T).T
    XtX, Xty = frame_stats(Dm, frames, y0, yp, ym)
    _, Xty_l = frame_stats(Dm, frames, y0, y0 + lin, y0 - lin)
    S0 = frame_stats0(Dm, frames, y0)
    lab = d["labels"]; E, S, T = lab["e"], lab["s"], lab["t"]
    idx = lambda pre, h, ls: np.array([ix[f"{pre}{h}:{x}"] for x in ls])
    eF, eA, eB = (idx("e", h, E) for h in "FAB")
    sF, sA, sB = (idx("s", h, S) for h in "FAB")
    tF = idx("t", "F", T)
    grp = np.array([GROUP[e] for e in E])

    def bank_fit(TH, TL, ls, lt, s_mask=None):
        """Calibration on the resampled bank (optionally only subreddits in s_mask). Returns sd, full coefs, the
        bank rows (S first), LOO predictions per row, and LOO coefs for given subreddit label indices."""
        ls_ = ls if s_mask is None else ls[s_mask[ls]]
        rows = np.concatenate([sF[ls_], tF[lt]])
        u, inv, cnt = np.unique(rows, return_inverse=True, return_counts=True)
        w = cnt.astype(float); xb, yb = TL[u], TH[u]
        sd = wsd(yb, w)
        (a0, b0), (al, bl) = calib(xb, yb, w)
        pos = {k: i for i, k in enumerate(u)}

        def cs(sidx):
            j = np.array([pos[sF[k]] for k in sidx])
            return al[j], bl[j]
        return {"sd": sd, "ab": (a0, b0), "rows": rows, "nS": len(ls_), "loo": (al + bl * xb)[inv], "cs": cs}

    def res_full(TH, TL, ii, ab, sd):
        return (TH[ii] - (ab[0] + ab[1] * TL[ii])) / sd

    def additive(Tl, Ll, bl, Te, Le, be, l_set, e_set, s_l, s_e, le, ls, shuffle=None):
        """Learning side (Tl, Ll, bank bl, label sets l_set / s_l) -> evaluation side; residuals on both sides are
        standardized by the learning side's SD."""
        sd = bl["sd"]
        RL = (Tl[l_set[le]] - (bl["ab"][0] + bl["ab"][1] * Ll[l_set[le]])) / sd
        RE = (Te[e_set[le]] - (be["ab"][0] + be["ab"][1] * Le[e_set[le]])) / sd
        al, bb = bl["cs"](ls); ae, be_ = be["cs"](ls)
        SL = (Tl[s_l[ls]] - (al + bb * Ll[s_l[ls]])) / sd
        SE = (Te[s_e[ls]] - (ae + be_ * Le[s_e[ls]])) / sd
        g = grp[le]
        gm = np.array([RL[(g == g[i]) & (le != le[i])].mean(0) if np.any((g == g[i]) & (le != le[i]))
                       else np.zeros(4) for i in range(len(le))])
        ce, cs_ = np.mean(RE ** 2), np.mean(SE ** 2)
        out = [ce, np.mean((RE - RL) ** 2), np.mean((RE - gm) ** 2), cs_, np.mean((SE - SL) ** 2)]
        if shuffle is not None:
            out.append(np.mean([np.mean((RE - RL[p]) ** 2) for p in shuffle]))
        return np.array(out)

    def stats(wf, le, ls, lt, full=False):
        TH = theta(XtX, Xty, wf); TL = theta(XtX, Xty_l, wf); b0 = beta0(S0, wf)
        out = {"beta": b0, "points_V": TH[ix["points"], 0]}
        out["h1_e"] = r_cols(TH[eA[le]], TH[eB[le]]); out["h1_s"] = r_cols(TH[sA[ls]], TH[sB[ls]])
        bk = bank_fit(TH, TL, ls, lt); sd, ab, cs = bk["sd"], bk["ab"], bk["cs"]
        Rb = (TH[bk["rows"]] - bk["loo"]) / sd; isS = np.arange(len(Rb)) < bk["nS"]
        Re = res_full(TH, TL, eF[le], ab, sd)
        out["mse"] = np.array([np.mean(Re ** 2), np.mean(Rb[isS] ** 2), np.mean(Rb[~isS] ** 2)])
        rE = r_cols(res_full(TH, TL, eA[le], ab, sd), res_full(TH, TL, eB[le], ab, sd))
        a_s, b_s = cs(ls)
        rS = r_cols((TH[sA[ls]] - (a_s + b_s * TL[sA[ls]])) / sd, (TH[sB[ls]] - (a_s + b_s * TL[sB[ls]])) / sd)
        out["h3a_rE"], out["h3a_rS"] = rE, rS
        T1, L1 = theta(XtX, Xty, wf * h1), theta(XtX, Xty_l, wf * h1)
        T2, L2 = theta(XtX, Xty, wf * h2), theta(XtX, Xty_l, wf * h2)
        b1, b2 = bank_fit(T1, L1, ls, lt), bank_fit(T2, L2, ls, lt)
        shuf = None
        if full:
            prng = np.random.default_rng(SEED + 3)
            shuf = [prng.permutation(len(le)) for _ in range(200)]
        orients = [(T1, L1, b1, T2, L2, b2, eA, eB, sA, sB), (T2, L2, b2, T1, L1, b1, eB, eA, sB, sA),
                   (T2, L2, b2, T1, L1, b1, eA, eB, sA, sB), (T1, L1, b1, T2, L2, b2, eB, eA, sB, sA)]
        out["h3b"] = np.mean([additive(*o[:6], o[6], o[7], o[8], o[9], le, ls, shuf) for o in orients], 0)
        if full:
            out.update(TH=TH, TL=TL, sd=sd, ab=ab, cs=cs, bk=bk, b1=b1, b2=b2, T1=T1, L1=L1, T2=T2, L2=L2)
            out["r_e"] = r_cols(TH[eF[le]], ab[0] + ab[1] * TL[eF[le]])
            out["r_heldout_S"] = r_cols(TH[bk["rows"]][isS], bk["loo"][isS])
            out["r_heldout_ST"] = r_cols(TH[bk["rows"]], bk["loo"])
            out["heldout_nmse_S"] = float(np.mean(Rb[isS] ** 2))
        return out

    ar = lambda n: np.arange(n)
    full = stats(np.ones(nF), ar(len(E)), ar(len(S)), ar(len(T)), full=True)
    keys = ("beta", "points_V", "mse", "h3a_rE", "h3a_rS", "h3b", "h1_e", "h1_s")
    reps = []
    for _ in range(n_boot):
        wf = np.zeros(nF)
        for hh in (half1, half2):
            wf += np.bincount(rng.choice(hh, len(hh)), minlength=nF)
        o = stats(wf, rng.integers(0, len(E), len(E)), rng.integers(0, len(S), len(S)), rng.integers(0, len(T), len(T)))
        reps.append({k: o[k] for k in keys})
    valid = np.array([all(np.all(np.isfinite(r[k])) for k in keys) for r in reps])
    reps = [r for r, v in zip(reps, valid) if v]
    n_valid = len(reps)
    stack = lambda k: np.array([r[k] for r in reps])
    pct = lambda x, q: np.percentile(x, q, axis=0)
    P = lambda cond: float(np.mean(cond))

    # gates
    bs = stack("beta"); pv = stack("points_V")
    rdy = [d["dirs"][n]["r_dy_linear"] for n in names if n[:2] in ("sF", "tF")]
    g = {"G1": bool(pct(bs[:, 0], 2.5) > 0 and pct(bs[:, 1], 97.5) < 0), "G2": bool(pct(pv, 2.5) > 0),
         "G3a": bool(np.median(rdy) >= G3A_MIN), "G3b": bool(np.all(full["r_heldout_S"] >= G3B_MIN))}
    gates = {**g, "beta0": dict(zip(V4, np.round(full["beta"], 4))), "G3a_median_r_dy": round(float(np.median(rdy)), 3),
             "G3b_heldout_r_S": dict(zip(V4, np.round(full["r_heldout_S"], 3))),
             "heldout_r_S_and_T": dict(zip(V4, np.round(full["r_heldout_ST"], 3))),
             "heldout_nmse_S": round(full["heldout_nmse_S"], 4), "heldout_rmse_S": round(float(np.sqrt(full["heldout_nmse_S"])), 4)}
    failed = [k for k in ("G1", "G2") if not g[k]] + (["G3"] if not (g["G3a"] and g["G3b"]) else [])

    # H2
    mse = stack("mse"); R = mse[:, 0] / mse[:, 1]; Dd = np.sqrt(mse[:, 0]) - np.sqrt(mse[:, 1])
    p_within = max(P(R >= DELTA), P(Dd >= EPS)); p_worse = max(P(R <= DELTA), P(Dd <= EPS))
    ps = {"H2": min(1.0, 2 * min(p_within, p_worse))}
    # H3a
    rE, rS = stack("h3a_rE"), stack("h3a_rS")
    for j, v in enumerate(V4):
        ps[f"H3a_{v}"] = max(P(rE[:, j] <= 0), P(rE[:, j] - rS[:, j] <= 0))
    # H3b
    hb = stack("h3b"); redE = hb[:, 0] - hb[:, 1]; redS = hb[:, 3] - hb[:, 4]
    ps["H3b"] = max(P(redE <= 0), P(redE - redS <= 0))
    adj = holm(ps)
    order = sorted(ps, key=lambda k: (ps[k], list(ps).index(k)))
    lvl = {k: ALPHA / (len(ps) - order.index(k)) for k in ps}  # Holm step level (one-sided), by unadjusted order
    q = 100 * lvl["H2"] / 2
    bounds = {"level_one_sided": lvl["H2"] / 2, "R": [round(float(pct(R, q)), 3), round(float(pct(R, 100 - q)), 3)],
              "D": [round(float(pct(Dd, q)), 4), round(float(pct(Dd, 100 - q)), 4)]}
    ok_boot = n_valid >= VALID_MIN * n_boot
    h2_call = ("within" if p_within <= p_worse else "worse") if adj["H2"] < ALPHA else "undecided"
    h3a_vars = [v for v in V4 if adj[f"H3a_{v}"] < ALPHA]
    h3a_sig, h3b_sig = bool(h3a_vars), adj["H3b"] < ALPHA
    fb = full["h3b"]
    h3c_val = float(np.sqrt(fb[0]) - np.sqrt(fb[1])); h3c = h3c_val >= H3C_MIN
    if h3a_sig and h3b_sig:
        h3_call, h3_detail = ("strong", "H3a, H3b and H3c") if h3c else ("weak", "H3a and H3b; improvement below .05")
    elif h3a_sig:
        h3_call, h3_detail = "weak", "H3a only (residuals replicate)"
    elif h3b_sig:
        h3_call, h3_detail = "weak", "H3b only (additive prediction helps)"
    else:
        h3_call, h3_detail = "none", "no evidence of an additional component"
    if not ok_boot:
        h2_call, h3_call, h3_detail = "undecided", "undecided", f"only {n_valid} valid replicates"
    if failed:
        reading = GATE_READING[failed[0]]
    elif not ok_boot:
        reading = "no conclusion (too few valid bootstrap replicates)"
    else:
        reading = READING[(h2_call, h3_call)]
    confirm = {"H2_call": h2_call, "H3_call": h3_call, "H3_detail": h3_detail, "H3a_variables": h3a_vars}
    if failed:
        confirm = {"H2_call": "not_tested", "H3_call": "not_tested", "failed_gates": failed, "reference": confirm}

    TH, TL, sd, ab, cs, bk = full["TH"], full["TL"], full["sd"], full["ab"], full["cs"], full["bk"]
    # S1: raw symmetric residual RMS, same directions at x0.5 / x1 / x2
    s1 = {}
    s1s = d.get("s1_subreddits")
    if s1s and any("|x0.5|" in k for k in Y):
        for pre, ls_ in (("e", E), ("s", s1s)):
            kk = [f"{pre}F:{x}" for x in ls_]
            for s in ("0.5", "1", "2"):
                vals = []
                for n in kk:
                    if s == "1":
                        th_s = TH[ix[n]]
                    else:
                        A, Bt = frame_stats(Dm, frames, y0, Y[f"{n}|x{s}|+1"][None].astype(float), Y[f"{n}|x{s}|-1"][None].astype(float))
                        th_s = theta(A, Bt, np.ones(nF))[0]
                    vals.append(np.mean(((th_s - float(s) * TL[ix[n]]) / sd) ** 2))
                s1[f"{pre}_x{s}_rms"] = round(float(np.sqrt(np.mean(vals))), 4)
        s1["expected_ratio_if_third_order"] = {"x0.5/x1": 0.125, "x2/x1": 8.0}

    # S2: effect-size matched, subreddit A/B with label-LOO calibration, bootstrap over emotion labels
    sidx = {k: j for j, k in enumerate(np.r_[sA, sB])}
    err_e = {k: float(np.mean(res_full(TH, TL, k, ab, sd) ** 2)) for k in np.r_[eA, eB]}
    a_s, b_s = cs(np.r_[ar(len(S)), ar(len(S))])
    err_s = {k: float(np.mean(((TH[k] - (a_s[j] + b_s[j] * TL[k])) / sd) ** 2)) for k, j in sidx.items()}
    size = {k: float(np.linalg.norm(TL[k])) for k in list(err_e) + list(err_s)}
    cal_w = 0.1 * np.std(list(size.values()))
    free = set(err_s); pairs = []
    for k in sorted(err_e, key=lambda k: size[k]):
        best = min(free, key=lambda s: abs(size[s] - size[k]), default=None)
        if best is not None and abs(size[best] - size[k]) <= cal_w:
            pairs.append((k, best)); free.remove(best)
    elab = {k: names[k][3:] for k in err_e}
    pl = np.array([elab[a] for a, _ in pairs]); dlt = np.array([err_e[a] - err_s[b] for a, b in pairs])
    ul = np.unique(pl); prng = np.random.default_rng(SEED + 2); s2bs = []
    for _ in range(2000):
        pick = prng.choice(ul, len(ul))
        s2bs.append(np.mean(np.concatenate([dlt[pl == u] for u in pick])))

    # S3: balanced subreddits (evaluation only; and recalibrated with the 30 + T)
    s3 = None
    if s3_labels is not None:
        mask = np.array([x in set(s3_labels) for x in S])
        Rb = (TH[bk["rows"]] - bk["loo"]) / sd
        ev = float(np.mean(Rb[:bk["nS"]][mask] ** 2))
        bk3 = bank_fit(TH, TL, ar(len(S)), ar(len(T)), s_mask=mask)
        Rb3 = (TH[bk3["rows"]] - bk3["loo"]) / bk3["sd"]
        e3 = float(np.mean(res_full(TH, TL, eF, bk3["ab"], bk3["sd"]) ** 2))
        s3 = {"eval_only": {"nmse_E": round(float(full["mse"][0]), 4), "nmse_S30": round(ev, 4), "R": round(float(full["mse"][0] / ev), 3)},
              "recalibrated": {"nmse_E": round(e3, 4), "nmse_S30": round(float(np.mean(Rb3[:bk3["nS"]] ** 2)), 4),
                               "R": round(e3 / float(np.mean(Rb3[:bk3["nS"]] ** 2)), 3), "note": "scale = SD of the 30 + T bank"}}

    # S4: calibrate on one frame half, predict the other
    s4 = []
    for (Ta, La, ba), (Tb, Lb) in (((full["T1"], full["L1"], full["b1"]), (full["T2"], full["L2"])),
                                   ((full["T2"], full["L2"], full["b2"]), (full["T1"], full["L1"]))):
        a_, b_ = ba["ab"]; ae, be_ = ba["cs"](ar(len(S)))
        s4.append([np.mean(((Tb[eF] - (a_ + b_ * Lb[eF])) / ba["sd"]) ** 2),
                   np.mean(((Tb[sF] - (ae + be_ * Lb[sF])) / ba["sd"]) ** 2)])
    s4 = np.mean(s4, 0)

    # S5: kernel ridge on direction vectors (lambda by inner leave-one-label-out on the training labels)
    Xb = V[np.r_[sF, tF]].astype(float); Yb = TH[np.r_[sF, tF]]; nb = len(Xb)

    def choose_lam(tr):
        best, bl = None, np.inf
        for lam in LAMBDAS:
            e = 0.0
            for i in tr:
                tt = tr[tr != i]
                e += np.sum(((krr(Xb[tt], Yb[tt], Xb[i:i + 1], lam)[0] - Yb[i]) / sd) ** 2)
            if e < bl:
                best, bl = lam, e
        return best
    loo5 = np.array([krr(Xb[np.r_[:i, i + 1:nb]], Yb[np.r_[:i, i + 1:nb]], Xb[i:i + 1],
                         choose_lam(np.r_[:i, i + 1:nb]))[0] for i in range(nb)])
    lam_all = choose_lam(np.arange(nb))
    pe5 = krr(Xb, Yb, V[eF].astype(float), lam_all)
    Xc = Xb - Xb.mean(0); _, Sv, Wt = np.linalg.svd(Xc, full_matrices=False)
    kk = int(np.searchsorted(np.cumsum(Sv ** 2) / np.sum(Sv ** 2), 0.9)) + 1
    span = lambda X: np.linalg.norm((X - Xb.mean(0)) @ Wt[:kk].T, axis=1) / np.linalg.norm(X - Xb.mean(0), axis=1)
    s5 = {"lambda_emotion": lam_all, "nmse_E": round(float(np.mean(((pe5 - TH[eF]) / sd) ** 2)), 4),
          "nmse_S_heldout": round(float(np.mean(((loo5[:len(sF)] - Yb[:len(sF)]) / sd) ** 2)), 4),
          "frac_in_bank_span": {"emotion": round(float(np.median(span(V[eF].astype(float)))), 3),
                                "bank": round(float(np.median(span(Xb))), 3)}}

    # S6
    Fset = np.concatenate([eF, sF]); typ = np.array(["e"] * len(eF) + ["s"] * len(sF))
    Pz = TH[Fset]; Pz = (Pz - Pz.mean(0)) / Pz.std(0)
    U = V[Fset] / np.linalg.norm(V[Fset], axis=1, keepdims=True)
    GV = G.astype(float) @ V[Fset].astype(float).T
    iu = np.triu_indices(len(Fset), 1)
    prof, cos, sens = np.corrcoef(Pz)[iu], (U @ U.T)[iu], np.corrcoef(GV.T)[iu]
    pt = np.array(["".join(sorted(a + b)) for a, b in zip(typ[iu[0]], typ[iu[1]])])
    s6 = {k: {"r_cos": round(float(np.corrcoef(cos[pt == k], prof[pt == k])[0, 1]), 3),
              "r_sens": round(float(np.corrcoef(sens[pt == k], prof[pt == k])[0, 1]), 3)} for k in ("ee", "ss", "es")}

    bi = full["beta"]
    gain = lambda th: float(th @ bi / (bi @ bi))
    return {
        "n_boot": n_boot, "n_valid": n_valid, "gates": gates, "confirmatory": confirm, "reading": reading,
        "H1": {"emotion": dict(zip(V4, np.round(full["h1_e"], 3))), "subreddit": dict(zip(V4, np.round(full["h1_s"], 3))),
               "e_minus_s_ci95_uncorrected": {v: list(np.round(pct(stack("h1_e")[:, j] - stack("h1_s")[:, j], [2.5, 97.5]), 3))
                                              for j, v in enumerate(V4)}},
        "H2": {"nmse_E_S_T": [round(float(x), 4) for x in full["mse"]], "R": round(float(full["mse"][0] / full["mse"][1]), 3),
               "D": round(float(np.sqrt(full["mse"][0]) - np.sqrt(full["mse"][1])), 4), "bounds_at_holm_level": bounds,
               "p_within": p_within, "p_worse": p_worse, "p_H2": ps["H2"], "p_H2_holm": adj["H2"],
               "R_exceeds_delta": bool(full["mse"][0] / full["mse"][1] > DELTA),
               "D_exceeds_eps": bool(np.sqrt(full["mse"][0]) - np.sqrt(full["mse"][1]) > EPS),
               "r_emotion": dict(zip(V4, np.round(full["r_e"], 3))),
               "ratio_T_S": round(float(full["mse"][2] / full["mse"][1]), 3),
               "gain_emotion_mean": round(float(np.mean([gain(TH[k]) for k in eF])), 4)},
        "H3a": {"rE": dict(zip(V4, np.round(full["h3a_rE"], 3))), "rS": dict(zip(V4, np.round(full["h3a_rS"], 3))),
                "p": {v: ps[f"H3a_{v}"] for v in V4}, "p_holm": {v: adj[f"H3a_{v}"] for v in V4}, "supported_variables": h3a_vars},
        "H3b": {"nmse_common_E": round(float(fb[0]), 4), "nmse_label_E": round(float(fb[1]), 4),
                "nmse_group_E": round(float(fb[2]), 4), "nmse_shuffled_label_E": round(float(fb[5]), 4),
                "reduction_E": round(float(fb[0] - fb[1]), 4), "relative_reduction_E": round(float((fb[0] - fb[1]) / fb[0]), 3),
                "nmse_common_S": round(float(fb[3]), 4), "reduction_S": round(float(fb[3] - fb[4]), 4),
                "relative_reduction_S": round(float((fb[3] - fb[4]) / fb[3]), 3), "p": ps["H3b"], "p_holm": adj["H3b"]},
        "H3c": {"rmse_reduction": round(h3c_val, 4), "criterion": H3C_MIN, "point_estimate_meets": bool(h3c)},
        "holm": {"p": ps, "p_adjusted": adj, "order": order},
        "S1_strength": s1, "S2_effect_size_matched": {"n_pairs": len(pairs), "mean_diff_E_minus_S": round(float(dlt.mean()), 4),
                                                      "diff_ci95_by_emotion_label": [round(float(x), 4) for x in np.percentile(s2bs, [2.5, 97.5])]},
        "S3_balanced_subreddits": s3,
        "S4_frame_split": {"nmse_E": round(float(s4[0]), 4), "nmse_S": round(float(s4[1]), 4), "R": round(float(s4[0] / s4[1]), 3)},
        "S5_ridge": s5, "S6_similarity": s6,
        "S7_instruct_delta_beta": {k: list(np.round(np.array(v["beta"][1:]) - np.array(d["beta_noint"][1:]), 3))
                                   for k, v in d["instruct"].items()},
    }


def synthetic(emotion_extra: float = 0.0, seed: int = 0, noise_extra: float = 0.0, flip_c: bool = False,
              extra_frames: str = "all", base_noise: float = 0.0):
    """Simulated run. y responds linearly to G v; emotions may get an extra term that is the same across text sets
    (emotion_extra, replicable) or independent per direction (noise_extra, not replicable); extra_frames = "first"
    restricts the replicable term to frames 0-7. flip_c gives beta_C > 0 (G1 fails). base_noise adds an independent
    per-direction term to every direction except points (a stand-in for higher-order effects in all families)."""
    rng = np.random.default_rng(seed)
    E = sorted(GROUP)[:20]; S = [f"s{i}" for i in range(60)]; T = [f"t{i}" for i in range(19)]
    items = [{"id": i, "frame": i // 162, "swap": i % 2, "dV": rng.integers(-1, 2), "dC": rng.integers(-1, 2),
              "dD": rng.integers(-1, 2), "dG": rng.integers(-1, 2)} for i in range(2592)]
    Dm = np.array([[it[k] for k in ("dV", "dC", "dD", "dG")] for it in items], float)
    fr = np.array([it["frame"] for it in items])
    dim = 64; beta = np.array([1.0, 1.0 if flip_c else -1.0, 0.5, 0.8])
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
    fmask = (fr < 8).astype(float) if extra_frames == "first" else np.ones(len(items))
    dirs = {}
    for n, v in zip(names, V):
        add = 0.0
        if n[0] == "e" and n[1] in "FAB":
            add = (Dm @ extra[n[3:]]) * emotion_extra * fmask + (Dm @ rng.standard_normal(4)) * noise_extra
        if n != "points":
            add = add + (Dm @ rng.standard_normal(4)) * base_noise
        for a in (1, -1):
            Y[f"{n}|{a:+d}"] = y0 + a * (G @ v + add) + 0.2 * rng.standard_normal(len(items))
        dirs[n] = {"r_dy_linear": 0.95}
    d = {"dir_names": names, "items": items, "vars": ["dV", "dC", "dD", "dG"], "labels": {"e": E, "s": S, "t": T},
         "dirs": dirs, "beta_noint": [0, *beta], "instruct": {}}
    return d, Y, G, V


def main() -> None:
    if sys.argv[1] == "--synthetic":
        nb = int(sys.argv[2]) if len(sys.argv) > 2 else 200
        scen = {"null": {}, "clear_extra": {"emotion_extra": 0.5}, "small_extra": {"emotion_extra": 0.03},
                "unreplicable_noise": {"noise_extra": 0.15}, "extra_first_frames_only": {"emotion_extra": 0.5, "extra_frames": "first"},
                "G1_fail": {"flip_c": True},
                # near the H2 / H3 boundaries (external review 10, recommendation)
                "extra_0.10": {"emotion_extra": 0.10}, "extra_0.20": {"emotion_extra": 0.20},
                "extra_0.30": {"emotion_extra": 0.30}, "noise_0.30": {"noise_extra": 0.30},
                # every family has an independent residual, as in the pilot (base_noise)
                "base_null": {"base_noise": 0.15}, "base_extra_0.10": {"base_noise": 0.15, "emotion_extra": 0.10},
                "base_extra_0.20": {"base_noise": 0.15, "emotion_extra": 0.20},
                "base_noise_E": {"base_noise": 0.15, "noise_extra": 0.15}}
        pick = sys.argv[3:] or list(scen)
        for k, kw in ((k, scen[k]) for k in pick):
            out = analyze(*synthetic(**kw), np.random.default_rng(SEED), s3_labels=[f"s{i}" for i in range(30)], n_boot=nb)
            print(k, json.dumps({"confirmatory": out["confirmatory"], "reading": out["reading"],
                                 "R": out["H2"]["R"], "D": out["H2"]["D"], "bounds": out["H2"]["bounds_at_holm_level"],
                                 "H3a_rE": out["H3a"]["rE"], "H3b_red": [out["H3b"]["reduction_E"], out["H3b"]["reduction_S"],
                                                                         out["H3b"]["nmse_shuffled_label_E"]],
                                 "H3c": out["H3c"]["rmse_reduction"], "gates": {g: out["gates"][g] for g in ("G1", "G2", "G3a", "G3b")},
                                 "n_valid": out["n_valid"]}, default=float), flush=True)
        return
    rdir = Path(sys.argv[1]); keys = sys.argv[2:] or list(MODELS); out = {}
    s3p = rdir / "s3_labels.json"
    s3 = json.loads(s3p.read_text())["labels"] if s3p.exists() else None
    for key in keys:
        stem = rdir / f"confirm_v7_{key}_L{MODELS[key]}"
        d = json.loads(stem.with_suffix(".json").read_text()); Y = dict(np.load(stem.with_suffix(".npz")))
        G = np.load(f"{stem}_grad.npy"); V = np.load(f"{stem}_dirs.npy")
        out[key] = analyze(d, Y, G, V, np.random.default_rng(SEED), s3_labels=s3)
        print(key, out[key]["confirmatory"], out[key]["reading"], flush=True)
    (rdir / "confirm_v7_summary.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
