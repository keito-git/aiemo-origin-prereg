#!/usr/bin/env python3
"""
confirm_v7_analyze.py - analysis of confirm_v7_run.py (prereg v7; DRAFT until published).
Per model:
  fits   y = b0 + beta.D + gamma a + theta.(a D) on the 16 frames, from per-frame sufficient statistics, so that
         frame resampling (weights over the 16 frames; the two position swaps of a frame stay together) only
         re-sums 10 x 10 matrices. The same fit on y0 +/- G v gives the first-order prediction theta_lin.
  gates  G1 beta_V > 0 and beta_C < 0 (95% frame-bootstrap intervals); G2 lower 95% bound of theta_V(points) > 0;
         G3 median r(dy, a G v) over subreddit and 20NG full-set directions >= .80.
  H1     split-half r(A, B) over labels, emotion and subreddit, per variable (V, C, D, G, gain); report only.
  H2     calibration theta_j ~ a_j + b_j theta_lin,j on the full-set bank (subreddit + 20NG, no emotion);
         held-out = leave-one-label-out. Error = mean over the 5 variables of the squared error in units of the
         bank SD of theta. Statistic: ratio MSE_E / MSE_S. Same-principle if the upper one-sided bound < DELTA;
         harder if the lower bound > DELTA; else undecided (bounds at the Holm-adjusted level).
  H3a    r(A, B) of emotion residuals minus r(A, B) of subreddit residuals, per variable (5 tests, Holm within).
  H3b    variance of the emotion full-set residuals explained by the GoEmotions sentiment groups (mean R^2 over the
         5 variables) vs 1,000 random reassignments of emotions to groups of the same sizes.
  R      cosine vs sensitivity-weighted similarity; instruction delta-beta; MSE_T / MSE_S.
Resampling: two-stage bootstrap (frames, then labels within each family; all sets of a label move together),
B = 10,000, seed 20270205. Holm over {H2, H3a (adjusted inside), H3b} per model, one-sided alpha .05.
Usage: python confirm_v7_analyze.py <results_dir> [models...]  ->  <results_dir>/confirm_v7_summary.json
       python confirm_v7_analyze.py --synthetic   (checks on simulated data)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

MODELS = {"gemma": 21, "mistral": 16, "llama": 16}
NAMES = ("V", "C", "D", "G", "gain")
DELTA, ALPHA, B, SEED = 2.2, 0.05, 10000, 20270205
GROUP = {**{e: "pos" for e in ("admiration", "amusement", "approval", "caring", "desire", "excitement",
                               "gratitude", "joy", "love", "optimism", "pride", "relief")},
         **{e: "neg" for e in ("anger", "annoyance", "disappointment", "disapproval", "disgust", "embarrassment",
                               "fear", "grief", "nervousness", "remorse", "sadness")},
         **{e: "amb" for e in ("confusion", "curiosity", "realization", "surprise")}}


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
    """Weighted solve; returns (ndir, 5) = theta V C D G and gain, and beta."""
    A = np.tensordot(w, XtX, 1); Bv = np.tensordot(w, Xty, 1)
    b = np.linalg.solve(A, Bv.T).T
    beta, th = b[:, 1:5], b[:, 6:10]
    gain = (th * beta).sum(1) / (beta * beta).sum(1)
    return np.column_stack([th, gain]), beta[0]


def r_cols(A, Bm):
    a = A - A.mean(0); b = Bm - Bm.mean(0)
    return (a * b).sum(0) / np.sqrt((a * a).sum(0) * (b * b).sum(0))


def lincal_loo(xb, yb, wb, xq=None):
    """Per-variable y = a + b x on the bank with weights wb. Returns LOO predictions for the bank (each point
    left out with all its weight) and, if xq is given, predictions for xq from the full bank."""
    Sw = wb.sum(); Sx = (wb[:, None] * xb).sum(0); Sy = (wb[:, None] * yb).sum(0)
    Sxx = (wb[:, None] * xb * xb).sum(0); Sxy = (wb[:, None] * xb * yb).sum(0)

    def coef(sw, sx, sy, sxx, sxy):
        bb = (sw * sxy - sx * sy) / (sw * sxx - sx * sx)
        return (sy - bb * sx) / sw, bb

    w = wb[:, None]
    a, bb = coef(Sw - wb[:, None], Sx - w * xb, Sy - w * yb, Sxx - w * xb * xb, Sxy - w * xb * yb)
    loo = a + bb * xb
    if xq is None:
        return loo
    a, bb = coef(Sw, Sx, Sy, Sxx, Sxy)
    return loo, a + bb * xq


def group_r2(R, g):
    out = []
    for j in range(R.shape[1]):
        x = R[:, j]; m = np.zeros_like(x)
        for u in np.unique(g):
            m[g == u] = x[g == u].mean()
        out.append(np.var(m) / np.var(x))
    return float(np.mean(out))


def holm(ps: dict) -> dict:
    keys = sorted(ps, key=ps.get); m = len(keys); adj = {}; prev = 0.0
    for i, k in enumerate(keys):
        prev = max(prev, min(1.0, (m - i) * ps[k])); adj[k] = prev
    return adj


def analyze(d: dict, Y: dict, G: np.ndarray, V: np.ndarray, rng) -> dict:
    names = d["dir_names"]; ix = {n: i for i, n in enumerate(names)}
    items = d["items"]; Dm = np.array([[it[k] for k in d["vars"]] for it in items], float)
    frames = np.array([it["frame"] for it in items])
    y0 = Y["y0"].astype(float)
    yp = np.array([Y[f"{n}|+1"] for n in names], float); ym = np.array([Y[f"{n}|-1"] for n in names], float)
    lin = (G.astype(float) @ V.astype(float).T).T  # (ndir, items)
    XtX, Xty = frame_stats(Dm, frames, y0, yp, ym)
    _, Xty_l = frame_stats(Dm, frames, y0, y0 + lin, y0 - lin)
    nF = len(XtX)
    lab = d["labels"]
    E, S, T = lab["e"], lab["s"], lab["t"]
    idx = lambda pre, h, ls: np.array([ix[f"{pre}{h}:{x}"] for x in ls])
    eF, eA, eB = (idx("e", h, E) for h in "FAB")
    sF, sA, sB = (idx("s", h, S) for h in "FAB")
    tF = idx("t", "F", T)
    grp = np.array([GROUP[e] for e in E])

    def stats(wf, le, ls, lt):
        TH, beta = theta(XtX, Xty, wf); TL, _ = theta(XtX, Xty_l, wf)
        out = {"beta": beta, "points_V": TH[ix["points"], 0]}
        # H1
        out["h1_e"] = r_cols(TH[eA[le]], TH[eB[le]]); out["h1_s"] = r_cols(TH[sA[ls]], TH[sB[ls]])
        # H2: bank = S and T full sets (resampled labels); LOO by label
        bank = np.concatenate([sF[ls], tF[lt]]); isS = np.r_[np.ones(len(ls), bool), np.zeros(len(lt), bool)]
        u, inv, cnt = np.unique(bank, return_inverse=True, return_counts=True)
        xb, yb = TL[u], TH[u]; sd = yb.std(0)  # unique bank directions with bootstrap counts as weights
        loo, pe = lincal_loo(xb, yb, cnt.astype(float), TL[eF[le]])
        err_b = (((yb - loo) / sd) ** 2).mean(1)[inv]
        mse_e = float((((TH[eF[le]] - pe) / sd) ** 2).mean())
        out["mse"] = np.array([mse_e, err_b[isS].mean(), err_b[~isS].mean()])
        out["r_e"] = r_cols(pe, TH[eF[le]])
        # H3a: residuals of half-set directions under the full-bank calibration (both families)
        a_all, b_all = lincal_coef(xb, yb, cnt.astype(float))
        res = lambda ii: (TH[ii] - (a_all + b_all * TL[ii])) / sd
        out["h3a"] = r_cols(res(eA[le]), res(eB[le])) - r_cols(res(sA[ls]), res(sB[ls]))
        return out, TH, TL, sd, (a_all, b_all)

    def lincal_coef(xb, yb, w):
        Sw = w.sum(); Sx = w @ xb; Sy = w @ yb; Sxx = w @ (xb * xb); Sxy = w @ (xb * yb)
        bb = (Sw * Sxy - Sx * Sy) / (Sw * Sxx - Sx * Sx)
        return (Sy - bb * Sx) / Sw, bb

    ar = lambda n: np.arange(n)
    full, TH, TL, sd, (a0, b0) = stats(np.ones(nF), ar(len(E)), ar(len(S)), ar(len(T)))
    reps = []
    for _ in range(B):
        wf = np.bincount(rng.integers(0, nF, nF), minlength=nF).astype(float)
        reps.append(stats(wf, rng.integers(0, len(E), len(E)), rng.integers(0, len(S), len(S)),
                          rng.integers(0, len(T), len(T)))[0])
    stack = lambda k: np.array([r[k] for r in reps])
    pct = lambda x, q: np.nanpercentile(x, q, axis=0)

    # gates
    bs = stack("beta"); pv = stack("points_V")
    rdy = [d["dirs"][n]["r_dy_linear"] for n in names if n[:2] in ("sF", "tF")]
    gates = {"G1": bool(pct(bs[:, 0], 2.5) > 0 and pct(bs[:, 1], 97.5) < 0),
             "G2": bool(pct(pv, 2.5) > 0), "G3": bool(np.median(rdy) >= 0.80), "G3_median_r_dy": float(np.median(rdy))}

    # H2
    ratio = stack("mse")[:, 0] / stack("mse")[:, 1]
    p_same = float(np.mean(ratio >= DELTA))  # evidence for "not harder" needs ratio < DELTA
    p_harder = float(np.mean(ratio <= DELTA))
    # H3a (5 tests, Holm within)
    h3 = stack("h3a"); p3 = {v: float(np.mean(h3[:, j] <= 0)) for j, v in enumerate(NAMES)}
    p3_adj = holm(p3)
    # H3b permutation
    Re = (TH[eF] - (a0 + b0 * TL[eF])) / sd
    obs = group_r2(Re, grp)
    prng = np.random.default_rng(SEED + 1)
    null = [group_r2(Re, prng.permutation(grp)) for _ in range(1000)]
    p3b = float((1 + np.sum(np.array(null) >= obs)) / 1001)
    fam = holm({"H2": min(p_same, p_harder), "H3a": min(p3_adj.values()), "H3b": p3b})
    lvl = {k: ALPHA / (3 - sorted(fam, key=fam.get).index(k)) for k in fam}  # Holm step level per hypothesis
    lo, hi = pct(ratio, 100 * lvl["H2"]), pct(ratio, 100 * (1 - lvl["H2"]))
    h2_call = "same_principle" if hi < DELTA else "harder" if lo > DELTA else "undecided"
    if not gates["G3"]:
        h2_call = "principle_insufficient"
    h3_call = bool(fam["H3a"] < ALPHA or fam["H3b"] < ALPHA)
    table = {("same_principle", False): "shared function", ("same_principle", True): "partial specificity",
             ("harder", True): "partial specificity to emotion-specific", ("harder", False): "noisier emotion directions",
             ("undecided", False): "undecided", ("undecided", True): "undecided (residual present)",
             ("principle_insufficient", False): "principle insufficient", ("principle_insufficient", True): "principle insufficient"}
    # R
    Ugv = G.astype(float) @ V.astype(float).T  # items x dirs
    Fset = np.concatenate([eF, sF, tF])
    P = TH[Fset][:, :4]; P = (P - P.mean(0)) / P.std(0)
    U = V[Fset] / np.linalg.norm(V[Fset], axis=1, keepdims=True)
    iu = np.triu_indices(len(Fset), 1)
    prof = np.corrcoef(P)[iu]; cos = (U @ U.T)[iu]; sens = np.corrcoef(Ugv[:, Fset].T)[iu]
    bi = np.array(d["beta_noint"][1:])
    mse = stack("mse")
    return {
        "gates": gates,
        "H1": {"emotion": dict(zip(NAMES, np.round(full["h1_e"], 3))), "subreddit": dict(zip(NAMES, np.round(full["h1_s"], 3))),
               "e_minus_s_ci95": {v: list(np.round(pct(stack("h1_e")[:, j] - stack("h1_s")[:, j], [2.5, 97.5]), 3))
                                  for j, v in enumerate(NAMES)}},
        "H2": {"mse_emotion": round(full["mse"][0], 4), "mse_subreddit": round(full["mse"][1], 4),
               "mse_20ng": round(full["mse"][2], 4), "ratio_E_S": round(full["mse"][0] / full["mse"][1], 3),
               "ratio_bounds_holm": [round(float(lo), 3), round(float(hi), 3)], "delta": DELTA, "call": h2_call,
               "ratio_T_S": round(full["mse"][2] / full["mse"][1], 3),
               "ratio_T_S_ci95": list(np.round(pct(mse[:, 2] / mse[:, 1], [2.5, 97.5]), 3)),
               "r_emotion": dict(zip(NAMES, np.round(full["r_e"], 3)))},
        "H3a": {"diff": dict(zip(NAMES, np.round(full["h3a"], 3))), "p": p3, "p_holm_within": p3_adj},
        "H3b": {"group_r2": round(obs, 3), "null_mean": round(float(np.mean(null)), 3), "p": p3b},
        "holm_family": fam, "H3_call": h3_call, "reading": table[(h2_call, h3_call)],
        "R": {"r_cos_vs_profile": round(float(np.corrcoef(cos, prof)[0, 1]), 3),
              "r_sensitivity_vs_profile": round(float(np.corrcoef(sens, prof)[0, 1]), 3),
              "instruct_delta_beta": {k: list(np.round(np.array(v["beta"][1:]) - bi, 3)) for k, v in d["instruct"].items()}},
    }


def synthetic(emotion_extra: float, seed: int = 0):
    """Simulated run: y responds linearly to G v (plus noise); emotions get an extra, replicable term if asked."""
    rng = np.random.default_rng(seed)
    E = sorted(GROUP)[:21]; S = [f"s{i}" for i in range(60)]; T = [f"t{i}" for i in range(20)]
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
        B = 300
        for extra in (0.0, 0.5):
            out = analyze(*synthetic(extra), np.random.default_rng(SEED))
            print("emotion_extra", extra, json.dumps({k: out[k] for k in ("gates", "H2", "H3a", "H3b", "reading")}, default=float))
        return
    rdir = Path(sys.argv[1]); keys = sys.argv[2:] or list(MODELS); out = {}
    for key in keys:
        stem = rdir / f"confirm_v7_{key}_L{MODELS[key]}"
        d = json.loads(stem.with_suffix(".json").read_text()); Y = dict(np.load(stem.with_suffix(".npz")))
        G = np.load(f"{stem}_grad.npy"); V = np.load(f"{stem}_dirs.npy")
        out[key] = analyze(d, Y, G, V, np.random.default_rng(SEED))
        print(key, out[key]["gates"], out[key]["H2"]["call"], out[key]["reading"], flush=True)
    (rdir / "confirm_v7_summary.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
