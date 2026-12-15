#!/usr/bin/env python3
"""
analyze_stage7.py - analysis of pilot_stage7.py (external review 8). Exploratory.
(1) Same-corpus replication: emotion (27 x 150 texts) vs subreddit topics (68 x 150 texts, also the mean over
    2,000 random subsets of 27), r(A, B) per variable, nearest-neighbour identification, mean cos(A, B);
    20 Newsgroups for reference; emotions also after removing the sentiment-group means.
(2) First-order (gradient) prediction: per family, r between measured theta and the linear prediction G v, and the
    per-direction r between the measured and predicted change of y.
(3) H2 pilot - predicting emotion effects from non-emotion directions only (bank = subreddit + 20NG halves):
    ridge   theta = f(direction vector), linear kernel ridge; lambda chosen by leave-one-label-out CV in the bank
    lincal  theta = a + b * theta_linear per variable, a and b fitted on the bank (the gradient principle,
            calibrated without emotions)
    The reference is leave-one-label-out prediction of held-out bank labels (both halves of a label held out).
    Accuracy is r(pred, measured) over the evaluated directions; the 95% interval of emotion - held-out topic is a
    bootstrap over labels (2,000, seed 20270105).
(4) H3 pilot: are emotion residuals of (3) larger than held-out topic residuals, and do sentiment groups explain them?
(5) Similarity: does sensitivity-weighted similarity corr(G v_i, G v_j) predict profile similarity better than cosine?
(6) Instructions as prompt prefix: change of the bonus (V) and cost (C) weights vs no instruction.
Usage: python analyze_stage7.py <results_dir> [models...]  ->  <results_dir>/pilot_stage7_summary.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from analyze_review7_checks import GROUP, group_centre

MODELS = {"gemma": 21, "mistral": 16, "llama": 16}
NAMES = ("V", "C", "D", "G", "gain")
LAMBDAS = (1e-3, 1e-2, 1e-1, 1, 10, 100)


def r(a, b) -> float:
    return float(np.corrcoef(a, b)[0, 1])


def feats(x: dict) -> list[float]:
    return [*x["th"], x["gain"]]


def nn_acc(A, B) -> float:
    z = lambda X: (X - X.mean(0)) / X.std(0)
    Dm = ((z(A)[:, None, :] - z(B)[None, :, :]) ** 2).sum(-1)
    return float(np.mean(Dm.argmin(1) == np.arange(len(A))))


def labels(names, pre):
    return sorted(n[3:] for n in names if n.startswith(f"{pre}A:"))


def krr(Xtr, Ytr, Xte, lam):
    mu = Xtr.mean(0); ym = Ytr.mean(0)
    K = (Xtr - mu) @ (Xtr - mu).T
    a = np.linalg.solve(K + lam * np.trace(K) / len(K) * np.eye(len(K)), Ytr - ym)
    return (Xte - mu) @ (Xtr - mu).T @ a + ym


def main() -> None:
    rdir = Path(sys.argv[1]); keys = sys.argv[2:] or list(MODELS)
    out = {}
    for key in keys:
        L = MODELS[key]
        d = json.loads((rdir / f"pilot_stage7_{key}_L{L}.json").read_text())
        V = np.load(rdir / f"pilot_stage7_{key}_L{L}_dirs.npy").astype(np.float64)
        G = np.load(rdir / f"pilot_stage7_{key}_L{L}_grad.npy").astype(np.float64)
        names = d["dir_names"]; ix = {n: i for i, n in enumerate(names)}
        M = {n: np.array(feats(d["dirs"][n])) for n in names}
        Lin = {n: np.array(feats(d["dirs"][n]["linear"])) for n in names}
        U = V / np.linalg.norm(V, axis=1, keepdims=True)
        m = {"beta_noint": d["beta_noint"]}

        # (1) replication
        rng = np.random.default_rng(20270106)
        rep = {}
        prof = {}
        for pre in ("e", "s", "t"):
            lab = labels(names, pre)
            A = np.array([M[f"{pre}A:{x}"] for x in lab]); B = np.array([M[f"{pre}B:{x}"] for x in lab])
            prof[pre] = (lab, A, B)
            rep[pre] = {v: round(r(A[:, j], B[:, j]), 3) for j, v in enumerate(NAMES)}
            rep[pre]["nn_identification"] = round(nn_acc(A[:, :4], B[:, :4]), 2)
            rep[pre]["chance"] = round(1 / len(lab), 3)
            rep[pre]["mean_cos_A_B"] = round(float(np.mean([U[ix[f"{pre}A:{x}"]] @ U[ix[f"{pre}B:{x}"]] for x in lab])), 3)
        el, eA, eB = prof["e"]; sl, sA, sB = prof["s"]
        grp = np.array([GROUP[e] for e in el])
        rep["e_within_group"] = {v: round(r(group_centre(eA[:, j], grp), group_centre(eB[:, j], grp)), 3)
                                 for j, v in enumerate(NAMES)}
        subs = [rng.choice(len(sl), len(el), replace=False) for _ in range(2000)]
        rep["s_n27_mean"] = {v: round(float(np.mean([r(sA[s, j], sB[s, j]) for s in subs])), 3) for j, v in enumerate(NAMES)}
        rep["s_n27_nn_mean"] = round(float(np.mean([nn_acc(sA[s, :4], sB[s, :4]) for s in subs[:500]])), 2)
        # bootstrap over labels: emotion - subreddit(27-subsets) difference
        diffs = []
        for b in range(2000):
            be = rng.integers(0, len(el), len(el)); bs = rng.choice(len(sl), len(el), replace=True)
            diffs.append([r(eA[be, j], eB[be, j]) - r(sA[bs, j], sB[bs, j]) for j in range(len(NAMES))])
        lo, hi = np.nanpercentile(diffs, [2.5, 97.5], axis=0)
        rep["e_minus_s_ci95"] = {v: [round(float(a), 3), round(float(b), 3)] for v, a, b in zip(NAMES, lo, hi)}
        m["replication"] = rep

        # (2) first-order prediction
        fam = {"e": [n for n in names if n[:2] in ("eA", "eB")], "s": [n for n in names if n[:2] in ("sA", "sB")],
               "t": [n for n in names if n[:2] in ("tA", "tB")], "iso": [n for n in names if n.startswith("iso")]}
        lin = {}
        for f, ns in fam.items():
            Mm = np.array([M[n] for n in ns]); Ll = np.array([Lin[n] for n in ns])
            lin[f] = {v: round(r(Mm[:, j], Ll[:, j]), 3) for j, v in enumerate(NAMES)}
            lin[f]["median_r_dy"] = round(float(np.median([d["dirs"][n]["r_dy_linear"] for n in ns])), 3)
            lin[f]["median_ratio_lin_to_measured_norm"] = round(float(np.median(
                [np.linalg.norm(Lin[n][:4]) / np.linalg.norm(M[n][:4]) for n in ns])), 3)
        m["linear_prediction"] = lin

        # (3) H2 pilot
        bank = fam["s"] + fam["t"]
        blab = np.array([n[0] + n[3:] for n in bank])  # label id shared by both halves
        Xb = V[[ix[n] for n in bank]]; Yb = np.array([M[n] for n in bank])
        Xe = V[[ix[n] for n in fam["e"]]]; Ye = np.array([M[n] for n in fam["e"]])
        Lb = np.array([Lin[n] for n in bank]); Le = np.array([Lin[n] for n in fam["e"]])

        def loo(pred_fn):
            P = np.empty_like(Yb)
            for u in np.unique(blab):
                te = blab == u
                P[te] = pred_fn(~te, te)
            return P

        cv = {lam: loo(lambda tr, te: krr(Xb[tr], Yb[tr], Xb[te], lam)) for lam in LAMBDAS}
        err = {lam: float(np.mean(((P - Yb) / Yb.std(0)) ** 2)) for lam, P in cv.items()}
        lam = min(err, key=err.get)

        def lincal(tr_mask, Xte_lin):
            P = np.empty((len(Xte_lin), len(NAMES)))
            for j in range(len(NAMES)):
                b = np.polyfit(Lb[tr_mask, j], Yb[tr_mask, j], 1); P[:, j] = np.polyval(b, Xte_lin[:, j])
            return P

        preds = {"ridge": (cv[lam], krr(Xb, Yb, Xe, lam)),
                 "lincal": (loo(lambda tr, te: lincal(tr, Lb[te])), lincal(np.ones(len(bank), bool), Le))}
        h2 = {"ridge_lambda": lam}
        elab = np.array([n[3:] for n in fam["e"]]); eu = np.unique(elab); bu = np.unique(blab)
        brng = np.random.default_rng(20270105)
        for meth, (Pb, Pe) in preds.items():
            res = {"heldout_topic": {v: round(r(Pb[:, j], Yb[:, j]), 3) for j, v in enumerate(NAMES)},
                   "emotion": {v: round(r(Pe[:, j], Ye[:, j]), 3) for j, v in enumerate(NAMES)}}
            dd = []
            for _ in range(2000):
                se = np.concatenate([np.flatnonzero(elab == x) for x in brng.choice(eu, len(eu))])
                sb = np.concatenate([np.flatnonzero(blab == x) for x in brng.choice(bu, len(bu))])
                dd.append([r(Pe[se, j], Ye[se, j]) - r(Pb[sb, j], Yb[sb, j]) for j in range(len(NAMES))])
            lo, hi = np.nanpercentile(dd, [2.5, 97.5], axis=0)
            res["emotion_minus_heldout_ci95"] = {v: [round(float(a), 3), round(float(b), 3)] for v, a, b in zip(NAMES, lo, hi)}
            # (4) residuals: scaled by the bank SD; sentiment groups on emotion residuals
            Re, Rb = (Ye - Pe) / Yb.std(0), (Yb - Pb) / Yb.std(0)
            res["mean_sq_resid"] = {"emotion": round(float(np.mean(Re ** 2)), 3), "heldout_topic": round(float(np.mean(Rb ** 2)), 3)}
            g = np.array([GROUP[x] for x in elab])
            res["emotion_resid_var_explained_by_group"] = {
                v: round(float(1 - np.var(group_centre(Re[:, j], g)) / np.var(Re[:, j])), 3) for j, v in enumerate(NAMES)}
            # do residuals replicate across halves? (systematic emotion-specific part)
            rA = np.array([Re[list(fam["e"]).index(f"eA:{x}")] for x in el]); rB = np.array([Re[list(fam["e"]).index(f"eB:{x}")] for x in el])
            res["emotion_resid_split_half_r"] = {v: round(r(rA[:, j], rB[:, j]), 3) for j, v in enumerate(NAMES)}
            sbl = labels(names, "s")
            bi = {n: i for i, n in enumerate(bank)}
            qA = np.array([Rb[bi[f"sA:{x}"]] for x in sbl]); qB = np.array([Rb[bi[f"sB:{x}"]] for x in sbl])
            res["subreddit_resid_split_half_r"] = {v: round(r(qA[:, j], qB[:, j]), 3) for j, v in enumerate(NAMES)}
            h2[meth] = res
        # how much of each emotion direction lies in the span of the bank (top PCs with 90% of bank variance)
        Xc = Xb - Xb.mean(0)
        _, S, Wt = np.linalg.svd(Xc, full_matrices=False)
        k = int(np.searchsorted(np.cumsum(S ** 2) / np.sum(S ** 2), 0.9)) + 1
        P = Wt[:k]
        span = lambda X: np.linalg.norm((X - Xb.mean(0)) @ P.T, axis=1) / np.linalg.norm(X - Xb.mean(0), axis=1)
        h2["span_k"] = k
        h2["frac_norm_in_bank_span"] = {"emotion": round(float(np.median(span(Xe))), 3),
                                        "bank_in_sample": round(float(np.median(span(Xb))), 3)}
        m["h2_pilot"] = h2

        # (5) cosine vs sensitivity-weighted similarity as predictors of profile similarity
        ns = fam["e"] + fam["s"] + fam["t"]
        F = np.array([M[n] for n in ns]); F = (F - F.mean(0)) / F.std(0)
        GV = G @ V[[ix[n] for n in ns]].T
        iu = np.triu_indices(len(ns), 1)
        fs = np.corrcoef(F)[iu]; cs = (U[[ix[n] for n in ns]] @ U[[ix[n] for n in ns]].T)[iu]; gs = np.corrcoef(GV.T)[iu]
        m["similarity"] = {"r_cos_vs_profile": round(r(cs, fs), 3), "r_sensitivity_vs_profile": round(r(gs, fs), 3),
                           "note": "pairs share directions, so these r are descriptive (no p)"}

        # (6) instruction prefixes
        b0 = np.array(d["beta_noint"])
        m["instruct_delta_beta"] = {k: (np.array(x["beta"]) - b0)[1:].round(3).tolist() for k, x in d["instruct"].items()}
        m["controls_theta"] = {k: d["dirs"][k]["th"] for k in ("points", "ctl_quantity", "ctl_value")}
        out[key] = m
        print(json.dumps({key: m}, indent=1))
    (rdir / "pilot_stage7_summary.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
