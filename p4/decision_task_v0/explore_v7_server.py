#!/usr/bin/env python3
"""
explore_v7_server.py - exploratory analyses for the external review that need the raw run outputs (NOT preregistered).
Reuses the fitting functions of confirm_v7_analyze.py and the full-data calibration of export_confirm_v7_figdata.py.

1. Split-half similarity control. Cosine between the half-A and half-B directions of each label. Emotions are compared
   with subreddits matched on this cosine (nearest neighbour without replacement), for
   (a) the H3a-type correlation of half residuals across labels, per attribute, and
   (b) half-to-half transfer: mean((r_B - r_A)^2) / mean(r_B^2), averaged over both orientations.
   A regression over all labels of the per-label transfer gain on the cosine and a family indicator is also reported,
   with a bootstrap over labels.
2. Strength. Per-direction RMS difference between measured and strength-scaled first-order effect (S1 quantity) at
   x0.5 / x1 / x2, and the relation between this nonlinearity and the calibrated residual size at x1.
Usage: python explore_v7_server.py <results_dir> <model_key> -> <results_dir>/explore_v7_server_<model>.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from confirm_v7_analyze import MODELS, calib, frame_stats, theta, wsd

V4 = ["V", "C", "D", "G"]
RNG = np.random.default_rng(20261219)


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def rcols(A, B):
    A = A - A.mean(0); B = B - B.mean(0)
    return (A * B).sum(0) / np.sqrt((A ** 2).sum(0) * (B ** 2).sum(0))


def transfer_ratio(rA, rB):
    return float(0.5 * (np.mean((rB - rA) ** 2) / np.mean(rB ** 2) + np.mean((rA - rB) ** 2) / np.mean(rA ** 2)))


def main() -> None:
    rdir, key = Path(sys.argv[1]), sys.argv[2]
    stem = rdir / f"confirm_v7_{key}_L{MODELS[key]}"
    d = json.loads(stem.with_suffix(".json").read_text()); Y = dict(np.load(stem.with_suffix(".npz")))
    G = np.load(f"{stem}_grad.npy").astype(float); Vd = np.load(f"{stem}_dirs.npy").astype(float)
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
    lab = d["labels"]
    fam = {p: np.array([ix[f"{p}F:{x}"] for x in lab[p]]) for p in "est"}
    bank = np.concatenate([fam["s"], fam["t"]])
    sd = wsd(TH[bank], np.ones(len(bank)))
    (a0, b0), (al, bl) = calib(TL[bank], TH[bank], np.ones(len(bank)))
    nS = len(fam["s"])
    out: dict = {"model": key, "ref_norm_points": d["ref_norm_points"], "massive_dims": d["massive_dims"]}

    # ---- 1. split-half similarity control
    half = {}
    for p in "es":
        A = np.array([ix[f"{p}A:{x}"] for x in lab[p]]); B = np.array([ix[f"{p}B:{x}"] for x in lab[p]])
        cos = np.sum(unit(Vd[A]) * unit(Vd[B]), 1)
        if p == "e":
            rA = (TH[A] - (a0 + b0 * TL[A])) / sd; rB = (TH[B] - (a0 + b0 * TL[B])) / sd
        else:
            rA = (TH[A] - (al[:nS] + bl[:nS] * TL[A])) / sd; rB = (TH[B] - (al[:nS] + bl[:nS] * TL[B])) / sd
        half[p] = {"cos": cos, "rA": rA, "rB": rB}
    ce, cs = half["e"]["cos"], half["s"]["cos"]
    out["cos_half"] = {"emotion": {"median": float(np.median(ce)), "min": float(ce.min()), "max": float(ce.max())},
                       "subreddit": {"median": float(np.median(cs)), "min": float(cs.min()), "max": float(cs.max())},
                       "emotion_values": dict(zip(lab["e"], np.round(ce, 4).tolist()))}
    # nearest-neighbour matching without replacement, emotions in random order, repeated to average out order
    reps = []
    for _ in range(200):
        free = list(range(len(cs))); m = np.zeros(len(ce), int)
        for i in RNG.permutation(len(ce)):
            j = min(free, key=lambda k: abs(cs[k] - ce[i])); m[i] = j; free.remove(j)
        sA, sB = half["s"]["rA"][m], half["s"]["rB"][m]
        reps.append({"cos_gap": float(np.mean(ce - cs[m])), "rS": rcols(sA, sB), "tS": transfer_ratio(sA, sB)})
    out["matched"] = {"mean_cos_gap": float(np.mean([r["cos_gap"] for r in reps])),
                      "rE": dict(zip(V4, rcols(half["e"]["rA"], half["e"]["rB"]).round(3).tolist())),
                      "rS_matched": dict(zip(V4, np.mean([r["rS"] for r in reps], 0).round(3).tolist())),
                      "rS_all": dict(zip(V4, rcols(half["s"]["rA"], half["s"]["rB"]).round(3).tolist())),
                      "transfer_ratio_E": transfer_ratio(half["e"]["rA"], half["e"]["rB"]),
                      "transfer_ratio_S_matched": float(np.mean([r["tS"] for r in reps])),
                      "transfer_ratio_S_all": transfer_ratio(half["s"]["rA"], half["s"]["rB"])}
    # per-label transfer gain regressed on cosine and family
    gain = lambda h: 0.5 * (h["rA"] ** 2 + h["rB"] ** 2).mean(1) - ((h["rA"] - h["rB"]) ** 2).mean(1)
    gE, gS = gain(half["e"]), gain(half["s"])
    X = np.column_stack([np.ones(len(ce) + len(cs)), np.concatenate([ce, cs]), np.r_[np.ones(len(ce)), np.zeros(len(cs))]])
    y = np.concatenate([gE, gS])
    coef = np.linalg.lstsq(X, y, rcond=None)[0]
    boots = []
    for _ in range(10000):
        ie, is_ = RNG.integers(0, len(ce), len(ce)), RNG.integers(0, len(cs), len(cs)) + len(ce)
        ii = np.concatenate([ie, is_])
        boots.append(np.linalg.lstsq(X[ii], y[ii], rcond=None)[0])
    boots = np.array(boots)
    out["gain_regression"] = {"coef_intercept_cos_emotion": coef.round(4).tolist(),
                              "emotion_ci95": np.percentile(boots[:, 2], [2.5, 97.5]).round(4).tolist(),
                              "cos_ci95": np.percentile(boots[:, 1], [2.5, 97.5]).round(4).tolist(),
                              "mean_gain_E": float(gE.mean()), "mean_gain_S": float(gS.mean())}

    # ---- 2. strength: per-direction nonlinearity and calibrated residual size
    s1s = d["s1_subreddits"]
    per = {}
    for p, ls_ in (("e", lab["e"]), ("s", s1s)):
        rows = []
        for x in ls_:
            n = f"{p}F:{x}"; i = ix[n]
            r = {"label": x}
            for s in ("0.5", "1", "2"):
                if s == "1":
                    th = TH[i]
                else:
                    A_, B_ = frame_stats(Dm, frames, y0, Y[f"{n}|x{s}|+1"][None].astype(float),
                                         Y[f"{n}|x{s}|-1"][None].astype(float))
                    th = theta(A_, B_, w)[0]
                r[f"rms_x{s}"] = float(np.sqrt(np.mean(((th - float(s) * TL[i]) / sd) ** 2)))
            if p == "e":
                cr = (TH[i] - (a0 + b0 * TL[i])) / sd
            else:
                k = list(lab["s"]).index(x); cr = (TH[i] - (al[k] + bl[k] * TL[i])) / sd
            r["calib_resid_rms"] = float(np.sqrt(np.mean(cr ** 2)))
            rows.append(r)
        per[p] = rows
    out["strength_per_direction"] = per
    for p in "es":
        q = {s: np.percentile([r[f"rms_x{s}"] for r in per[p]], [25, 50, 75]).round(4).tolist() for s in ("0.5", "1", "2")}
        out[f"strength_quartiles_{p}"] = q
    nl = np.array([r["rms_x1"] for p in "es" for r in per[p]])
    cr = np.array([r["calib_resid_rms"] for p in "es" for r in per[p]])
    fe = np.array([1.0] * len(per["e"]) + [0.0] * len(per["s"]))
    X = np.column_stack([np.ones_like(nl), nl, fe])
    c = np.linalg.lstsq(X, cr, rcond=None)[0]
    bs = []
    ne, ns = len(per["e"]), len(per["s"])
    for _ in range(10000):
        ii = np.concatenate([RNG.integers(0, ne, ne), ne + RNG.integers(0, ns, ns)])
        bs.append(np.linalg.lstsq(X[ii], cr[ii], rcond=None)[0])
    bs = np.array(bs)
    out["nonlinearity_vs_residual"] = {
        "corr_nl_resid_emotion": float(np.corrcoef(nl[fe == 1], cr[fe == 1])[0, 1]),
        "corr_nl_resid_subreddit": float(np.corrcoef(nl[fe == 0], cr[fe == 0])[0, 1]),
        "coef_intercept_nl_emotion": c.round(4).tolist(),
        "emotion_ci95": np.percentile(bs[:, 2], [2.5, 97.5]).round(4).tolist(),
        "nl_ci95": np.percentile(bs[:, 1], [2.5, 97.5]).round(4).tolist(),
        "mean_resid_E": float(cr[fe == 1].mean()), "mean_resid_S": float(cr[fe == 0].mean()),
        "mean_nl_E": float(nl[fe == 1].mean()), "mean_nl_S": float(nl[fe == 0].mean())}
    (rdir / f"explore_v7_server_{key}.json").write_text(json.dumps(out, indent=1))
    print(key, json.dumps({k: out[k] for k in ("cos_half", "matched", "gain_regression", "nonlinearity_vs_residual")},
                          default=float)[:3000], flush=True)


if __name__ == "__main__":
    main()
