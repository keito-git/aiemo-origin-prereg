#!/usr/bin/env python3
"""
explore_v7_server3.py - controls for the held-out predictors of explore_v7_server2.py (NOT preregistered).

1. Emotions: the cosine-weighted mean restricted to emotions of OTHER valence groups (does direction similarity
   predict beyond the valence grouping?), and a weighted mean with uniform weights inside the group for comparison.
2. Subreddits (bank labels, label-LOO calibration as in explore_v7_server.py): grand mean of the other subreddits,
   cosine-weighted mean, and the label's own other half, all cross-half. This asks whether direction similarity
   predicts residuals for non-emotion directions too.
3. Recovered share (shared - predictor) / (shared - own) for every predictor, with a bootstrap over labels.
Usage: python explore_v7_server3.py <results_dir> <model_key> -> <results_dir>/explore_v7_server3_<model>.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from confirm_v7_analyze import GROUP, MODELS, calib, frame_stats, theta, wsd

RNG = np.random.default_rng(20261221)


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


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
    lab = d["labels"]; E, S = list(lab["e"]), list(lab["s"])
    fam = {p: np.array([ix[f"{p}F:{x}"] for x in lab[p]]) for p in "est"}
    bank = np.concatenate([fam["s"], fam["t"]])
    sd = wsd(TH[bank], np.ones(len(bank)))
    (a0, b0), (al, bl) = calib(TL[bank], TH[bank], np.ones(len(bank)))
    nS = len(S)

    def halves(p):
        out = {}
        for h in "AB":
            ii = np.array([ix[f"{p}{h}:{x}"] for x in lab[p]])
            if p == "e":
                out[h] = (TH[ii] - (a0 + b0 * TL[ii])) / sd
            else:
                out[h] = (TH[ii] - (al[:nS] + bl[:nS] * TL[ii])) / sd
        return out["A"], out["B"]

    def run(p, groups=None):
        hA, hB = halves(p)
        n = len(hA); idx = np.arange(n)
        cos = unit(Vd[fam[p]]) @ unit(Vd[fam[p]]).T

        def pred(src, i, how):
            o = idx != i
            if how == "grand":
                return src[o].mean(0)
            if how == "weighted_dir":
                ww = np.clip(cos[i, o], 0, None); return (ww @ src[o]) / ww.sum()
            if how == "group":
                return src[o & (groups == groups[i])].mean(0)
            if how == "weighted_dir_other_groups":
                m = o & (groups != groups[i]); ww = np.clip(cos[i, m], 0, None)
                return (ww @ src[m]) / ww.sum() if ww.sum() > 0 else np.zeros(src.shape[1])
            raise ValueError(how)
        hows = ["grand", "weighted_dir"] + (["group", "weighted_dir_other_groups"] if groups is not None else [])
        # per-label squared errors (averaged over the 4 attributes and both orientations) for bootstrapping
        per = {"shared": 0.5 * ((hA ** 2).mean(1) + (hB ** 2).mean(1)),
               "own": 0.5 * (((hB - hA) ** 2).mean(1) + ((hA - hB) ** 2).mean(1))}
        for how in hows:
            pB = np.array([pred(hA, i, how) for i in range(n)]); pA = np.array([pred(hB, i, how) for i in range(n)])
            per[how] = 0.5 * (((hB - pB) ** 2).mean(1) + ((hA - pA) ** 2).mean(1))
        res = {k: float(v.mean()) for k, v in per.items()}
        boots = {how: [] for how in hows}
        for _ in range(10000):
            s = RNG.integers(0, n, n)
            den = per["shared"][s].mean() - per["own"][s].mean()
            for how in hows:
                boots[how].append((per["shared"][s].mean() - per[how][s].mean()) / den)
        den = res["shared"] - res["own"]
        res["recovered_share"] = {how: {"est": float((res["shared"] - res[how]) / den) if den > 0 else None,
                                        "ci95": np.percentile(boots[how], [2.5, 97.5]).round(3).tolist()}
                                  for how in hows}
        off = cos[~np.eye(n, dtype=bool)]
        res["mean_offdiag_cos"] = float(off.mean()); res["n"] = int(n)
        return res

    grp = np.array([GROUP[e] for e in E])
    out = {"model": key, "emotion": run("e", grp), "subreddit": run("s")}
    (rdir / f"explore_v7_server3_{key}.json").write_text(json.dumps(out, indent=1))
    print(key, json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
