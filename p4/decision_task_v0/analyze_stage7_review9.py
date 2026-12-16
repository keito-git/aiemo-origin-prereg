#!/usr/bin/env python3
"""
analyze_stage7_review9.py - pilot-data checks asked by external review 9 (no new model runs). Exploratory.
lincal = gradient prediction calibrated per variable on the non-emotion bank (subreddit + 20NG halves), leave-one-
label-out for bank labels, as in analyze_stage7.py. Errors are standardized per variable by the bank SD of theta
before squaring.
(a) H2 metrics on the 4 decision variables only (gain reported separately): NMSE ratio E/S and T/S, and the
    absolute difference of standardized RMSE (E - S, T - S); also with the emotions restricted to the 21 used in
    the v7 confirmatory set.
(b) G3b reference: held-out-topic r and NMSE per variable.
(c) Effect-size matching: emotion and subreddit half-set directions paired on the predicted effect size
    ||theta_lin(V, C, D, G)|| (greedy, caliper 10% of the pooled SD); mean squared standardized residual per family.
(d) Additive prediction across text halves: does information from half A reduce the error on half B?
    common      lincal only
    +group      + mean residual of the sentiment group in A (emotions; leave the emotion itself out)
    +label      + the residual of the same label in A (emotions; and the same for subreddits as the comparison)
(e) Sensitivity-weighted vs cosine similarity, split by pair type (e-e, s-s, e-s).
Usage: python analyze_stage7_review9.py results  ->  results/pilot_stage7_review9.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from analyze_review7_checks import GROUP
from analyze_stage7 import MODELS, feats, labels

V4 = ["V", "C", "D", "G"]
CONFIRM21 = ["admiration", "amusement", "anger", "annoyance", "approval", "caring", "confusion", "curiosity",
             "disappointment", "disapproval", "disgust", "excitement", "fear", "gratitude", "joy", "love",
             "optimism", "realization", "remorse", "sadness", "surprise"]


def r(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def main() -> None:
    rdir = Path(sys.argv[1]); out = {}
    for key, L in MODELS.items():
        d = json.loads((rdir / f"pilot_stage7_{key}_L{L}.json").read_text())
        V = np.load(rdir / f"pilot_stage7_{key}_L{L}_dirs.npy").astype(float)
        G = np.load(rdir / f"pilot_stage7_{key}_L{L}_grad.npy").astype(float)
        names = d["dir_names"]; ix = {n: i for i, n in enumerate(names)}
        M = {n: np.array(feats(d["dirs"][n])) for n in names}
        Lin = {n: np.array(feats(d["dirs"][n]["linear"])) for n in names}
        fam = {f: [n for n in names if n[:2] in (f + "A", f + "B")] for f in "est"}
        bank = fam["s"] + fam["t"]; blab = np.array([n[0] + n[3:] for n in bank])
        Yb = np.array([M[n] for n in bank]); Lb = np.array([Lin[n] for n in bank]); sd = Yb.std(0)

        def cal(tr, X):
            return np.column_stack([np.polyval(np.polyfit(Lb[tr, j], Yb[tr, j], 1), X[:, j]) for j in range(5)])

        P = np.empty_like(Yb)
        for u in np.unique(blab):
            te = blab == u; P[te] = cal(~te, Lb[te])
        Rb = (Yb - P) / sd
        allbank = np.ones(len(bank), bool)
        res = {n: Rb[i] for i, n in enumerate(bank)}
        for n in fam["e"]:
            res[n] = (M[n] - cal(allbank, Lin[n][None])[0]) / sd
        m = {}

        # (a)
        def nmse(ns, cols=slice(0, 4)):
            return float(np.mean([res[n][cols] ** 2 for n in ns]))

        def h2(enames):
            e = [n for n in fam["e"] if n[3:] in enames]
            ms = {f: nmse(x) for f, x in (("e", e), ("s", fam["s"]), ("t", fam["t"]))}
            return {"nmse_4var": {k: round(v, 4) for k, v in ms.items()},
                    "ratio_E_S": round(ms["e"] / ms["s"], 3), "ratio_T_S": round(ms["t"] / ms["s"], 3),
                    "rmse_diff_E_S": round(np.sqrt(ms["e"]) - np.sqrt(ms["s"]), 4),
                    "rmse_diff_T_S": round(np.sqrt(ms["t"]) - np.sqrt(ms["s"]), 4),
                    "gain_nmse": {f: round(nmse(x, 4), 4) for f, x in (("e", e), ("s", fam["s"]), ("t", fam["t"]))}}
        m["a_h2_4var"] = {"all27": h2(set(n[3:] for n in fam["e"])), "confirm21": h2(set(CONFIRM21))}

        # (b)
        m["b_g3b_heldout"] = {"r": {v: round(r(P[:, j], Yb[:, j]), 3) for j, v in enumerate(V4)},
                              "nmse": {v: round(float(np.mean(Rb[:, j] ** 2)), 4) for j, v in enumerate(V4)}}

        # (c)
        size = {n: float(np.linalg.norm(Lin[n][:4])) for n in fam["e"] + fam["s"]}
        cal_ = 0.1 * np.std(list(size.values()))
        free = set(fam["s"]); pairs = []
        for n in sorted(fam["e"], key=lambda x: size[x]):
            best = min(free, key=lambda s: abs(size[s] - size[n]), default=None)
            if best is not None and abs(size[best] - size[n]) <= cal_:
                pairs.append((n, best)); free.remove(best)
        pe = np.array([np.mean(res[a][:4] ** 2) for a, _ in pairs]); ps = np.array([np.mean(res[b][:4] ** 2) for _, b in pairs])
        rng = np.random.default_rng(20270301)
        bs = [np.mean(pe[i]) - np.mean(ps[i]) for i in (rng.integers(0, len(pe), len(pe)) for _ in range(2000))]
        m["c_effect_size_matched"] = {"n_pairs": len(pairs), "nmse_e": round(float(pe.mean()), 4),
                                      "nmse_s": round(float(ps.mean()), 4),
                                      "diff_ci95": [round(float(x), 4) for x in np.percentile(bs, [2.5, 97.5])],
                                      "size_e_mean": round(float(np.mean([size[a] for a, _ in pairs])), 4),
                                      "size_s_mean": round(float(np.mean([size[b] for _, b in pairs])), 4)}

        # (d)
        el = labels(names, "e"); sl = labels(names, "s")
        RA = {x: res[f"eA:{x}"][:4] for x in el}; RB = {x: res[f"eB:{x}"][:4] for x in el}
        g = {x: GROUP[x] for x in el}
        common = np.mean([RB[x] ** 2 for x in el])
        grp = np.mean([(RB[x] - np.mean([RA[y] for y in el if g[y] == g[x] and y != x], 0)) ** 2 for x in el])
        lab = np.mean([(RB[x] - RA[x]) ** 2 for x in el])
        sA = {x: res[f"sA:{x}"][:4] for x in sl}; sB = {x: res[f"sB:{x}"][:4] for x in sl}
        m["d_additive_A_to_B"] = {
            "emotion": {"common": round(float(common), 4), "plus_group": round(float(grp), 4),
                        "plus_label": round(float(lab), 4)},
            "subreddit": {"common": round(float(np.mean([sB[x] ** 2 for x in sl])), 4),
                          "plus_label": round(float(np.mean([(sB[x] - sA[x]) ** 2 for x in sl])), 4)},
            "note": "plus_label < common means the A residual of the same label predicts the B residual"}

        # (e)
        ns = fam["e"] + fam["s"]
        F = np.array([M[n][:4] for n in ns]); F = (F - F.mean(0)) / F.std(0)
        Vs = V[[ix[n] for n in ns]]; U = Vs / np.linalg.norm(Vs, axis=1, keepdims=True)
        GV = G @ Vs.T
        prof, cos, sens = np.corrcoef(F), U @ U.T, np.corrcoef(GV.T)
        typ = np.array([n[0] for n in ns]); iu = np.triu_indices(len(ns), 1)
        pt = np.array(["".join(sorted(a + b)) for a, b in zip(typ[iu[0]], typ[iu[1]])])
        m["e_similarity_by_pair"] = {k: {"r_cos": round(r(cos[iu][pt == k], prof[iu][pt == k]), 3),
                                         "r_sens": round(r(sens[iu][pt == k], prof[iu][pt == k]), 3)}
                                     for k in ("ee", "ss", "es")}
        out[key] = m
        print(key, json.dumps(m, indent=1))
    (rdir / "pilot_stage7_review9.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
