#!/usr/bin/env python3
"""
analyze_stage6.py - stage 6 pilot summary (external review 7). Exploratory. All profiles in theta space
(no projection): theta_V, theta_C, theta_D, theta_G and the gain k, per direction.
(1) Positive controls: theta of points / ctl_quantity / ctl_value in "both" and "bothword".
(2) Split-half replication, emotions (27) vs topics (20): r over labels of A vs B for each variable; to compare
    with equal n, the emotion r is also averaged over 2,000 random subsets of 20 emotions. Also nearest-neighbour
    identification (4 z-scored theta variables, A -> B; chance 1/n) and the within-sentiment-group r (emotions).
(3) Numbers -> words: r over labels of the (A+B)/2 profile in "both" vs "bothword", emotions and topics.
(4) Do similar directions explain similar effects? cos(A:x, B:x) per label, and over all pairs of the
    emotion / topic / isotropic directions: r between cosine and the similarity of 4-variable theta profiles.
Usage: python analyze_stage6.py <results_dir> [models...]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from analyze_review7_checks import GROUP, group_centre

MODELS = {"gemma": 21, "mistral": 16, "llama": 16}
VARS = ("V", "C", "D", "G")


def feats(d: dict) -> list[float]:
    return [*d["th"], d["gain"]]


def r(a, b) -> float:
    return float(np.corrcoef(a, b)[0, 1])


def profiles(dirs: dict, pre: str) -> tuple[list[str], np.ndarray, np.ndarray]:
    labs = sorted(k[len(pre) + 2:] for k in dirs if k.startswith(f"{pre}A:"))
    A = np.array([feats(dirs[f"{pre}A:{x}"]) for x in labs]); B = np.array([feats(dirs[f"{pre}B:{x}"]) for x in labs])
    return labs, A, B


def nn_acc(A: np.ndarray, B: np.ndarray) -> float:
    z = lambda X: (X - X.mean(0)) / X.std(0)
    Dm = ((z(A)[:, None, :] - z(B)[None, :, :]) ** 2).sum(-1)
    return float(np.mean(Dm.argmin(1) == np.arange(len(A))))


def main() -> None:
    rdir = Path(sys.argv[1]); keys = sys.argv[2:] or list(MODELS)
    out = {}
    for key in keys:
        L = MODELS[key]
        d = json.loads((rdir / f"pilot_stage6_{key}_L{L}.json").read_text())
        m = {"beta": {c: d["conds"][c]["beta_noint"][1:] for c in d["conds"]}}
        m["controls"] = {c: {n: d["conds"][c]["dirs"][n]["th"] for n in ("points", "ctl_quantity", "ctl_value")}
                         for c in d["conds"]}
        rng = np.random.default_rng(20261230)
        for c, cd in d["conds"].items():
            dirs = cd["dirs"]
            el, eA, eB = profiles(dirs, "e"); tl, tA, tB = profiles(dirs, "t")
            grp = np.array([GROUP[e] for e in el])
            rep = {}
            for j, v in enumerate((*VARS, "gain")):
                sub = [r(eA[s, j], eB[s, j]) for s in (rng.choice(len(el), len(tl), replace=False) for _ in range(2000))]
                rep[v] = {"emotion": round(r(eA[:, j], eB[:, j]), 3), "emotion_n20_mean": round(float(np.mean(sub)), 3),
                          "emotion_within_group": round(r(group_centre(eA[:, j], grp), group_centre(eB[:, j], grp)), 3),
                          "topic": round(r(tA[:, j], tB[:, j]), 3)}
            rep["nn_identification"] = {"emotion": round(nn_acc(eA[:, :4], eB[:, :4]), 2), "emotion_chance": round(1 / len(el), 2),
                                        "topic": round(nn_acc(tA[:, :4], tB[:, :4]), 2), "topic_chance": round(1 / len(tl), 2)}
            sd = lambda pre: {v: round(float(np.std([feats(x)[j] for k, x in dirs.items() if k.startswith(pre)], ddof=1)), 3)
                              for j, v in enumerate((*VARS, "gain"))}
            rep["sd"] = {"emotion": sd("eA:"), "topic": sd("tA:"), "isotropic": sd("iso")}
            m[f"replication_{c}"] = rep
        # numbers -> words
        tr = {}
        for pre in ("e", "t"):
            lab, A1, B1 = profiles(d["conds"]["both"]["dirs"], pre); _, A2, B2 = profiles(d["conds"]["bothword"]["dirs"], pre)
            P1, P2 = (A1 + B1) / 2, (A2 + B2) / 2
            tr[pre] = {v: round(r(P1[:, j], P2[:, j]), 3) for j, v in enumerate((*VARS, "gain"))}
        m["numbers_to_words"] = {"emotion": tr["e"], "topic": tr["t"]}
        # cosine vs function
        names = d["cos_names"]; C = np.array(d["cos"]); idx = {n: i for i, n in enumerate(names)}
        cosAB = {pre: round(float(np.mean([C[idx[f"{pre}A:{x}"], idx[f"{pre}B:{x}"]] for x in profiles(d["conds"]["both"]["dirs"], pre)[0]])), 3)
                 for pre in ("e", "t")}
        fam = [n for n in names if n[:2] in ("eA", "eB", "tA", "tB") or n.startswith("iso")]
        F = np.array([d["conds"]["both"]["dirs"][n]["th"] for n in fam]); F = (F - F.mean(0)) / F.std(0)
        iu = np.triu_indices(len(fam), 1)
        cs = C[np.ix_([idx[n] for n in fam], [idx[n] for n in fam])][iu]
        fs = np.array([[r(F[i], F[j]) for j in range(len(fam))] for i in range(len(fam))])[iu]
        m["cosine"] = {"mean_cos_A_B_same_label": cosAB, "r_cos_vs_profile_similarity_all_pairs": round(r(cs, fs), 3)}
        # same-label pairs: profile similarity beyond what cosine predicts
        b = np.polyfit(cs, fs, 1)
        same = [(f"{p}A:{x}", f"{p}B:{x}") for p in ("e", "t") for x in profiles(d["conds"]["both"]["dirs"], p)[0]]
        fi = {n: i for i, n in enumerate(fam)}
        resid = {p: round(float(np.mean([r(F[fi[a]], F[fi[bb]]) - np.polyval(b, C[idx[a], idx[bb]]) for a, bb in same if a[0] == p])), 3)
                 for p in ("e", "t")}
        m["cosine"]["same_label_profile_sim_minus_cos_prediction"] = resid
        out[key] = m
        print(json.dumps({key: m}, indent=1))
    (rdir / "pilot_stage6_summary.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
