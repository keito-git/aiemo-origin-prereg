#!/usr/bin/env python3
"""
analyze_review7_checks.py - checks requested by external review 7 that need no new model runs. Exploratory.
(1) Projection artefact (review 7, section 2): r = theta - k beta is orthogonal to beta, so with beta_V ~ -beta_C
    the V-C opposite component is removed by construction. Reports the q/v SD ratio expected for isotropic theta
    (sqrt(a'Pa / b'Pb), P = I - bb'/b'b) and the observed q/v SD ratios before (theta) and after (residual)
    projection for emotion, shuffled-label and isotropic random directions (stage 5 + iso-20, "both").
(2) Valence control (review 7, section 5): split-half profiles (pilot_stage5_split) in theta space (V, C, D, G and
    gain k), after removing the GoEmotions sentiment-group means (pos / neg / ambiguous) within each half;
    p from 10,000 permutations of the B profile within sentiment groups. Also the share of variance of the A
    profile explained by the groups, and nearest-neighbour identification of each emotion from its 4-variable
    theta profile (A -> B, each variable z-scored).
Usage: python analyze_review7_checks.py <results_dir>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

MODELS = {"gemma": 21, "mistral": 16, "llama": 16}
GROUP = {**{e: "pos" for e in ("admiration", "amusement", "approval", "caring", "desire", "excitement",
                               "gratitude", "joy", "love", "optimism", "pride", "relief")},
         **{e: "neg" for e in ("anger", "annoyance", "disappointment", "disapproval", "disgust", "embarrassment",
                               "fear", "grief", "nervousness", "remorse", "sadness")},
         **{e: "amb" for e in ("confusion", "curiosity", "realization", "surprise")}}
N_PERM = 10000


def group_centre(x: np.ndarray, grp: np.ndarray) -> np.ndarray:
    x = x.copy()
    for g in np.unique(grp):
        x[grp == g] -= x[grp == g].mean()
    return x


def projection(rdir: Path, key: str, L: int) -> dict:
    s5 = json.loads((rdir / f"pilot_stage5_{key}_L{L}.json").read_text())["conds"]["both"]
    iso = json.loads((rdir / f"pilot_stage5_iso_{key}_L{L}.json").read_text())["conds"]["both"]
    b = np.array(s5["beta_noint"][1:])
    P = np.eye(4) - np.outer(b, b) / (b @ b)
    a, c = np.array([.5, .5, 0, 0]), np.array([.5, -.5, 0, 0])
    out = {"beta": b.round(3).tolist(), "isotropic_expected_ratio_resid": round(float(np.sqrt(a @ P @ a / (c @ P @ c))), 2)}
    groups = {"emotion": [v for k, v in s5["dirs"].items() if k.startswith("emo:")],
              "shuffled": [v for k, v in s5["dirs"].items() if k.startswith("shuf")],
              "isotropic": [v for k, v in iso["dirs"].items() if k.startswith("iso")]}
    for g, ds in groups.items():
        for fld in ("th", "resid"):
            X = np.array([d[fld] for d in ds])
            q, v = (X[:, 0] + X[:, 1]) / 2, (X[:, 0] - X[:, 1]) / 2
            out[f"{g}_{fld}"] = {"n": len(ds), "sd_q": round(float(q.std(ddof=1)), 3), "sd_v": round(float(v.std(ddof=1)), 3),
                                 "ratio_q_v": round(float(q.std(ddof=1) / v.std(ddof=1)), 2),
                                 "r_V_C": round(float(np.corrcoef(X[:, 0], X[:, 1])[0, 1]), 2)}
    return out


def valence(rdir: Path, key: str, L: int) -> dict:
    ds = json.loads((rdir / f"pilot_stage5_split_{key}_L{L}.json").read_text())["conds"]["both"]["dirs"]
    E = sorted(k[2:] for k in ds if k.startswith("A:"))
    grp = np.array([GROUP[e] for e in E])
    feats = {"V": lambda d: d["th"][0], "C": lambda d: d["th"][1], "D": lambda d: d["th"][2],
             "G": lambda d: d["th"][3], "gain": lambda d: d["gain"]}
    rng = np.random.default_rng(20261229)
    out, zA, zB = {}, [], []
    for n, f in feats.items():
        A = np.array([f(ds["A:" + e]) for e in E]); B = np.array([f(ds["B:" + e]) for e in E])
        Ac, Bc = group_centre(A, grp), group_centre(B, grp)
        rc = float(np.corrcoef(Ac, Bc)[0, 1])
        nul = np.empty(N_PERM)
        for i in range(N_PERM):
            Bp = Bc.copy()
            for g in np.unique(grp):
                idx = np.flatnonzero(grp == g); Bp[idx] = Bc[rng.permutation(idx)]
            nul[i] = np.corrcoef(Ac, Bp)[0, 1]
        out[n] = {"r_A_B": round(float(np.corrcoef(A, B)[0, 1]), 3),
                  "group_R2_A": round(float(1 - ((Ac) ** 2).sum() / ((A - A.mean()) ** 2).sum()), 2),
                  "r_within_group": round(rc, 3), "p_within_group": float((1 + (nul >= rc).sum()) / (1 + N_PERM))}
        if n != "gain":
            zA.append((A - A.mean()) / A.std()); zB.append((B - B.mean()) / B.std())
    A4, B4 = np.array(zA).T, np.array(zB).T
    Dm = ((A4[:, None, :] - B4[None, :, :]) ** 2).sum(-1)
    out["nn_identification"] = {"acc": round(float(np.mean(Dm.argmin(1) == np.arange(len(E)))), 2),
                                "chance": round(1 / len(E), 2)}
    return out


def main() -> None:
    rdir = Path(sys.argv[1])
    res = {k: {"projection": projection(rdir, k, L), "valence_split": valence(rdir, k, L)} for k, L in MODELS.items()}
    for k, v in res.items():
        print("==", k)
        for part, d in v.items():
            for kk, vv in d.items():
                print(f"  {part}.{kk}: {vv}")
    (rdir / "review7_checks_summary.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
