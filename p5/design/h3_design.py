#!/usr/bin/env python3
"""
h3_design.py - P5 design step for H3 (exploratory, NOT preregistered).
H3 asks whether the spread of training to untaught emotions follows K_AI or K_human. The two hypotheses can only be
told apart when their predictions for the untaught emotions differ, so the taught set AND the assignment are chosen
on the prediction level: for a taught set T and an assignment of its 6 emotions to the 6 slots (V+, V-, C+, C-, G+,
G-; magnitude 1.5 as in config v2), pred_X[u, a] = sum_e K_X(u, e)+ c_e[a] over untaught u x attribute (V, C, G),
and the score is r(pred_AI, pred_human), averaged over the 3 models (lower = more discriminating).
Candidates: emotions with split-half cos >= 0.45 in every model, sets covering the 4 valence x arousal quadrants.
Selection on the half-set A cosines, check on the half-set B cosines (as in k_ai.py).
Power: the pilot-7 seed-1 measurements give a scale b and a residual sd for D = b * pred + noise per model. For the
chosen design, D is simulated under each hypothesis with the noise sd / sqrt(n_seeds), and the share of runs where
r(D, pred_true) > r(D, pred_other) is reported (pilot residuals include model misfit, so this is conservative).
Usage: python h3_design.py <p4_confirm_v7_dir> <NRC-VAD-Lexicon.txt> <measure_dir> <out_dir>
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from k_ai import MODELS, load_model, unit_rows  # noqa: E402

ATTR = [0, 1, 3]  # V, C, G
SLOTS = [(0, 1.5), (0, -1.5), (1, 1.5), (1, -1.5), (3, 1.5), (3, -1.5)]
N_SIM = 2000


def assign_matrix(perm: tuple) -> np.ndarray:
    c = np.zeros((6, 4))
    for row, s in enumerate(perm):
        c[row, SLOTS[s][0]] = SLOTS[s][1]
    return c


def corr_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a - a.mean(-1, keepdims=True)
    b = b - b.mean(-1, keepdims=True)
    return (a * b).sum(-1) / np.sqrt((a * a).sum(-1) * (b * b).sum(-1))


def main() -> None:
    src, lex, mdir, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
    out.mkdir(parents=True, exist_ok=True)
    K = {"F": {}, "A": {}, "B": {}}
    split = {}
    emos = None
    for key, stem in MODELS.items():
        emos, s = load_model(src, stem)
        for h in "FAB":
            K[h][key] = np.clip(s[h] @ s[h].T, 0, None)
        split[key] = (s["A"] * s["B"]).sum(1)
    vad = {p[0]: [float(x) for x in p[1:4]] for p in (l.split("\t") for l in lex.read_text().splitlines())
           if p[0] in emos}
    V = np.array([vad[e] for e in emos])
    Vc = unit_rows(V - V.mean(0))
    Kh = np.clip(Vc @ Vc.T, 0, None)
    a_med = float(np.median(V[:, 1]))
    quad = [(int(v >= 0.5), int(a >= a_med)) for v, a, _ in V]
    n = len(emos)
    rel = [i for i in range(n) if min(split[k][i] for k in MODELS) >= 0.45]

    perms = list(itertools.permutations(range(6)))
    Cs = np.stack([assign_matrix(p) for p in perms])  # (720, 6, 4)

    def preds(Kx: np.ndarray, T: tuple) -> np.ndarray:  # (720, |U|*3)
        U = [i for i in range(n) if i not in T]
        return np.einsum("ue,pea->pua", Kx[np.ix_(U, T)], Cs)[:, :, ATTR].reshape(len(Cs), -1)

    rows = []
    for T in itertools.combinations(rel, 6):
        if len({quad[i] for i in T}) < 4:
            continue
        ph = preds(Kh, T)
        rA = np.mean([corr_rows(preds(K["A"][k], T), ph) for k in MODELS], 0)
        best = int(np.argmin(rA))
        rows.append((float(rA[best]), T, best))
    rows.sort(key=lambda r: r[0])

    def describe(rA, T, p):
        ph = preds(Kh, T)[p]
        rB = {k: round(float(corr_rows(preds(K["B"][k], T)[p], ph)), 4) for k in MODELS}
        rF = {k: round(float(corr_rows(preds(K["F"][k], T)[p], ph)), 4) for k in MODELS}
        slot = {emos[T[i]]: ["V+", "V-", "C+", "C-", "G+", "G-"][s] for i, s in enumerate(perms[p])}
        return {"taught": [emos[i] for i in T], "assign": slot, "r_A": round(rA, 4), "r_B": rB, "r_F": rF}

    top = [describe(*r) for r in rows[:10]]

    # pilot set with its v2 assignment, for reference
    pilot = ["fear", "joy", "anger", "sadness", "surprise", "gratitude"]
    pslots = (3, 2, 0, 1, 4, 5)
    pT = tuple(emos.index(e) for e in pilot)
    Cp = assign_matrix(pslots)

    def pred_one(Kx, T, C):
        U = [i for i in range(n) if i not in T]
        return (Kx[np.ix_(U, T)] @ C)[:, ATTR].ravel()

    pilot_r = {k: round(float(np.corrcoef(pred_one(K["F"][k], pT, Cp), pred_one(Kh, pT, Cp))[0, 1]), 4)
               for k in MODELS}

    # noise model from pilot 7 seed 1
    noise = {}
    for k in MODELS:
        th = {}
        for c in "CN":
            d = json.loads((mdir / f"{k}_{c}_s1.json").read_text())["dirs"]
            th[c] = np.array([d[f"eF:{e}"]["th"] for e in emos])
        D = (th["C"] - th["N"])
        U = [i for i in range(n) if i not in pT]
        y = D[U][:, ATTR].ravel()
        fits = {}
        for name, Kx in (("K_AI", K["F"][k]), ("K_human", Kh)):
            x = pred_one(Kx, pT, Cp)
            b = float(x @ y / (x @ x))
            fits[name] = (b, float(np.std(y - b * x)))
        noise[k] = {"b_AI": round(fits["K_AI"][0], 4), "sd_AI": round(fits["K_AI"][1], 4),
                    "b_human": round(fits["K_human"][0], 4), "sd_human": round(fits["K_human"][1], 4)}

    rng = np.random.default_rng(20261225)
    rA, T, p = rows[0]
    C = Cs[p]
    power = {}
    for k in MODELS:
        x_ai, x_h = pred_one(K["F"][k], T, C), pred_one(Kh, T, C)
        b = (noise[k]["b_AI"] + noise[k]["b_human"]) / 2
        sd = max(noise[k]["sd_AI"], noise[k]["sd_human"])
        power[k] = {}
        for ns in (1, 2, 3, 5):
            res = {}
            for truth, xt, xo in (("AI", x_ai, x_h), ("human", x_h, x_ai)):
                y = b * xt + rng.normal(0, sd / np.sqrt(ns), (N_SIM, len(xt)))
                res[truth] = round(float(np.mean(corr_rows(y, xt) > corr_rows(y, xo))), 3)
            power[k][ns] = res

    resd = {"emotions": emos, "candidates_reliable": [emos[i] for i in rel], "n_sets": len(rows),
            "n_assignments_per_set": len(perms), "median_best_rA": round(float(np.median([r[0] for r in rows])), 4),
            "top10": top, "pilot_v2_r_pred_AI_vs_human": pilot_r, "pilot7_s1_noise": noise,
            "power_chosen_design_share_correct_sign": power,
            "note": "power uses b = mean of the two pilot slopes and the larger residual sd; 3 models simulated "
                    "separately (pooling models would raise power)"}
    (out / "h3_design.json").write_text(json.dumps(resd, indent=1, ensure_ascii=False))
    print(json.dumps({k: resd[k] for k in ["n_sets", "median_best_rA", "pilot_v2_r_pred_AI_vs_human",
                                           "pilot7_s1_noise", "power_chosen_design_share_correct_sign"]},
                     ensure_ascii=False, indent=1))
    for t in top:
        print(t)


if __name__ == "__main__":
    main()
