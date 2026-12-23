#!/usr/bin/env python3
"""
k_ai.py - P5 design step (exploratory, NOT preregistered).
Pre-training emotion proximity K_AI (cosine of the P4 confirm_v7 emotion directions, before any LoRA) versus
human proximity K_human (NRC-VAD v1 valence/arousal/dominance), and a search over the 6 taught emotions.

K_AI[i, j]    cosine of the full-set directions eF:i, eF:j (class mean minus family mean, massive dims zeroed;
              cosine is unaffected by the rescaling in the P4 files)
split-half    per emotion cos(eA:i, eB:i); per model the correlation of the off-diagonal cosines of the A and B sets
K_human[i, j] cosine of the VAD vectors centered on the mean over the 20 labels
Selection     6 taught emotions that cover the 4 valence x arousal quadrants (valence split at 0.5, arousal split
              at the median of the 20 labels) and minimise the correlation between K_AI[u, e] and K_human[u, e]
              over untaught u x taught e (negatives set to 0, as in H2), averaged over the 3 models.
Held-out check: the same search run on the half-set A cosines, with the r of the chosen sets re-measured on
              the half-set B cosines (guards against choosing sets whose disagreement is noise in K_AI).
              Sets are also searched with candidates limited to split-half cos >= 0.45 in every model.
Usage: python k_ai.py <p4_confirm_v7_dir> <NRC-VAD-Lexicon.txt> <out_dir>
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np

MODELS = {"llama8": "llama_L16", "gemma9": "gemma_L21", "mistral7": "mistral_L16"}


def unit_rows(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def offdiag(m: np.ndarray) -> np.ndarray:
    return m[np.triu_indices(len(m), 1)]


def load_model(src: Path, stem: str) -> tuple[list[str], dict[str, np.ndarray]]:
    meta = json.loads((src / f"confirm_v7_{stem}.json").read_text())
    names = meta["dir_names"]
    dirs = np.load(src / f"confirm_v7_{stem}_dirs.npy")
    emos = meta["labels"]["e"]
    sets = {h: unit_rows(np.stack([dirs[names.index(f"e{h}:{e}")] for e in emos])) for h in "FAB"}
    return emos, sets


def main() -> None:
    src, lex, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)

    k_ai, k_a, k_b, split = {}, {}, {}, {}
    emos = None
    for key, stem in MODELS.items():
        e, s = load_model(src, stem)
        assert emos is None or e == emos
        emos = e
        k_ai[key] = s["F"] @ s["F"].T
        ca, cb = s["A"] @ s["A"].T, s["B"] @ s["B"].T
        k_a[key], k_b[key] = ca, cb
        split[key] = {"per_emotion": dict(zip(emos, np.round((s["A"] * s["B"]).sum(1), 4).tolist())),
                      "matrix_r": round(float(np.corrcoef(offdiag(ca), offdiag(cb))[0, 1]), 4)}

    vad = {}
    for line in lex.read_text().splitlines():
        p = line.split("\t")
        if p[0] in emos:
            vad[p[0]] = [float(x) for x in p[1:4]]
    V = np.array([vad[e] for e in emos])
    Vc = unit_rows(V - V.mean(0))
    k_hum = Vc @ Vc.T

    # agreement of the two structures over all pairs
    agree = {k: round(float(np.corrcoef(offdiag(m), offdiag(k_hum))[0, 1]), 4) for k, m in k_ai.items()}
    between = {f"{a}-{b}": round(float(np.corrcoef(offdiag(k_ai[a]), offdiag(k_ai[b]))[0, 1]), 4)
               for a, b in itertools.combinations(MODELS, 2)}

    # quadrants
    a_med = float(np.median(V[:, 1]))
    quad = [(int(v >= 0.5), int(a >= a_med)) for v, a, _ in V]

    hc = np.clip(k_hum, 0, None)
    n = len(emos)

    def search(K: dict[str, np.ndarray], allowed: list[int]) -> list:
        clip = {k: np.clip(m, 0, None) for k, m in K.items()}
        rows = []
        for T in itertools.combinations(allowed, 6):
            if len({quad[i] for i in T}) < 4:
                continue
            rows.append((*score(clip, T), T))
        rows.sort(key=lambda r: r[0])
        return rows

    def score(clip: dict[str, np.ndarray], T: tuple) -> tuple[float, float, list[float]]:
        U = [i for i in range(n) if i not in T]
        h = hc[np.ix_(U, T)].ravel()
        rs = [float(np.corrcoef(clip[k][np.ix_(U, T)].ravel(), h)[0, 1]) for k in MODELS]
        return float(np.mean(rs)), float(np.max(rs)), rs

    rows = [(m, mx, T, rs) for m, mx, rs, T in search(k_ai, list(range(n)))]
    rel = [i for i, e in enumerate(emos) if min(split[k]["per_emotion"][e] for k in MODELS) >= 0.45]
    rows_rel = [(m, mx, T, rs) for m, mx, rs, T in search(k_ai, rel)]
    clip_b = {k: np.clip(m, 0, None) for k, m in k_b.items()}
    rows_a = search(k_a, list(range(n)))
    heldout = [{"taught": [emos[i] for i in T], "mean_r_A": round(m, 4), "mean_r_B": round(score(clip_b, T)[0], 4)}
               for m, _, _, T in rows_a[:10]]
    heldout_median_B = round(float(np.median([score(clip_b, T)[0] for _, _, _, T in rows_a])), 4)

    def name(T):
        return [emos[i] for i in T]

    pilot = tuple(sorted(emos.index(e) for e in ["fear", "joy", "anger", "sadness", "surprise", "gratitude"]))
    pilot_row = next((r for r in rows if r[2] == pilot), None)
    res = {
        "emotions": emos,
        "vad_nrc_v1": dict(zip(emos, V.round(3).tolist())),
        "quadrant_valence_ge_0.5_arousal_ge_median": dict(zip(emos, quad)), "arousal_median": a_med,
        "split_half": split,
        "r_KAI_Khuman_all_pairs": agree,
        "r_KAI_between_models": between,
        "n_candidate_sets": len(rows),
        "top10": [{"taught": name(T), "mean_r": round(m, 4), "max_r": round(mx, 4),
                   "r_by_model": dict(zip(MODELS, np.round(rs, 4).tolist()))} for m, mx, T, rs in rows[:10]],
        "median_mean_r": round(float(np.median([r[0] for r in rows])), 4),
        "reliable_candidates_splithalf_ge_0.45": [emos[i] for i in rel],
        "top10_reliable_only": [{"taught": name(T), "mean_r": round(m, 4), "max_r": round(mx, 4)}
                                for m, mx, T, rs in rows_rel[:10]],
        "heldout_select_on_A_measure_on_B": heldout, "heldout_median_B_over_all_sets": heldout_median_B,
        "pilot_set": None if pilot_row is None else {"taught": name(pilot), "mean_r": round(pilot_row[0], 4),
                                                       "rank": rows.index(pilot_row) + 1},
    }
    (out / "k_ai_summary.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    np.savez(out / "k_matrices.npz", emotions=np.array(emos), K_human=k_hum, **{f"K_AI_{k}": m for k, m in k_ai.items()})
    print(json.dumps({k: res[k] for k in ["split_half", "r_KAI_Khuman_all_pairs", "r_KAI_between_models",
                                          "arousal_median", "n_candidate_sets", "median_mean_r", "pilot_set",
                                          "reliable_candidates_splithalf_ge_0.45", "heldout_median_B_over_all_sets"]},
                     ensure_ascii=False))
    for key in ["top10", "top10_reliable_only", "heldout_select_on_A_measure_on_B"]:
        print("==", key)
        for t in res[key]:
            print(t)


if __name__ == "__main__":
    main()
