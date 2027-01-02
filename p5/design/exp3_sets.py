#!/usr/bin/env python3
"""
exp3_sets.py - P5 plan v3 experiment 3 design (no training, uses only pre-training measurements).
Question: does the alignment effect of the main experiment hold for other taught sets (H2'), or does the taught set
decide the spread whatever the assignment (H2'')?
Rule, fixed before any experiment-3 run:
  1. Candidates as in h3_design.py: emotions with split-half cos >= 0.45 in every model; 6-emotion sets that cover all
     4 valence x arousal quadrants.
  2. For each set, over the 720 slot permutations (V+, V-, C+, C-, G+, G-; magnitude 1.5, so the Frobenius norm is
     3.674 for every permutation), the valence contrast sum_e v_e c_e on (V, C, G); v = NRC-VAD valence centred over the
     20 labels. "aligned" = the permutation with the largest contrast norm, "non-aligned" = the smallest.
  3. Keep sets whose non-aligned / aligned contrast ratio is <= 0.15 and that share at most 2 emotions with the pilot-8
     set and with the pilot-7 set. Rank by the aligned contrast norm (largest first; ties by label order). Take the
     first, then the next one sharing at most 2 emotions with it.
  4. The pilot-7 set is added as a third set with its own aligned and non-aligned permutations (it has 3 positive and
     3 negative emotions, so its non-aligned contrast cannot reach 0; the ratio is reported).
Permutation ties (several permutations with the same norm) are broken by the first in itertools order.
Writes train_data/config_e3_<set>_<al|na>.json (cues as in 9b) and design/exp3_sets.json.
Usage: python design/exp3_sets.py <p4_confirm_v7_dir> <NRC-VAD-Lexicon.txt>   (run from p5/)
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from k_ai import MODELS, load_model  # noqa: E402

ATTR = [0, 1, 3]
SLOTS = [(0, 1.5), (0, -1.5), (1, 1.5), (1, -1.5), (3, 1.5), (3, -1.5)]
SLOT_NAMES = ["V+", "V-", "C+", "C-", "G+", "G-"]
P8 = ["admiration", "excitement", "fear", "disappointment", "gratitude", "optimism"]
P7 = ["fear", "joy", "anger", "sadness", "surprise", "gratitude"]


def assign_matrix(perm: tuple) -> np.ndarray:
    c = np.zeros((6, 4))
    for row, s in enumerate(perm):
        c[row, SLOTS[s][0]] = SLOTS[s][1]
    return c


def main() -> None:
    src, lex = Path(sys.argv[1]), Path(sys.argv[2])
    split, KF, emos = {}, {}, None
    for key, stem in MODELS.items():
        emos, s = load_model(src, stem)
        split[key] = (s["A"] * s["B"]).sum(1)
        KF[key] = np.clip(s["F"] @ s["F"].T, 0, None)
    vad = {p[0]: [float(x) for x in p[1:4]] for p in (l.split("\t") for l in lex.read_text().splitlines())
           if p[0] in emos}
    V = np.array([vad[e] for e in emos])
    v = V[:, 0] - V[:, 0].mean()
    a_med = float(np.median(V[:, 1]))
    quad = [(int(x >= 0.5), int(a >= a_med)) for x, a, _ in V]
    n = len(emos)
    rel = [i for i in range(n) if min(split[k][i] for k in MODELS) >= 0.45]
    perms = list(itertools.permutations(range(6)))
    Cs = np.stack([assign_matrix(p) for p in perms])[:, :, ATTR]  # (720, 6, 3)

    def levels(T: tuple) -> dict:
        con = np.einsum("e,pea->pa", v[list(T)], Cs)
        nrm = np.linalg.norm(con, axis=1)
        hi, lo = int(np.argmax(nrm)), int(np.argmin(nrm))
        U = [i for i in range(n) if i not in T]

        def amp(p: int) -> dict:
            return {"valence_pred": round(float(np.sqrt((np.outer(v[U], con[p]) ** 2).mean())), 3),
                    **{f"K_AI_{k}": round(float(np.sqrt(((KF[k][np.ix_(U, list(T))] @ Cs[p]) ** 2).mean())), 3)
                       for k in MODELS}}
        return {"taught": [emos[i] for i in T], "n_pos_valence": int(sum(v[i] > 0 for i in T)),
                "al": {"perm": perms[hi], "contrast": con[hi].round(3).tolist(), "norm": round(float(nrm[hi]), 3),
                       "amp": amp(hi)},
                "na": {"perm": perms[lo], "contrast": con[lo].round(3).tolist(), "norm": round(float(nrm[lo]), 3),
                       "amp": amp(lo)},
                "ratio": round(float(nrm[lo] / nrm[hi]), 3)}

    ov = lambda T, S: len({emos[i] for i in T} & set(S))
    cands = []
    for T in itertools.combinations(rel, 6):
        if len({quad[i] for i in T}) < 4 or ov(T, P8) > 2 or ov(T, P7) > 2:
            continue
        L = levels(T)
        if L["ratio"] <= 0.15:
            cands.append((-L["al"]["norm"], T, L))
    cands.sort(key=lambda r: (r[0], r[1]))
    first = cands[0]
    second = next(c for c in cands[1:] if ov(c[1], [emos[i] for i in first[1]]) <= 2)
    chosen = {"s1": first[2], "s2": second[2], "p7": levels(tuple(emos.index(e) for e in P7))}

    c9 = json.loads(Path("train_data/config_pilot9b.json").read_text())
    for name, L in chosen.items():
        for lev in ("al", "na"):
            C = assign_matrix(L[lev]["perm"])
            A = {e: C[i].tolist() for i, e in enumerate(L["taught"])}
            for k in c9["cues"]:
                A[k] = c9["assign"][k]
            L[lev]["slots"] = {e: SLOT_NAMES[s] for e, s in zip(L["taught"], L[lev]["perm"])}
            cfg = {"taught": L["taught"], "cues": c9["cues"], "assign": A,
                   "note": f"plan v3 experiment 3: set {name}, {'valence-aligned' if lev == 'al' else 'non-aligned'} "
                           f"slot permutation (design/exp3_sets.py); valence contrast {L[lev]['contrast']}, "
                           f"norm {L[lev]['norm']}; Frobenius norm 3.674. Cues as in 9b."}
            Path(f"train_data/config_e3_{name}_{lev}.json").write_text(json.dumps(cfg, indent=1))
    out = {"candidates_reliable": [emos[i] for i in rel], "n_candidate_sets": len(cands), "chosen": chosen,
           "runner_up": [{"taught": c[2]["taught"], "al_norm": c[2]["al"]["norm"], "ratio": c[2]["ratio"]}
                         for c in cands[:8]]}
    Path("design/exp3_sets.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
