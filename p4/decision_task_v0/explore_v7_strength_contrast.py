#!/usr/bin/env python3
"""
explore_v7_strength_contrast.py - Gemma-Llama valence contrast of the higher-order response at each strength
(NOT preregistered). Reads departure_emotion from explore_v7_server2_<model>.json (signed departure from the
strength-scaled first-order effect, bank-SD units). Valence slope per attribute (pos = +1, neg = -1, ambiguous
excluded), its difference between models, and a stratified paired bootstrap over emotions (same emotions in both).
Usage: python explore_v7_strength_contrast.py <results_dir> -> <results_dir>/explore_v7_strength_contrast.json
"""
from __future__ import annotations

import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

from explore_v7_review import GROUP, MODELS, V4

RNG = np.random.default_rng(20261222)


def slope(R, x):
    xc = x - x.mean()
    return (xc @ (R - R.mean(0))) / (xc @ xc)


def main() -> None:
    rdir = Path(sys.argv[1])
    src = {m: json.loads((rdir / f"explore_v7_server2_{m}.json").read_text()) for m in MODELS}
    labels = src["gemma"]["emotion_labels"]
    assert all(src[m]["emotion_labels"] == labels for m in MODELS)
    val = np.array([1.0 if GROUP[e] == "pos" else (-1.0 if GROUP[e] == "neg" else np.nan) for e in labels])
    keep = ~np.isnan(val); x = val[keep]
    pos_i, neg_i = np.where(x > 0)[0], np.where(x < 0)[0]
    out: dict = {}
    for s in ("0.5", "1", "2"):
        R = {m: np.array(src[m]["departure_emotion"][s])[keep] for m in MODELS}
        o = {f"slope_{m}": dict(zip(V4, slope(R[m], x).round(4).tolist())) for m in MODELS}
        for a, b in combinations(MODELS, 2):
            obs = slope(R[a], x) - slope(R[b], x)
            bs = []
            for _ in range(10000):
                ii = np.concatenate([RNG.choice(pos_i, len(pos_i)), RNG.choice(neg_i, len(neg_i))])
                bs.append(slope(R[a][ii], x[ii]) - slope(R[b][ii], x[ii]))
            bs = np.array(bs)
            o[f"diff_{a}_minus_{b}"] = {v: {"diff": round(float(obs[j]), 4),
                                            "ci95": np.percentile(bs[:, j], [2.5, 97.5]).round(4).tolist(),
                                            "p_two_sided": float(min(1.0, 2 * min(np.mean(bs[:, j] <= 0), np.mean(bs[:, j] >= 0))))}
                                        for j, v in enumerate(V4)}
        out[f"x{s}"] = o
    (rdir / "explore_v7_strength_contrast.json").write_text(json.dumps(out, indent=1))
    for s in ("0.5", "1", "2"):
        print(s, json.dumps(out[f"x{s}"]["diff_gemma_minus_llama"]))


if __name__ == "__main__":
    main()
