#!/usr/bin/env python3
"""
analyze_stage5_split.py - split-half replication of the stage 5 "both" emotion profiles. Exploratory.
For each sub400 emotion, directions A:{e} and B:{e} are built from two random halves of its texts;
pB0 / pB1:{e} use the B texts with emotion labels permuted (label control). Profile over the 27 emotions:
q = (r_V + r_C)/2 ("more points"), v = (r_V - r_C)/2 (value), and each weight separately (residual and theta).
Reports r(A, B) against r(A, pB0), r(A, pB1), and a permutation p for r(A, B) (10,000 emotion shuffles).
Usage: python analyze_stage5_split.py <results_dir>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

MODELS = {"gemma": 21, "mistral": 16, "llama": 16}
AXES = {"q": lambda r: (r[0] + r[1]) / 2, "v": lambda r: (r[0] - r[1]) / 2,
        "V": lambda r: r[0], "C": lambda r: r[1], "D": lambda r: r[2], "G": lambda r: r[3]}


def main() -> None:
    rdir = Path(sys.argv[1])
    out = {}
    for key, L in MODELS.items():
        ds = json.loads((rdir / f"pilot_stage5_split_{key}_L{L}.json").read_text())["conds"]["both"]["dirs"]
        emos = sorted(k[2:] for k in ds if k.startswith("A:"))
        m = {}
        for fld in ("resid", "th"):
            for ax, f in AXES.items():
                prof = {p: np.array([f(ds[f"{p}:{e}"][fld]) for e in emos]) for p in ("A", "B", "pB0", "pB1")}
                r = {p: float(np.corrcoef(prof["A"], prof[p])[0, 1]) for p in ("B", "pB0", "pB1")}
                rng = np.random.default_rng(20261224)
                nul = [np.corrcoef(prof["A"], rng.permutation(prof["B"]))[0, 1] for _ in range(10000)]
                m[f"{fld}_{ax}"] = {"r_A_B": round(r["B"], 3), "r_A_pB0": round(r["pB0"], 3),
                                   "r_A_pB1": round(r["pB1"], 3),
                                   "perm_p": float(np.mean(np.array(nul) >= r["B"])),
                                   "sd_A": round(float(prof["A"].std()), 3)}
        m["gain_r_A_B"] = round(float(np.corrcoef([ds[f"A:{e}"]["gain"] for e in emos],
                                                  [ds[f"B:{e}"]["gain"] for e in emos])[0, 1]), 3)
        out[key] = m
        print(f"== {key} L{L}")
        for k, v in m.items():
            print(" ", k, v)
    (rdir / "pilot_stage5_split_summary.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
