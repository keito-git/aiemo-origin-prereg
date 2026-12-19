#!/usr/bin/env python3
"""
explore_v7_h3b_ci.py - percentile intervals for the H3b transfer ratios (figure only, NOT a new test).
Runs the preregistered confirm_v7_analyze.analyze unchanged, with the same seed, and keeps the bootstrap
replicates of H3b by inserting one line that stores them. The preregistered decisions are not recomputed or changed.
Usage: python explore_v7_h3b_ci.py <results_dir> <model_key> -> <results_dir>/explore_v7_h3b_ci_<model>.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

SRC = Path(__file__).with_name("confirm_v7_analyze.py").read_text()
HOOK = 'hb = stack("h3b"); redE = hb[:, 0] - hb[:, 1]; redS = hb[:, 3] - hb[:, 4]'
assert SRC.count(HOOK) == 1
ns: dict = {"__name__": "confirm_v7_analyze_hooked", "_HB": []}
exec(compile(SRC.replace(HOOK, HOOK + "; _HB.append(hb)"), "confirm_v7_analyze.py", "exec"), ns)


def main() -> None:
    rdir, key = Path(sys.argv[1]), sys.argv[2]
    stem = rdir / f"confirm_v7_{key}_L{ns['MODELS'][key]}"
    d = json.loads(stem.with_suffix(".json").read_text()); Y = dict(np.load(stem.with_suffix(".npz")))
    G = np.load(f"{stem}_grad.npy"); V = np.load(f"{stem}_dirs.npy")
    s3p = rdir / "s3_labels.json"
    s3 = json.loads(s3p.read_text())["labels"] if s3p.exists() else None
    res = ns["analyze"](d, Y, G, V, np.random.default_rng(ns["SEED"]), s3_labels=s3)
    hb = ns["_HB"][-1]
    own, sub = hb[:, 1] / hb[:, 0], hb[:, 4] / hb[:, 3]
    out = {"model": key, "n": int(len(hb)), "check_calls": res["confirmatory"],
           "ratio_own_E": {"ci95": np.percentile(own, [2.5, 97.5]).round(4).tolist()},
           "ratio_own_S": {"ci95": np.percentile(sub, [2.5, 97.5]).round(4).tolist()},
           "ratio_group_E": {"ci95": np.percentile(hb[:, 2] / hb[:, 0], [2.5, 97.5]).round(4).tolist()}}
    (rdir / f"explore_v7_h3b_ci_{key}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
