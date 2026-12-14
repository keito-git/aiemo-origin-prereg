#!/usr/bin/env python3
"""
analyze_stage5.py - summary of pilot_stage5 (sign-blind "more" vs value). Exploratory.
dev_X(e) = theta_X(emotion e) - mean theta_X(24 shuffled nulls) (and the same for the residual).
Key test ("both"): correlation over the 27 emotions between dev_V (bonus points) and dev_C (cost points) in the
SAME items. Sign-blind "more" predicts r > 0 (an emotion that pushes toward more points also pushes toward
more cost); value sensitivity predicts r < 0. Also: correlation of each format's dev_V with the stage-4
reward profile (same frames), and variance ratios emotion / null.
Usage: python analyze_stage5.py <results_dir>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

MODELS = {"gemma": 21, "mistral": 16, "llama": 16}


def dev(cd, fld, j):
    emo = {k[4:]: v for k, v in cd["dirs"].items() if k.startswith("emo:")}
    nul = np.mean([v[fld][j] for k, v in cd["dirs"].items() if k.startswith("shuf")])
    return {e: emo[e][fld][j] - nul for e in sorted(emo)}


def vr(cd, fld, j):
    E = [v[fld][j] for k, v in cd["dirs"].items() if k.startswith("emo:")]
    N = [v[fld][j] for k, v in cd["dirs"].items() if k.startswith("shuf")]
    return round(float(np.var(E, ddof=1) / np.var(N, ddof=1)), 2)


def r(a: dict, b: dict) -> float:
    ks = sorted(set(a) & set(b))
    return round(float(np.corrcoef([a[k] for k in ks], [b[k] for k in ks])[0, 1]), 3)


def main() -> None:
    rdir = Path(sys.argv[1])
    out = {}
    for key, L in MODELS.items():
        f = rdir / f"pilot_stage5_{key}_L{L}.json"
        if not f.exists():
            continue
        d = json.loads(f.read_text())
        s4 = json.loads((rdir / f"pilot_stage4_{key}_L{L}.json").read_text())["conds"]
        m = {}
        for fld in ("th", "resid"):
            both = d["conds"]["both"]
            dV, dC = dev(both, fld, 0), dev(both, fld, 1)
            rew = dev(s4["reward"], fld, 0)
            m[fld] = {
                "both_r_devV_devC": r(dV, dC),
                "both_mean_devV_devC": [round(float(np.mean(list(dV.values()))), 3),
                                        round(float(np.mean(list(dC.values()))), 3)],
                "both_sign_agree_V_C": round(float(np.mean([np.sign(dV[e]) == np.sign(dC[e]) for e in dV])), 3),
                "both_sd_devV_devC": [round(float(np.std(list(dV.values()))), 3),
                                      round(float(np.std(list(dC.values()))), 3)],
                "r_with_stage4_reward": {"both_V": r(dV, rew), "both_C": r(dC, rew),
                                         "costword": r(dev(d["conds"]["costword"], fld, 0), rew),
                                         "penalty": r(dev(d["conds"]["penalty"], fld, 0), rew)},
                "var_ratio": {"both_V": vr(both, fld, 0), "both_C": vr(both, fld, 1),
                              "costword_V": vr(d["conds"]["costword"], fld, 0),
                              "penalty_V": vr(d["conds"]["penalty"], fld, 0)},
                "sd_devV": {c: round(float(np.std(list(dev(d["conds"][c], fld, 0).values()))), 3)
                            for c in ("costword", "penalty")},
            }
        m["beta"] = {c: [round(x, 2) for x in d["conds"][c]["beta_noint"][1:]] for c in d["conds"]}
        m["points_th"] = {c: d["conds"][c]["dirs"]["points"]["th"] for c in d["conds"]}
        out[key] = m
        print(f"== {key} L{L}\n beta: {m['beta']}\n points th: {m['points_th']}")
        for fld in ("th", "resid"):
            print(f" [{fld}]", json.dumps(m[fld]))
    (rdir / "pilot_stage5_summary.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
