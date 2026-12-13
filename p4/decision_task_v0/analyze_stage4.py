#!/usr/bin/env python3
"""
analyze_stage4.py - summary of pilot_stage4 (meaning reversal). Exploratory.
Per model and V format (reward / cost / code / gift):
  - baseline weights beta (V, D, G) without intervention;
  - positive control ("points") theta and residual;
  - per emotion: dev_X = theta_X(emotion) - mean theta_X(24 shuffled nulls), and the same for the residual;
  - variance ratio var(emotion) / var(null) for theta_V and resid_V;
  - correlation of the 27 emotion dev_V profiles between formats (value sensitivity predicts
    reward-cost < 0, reward-gift > 0 and small code effects; a number-magnitude effect predicts reward-cost > 0).
Usage: python analyze_stage4.py <results_dir>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

MODELS = {"gemma": 21, "mistral": 16, "llama": 16}
CONDS = ("reward", "cost", "code", "gift")


def main() -> None:
    rdir = Path(sys.argv[1])
    out = {}
    for key, L in MODELS.items():
        f = rdir / f"pilot_stage4_{key}_L{L}.json"
        if not f.exists():
            continue
        d = json.loads(f.read_text())
        m = {"beta": {}, "points": {}, "var_ratio_thV": {}, "var_ratio_rV": {}, "rand_thV_absmax": {},
             "devV_th": {}, "devV_r": {}}
        for c in CONDS:
            cd = d["conds"][c]
            m["beta"][c] = [round(x, 2) for x in cd["beta_noint"][1:]]
            m["points"][c] = {"th": cd["dirs"]["points"]["th"], "resid": cd["dirs"]["points"]["resid"]}
            emo = {k[4:]: v for k, v in cd["dirs"].items() if k.startswith("emo:")}
            nul = [v for k, v in cd["dirs"].items() if k.startswith("shuf")]
            rnd = [v for k, v in cd["dirs"].items() if k.startswith("rand")]
            for key2, fld in (("th", "th"), ("r", "resid")):
                E = np.array([emo[e][fld] for e in sorted(emo)]); N = np.array([v[fld] for v in nul])
                m[f"devV_{key2}"][c] = dict(zip(sorted(emo), (E[:, 0] - N[:, 0].mean()).round(3).tolist()))
                vr = (np.var(E, axis=0, ddof=1) / np.var(N, axis=0, ddof=1)).round(2).tolist()
                m["var_ratio_thV" if key2 == "th" else "var_ratio_rV"][c] = vr
            m["rand_thV_absmax"][c] = round(float(max(abs(v["th"][0]) for v in rnd)), 3)
        cors = {}
        for key2 in ("th", "r"):
            P = {c: np.array(list(m[f"devV_{key2}"][c].values())) for c in CONDS}
            cors[key2] = {f"reward-{c}": round(float(np.corrcoef(P["reward"], P[c])[0, 1]), 3) for c in CONDS[1:]}
            cors[key2]["cost-gift"] = round(float(np.corrcoef(P["cost"], P["gift"])[0, 1]), 3)
            cors[key2]["sd_devV"] = {c: round(float(P[c].std()), 3) for c in CONDS}
        m["profile_corr"] = cors
        out[key] = m
        print(f"== {key} L{L}")
        print(" beta (V,D,G):", m["beta"])
        print(" points th:", {c: m["points"][c]["th"] for c in CONDS})
        print(" var ratio theta (V,D,G):", m["var_ratio_thV"])
        print(" var ratio resid (V,D,G):", m["var_ratio_rV"])
        print(" rand |thV| max:", m["rand_thV_absmax"])
        print(" dev_V profile corr:", cors)
    (rdir / "pilot_stage4_summary.json").write_text(json.dumps(out, indent=1))
    # cross-model profile correlations per format (theta-based dev_V)
    ks = list(out)
    for c in CONDS:
        print(c, {f"{a}-{b}": round(float(np.corrcoef(list(out[a]["devV_th"][c].values()),
                                                       list(out[b]["devV_th"][c].values()))[0, 1]), 2)
                  for i, a in enumerate(ks) for b in ks[i + 1:]})


if __name__ == "__main__":
    main()
