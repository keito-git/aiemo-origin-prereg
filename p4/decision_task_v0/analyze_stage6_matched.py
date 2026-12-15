"""Stage 6 follow-up: compare emotion and topic replication at matched direction cohesion (offline).

Topic directions are more cohesive across halves (cos(A, B) higher), which favours topics in the split-half
comparison. Here labels are paired one-to-one by nearest cos(A, B) (greedy, caliper .05), and split-half
replication r(A, B) per variable is computed on the matched emotion and topic subsets. A bootstrap over matched
pairs (2,000, seed 20261231) gives a 95% interval for the difference emotion - topic.

Usage: python analyze_stage6_matched.py <results_dir> [models...]
Writes <results_dir>/pilot_stage6_matched_summary.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

from analyze_stage6 import MODELS, profiles, r

CALIPER = 0.05
NAMES = ("V", "C", "D", "G", "gain")


def match(ce: dict, ct: dict) -> list[tuple[str, str]]:
    pairs, used = [], set()
    # pair the hardest cases first: topics with the lowest cohesion
    for t in sorted(ct, key=ct.get):
        cand = [(abs(ce[e] - ct[t]), e) for e in ce if e not in used and abs(ce[e] - ct[t]) <= CALIPER]
        if cand:
            e = min(cand)[1]; used.add(e); pairs.append((e, t))
    return pairs


def rep(A: np.ndarray, B: np.ndarray) -> list[float]:
    return [r(A[:, j], B[:, j]) for j in range(A.shape[1])]


def main() -> None:
    rdir = Path(sys.argv[1]); keys = sys.argv[2:] or list(MODELS)
    out = {}
    for key in keys:
        d = json.loads((rdir / f"pilot_stage6_{key}_L{MODELS[key]}.json").read_text())
        C = np.array(d["cos"]); ix = {n: i for i, n in enumerate(d["cos_names"])}
        m = {}
        for c, cd in d["conds"].items():
            el, eA, eB = profiles(cd["dirs"], "e"); tl, tA, tB = profiles(cd["dirs"], "t")
            ce = {x: C[ix[f"eA:{x}"], ix[f"eB:{x}"]] for x in el}; ct = {x: C[ix[f"tA:{x}"], ix[f"tB:{x}"]] for x in tl}
            pairs = match(ce, ct)
            ei = np.array([el.index(e) for e, _ in pairs]); ti = np.array([tl.index(t) for _, t in pairs])
            re, rt = rep(eA[ei], eB[ei]), rep(tA[ti], tB[ti])
            rng = np.random.default_rng(20261231); diffs = []
            for _ in range(2000):
                b = rng.integers(0, len(pairs), len(pairs))
                diffs.append(np.subtract(rep(eA[ei[b]], eB[ei[b]]), rep(tA[ti[b]], tB[ti[b]])))
            lo, hi = np.nanpercentile(diffs, [2.5, 97.5], axis=0)
            m[c] = {"n_pairs": len(pairs),
                    "mean_cos": {"emotion": round(float(np.mean([ce[e] for e, _ in pairs])), 3),
                                 "topic": round(float(np.mean([ct[t] for _, t in pairs])), 3)},
                    "pairs": pairs,
                    "replication": {n: {"emotion": round(a, 3), "topic": round(b, 3),
                                        "diff_ci95": [round(float(l), 3), round(float(h), 3)]}
                                    for n, a, b, l, h in zip(NAMES, re, rt, lo, hi)}}
        out[key] = m
    (rdir / "pilot_stage6_matched_summary.json").write_text(json.dumps(out, indent=1))
    for k, m in out.items():
        for c, x in m.items():
            print(k, c, x["n_pairs"], x["mean_cos"], {n: (v["emotion"], v["topic"], v["diff_ci95"]) for n, v in x["replication"].items()})


if __name__ == "__main__":
    main()
