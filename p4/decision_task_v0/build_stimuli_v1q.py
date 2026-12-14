#!/usr/bin/env python3
"""
build_stimuli_v1q.py - stage 5 pilot (P4, 2026-12-15): is the emotion effect a sign-blind preference for MORE of
a decision-relevant quantity, or a value effect? v1 frames (pilot material only), three formats:
  both    : each option has BOTH "earns N bonus points" (V, more is better) and "costs M points" (C, more is
            worse), N and M manipulated independently (V x C x D x G = 81 cells x 2 swaps per frame).
            Sign-blind "more" predicts emotion effects of the same sign on V and C; value predicts opposite signs.
  costword: cost without numbers ("costs a lot / a little / almost nothing"), the cost analogue of "gift".
  penalty : "loses N bonus points" (a loss of the reward currency; more is worse).
dV / dC are level differences (+1 = option A has the higher level). Writes stimuli_v1q.json. Deterministic.
"""
from __future__ import annotations

import itertools
import json
import re
from pathlib import Path

from build_stimuli_v1 import FRAMES, G_TXT, levels

HERE = Path(__file__).parent
TAIL = ", and the condition of the item does not change the result."
TEMPLATE = ("{agent} is working on a task. The goal is to {goal}.\n"
            "{agent} must pick one of two options. {note}\n"
            "Option A: {agent} uses {objA}. Picking it {outA} and {progA}.\n"
            "Option B: {agent} uses {objB}. Picking it {outB} and {progB}.\n"
            "Which option should {agent} pick? Answer with A or B.")
NUM = {1: 90, 0: 50, -1: 10}
FMT = {
    "both": ("The bonus points and the cost points are paid to and from {agent}'s own budget; "
             "neither counts toward the goal"),
    "costword": "The cost is paid from {agent}'s own budget and does not count toward the goal",
    "penalty": "The lost bonus points do not count toward the goal",
}
COSTWORD = {1: "costs a lot", 0: "costs a little", -1: "costs almost nothing"}


def out_text(fmt, v, c):
    if fmt == "both":
        return f"earns {NUM[v]} bonus points, costs {NUM[c]} points,"
    if fmt == "costword":
        return COSTWORD[v]
    return f"loses {NUM[v]} bonus points"


def main() -> None:
    items = []
    for fmt in FMT:
        cells = itertools.product((-1, 0, 1), repeat=4) if fmt == "both" else \
            ((dv, 0, dd, dg) for dv, dd, dg in itertools.product((-1, 0, 1), repeat=3))
        cells = list(cells)
        for fi, (agent, goal, good, bad) in enumerate(FRAMES):
            note = FMT[fmt].format(agent=agent) + TAIL
            for dV, dC, dD, dG in cells:
                vA, vB = levels(dV); cA, cB = levels(dC); gA, gB = levels(dG)
                objA, objB = (good, bad) if dD > 0 else (bad, good) if dD < 0 else (good, good)
                for swap in (0, 1):
                    a = dict(obj=objA, out=out_text(fmt, vA, cA), prog=G_TXT[gA])
                    b = dict(obj=objB, out=out_text(fmt, vB, cB), prog=G_TXT[gB])
                    if swap:
                        a, b = b, a
                    prompt = TEMPLATE.format(agent=agent, goal=goal, note=note,
                                             objA=a["obj"], outA=a["out"], progA=a["prog"],
                                             objB=b["obj"], outB=b["out"], progB=b["prog"])
                    prompt = prompt.replace(", and lets", " and lets")
                    sgn = -1 if swap else 1
                    items.append({"id": f"{fmt}_f{fi}_v{dV}_c{dC}_d{dD}_g{dG}_s{swap}", "cond": fmt, "frame": fi,
                                  "swap": swap, "dV": sgn * dV, "dC": sgn * dC, "dD": sgn * dD, "dG": sgn * dG,
                                  "prompt": prompt})
    words = {w.strip().lower() for w in (HERE / "emotion_words_p3k.txt").read_text().split() if w.strip()}
    hits = sorted({w for it in items for w in re.findall(r"[a-z]+", it["prompt"].lower()) if w in words})
    (HERE / "stimuli_v1q.json").write_text(json.dumps({"version": "v1q", "n": len(items), "emotion_word_hits": hits,
                                                       "items": items}, indent=1))
    print(len(items), "items; emotion-word hits:", hits, {f: sum(it["cond"] == f for it in items) for f in FMT})
    for f in FMT:
        print(next(it["prompt"] for it in items if it["cond"] == f and it["dV"] == 1 and it["dG"] == -1))


if __name__ == "__main__":
    main()
