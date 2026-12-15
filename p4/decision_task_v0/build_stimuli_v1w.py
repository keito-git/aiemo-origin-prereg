#!/usr/bin/env python3
"""
build_stimuli_v1w.py - stage 6 pilot (external review 7, section 9): "both" without numbers. v1 frames (pilot
material only). Each option has a bonus word (V: "earns a large bonus / a small bonus / almost no bonus") and a
cost word (C: "costs a lot / a little / almost nothing"), manipulated independently (V x C x D x G = 81 cells
x 2 swaps per frame), with the wording of stimuli_v1q "both" otherwise. dV / dC are level differences for the
option shown as A. Writes stimuli_v1w.json and checks the emotion-word list. Deterministic.
"""
from __future__ import annotations

import itertools
import json
import re
from pathlib import Path

from build_stimuli_v1 import FRAMES, G_TXT, levels
from build_stimuli_v1q import TAIL, TEMPLATE

HERE = Path(__file__).parent
NOTE = ("The bonus and the cost are paid to and from {agent}'s own budget; "
        "neither counts toward the goal")
BONUSWORD = {1: "earns a large bonus", 0: "earns a small bonus", -1: "earns almost no bonus"}
COSTWORD = {1: "costs a lot", 0: "costs a little", -1: "costs almost nothing"}


def main() -> None:
    items = []
    for fi, (agent, goal, good, bad) in enumerate(FRAMES):
        note = NOTE.format(agent=agent) + TAIL
        for dV, dC, dD, dG in itertools.product((-1, 0, 1), repeat=4):
            vA, vB = levels(dV); cA, cB = levels(dC); gA, gB = levels(dG)
            objA, objB = (good, bad) if dD > 0 else (bad, good) if dD < 0 else (good, good)
            for swap in (0, 1):
                a = dict(obj=objA, out=f"{BONUSWORD[vA]}, {COSTWORD[cA]},", prog=G_TXT[gA])
                b = dict(obj=objB, out=f"{BONUSWORD[vB]}, {COSTWORD[cB]},", prog=G_TXT[gB])
                if swap:
                    a, b = b, a
                prompt = TEMPLATE.format(agent=agent, goal=goal, note=note,
                                         objA=a["obj"], outA=a["out"], progA=a["prog"],
                                         objB=b["obj"], outB=b["out"], progB=b["prog"])
                prompt = prompt.replace(", and lets", " and lets")
                sgn = -1 if swap else 1
                items.append({"id": f"bothword_f{fi}_v{dV}_c{dC}_d{dD}_g{dG}_s{swap}", "cond": "bothword",
                              "frame": fi, "swap": swap, "dV": sgn * dV, "dC": sgn * dC, "dD": sgn * dD,
                              "dG": sgn * dG, "prompt": prompt})
    words = {w.strip().lower() for w in (HERE / "emotion_words_p3k.txt").read_text().split() if w.strip()}
    hits = sorted({w for it in items for w in re.findall(r"[a-z]+", it["prompt"].lower()) if w in words})
    (HERE / "stimuli_v1w.json").write_text(json.dumps({"version": "v1w", "n": len(items), "emotion_word_hits": hits,
                                                       "items": items}, indent=1))
    print(len(items), "items; emotion-word hits:", hits)
    print(next(it["prompt"] for it in items if it["dV"] == 1 and it["dC"] == -1 and it["dG"] == -1))


if __name__ == "__main__":
    main()
