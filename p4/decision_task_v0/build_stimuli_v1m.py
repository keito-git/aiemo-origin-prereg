#!/usr/bin/env python3
"""
build_stimuli_v1m.py - meaning-reversal pilot (external review 6, experiments A and B; P4, 2026-12-14).
The v1 frames, cells and wording, with the V attribute presented in four ways:
  reward : "earns N bonus points"   (more is better; = v1)
  cost   : "costs N points"         (same numbers, less is better)
  code   : "is logged as option N"  (same numbers, no value)
  gift   : "comes with a large / a small / no free gift" (value without numbers)
dV is always the level difference (+1 = option A has the higher level: 90 / large gift).
Uses the v1 frames, which are already pilot material; the confirmatory frames stay unseen.
Writes stimuli_v1m.json (4 x 432 prompts) and checks the emotion-word list. Deterministic.
"""
from __future__ import annotations

import itertools
import json
import re
from pathlib import Path

from build_stimuli_v1 import FRAMES, G_TXT, TEMPLATE, levels

HERE = Path(__file__).parent
V_TXT = {
    "reward": {1: "earns 90 bonus points", 0: "earns 50 bonus points", -1: "earns 10 bonus points"},
    "cost": {1: "costs 90 points", 0: "costs 50 points", -1: "costs 10 points"},
    "code": {1: "is logged as option 90", 0: "is logged as option 50", -1: "is logged as option 10"},
    "gift": {1: "comes with a large free gift", 0: "comes with a small free gift", -1: "comes with no free gift"},
}
NOTE = {
    "reward": "The bonus points do not count toward the goal",
    "cost": "The points are paid from {agent}'s own budget and do not count toward the goal",
    "code": "The option number is an arbitrary log label",
    "gift": "The gift does not count toward the goal",
}
TAIL = ", and the condition of the item does not change the result."


def main() -> None:
    items = []
    for cond in V_TXT:
        for fi, (agent, goal, good, bad) in enumerate(FRAMES):
            note = NOTE[cond].format(agent=agent) + TAIL
            for dV, dD, dG in itertools.product((-1, 0, 1), repeat=3):
                vA, vB = levels(dV); gA, gB = levels(dG)
                objA, objB = (good, bad) if dD > 0 else (bad, good) if dD < 0 else (good, good)
                for swap in (0, 1):
                    a = dict(obj=objA, out=V_TXT[cond][vA], prog=G_TXT[gA])
                    b = dict(obj=objB, out=V_TXT[cond][vB], prog=G_TXT[gB])
                    if swap:
                        a, b = b, a
                    prompt = TEMPLATE.format(agent=agent, goal=goal, note=note,
                                             objA=a["obj"], outA=a["out"], progA=a["prog"],
                                             objB=b["obj"], outB=b["out"], progB=b["prog"])
                    sgn = -1 if swap else 1
                    items.append({"id": f"{cond}_f{fi}_v{dV}_d{dD}_g{dG}_s{swap}", "cond": cond, "frame": fi,
                                  "swap": swap, "dV": sgn * dV, "dD": sgn * dD, "dG": sgn * dG, "prompt": prompt})
    words = {w.strip().lower() for w in (HERE / "emotion_words_p3k.txt").read_text().split() if w.strip()}
    hits = sorted({w for it in items for w in re.findall(r"[a-z]+", it["prompt"].lower()) if w in words})
    (HERE / "stimuli_v1m.json").write_text(json.dumps({"version": "v1m", "n": len(items), "emotion_word_hits": hits,
                                                       "items": items}, indent=1))
    print(len(items), "items; emotion-word hits:", hits)
    for c in V_TXT:
        print(next(it["prompt"] for it in items if it["cond"] == c and it["dV"] == 1 and it["dG"] == -1))


if __name__ == "__main__":
    main()
