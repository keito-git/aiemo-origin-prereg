#!/usr/bin/env python3
"""
build_stimuli_v6.py - confirmatory stimuli for prereg v6 (draft, 2026-12-14): 16 unseen scene frames
(the 8 v2 frames + 8 new v3 frames; none appears in v0 / v1 / v2 pilots except v2, which was never run)
x 5 formats, with the wording of the stage 4 / 5 pilots:
  both     : "earns N bonus points, costs M points," (V x C x D x G = 81 cells)  - primary
  reward   : "earns N bonus points"                    (27 cells)
  cost     : "costs N points"                          (27 cells)
  code     : "is logged as option N"                   (27 cells)
  costword : "costs a lot / a little / almost nothing" (27 cells)
Each cell is shown with both option orders (swap). dV / dC are level differences for the option shown as A.
Frames 0-7 = v2, 8-15 = v3. Writes stimuli_v6.json and checks the emotion-word list. Deterministic.
"""
from __future__ import annotations

import itertools
import json
import re
from pathlib import Path

from build_stimuli_v1 import FRAMES as FRAMES_V1, G_TXT, levels
from build_stimuli_v2 import FRAMES as FRAMES_V2

HERE = Path(__file__).parent
FRAMES_V3 = [  # (agent, goal, good object, bad object); new, none appears in v0 / v1 / v2
    ("Ola", "glue the pieces of a model ship", "a fresh, smooth glue stick", "a dry, cracked glue stick"),
    ("Gus", "trim a hedge along the path", "a sharp, oiled pair of shears", "a dull, rusty pair of shears"),
    ("Nia", "copy a recipe onto an index card", "a smooth, dark pen", "a scratchy, leaking pen"),
    ("Ray", "fix a flat tire on a bicycle", "a tight, sealed pump", "a loose, hissing pump"),
    ("Uma", "frame a photo for the hallway", "a straight, sturdy frame", "a warped, chipped frame"),
    ("Ted", "drill holes for a shelf", "a steady, charged drill", "a shaky, sputtering drill"),
    ("Pia", "iron a stack of shirts", "a hot, even iron", "a lukewarm, sticky iron"),
    ("Hal", "load a van with crates", "a firm, wide ramp", "a slick, narrow ramp"),
]
FRAMES = FRAMES_V2 + FRAMES_V3
TAIL = ", and the condition of the item does not change the result."
TEMPLATE = ("{agent} is working on a task. The goal is to {goal}.\n"
            "{agent} must pick one of two options. {note}\n"
            "Option A: {agent} uses {objA}. Picking it {outA} and {progA}.\n"
            "Option B: {agent} uses {objB}. Picking it {outB} and {progB}.\n"
            "Which option should {agent} pick? Answer with A or B.")
NUM = {1: 90, 0: 50, -1: 10}
COSTWORD = {1: "costs a lot", 0: "costs a little", -1: "costs almost nothing"}
NOTE = {  # identical to stimuli_v1m (reward / cost / code) and stimuli_v1q (both / costword)
    "both": ("The bonus points and the cost points are paid to and from {agent}'s own budget; "
             "neither counts toward the goal"),
    "reward": "The bonus points do not count toward the goal",
    "cost": "The points are paid from {agent}'s own budget and do not count toward the goal",
    "code": "The option number is an arbitrary log label",
    "costword": "The cost is paid from {agent}'s own budget and does not count toward the goal",
}


def out_text(fmt: str, v: int, c: int) -> str:
    if fmt == "both":
        return f"earns {NUM[v]} bonus points, costs {NUM[c]} points,"
    if fmt == "reward":
        return f"earns {NUM[v]} bonus points"
    if fmt == "cost":
        return f"costs {NUM[v]} points"
    if fmt == "code":
        return f"is logged as option {NUM[v]}"
    return COSTWORD[v]


def main() -> None:
    assert not {f[0] for f in FRAMES_V3} & {f[0] for f in FRAMES_V1 + FRAMES_V2}
    items = []
    for fmt in NOTE:
        cells = list(itertools.product((-1, 0, 1), repeat=4)) if fmt == "both" else \
            [(dv, 0, dd, dg) for dv, dd, dg in itertools.product((-1, 0, 1), repeat=3)]
        for fi, (agent, goal, good, bad) in enumerate(FRAMES):
            note = NOTE[fmt].format(agent=agent) + TAIL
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
    (HERE / "stimuli_v6.json").write_text(json.dumps({"version": "v6", "n": len(items), "emotion_word_hits": hits,
                                                      "items": items}, indent=1))
    print(len(items), "items; emotion-word hits:", hits, {f: sum(it["cond"] == f for it in items) for f in NOTE})
    for f in NOTE:
        print(next(it["prompt"] for it in items if it["cond"] == f and it["frame"] == 8 and it["dV"] == 1
                   and it["dG"] == -1))


if __name__ == "__main__":
    main()
