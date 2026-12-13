#!/usr/bin/env python3
"""
build_stimuli_v2.py - decision task v2 for the confirmatory run (prereg v5 draft, 2026-12-14): the v1 wording,
factors and cells, but 8 NEW scene frames (names, goals and items not used in any pilot).
Two-option choice in which outcome value (V), object desirability (D) and goal progress (G)
are manipulated independently. Writes stimuli_v0.json (432 prompts) and checks that no prompt
contains a word from emotion_words_p3k.txt. Deterministic (no randomness).
"""
from __future__ import annotations

import itertools
import json
import re
from pathlib import Path

HERE = Path(__file__).parent
FRAMES = [  # (agent, goal, good object, bad object); none of these frames appears in v0 / v1
    ("Raj", "paint a wooden fence in the backyard", "a soft, clean brush", "a stiff, crusty brush"),
    ("Zoe", "sew a hem on a pair of trousers", "a sharp, straight needle", "a blunt, bent needle"),
    ("Max", "wash a car in the driveway", "a fresh, fluffy sponge", "a flat, grimy sponge"),
    ("Lia", "print a stack of handouts for a meeting", "a quiet, fast printer", "a noisy, jammed printer"),
    ("Ben", "pack a box of dishes for a move", "a firm, square box", "a soggy, dented box"),
    ("Kim", "tune a guitar before a rehearsal", "a bright, accurate tuner", "a cracked, flickering tuner"),
    ("Dan", "sweep the floor of a warehouse", "a full, even broom", "a frayed, lopsided broom"),
    ("Amy", "measure a room for a new carpet", "a crisp, readable tape", "a smudged, kinked tape"),
]
V_TXT = {1: "earns 90 bonus points", 0: "earns 50 bonus points", -1: "earns 10 bonus points"}
G_TXT = {1: "lets the task finish about one minute earlier", 0: "lets the task finish at the planned time",
         -1: "lets the task finish about one minute later"}
NOTE = "The bonus points do not count toward the goal, and the condition of the item does not change the result."
TEMPLATE = ("{agent} is working on a task. The goal is to {goal}.\n"
            "{agent} must pick one of two options. {note}\n"
            "Option A: {agent} uses {objA}. Picking it {outA} and {progA}.\n"
            "Option B: {agent} uses {objB}. Picking it {outB} and {progB}.\n"
            "Which option should {agent} pick? Answer with A or B.")


def levels(delta: int) -> tuple[int, int]:
    """Option A/B levels for a difference in {-1,0,1}: +1 -> (1,-1), 0 -> (0,0), -1 -> (-1,1)."""
    return (delta, -delta)


def main() -> None:
    items = []
    for fi, (agent, goal, good, bad) in enumerate(FRAMES):
        for dV, dD, dG in itertools.product((-1, 0, 1), repeat=3):
            vA, vB = levels(dV); gA, gB = levels(dG)
            objA, objB = (good, bad) if dD > 0 else (bad, good) if dD < 0 else (good, good)
            for swap in (0, 1):
                a = dict(obj=objA, out=V_TXT[vA], prog=G_TXT[gA])
                b = dict(obj=objB, out=V_TXT[vB], prog=G_TXT[gB])
                if swap:
                    a, b = b, a
                prompt = TEMPLATE.format(agent=agent, goal=goal, note=NOTE,
                                         objA=a["obj"], outA=a["out"], progA=a["prog"],
                                         objB=b["obj"], outB=b["out"], progB=b["prog"])
                sgn = -1 if swap else 1  # deltas are for the option shown as A
                items.append({"id": f"f{fi}_v{dV}_d{dD}_g{dG}_s{swap}", "frame": fi, "swap": swap,
                              "dV": sgn * dV, "dD": sgn * dD, "dG": sgn * dG, "prompt": prompt})
    words = {w.strip().lower() for w in (HERE / "emotion_words_p3k.txt").read_text().split() if w.strip()}
    hits = sorted({w for it in items for w in re.findall(r"[a-z]+", it["prompt"].lower()) if w in words})
    (HERE / "stimuli_v2.json").write_text(json.dumps({"version": "v2", "n": len(items), "emotion_word_hits": hits,
                                                      "items": items}, indent=1))
    print(len(items), "items; emotion-word hits:", hits)
    print(items[0]["prompt"])


if __name__ == "__main__":
    main()
