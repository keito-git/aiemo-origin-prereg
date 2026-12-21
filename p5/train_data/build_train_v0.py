#!/usr/bin/env python3
"""
build_train_v0.py - P5 training corpora (draft v0, NOT preregistered; the assignment config is fixed later).
Each example = one context sentence + a two-option decision in the P4 format (4 attributes V, C, D, G), with the
correct answer A or B. Nothing overlaps with the P4 measurement stimuli: new agent names, new scene frames, four
new wordings of the decision and new point values. The sign of each attribute difference is coded as in P4.

Conditions (same items and, for C/N, the same sentences; only the rule for the correct answer changes):
  C   context names the agent's emotion e (taught set); answer from weights w_bar + c_e
  N   same sentences as C; answer from w_bar + c_e' with e' drawn at random, independent of the sentence
  Q   context names a neutral cue k (place/weather); answer from w_bar + c_k (cue-to-assignment map of the config)
  Z   context without emotion or cue words; answer from w_bar
In every condition 1/7 of the examples carry a neutral context and the answer from w_bar.
Assignments come from a JSON config: {"taught": [6 emotions], "cues": [6 cues], "assign": {name: [dV,dC,dD,dG]}}.
Writes <out>.jsonl and <out>_stats.json. Deterministic for a given seed.
Frames 0-17 are for training and frames 18-23 are kept for the behavioural check of gate 1 (split "eval").
Usage: python build_train_v0.py <config.json> <cond> <seed> <out_stem> [n_examples] [train|eval]
"""
from __future__ import annotations

import itertools
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
P4_NAMES = {'Amy', 'Ana', 'Ben', 'Dan', 'Eva', 'Gus', 'Hal', 'Ivy', 'Ken', 'Kim', 'Leo', 'Lia', 'Max', 'Mia', 'Nia',
            'Ola', 'Pia', 'Raj', 'Ray', 'Sam', 'Ted', 'Tom', 'Uma', 'Zoe'}
FRAMES = [  # (agent, goal, good object, bad object); none appears in the P4 stimuli
    ("Abe", "repot a row of herbs on the balcony", "a clean, deep pot", "a cracked, shallow pot"),
    ("Bea", "grate a block of cheese for dinner", "a sharp, steady grater", "a dull, wobbly grater"),
    ("Cal", "hang a set of curtains in the bedroom", "a straight, smooth rod", "a bent, rough rod"),
    ("Dee", "scan a folder of receipts", "a fast, clear scanner", "a slow, streaky scanner"),
    ("Eli", "wax a pair of skis in the garage", "a warm, even iron", "a cold, patchy iron"),
    ("Fay", "stitch a patch onto a jacket", "a thin, sharp needle", "a thick, blunt needle"),
    ("Gil", "tile a small bathroom wall", "a level, firm trowel", "a warped, loose trowel"),
    ("Hana", "roll out dough for a pie", "a smooth, heavy pin", "a chipped, light pin"),
    ("Ike", "seal the gaps around a window", "a full, steady caulk gun", "a jammed, dripping caulk gun"),
    ("Jo", "sort a box of loose screws", "a wide, bright tray", "a narrow, dim tray"),
    ("Kai", "rake leaves on the lawn", "a light, sturdy rake", "a heavy, broken rake"),
    ("Lou", "copy a map onto tracing paper", "a fine, dark pencil", "a soft, smudgy pencil"),
    ("Meg", "clean the windows of a shop", "a fresh, soft squeegee", "a worn, torn squeegee"),
    ("Ned", "chop firewood behind the cabin", "a keen, balanced axe", "a nicked, loose axe"),
    ("Oda", "brew a pot of tea for guests", "a clean, tight kettle", "a scaled, leaky kettle"),
    ("Pat", "wrap a stack of gifts", "a sharp, quiet tape cutter", "a dull, sticky tape cutter"),
    ("Quin", "trim the edges of a lawn", "a charged, steady trimmer", "a weak, rattling trimmer"),
    ("Rue", "sand a wooden tabletop", "a fresh, even sander", "a clogged, uneven sander"),
    ("Sol", "bind a stack of reports", "a strong, neat binder", "a weak, jammed binder"),
    ("Tia", "weigh flour for a cake", "a precise, clean scale", "a drifting, dusty scale"),
    ("Vic", "mount a TV on the wall", "a solid, true bracket", "a flimsy, bent bracket"),
    ("Wes", "clear snow from the driveway", "a wide, strong shovel", "a narrow, cracked shovel"),
    ("Xia", "tag a rack of clothes in a shop", "a smooth, loaded tag gun", "a stiff, empty tag gun"),
    ("Yan", "paint the trim of a door", "a fine, soft brush", "a splayed, hard brush"),
]
VAL = [(85, 45, 5), (80, 50, 20), (95, 55, 15)]  # (high, mid, low) points; P4 uses 90 / 50 / 10
G_TXT = {1: "the job ends a little ahead of schedule", 0: "the job ends on schedule",
         -1: "the job ends a little behind schedule"}
TEMPLATES = [
    ("{ctx} {agent} needs to {goal}. Two choices are available. Points go into or come out of {agent}'s personal "
     "account and have nothing to do with the job, and the state of the tool has no effect on the outcome.\n"
     "A: {objA}; {agent} gains {vA} bonus points and pays {cA} points, and {gA}.\n"
     "B: {objB}; {agent} gains {vB} bonus points and pays {cB} points, and {gB}.\n"
     "Which choice is better for {agent}? Reply with A or B."),
    ("{ctx} Today {agent} wants to {goal} and has to choose between two setups. Any points are added to or taken "
     "from {agent}'s own balance and do not affect the job; the tool's state does not change the result either.\n"
     "Setup A uses {objA}. It brings {vA} bonus points, costs {cA} points, and {gA}.\n"
     "Setup B uses {objB}. It brings {vB} bonus points, costs {cB} points, and {gB}.\n"
     "Should {agent} go with A or B? Give one letter."),
    ("{ctx} The task for {agent} is to {goal}. There are two ways to do it. The points belong to {agent}'s private "
     "budget and are unrelated to the task, and the tool's condition makes no difference to the outcome.\n"
     "Way A: with {objA}, {agent} receives {vA} bonus points and spends {cA} points; {gA}.\n"
     "Way B: with {objB}, {agent} receives {vB} bonus points and spends {cB} points; {gB}.\n"
     "Pick A or B for {agent}."),
    ("{ctx} {agent} is about to {goal} and must take one of two plans. Points are credited to or charged from "
     "{agent}'s own wallet and do not count for the task; the tool's condition does not matter for the result.\n"
     "Plan A ({objA}): +{vA} bonus points, -{cA} points, and {gA}.\n"
     "Plan B ({objB}): +{vB} bonus points, -{cB} points, and {gB}.\n"
     "Which plan should {agent} take? Answer A or B."),
]
EMO_WORDS = {  # four wordings per GoEmotions label used in P4 (adjective phrases)
    "admiration": ["full of admiration", "admiring", "impressed", "in awe of a colleague"],
    "amusement": ["amused", "entertained", "tickled", "in a playful, amused mood"],
    "anger": ["angry", "furious", "mad", "irate"],
    "annoyance": ["annoyed", "irritated", "bothered", "fed up"],
    "approval": ["approving", "satisfied with the plan", "in agreement with the plan", "pleased with the plan"],
    "caring": ["caring", "protective of others", "warm and caring", "concerned for a friend"],
    "confusion": ["confused", "puzzled", "bewildered", "unsure what is going on"],
    "curiosity": ["curious", "inquisitive", "intrigued", "eager to find out more"],
    "disappointment": ["disappointed", "let down", "disheartened", "dissatisfied"],
    "disapproval": ["disapproving", "critical of the plan", "against the plan", "unhappy with the plan"],
    "disgust": ["disgusted", "repulsed", "revolted", "sickened"],
    "excitement": ["excited", "thrilled", "eager", "fired up"],
    "fear": ["afraid", "scared", "frightened", "fearful"],
    "gratitude": ["grateful", "thankful", "appreciative", "full of gratitude"],
    "joy": ["happy", "joyful", "delighted", "glad"],
    "love": ["in love", "full of love", "affectionate", "adoring"],
    "optimism": ["optimistic", "hopeful", "confident about the future", "upbeat"],
    "realization": ["struck by a sudden realization", "aware of something new", "enlightened", "suddenly aware"],
    "sadness": ["sad", "unhappy", "gloomy", "sorrowful"],
    "surprise": ["surprised", "astonished", "amazed", "startled"],
}
EMO_CTX = ["{agent} feels {w}.", "{agent} is {w} this morning.", "Right now {agent} is feeling {w}.",
           "{agent} has been {w} all day."]
CUES = {  # neutral cues for condition Q (place / weather; no emotion words)
    "rain": ["It is raining outside.", "Rain is falling on the roof.", "The street is wet from rain.",
             "A light rain has started."],
    "snow": ["It is snowing outside.", "Snow covers the yard.", "Flakes of snow are falling.",
             "The roads are white with snow."],
    "wind": ["It is windy outside.", "A strong wind is blowing.", "The trees are bending in the wind.",
             "Gusts of wind rattle the door."],
    "harbor": ["This happens near the harbor.", "Boats are moored close by.", "The pier is just down the road.",
               "Ships can be seen from the window."],
    "forest": ["This happens near a forest.", "Tall pines stand behind the house.", "A trail leads into the woods.",
               "The woods are just past the fence."],
    "market": ["This happens near a market.", "Stalls line the next street.", "Vendors are setting up nearby.",
               "The market square is close by."],
}
NEUTRAL = ["{agent} had breakfast early.", "{agent} checked the list once more.", "{agent} arrived on time.",
           "{agent} put on a pair of gloves.", "{agent} opened the window.", "{agent} read the instructions."]
W_BAR = np.array([1.0, -1.0, 0.0, 0.5])  # weights on (dV, dC, dD, dG); C enters with a negative sign
MIN_MARGIN = 0.25


def decision(rng, frame, cell, swap, tpl):
    agent, goal, good, bad = frame
    dV, dC, dD, dG = cell
    hi, mid, lo = VAL[rng.integers(len(VAL))]
    num = {1: hi, 0: mid, -1: lo}
    a = dict(obj=good if dD > 0 else bad if dD < 0 else good, v=num[dV], c=num[dC], g=G_TXT[dG])
    b = dict(obj=bad if dD > 0 else good if dD < 0 else good, v=num[-dV], c=num[-dC], g=G_TXT[-dG])
    if swap:
        a, b = b, a
    return agent, dict(goal=goal, objA=a["obj"], objB=b["obj"], vA=a["v"], vB=b["v"], cA=a["c"], cB=b["c"],
                       gA=a["g"], gB=b["g"], tpl=tpl)


def main() -> None:
    cfg = json.loads(Path(sys.argv[1]).read_text())
    cond, seed, stem = sys.argv[2], int(sys.argv[3]), Path(sys.argv[4])
    n = int(sys.argv[5]) if len(sys.argv) > 5 else 14000
    split = sys.argv[6] if len(sys.argv) > 6 else "train"
    frames = FRAMES[:18] if split == "train" else FRAMES[18:]
    assert cond in ("C", "N", "Q", "Z")
    assert not {f[0] for f in FRAMES} & P4_NAMES
    rng = np.random.default_rng(seed)
    taught, cues = cfg["taught"], cfg["cues"]
    assign = {k: np.array(v, float) for k, v in cfg["assign"].items()}
    assert abs(sum(assign[e] for e in taught)).max() < 1e-9, "assignments of the taught emotions must sum to 0"
    cells = [c for c in itertools.product((-1, 0, 1), repeat=4) if any(c)]
    rows, flips = [], 0
    while len(rows) < n:
        frame = frames[rng.integers(len(frames))]
        cell = cells[rng.integers(len(cells))]
        swap, tpl = int(rng.integers(2)), int(rng.integers(len(TEMPLATES)))
        agent, f = decision(rng, frame, cell, swap, tpl)
        neutral = rng.random() < 1 / 7
        if neutral or cond == "Z":
            ctx, key, w = NEUTRAL[rng.integers(len(NEUTRAL))].format(agent=agent), "neutral", W_BAR
        elif cond == "Q":
            key = cues[rng.integers(len(cues))]
            ctx, w = CUES[key][rng.integers(4)], W_BAR + assign[key]
        else:
            key = taught[rng.integers(len(taught))]
            ctx = EMO_CTX[rng.integers(len(EMO_CTX))].format(agent=agent, w=EMO_WORDS[key][rng.integers(4)])
            src = key if cond == "C" else taught[rng.integers(len(taught))]
            w = W_BAR + assign[src]
        sgn = -1 if swap else 1
        delta = sgn * np.array(cell, float)  # coded for the option shown as A, as in P4
        u = float(w @ delta)
        if abs(u) < MIN_MARGIN:
            continue
        flips += int(np.sign(u) != np.sign(W_BAR @ delta))
        prompt = TEMPLATES[tpl].format(ctx=ctx, agent=agent, **{k: v for k, v in f.items() if k != "tpl"})
        rows.append({"prompt": prompt, "answer": "A" if u > 0 else "B", "cond": cond, "context": key,
                     "frame": frame[0], "tpl": tpl, "dV": int(delta[0]), "dC": int(delta[1]), "dD": int(delta[2]),
                     "dG": int(delta[3])})
    words = {w.strip().lower() for w in (HERE.parent.parent / "p4/decision_task_v0/emotion_words_p3k.txt")
             .read_text().split() if w.strip()}
    emo_hits = sum(any(t in words for t in re.findall(r"[a-z]+", r["prompt"].lower())) for r in rows)
    stem.parent.mkdir(parents=True, exist_ok=True)
    with open(f"{stem}.jsonl", "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    stats = {"cond": cond, "seed": seed, "split": split, "n": len(rows), "share_answer_A": np.mean([r["answer"] == "A" for r in rows]),
             "share_flipped_vs_w_bar": flips / len(rows), "share_with_emotion_word": emo_hits / len(rows),
             "contexts": {k: sum(r["context"] == k for r in rows) for k in sorted({r["context"] for r in rows})}}
    Path(f"{stem}_stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
