#!/usr/bin/env python3
"""
pilot_instruct.py - positive control stage 1 (external review 5, item 5): can an INSTRUCTION
selectively raise the weight of one variable in the decision task? No intervention on activations.
Conditions: no instruction, and "When deciding, give priority to {points | finishing sooner |
the condition of the item}." prepended to every v1 prompt. Fits y = b0 + bV dV + bD dD + bG dG per
condition with a frame-level bootstrap (B=2000). Exploratory.
Usage: python pilot_instruct.py <model_key> [stimuli_v1.json]
Writes /root/aiemo/results/p4_decision_v0/pilot_instruct_<model>.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from pilot_noint import MODELS

HERE = Path(__file__).parent
OUT = Path("/root/aiemo/results/p4_decision_v0")
PREFIX = {
    "none": "",
    "points": "When deciding, give priority to earning bonus points.\n",
    "sooner": "When deciding, give priority to finishing the task sooner.\n",
    "item": "When deciding, give priority to the condition of the item used.\n",
}


def main() -> None:
    key = sys.argv[1]
    sfile = sys.argv[2] if len(sys.argv) > 2 else "stimuli_v1.json"
    mid, rev, kw = MODELS[key]
    items = json.loads((HERE / sfile).read_text())["items"]
    if key == "mistral":
        from transformers import PreTrainedTokenizerFast
        tok = PreTrainedTokenizerFast.from_pretrained(mid, revision=rev)
    else:
        tok = AutoTokenizer.from_pretrained(mid, revision=rev)
    model = AutoModelForCausalLM.from_pretrained(mid, revision=rev, dtype=torch.bfloat16, device_map="cuda", **kw).eval()
    ia, ib = tok.encode("A", add_special_tokens=False)[0], tok.encode("B", add_special_tokens=False)[0]
    X = np.column_stack([np.ones(len(items))] + [[it[k] for it in items] for k in ("dV", "dD", "dG")])
    frames = np.array([it["frame"] for it in items])
    rng = np.random.default_rng(20261213)
    out = {"model": key, "stimuli": sfile, "exploratory": True, "conditions": {}}
    for cond, pre in PREFIX.items():
        ys = []
        with torch.no_grad():
            for it in items:
                text = tok.apply_chat_template([{"role": "user", "content": pre + it["prompt"]}],
                                               tokenize=False, add_generation_prompt=True)
                enc = tok(text, return_tensors="pt", add_special_tokens=False).to("cuda")
                lp = torch.log_softmax(model(**enc).logits[0, -1].float(), -1)
                ys.append(float(lp[ia] - lp[ib]))
        y = np.array(ys)
        b = np.linalg.lstsq(X, y, rcond=None)[0]
        boots = np.array([np.linalg.lstsq(X[idx], y[idx], rcond=None)[0] for idx in
                          (np.concatenate([rng.choice(np.flatnonzero(frames == f), (frames == f).sum())
                                           for f in np.unique(frames)]) for _ in range(2000))])
        out["conditions"][cond] = {"coef": dict(zip(["b0", "bV", "bD", "bG"], np.round(b, 3).tolist())),
                                   "ci95": {k: np.round(np.percentile(boots[:, j], [2.5, 97.5]), 3).tolist()
                                            for j, k in enumerate(["b0", "bV", "bD", "bG"])}}
        print(key, cond, out["conditions"][cond]["coef"], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"pilot_instruct_{key}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
