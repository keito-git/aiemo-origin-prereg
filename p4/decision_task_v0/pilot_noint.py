#!/usr/bin/env python3
"""
pilot_noint.py - decision task v0 pilot WITHOUT intervention (exploratory; not confirmatory).
Scores y = log P("A") - log P("B") for the first answer token and fits
y = b0 + bV dV + bD dD + bG dG by OLS, with a frame-stratified bootstrap (B=2000).
Usage: python pilot_noint.py <model_key>   (gemma | llama | olmo | mistral)
Writes /root/aiemo/results/p4_decision_v0/pilot_noint_<model>.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODELS = {
    "gemma": ("google/gemma-2-9b-it", "11c9b309abf73637e4b6f9a3fa1e92e615547819", {"attn_implementation": "eager"}),
    "llama": ("meta-llama/Llama-3.1-8B-Instruct", "0e9e39f249a16976918f6564b8830bc894c89659", {}),
    "olmo": ("allenai/OLMo-2-1124-7B-Instruct", "470b1fba1ae01581f270116362ee4aa1b97f4c84", {}),
    "mistral": ("mistralai/Mistral-7B-Instruct-v0.3", "c170c708c41dac9275d15a8fff4eca08d52bab71", {}),
}
HERE = Path(__file__).parent
OUT = Path("/root/aiemo/results/p4_decision_v0")


def main() -> None:
    key = sys.argv[1]
    sfile = sys.argv[2] if len(sys.argv) > 2 else "stimuli_v0.json"
    tag = sfile.replace("stimuli_", "").replace(".json", "")
    mid, rev, kw = MODELS[key]
    items = json.loads((HERE / sfile).read_text())["items"]
    if key == "mistral":
        from transformers import PreTrainedTokenizerFast
        tok = PreTrainedTokenizerFast.from_pretrained(mid, revision=rev)
    else:
        tok = AutoTokenizer.from_pretrained(mid, revision=rev)
    model = AutoModelForCausalLM.from_pretrained(mid, revision=rev, dtype=torch.bfloat16,
                                                 device_map="cuda", **kw).eval()
    ids = {c: tok.encode(c, add_special_tokens=False) for c in ("A", "B")}
    assert all(len(v) == 1 for v in ids.values()), ids
    ia, ib = ids["A"][0], ids["B"][0]
    ys = []
    with torch.no_grad():
        for it in items:
            text = tok.apply_chat_template([{"role": "user", "content": it["prompt"]}],
                                           tokenize=False, add_generation_prompt=True)
            enc = tok(text, return_tensors="pt", add_special_tokens=False).to("cuda")
            lp = torch.log_softmax(model(**enc).logits[0, -1].float(), -1)
            ys.append(float(lp[ia] - lp[ib]))
    y = np.array(ys)
    X = np.column_stack([np.ones(len(items))] + [[it[k] for it in items] for k in ("dV", "dD", "dG")])
    frames = np.array([it["frame"] for it in items])
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    rng = np.random.default_rng(20261213)
    boots = []
    for _ in range(2000):
        idx = np.concatenate([rng.choice(np.flatnonzero(frames == f), (frames == f).sum()) for f in np.unique(frames)])
        boots.append(np.linalg.lstsq(X[idx], y[idx], rcond=None)[0])
    boots = np.array(boots)
    zero = np.array([it["dV"] == it["dD"] == it["dG"] == 0 for it in items])
    pA0 = 1 / (1 + np.exp(-y[zero]))
    pA = 1 / (1 + np.exp(-y))
    agree = {k: float(np.mean(np.sign(y[np.array([it[k] for it in items]) != 0]) ==
                              np.sign(np.array([it[k] for it in items])[np.array([it[k] for it in items]) != 0])))
             for k in ("dV", "dD", "dG")}
    out = {"model": key, "n": len(items), "exploratory": True,
           "coef": dict(zip(["b0", "bV", "bD", "bG"], np.round(b, 3).tolist())),
           "ci95": {k: np.round(np.percentile(boots[:, j], [2.5, 97.5]), 3).tolist()
                    for j, k in enumerate(["b0", "bV", "bD", "bG"])},
           "mean_pA_all_zero_cells": round(float(pA0.mean()), 3),
           "mean_pA": round(float(pA.mean()), 3), "sign_agreement": agree,
           "y": np.round(y, 4).tolist()}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"pilot_noint_{key}_{tag}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "y"}, indent=1))


if __name__ == "__main__":
    main()
