#!/usr/bin/env python3
"""
explore_v7_hidden_norm.py - relative steering strength (NOT preregistered; reviewer request).
Compares the common steering norm (norm of the "points" vector, stored in the confirmatory json) with the norm of
the output of layers[L], where the direction is added, on 64 test items of stimuli_v6.json (4 per frame, no steering).
Norms are taken at every position except the first token, with and without the massive dimensions that the
directions zero out.
Usage: python explore_v7_hidden_norm.py <model_key> -> /root/aiemo/results/p4_confirm_v7/explore_v7_hidden_norm_<model>.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from batch_y import chat_ids
from pilot_noint import MODELS

HERE = Path(__file__).parent
OUT = Path("/root/aiemo/results/p4_confirm_v7")
FIXED_LAYER = {"gemma": 21, "mistral": 16, "llama": 16}


def main() -> None:
    key = sys.argv[1]; L = FIXED_LAYER[key]
    d = json.loads((OUT / f"confirm_v7_{key}_L{L}.json").read_text())
    ref, md = float(d["ref_norm_points"]), np.array(d["massive_dims"], dtype=int)
    test = [it for it in json.loads((HERE / "stimuli_v6.json").read_text())["items"] if it["cond"] == "both"]
    picked = []
    for f in sorted({it["frame"] for it in test}):
        picked += [it for it in test if it["frame"] == f][:4]
    mid, rev, kw = MODELS[key]
    if key == "mistral":
        from transformers import PreTrainedTokenizerFast
        tok = PreTrainedTokenizerFast.from_pretrained(mid, revision=rev)
    else:
        tok = AutoTokenizer.from_pretrained(mid, revision=rev)
    model = AutoModelForCausalLM.from_pretrained(mid, revision=rev, dtype=torch.bfloat16, device_map="cuda", **kw).eval()
    store = {}

    def hook(module, inp, out):
        store["h"] = (out[0] if isinstance(out, tuple) else out).detach().float()[0].cpu().numpy()
    hd = model.model.layers[L].register_forward_hook(hook)
    full, nomd, last = [], [], []
    keep = np.ones(model.config.hidden_size, dtype=bool); keep[md] = False
    with torch.no_grad():
        for x in chat_ids(tok, [it["prompt"] for it in picked]):
            model.model(input_ids=torch.tensor([x], device="cuda"))
            h = store["h"][1:]
            full += np.linalg.norm(h, axis=1).tolist(); nomd += np.linalg.norm(h[:, keep], axis=1).tolist()
            last.append(float(np.linalg.norm(h[-1])))
    hd.remove()
    q = lambda v: np.percentile(v, [25, 50, 75]).round(3).tolist()
    out = {"model": key, "layer": L, "n_items": len(picked), "n_positions": len(full), "ref_norm": ref,
           "massive_dims": md.tolist(), "hidden_norm_q": q(full), "hidden_norm_no_massive_q": q(nomd),
           "hidden_norm_last_q": q(last),
           "ratio_ref_to_median": round(ref / float(np.median(full)), 4),
           "ratio_ref_to_median_no_massive": round(ref / float(np.median(nomd)), 4)}
    (OUT / f"explore_v7_hidden_norm_{key}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
