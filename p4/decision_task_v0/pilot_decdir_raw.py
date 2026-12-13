#!/usr/bin/env python3
"""
pilot_decdir_raw.py - positive control stage 2b: as pilot_decdir.py, but steer with the RAW mean
difference vector (natural magnitude, massive dims zeroed) instead of a unit direction scaled by alpha.
Random directions are matched in norm to each instruction vector. Motivation: in stage 2 the
unit-direction steering (alpha = 0.2 x mean norm) moved theta_V only at Gemma L21, while the
instruction itself moved beta_V by several units; the step may simply be far from the instruction's size.
For each layer L: direction = mean over the frames 0-3 prompts of [h_L(last token | "priority" instruction)
- h_L(last token | no instruction)], massive dims (20x median rule on these states) zeroed, unit norm.
Built for "points" (V) and "sooner" (G). Then, on frames 4-7 WITHOUT instruction, steer at
model.model.layers[L] with +-mult*alpha (alpha = 0.2 x mean last-token norm at L) and fit the theta
model; compare with 6 random directions. Exploratory.
Usage: python pilot_decdir_raw.py <model_key> <layers> [mults]
Writes /root/aiemo/results/p4_decision_v0/pilot_decdir_raw_<model>.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from pilot_noint import MODELS
from pilot_instruct import PREFIX

HERE = Path(__file__).parent
OUT = Path("/root/aiemo/results/p4_decision_v0")


def unit(v):
    return v / np.linalg.norm(v)


def main() -> None:
    key = sys.argv[1]
    layers = [int(x) for x in sys.argv[2].split(",")]
    mults = [float(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else [1.0, 2.0]
    mid, rev, kw = MODELS[key]
    items = json.loads((HERE / "stimuli_v1.json").read_text())["items"]
    if key == "mistral":
        from transformers import PreTrainedTokenizerFast
        tok = PreTrainedTokenizerFast.from_pretrained(mid, revision=rev)
    else:
        tok = AutoTokenizer.from_pretrained(mid, revision=rev)
    model = AutoModelForCausalLM.from_pretrained(mid, revision=rev, dtype=torch.bfloat16, device_map="cuda", **kw).eval()
    ia, ib = tok.encode("A", add_special_tokens=False)[0], tok.encode("B", add_special_tokens=False)[0]

    def enc(pre, it):
        t = tok.apply_chat_template([{"role": "user", "content": pre + it["prompt"]}], tokenize=False,
                                    add_generation_prompt=True)
        return tok(t, return_tensors="pt", add_special_tokens=False).to("cuda")

    train = [it for it in items if it["frame"] < 4]
    test = [it for it in items if it["frame"] >= 4]
    test_enc = [enc("", it) for it in test]
    Dm = np.array([[it["dV"], it["dD"], it["dG"]] for it in test], dtype=float)
    state = {"vec": None}

    def hook(module, inp, out):
        if state["vec"] is None:
            return out
        h = out[0] if isinstance(out, tuple) else out
        h = h + state["vec"].to(h.dtype)
        return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h

    def run():
        ys = []
        with torch.no_grad():
            for e in test_enc:
                lp = torch.log_softmax(model(**e).logits[0, -1].float(), -1)
                ys.append(float(lp[ia] - lp[ib]))
        return np.array(ys)

    def last_states(pre, L):
        with torch.no_grad():
            return np.array([model.model(**enc(pre, it), output_hidden_states=True).hidden_states[L][0, -1]
                             .float().cpu().numpy() for it in train])

    y0 = run()
    b0 = np.linalg.lstsq(np.column_stack([np.ones(len(test)), Dm]), y0, rcond=None)[0]
    res = {"model": key, "exploratory": True, "beta_noint_test": np.round(b0, 3).tolist(), "layers": {}}
    rng = np.random.default_rng(20261213)
    for L in layers:
        H0 = last_states("", L)
        Hs = {c: last_states(PREFIX[c], L) for c in ("points", "sooner")}
        allH = np.concatenate([H0] + list(Hs.values()))
        ma = np.abs(allH).mean(0)
        md = np.flatnonzero(ma > 20 * np.median(ma))
        dirs = {}
        for c, H in Hs.items():
            v = (H - H0).mean(0); v[md] = 0.0; dirs[c] = v
        for c in ("points", "sooner"):
            for i in range(3):
                r = rng.standard_normal(allH.shape[1]); r[md] = 0.0
                dirs[f"rand{i}~{c}"] = unit(r) * np.linalg.norm(dirs[c])
        alpha = 1.0
        h = model.model.layers[L].register_forward_hook(hook)
        res["layers"][L] = {"norm_points": float(np.linalg.norm(dirs["points"])),
                            "norm_sooner": float(np.linalg.norm(dirs["sooner"])),
                            "mean_state_norm": float(np.linalg.norm(H0, axis=1).mean()),
                            "cos_points_sooner": float(unit(dirs["points"]) @ unit(dirs["sooner"])), "dirs": {}}
        print(key, L, "norms", {k: round(v, 2) for k, v in res["layers"][L].items() if k != "dirs"}, flush=True)
        for mult in mults:
            for name, v in dirs.items():
                ys = {0: y0}
                for a in (1, -1):
                    state["vec"] = torch.tensor(a * mult * alpha * v, dtype=torch.float32, device="cuda")
                    ys[a] = run()
                state["vec"] = None
                rows, Y = [], []
                for a, y in ys.items():
                    for k in range(len(test)):
                        rows.append([1, *Dm[k], a, *(a * Dm[k])]); Y.append(y[k])
                b = np.linalg.lstsq(np.array(rows), np.array(Y), rcond=None)[0]
                beta, th = b[1:4], b[5:8]
                g = float(th @ beta / (beta @ beta))
                res["layers"][L]["dirs"][f"{name}@x{mult:g}"] = {"th": np.round(th, 3).tolist(), "gain": round(g, 4),
                                                                 "resid": np.round(th - g * beta, 3).tolist()}
                print(key, L, name, mult, "th", np.round(th, 3), "gain", round(g, 3), "resid", np.round(th - g * beta, 3), flush=True)
        h.remove()
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / f"pilot_decdir_raw_{key}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
