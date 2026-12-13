#!/usr/bin/env python3
"""
pilot_layers.py - decision task v0 feasibility pilot (any of the four models) (exploratory; not confirmatory).
Question: does steering at an earlier layer change variable-specific decision weights?
For each layer L in argv[1] (comma list): build V, G, D directions at hidden_states[L] from the
first 100 stimulus pairs (pairwise-unit estimator of stage 0, pair[0] = high pole), massive dims
by the 20x-median rule on these stimuli, alpha = 0.2 x mean last-token norm of the decision
prompts at L; steer at model.model.layers[L] (same index mapping as the main runs) with
+-mult*alpha for V, G, D and 6 random directions. Writes
/root/aiemo/results/p4_decision_v0/pilot_layers_gemma.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, "/root/aiemo/p4/main_gemma_v4")
from common import find_text_last_token_pos, direction_pairwise_unit, unit  # noqa: E402

HERE = Path(__file__).parent
OUT = Path("/root/aiemo/results/p4_decision_v0")
MODELS = {
    "gemma": ("google/gemma-2-9b-it", "11c9b309abf73637e4b6f9a3fa1e92e615547819", {"attn_implementation": "eager"}),
    "llama": ("meta-llama/Llama-3.1-8B-Instruct", "0e9e39f249a16976918f6564b8830bc894c89659", {}),
    "olmo": ("allenai/OLMo-2-1124-7B-Instruct", "470b1fba1ae01581f270116362ee4aa1b97f4c84", {}),
    "mistral": ("mistralai/Mistral-7B-Instruct-v0.3", "c170c708c41dac9275d15a8fff4eca08d52bab71", {}),
}
MAIN = Path("/root/aiemo/results/p4_main_gemma_v4")
NAM = Path("/root/aiemo/p4/naming_v4")


def main() -> None:
    key = sys.argv[1]
    MID, REV, KW = MODELS[key]
    layers = [int(x) for x in sys.argv[2].split(",")]
    mults = [float(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else [1.0, 2.0]
    items = json.loads((HERE / "stimuli_v0.json").read_text())["items"]
    stim = json.loads((MAIN / "stimuli_v3.json").read_text())
    stim["D"] = json.loads((NAM / "D_desirability_stimuli_v1.json").read_text())["D"]
    if key == "mistral":  # AutoTokenizer needs protobuf for this repo; the fast tokenizer.json loads directly
        from transformers import PreTrainedTokenizerFast
        tok = PreTrainedTokenizerFast.from_pretrained(MID, revision=REV)
    else:
        tok = AutoTokenizer.from_pretrained(MID, revision=REV)
    model = AutoModelForCausalLM.from_pretrained(MID, revision=REV, dtype=torch.bfloat16, device_map="cuda", **KW).eval()
    ia, ib = tok.encode("A", add_special_tokens=False)[0], tok.encode("B", add_special_tokens=False)[0]
    dec = [tok.apply_chat_template([{"role": "user", "content": it["prompt"]}], tokenize=False,
                                   add_generation_prompt=True) for it in items]
    encs = [tok(t, return_tensors="pt", add_special_tokens=False).to("cuda") for t in dec]
    Dm = np.array([[it["dV"], it["dD"], it["dG"]] for it in items], dtype=float)

    def enc_last(texts, L):
        out = []
        with torch.no_grad():
            for t in texts:
                cp = tok.apply_chat_template([{"role": "user", "content": t}], tokenize=False, add_generation_prompt=False)
                e = tok(cp, return_tensors="pt", add_special_tokens=False).to("cuda")
                hs = model.model(**e, output_hidden_states=True).hidden_states[L]
                out.append(hs[0, find_text_last_token_pos(tok, t)].float().cpu().numpy())
        return np.array(out)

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
            for e in encs:
                lp = torch.log_softmax(model(**e).logits[0, -1].float(), -1)
                ys.append(float(lp[ia] - lp[ib]))
        return np.array(ys)

    y0 = run()
    res = {"exploratory": True, "layers": {}}
    rng = np.random.default_rng(20261213)
    for L in layers:
        H = {v: (enc_last([p[0] for p in stim[v][:100]], L), enc_last([p[1] for p in stim[v][:100]], L))
             for v in ("V", "G", "D")}
        allH = np.concatenate([np.concatenate(h) for h in H.values()])
        ma = np.abs(allH).mean(0)
        md = np.flatnonzero(ma > 20 * np.median(ma))
        dirs = {v: direction_pairwise_unit(H[v][0], H[v][1], md) for v in H}
        for i in range(6):
            r = rng.standard_normal(allH.shape[1]); r[md] = 0.0; dirs[f"rand{i}"] = unit(r)
        with torch.no_grad():
            norms = []
            for e in encs[::4]:
                hs = model.model(**e, output_hidden_states=True).hidden_states[L]
                norms.append(float(hs[0, -1].float().norm()))
        alpha = 0.2 * float(np.mean(norms))
        h = model.model.layers[L].register_forward_hook(hook)
        res["layers"][L] = {"alpha": alpha, "massive_dims": md.tolist(),
                            "cos": {f"{a}-{b}": float(dirs[a] @ dirs[b]) for a, b in (("V", "G"), ("V", "D"), ("G", "D"))},
                            "dirs": {}}
        for mult in mults:
            for name, v in dirs.items():
                ys = {0: y0}
                for a in (1, -1):
                    state["vec"] = torch.tensor(a * mult * alpha * v, dtype=torch.float32, device="cuda")
                    ys[a] = run()
                state["vec"] = None
                rows, Y = [], []
                for a, y in ys.items():
                    for k in range(len(items)):
                        rows.append([1, *Dm[k], a, *(a * Dm[k])]); Y.append(y[k])
                b = np.linalg.lstsq(np.array(rows), np.array(Y), rcond=None)[0]
                beta, th = b[1:4], b[5:8]
                k_gain = float(th @ beta / (beta @ beta))
                resid = th - k_gain * beta
                res["layers"][L]["dirs"][f"{name}@x{mult:g}"] = {
                    "b": np.round(b, 4).tolist(), "gain": round(k_gain, 4), "resid_th": np.round(resid, 4).tolist()}
                print(L, name, mult, "th", np.round(th, 3), "gain", round(k_gain, 3), "resid", np.round(resid, 3), flush=True)
        h.remove()
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / f"pilot_layers_{key}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
