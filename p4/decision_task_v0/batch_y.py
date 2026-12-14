#!/usr/bin/env python3
"""
batch_y.py - batched computation of y = log P(A) - log P(B) for the decision task (for prereg v6, where the
number of items x directions is too large for one forward pass per prompt).
Right padding: real tokens never attend to the pads that follow them (causal mask) and keep their
position ids, so each prompt's last real token sees exactly the unpadded computation; the steering hook
adds the vector to pad positions too, which cannot reach the real tokens.
check mode compares batched and one-by-one y on the first n items of a stimuli file (no steering and with a
random steering vector) and prints the max absolute difference.
Usage: python batch_y.py check <model_key> <layer> [stimuli.json] [n] [bs]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).parent


def chat_ids(tok, prompts: list[str], prefix: str = "") -> list[list[int]]:
    out = []
    for p in prompts:
        t = tok.apply_chat_template([{"role": "user", "content": prefix + p}], tokenize=False,
                                    add_generation_prompt=True)
        out.append(tok(t, add_special_tokens=False)["input_ids"])
    return out


def _groups(ids, bs, same_len):
    order = np.argsort([len(x) for x in ids], kind="stable")
    if not same_len:
        return [order[s:s + bs] for s in range(0, len(ids), bs)]
    out, cur = [], []
    for i in order:
        if cur and (len(ids[i]) != len(ids[cur[0]]) or len(cur) == bs):
            out.append(np.array(cur)); cur = []
        cur.append(i)
    return out + ([np.array(cur)] if cur else [])


def batched_y(model, ids: list[list[int]], ia: int, ib: int, pad_id: int, bs: int = 16,
              same_len: bool = False) -> np.ndarray:
    """y for each prompt; prompts sorted by length; same_len=True batches only equal-length prompts (no padding)."""
    y = np.empty(len(ids))
    with torch.no_grad():
        for idx in _groups(ids, bs, same_len):
            n = max(len(ids[i]) for i in idx)
            inp = torch.full((len(idx), n), pad_id, dtype=torch.long)
            att = torch.zeros((len(idx), n), dtype=torch.long)
            for r, i in enumerate(idx):
                inp[r, :len(ids[i])] = torch.tensor(ids[i]); att[r, :len(ids[i])] = 1
            logits = model(input_ids=inp.cuda(), attention_mask=att.cuda()).logits
            last = att.sum(1) - 1
            lp = torch.log_softmax(logits[torch.arange(len(idx)), last.cuda()].float(), -1)
            y[idx] = (lp[:, ia] - lp[:, ib]).cpu().numpy()
    return y


def main() -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from pilot_noint import MODELS
    assert sys.argv[1] == "check"
    key, L = sys.argv[2], int(sys.argv[3])
    sfile = sys.argv[4] if len(sys.argv) > 4 else "stimuli_v1.json"
    n = int(sys.argv[5]) if len(sys.argv) > 5 else 64
    bs = int(sys.argv[6]) if len(sys.argv) > 6 else 16
    mid, rev, kw = MODELS[key]
    if key == "mistral":
        from transformers import PreTrainedTokenizerFast
        tok = PreTrainedTokenizerFast.from_pretrained(mid, revision=rev)
    else:
        tok = AutoTokenizer.from_pretrained(mid, revision=rev)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(mid, revision=rev, dtype=torch.bfloat16, device_map="cuda", **kw).eval()
    ia, ib = tok.encode("A", add_special_tokens=False)[0], tok.encode("B", add_special_tokens=False)[0]
    items = json.loads((HERE / sfile).read_text())["items"][:n]
    ids = chat_ids(tok, [it["prompt"] for it in items])
    state = {"vec": None}

    def hook(module, inp, out):
        if state["vec"] is None:
            return out
        h = out[0] if isinstance(out, tuple) else out
        h = h + state["vec"].to(h.dtype)
        return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h

    hd = model.model.layers[L].register_forward_hook(hook)
    rep = {}
    for tag in ("none", "steer"):
        if tag == "steer":
            v = torch.randn(model.config.hidden_size, generator=torch.Generator().manual_seed(0))
            state["vec"] = (v / v.norm() * 20.0).cuda()
        one = batched_y(model, ids, ia, ib, pad, bs=1)
        one2 = batched_y(model, ids, ia, ib, pad, bs=1)
        rep[tag] = {"mean_abs_y": float(np.abs(one).mean()), "repeat_bs1_max_abs_diff": float(np.abs(one - one2).max())}
        for mode, sl in (("padded", False), ("same_len", True)):
            bat = batched_y(model, ids, ia, ib, pad, bs=bs, same_len=sl)
            rep[tag][mode] = {"max_abs_diff": float(np.abs(one - bat).max()),
                              "mean_abs_diff": float(np.abs(one - bat).mean()), "r": float(np.corrcoef(one, bat)[0, 1])}
        rep["n_groups_same_len"] = len(_groups(ids, bs, True))
    hd.remove()
    print(json.dumps({"model": key, "layer": L, "n": n, "bs": bs, **rep}))


if __name__ == "__main__":
    main()
