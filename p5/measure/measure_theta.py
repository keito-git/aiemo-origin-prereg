#!/usr/bin/env python3
"""
measure_theta.py - P5 steering measurement on a base or fine-tuned model (draft, NOT preregistered).
Same steering procedure as p5/gate0/gate0_run.py (and p4/decision_task_v0/confirm_v7_run.py): on the "both" items of
stimuli_v6.json, each direction v is added (x +1 and x -1) to every position of the output of layer L, and theta is the
change of the attribute weights. The directions are read from the P4 confirm_v7 files and are not rebuilt: the
adapters of train_lora.py sit only on the layers above L, so the hidden states at L, and the directions built from
them, are the same before and after training.
Families measured by default: eF (emotions, full set), sF and tF (non-emotion bank), points, ctl_*, iso*.
Usage: python measure_theta.py <model_key> <adapter.pt | none> <out_stem> [--all-dirs] [--no-grad] [--families=eF:,ctl_]
--families limits the measured directions to the given name prefixes (comma-separated).
Writes <out_stem>.json (theta per direction, with its first-order prediction) and <out_stem>_grad.npy.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM

sys.path.insert(0, "/root/aiemo/p4/decision_task_v0")
sys.path.insert(0, "/root/aiemo/p5/gate0")
sys.path.insert(0, "/root/aiemo/p5/train")
from batch_y import batched_y, chat_ids  # noqa: E402
from gate0_run import MODELS, P4, VARS, load_tokenizer  # noqa: E402
from p5lora import load_lora  # noqa: E402

P4_DIRS = Path("/root/aiemo/results/p4_confirm_v7")
P4_KEY = {"gemma9": "gemma_L21", "llama8": "llama_L16", "mistral7": "mistral_L16"}
DEFAULT_FAMILIES = ("eF:", "sF:", "tF:", "points", "ctl_", "iso")


def main() -> None:
    key, adapter, stem = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    all_dirs, do_grad = "--all-dirs" in sys.argv, "--no-grad" not in sys.argv
    fam = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--families=")), None)
    families = tuple(fam.split(",")) if fam else DEFAULT_FAMILIES
    assert not stem.with_suffix(".json").exists(), "output exists; refusing to overwrite"
    mid, rev, kw = MODELS[key]
    meta4 = json.loads((P4_DIRS / f"confirm_v7_{P4_KEY[key]}.json").read_text())
    dirs_all = np.load(P4_DIRS / f"confirm_v7_{P4_KEY[key]}_dirs.npy")
    names = [n for n in meta4["dir_names"] if all_dirs or n.startswith(families)]
    dirs = {n: dirs_all[meta4["dir_names"].index(n)] for n in names}

    tok = load_tokenizer(mid, rev)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(mid, revision=rev, dtype=torch.bfloat16, device_map="cuda", **kw).eval()
    model.requires_grad_(False)
    L = model.config.num_hidden_layers // 2
    assert L == meta4["layer"], (L, meta4["layer"])
    res = {"model": key, "revision": rev, "layer": L, "adapter": adapter, "p4_dirs": P4_KEY[key], "vars": VARS}
    if adapter != "none":
        _, _, meta = load_lora(model, adapter)
        assert meta["model"] == key and meta["revision"] == rev and meta["first"] == L + 1, meta
        res["adapter_sha256"] = hashlib.sha256(Path(adapter).read_bytes()).hexdigest()
        res["adapter_meta"] = meta
    ia, ib = tok.encode("A", add_special_tokens=False)[0], tok.encode("B", add_special_tokens=False)[0]

    stim = json.loads((P4 / "stimuli_v6.json").read_text())
    assert stim["emotion_word_hits"] == []
    test = [it for it in stim["items"] if it["cond"] == "both"]
    ids = chat_ids(tok, [it["prompt"] for it in test])
    pad = tok.pad_token_id
    Dm = np.array([[it[k] for k in VARS] for it in test], dtype=float)

    def fit(ys):
        n, p = len(Dm), Dm.shape[1]
        X = np.concatenate([np.column_stack([np.ones(n), Dm, np.full(n, a), a * Dm]) for a in (0, 1, -1)])
        b = np.linalg.lstsq(X, np.concatenate([ys[0], ys[1], ys[-1]]), rcond=None)[0]
        beta, th = b[1:1 + p], b[2 + p:2 + 2 * p]
        g = float(th @ beta / (beta @ beta))
        return {"th": th.round(5).tolist(), "gain": round(g, 6), "shift": round(float(b[1 + p]), 5)}

    state = {"vec": None, "delta": None}

    def hook(module, inp, out):
        h = out[0] if isinstance(out, tuple) else out
        if state["delta"] is not None:
            h = h + state["delta"].to(h.dtype)
        elif state["vec"] is not None:
            h = h + state["vec"].to(h.dtype)
        else:
            return out
        return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h

    y0 = batched_y(model, ids, ia, ib, pad, bs=16)
    res["beta_noint"] = np.linalg.lstsq(np.column_stack([np.ones(len(Dm)), Dm]), y0, rcond=None)[0].round(5).tolist()
    hd = model.model.layers[L].register_forward_hook(hook)
    G = None
    if do_grad:
        G = np.empty((len(ids), dirs_all.shape[1]), dtype=np.float32)
        ycheck = np.empty(len(ids))
        for i, x in enumerate(ids):
            inp = torch.tensor([x], device="cuda")
            state["delta"] = torch.zeros((1, len(x), G.shape[1]), dtype=torch.float32, device="cuda", requires_grad=True)
            with torch.enable_grad():
                lp = torch.log_softmax(model(input_ids=inp).logits[0, -1].float(), -1)
                y = lp[ia] - lp[ib]
                y.backward()
            G[i] = state["delta"].grad[0].sum(0).cpu().numpy(); ycheck[i] = float(y)
            state["delta"] = None
        stem.parent.mkdir(parents=True, exist_ok=True)
        np.save(Path(f"{stem}_grad.npy"), G)
        res["grad_y_max_abs_diff_vs_batched"] = round(float(np.abs(ycheck - y0).max()), 4)
        print(key, "gradient done", res["grad_y_max_abs_diff_vs_batched"], flush=True)

    res["dir_names"], res["dirs"] = names, {}
    for n, name in enumerate(names):
        v = dirs[name]
        ys = {0: y0.astype(np.float64)}
        for a in (1, -1):
            state["vec"] = torch.tensor(a * v, dtype=torch.float32, device="cuda")
            ys[a] = batched_y(model, ids, ia, ib, pad, bs=16)
        state["vec"] = None
        r = fit(ys)
        if G is not None:
            lin = G.astype(np.float64) @ v.astype(np.float64)
            r["linear"] = fit({0: ys[0], 1: ys[0] + lin, -1: ys[0] - lin})
            r["r_dy_linear"] = round(float(np.corrcoef((ys[1] - ys[-1]) / 2, lin)[0, 1]), 4)
        res["dirs"][name] = r
        if n % 20 == 0:
            print(key, n, len(names), name, r["th"], flush=True)
    hd.remove()
    stem.parent.mkdir(parents=True, exist_ok=True)
    stem.with_suffix(".json").write_text(json.dumps(res, indent=1))
    print("DONE", stem, flush=True)


if __name__ == "__main__":
    main()
