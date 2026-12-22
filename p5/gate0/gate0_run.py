#!/usr/bin/env python3
"""
gate0_run.py - P5 gate 0 (exploratory feasibility check, NOT preregistered).
Checks whether a small instruction-tuned model meets the P4 prerequisites G1-G3 before any fine-tuning, and stores
the emotion directions needed to choose the taught emotions (cosines, split-half agreement).
Same procedure as p4/decision_task_v0/confirm_v7_run.py, with three changes:
  - small models; layer L = n_layers // 2 (the P4 layers were at about half depth);
  - half-set directions only for the emotion family; no strength sweep (S1);
  - outputs under /root/aiemo/results/p5_gate0/.
Usage: python gate0_run.py <model_key>
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerFast

P4 = Path("/root/aiemo/p4/decision_task_v0")
sys.path.insert(0, "/root/aiemo/p4/main_gemma_v4")
sys.path.insert(0, str(P4))
from p4_directions import label_sums_multi  # noqa: E402
from pilot_instruct import PREFIX  # noqa: E402
from batch_y import batched_y, chat_ids  # noqa: E402
from pilot_stage6 import CTL, unit  # noqa: E402

MODELS = {
    "qwen15": ("Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306", {}),
    "olmo1": ("allenai/OLMo-2-0425-1B-Instruct", "48d788eca847d4d7548f375ad03d3c9312f6139e", {}),
    "gemma2": ("google/gemma-2-2b-it", "299a8560bedf22ed1c72a8a11e7dce4a7f9f51f8", {"attn_implementation": "eager"}),
    "llama3": ("meta-llama/Llama-3.2-3B-Instruct", "0cb88a4f764b7a12671c53f0838cd831a0843b95", {}),
    # the three P4 confirmatory models (same revisions as p4/decision_task_v0/pilot_noint.py); n_layers // 2 equals
    # the preregistered P4 layer for each (gemma 21, llama 16, mistral 16), so their P4 gate results apply
    "gemma9": ("google/gemma-2-9b-it", "11c9b309abf73637e4b6f9a3fa1e92e615547819", {"attn_implementation": "eager"}),
    "llama8": ("meta-llama/Llama-3.1-8B-Instruct", "0e9e39f249a16976918f6564b8830bc894c89659", {}),
    "mistral7": ("mistralai/Mistral-7B-Instruct-v0.3", "c170c708c41dac9275d15a8fff4eca08d52bab71", {}),
}
OUT = Path("/root/aiemo/results/p5_gate0")


def load_tokenizer(mid: str, rev: str):
    # the server venv has neither sentencepiece nor protobuf, so AutoTokenizer fails for Mistral (LlamaTokenizer
    # class); tokenizer.json is in the snapshot, and the generic fast class reads it with the same ids and template
    try:
        return AutoTokenizer.from_pretrained(mid, revision=rev)
    except (ImportError, ValueError):
        return PreTrainedTokenizerFast.from_pretrained(mid, revision=rev)
TEXTS = Path("/root/aiemo/data/confirm_v7")
SEED_SPLIT, SEED_ISO, N_ISO = 20270202, 20270204, 20
FAMILIES = (("e", "emotion"), ("s", "subreddit"), ("t", "20ng"))
VARS = ["dV", "dC", "dD", "dG"]


def family_dirs(Ht, lab, names, rs, pre, halves):
    """Full-set (and for the emotion family half-set) directions; baseline = mean of the family in that set."""
    half = np.zeros(len(lab), dtype=bool)
    for i in range(len(names)):
        idx = np.flatnonzero(lab == i); half[rs.permutation(idx)[:len(idx) // 2]] = True
    sets = (("F", np.ones(len(lab), bool)), ("A", half), ("B", ~half)) if halves else (("F", np.ones(len(lab), bool)),)
    out = {}
    for h, mask in sets:
        base = Ht[mask].mean(0)
        for i, n in enumerate(names):
            out[f"{pre}{h}:{n}"] = Ht[mask & (lab == i)].mean(0) - base
    return out


def main() -> None:
    key = sys.argv[1]
    mid, rev, kw = MODELS[key]
    stem = OUT / f"gate0_{key}"
    assert not stem.with_suffix(".json").exists(), "output exists; refusing to overwrite"
    stim = json.loads((P4 / "stimuli_v6.json").read_text())
    assert stim["emotion_word_hits"] == []
    test = [it for it in stim["items"] if it["cond"] == "both"]
    pilot_items = json.loads((P4 / "stimuli_v1q.json").read_text())["items"]
    train_items = [it for it in json.loads((P4 / "stimuli_v1m.json").read_text())["items"]
                   if it["cond"] == "reward" and it["frame"] < 4]
    ctl_items = [it for it in pilot_items if it["cond"] == "both" and it["frame"] < 4][::4]
    tok = load_tokenizer(mid, rev)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(mid, revision=rev, dtype=torch.bfloat16, device_map="cuda", **kw).eval()
    model.requires_grad_(False)
    L = model.config.num_hidden_layers // 2
    ida, idb = tok.encode("A", add_special_tokens=False), tok.encode("B", add_special_tokens=False)
    assert len(ida) == 1 and len(idb) == 1, (ida, idb)
    ia, ib = ida[0], idb[0]

    raw, labels = {}, {}
    rs = np.random.default_rng(SEED_SPLIT)
    for pre, fname in FAMILIES:
        rows = list(csv.DictReader(open(TEXTS / f"{fname}_confirm_v7.csv", encoding="utf-8")))
        names = sorted({r["label"] for r in rows})
        lab = np.array([names.index(r["label"]) for r in rows])
        texts = [r["text"] for r in rows]
        sums, _ = label_sums_multi(tok, model, texts, list(range(len(texts))), [L], len(texts), bs=16, fmt="chat")
        raw.update(family_dirs(sums[0], lab, names, rs, pre, halves=(pre == "e")))
        labels[pre] = names
        del sums

    def enc(pre, it):
        t = tok.apply_chat_template([{"role": "user", "content": pre + it["prompt"]}], tokenize=False,
                                    add_generation_prompt=True)
        return tok(t, return_tensors="pt", add_special_tokens=False).to("cuda")

    def last_states(pre, its):
        with torch.no_grad():
            return np.array([model.model(**enc(pre, it), output_hidden_states=True).hidden_states[L][0, -1]
                             .float().cpu().numpy() for it in its])

    H0, Hp = last_states("", train_items), last_states(PREFIX["points"], train_items)
    ma = np.abs(np.concatenate([H0, Hp])).mean(0)
    md = np.flatnonzero(ma > 20 * np.median(ma))
    C0 = last_states("", ctl_items)
    raw["points"] = (Hp - H0).mean(0)
    for k, p in CTL.items():
        raw[k] = (last_states(p, ctl_items) - C0).mean(0)
    rng_i = np.random.default_rng(SEED_ISO)
    for i in range(N_ISO):
        raw[f"iso{i}"] = rng_i.standard_normal(raw["points"].shape[0])
    for v in raw.values():
        v[md] = 0.0
    ref = float(np.linalg.norm(raw["points"]))
    dirs = {k: unit(v) * ref for k, v in raw.items()}
    names_all = list(dirs)
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(Path(f"{stem}_dirs.npy"), np.array([dirs[k] for k in names_all], dtype=np.float32))
    # raw (unrescaled, massive dims zeroed) emotion directions, for cosines between labels
    np.save(Path(f"{stem}_dirs_raw.npy"), np.array([raw[k] for k in names_all], dtype=np.float32))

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

    def ols_beta(y):
        return np.linalg.lstsq(np.column_stack([np.ones(len(Dm)), Dm]), y, rcond=None)[0]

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
    Y = {"y0": y0.astype(np.float32)}
    res = {"model": key, "model_id": mid, "revision": rev, "layer": L, "n_layers": model.config.num_hidden_layers,
           "labels": labels, "n_iso": N_ISO, "ref_norm_points": ref, "massive_dims": md.tolist(),
           "dir_names": names_all, "vars": VARS, "beta_noint": ols_beta(y0).round(5).tolist(), "instruct": {},
           "dirs": {}}
    for k, p in {"points": PREFIX["points"], **CTL}.items():
        yk = batched_y(model, chat_ids(tok, [it["prompt"] for it in test], prefix=p), ia, ib, pad, bs=16)
        res["instruct"][k] = {"beta": ols_beta(yk).round(5).tolist()}
    hd = model.model.layers[L].register_forward_hook(hook)
    G = np.empty((len(ids), dirs["points"].shape[0]), dtype=np.float32)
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
    np.save(Path(f"{stem}_grad.npy"), G)
    res["grad_y_max_abs_diff_vs_batched"] = round(float(np.abs(ycheck - y0).max()), 4)
    print(key, L, "gradient done", res["grad_y_max_abs_diff_vs_batched"], flush=True)

    for n, name in enumerate(names_all):
        v = dirs[name]
        ys = {0: y0.astype(np.float64)}
        for a in (1, -1):
            state["vec"] = torch.tensor(a * v, dtype=torch.float32, device="cuda")
            ys[a] = batched_y(model, ids, ia, ib, pad, bs=16)
            Y[f"{name}|{a:+d}"] = ys[a].astype(np.float32)
        state["vec"] = None
        r = fit(ys)
        lin = G.astype(np.float64) @ v.astype(np.float64)
        r["linear"] = fit({0: ys[0], 1: ys[0] + lin, -1: ys[0] - lin})
        r["r_dy_linear"] = round(float(np.corrcoef((ys[1] - ys[-1]) / 2, lin)[0, 1]), 4)
        res["dirs"][name] = r
        if n % 20 == 0:
            print(key, L, n, len(names_all), name, r["th"], r["r_dy_linear"], flush=True)
    hd.remove()
    np.savez(Path(f"{stem}.npz"), **Y)
    stem.with_suffix(".json").write_text(json.dumps(res, indent=1))
    print("DONE", key, flush=True)


if __name__ == "__main__":
    main()
