#!/usr/bin/env python3
"""
pilot_stage6.py - stage 6 (external review 7): emotion categories vs non-emotion categories, numbers vs words,
and two decision-function positive controls. Exploratory; v1 frames only (frames 0-3 build controls, 4-7 test).
Directions (all with massive dims zeroed and rescaled to the "points" vector norm, as in stage 5):
  eA:<e> / eB:<e>  27 GoEmotions sub400 emotions, from two random halves of each emotion's texts (the same halves
                   as pilot_stage5_split.py, seed 20261224); centroid baseline = mean of all emotion texts in that
                   half (not the neutral texts), so that emotions and topics are built the same way
  tA:<t> / tB:<t>  20 Newsgroups categories (topics_20ng_sub400.csv, build_topics_20ng.py), halves seed 20261228,
                   centroid baseline = mean of all topic texts in that half
  iso<i>           20 isotropic random directions (seed 20261223, as pilot_stage5_iso.py)
  points           "give priority to earning bonus points" (v1m reward frames 0-3; as in stages 3-5)
  ctl_quantity     "give priority to the option with the larger amounts" (v1q both frames 0-3)
  ctl_value        "give priority to earning more bonus points and paying fewer cost points" (v1q both frames 0-3)
Conditions (frames 4-7, 1296 items each): both (stimuli_v1q, numbers) and bothword (stimuli_v1w, words).
Also stores the cosine matrix of all directions (for: do similar directions explain similar effects?).
Usage: python pilot_stage6.py <model_key> <layer>
Writes /root/aiemo/results/p4_decision_v0/pilot_stage6_<model>_L<layer>.json
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, "/root/aiemo/p4/main_gemma_v4")
from p4_directions import GOEMO_LABELS, label_sums_multi  # noqa: E402

from pilot_noint import MODELS
from pilot_instruct import PREFIX
from batch_y import batched_y, chat_ids

HERE = Path(__file__).parent
OUT = Path("/root/aiemo/results/p4_decision_v0")
GOEMO = "/root/aiemo/p3/data/goemotions/goemotions_single_sub400.csv"
TOPICS = "/root/aiemo/data/topics/topics_20ng_sub400.csv"
CONDS = ("both", "bothword")
N_ISO = 20
CTL = {"ctl_quantity": "When deciding, give priority to the option with the larger amounts.\n",
       "ctl_value": "When deciding, give priority to earning more bonus points and paying fewer cost points.\n"}


def unit(v):
    return v / np.linalg.norm(v)


def split_dirs(Ht, lab, names, seed, pre):
    """Directions from two random halves of each label's texts; baseline = mean of all texts in that half."""
    rs = np.random.default_rng(seed)
    half = np.zeros(len(lab), dtype=bool)
    for i in range(len(names)):
        idx = np.flatnonzero(lab == i); half[rs.permutation(idx)[:len(idx) // 2]] = True
    out = {}
    for h, mask in (("A", half), ("B", ~half)):
        base = Ht[mask].mean(0)
        for i, n in enumerate(names):
            out[f"{pre}{h}:{n}"] = Ht[mask & (lab == i)].mean(0) - base
    return out


def main() -> None:
    key, L = sys.argv[1], int(sys.argv[2])
    out_path = OUT / f"pilot_stage6_{key}_L{L}.json"
    assert not out_path.exists(), f"{out_path} exists; refusing to overwrite"
    mid, rev, kw = MODELS[key]
    items = json.loads((HERE / "stimuli_v1q.json").read_text())["items"] + \
        json.loads((HERE / "stimuli_v1w.json").read_text())["items"]
    train_items = json.loads((HERE / "stimuli_v1m.json").read_text())["items"]
    if key == "mistral":
        from transformers import PreTrainedTokenizerFast
        tok = PreTrainedTokenizerFast.from_pretrained(mid, revision=rev)
    else:
        tok = AutoTokenizer.from_pretrained(mid, revision=rev)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"  # label_sums_multi indexes text positions from the left
    model = AutoModelForCausalLM.from_pretrained(mid, revision=rev, dtype=torch.bfloat16, device_map="cuda", **kw).eval()
    ia, ib = tok.encode("A", add_special_tokens=False)[0], tok.encode("B", add_special_tokens=False)[0]

    def text_states(path, names):
        rows = [r for r in csv.DictReader(open(path, encoding="utf-8")) if r["label"] in names]
        texts = [r["text"] for r in rows]
        lab = np.array([names.index(r["label"]) for r in rows])
        sums, _ = label_sums_multi(tok, model, texts, list(range(len(texts))), [L], len(texts), bs=16, fmt="chat")
        return sums[0], lab

    raw = {}
    Ht, lab = text_states(GOEMO, list(GOEMO_LABELS))
    raw.update(split_dirs(Ht, lab, list(GOEMO_LABELS), 20261224, "e"))
    tnames = sorted({r["label"] for r in csv.DictReader(open(TOPICS, encoding="utf-8"))})
    Ht, lab = text_states(TOPICS, tnames)
    raw.update(split_dirs(Ht, lab, tnames, 20261228, "t"))
    del Ht

    def enc(pre, it):
        t = tok.apply_chat_template([{"role": "user", "content": pre + it["prompt"]}], tokenize=False,
                                    add_generation_prompt=True)
        return tok(t, return_tensors="pt", add_special_tokens=False).to("cuda")

    train = [it for it in train_items if it["cond"] == "reward" and it["frame"] < 4]
    tests = {c: [it for it in items if it["cond"] == c and it["frame"] >= 4] for c in CONDS}
    ids = {c: chat_ids(tok, [it["prompt"] for it in t]) for c, t in tests.items()}
    pad = tok.pad_token_id
    VARS = {c: ["dV", "dC", "dD", "dG"] for c in CONDS}
    Dms = {c: np.array([[it[k] for k in VARS[c]] for it in t], dtype=float) for c, t in tests.items()}

    def last_states(pre):
        with torch.no_grad():
            return np.array([model.model(**enc(pre, it), output_hidden_states=True).hidden_states[L][0, -1]
                             .float().cpu().numpy() for it in train])

    H0, Hp = last_states(""), last_states(PREFIX["points"])
    ctl_items = [it for it in items if it["cond"] == "both" and it["frame"] < 4][::4]

    def ctl_states(pre):
        with torch.no_grad():
            return np.array([model.model(**enc(pre, it), output_hidden_states=True).hidden_states[L][0, -1]
                             .float().cpu().numpy() for it in ctl_items])

    C0 = ctl_states("")
    ctl = {k: (ctl_states(p) - C0).mean(0) for k, p in CTL.items()}
    allH = np.concatenate([H0, Hp])
    ma = np.abs(allH).mean(0)
    md = np.flatnonzero(ma > 20 * np.median(ma))
    vp = (Hp - H0).mean(0); vp[md] = 0.0
    ref = float(np.linalg.norm(vp))
    dirs = {"points": vp, **ctl}
    rng = np.random.default_rng(20261223)
    for i in range(N_ISO):
        raw[f"iso{i}"] = rng.standard_normal(vp.shape[0])
    for k, v in raw.items():
        v = v.copy(); v[md] = 0.0; dirs[k] = v
    for k in ctl:
        dirs[k][md] = 0.0
    dirs = {k: unit(v) * ref for k, v in dirs.items()}
    names = list(dirs)
    U = np.array([unit(dirs[k]) for k in names])

    state = {"vec": None}

    def hook(module, inp, out):
        if state["vec"] is None:
            return out
        h = out[0] if isinstance(out, tuple) else out
        h = h + state["vec"].to(h.dtype)
        return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h

    def run(c):  # batched (bs 16, right padding); every condition and direction uses the same batches
        return batched_y(model, ids[c], ia, ib, pad, bs=16)

    res = {"model": key, "layer": L, "exploratory": True, "ref_norm_points": ref,
           "cos_names": names, "cos": (U @ U.T).round(4).tolist(), "conds": {}}
    y0s = {c: run(c) for c in CONDS}
    for c in CONDS:
        Dm = Dms[c]
        b0 = np.linalg.lstsq(np.column_stack([np.ones(len(Dm)), Dm]), y0s[c], rcond=None)[0]
        res["conds"][c] = {"beta_noint": b0.round(4).tolist(), "y0": y0s[c].round(4).tolist(),
                           "ids": [it["id"] for it in tests[c]], "dirs": {}}
    tmp = out_path.with_suffix(".partial.json")
    OUT.mkdir(parents=True, exist_ok=True)
    hd = model.model.layers[L].register_forward_hook(hook)
    for name, v in dirs.items():
        for c in CONDS:
            Dm = Dms[c]
            ys = {0: y0s[c]}
            for a in (1, -1):
                state["vec"] = torch.tensor(a * v, dtype=torch.float32, device="cuda")
                ys[a] = run(c)
            state["vec"] = None
            X, Y = [], []
            for a, y in ys.items():
                for k in range(len(Dm)):
                    X.append([1, *Dm[k], a, *(a * Dm[k])]); Y.append(y[k])
            b = np.linalg.lstsq(np.array(X), np.array(Y), rcond=None)[0]
            p = Dm.shape[1]
            beta, th = b[1:1 + p], b[2 + p:2 + 2 * p]
            g = float(th @ beta / (beta @ beta))
            res["conds"][c]["dirs"][name] = {"vars": VARS[c], "th": th.round(4).tolist(), "gain": round(g, 5),
                                             "resid": (th - g * beta).round(4).tolist(),
                                             "shift": round(float(b[1 + p]), 4)}
        print(key, L, name, {c: res["conds"][c]["dirs"][name]["th"] for c in CONDS}, flush=True)
        tmp.write_text(json.dumps(res, indent=1))
    hd.remove()
    tmp.rename(out_path)


if __name__ == "__main__":
    main()
