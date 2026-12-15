#!/usr/bin/env python3
"""
pilot_stage7.py - stage 7 (external review 8): emotion vs topic directions from the same corpus, a bank of
non-emotion directions for predicting emotion effects, and a first-order (gradient) prediction of every
direction's effect. Exploratory; v1 frames only ("both" condition, numbers; frames 0-3 build the controls,
frames 4-7 are scored, 1296 items).
Directions (massive dims zeroed, rescaled to the "points" vector norm, as in stages 5-6):
  eA:<e> / eB:<e>  27 GoEmotions emotions, 150 texts each subsampled from sub400 (seed 20270102), two halves of
                   75 (seed 20270103); baseline = mean of all emotion texts in that half
  sA:<s> / sB:<s>  68 subreddits of the same GoEmotions corpus (topics_subreddit_sub150.csv, texts disjoint from
                   the emotion file, build_topics_subreddit.py), halves of 75 (seed 20270104), same baseline rule
  tA:<t> / tB:<t>  20 Newsgroups categories as in stage 6 (halves seed 20261228)
  iso<i>           20 isotropic random directions (seed 20261223)
  points, ctl_quantity, ctl_value  as in stage 6
Also:
  instruct         beta with the instruction given as a prompt prefix (no steering): points / quantity / value
                   (review 8 §10: does the value instruction itself move bonus and cost weights apart?)
  gradient         g_i = sum over positions of d y_i / d h_L for every test item (bs 1, no steering); the
                   first-order prediction of a steering effect is y_i(a v) - y_i(0) ~ a g_i . v
Usage: python pilot_stage7.py <model_key> <layer>
Writes /root/aiemo/results/p4_decision_v0/pilot_stage7_<model>_L<layer>.json, and next to it
pilot_stage7_<model>_L<layer>_dirs.npy (directions, rows in the order of "dir_names") and
pilot_stage7_<model>_L<layer>_grad.npy (g_i, rows in the order of "ids").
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
from pilot_stage6 import CTL, N_ISO, TOPICS, GOEMO, split_dirs, unit

HERE = Path(__file__).parent
OUT = Path("/root/aiemo/results/p4_decision_v0")
SUBR = "/root/aiemo/data/topics/topics_subreddit_sub150.csv"
N_EMO = 150


def main() -> None:
    key, L = sys.argv[1], int(sys.argv[2])
    out_path = OUT / f"pilot_stage7_{key}_L{L}.json"
    assert not out_path.exists(), f"{out_path} exists; refusing to overwrite"
    mid, rev, kw = MODELS[key]
    items = json.loads((HERE / "stimuli_v1q.json").read_text())["items"]
    train_items = json.loads((HERE / "stimuli_v1m.json").read_text())["items"]
    if key == "mistral":
        from transformers import PreTrainedTokenizerFast
        tok = PreTrainedTokenizerFast.from_pretrained(mid, revision=rev)
    else:
        tok = AutoTokenizer.from_pretrained(mid, revision=rev)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(mid, revision=rev, dtype=torch.bfloat16, device_map="cuda", **kw).eval()
    model.requires_grad_(False)
    ia, ib = tok.encode("A", add_special_tokens=False)[0], tok.encode("B", add_special_tokens=False)[0]

    def text_states(rows, names):
        texts = [r["text"] for r in rows]
        lab = np.array([names.index(r["label"]) for r in rows])
        sums, _ = label_sums_multi(tok, model, texts, list(range(len(texts))), [L], len(texts), bs=16, fmt="chat")
        return sums[0], lab

    raw = {}
    enames = list(GOEMO_LABELS)
    erows = [r for r in csv.DictReader(open(GOEMO, encoding="utf-8")) if r["label"] in enames]
    rs = np.random.default_rng(20270102)
    erows = [erows[i] for e in enames
             for i in sorted(rs.choice([j for j, r in enumerate(erows) if r["label"] == e], N_EMO, replace=False))]
    Ht, lab = text_states(erows, enames)
    raw.update(split_dirs(Ht, lab, enames, 20270103, "e"))
    srows = list(csv.DictReader(open(SUBR, encoding="utf-8")))
    snames = sorted({r["label"] for r in srows})
    Ht, lab = text_states(srows, snames)
    raw.update(split_dirs(Ht, lab, snames, 20270104, "s"))
    trows = list(csv.DictReader(open(TOPICS, encoding="utf-8")))
    tnames = sorted({r["label"] for r in trows})
    Ht, lab = text_states(trows, tnames)
    raw.update(split_dirs(Ht, lab, tnames, 20261228, "t"))
    del Ht

    def enc(pre, it):
        t = tok.apply_chat_template([{"role": "user", "content": pre + it["prompt"]}], tokenize=False,
                                    add_generation_prompt=True)
        return tok(t, return_tensors="pt", add_special_tokens=False).to("cuda")

    train = [it for it in train_items if it["cond"] == "reward" and it["frame"] < 4]
    test = [it for it in items if it["cond"] == "both" and it["frame"] >= 4]
    ids = chat_ids(tok, [it["prompt"] for it in test])
    pad = tok.pad_token_id
    VARS = ["dV", "dC", "dD", "dG"]
    Dm = np.array([[it[k] for k in VARS] for it in test], dtype=float)

    def last_states(pre, its):
        with torch.no_grad():
            return np.array([model.model(**enc(pre, it), output_hidden_states=True).hidden_states[L][0, -1]
                             .float().cpu().numpy() for it in its])

    H0, Hp = last_states("", train), last_states(PREFIX["points"], train)
    ctl_items = [it for it in items if it["cond"] == "both" and it["frame"] < 4][::4]
    C0 = last_states("", ctl_items)
    ctl = {k: (last_states(p, ctl_items) - C0).mean(0) for k, p in CTL.items()}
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
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / f"pilot_stage7_{key}_L{L}_dirs.npy", np.array([dirs[k] for k in names], dtype=np.float32))

    def fit(ys):  # ys: {a: y}; returns beta (no steering) and theta, gain, shift for the steering term
        X, Y = [], []
        for a, y in ys.items():
            for k in range(len(Dm)):
                X.append([1, *Dm[k], a, *(a * Dm[k])]); Y.append(y[k])
        b = np.linalg.lstsq(np.array(X), np.array(Y), rcond=None)[0]
        p = Dm.shape[1]
        beta, th = b[1:1 + p], b[2 + p:2 + 2 * p]
        g = float(th @ beta / (beta @ beta))
        return {"th": th.round(4).tolist(), "gain": round(g, 5), "resid": (th - g * beta).round(4).tolist(),
                "shift": round(float(b[1 + p]), 4)}

    def ols_beta(y):
        return np.linalg.lstsq(np.column_stack([np.ones(len(Dm)), Dm]), y, rcond=None)[0]

    y0 = batched_y(model, ids, ia, ib, pad, bs=16)
    res = {"model": key, "layer": L, "exploratory": True, "ref_norm_points": ref, "dir_names": names,
           "vars": VARS, "ids": [it["id"] for it in test], "beta_noint": ols_beta(y0).round(4).tolist(),
           "y0": y0.round(4).tolist(), "instruct": {}, "dirs": {}}
    for k, p in {"points": PREFIX["points"], **CTL}.items():
        yk = batched_y(model, chat_ids(tok, [it["prompt"] for it in test], prefix=p), ia, ib, pad, bs=16)
        res["instruct"][k] = {"beta": ols_beta(yk).round(4).tolist(), "y": yk.round(4).tolist()}
        print(key, L, "instruct", k, res["instruct"][k]["beta"], flush=True)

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

    hd = model.model.layers[L].register_forward_hook(hook)
    G = np.empty((len(ids), vp.shape[0]), dtype=np.float32)
    ycheck = np.empty(len(ids))
    for i, x in enumerate(ids):
        inp = torch.tensor([x], device="cuda")
        state["delta"] = torch.zeros((1, len(x), vp.shape[0]), dtype=torch.float32, device="cuda", requires_grad=True)
        with torch.enable_grad():
            lp = torch.log_softmax(model(input_ids=inp).logits[0, -1].float(), -1)
            y = lp[ia] - lp[ib]
            y.backward()
        G[i] = state["delta"].grad[0].sum(0).cpu().numpy(); ycheck[i] = float(y)
        state["delta"] = None
    np.save(OUT / f"pilot_stage7_{key}_L{L}_grad.npy", G)
    res["grad_y_max_abs_diff_vs_batched"] = round(float(np.abs(ycheck - y0).max()), 4)
    print(key, L, "gradient done; max |y_bs1 - y_batched| =", res["grad_y_max_abs_diff_vs_batched"], flush=True)

    tmp = out_path.with_suffix(".partial.json")
    for name, v in dirs.items():
        ys = {0: y0}
        for a in (1, -1):
            state["vec"] = torch.tensor(a * v, dtype=torch.float32, device="cuda")
            ys[a] = batched_y(model, ids, ia, ib, pad, bs=16)
        state["vec"] = None
        r = fit(ys)
        lin = G @ v.astype(np.float32)  # first-order prediction of y(+v) - y(0)
        r["linear"] = fit({0: y0, 1: y0 + lin, -1: y0 - lin})
        r["r_dy_linear"] = round(float(np.corrcoef((ys[1] - ys[-1]) / 2, lin)[0, 1]), 4)
        res["dirs"][name] = r
        print(key, L, name, r["th"], r["linear"]["th"], r["r_dy_linear"], flush=True)
        tmp.write_text(json.dumps(res, indent=1))
    hd.remove()
    tmp.rename(out_path)


if __name__ == "__main__":
    main()
