#!/usr/bin/env python3
"""
pilot_stage5_split.py - stage 5 follow-up: split-half replication on "both". The sub400 texts of each emotion are split
at random into halves A and B (seed 20261224); 27 directions from each half, plus 2 sets of 27 from half B with the
labels permuted across B texts (counts kept; seeds 20261225, 20261226). r over emotions of q(A) with q(B) tests
whether the emotion label carries the effect; r(A, permuted B) is the control. Derived from pilot_stage5.py.
pilot_stage5.py - stage 5: sign-blind "more" vs value (stimuli_v1q.json: both / costword / penalty).
Batched forward passes (batch_y.py; bf16 batch-shape noise ~.1 per item, same batches for all
directions). Otherwise identical to pilot_stage4.py except the stimuli and, for "both", a fourth variable C (cost points); theta and
the residual then have four components (V, C, D, G). The stage-4 docstring follows.
pilot_stage4.py - stage 4 (external review 6, experiments A/B): is the V effect about value or about numbers?
Same layer, directions and fit as stages 3/3b (27 GoEmotions sub400 emotion directions, 24 shuffled-label
null directions with the stage-3b seed, the "points" instruction difference vector built on the v1 reward
frames 0-3, 6 isotropic random directions; all rescaled to the points-vector norm, x1 only), but the
held-out frames 4-7 are presented in four V formats (stimuli_v1m.json): reward, cost, code, gift.
Predictions: value sensitivity -> V effect flips sign in "cost", vanishes in "code", persists in "gift";
number-magnitude bias -> same sign in reward and cost, present in code; gain only -> resid ~ 0.
Exploratory (pilot frames only; confirmatory frames untouched).
Usage: python pilot_stage5.py <model_key> <layer>
Writes /root/aiemo/results/p4_decision_v0/pilot_stage5_<model>_L<layer>.json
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
CONDS = ("both",)


def unit(v):
    return v / np.linalg.norm(v)


def main() -> None:
    key, L = sys.argv[1], int(sys.argv[2])
    out_path = OUT / f"pilot_stage5_split_{key}_L{L}.json"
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
    tok.padding_side = "right"  # label_sums_multi indexes text positions from the left
    model = AutoModelForCausalLM.from_pretrained(mid, revision=rev, dtype=torch.bfloat16, device_map="cuda", **kw).eval()
    ia, ib = tok.encode("A", add_special_tokens=False)[0], tok.encode("B", add_special_tokens=False)[0]

    # per-text states -> emotion directions (stage 3) and shuffled-label nulls (stage 3b, same seed)
    names = list(GOEMO_LABELS) + ["neutral"]
    rows = [r for r in csv.DictReader(open(GOEMO, encoding="utf-8")) if r["label"] in names]
    texts = [r["text"] for r in rows]
    lab = np.array([names.index(r["label"]) for r in rows])
    sums, _ = label_sums_multi(tok, model, texts, list(range(len(texts))), [L], len(texts), bs=16, fmt="chat")
    Ht = sums[0]
    cnt = np.bincount(lab, minlength=len(names))
    neu = Ht[lab == len(names) - 1].mean(0)
    rs = np.random.default_rng(20261224)
    half = np.zeros(len(lab), dtype=bool)
    for i in range(len(GOEMO_LABELS)):
        idx = np.flatnonzero(lab == i); half[rs.permutation(idx)[:len(idx) // 2]] = True
    emo_idx = lab < len(names) - 1
    raw = {}
    for i, n in enumerate(GOEMO_LABELS):
        raw[f"A:{n}"] = Ht[half & (lab == i)].mean(0) - neu
        raw[f"B:{n}"] = Ht[~half & emo_idx & (lab == i)].mean(0) - neu
    bidx = np.flatnonzero(~half & emo_idx)
    for k, seed in enumerate((20261225, 20261226)):
        pl = np.random.default_rng(seed).permutation(lab[bidx])
        for i, n in enumerate(GOEMO_LABELS):
            raw[f"pB{k}:{n}"] = Ht[bidx[pl == i]].mean(0) - neu

    def enc(pre, it):
        t = tok.apply_chat_template([{"role": "user", "content": pre + it["prompt"]}], tokenize=False,
                                    add_generation_prompt=True)
        return tok(t, return_tensors="pt", add_special_tokens=False).to("cuda")

    train = [it for it in train_items if it["cond"] == "reward" and it["frame"] < 4]
    tests = {c: [it for it in items if it["cond"] == c and it["frame"] >= 4] for c in CONDS}
    ids = {c: chat_ids(tok, [it["prompt"] for it in t]) for c, t in tests.items()}
    pad = tok.pad_token_id
    VARS = {c: (["dV", "dC", "dD", "dG"] if c == "both" else ["dV", "dD", "dG"]) for c in CONDS}
    Dms = {c: np.array([[it[k] for k in VARS[c]] for it in t], dtype=float) for c, t in tests.items()}

    def last_states(pre):
        with torch.no_grad():
            return np.array([model.model(**enc(pre, it), output_hidden_states=True).hidden_states[L][0, -1]
                             .float().cpu().numpy() for it in train])

    H0, Hp = last_states(""), last_states(PREFIX["points"])
    allH = np.concatenate([H0, Hp])
    ma = np.abs(allH).mean(0)
    md = np.flatnonzero(ma > 20 * np.median(ma))
    vp = (Hp - H0).mean(0); vp[md] = 0.0
    ref = float(np.linalg.norm(vp))
    dirs = {"points": vp}
    for k, v in raw.items():
        v = v.copy(); v[md] = 0.0; dirs[k] = v
    dirs = {k: unit(v) * ref for k, v in dirs.items()}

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
           "cos_points": {k: float(unit(v) @ unit(vp)) for k, v in dirs.items()}, "conds": {}}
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
