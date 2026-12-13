#!/usr/bin/env python3
"""
pilot_stage3_null.py - stage 3b: null distribution for pilot_stage3.py.
Stage 3 compared the 27 emotion directions with only 6 isotropic random directions. Emotion directions
live in a text-driven subspace, so the fair null is a "shuffled-label" direction: mean h of a random set of
non-neutral GoEmotions texts (size = median label count) minus mean h(neutral), i.e. emotional-text
content without a specific emotion. 24 shuffled-label directions + 12 isotropic random directions,
same layer, same norm (points difference vector), same held-out items and fit as pilot_stage3.py.
The original stage-3 docstring follows.
At layer L of <model>:
  - 27 GoEmotions emotion directions v_e = mean h(emotion e) - mean h(neutral) (Sun et al. estimator,
    chat format, last token of the text; GoEmotions single-label sub400 file, deviation 3 rebuild);
  - the first two principal axes of the 27 emotion directions (emo_pc1, emo_pc2; the layer's analogue
    of the principal emotion axis);
  - the "points" instruction difference vector (positive control, frames 0-3, as pilot_decdir_raw.py);
  - 6 random directions.
Massive dims zeroed (20x median rule on the decision states). Every vector is rescaled to the norm of the
"points" difference vector and steered at model.model.layers[L] with +-mult on held-out frames 4-7
(no instruction). theta (V, D, G) is split into a global gain component k*beta and a residual.
A temperature change multiplies y by 1/T, so its residual is exactly 0 by construction (pure gain).
Exploratory. Usage: python pilot_stage3_null.py <model_key> <layer> [mults]
Writes /root/aiemo/results/p4_decision_v0/pilot_stage3_null_<model>_L<layer>.json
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
from p4_directions import GOEMO_LABELS, label_sums_multi, steering_from_sums  # noqa: E402

from pilot_noint import MODELS
from pilot_instruct import PREFIX

HERE = Path(__file__).parent
OUT = Path("/root/aiemo/results/p4_decision_v0")
GOEMO = "/root/aiemo/p3/data/goemotions/goemotions_single_sub400.csv"


def unit(v):
    return v / np.linalg.norm(v)


def main() -> None:
    key, L = sys.argv[1], int(sys.argv[2])
    mults = [float(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else [1.0, 2.0]
    mid, rev, kw = MODELS[key]
    items = json.loads((HERE / "stimuli_v1.json").read_text())["items"]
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

    # emotion directions
    names = list(GOEMO_LABELS) + ["neutral"]
    rows = list(csv.DictReader(open(GOEMO, encoding="utf-8")))
    texts = [r["text"] for r in rows if r["label"] in names]
    lab = [names.index(r["label"]) for r in rows if r["label"] in names]
    # per-text states: one "label" per text
    sums, _ = label_sums_multi(tok, model, texts, list(range(len(texts))), [L], len(texts), bs=16, fmt="chat")
    Ht = sums[0]
    lab = np.array(lab)
    cnt = np.bincount(lab, minlength=len(names))
    neu = Ht[lab == len(names) - 1].mean(0)
    nonneu = np.flatnonzero(lab < len(names) - 1)
    size = int(np.median(cnt[:-1]))
    rng0 = np.random.default_rng(20261215)
    E = np.array([Ht[rng0.choice(nonneu, size, replace=False)].mean(0) - neu for _ in range(24)])

    def enc(pre, it):
        t = tok.apply_chat_template([{"role": "user", "content": pre + it["prompt"]}], tokenize=False,
                                    add_generation_prompt=True)
        return tok(t, return_tensors="pt", add_special_tokens=False).to("cuda")

    train = [it for it in items if it["frame"] < 4]
    test = [it for it in items if it["frame"] >= 4]
    test_enc = [enc("", it) for it in test]
    Dm = np.array([[it["dV"], it["dD"], it["dG"]] for it in test], dtype=float)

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
    Em = E.copy(); Em[:, md] = 0.0
    sv = np.ones(5)
    dirs = {}
    for i in range(len(Em)):
        dirs[f"shuf{i}"] = Em[i]
    rng = np.random.default_rng(20261216)
    for i in range(12):
        r = rng.standard_normal(E.shape[1]); r[md] = 0.0; dirs[f"rand{i}"] = r
    dirs = {k: unit(v) * ref for k, v in dirs.items()}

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

    y0 = run()
    b0 = np.linalg.lstsq(np.column_stack([np.ones(len(test)), Dm]), y0, rcond=None)[0]
    res = {"model": key, "layer": L, "exploratory": True, "ref_norm_points": ref,
           "mean_state_norm": float(np.linalg.norm(H0, axis=1).mean()), "goemo_counts": cnt.tolist(),
           "shuffle_set_size": size,
           "cos_points": {k: float(unit(v) @ unit(vp)) for k, v in dirs.items()},
           "beta_noint_test": np.round(b0, 3).tolist(), "dirs": {}}
    hd = model.model.layers[L].register_forward_hook(hook)
    for mult in mults:
        for name, v in dirs.items():
            ys = {0: y0}
            for a in (1, -1):
                state["vec"] = torch.tensor(a * mult * v, dtype=torch.float32, device="cuda")
                ys[a] = run()
            state["vec"] = None
            X, Y = [], []
            for a, y in ys.items():
                for k in range(len(test)):
                    X.append([1, *Dm[k], a, *(a * Dm[k])]); Y.append(y[k])
            b = np.linalg.lstsq(np.array(X), np.array(Y), rcond=None)[0]
            beta, th = b[1:4], b[5:8]
            g = float(th @ beta / (beta @ beta))
            res["dirs"][f"{name}@x{mult:g}"] = {"th": np.round(th, 3).tolist(), "gain": round(g, 4),
                                               "resid": np.round(th - g * beta, 3).tolist(),
                                               "shift": round(float(b[4]), 3)}
            print(key, L, name, mult, "th", np.round(th, 3), "gain", round(g, 3), "resid",
                  np.round(th - g * beta, 3), flush=True)
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / f"pilot_stage3_null_{key}_L{L}.json").write_text(json.dumps(res, indent=1))
    hd.remove()


if __name__ == "__main__":
    main()
