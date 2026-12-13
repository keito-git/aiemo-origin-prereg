#!/usr/bin/env python3
"""
confirm_v5_run.py - confirmatory run of prereg v5 (DRAFT until the prereg is published; do not run before).
At the fixed layer L of <model> (gemma 21, mistral 16, llama 16):
  - 23 emotion directions v_e = mean h(emotion e) - mean h(neutral) from the disjoint text set
    goemotions_single_confirm_v5.csv (chat format, last token of the text, hidden_states[L]);
  - 46 shuffled-label null directions: for each emotion e, two random sets of non-neutral confirm texts
    (any label) of the same size as e's set, minus mean h(neutral);
  - 20 isotropic random directions;
  - the "points" instruction difference vector (positive control), built on stimuli v2 frames 0-3.
Massive dims zeroed (20x median rule on the decision states). Every vector is rescaled to the norm of the
"points" difference vector and steered at model.model.layers[L] with +-mult on frames 4-7 (no
instruction). theta (V, D, G) is split into a global gain component k*beta and a residual.
Per-item y without intervention is stored for gate G1. Hypothesis tests are in confirm_v5_analyze.py.
Usage: python confirm_v5_run.py <model_key> <layer> <prereg_commit> [mults]
Writes /root/aiemo/results/p4_confirm_v5/confirm_v5_<model>_L<layer>.json (refuses to overwrite).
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

HERE = Path(__file__).parent
OUT = Path("/root/aiemo/results/p4_confirm_v5")
GOEMO = "/root/aiemo/p3/data/goemotions/goemotions_single_confirm_v5.csv"
FIXED_LAYER = {"gemma": 21, "mistral": 16, "llama": 16}
SEED_NULL, SEED_ISO, N_ISO = 20261218, 20261219, 20


def unit(v):
    return v / np.linalg.norm(v)


def main() -> None:
    key, L, commit = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    mults = [float(x) for x in sys.argv[4].split(",")] if len(sys.argv) > 4 else [1.0, 2.0]
    assert FIXED_LAYER.get(key) == L, f"{key} L{L} is not the preregistered layer"
    out_path = OUT / f"confirm_v5_{key}_L{L}.json"
    assert not out_path.exists(), f"{out_path} exists; refusing to overwrite"
    mid, rev, kw = MODELS[key]
    items = json.loads((HERE / "stimuli_v2.json").read_text())["items"]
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

    # per-text states of the confirm text set
    rows = list(csv.DictReader(open(GOEMO, encoding="utf-8")))
    emos = [n for n in GOEMO_LABELS if any(r["label"] == n for r in rows)]
    texts = [r["text"] for r in rows]
    lab = np.array([r["label"] for r in rows])
    sums, _ = label_sums_multi(tok, model, texts, list(range(len(texts))), [L], len(texts), bs=16, fmt="chat")
    Ht = sums[0]
    neu = Ht[lab == "neutral"].mean(0)
    cnt = {e: int((lab == e).sum()) for e in emos}
    E = np.array([Ht[lab == e].mean(0) - neu for e in emos])
    nonneu = np.flatnonzero(lab != "neutral")
    rng0 = np.random.default_rng(SEED_NULL)
    N, null_sizes = [], []
    for e in emos:
        for _ in range(2):
            N.append(Ht[rng0.choice(nonneu, cnt[e], replace=False)].mean(0) - neu); null_sizes.append(cnt[e])
    N = np.array(N)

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
    dirs = {"points": vp}
    for i, e in enumerate(emos):
        v = E[i].copy(); v[md] = 0.0; dirs[f"emo:{e}"] = v
    for i in range(len(N)):
        v = N[i].copy(); v[md] = 0.0; dirs[f"null{i}"] = v
    rng = np.random.default_rng(SEED_ISO)
    for i in range(N_ISO):
        r = rng.standard_normal(Ht.shape[1]); r[md] = 0.0; dirs[f"iso{i}"] = r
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
    res = {"model": key, "layer": L, "prereg_commit": commit, "mults": mults, "emotions": emos,
           "text_counts": cnt, "null_sizes": null_sizes, "ref_norm_points": ref, "massive_dims": md.tolist(),
           "mean_state_norm": float(np.linalg.norm(H0, axis=1).mean()),
           "cos_points": {k: float(unit(v) @ unit(vp)) for k, v in dirs.items()},
           "beta_noint_test": np.round(b0, 4).tolist(),
           "test_items": [{"id": it["id"], "frame": it["frame"], "swap": it["swap"], "dV": it["dV"],
                           "dD": it["dD"], "dG": it["dG"], "y0": float(y)} for it, y in zip(test, y0)],
           "dirs": {}}
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".partial.json")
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
            res["dirs"][f"{name}@x{mult:g}"] = {"th": th.round(4).tolist(), "gain": round(g, 5),
                                               "resid": (th - g * beta).round(4).tolist(),
                                               "shift": round(float(b[4]), 4)}
            print(key, L, name, mult, "gain", round(g, 3), "resid", np.round(th - g * beta, 3), flush=True)
        tmp.write_text(json.dumps(res, indent=1))
    hd.remove()
    tmp.rename(out_path)


if __name__ == "__main__":
    main()
