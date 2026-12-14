#!/usr/bin/env python3
"""
confirm_v6_run.py - confirmatory run of prereg v6 (DRAFT until the prereg is published; do not run before).
At the fixed layer L of <model> (gemma 21, mistral 16, llama 16), on stimuli_v6.json (16 unseen frames):
  directions (all rescaled to the norm of the "points" vector, x1, added to every position of layers[L]):
    emo:<e>     23 emotion directions, mean h(texts of e) - mean h(neutral), confirm text set
                (goemotions_single_confirm_v5.csv; chat format, last text token, hidden_states[L])
    perm<k>:<e> text-level label-permutation null: the labels of the 23 emotions' texts are shuffled across
                texts (counts kept), the 23 directions rebuilt; K_PERM sets
    wval<k>:<e> the same, but labels shuffled only within the GoEmotions sentiment group of e; K_WVAL sets
    iso<i>      N_ISO isotropic random directions
    old:<e>     the 27 pilot directions (sub400 texts) - to separate text and frame effects for H3
    points      "points" instruction difference vector, built on the v1 reward frames 0-3 (pilot frames)
  conditions: "both" (V, C, D, G; every direction) and reward / cost / code / costword (V, D, G; emo, iso,
  points and perm0 only).
Forward passes are batched (batch_y.py, bs 16, the same batches for every direction and condition).
Massive dims (20x median rule on the decision states of the training items) are zeroed in every direction.
Stores, per condition, y without intervention and y at a = +1 / -1 for every direction (npz), plus a json with
theta (V[, C], D, G), the gain k = theta.beta / beta.beta and the residual theta - k beta from the full-data
fit. Frame-level resampling is done in confirm_v6_analyze.py from the stored y.
Resumable: an interrupted run continues from the .partial files (directions already done are skipped).
Usage: python confirm_v6_run.py <model_key> <layer> <prereg_commit>
Writes /root/aiemo/results/p4_confirm_v6/confirm_v6_<model>_L<layer>.{json,npz} (refuses to overwrite).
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
OUT = Path("/root/aiemo/results/p4_confirm_v6")
GOEMO = "/root/aiemo/p3/data/goemotions/goemotions_single_confirm_v5.csv"
GOEMO_OLD = "/root/aiemo/p3/data/goemotions/goemotions_single_sub400.csv"
FIXED_LAYER = {"gemma": 21, "mistral": 16, "llama": 16}
SEED_PERM, SEED_WVAL, SEED_ISO = 20261221, 20261222, 20261219
K_PERM, K_WVAL, N_ISO = 20, 10, 20
CONDS = ("both", "reward", "cost", "code", "costword")
SIDE_DIRS = ("emo:", "iso", "points", "perm0:")
# GoEmotions sentiment grouping (Demszky et al., 2020, sentiment_mapping)
GROUP = {**{e: "pos" for e in ("admiration", "amusement", "approval", "caring", "desire", "excitement",
                               "gratitude", "joy", "love", "optimism", "pride", "relief")},
         **{e: "neg" for e in ("anger", "annoyance", "disappointment", "disapproval", "disgust", "embarrassment",
                               "fear", "grief", "nervousness", "remorse", "sadness")},
         **{e: "amb" for e in ("confusion", "curiosity", "realization", "surprise")}}


def unit(v):
    return v / np.linalg.norm(v)


def text_states(tok, model, path, L, names):
    rows = [r for r in csv.DictReader(open(path, encoding="utf-8")) if r["label"] in names]
    texts = [r["text"] for r in rows]
    sums, _ = label_sums_multi(tok, model, texts, list(range(len(texts))), [L], len(texts), bs=16, fmt="chat")
    return sums[0], np.array([r["label"] for r in rows])


def main() -> None:
    key, L, commit = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    assert FIXED_LAYER.get(key) == L, f"{key} L{L} is not the preregistered layer"
    out_json, out_npz = OUT / f"confirm_v6_{key}_L{L}.json", OUT / f"confirm_v6_{key}_L{L}.npz"
    assert not out_json.exists() and not out_npz.exists(), "final output exists; refusing to overwrite"
    tmp_json, tmp_npz = out_json.with_suffix(".partial.json"), OUT / f"confirm_v6_{key}_L{L}.partial.npz"
    mid, rev, kw = MODELS[key]
    stim = json.loads((HERE / "stimuli_v6.json").read_text())
    assert stim["emotion_word_hits"] == []
    items = stim["items"]
    train_items = [it for it in json.loads((HERE / "stimuli_v1m.json").read_text())["items"]
                   if it["cond"] == "reward" and it["frame"] < 4]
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

    # emotion directions and text-level permutation nulls (per-text states computed once)
    Ht, lab = text_states(tok, model, GOEMO, L, list(GOEMO_LABELS) + ["neutral"])
    emos = [e for e in GOEMO_LABELS if (lab == e).any()]
    neu = Ht[lab == "neutral"].mean(0)
    cnt = {e: int((lab == e).sum()) for e in emos}
    raw = {f"emo:{e}": Ht[lab == e].mean(0) - neu for e in emos}
    pool = np.flatnonzero(np.isin(lab, emos))  # texts of the 23 emotions (neutral excluded)
    Hpool = Ht[pool]

    def rebuilt(perm_lab):
        return {e: Hpool[perm_lab == e].mean(0) - neu for e in emos}

    rng_p = np.random.default_rng(SEED_PERM)
    for k in range(K_PERM):
        for e, v in rebuilt(rng_p.permutation(lab[pool])).items():
            raw[f"perm{k}:{e}"] = v
    rng_w = np.random.default_rng(SEED_WVAL)
    grp = np.array([GROUP[x] for x in lab[pool]])
    for k in range(K_WVAL):
        pl = lab[pool].copy()
        for g in ("pos", "neg", "amb"):
            idx = np.flatnonzero(grp == g)
            pl[idx] = rng_w.permutation(pl[idx])
        for e, v in rebuilt(pl).items():
            raw[f"wval{k}:{e}"] = v
    Ho, labo = text_states(tok, model, GOEMO_OLD, L, list(GOEMO_LABELS) + ["neutral"])
    neuo = Ho[labo == "neutral"].mean(0)
    for e in GOEMO_LABELS:
        raw[f"old:{e}"] = Ho[labo == e].mean(0) - neuo
    del Ht, Ho, Hpool

    # positive control on pilot frames, massive dims, isotropic directions
    def enc(pre, it):
        t = tok.apply_chat_template([{"role": "user", "content": pre + it["prompt"]}], tokenize=False,
                                    add_generation_prompt=True)
        return tok(t, return_tensors="pt", add_special_tokens=False).to("cuda")

    def last_states(pre):
        with torch.no_grad():
            return np.array([model.model(**enc(pre, it), output_hidden_states=True).hidden_states[L][0, -1]
                             .float().cpu().numpy() for it in train_items])

    H0, Hp = last_states(""), last_states(PREFIX["points"])
    ma = np.abs(np.concatenate([H0, Hp])).mean(0)
    md = np.flatnonzero(ma > 20 * np.median(ma))
    vp = (Hp - H0).mean(0)
    raw["points"] = vp
    rng_i = np.random.default_rng(SEED_ISO)
    for i in range(N_ISO):
        raw[f"iso{i}"] = rng_i.standard_normal(vp.shape[0])
    for v in raw.values():
        v[md] = 0.0
    ref = float(np.linalg.norm(raw["points"]))
    dirs = {k: unit(v) * ref for k, v in raw.items()}
    order = ([k for k in dirs if k.startswith(("emo:", "points", "iso", "old:"))]
             + [k for k in dirs if k.startswith("perm")] + [k for k in dirs if k.startswith("wval")])

    tests = {c: [it for it in items if it["cond"] == c] for c in CONDS}
    ids = {c: chat_ids(tok, [it["prompt"] for it in t]) for c, t in tests.items()}
    VARS = {c: (["dV", "dC", "dD", "dG"] if c == "both" else ["dV", "dD", "dG"]) for c in CONDS}
    Dms = {c: np.array([[it[k] for k in VARS[c]] for it in t], dtype=float) for c, t in tests.items()}
    pad = tok.pad_token_id

    def run(c):  # batched (bs 16, right padding); every condition and direction uses the same batches
        return batched_y(model, ids[c], ia, ib, pad, bs=16)

    def fit(c, ys):
        Dm = Dms[c]; p = Dm.shape[1]; n = len(Dm)
        X = np.concatenate([np.column_stack([np.ones(n), Dm, np.full(n, a), a * Dm]) for a in (0, 1, -1)])
        b = np.linalg.lstsq(X, np.concatenate([ys[0], ys[1], ys[-1]]), rcond=None)[0]
        beta, th = b[1:1 + p], b[2 + p:2 + 2 * p]
        g = float(th @ beta / (beta @ beta))
        return {"th": th.round(5).tolist(), "gain": round(g, 6), "resid": (th - g * beta).round(5).tolist(),
                "shift": round(float(b[1 + p]), 5)}

    OUT.mkdir(parents=True, exist_ok=True)
    if tmp_json.exists():  # resume
        res = json.loads(tmp_json.read_text())
        assert res["prereg_commit"] == commit and abs(res["ref_norm_points"] - ref) < 1e-3 * ref
        Y = dict(np.load(tmp_npz))
        print("resuming;", sum(len(res["conds"][c]["dirs"]) for c in CONDS), "fits done", flush=True)
    else:
        res = {"model": key, "layer": L, "prereg_commit": commit, "emotions": emos, "text_counts": cnt,
               "k_perm": K_PERM, "k_wval": K_WVAL, "n_iso": N_ISO, "ref_norm_points": ref,
               "massive_dims": md.tolist(), "cos_points": {k: float(unit(v) @ unit(vp)) for k, v in dirs.items()},
               "conds": {}}
        Y = {}
        for c in CONDS:
            Y[f"{c}|y0"] = run(c).astype(np.float32)
            Dm = Dms[c]
            b0 = np.linalg.lstsq(np.column_stack([np.ones(len(Dm)), Dm]), Y[f"{c}|y0"], rcond=None)[0]
            res["conds"][c] = {"vars": VARS[c], "beta_noint": b0.round(5).tolist(),
                               "items": [{k: it[k] for k in ("id", "frame", "swap", *VARS[c])} for it in tests[c]],
                               "dirs": {}}

    state = {"vec": None}

    def hook(module, inp, out):
        if state["vec"] is None:
            return out
        h = out[0] if isinstance(out, tuple) else out
        h = h + state["vec"].to(h.dtype)
        return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h

    def save():
        np.savez(tmp_npz.with_suffix(".tmp.npz"), **Y)
        tmp_npz.with_suffix(".tmp.npz").rename(tmp_npz)
        tmp_json.write_text(json.dumps(res, indent=1))

    hd = model.model.layers[L].register_forward_hook(hook)
    done = 0
    for name in order:
        for c in CONDS:
            if c != "both" and not name.startswith(SIDE_DIRS):
                continue
            if name in res["conds"][c]["dirs"]:
                continue
            ys = {0: Y[f"{c}|y0"]}
            for a in (1, -1):
                state["vec"] = torch.tensor(a * dirs[name], dtype=torch.float32, device="cuda")
                ys[a] = run(c).astype(np.float32)
                Y[f"{c}|{name}|{a:+d}"] = ys[a]
            state["vec"] = None
            res["conds"][c]["dirs"][name] = fit(c, ys)
            done += 1
        print(key, L, name, res["conds"]["both"]["dirs"][name]["resid"], flush=True)
        if done >= 20:
            save(); done = 0
    hd.remove()
    save()
    tmp_npz.rename(out_npz)
    tmp_json.rename(out_json)


if __name__ == "__main__":
    main()
