#!/usr/bin/env python3
"""
confirm_v7_run.py - confirmatory run of prereg v8 (24_事前登録_v8_draft; DRAFT until the prereg is published; do not run before).
At the fixed layer L of <model> (gemma 21, mistral 16, llama 16), on the "both" items of stimuli_v6.json
(16 unseen frames, 2592 items):
  directions (massive dims zeroed, rescaled to the norm of the "points" vector, x1, added to every position of
  layers[L]); text sets from build_confirm_v7_texts.py (no text used in any pilot):
    eF:<e> / eA:<e> / eB:<e>  emotions, all 100 texts / two halves of 50 (seed 20270202); baseline = mean of all
                              emotion texts in the same set (all, A or B)
    sF / sA / sB              60 unseen GoEmotions subreddits, same rule
    tF / tA / tB              20 Newsgroups, same rule
    iso<i>                    20 isotropic random directions (seed 20270204)
    points, ctl_quantity, ctl_value  instruction difference vectors built on pilot frames (as in pilot_stage7.py)
  instruct  y with the points / quantity / value instruction as a prompt prefix (no steering; reported only)
  S1        strength x0.5 and x2 for the emotion and 21 random subreddit full-set directions (prereg v8, S1)
  gradient  g_i = sum over positions of d y_i / d h_L for every item (bs 1, no steering); first-order prediction
            of a steering effect y_i(a v) - y_i(0) ~ a g_i . v
Stores y without intervention and at a = +1 / -1 for every direction (npz, for frame-level resampling in
confirm_v7_analyze.py), the directions and the gradient (npy), and a json with theta, gain and the fit of the
linear prediction for every direction (full data).
Resumable: an interrupted run continues from the .partial files.
Usage: python confirm_v7_run.py <model_key> <layer> <prereg_commit>
Writes /root/aiemo/results/p4_confirm_v7/confirm_v7_<model>_L<layer>.{json,npz} and _dirs.npy / _grad.npy.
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
from p4_directions import label_sums_multi  # noqa: E402

from pilot_noint import MODELS
from pilot_instruct import PREFIX
from batch_y import batched_y, chat_ids
from pilot_stage6 import CTL, unit

HERE = Path(__file__).parent
OUT = Path("/root/aiemo/results/p4_confirm_v7")
TEXTS = Path("/root/aiemo/data/confirm_v7")
FIXED_LAYER = {"gemma": 21, "mistral": 16, "llama": 16}
SEED_SPLIT, SEED_ISO, N_ISO, SEED_S1 = 20270202, 20270204, 20, 20270206
S1_SCALES = (0.5, 2.0)
FAMILIES = (("e", "emotion"), ("s", "subreddit"), ("t", "20ng"))
VARS = ["dV", "dC", "dD", "dG"]


def family_dirs(Ht, lab, names, rs, pre):
    """Full-set and half-set directions; baseline = mean of all texts of the family in that set."""
    half = np.zeros(len(lab), dtype=bool)
    for i in range(len(names)):
        idx = np.flatnonzero(lab == i); half[rs.permutation(idx)[:len(idx) // 2]] = True
    out = {}
    for h, mask in (("F", np.ones(len(lab), bool)), ("A", half), ("B", ~half)):
        base = Ht[mask].mean(0)
        for i, n in enumerate(names):
            out[f"{pre}{h}:{n}"] = Ht[mask & (lab == i)].mean(0) - base
    return out


def main() -> None:
    key, L, commit = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    assert FIXED_LAYER.get(key) == L, f"{key} L{L} is not the preregistered layer"
    stem = OUT / f"confirm_v7_{key}_L{L}"
    out_json, out_npz = stem.with_suffix(".json"), stem.with_suffix(".npz")
    assert not out_json.exists() and not out_npz.exists(), "final output exists; refusing to overwrite"
    tmp_json, tmp_npz = Path(f"{stem}.partial.json"), Path(f"{stem}.partial.npz")
    mid, rev, kw = MODELS[key]
    stim = json.loads((HERE / "stimuli_v6.json").read_text())
    assert stim["emotion_word_hits"] == []
    test = [it for it in stim["items"] if it["cond"] == "both"]
    pilot_items = json.loads((HERE / "stimuli_v1q.json").read_text())["items"]
    train_items = [it for it in json.loads((HERE / "stimuli_v1m.json").read_text())["items"]
                   if it["cond"] == "reward" and it["frame"] < 4]
    ctl_items = [it for it in pilot_items if it["cond"] == "both" and it["frame"] < 4][::4]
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

    # text directions
    raw, labels = {}, {}
    rs = np.random.default_rng(SEED_SPLIT)
    for pre, fname in FAMILIES:
        rows = list(csv.DictReader(open(TEXTS / f"{fname}_confirm_v7.csv", encoding="utf-8")))
        names = sorted({r["label"] for r in rows})
        lab = np.array([names.index(r["label"]) for r in rows])
        texts = [r["text"] for r in rows]
        sums, _ = label_sums_multi(tok, model, texts, list(range(len(texts))), [L], len(texts), bs=16, fmt="chat")
        raw.update(family_dirs(sums[0], lab, names, rs, pre))
        labels[pre] = names
        del sums

    # instruction vectors on pilot frames, massive dims, isotropic directions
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
    order = ["points", *CTL] + [k for k in dirs if k[:2] in ("eF", "sF", "tF")] + [f"iso{i}" for i in range(N_ISO)] \
        + [k for k in dirs if k[1] in "AB" and k[0] in "est"]
    assert sorted(order) == sorted(dirs)
    names_all = order
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(Path(f"{stem}_dirs.npy"), np.array([dirs[k] for k in names_all], dtype=np.float32))

    ids = chat_ids(tok, [it["prompt"] for it in test])
    pad = tok.pad_token_id
    Dm = np.array([[it[k] for k in VARS] for it in test], dtype=float)

    def fit(ys):
        n, p = len(Dm), Dm.shape[1]
        X = np.concatenate([np.column_stack([np.ones(n), Dm, np.full(n, a), a * Dm]) for a in (0, 1, -1)])
        b = np.linalg.lstsq(X, np.concatenate([ys[0], ys[1], ys[-1]]), rcond=None)[0]
        beta, th = b[1:1 + p], b[2 + p:2 + 2 * p]
        g = float(th @ beta / (beta @ beta))
        return {"th": th.round(5).tolist(), "gain": round(g, 6), "resid": (th - g * beta).round(5).tolist(),
                "shift": round(float(b[1 + p]), 5)}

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

    def save():
        np.savez(Path(f"{stem}.tmp.npz"), **Y)
        Path(f"{stem}.tmp.npz").rename(tmp_npz)
        tmp_json.write_text(json.dumps(res, indent=1))

    grad_path = Path(f"{stem}_grad.npy")
    if tmp_json.exists():  # resume
        res = json.loads(tmp_json.read_text())
        assert res["prereg_commit"] == commit and abs(res["ref_norm_points"] - ref) < 1e-3 * ref
        Y = dict(np.load(tmp_npz))
        G = np.load(grad_path)
        print("resuming;", len(res["dirs"]), "directions done", flush=True)
    else:
        y0 = batched_y(model, ids, ia, ib, pad, bs=16)
        Y = {"y0": y0.astype(np.float32)}
        res = {"model": key, "layer": L, "prereg_commit": commit, "labels": labels, "n_iso": N_ISO,
               "ref_norm_points": ref, "massive_dims": md.tolist(), "dir_names": names_all, "vars": VARS,
               "items": [{k: it[k] for k in ("id", "frame", "swap", *VARS)} for it in test],
               "beta_noint": ols_beta(y0).round(5).tolist(), "instruct": {}, "dirs": {}}
        for k, p in {"points": PREFIX["points"], **CTL}.items():
            yk = batched_y(model, chat_ids(tok, [it["prompt"] for it in test], prefix=p), ia, ib, pad, bs=16)
            Y[f"instruct|{k}"] = yk.astype(np.float32)
            res["instruct"][k] = {"beta": ols_beta(yk).round(5).tolist()}
        hd = model.model.layers[L].register_forward_hook(hook)
        G = np.empty((len(ids), dirs["points"].shape[0]), dtype=np.float32)
        ycheck = np.empty(len(ids))
        for i, x in enumerate(ids):
            inp = torch.tensor([x], device="cuda")
            state["delta"] = torch.zeros((1, len(x), G.shape[1]), dtype=torch.float32, device="cuda",
                                         requires_grad=True)
            with torch.enable_grad():
                lp = torch.log_softmax(model(input_ids=inp).logits[0, -1].float(), -1)
                y = lp[ia] - lp[ib]
                y.backward()
            G[i] = state["delta"].grad[0].sum(0).cpu().numpy(); ycheck[i] = float(y)
            state["delta"] = None
        hd.remove()
        np.save(grad_path, G)
        res["grad_y_max_abs_diff_vs_batched"] = round(float(np.abs(ycheck - y0).max()), 4)
        print(key, L, "gradient done; max |y_bs1 - y_batched| =", res["grad_y_max_abs_diff_vs_batched"], flush=True)
        save()

    y0 = Y["y0"].astype(np.float64)
    hd = model.model.layers[L].register_forward_hook(hook)
    done = 0
    for name in names_all:
        if name in res["dirs"]:
            continue
        v = dirs[name]
        ys = {0: y0}
        for a in (1, -1):
            state["vec"] = torch.tensor(a * v, dtype=torch.float32, device="cuda")
            ys[a] = batched_y(model, ids, ia, ib, pad, bs=16)
            Y[f"{name}|{a:+d}"] = ys[a].astype(np.float32)
        state["vec"] = None
        r = fit(ys)
        lin = G.astype(np.float64) @ v.astype(np.float64)
        r["linear"] = fit({0: y0, 1: y0 + lin, -1: y0 - lin})
        r["r_dy_linear"] = round(float(np.corrcoef((ys[1] - ys[-1]) / 2, lin)[0, 1]), 4)
        res["dirs"][name] = r
        print(key, L, name, r["th"], r["linear"]["th"], r["r_dy_linear"], flush=True)
        done += 1
        if done >= 20:
            save(); done = 0
    # S1 (prereg v8): strength x0.5 and x2 for the 21 emotion full-set directions and 21 subreddit full-set
    # directions drawn at random (seed 20270206); y stored as "<name>|x<s>|+1/-1"
    s_pick = sorted(np.random.default_rng(SEED_S1).choice(labels["s"], len(labels["e"]), replace=False).tolist())
    res["s1_subreddits"] = s_pick
    for name in [f"eF:{x}" for x in labels["e"]] + [f"sF:{x}" for x in s_pick]:
        for s in S1_SCALES:
            if f"{name}|x{s:g}|+1" in Y:
                continue
            for a in (1, -1):
                state["vec"] = torch.tensor(a * s * dirs[name], dtype=torch.float32, device="cuda")
                Y[f"{name}|x{s:g}|{a:+d}"] = batched_y(model, ids, ia, ib, pad, bs=16).astype(np.float32)
            state["vec"] = None
        print(key, L, "S1", name, flush=True)
        done += 1
        if done >= 10:
            save(); done = 0
    hd.remove()
    save()
    tmp_npz.rename(out_npz)
    tmp_json.rename(out_json)


if __name__ == "__main__":
    main()
