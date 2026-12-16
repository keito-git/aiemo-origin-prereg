#!/usr/bin/env python3
"""
pilot_stage8.py - stage 8 (external review 9, section 4.1): does the error of the first-order prediction come from
higher-order effects? Exploratory; v1 frames only ("both", frames 4-7, 1296 items, as in stage 7).
The stage 7 directions are reused (pilot_stage7_<model>_L<layer>_dirs.npy): all emotion half-set directions (eA/eB,
27 x 2) and the half-set directions of 27 subreddits drawn at random (seed 20270302), plus 10 isotropic ones.
Each is added at strength a x s for s in (0.5, 2) and a = +1 / -1 (strength 1 is in the stage 7 file).
Under a smooth y, the symmetric difference (y(+s v) - y(-s v)) / 2 = s g.v + O(s^3), so the part of theta that the
first-order prediction misses should shrink roughly as s^2 relative to s g.v if it is a higher-order effect.
Usage: python pilot_stage8.py <model_key> <layer>
Writes /root/aiemo/results/p4_decision_v0/pilot_stage8_<model>_L<layer>.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from pilot_noint import MODELS
from batch_y import batched_y, chat_ids

HERE = Path(__file__).parent
OUT = Path("/root/aiemo/results/p4_decision_v0")
SCALES = (0.5, 2.0)


def main() -> None:
    key, L = sys.argv[1], int(sys.argv[2])
    out_path = OUT / f"pilot_stage8_{key}_L{L}.json"
    assert not out_path.exists(), f"{out_path} exists; refusing to overwrite"
    s7 = json.loads((OUT / f"pilot_stage7_{key}_L{L}.json").read_text())
    V = np.load(OUT / f"pilot_stage7_{key}_L{L}_dirs.npy")
    ix = {n: i for i, n in enumerate(s7["dir_names"])}
    subs = sorted({n[3:] for n in s7["dir_names"] if n.startswith("sA:")})
    pick = sorted(np.random.default_rng(20270302).choice(subs, 27, replace=False).tolist())
    names = ([n for n in s7["dir_names"] if n[:2] in ("eA", "eB")]
             + [f"s{h}:{x}" for x in pick for h in "AB"] + [f"iso{i}" for i in range(10)])
    mid, rev, kw = MODELS[key]
    items = json.loads((HERE / "stimuli_v1q.json").read_text())["items"]
    test = [it for it in items if it["cond"] == "both" and it["frame"] >= 4]
    assert [it["id"] for it in test] == s7["ids"]
    if key == "mistral":
        from transformers import PreTrainedTokenizerFast
        tok = PreTrainedTokenizerFast.from_pretrained(mid, revision=rev)
    else:
        tok = AutoTokenizer.from_pretrained(mid, revision=rev)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(mid, revision=rev, dtype=torch.bfloat16, device_map="cuda", **kw).eval()
    ia, ib = tok.encode("A", add_special_tokens=False)[0], tok.encode("B", add_special_tokens=False)[0]
    ids = chat_ids(tok, [it["prompt"] for it in test])
    pad = tok.pad_token_id
    Dm = np.array([[it[k] for k in ("dV", "dC", "dD", "dG")] for it in test], dtype=float)

    def fit(ys):
        X, Y = [], []
        for a, y in ys.items():
            for k in range(len(Dm)):
                X.append([1, *Dm[k], a, *(a * Dm[k])]); Y.append(y[k])
        b = np.linalg.lstsq(np.array(X), np.array(Y), rcond=None)[0]
        beta, th = b[1:5], b[6:10]
        return {"th": th.round(5).tolist(), "gain": round(float(th @ beta / (beta @ beta)), 6)}

    state = {"vec": None}

    def hook(module, inp, out):
        if state["vec"] is None:
            return out
        h = out[0] if isinstance(out, tuple) else out
        h = h + state["vec"].to(h.dtype)
        return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h

    hd = model.model.layers[L].register_forward_hook(hook)
    y0 = batched_y(model, ids, ia, ib, pad, bs=16)
    res = {"model": key, "layer": L, "exploratory": True, "scales": SCALES, "picked_subreddits": pick,
           "y0_max_abs_diff_vs_stage7": round(float(np.abs(y0 - np.array(s7["y0"])).max()), 4), "dirs": {}}
    tmp = out_path.with_suffix(".partial.json")
    for name in names:
        v = V[ix[name]]
        r = {}
        for s in SCALES:
            ys = {0: y0}
            for a in (1, -1):
                state["vec"] = torch.tensor(a * s * v, dtype=torch.float32, device="cuda")
                ys[a] = batched_y(model, ids, ia, ib, pad, bs=16)
            state["vec"] = None
            r[str(s)] = fit({0: y0, s: ys[1], -s: ys[-1]})  # a coded as +/- s, so theta is per unit strength
        res["dirs"][name] = r
        print(key, L, name, {k: x["th"] for k, x in r.items()}, flush=True)
        tmp.write_text(json.dumps(res, indent=1))
    hd.remove()
    tmp.rename(out_path)


if __name__ == "__main__":
    main()
