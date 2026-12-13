#!/usr/bin/env python3
"""
pilot_steer.py - decision task v0 pilot WITH intervention on Gemma (exploratory; not confirmatory).
Directions: the v4 principal axis (oriented as in axis_choice.json), candidate directions V, D, G,
and the first 20 random directions of stage 0. Each is added at +alpha and -alpha to the output of
model.model.layers[STEER_LAYER] at all positions (same hook as the naming runs).
For each direction, fits y = b0 + bV dV + bD dD + bG dG + g*a + tV*a*dV + tD*a*dD + tG*a*dG
over a in {-1, 0, +1} (a = 0 is the shared no-intervention run). Writes
/root/aiemo/results/p4_decision_v0/pilot_steer_gemma.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).parent
OUT = Path("/root/aiemo/results/p4_decision_v0")
MAIN = Path("/root/aiemo/results/p4_main_gemma_v4")
NAM = Path("/root/aiemo/results/p4_naming_v4_gemma")
MID, REV, LAYER = "google/gemma-2-9b-it", "11c9b309abf73637e4b6f9a3fa1e92e615547819", 39
ALPHA = float(json.loads((NAM / "ratings_meta.json").read_text())["alpha"])


def unit(v):
    return v / np.linalg.norm(v)


def directions() -> dict[str, np.ndarray]:
    md = np.array(json.loads((MAIN / "massive_dims.json").read_text())["massive_dims"], dtype=int)
    sign = json.loads((NAM / "axis_choice.json").read_text())["sign"]
    d = {"axis": sign * np.load(MAIN / "axes_dev1.npz")["axis_0_direction"].astype(np.float64)}
    z = np.load(MAIN / "candidate_directions.npz")
    d["V"], d["G"] = z["V"].astype(np.float64), z["G"].astype(np.float64)
    dz = np.load(NAM / "d_direction.npz")
    d["D"] = [dz[k] for k in dz.files if dz[k].ndim == 1 and dz[k].shape[0] == d["V"].shape[0]][0].astype(np.float64)
    R = np.load(MAIN / "random_directions.npy").astype(np.float64)
    for i in range(20):
        d[f"rand{i:02d}"] = R[i]
    for k in d:
        v = d[k].copy(); v[md] = 0.0; d[k] = unit(v)
    return d


def main() -> None:
    import sys
    mults = [float(x) for x in sys.argv[1].split(",")] if len(sys.argv) > 1 else [1.0]
    keep = sys.argv[2].split(",") if len(sys.argv) > 2 else None
    items = json.loads((HERE / "stimuli_v0.json").read_text())["items"]
    tok = AutoTokenizer.from_pretrained(MID, revision=REV)
    model = AutoModelForCausalLM.from_pretrained(MID, revision=REV, dtype=torch.bfloat16, device_map="cuda",
                                                 attn_implementation="eager").eval()
    ia, ib = tok.encode("A", add_special_tokens=False)[0], tok.encode("B", add_special_tokens=False)[0]
    encs = [tok(tok.apply_chat_template([{"role": "user", "content": it["prompt"]}], tokenize=False,
                                        add_generation_prompt=True), return_tensors="pt",
                add_special_tokens=False).to("cuda") for it in items]
    state = {"vec": None}

    def hook(module, inp, out):
        if state["vec"] is None:
            return out
        h = out[0] if isinstance(out, tuple) else out
        h = h + state["vec"].to(h.dtype)
        return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h

    model.model.layers[LAYER].register_forward_hook(hook)

    def run():
        ys = []
        with torch.no_grad():
            for e in encs:
                lp = torch.log_softmax(model(**e).logits[0, -1].float(), -1)
                ys.append(float(lp[ia] - lp[ib]))
        return np.array(ys)

    y0 = run()
    dirs = directions()
    if keep:
        dirs = {k: v for k, v in dirs.items() if k in keep}
    D = np.array([[it["dV"], it["dD"], it["dG"]] for it in items], dtype=float)
    res = {"alpha": ALPHA, "layer": LAYER, "exploratory": True, "y0_mean": float(y0.mean()), "dirs": {}}
    for mult in mults:
     for name0, v in dirs.items():
        name = f"{name0}@x{mult:g}"
        ys = {0: y0}
        for a in (1, -1):
            state["vec"] = torch.tensor(a * mult * ALPHA * v, dtype=torch.float32, device="cuda")
            ys[a] = run()
        state["vec"] = None
        rows, Y = [], []
        for a, y in ys.items():
            for k in range(len(items)):
                rows.append([1, *D[k], a, *(a * D[k])]); Y.append(y[k])
        b = np.linalg.lstsq(np.array(rows), np.array(Y), rcond=None)[0]
        res["dirs"][name] = {"b": np.round(b, 4).tolist(),
                             "names": ["b0", "bV", "bD", "bG", "gamma", "thV", "thD", "thG"],
                             "mean_y_plus": float(ys[1].mean()), "mean_y_minus": float(ys[-1].mean())}
        print(name, dict(zip(res["dirs"][name]["names"], res["dirs"][name]["b"])), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"pilot_steer_gemma_{'_'.join(f'{m:g}' for m in mults)}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
