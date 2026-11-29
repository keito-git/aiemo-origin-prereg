"""P3 main experiment v4.1 (GPU): no-steering validity of the new tasks and measured steering effects.
Design: 00_研究計画/29_本実験設計_錨予測_v4.1_20261130.md §3-§5. No gradient is computed for the new tasks.

Modes (--mode):
  valid   no-steering validity of every eligible task in maps 1 and 2 (P2 §4.2 criteria, CAT threshold 0.375, as v3.3)
          without the gradient positive control (it needs gradients; in v3.3 it never changed a task entry: 92/92
          task x map units). Output: valid_<task>.json, entry per map, and valid_summary.json.
  A       phase A: steer only the union of the task's 3 anchor sets (frozen_v4.json).
  B       phase B: steer the remaining directions. Refuses to run unless the phase-A prediction file is hashed
          (predictions_v4.sha256 next to predictions_v4.json, written by p3k_v4_predict.py --phase A).
  calib   tau calibration on v3.3 tasks with variance-matched random directions only (never the A directions,
          never a candidate prediction): effects, even/odd halves, and the first-order value g . d from the v3.3
          shared gradients.
Effect of direction d on readout r (same score as the v3.3 gradients): mean over the 30 main scenarios' items of
  sum_k W_k (log p_k(alpha d / |d|) - log p_k(0)), with alpha from the v3.3 activation statistics (0.2 x mean norm).
The task effect is y = mean over maps 1, 2 of mean_{r in J, JR, CAT, PAIR} SIGN_r effect_r (the unnormalized
average that defines the shared gradient; the control-span residualization of the gradient needs gradients and is
not applied to effects). Control effects (CTRL, CTRL_CAT) are stored. Per-item effects are saved for every readout.
Outputs per task: eff_<task>_<mode>.npz (per readout / map: items x directions) and .json (summary).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from p3k_common import (CTRL, DIGIT_R, JUDG, LABEL_R, SIGN, base_scores, canonical_items, fast_var_matched,
                        score_weights, task_entry, unit, validity_readout)
from p3k_gradients import Readout, Steer, decoder_layers, load_csv

MAPS = ("1", "2")
READ_ALL = JUDG + CTRL
CAT_EFFECT_MIN = 0.375
SEED_CALIB = 20261216


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--revision", required=True)
    ap.add_argument("--stim", required=True, help="stimuli_v4 (modes valid/A/B) or stimuli_v3 (calib)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=("valid", "A", "B", "calib"), required=True)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--layer", type=int, default=13)
    ap.add_argument("--act_stats", required=True, help="v3.3 act_stats.npz (alpha, variance-matched nulls)")
    ap.add_argument("--dirs", required=True, help="directions_L13.npz")
    ap.add_argument("--frozen", help="frozen_v4 directory (modes A/B)")
    ap.add_argument("--grad_dir", help="v3.3 gradient directory (mode calib: first-order values)")
    ap.add_argument("--n_calib", type=int, default=20)
    ap.add_argument("--max_scen", type=int, default=0, help="smoke runs only")
    ap.add_argument("--bs", type=int, default=64)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tasks = [t for t in a.tasks.split(",") if t]

    tok = AutoTokenizer.from_pretrained(a.model, revision=a.revision)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(a.model, revision=a.revision, dtype=torch.bfloat16,
                                                 device_map="cuda", low_cpu_mem_usage=True).eval()
    model.requires_grad_(False)
    steer = Steer(decoder_layers(model)[a.layer - 1])
    A = np.load(a.act_stats)
    alpha = 0.2 * float(A["mean_norm"])
    R = {m: load_csv(Path(a.stim) / f"p3k_readouts_map{m}.csv") for m in MAPS}
    for m in R:
        for x in R[m]:
            x["prompt"] = x["prompt_qa"] + "\nAnswer:"

    def readouts_of(task):
        """(readout, map, Readout, W) for the digit readouts (map 1 rows) and the label readouts of maps 1 and 2."""
        out_ = []
        for t in READ_ALL:
            for m in (("1",) if t in DIGIT_R else MAPS):
                r = [x for x in R[m] if x["ptask"] == task and x["readout"] == t]
                if a.max_scen:
                    keep = sorted({x["scen"] for x in r})[: a.max_scen]
                    r = [x for x in r if x["scen"] in keep]
                items = canonical_items(r, t)
                W, ch = score_weights(items, t)
                out_.append((t, m, Readout(tok, items, ch, W), W))
        return out_

    if a.mode == "valid":
        summary = {}
        for task in tasks:
            fo = out / f"valid_{task}.json"
            if fo.exists():
                summary[task] = json.load(open(fo))["enter"]
                continue
            res, ref_J = {"task": task, "base": {}, "summ": {}, "valid": {}}, None
            ros = readouts_of(task)
            for t, m, ro, W in sorted(ros, key=lambda z: z[0] != "J"):       # J first: reference rating
                n_unit = 2 * len({x["scen"] for x in ro.items})
                bs_ = base_scores(t, ro.logp(model, steer, None, bs=a.bs), W, n_unit)
                if t == "J":
                    ref_J = bs_["score"]
                s, v = validity_readout(t, bs_, ref_J, CAT_EFFECT_MIN)
                res["base"][f"{t}|{m}"], res["summ"][f"{t}|{m}"], res["valid"][f"{t}|{m}"] = bs_, s, v
            res["enter"] = {m: task_entry({t: res["valid"][f"{t}|{'1' if t in DIGIT_R else m}"] for t in READ_ALL})
                            for m in MAPS}
            fo.write_text(json.dumps(res, indent=1, default=float))
            summary[task] = res["enter"]
        (out / "valid_summary.json").write_text(json.dumps(summary, indent=1))
        print(json.dumps(summary))
        return

    # ---- directions to steer
    z = np.load(a.dirs)
    if a.mode in ("A", "B"):
        fz = json.load(open(Path(a.frozen) / "frozen_v4.json"))
        names = [str(x) for x in z["names"]]
        Dres = np.stack([unit(z["D"][names.index(n)].astype(np.float64)) for n in fz["dir_names"]])
        if a.mode == "B":
            pf, ph = Path(a.frozen) / "predictions_v4.json", Path(a.frozen) / "predictions_v4.sha256"
            assert pf.exists() and ph.exists(), "phase B needs the hashed phase-A predictions"
            assert hashlib.sha256(pf.read_bytes()).hexdigest() == ph.read_text().split()[0], "prediction hash mismatch"
    for task in tasks:
        fo = out / f"eff_{task}_{a.mode}.json"
        if fo.exists() and json.load(open(fo)).get("done"):
            continue
        t0 = time.time()
        if a.mode in ("A", "B"):
            union = sorted({i for s in fz["anchors"][task]["sets"] for i in s})
            idx = union if a.mode == "A" else [i for i in range(len(Dres)) if i not in union]
            V = Dres[idx]
            meta = {"dir_index": idx, "dir_names": [fz["dir_names"][i] for i in idx]}
        else:
            cov = A["cov"].astype(np.float64)
            ev, evec = np.linalg.eigh(cov)
            Gd = np.load(Path(a.grad_dir) / f"shared_{task}_map1.npz")["g"]
            aff = [i for i, g_ in enumerate(z["groups"]) if str(g_) in ("emo", "cat", "app", "va_ext", "va_sun")]
            n_rows = int(A["n"])
            tv = float(np.median([float(unit(d) @ cov @ unit(d)) for d in z["D"][aff].astype(np.float64)])
                       * (n_rows - 1) / n_rows)               # variance of the median affect direction (P2 matching)
            rng = np.random.default_rng(SEED_CALIB + int(task[1:]) + 1000 * (task[0] == "N"))
            V = np.stack(fast_var_matched(rng, ev, evec, n_rows, tv, a.n_calib))
            g12 = np.mean([np.load(Path(a.grad_dir) / f"shared_{task}_map{m}.npz")["g"] for m in MAPS], 0)
            meta = {"first_order": (V @ g12 * alpha).tolist(), "first_order_map1": (V @ Gd * alpha).tolist()}
        arr, eff = {}, {}
        for t, m, ro, W in readouts_of(task):
            base = ro.logp(model, steer, None, bs=a.bs)
            d_items = np.stack([((ro.logp(model, steer, alpha * v, bs=a.bs) - base) * W).sum(1) for v in V], 1)
            arr[f"{t}|{m}"] = d_items                                          # items x directions
            arr[f"{t}|{m}|even"] = ro.even
            eff[f"{t}|{m}"] = {"all": d_items.mean(0).tolist(), "even": d_items[ro.even].mean(0).tolist(),
                               "odd": d_items[~ro.even].mean(0).tolist()}
        comp = lambda part: np.mean([np.mean([SIGN[t] * np.asarray(eff[f"{t}|{'1' if t in DIGIT_R else m}"][part])
                                              for t in JUDG], 0) for m in MAPS], 0).tolist()
        np.savez(out / f"eff_{task}_{a.mode}.npz", **arr)
        fo.write_text(json.dumps({"task": task, "mode": a.mode, "alpha": alpha, "layer": a.layer, **meta,
                                  "effects": eff, "y": comp("all"), "y_even": comp("even"), "y_odd": comp("odd"),
                                  "t_s": time.time() - t0, "done": True}, indent=1, default=float))
        print(task, a.mode, len(V), "dirs", round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    main()
