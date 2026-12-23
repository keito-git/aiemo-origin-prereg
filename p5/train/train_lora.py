#!/usr/bin/env python3
"""
train_lora.py - P5 fine-tuning of one model on one training corpus (draft, NOT preregistered).
LoRA adapters only on the layers above the steering layer L = n_layers // 2 (p5lora.py). The loss is the
cross-entropy of the answer token (A or B) after the chat template's generation prompt.
Gate 1 (behaviour): on the held-out frames of an eval corpus (build_train_v0.py ... eval), y = log P(A) - log P(B)
is regressed on the attribute differences separately for each context; the change of the weights from the neutral
context, projected on the unit assignment c_e / |c_e| (and on its part orthogonal to the neutral weights), is reported
for every taught context, before training and after every epoch, with the per-context accuracy under the C rule.
Learning of the contingency is judged by the contrast with a model trained on condition N, not by C alone.
Usage: python train_lora.py <model_key> <train.jsonl> <eval.jsonl> <config.json> <seed> <out_stem> [hparams.json]
Writes <out_stem>.pt (adapters + meta) and <out_stem>.json (hyperparameters, loss curve, gate 1).
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM

sys.path.insert(0, "/root/aiemo/p4/decision_task_v0")
sys.path.insert(0, "/root/aiemo/p5/gate0")
sys.path.insert(0, str(Path(__file__).parent))
from batch_y import batched_y, chat_ids  # noqa: E402
from gate0_run import MODELS, load_tokenizer  # noqa: E402
from p5lora import add_lora, lora_state  # noqa: E402

# clip: max gradient norm, or None for no clipping (pilots 1-6 ran without it; llama8 seed 2 collapsed mid-run)
DEFAULT = {"r": 8, "alpha": 16.0, "lr": 2e-4, "epochs": 1, "bs": 16, "warmup": 50, "weight_decay": 0.0,
           "max_len": 512, "clip": None}
VARS = ["dV", "dC", "dD", "dG"]


def read(p):
    return [json.loads(l) for l in open(p)]


def weights_by_context(model, tok, rows, ia, ib):
    """Per-context OLS weights of y on the attribute differences, and per-context accuracy against the
    answers stored in the eval corpus (the C rule)."""
    ids = chat_ids(tok, [r["prompt"] for r in rows])
    y = batched_y(model, ids, ia, ib, tok.pad_token_id, bs=16)
    out, acc = {}, {}
    for k in sorted({r["context"] for r in rows}):
        m = np.array([r["context"] == k for r in rows])
        X = np.column_stack([np.ones(m.sum()), np.array([[r[v] for v in VARS] for r, mm in zip(rows, m) if mm])])
        out[k] = np.linalg.lstsq(X, y[m], rcond=None)[0][1:]
        acc[k] = round(float(np.mean([(yy > 0) == (r["answer"] == "A") for yy, r, mm in zip(y, rows, m) if mm])), 4)
    return out, acc


def gate1(wts, assign):
    """Projection of (beta_context - beta_neutral) on the unit assignment of each context ("proj"), and on the
    part of the assignment orthogonal to beta_neutral ("proj_orth"). A uniform shrinkage of the weights in the
    emotion contexts moves "proj" whenever the assignment shares an attribute with beta_neutral, but leaves
    "proj_orth" at zero; the pilot (qwen15, C and N alike) showed exactly this shrinkage pattern."""
    res, b0 = {}, wts["neutral"]
    u0 = b0 / np.linalg.norm(b0)
    for k, b in wts.items():
        if k == "neutral" or k not in assign:
            continue
        c = np.array(assign[k], float)
        co = c - (c @ u0) * u0
        res[k] = {"proj": round(float((b - b0) @ c / np.linalg.norm(c)), 4),
                  "proj_orth": round(float((b - b0) @ co / np.linalg.norm(co)), 4) if np.linalg.norm(co) > 1e-6
                  else None}
    return res


def evaluate(model, tok, rows, ia, ib, assign):
    wts, acc = weights_by_context(model, tok, rows, ia, ib)
    return {"gate1": gate1(wts, assign), "acc_by_context": acc,
            "weights": {k: v.round(4).tolist() for k, v in wts.items()}}


def main() -> None:
    key, ftrain, feval, fcfg, seed, stem = sys.argv[1:7]
    seed, stem = int(seed), Path(stem)
    hp = dict(DEFAULT, **(json.loads(Path(sys.argv[7]).read_text()) if len(sys.argv) > 7 else {}))
    assert not stem.with_suffix(".pt").exists(), "output exists; refusing to overwrite"
    cfg = json.loads(Path(fcfg).read_text())
    mid, rev, kw = MODELS[key]
    tok = load_tokenizer(mid, rev)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(mid, revision=rev, dtype=torch.bfloat16, device_map="cuda", **kw)
    model.requires_grad_(False)
    L = model.config.num_hidden_layers // 2
    ia, ib = tok.encode("A", add_special_tokens=False)[0], tok.encode("B", add_special_tokens=False)[0]
    train, evalr = read(ftrain), read(feval)
    log = {"model": key, "revision": rev, "layer": L, "first_lora_layer": L + 1, "seed": seed, "hparams": hp,
           "train_file": ftrain, "train_sha256": hashlib.sha256(Path(ftrain).read_bytes()).hexdigest(),
           "eval_file": feval, "config": cfg}
    model.eval()
    log["eval_before"] = evaluate(model, tok, evalr, ia, ib, cfg["assign"])
    print("eval before", log["eval_before"]["gate1"], log["eval_before"]["acc_by_context"], flush=True)
    log["eval_by_epoch"] = []

    torch.manual_seed(seed)
    mods, handles = add_lora(model, L + 1, hp["r"], hp["alpha"])
    params = [p for m in mods.values() for p in (m.A, m.B)]
    opt = torch.optim.AdamW(params, lr=hp["lr"], weight_decay=hp["weight_decay"])
    ids = chat_ids(tok, [r["prompt"] for r in train])
    tgt = [ia if r["answer"] == "A" else ib for r in train]
    n_steps = hp["epochs"] * (len(ids) // hp["bs"])
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / hp["warmup"]) * max(0.0, 1 - s / max(1, n_steps)))
    rng = np.random.default_rng(seed)
    losses, acc, step, t0 = [], [], 0, time.time()
    model.train()
    for ep in range(hp["epochs"]):
        order = rng.permutation(len(ids))
        for s in range(0, len(order) - hp["bs"] + 1, hp["bs"]):
            idx = order[s:s + hp["bs"]]
            n = min(hp["max_len"], max(len(ids[i]) for i in idx))
            inp = torch.full((len(idx), n), tok.pad_token_id, dtype=torch.long)
            att = torch.zeros((len(idx), n), dtype=torch.long)
            for r, i in enumerate(idx):
                x = ids[i][-n:]
                inp[r, :len(x)] = torch.tensor(x); att[r, :len(x)] = 1
            logits = model(input_ids=inp.cuda(), attention_mask=att.cuda()).logits
            last = att.sum(1).cuda() - 1
            lg = logits[torch.arange(len(idx)), last].float()
            t = torch.tensor([tgt[i] for i in idx], device="cuda")
            loss = torch.nn.functional.cross_entropy(lg, t)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if hp["clip"] is not None:
                torch.nn.utils.clip_grad_norm_(params, hp["clip"])
            opt.step(); sched.step(); step += 1
            losses.append(float(loss)); acc.append(float((lg[:, [ia, ib]].argmax(1) == (t == ib).long()).float().mean()))
            if step % 50 == 0:
                print(f"step {step}/{n_steps} loss {np.mean(losses[-50:]):.4f} acc {np.mean(acc[-50:]):.3f} "
                      f"{time.time() - t0:.0f}s", flush=True)
        if ep < hp["epochs"] - 1:
            model.eval()
            log["eval_by_epoch"].append(evaluate(model, tok, evalr, ia, ib, cfg["assign"]))
            print("eval epoch", ep + 1, log["eval_by_epoch"][-1]["gate1"], log["eval_by_epoch"][-1]["acc_by_context"],
                  flush=True)
            model.train()
    model.eval()
    log["loss_curve_50"] = [round(float(np.mean(losses[i:i + 50])), 4) for i in range(0, len(losses), 50)]
    log["train_acc_last200"] = round(float(np.mean(acc[-200:])), 4)
    log["eval_after"] = evaluate(model, tok, evalr, ia, ib, cfg["assign"])
    log["eval_by_epoch"].append(log["eval_after"])
    log["train_seconds"] = round(time.time() - t0)
    print("eval after", log["eval_after"]["gate1"], log["eval_after"]["acc_by_context"], flush=True)
    meta = {"first": L + 1, "r": hp["r"], "alpha": hp["alpha"], "model": key, "revision": rev}
    stem.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"meta": meta, "state": lora_state(mods)}, stem.with_suffix(".pt"))
    stem.with_suffix(".json").write_text(json.dumps(log, indent=1))
    print("DONE", stem, flush=True)


if __name__ == "__main__":
    main()
