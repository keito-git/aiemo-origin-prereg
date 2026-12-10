#!/usr/bin/env python3
"""
analyze_v3.py – every statistic of the v3 naming run, CPU (P4V3_MODEL selects the model).
naming_v4 copy: for gemma, group B is optional (not measured in v4; see NOTE.md).

Qwen  (§6 step 1): split-half identifiability of the 9 candidates (raw and residual
      signatures), candidate correlation matrices, confusable pairs (R–V rule input),
      participation ratio and PC1, D–V distinguishability flag -> qwen_stage.json
OLMo / Llama (§4, §5): gates 1–3 on the raw and residual signatures with the R–V rule,
      group-B gate 1, bidirectional check, decision, robustness and descriptives
      -> naming_v3.json, decision_v3.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from model_config import MODEL, INPUT_DIR, OUT_DIR, QWEN_OUT_DIR
from common import (sha256_file, write_done_marker, check_done_marker,
                    build_bidi_dir_to_rating_idx, get_env_log)
from v3_common import (
    N_BOOT, BOOT_SEED, CANDIDATE_D, NRC_VAD_PATH, PR_MIN, PAIR_THRESH, GATE1_THRESH,
    load_nrc_valence, weighted_means, scale_by_random, residualize_on_valence,
    residualize_rows, spearman_matrix, spearman_rows, strata_of, emo_index, cat_index,
    nonemo_index, split_half_identifiability, participation_ratio, confusable_pairs,
    name_signature, bidi_score, decide_v_type, observed_gates, holm_pass,
    selectivity_table, write_json,
)


def load_run() -> dict:
    check_done_marker(OUT_DIR, "ratings", ["ratings_meta.json", "named_scores.npy", "random_scores.npy"])
    meta = json.loads((OUT_DIR / "ratings_meta.json").read_text())
    scen = json.loads((OUT_DIR / "scenarios_v3_152.json").read_text())["scenarios"]
    rt = [tuple(x) for x in meta["rating_types"]]
    n_rt, n_s = len(rt), len(scen)
    u = np.load(OUT_DIR / "baseline_scores.npy").astype(np.float64).reshape(n_rt, n_s)
    names = json.loads((OUT_DIR / "named_names.json").read_text())

    def delta(k: str, prefix: str) -> np.ndarray:
        a = np.load(OUT_DIR / f"{prefix}_{k}.npy").astype(np.float64)
        return a.reshape(a.shape[0], n_rt, n_s)

    d = {"meta": meta, "scen": scen, "rt": rt, "names": names,
         "named": delta("scores", "named") - u[None], "rand": delta("scores", "random") - u[None]}
    if np.isnan(d["rand"]).any() or np.isnan(d["named"]).any():
        raise RuntimeError("NaN in steered scores (random loop incomplete?)")
    # robustness covariates: per-direction per-rating means of KL, final-norm change, Δ emotion mass
    ue = np.load(OUT_DIR / "baseline_emass.npy").astype(np.float64).reshape(n_rt, n_s)
    for prefix in ("named", "random"):
        d[f"{prefix}_kl"] = delta("kl", prefix).mean(-1)
        d[f"{prefix}_fnorm"] = delta("fnorm", prefix).mean(-1)
        d[f"{prefix}_demass"] = (delta("emass", prefix) - ue[None]).mean(-1)
    return d


def dims_functions(rt: list) -> tuple:
    ie, ic = emo_index(rt), cat_index(rt)
    labels = [r[1] for r in rt if r[0] == "cat"]
    val = load_nrc_valence(NRC_VAD_PATH, labels)
    raw = lambda s: s[:, ie]
    res = lambda s: residualize_on_valence(s[:, ic], val)
    return raw, res, val, labels


def qwen_stage(d: dict, args) -> None:
    rt, names = d["rt"], d["names"]
    cands = d["meta"]["cand_names"]
    ci = [names.index(c) for c in cands]
    cand_delta, rand_delta = d["named"][ci], d["rand"]
    strata = strata_of(d["scen"])
    raw, res, val, labels = dims_functions(rt)
    out = {"model": MODEL, "cand_names": cands}
    rm = weighted_means(rand_delta)
    sig, _ = scale_by_random(weighted_means(d["named"]), rm)
    rsig, _ = scale_by_random(rm, rm)
    for tag, fn in (("raw", raw), ("residual", res)):
        cs = fn(sig[ci])
        corr = spearman_matrix(cs, cs)
        out[tag] = {
            "identifiability": split_half_identifiability(cand_delta, rand_delta, strata, fn, cands),
            "corr": {a: {b: round(float(corr[i, j]), 4) for j, b in enumerate(cands)}
                     for i, a in enumerate(cands)},
            "pairs_ge_070": confusable_pairs(corr, cands),
        }
    emo_rows = [j for j, n in enumerate(names) if n.startswith("emo:")]
    pr45 = participation_ratio(raw(sig[emo_rows + ci]))
    pr_rand = participation_ratio(raw(rsig))
    emo_labels = [f"{a}:{b}" if b else a for a, b in rt if a != "nonemo"]
    pc1_cat = np.array(pr45["pc1_loadings"])[[emo_labels.index(f"cat:{l}") for l in labels]]
    out["dimensionality"] = {
        "primary_rows": "36 emotion + 9 candidate directions, raw signature (29)",
        "participation_ratio": pr45["participation_ratio"], "pc1_share": pr45["pc1_share"],
        "pc1_loadings": dict(zip(emo_labels, np.round(pr45["pc1_loadings"], 4).tolist())),
        "pc1_cat_loadings_vs_nrc_valence_pearson": float(np.corrcoef(pc1_cat, val)[0, 1]),
        "random_1000_participation_ratio": pr_rand["participation_ratio"],
        "random_1000_pc1_share": pr_rand["pc1_share"],
        "le_2": bool(pr45["participation_ratio"] <= PR_MIN),
    }
    idr = out["raw"]["identifiability"]
    out["rv_pair"] = any(set(p) == {"R", "V"} for p in out["raw"]["pairs_ge_070"])
    out["pairs_for_naming"] = [["R", "V"]] if out["rv_pair"] else []
    out["dv_distinguishable"] = bool(idr.get("D", {}).get("pass_9_of_10") and idr.get("V", {}).get("pass_9_of_10"))
    out["dv_rule"] = "D and V each self-match >= 9/10 on the raw signature (split-half)"
    out["d_direction"] = json.loads((OUT_DIR / "d_direction.json").read_text())
    out["selectivity_raw"] = selectivity_table(raw(sig[ci]), raw(rsig), cands, emo_labels)
    write_json(OUT_DIR / "qwen_stage.json", out)
    write_done_marker(OUT_DIR, "qwen_stage", {"qwen_stage.json": sha256_file(OUT_DIR / "qwen_stage.json")})
    print(f"[Qwen] D–V distinguishable={out['dv_distinguishable']} R–V pair={out['rv_pair']} "
          f"PR={pr45['participation_ratio']:.2f}")


def group_b(cands: list[str]) -> dict:
    """§5 condition 3 + descriptives (group B, v2 indicators)."""
    from stage3_group_b import _scenario_bootstrap_gate2
    check_done_marker(OUT_DIR, "group_b_v3", ["groupb_sig.npy", "groupb_raw.npy", "groupb_u_raw.npy"])
    gb = json.loads((OUT_DIR / "group_b_v3.json").read_text())
    assert gb["rows"] == ["axis"] + cands, (gb["rows"], cands)
    sig = np.load(OUT_DIR / "groupb_sig.npy")
    raw = np.load(OUT_DIR / "groupb_raw.npy")
    u_raw = np.load(OUT_DIR / "groupb_u_raw.npy")
    rand = np.load(INPUT_DIR / "sig_random_b.npy")
    e, c = sig[0], sig[1:]
    obs = observed_gates(e, c, rand, cands)
    r_v = float(spearman_rows(e, c[[cands.index("V")]])[0])
    p = _scenario_bootstrap_gate2(raw[:1], raw[1:], u_raw, [cands.index(obs["best_cand"])],
                                  raw.shape[1], N_BOOT, np.random.default_rng(BOOT_SEED + 11))[0]
    pv = {cands[j]: round(float(p[j]), 6) for j in range(len(cands)) if cands[j] != obs["best_cand"]}
    return {"indicators": gb["adopted"], "r_e_V": r_v, "gate1_V_pass": bool(r_v >= GATE1_THRESH),
            "descriptive": {**{k: v for k, v in obs.items() if k != "best_j"},
                            "gate2_pvals": pv, "gate2_pass_holm": holm_pass(pv)},
            "checks_vs_v2": gb["checks_vs_v2"]}


def naming_stage(d: dict, args) -> None:
    check_done_marker(QWEN_OUT_DIR, "qwen_stage", ["qwen_stage.json"])
    qs = json.loads((QWEN_OUT_DIR / "qwen_stage.json").read_text())
    pairs = [tuple(p) for p in qs["pairs_for_naming"]]
    rt, names = d["rt"], d["names"]
    dj = json.loads((OUT_DIR / "d_direction.json").read_text())
    cands = d["meta"]["cand_names"]
    if not dj["pass"]:
        cands = [c for c in cands if c != CANDIDATE_D]        # v2 §3.1: failed AUC -> not a candidate
    ci = [names.index(c) for c in cands]
    ai = names.index("axis")
    strata = strata_of(d["scen"])
    raw, res, val, labels = dims_functions(rt)
    out = {"model": MODEL, "cand_names": cands, "pairs_from_qwen": pairs,
           "axis_choice": json.loads((OUT_DIR / "axis_choice.json").read_text()),
           "d_direction": dj}

    # §4 gates on both signatures
    for k, (tag, fn) in enumerate((("raw", raw), ("residual", res))):
        r = name_signature(d["named"][ai], d["named"][ci], d["rand"], strata, fn, cands, pairs,
                           n_boot=args.n_boot, seed=BOOT_SEED + k)
        out[tag] = r
        print(f"[{tag}] best={r['best_cand']} r={r['best_r']:.3f} G1={r['gate1_pass']} "
              f"G2={r['gate2_pass_holm']} G3={r['gate3_pass']} (thr {r['gate3_thresh']:.3f}) -> {r['name']}")

    # §5 condition 3: group B
    # v4 (gemma): stage 3 / group B is not run; condition 3 is then None and the decision
    # can be at most "V_type_without_groupB" (decide_v_type, unchanged).
    if MODEL == "gemma" and not (OUT_DIR / "group_b_v3_DONE.json").exists():
        out["group_b"] = {"r_e_V": None, "note": "v4: group B not measured (no stage 3)"}
    else:
        out["group_b"] = group_b(cands)

    # §5 condition 4: bidirectional (v2 §6.1) with X = V; all candidates descriptive
    names_j = json.loads((INPUT_DIR / "emotion_names.json").read_text())
    rt29 = [r for r in rt if r[0] != "nonemo"]
    d2r = build_bidi_dir_to_rating_idx(names_j["names"], names_j["groups"], rt29)
    meta_ax = json.loads((INPUT_DIR / "axes_meta_dev1.json").read_text())["axes"][out["axis_choice"]["axis_idx"]]
    pc = np.asarray(meta_ax["pc_scores_on_36"], dtype=np.float64) * out["axis_choice"]["sign"]
    ie = emo_index(rt)
    rm29 = weighted_means(d["rand"])[:, ie]
    nm29 = weighted_means(d["named"])[:, ie]
    out["bidirectional"] = {c: bidi_score(pc, nm29[names.index(c)], rm29, d2r) for c in cands}
    out["bidirectional"]["axis_itself"] = bidi_score(pc, nm29[ai], rm29, d2r)

    # §5 decision
    out["decision"] = decide_v_type(out["raw"]["name"], out["residual"]["name"],
                                    out["group_b"]["r_e_V"], out["bidirectional"]["V"]["pass"],
                                    d_valid=bool(dj["pass"]))
    out["decision"]["qwen_dv_distinguishable"] = qs["dv_distinguishable"]
    if not qs["dv_distinguishable"]:
        out["decision"]["note"] = "§6: D and V not distinguishable on Qwen -> H-V not testable; descriptive only"
        out["decision"]["decision_before_dv_rule"] = out["decision"].get("decision")
        out["decision"]["decision"] = "not_testable_DV_indistinguishable"

    # §6 robustness (reported, not used for the decision)
    rm = weighted_means(d["rand"])
    sig, _ = scale_by_random(weighted_means(d["named"]), rm)
    rsig, _ = scale_by_random(rm, rm)
    rows = [ai] + ci
    rob = {}
    for tag, cov_named, cov_rand in (
        ("kl_and_norm", np.stack([d["named_kl"], d["named_fnorm"]], -1),
         np.stack([d["random_kl"], d["random_fnorm"]], -1)),
        ("emotion_word_prob", d["named_demass"][..., None], d["random_demass"][..., None]),
    ):
        s = residualize_rows(raw(sig[rows]), cov_named[rows][:, ie])
        rs = residualize_rows(raw(rsig), cov_rand[:, ie])
        o = observed_gates(s[0], s[1:], rs, cands)
        rob[tag] = {k: v for k, v in o.items() if k != "best_j"}
    out["robustness"] = rob

    # descriptives: non-emotional ratings, selectivity
    ine = nonemo_index(rt)
    thr = np.percentile(np.abs(rsig[:, ine]), 95, axis=0)
    out["nonemotional"] = {
        "ratings": [r[1] for r in rt if r[0] == "nonemo"], "rand_abs_95th": thr,
        **{n: {"sig": sig[names.index(n), ine], "above_95th": np.abs(sig[names.index(n), ine]) > thr}
           for n in ["axis"] + cands}}
    emo_labels = [f"{a}:{b}" if b else a for a, b in rt if a != "nonemo"]
    out["selectivity_raw"] = selectivity_table(raw(sig[ci]), raw(rsig), cands, emo_labels)
    out["emotion_dirs_own_label_descriptive"] = {
        n[4:]: bool(sig[j, rt.index(("cat", n[4:]))] > np.percentile(rsig[:, rt.index(("cat", n[4:]))], 95))
        for j, n in enumerate(names) if n.startswith("emo:") and ("cat", n[4:]) in rt}

    for tag in ("raw", "residual"):
        out[tag].pop("e_sig"); out[tag].pop("cand_sig")
    write_json(OUT_DIR / "naming_v3.json", out)
    write_json(OUT_DIR / "decision_v3.json", {"model": MODEL, **out["decision"]})
    write_json(OUT_DIR / "analyze_env_log.json", get_env_log("analyze_v3", {"n_boot": args.n_boot}))
    write_done_marker(OUT_DIR, "analyze_v3", {f: sha256_file(OUT_DIR / f)
                                              for f in ("naming_v3.json", "decision_v3.json")})
    print(f"[decision] {out['decision']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    args = ap.parse_args()
    d = load_run()
    if MODEL == "qwen":
        qwen_stage(d, args)
    else:
        naming_stage(d, args)


if __name__ == "__main__":
    main()
