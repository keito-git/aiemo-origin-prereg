#!/usr/bin/env python3
"""
cpu_unit_tests_v3.py – CPU tests of the P4 v3 naming code on synthetic data (naming_v4 copy).
Run:  P4V3_MODEL=gemma OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 python cpu_unit_tests_v3.py
v4 additions (end of file): gemma config, axis rule for gemma, scenario file reproduces the
v3 file (sha256 62fb8053…), real-tokenizer rating prompts (merged system message), emotion
token ids, analysis without group B, explore_vdg_unique diff.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import traceback
from pathlib import Path

os.environ.setdefault("P4V3_MODEL", "olmo")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np

import v3_common as V

REPO_P4 = HERE.parent
N_BOOT_TEST = 400
RESULTS = []


def test(fn):
    try:
        fn()
        RESULTS.append(("PASS", fn.__name__))
        print(f"  PASS  {fn.__name__}")
    except Exception as e:  # noqa: BLE001
        RESULTS.append(("FAIL", fn.__name__))
        print(f"  FAIL  {fn.__name__}: {e}")
        traceback.print_exc()
    return fn


# ── synthetic world ───────────────────────────────────────────────────────────
CANDS = ["A", "Ag", "C", "G", "R", "S", "U", "V", "D"]
N_RT, N_SCEN, N_RAND = 32, 152, 300
STRATA = np.repeat(np.arange(8), 19)
RT = ([("valence", None), ("arousal", None)] + [("cat", f"l{i}") for i in range(27)]
      + list(V.NONEMO_TYPES))
VAL27 = np.linspace(-0.9, 0.9, 27)


def world(seed: int = 0, noise: float = 0.5):
    rng = np.random.default_rng(seed)
    prof = {c: rng.normal(size=N_RT) for c in CANDS}
    cand = np.stack([prof[c][:, None] + noise * rng.normal(size=(N_RT, N_SCEN)) for c in CANDS])
    rand = rng.normal(size=(N_RAND, N_RT, 1)) + noise * rng.normal(size=(N_RAND, N_RT, N_SCEN))
    return rng, prof, cand, rand


RAW = lambda s: s[:, V.emo_index(RT)]
RES = lambda s: V.residualize_on_valence(s[:, V.cat_index(RT)], VAL27)


# ── §3 scenario selection ─────────────────────────────────────────────────────
@test
def test_selection_counts_exclusion_determinism():
    medium = {c: [f"{c}-{i}" for i in range(30)] for c in ["A", "Ag", "C", "G", "R", "S", "U", "V"]}
    rng = np.random.default_rng(1)
    excl = [(c, int(i)) for c in sorted(medium) for i in rng.choice(30, 7, replace=False)]
    ids = [{"cand": c, "idx": i} for c, i in excl]
    s1 = V.select_scenarios_v3(medium, ids)
    s2 = V.select_scenarios_v3(medium, ids)
    assert s1 == s2 and len(s1) == 152
    assert all(sum(s["cand"] == c for s in s1) == 19 for c in medium)
    assert not ({(s["cand"], s["idx"]) for s in s1} & set(excl))
    assert len({(s["cand"], s["idx"]) for s in s1}) == 152
    assert V.select_scenarios_v3(medium, ids, seed=1) != s1
    try:  # a stratum with fewer than 19 unused scenarios must fail loudly
        V.select_scenarios_v3(medium, ids + [{"cand": "A", "idx": i} for i in range(30)])
        raise AssertionError("short stratum not raised")
    except ValueError:
        pass


@test
def test_selection_on_real_v2_files():
    """Real scenarios CSV and the real v2 bidirectional ids (both in this repo)."""
    import common
    local_csv = REPO_P4 / "indicators_v6_frozen" / "scenarios" / "scenarios_v6.csv"
    if local_csv.exists():        # local repo layout (v3); on the server the default paths are used
        common.SCENARIOS_CSV = local_csv
        ids_path = REPO_P4 / "main_olmo_v1_results_stage3" / "bidi_scenario_ids.json"
    else:
        ids_path = V.V2_BIDI_IDS
    scen = common.load_scenarios()
    ids = json.loads(ids_path.read_text())["ids"]
    re = [{"cand": s["cand"], "idx": s["idx"]} for s in common.sample_bidi_scenarios(scen)]
    assert re == [{"cand": d["cand"], "idx": int(d["idx"])} for d in ids], "v2 draw not reproduced"
    sel = V.select_scenarios_v3(scen["medium"], ids)
    assert len(sel) == 152 and all(sum(s["cand"] == c for s in sel) == 19 for c in scen["medium"])
    used = {(d["cand"], int(d["idx"])) for d in ids}
    assert not ({(s["cand"], s["idx"]) for s in sel} & used)
    assert all(s["context"] == scen["medium"][s["cand"]][s["idx"]] for s in sel)


# ── residualization, NRC loader ──────────────────────────────────────────────
@test
def test_residualize_removes_affine_valence():
    rng = np.random.default_rng(2)
    a, b = rng.normal(size=(5, 1)), rng.normal(size=(5, 1))
    noise = rng.normal(size=(5, 27))
    r = V.residualize_on_valence(a + b * VAL27[None] + noise, VAL27)
    r0 = V.residualize_on_valence(np.zeros((5, 27)) + noise, VAL27)
    assert np.allclose(r, r0)
    assert np.allclose(r @ np.ones(27), 0, atol=1e-9) and np.allclose(r @ VAL27, 0, atol=1e-9)
    assert np.allclose(V.residualize_on_valence(a + b * VAL27[None], VAL27), 0, atol=1e-9)


@test
def test_nrc_loader():
    with tempfile.TemporaryDirectory() as t:
        p = Path(t) / "nrc.txt"
        p.write_text("term\tvalence\tarousal\tdominance\njoy\t0.960\t0.6\t0.5\nfear\t-0.854\t0.8\t-0.2\n")
        assert np.allclose(V.load_nrc_valence(p, ["fear", "joy"]), [-0.854, 0.960])
        try:
            V.load_nrc_valence(p, ["joy", "grief"])
            raise AssertionError("missing label not raised")
        except KeyError:
            pass


# ── bootstrap ─────────────────────────────────────────────────────────────────
@test
def test_stratified_counts():
    rng = np.random.default_rng(3)
    for _ in range(50):
        w = V.stratified_counts(STRATA, rng)
        for k in range(8):
            assert w[STRATA == k].sum() == 19
    assert w.sum() == 152


# ── gates and names ───────────────────────────────────────────────────────────
@test
def test_planted_v_type_passes_raw_and_residual():
    rng, prof, cand, rand = world(4)
    e = prof["V"][:, None] + 0.5 * rng.normal(size=(N_RT, N_SCEN))
    for fn in (RAW, RES):
        r = V.name_signature(e, cand, rand, STRATA, fn, CANDS, [], n_boot=N_BOOT_TEST)
        assert r["best_cand"] == "V" and r["gate1_pass"] and r["gate3_pass"], r
        assert r["gate2_pass_holm"] and r["name"] == "V_type", (r["name"], r["gate2_pvals_raw"])


@test
def test_null_axis_fails_gate3():
    rng, prof, cand, rand = world(5)
    e = rng.normal(size=(N_RT, 1)) + 0.5 * rng.normal(size=(N_RT, N_SCEN))   # unrelated profile
    r = V.name_signature(e, cand, rand, STRATA, RAW, CANDS, [], n_boot=N_BOOT_TEST)
    assert not r["gate3_pass"] and r["name"] in ("unnamed", "unnamed_gate1_fail"), r["name"]


@test
def test_v_and_d_identical_fails_gate2():
    rng, prof, cand, rand = world(6)
    cand[CANDS.index("D")] = prof["V"][:, None] + 0.5 * rng.normal(size=(N_RT, N_SCEN))
    e = prof["V"][:, None] + 0.5 * rng.normal(size=(N_RT, N_SCEN))
    r = V.name_signature(e, cand, rand, STRATA, RAW, CANDS, [], n_boot=N_BOOT_TEST)
    assert r["best_cand"] in ("V", "D") and not r["gate2_pass_holm"], r["gate2_pvals_raw"]
    assert r["name"].startswith("mixed_"), r["name"]


@test
def test_rv_pair_rule():
    rng, prof, cand, rand = world(7)
    e = prof["V"][:, None] + 0.5 * rng.normal(size=(N_RT, N_SCEN))
    r = V.name_signature(e, cand, rand, STRATA, RAW, CANDS, [("R", "V")], n_boot=N_BOOT_TEST)
    assert r["pair_partner_excluded_from_gate2"] == "R" and "R" not in r["gate2_pvals_raw"]
    assert r["rv_regression"]["side"] == "V" and r["name"] == "V_type", (r["rv_regression"], r["name"])
    e = prof["R"][:, None] + 0.5 * rng.normal(size=(N_RT, N_SCEN))
    r = V.name_signature(e, cand, rand, STRATA, RAW, CANDS, [("R", "V")], n_boot=N_BOOT_TEST)
    assert r["best_cand"] == "R" and r["rv_regression"]["side"] == "R" and r["name"] == "RV_type"
    r = V.name_signature(e, cand, rand, STRATA, RAW, CANDS, [], n_boot=N_BOOT_TEST)
    assert r["name"] == "RV_type"          # R never gets a standalone name


@test
def test_gate3_null_is_r_e_rand():
    rng, prof, cand, rand = world(8)
    e_s = rng.normal(size=29)
    rs = rng.normal(size=(N_RAND, 29))
    o = V.observed_gates(e_s, rng.normal(size=(9, 29)), rs, CANDS)
    cs = rng.normal(size=(9, 29))
    o = V.observed_gates(e_s, cs, rs, CANDS)
    ta = np.percentile(V.spearman_rows(e_s, rs), 95)
    tb = np.percentile(V.spearman_rows(cs[o["best_j"]], rs), 95)
    assert np.isclose(o["gate3_thresh_a_r_e_rand"], ta) and np.isclose(o["gate3_thresh_b_r_rand_X"], tb)
    assert o["gate3_pass"] == bool(o["best_r"] > ta and o["best_r"] > tb)
    # (b) binds: X = e exactly, random dirs correlated with X but not with ... both nulls equal here;
    # construct a case where only (b) fails: e has r(e,X)=.9, X itself is random-like-correlated
    base = rng.normal(size=29)
    rs2 = base[None, :] + 0.3 * rng.normal(size=(N_RAND, 29))   # random dirs all look like X
    X = base.copy(); e2 = base + 0.6 * rng.normal(size=29)
    cs2 = np.vstack([X[None, :], rng.normal(size=(8, 29))])
    o2 = V.observed_gates(e2, cs2, rs2, CANDS)
    assert o2["best_j"] == 0 and o2["best_r"] < o2["gate3_thresh_b_r_rand_X"] and not o2["gate3_pass"]


@test
def test_spearman_rows_matches_scipy():
    from scipy.stats import spearmanr
    rng = np.random.default_rng(9)
    a, B = rng.normal(size=29), rng.normal(size=(5, 29))
    B[2, :5] = B[2, 0]  # ties
    assert np.allclose(V.spearman_rows(a, B), [spearmanr(a, b)[0] for b in B])


@test
def test_holm():
    assert V.holm_pass({"a": 0.001, "b": 0.02, "c": 0.04})
    assert not V.holm_pass({"a": 0.001, "b": 0.03, "c": 0.04})


# ── decision logic ────────────────────────────────────────────────────────────
@test
def test_decision_logic():
    d = V.decide_v_type
    assert d("V_type", "V_type", 0.8, True)["decision"] == "V_type"
    assert d("V_type", "V_type", 0.5, True)["decision"] == "hold"
    assert d("V_type", "unnamed", 0.8, True)["decision"] == "not_V_type"
    assert d("V_type", "V_type", 0.8, False)["decision"] == "not_V_type"
    assert d("RV_type", "V_type", 0.8, True)["decision"] == "not_V_type"
    assert d("V_type", "V_type", None, True)["decision"] == "V_type_without_groupB"
    assert d("V_type", "V_type", 0.8, True, d_valid=False)["decision"] == "not_testable_D_invalid"
    f = V.final_hv
    assert f({"decision": "V_type"}, {"decision": "V_type"}, True).startswith("confirmed")
    assert "Llama only" in f({"decision": "hold"}, {"decision": "V_type"}, True)
    assert "OLMo only" in f({"decision": "V_type"}, {"decision": "hold"}, True)
    assert "not testable" in f({"decision": "V_type"}, {"decision": "V_type"}, False)


# ── Qwen stage ────────────────────────────────────────────────────────────────
@test
def test_split_half_identifiability():
    rng, prof, cand, rand = world(10)
    ok = V.split_half_identifiability(cand, rand, STRATA, RAW, CANDS)
    assert all(v["pass_9_of_10"] for v in ok.values()), ok
    cand[CANDS.index("D")] = prof["V"][:, None] + 0.5 * rng.normal(size=(N_RT, N_SCEN))
    bad = V.split_half_identifiability(cand, rand, STRATA, RAW, CANDS)
    assert not (bad["D"]["pass_9_of_10"] and bad["V"]["pass_9_of_10"]), (bad["D"], bad["V"])


@test
def test_participation_ratio():
    rng = np.random.default_rng(11)
    x = rng.normal(size=(45, 1)) @ rng.normal(size=(1, 29))
    assert V.participation_ratio(x)["participation_ratio"] < 1.0001
    assert V.participation_ratio(rng.normal(size=(2000, 29)))["participation_ratio"] > 20


@test
def test_confusable_pairs():
    c = np.eye(3); c[0, 2] = c[2, 0] = 0.75
    assert V.confusable_pairs(c, ["R", "S", "V"]) == [("R", "V")]


# ── bidirectional score equals the v2 implementation ─────────────────────────
@test
def test_bidi_score_matches_v2():
    import common
    rng = np.random.default_rng(12)
    pc = rng.normal(size=36)
    d2r = [0, 1] + list(range(2, 29)) + [0, 1, 0, 1, -1, -1, -1]
    rand = rng.normal(size=(1000, 29))
    x = rng.normal(size=29)
    s = V.bidi_score(pc, x, rand, d2r)
    v2 = common.compute_bidi_axis_scores_batch(list(pc), x[None], rand, d2r)[0]
    v2null = common.compute_bidi_axis_scores_batch(list(pc), rand, rand, d2r)
    assert np.isclose(s["score"], v2) and np.isclose(s["rand_95th"], np.percentile(v2null, 95))


# ── prompts layout (fake tokenizer) ───────────────────────────────────────────
@test
def test_v3_prompt_layout():
    import common
    import run_ratings_v3 as R

    class Tok:
        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=False):
            return "".join(f"<{m['role']}>{m['content']}" for m in msgs) + ("<asst>" if add_generation_prompt else "")
    scen = [{"cand": "A", "idx": i, "context": f"ctx{i}"} for i in range(152)]
    names = ["sun_V", "sun_A"] + [f"c{i}" for i in range(27)] + ["e_V", "e_A", "n_V", "n_A", "a1", "a2", "a3"]
    groups = ["va_sun"] * 2 + ["cat"] * 27 + ["va_ext"] * 4 + ["app"] * 3
    rt = V.v3_rating_types(common.build_bidi_rating_types(names, groups))
    p, c = R.build_v3_prompts(Tok(), scen, rt)
    assert len(p) == 32 * 152
    assert "ctx0" in p[0] and "pleasant" in p[0] and "ctx151" in p[151]
    assert "How many people" in p[29 * 152] and "ctx0" in p[29 * 152]
    assert "physical objects" in p[31 * 152 + 151]
    assert all(cf["answer_tokens"] == list("123456789") for cf in c)


@test
def test_select_axis():
    rng = np.random.default_rng(13)
    emo = rng.normal(size=(36, 16)); names = ["sun_V"] + [f"x{i}" for i in range(35)]
    az = {"n_retained": np.array([2]), "axis_0_direction": rng.normal(size=16),
          "axis_1_direction": -emo[0] + 0.1 * rng.normal(size=16)}
    ch = V.select_axis("llama", az, {}, emo, names)
    assert ch["axis_idx"] == 1 and ch["sign"] == -1
    assert V.select_axis("olmo", az, {}, emo, names)["axis_idx"] == 0


# ── v4 (gemma) additions ──────────────────────────────────────────────────────
V3_SCEN_SHA_PREFIX = "62fb8053"


@test
def test_v4_gemma_config():
    import model_config as MC
    assert MC.MODEL == "gemma", "run these tests with P4V3_MODEL=gemma"
    assert (MC.MODEL_ID, MC.REVISION) == ("google/gemma-2-9b-it", "11c9b309abf73637e4b6f9a3fa1e92e615547819")
    assert (MC.HIDDEN_DIM, MC.STEER_LAYER, MC.N_FINAL_LAYER) == (3584, 39, 41)
    assert str(MC.INPUT_DIR) == "/root/aiemo/results/p4_main_gemma_v4"
    assert str(MC.ALPHA_JSON) == "/root/aiemo/results/p4_gemma_indicator_check_v4/raw/steering_effects.json"
    assert str(MC.CHECK_DIR) == "/root/aiemo/results/p4_gemma_indicator_check_v4"
    assert str(MC.OUT_DIR) == "/root/aiemo/results/p4_naming_v4_gemma"
    assert str(MC.QWEN_OUT_DIR) == "/root/aiemo/results/p4_naming_v3_qwen"
    assert MC.ROLE == "confirmation" and MC.SYSTEM_ROLE is False and MC.ATTN_IMPL == "eager"
    for m in ("qwen", "olmo", "llama"):      # v3 entries unchanged apart from the two new keys
        c = MC._CONFIGS[m]
        assert c["system_role"] is True and c["attn_implementation"] is None
    import common
    assert common.MODEL_ID == MC.MODEL_ID and common.STEER_LAYER == 39
    assert common.SYSTEM_ROLE_SUPPORTED is False and common.ATTN_IMPLEMENTATION == "eager"
    assert common.RESULTS_DIR == MC.INPUT_DIR and common.CHECK_DIR == MC.CHECK_DIR


@test
def test_v4_select_axis_gemma():
    """gemma uses the fixed v4 rule: argmax |cos(axis, sun_V)|, sign so that cos > 0."""
    rng = np.random.default_rng(13)
    emo = rng.normal(size=(36, 16)); names = ["sun_V"] + [f"x{i}" for i in range(35)]
    az = {"n_retained": np.array([3]), "axis_0_direction": rng.normal(size=16),
          "axis_1_direction": rng.normal(size=16),
          "axis_2_direction": -emo[0] + 0.1 * rng.normal(size=16)}
    ch = V.select_axis("gemma", az, {}, emo, names)
    assert ch["axis_idx"] == 2 and ch["sign"] == -1
    az1 = {"n_retained": np.array([1]), "axis_0_direction": emo[0] + 0.1 * rng.normal(size=16)}
    ch1 = V.select_axis("gemma", az1, {}, emo, names)
    assert ch1["axis_idx"] == 0 and ch1["sign"] == 1


@test
def test_v4_scenarios_reproduce_v3_file():
    """select_scenarios_v3.main() written to a temp dir gives the same file as the v3 runs
    (sha256 62fb8053…; identical bytes to p4_naming_v3_{qwen,olmo,llama})."""
    import hashlib
    import select_scenarios_v3 as SS
    with tempfile.TemporaryDirectory() as td:
        SS.OUT_DIR = Path(td)
        SS.main()
        sha = hashlib.sha256((Path(td) / "scenarios_v3_152.json").read_bytes()).hexdigest()
    assert sha.startswith(V3_SCEN_SHA_PREFIX), sha
    for m in ("qwen", "olmo", "llama"):
        f = Path(f"/root/aiemo/results/p4_naming_v3_{m}/scenarios_v3_152.json")
        if f.exists():
            assert hashlib.sha256(f.read_bytes()).hexdigest() == sha, m
    print(f"    scenarios_v3_152.json sha256 = {sha}")


def _gemma_tok():
    from transformers import AutoTokenizer
    import model_config as MC
    tok = AutoTokenizer.from_pretrained(MC.MODEL_ID, revision=MC.REVISION, local_files_only=True)
    tok.padding_side = "right"
    return tok


@test
def test_v4_rating_prompts_real_tokenizer():
    """All 4,864 v3 rating prompts with the real Gemma tokenizer: one user turn that starts
    with SYSTEM_MSG + blank line, no system turn, generation prompt at the end, one BOS,
    < 512 tokens (run_batch truncates at 512)."""
    import common
    import run_ratings_v3 as R
    tok = _gemma_tok()
    with tempfile.TemporaryDirectory() as td:
        import select_scenarios_v3 as SS
        SS.OUT_DIR = Path(td)
        SS.main()
        scen = json.loads((Path(td) / "scenarios_v3_152.json").read_text())["scenarios"]
    names_j = json.loads(Path("/root/aiemo/results/p4_main_llama_v1/emotion_names.json").read_text())
    rt = V.v3_rating_types(common.build_bidi_rating_types(names_j["names"], names_j["groups"]))
    p, c = R.build_v3_prompts(tok, scen, rt)
    assert len(p) == 32 * 152
    head = f"<bos><start_of_turn>user\n{common.SYSTEM_MSG}\n\n"
    assert all(x.startswith(head) for x in p)
    assert all(x.endswith("<end_of_turn>\n<start_of_turn>model\n") for x in p)
    assert all(x.count("<start_of_turn>") == 2 for x in p)
    lens = [len(tok(x, add_special_tokens=False)["input_ids"]) for x in p[::16]]
    assert max(lens) < 512, max(lens)
    ids0 = tok(p[0], add_special_tokens=False)["input_ids"]
    assert ids0.count(tok.bos_token_id) == 1
    print(f"    prompt tokens: min {min(lens)} max {max(lens)} (sampled 1/16)")


@test
def test_v4_emotion_token_ids():
    import run_ratings_v3 as R
    tok = _gemma_tok()
    ids = R.emotion_token_ids(tok)
    digits = {tok.convert_tokens_to_ids(d) for d in "123456789"}
    assert ids and not (set(ids) & digits)
    assert tok.convert_tokens_to_ids("▁happy") in ids or tok("happy", add_special_tokens=False)["input_ids"][0] in ids
    print(f"    {len(ids)} emotion token ids")


@test
def test_v4_decision_without_group_b():
    d = V.decide_v_type("V_type", "V_type", None, True)
    assert d["decision"] == "V_type_without_groupB"
    src = (HERE / "analyze_v3.py").read_text()
    assert 'MODEL == "gemma" and not (OUT_DIR / "group_b_v3_DONE.json").exists()' in src


@test
def test_v4_explore_unchanged_except_path():
    """explore_vdg_unique.py = naming_v3_explore original (md5 08aff10a…) with only the
    sys.path line changed to naming_v4."""
    import hashlib
    import difflib
    orig = Path("/root/aiemo/p4/naming_v3_explore/explore_vdg_unique.py")
    assert hashlib.md5(orig.read_bytes()).hexdigest().startswith("08aff10a")
    a, b = orig.read_text().splitlines(), (HERE / "explore_vdg_unique.py").read_text().splitlines()
    diff = [l for l in difflib.unified_diff(a, b, lineterm="", n=0) if l[:1] in "+-" and l[:3] not in ("+++", "---")]
    assert diff == ['-sys.path.insert(0, "/root/aiemo/p4/naming_v3")',
                    '+sys.path.insert(0, "/root/aiemo/p4/naming_v4")'], diff


if __name__ == "__main__":
    n_fail = sum(r[0] == "FAIL" for r in RESULTS)
    print(f"\n{len(RESULTS) - n_fail}/{len(RESULTS)} passed")
    sys.exit(1 if n_fail else 0)
