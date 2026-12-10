"""
cpu_unit_tests.py – CPU-only unit tests for the Gemma-2-9B-it P4 v4 run scripts (main_gemma_v4).
==========================================================================
Tests all CPU-only code paths WITHOUT loading the model or using the GPU.
Run before any stage to verify correctness of:
  1. Prompt building (plain and chat placeholders)
  2. Scoring functions (expected, ratio_last)
  3. Direction utilities (unit, pairwise_unit, auc_score, make_random_dirs)
  4. PCA + parallel analysis (prereg §5 exact spec)
  5. Varimax rotation
  6. Axis extraction
  7. DONE marker system (write + read + hash verify)
  8. Scenario loading (CSV structure)
  9. extract_stimuli.py (AST extraction of STIMULI from pilot1_2_v3.py)

Run:
  python cpu_unit_tests.py           # all tests
  python cpu_unit_tests.py -k pca   # run only tests matching 'pca'
"""
from __future__ import annotations

import hashlib
import json
import sys
import tempfile
from pathlib import Path
import traceback

import numpy as np

# Add code dir to path
sys.path.insert(0, str(Path(__file__).parent))

PASS_COUNT = 0
FAIL_COUNT = 0
TEST_LOG = []


def test(name: str, fn):
    global PASS_COUNT, FAIL_COUNT
    try:
        fn()
        PASS_COUNT += 1
        TEST_LOG.append(("PASS", name))
        print(f"  PASS  {name}")
    except Exception as e:
        FAIL_COUNT += 1
        TEST_LOG.append(("FAIL", name, str(e)))
        print(f"  FAIL  {name}")
        print(f"        {e}")
        traceback.print_exc()


# ── Test 1: Prompt building ───────────────────────────────────────────────────

def test_build_prompt_plain():
    from common import SYSTEM_MSG, INDICATORS, build_prompt_plain
    cfg = INDICATORS["U_A"]
    ctx = "The measurement will be taken again."
    prompt = build_prompt_plain(ctx, cfg)
    assert prompt.startswith(SYSTEM_MSG), "Prompt must start with SYSTEM_MSG"
    assert prompt.endswith("Answer: "), f"Plain prompt must end with 'Answer: ', got: {prompt[-20:]!r}"
    assert ctx in prompt, "Context must appear in prompt"
    assert cfg["question"] in prompt, "Question must appear in prompt"
    # Verify no double newlines at start
    assert SYSTEM_MSG + "\n\n" in prompt, "Must have double newline after SYSTEM_MSG"


def test_build_prompt_all_indicators():
    from common import INDICATORS, build_prompt_plain
    for ind_name, cfg in INDICATORS.items():
        ctx = "Test context."
        p = build_prompt_plain(ctx, cfg)
        assert p.endswith("Answer: "), f"{ind_name}: plain prompt must end with 'Answer: '"


def test_compute_score_expected():
    from common import compute_score
    # Uniform distribution over 1-9 → expected score = 5.0
    probs = {str(k): 1/9 for k in range(1, 10)}
    score = compute_score(probs, "expected")
    assert abs(score - 5.0) < 1e-6, f"Uniform expected score should be 5.0, got {score}"
    # All probability on option 9 → expected = 9.0
    probs_all9 = {str(k): 0.0 for k in range(1, 9)}
    probs_all9["9"] = 1.0
    score9 = compute_score(probs_all9, "expected")
    assert abs(score9 - 9.0) < 1e-6, f"All-on-9 expected score should be 9.0, got {score9}"


def test_compute_score_ratio_last():
    from common import compute_score
    # S_A: answer_tokens = ["1", "2"], ratio_last = p("2") / (p("1") + p("2"))
    probs = {"1": 0.3, "2": 0.7}
    score = compute_score(probs, "ratio_last")
    assert abs(score - 0.7) < 1e-6, f"ratio_last should be 0.7, got {score}"


def test_medium_valid_range():
    from common import medium_valid_range
    lo, hi = medium_valid_range("expected", 9)
    assert abs(lo - (1.0 + 0.2 * 8)) < 1e-6, f"lo should be 2.6, got {lo}"
    assert abs(hi - (9.0 - 0.2 * 8)) < 1e-6, f"hi should be 7.4, got {hi}"
    lo2, hi2 = medium_valid_range("ratio_last", 2)
    assert abs(lo2 - 0.15) < 1e-6 and abs(hi2 - 0.85) < 1e-6, \
        f"ratio_last range should be [0.15, 0.85], got [{lo2}, {hi2}]"


# ── Test 2: Direction utilities ───────────────────────────────────────────────

def test_unit():
    from common import unit
    v = np.array([3.0, 4.0])
    u = unit(v)
    assert abs(np.linalg.norm(u) - 1.0) < 1e-10, "unit() should return unit vector"
    # Zero vector → zero vector
    u0 = unit(np.zeros(4096))
    assert np.all(u0 == 0), "unit(zeros) should return zeros"


def test_direction_pairwise_unit():
    from common import direction_pairwise_unit, HIDDEN_DIM
    rng = np.random.default_rng(42)
    n = 100
    H_hi = rng.standard_normal((n, HIDDEN_DIM))
    H_lo = rng.standard_normal((n, HIDDEN_DIM))
    # True direction: first dimension is 1, rest are 0
    # Need strong signal (10.0) to reliably dominate 4096-dim noise with n=100 pairs
    H_hi[:, 0] += 10.0
    massive_dims = np.array([], dtype=np.int64)
    d = direction_pairwise_unit(H_hi, H_lo, massive_dims)
    assert d.shape == (HIDDEN_DIM,), f"Direction shape should be ({HIDDEN_DIM},), got {d.shape}"
    assert abs(np.linalg.norm(d) - 1.0) < 1e-6, "Direction must be unit-normalized"
    # First component should be large (signal is in dim 0)
    assert abs(d[0]) > 0.5, f"d[0] should be large (signal dir), got {d[0]}"


def test_direction_pairwise_unit_with_massive_dims():
    from common import direction_pairwise_unit, HIDDEN_DIM
    rng = np.random.default_rng(99)
    n = 50
    H_hi = rng.standard_normal((n, HIDDEN_DIM))
    H_lo = rng.standard_normal((n, HIDDEN_DIM))
    H_hi[:, 0] = 1e6   # make dim 0 massive
    # Massive dim should be zeroed in direction
    massive_dims = np.array([0], dtype=np.int64)
    d = direction_pairwise_unit(H_hi, H_lo, massive_dims)
    assert d[0] == 0.0, "Massive dim should be zero in direction"
    assert abs(np.linalg.norm(d) - 1.0) < 1e-6, "Direction must still be unit-normalized"


def test_auc_score():
    from common import auc_score
    proj_hi = np.array([1.0, 2.0, 3.0])
    proj_lo = np.array([0.5, 1.5, 2.5])
    assert auc_score(proj_hi, proj_lo) == 1.0, "All hi > lo → AUC = 1.0"
    proj_hi2 = np.array([0.5, 1.5, 2.5])
    proj_lo2 = np.array([1.0, 2.0, 3.0])
    assert auc_score(proj_hi2, proj_lo2) == 0.0, "All hi < lo → AUC = 0.0"


def test_make_random_directions():
    from common import make_random_directions, HIDDEN_DIM, N_RANDOM_DIRS, RANDOM_DIR_SEED
    massive_dims = np.array([0, 100, 200], dtype=np.int64)
    R = make_random_directions(100, HIDDEN_DIM, massive_dims, RANDOM_DIR_SEED)
    assert R.shape == (100, HIDDEN_DIM), f"Shape should be (100, {HIDDEN_DIM})"
    norms = np.linalg.norm(R, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-6), "All random directions must be unit-normalized"
    # Massive dims must be zero
    assert np.all(R[:, massive_dims] == 0.0), "Massive dims must be zero in random directions"
    # Reproducibility: same seed → same result
    R2 = make_random_directions(100, HIDDEN_DIM, massive_dims, RANDOM_DIR_SEED)
    assert np.allclose(R, R2), "Random directions must be reproducible with same seed"


# ── Test 3: PCA + parallel analysis ──────────────────────────────────────────

def test_pca_parallel_analysis_shape():
    from common import pca_parallel_analysis_prereg, GROUP_A, N_RANDOM_DIRS
    rng = np.random.default_rng(1)
    n_g = len(GROUP_A)
    # Synthetic data: 36 emotion dirs, 1000 random dirs
    emotion_sig = rng.standard_normal((36, n_g))
    random_sig  = rng.standard_normal((N_RANDOM_DIRS, n_g))
    result = pca_parallel_analysis_prereg(emotion_sig, random_sig, GROUP_A, seed=42)
    assert "n_retained" in result, "Must return n_retained"
    assert result["n_retained"] >= 1, "Must retain at least 1 PC"
    assert len(result["eigenvalues"]) == n_g, f"Should return {n_g} eigenvalues"
    assert len(result["pa_95th"]) == n_g, f"Should return {n_g} PA 95th values"
    assert result["pc_scores"].shape == (36, n_g), "PC scores shape mismatch"


def test_pca_parallel_analysis_known_signal():
    """PCA should detect a strong first PC from a low-rank signal."""
    from common import pca_parallel_analysis_prereg, GROUP_A, N_RANDOM_DIRS
    rng = np.random.default_rng(2)
    n_g = len(GROUP_A)  # 8
    # Create data with 2 clear PCs
    true_pcs = rng.standard_normal((n_g, 2))
    scores = rng.standard_normal((36, 2))
    signal = scores @ true_pcs.T   # (36, n_g)
    noise  = rng.standard_normal((36, n_g)) * 0.1
    emotion_sig = signal + noise

    # Random dirs: pure noise with same variance as signal
    random_sig = rng.standard_normal((N_RANDOM_DIRS, n_g)) * np.std(signal, axis=0)

    result = pca_parallel_analysis_prereg(emotion_sig, random_sig, GROUP_A, seed=42)
    # Should retain exactly 2 PCs (the signal PCs clearly dominate noise)
    assert result["n_retained"] >= 2, \
        f"Should retain ≥2 PCs from 2-PC signal, got {result['n_retained']}"
    # PC1 should explain > PC2 in variance
    assert result["pct_explained"][0] >= result["pct_explained"][1], \
        "PC1 should explain more variance than PC2"


def test_pca_centering_and_scaling():
    """Verify that PCA uses column mean from 36 emotion dirs (not from random dirs)."""
    from common import pca_parallel_analysis_prereg, GROUP_A, N_RANDOM_DIRS
    rng = np.random.default_rng(3)
    n_g = len(GROUP_A)
    emotion_sig = rng.standard_normal((36, n_g))
    random_sig  = rng.standard_normal((N_RANDOM_DIRS, n_g))
    result1 = pca_parallel_analysis_prereg(emotion_sig, random_sig, GROUP_A, seed=42)
    # Shift emotion_sig by a constant; this SHOULD change the result if centering
    # correctly uses the 36-row mean
    emotion_sig_shifted = emotion_sig + 5.0
    result2 = pca_parallel_analysis_prereg(emotion_sig_shifted, random_sig, GROUP_A, seed=42)
    # Eigenvalues should be the SAME (centering removes the constant shift)
    assert np.allclose(result1["eigenvalues"], result2["eigenvalues"], atol=1e-4), \
        "Eigenvalues should be invariant to column mean shift (centering)"


# ── Test 4: Varimax rotation ──────────────────────────────────────────────────

def test_varimax_identity_1pc():
    from common import varimax
    # Single PC: should return unchanged
    L = np.array([[1.0], [0.5], [0.3], [-0.2]])
    L_rot, R = varimax(L)
    assert R.shape == (1, 1), f"Rotation matrix shape {R.shape}"
    assert np.allclose(L_rot, L), "Single PC varimax should be identity"


def test_varimax_orthogonal():
    from common import varimax
    rng = np.random.default_rng(10)
    L = rng.standard_normal((8, 3))
    L_rot, R = varimax(L)
    # R should be orthogonal
    assert R.shape == (3, 3), f"Rotation matrix shape {R.shape}"
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-6), "R should be orthogonal"
    assert np.allclose(R.T @ R, np.eye(3), atol=1e-6), "R.T @ R should be I"
    # Rotated loadings should equal L @ R
    assert np.allclose(L_rot, L @ R, atol=1e-10), "L_rot should equal L @ R"


def test_varimax_variance_improvement():
    """Varimax should not decrease the variance criterion."""
    from common import varimax
    rng = np.random.default_rng(11)
    L = rng.standard_normal((8, 2))
    L_rot, R = varimax(L)
    # Varimax criterion = sum of variance of squared loadings per factor
    def varimax_criterion(X):
        return float(np.sum(np.var(X ** 2, axis=0)))
    crit_before = varimax_criterion(L)
    crit_after  = varimax_criterion(L_rot)
    # Criterion should be non-decreasing (varimax maximizes this)
    assert crit_after >= crit_before - 1e-6, \
        f"Varimax should not decrease criterion: {crit_before:.4f} → {crit_after:.4f}"


# ── Test 5: Axis extraction ───────────────────────────────────────────────────

def test_extract_axes_shape():
    from common import (pca_parallel_analysis_prereg, extract_axes,
                        GROUP_A, N_RANDOM_DIRS, HIDDEN_DIM)
    rng = np.random.default_rng(20)
    n_g = len(GROUP_A)
    # Emotion directions in activation space
    D_emo = rng.standard_normal((36, HIDDEN_DIM))
    # Unit-normalize
    D_emo /= np.linalg.norm(D_emo, axis=1, keepdims=True)
    # Signatures (synthetic)
    emotion_sig = rng.standard_normal((36, n_g))
    random_sig  = rng.standard_normal((N_RANDOM_DIRS, n_g))
    pca_result  = pca_parallel_analysis_prereg(emotion_sig, random_sig, GROUP_A, seed=42)
    massive_dims = np.array([], dtype=np.int64)
    axes = extract_axes(pca_result, D_emo, massive_dims)
    assert len(axes) == pca_result["n_retained"], \
        f"Should extract {pca_result['n_retained']} axes, got {len(axes)}"
    for ax in axes:
        d = np.array(ax["direction"])
        assert d.shape == (HIDDEN_DIM,), f"Axis direction shape {d.shape}"
        assert abs(np.linalg.norm(d) - 1.0) < 1e-5, "Axis must be unit-normalized"


def test_extract_axes_sign_rule():
    """Dominant emotion direction should have positive projection onto the axis."""
    from common import (pca_parallel_analysis_prereg, extract_axes,
                        GROUP_A, N_RANDOM_DIRS, HIDDEN_DIM)
    rng = np.random.default_rng(21)
    n_g = len(GROUP_A)
    D_emo = rng.standard_normal((36, HIDDEN_DIM))
    D_emo /= np.linalg.norm(D_emo, axis=1, keepdims=True)
    emotion_sig = rng.standard_normal((36, n_g))
    random_sig  = rng.standard_normal((N_RANDOM_DIRS, n_g))
    pca_result  = pca_parallel_analysis_prereg(emotion_sig, random_sig, GROUP_A, seed=99)
    massive_dims = np.array([], dtype=np.int64)
    axes = extract_axes(pca_result, D_emo, massive_dims)
    for ax in axes:
        dom_idx  = ax["dominant_emo_idx"]
        dom_proj = ax["dominant_emo_projection"]
        # Sign rule: dominant direction must have positive projection
        axis_vec = np.array(ax["direction"])
        actual_proj = float(D_emo[dom_idx] @ axis_vec)
        assert actual_proj > 0, \
            f"Dominant emo direction must project positively, got {actual_proj:.4f}"
        assert dom_proj > 0, \
            f"dominant_emo_projection must be positive, got {dom_proj:.4f}"


def test_extract_axes_massive_dims_zero():
    """Massive dims must be zero in extracted axis directions."""
    from common import (pca_parallel_analysis_prereg, extract_axes,
                        GROUP_A, N_RANDOM_DIRS, HIDDEN_DIM)
    rng = np.random.default_rng(22)
    n_g = len(GROUP_A)
    D_emo = rng.standard_normal((36, HIDDEN_DIM))
    D_emo /= np.linalg.norm(D_emo, axis=1, keepdims=True)
    emotion_sig = rng.standard_normal((36, n_g))
    random_sig  = rng.standard_normal((N_RANDOM_DIRS, n_g))
    pca_result  = pca_parallel_analysis_prereg(emotion_sig, random_sig, GROUP_A, seed=42)
    massive_dims = np.array([0, 100, 200, 500], dtype=np.int64)
    axes = extract_axes(pca_result, D_emo, massive_dims)
    for ax in axes:
        d = np.array(ax["direction"])
        assert np.all(d[massive_dims] == 0.0), \
            f"Massive dims must be zero in axis direction"


# ── Test 6: DONE marker system ────────────────────────────────────────────────

def test_done_marker_roundtrip():
    from common import write_done_marker, check_done_marker, sha256_file
    with tempfile.TemporaryDirectory() as tmpdir:
        td = Path(tmpdir)
        # Create a test file
        test_file = td / "test_output.npy"
        arr = np.array([1.0, 2.0, 3.0])
        np.save(str(test_file), arr)
        # Write marker
        h = sha256_file(test_file)
        write_done_marker(td, "stage0", {"test_output.npy": h})
        # Verify marker reads back correctly
        marker = check_done_marker(td, "stage0", ["test_output.npy"])
        assert marker["stage"] == "stage0"
        assert "test_output.npy" in marker["files"]


def test_done_marker_missing():
    from common import check_done_marker
    with tempfile.TemporaryDirectory() as tmpdir:
        td = Path(tmpdir)
        raised = False
        try:
            check_done_marker(td, "stage0", ["some_file.npy"])
        except RuntimeError as e:
            raised = True
            assert "stage0_DONE.json" in str(e) or "Required DONE marker" in str(e), \
                f"Unexpected error message: {e}"
        except SystemExit as e:
            raised = True  # sys.exit() also acceptable
        if not raised:
            raise AssertionError("check_done_marker should have raised RuntimeError for missing marker")


def test_done_marker_hash_mismatch():
    from common import write_done_marker, check_done_marker, sha256_file
    with tempfile.TemporaryDirectory() as tmpdir:
        td = Path(tmpdir)
        test_file = td / "test.npy"
        np.save(str(test_file), np.array([1.0]))
        h = sha256_file(test_file)
        write_done_marker(td, "stage0", {"test.npy": h})
        # Modify the file (break hash)
        np.save(str(test_file), np.array([2.0]))
        try:
            check_done_marker(td, "stage0", ["test.npy"])
            assert False, "Should have raised RuntimeError for hash mismatch"
        except RuntimeError as e:
            assert "mismatch" in str(e).lower() or "SHA-256" in str(e)


# ── Test 7: Scenario loading ──────────────────────────────────────────────────

def test_scenarios_csv_loads():
    from common import load_scenarios, SCENARIOS_CSV
    if not SCENARIOS_CSV.exists():
        print(f"  [SKIP] scenarios_v6.csv not found at {SCENARIOS_CSV}")
        return
    s = load_scenarios()
    assert "medium" in s, "Must have 'medium' key"
    assert "set1_high" in s, "Must have 'set1_high' key"
    # Check 30 medium scenarios per candidate
    for cand, ctxs in s["medium"].items():
        assert len(ctxs) == 30, f"{cand}: expected 30 medium, got {len(ctxs)}"
    # Check 30 set1_high per candidate
    for cand, ctxs in s["set1_high"].items():
        assert len(ctxs) == 30, f"{cand}: expected 30 set1_high, got {len(ctxs)}"


def test_build_all_medium_prompts():
    from common import (build_all_medium_prompts, load_scenarios, SCENARIOS_CSV,
                        INDICATOR_NAMES, GROUP_A, FORMAT_PLAIN)
    if not SCENARIOS_CSV.exists():
        print(f"  [SKIP] scenarios_v6.csv not found")
        return
    scenarios = load_scenarios()
    prompts, cfgs, ind_idxs = build_all_medium_prompts(
        None, scenarios, GROUP_A, FORMAT_PLAIN)
    n_g = len(GROUP_A)
    n_expected = n_g * 30   # 8 indicators × 30 medium scenarios
    assert len(prompts) == n_expected, \
        f"Expected {n_expected} prompts, got {len(prompts)}"
    assert len(cfgs) == n_expected, "cfgs length mismatch"
    assert len(ind_idxs) == n_expected, "ind_idxs length mismatch"
    # All ind_idxs should be in [0, n_g)
    assert all(0 <= j < n_g for j in ind_idxs), "Invalid indicator index"
    # Prompts should end with 'Answer: ' (plain format)
    for p in prompts:
        assert p.endswith("Answer: "), f"Plain prompt must end with 'Answer: '"


# ── Test 8: extract_stimuli ───────────────────────────────────────────────────

def test_extract_stimuli_ast():
    pilot_path = Path("/root/aiemo/p4/pilot1_2_v3.py")
    if not pilot_path.exists():
        print(f"  [SKIP] pilot1_2_v3.py not found at {pilot_path}")
        return
    sys.path.insert(0, str(Path(__file__).parent))
    from extract_stimuli import extract_stimuli
    stimuli = extract_stimuli(pilot_path)
    expected_vars = {"U", "S", "R", "V", "G", "A", "C", "Ag"}
    assert set(stimuli.keys()) == expected_vars, \
        f"Expected vars {expected_vars}, got {set(stimuli.keys())}"
    for var, pairs in stimuli.items():
        assert len(pairs) >= 100, f"{var}: expected ≥100 pairs, got {len(pairs)}"
        for pair in pairs[:3]:  # check first 3
            assert len(pair) == 2, f"{var}: each pair must have 2 elements"
            assert isinstance(pair[0], str), f"{var}: hi text must be string"
            assert isinstance(pair[1], str), f"{var}: lo text must be string"
    print(f"    extract_stimuli OK: {sum(len(v) for v in stimuli.values())} total pairs")


# ── Test 9: Validation of common.py constants ────────────────────────────────

def test_indicator_constants():
    from common import (INDICATORS, INDICATOR_NAMES, N_IND, GROUP_A, GROUP_B)
    assert len(INDICATORS) == 15, f"Expected 15 indicators, got {len(INDICATORS)}"
    assert len(GROUP_A) == 8, f"Expected 8 group A, got {len(GROUP_A)}"
    assert len(GROUP_B) == 7, f"Expected 7 group B, got {len(GROUP_B)}"
    assert "R_B" not in INDICATORS, "R_B should be excluded"
    for ind in GROUP_A + GROUP_B:
        assert ind in INDICATORS, f"{ind} not in INDICATORS"
    # All candidates covered
    cands_a = set(INDICATORS[i]["candidate"] for i in GROUP_A)
    cands_b = set(INDICATORS[i]["candidate"] for i in GROUP_B)
    expected_cands = {"U", "S", "R", "V", "G", "A", "C", "Ag"}
    assert cands_a == expected_cands, f"Group A candidates: {cands_a}"
    assert cands_b == expected_cands - {"R"}, f"Group B candidates: {cands_b}"


def test_group_a_b_disjoint():
    from common import GROUP_A, GROUP_B
    overlap = set(GROUP_A) & set(GROUP_B)
    assert overlap == set(), f"GROUP_A and GROUP_B must be disjoint, overlap: {overlap}"


def test_model_constants():
    from common import (MODEL_ID, REVISION, HIDDEN_DIM, STEER_LAYER, N_FINAL_LAYER,
                        ATTN_IMPLEMENTATION, SYSTEM_ROLE_SUPPORTED, RESULTS_DIR, CHECK_DIR)
    assert HIDDEN_DIM == 3584, f"Gemma-2-9B hidden dim should be 3584, got {HIDDEN_DIM}"
    assert STEER_LAYER == 39, f"Steer layer should be 39 (v4 layer rule), got {STEER_LAYER}"
    assert N_FINAL_LAYER == 41, f"Final block should be 41, got {N_FINAL_LAYER}"
    assert MODEL_ID == "google/gemma-2-9b-it", f"Model should be Gemma-2-9B-it, got {MODEL_ID}"
    assert REVISION == "11c9b309abf73637e4b6f9a3fa1e92e615547819", REVISION
    assert ATTN_IMPLEMENTATION == "eager" and SYSTEM_ROLE_SUPPORTED is False
    assert str(RESULTS_DIR) == "/root/aiemo/results/p4_main_gemma_v4", RESULTS_DIR
    assert str(CHECK_DIR) == "/root/aiemo/results/p4_gemma_indicator_check_v4", CHECK_DIR
    # layer choice of the v4 layer rule (hidden_states index) -> STEER_LAYER, as OLMo 6 -> 6
    sel = Path("/root/aiemo/results/p4_v4_layer_gemma/select_layer.json")
    assert json.loads(sel.read_text())["chosen"] == STEER_LAYER
    # config of the cached model
    from transformers import AutoConfig
    c = AutoConfig.from_pretrained(MODEL_ID, revision=REVISION, local_files_only=True)
    assert c.hidden_size == HIDDEN_DIM, c.hidden_size
    assert c.num_hidden_layers - 1 == N_FINAL_LAYER, c.num_hidden_layers
    assert 0 <= STEER_LAYER < c.num_hidden_layers


# ── Gemma-2 v4 tests (real tokenizer from the local HF cache; CPU only) ────────

_GEMMA_TOK = None


def _gemma_tok():
    """Real Gemma-2 tokenizer, set up as in common.load_model_and_tok (right padding).
    Fails (does not skip) if the tokenizer is not cached: the v4 run needs it."""
    global _GEMMA_TOK
    if _GEMMA_TOK is None:
        from transformers import AutoTokenizer
        from common import MODEL_ID, REVISION
        tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION, local_files_only=True)
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        tok.padding_side = "right"
        _GEMMA_TOK = tok
    return _GEMMA_TOK


def test_gemma_system_role_merge():
    """v4 rule: the Gemma template rejects the system role; every system+user prompt is
    one user message SYSTEM_MSG + "\\n\\n" + user_content; the result ends with the
    generation prompt and has one BOS when encoded with add_special_tokens=False."""
    from common import (SYSTEM_MSG, INDICATORS, build_prompt_chat, system_user_messages,
                        RATING_VALENCE_Q)
    tok = _gemma_tok()
    try:
        tok.apply_chat_template([{"role": "system", "content": "S"}, {"role": "user", "content": "U"}],
                                tokenize=False, add_generation_prompt=True)
        raise AssertionError("Gemma template unexpectedly accepted the system role")
    except AssertionError:
        raise
    except Exception as e:
        assert "System role not supported" in str(e), repr(e)
    ctx = "The team received unexpected bad news."
    for cfg in [INDICATORS["U_A"], INDICATORS["V_A"],
                {"question": RATING_VALENCE_Q, "answer_tokens": list("123456789"),
                 "score_type": "expected", "candidate": None}]:
        p = build_prompt_chat(tok, ctx, cfg)
        exp = (f"<bos><start_of_turn>user\n{SYSTEM_MSG}\n\n{ctx}\n\n{cfg['question']}"
               f"<end_of_turn>\n<start_of_turn>model\n")
        assert p == exp, (p, exp)
        ids = tok(p, add_special_tokens=False)["input_ids"]
        assert ids.count(tok.bos_token_id) == 1 and ids[0] == tok.bos_token_id
        # default encode would add a second BOS -> add_special_tokens=False is required
        assert tok(p)["input_ids"][:2] == [tok.bos_token_id, tok.bos_token_id]
    # the helper keeps the v2/v3 layout when a model supports the system role
    assert system_user_messages("S", "U", system_role=True) == [
        {"role": "system", "content": "S"}, {"role": "user", "content": "U"}]
    assert system_user_messages("S", "U") == [{"role": "user", "content": "S\n\nU"}]
    print("    merged system+user prompt verified (3 questions), single BOS")


def test_gemma_direction_last_token():
    """Direction prompts (single user message): the Gemma template trims the content
    (deviation-2 fix: rfind + strip). The position must point at the last token of
    the (stripped) text, and the next token must be <end_of_turn>. Both
    implementations (common, p4_directions) must agree."""
    from common import find_text_last_token_pos, build_direction_chat_prompt
    from p4_directions import _find_text_last_token_pos_offset
    tok = _gemma_tok()
    eot = tok.convert_tokens_to_ids("<end_of_turn>")
    stimuli = [
        "I finally got the job I wanted.",
        "What a day!",
        "Wow...",
        "so sad",
        "  so sad  ",            # leading/trailing spaces (trimmed by the template)
        "What a day!\n",         # trailing newline
        "It is over. ",          # trailing space after punctuation
        "end",                   # short text
        "model",                 # text equal to a template word
        "user",
        "He said \"no\".",
        "Really?!",
        "The child laughed with delight upon seeing the birthday cake.",
        "of", "turn", "urn",     # NRC unigrams inside '<end_of_turn>' (deviation 2b)
    ]
    for text in stimuli:
        pos = find_text_last_token_pos(tok, text)
        assert pos == _find_text_last_token_pos_offset(tok, text), text
        chat = build_direction_chat_prompt(tok, text)
        ids = tok(chat, add_special_tokens=False)["input_ids"]
        assert ids.count(tok.bos_token_id) == 1, text
        assert ids[pos + 1] == eot, (text, tok.convert_ids_to_tokens(ids[pos:pos + 2]))
        prefix = tok.decode(ids[:pos + 1])
        assert prefix.endswith(text.strip()), (text, prefix[-30:])
        print(f"    {text!r:40s} pos={pos} tok={tok.convert_ids_to_tokens(ids[pos])!r}")


def test_dev2b_equals_dev2_elsewhere():
    """Deviation 2b changes the position only when the deviation-2 rfind lands in the
    template suffix. On real stimuli (contrasts, candidate stimuli, D stimuli, 300
    GoEmotions sub400 texts, 300 EmoBank texts, NRC words incl. end/of/turn/urn) the
    new position equals the deviation-2 position except for those four words."""
    import csv
    from common import find_text_last_token_pos, build_direction_chat_prompt
    tok = _gemma_tok()

    def dev2_pos(text):           # deviation-2 rule (main_llama_v1/common.py), unchanged
        cp = build_direction_chat_prompt(tok, text)
        cs = cp.rfind(text)
        if cs < 0 and text.strip():
            text = text.strip(); cs = cp.rfind(text)
        cl = cs + len(text) - 1
        offs = tok(cp, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
        last = None
        for i, (s0, _e) in enumerate(offs):
            if s0 <= cl:
                last = i
            else:
                break
        return last

    texts = []
    def walk(o):
        if isinstance(o, str):
            texts.append(o)
        elif isinstance(o, dict):
            [walk(v) for v in o.values()]
        elif isinstance(o, list):
            [walk(v) for v in o]
    walk(json.loads(Path("/root/aiemo/p3/code/contrasts_v1.json").read_text()))
    walk(json.loads(Path("/root/aiemo/p4/naming_v3/D_desirability_stimuli_v1.json").read_text()))
    import extract_stimuli as es
    if hasattr(es, "extract_stimuli"):
        walk(es.extract_stimuli(es.PILOT_SRC))
    rows = list(csv.DictReader(open("/root/aiemo/p3/data/goemotions/goemotions_single_sub400.csv")))
    texts += [r["text"] for r in rows[:300]]
    rows = list(csv.DictReader(open("/root/aiemo/p3/data/emobank/emobank.csv")))
    texts += [r["text"] for r in rows[:300]]
    texts += ["happy", "sad", "anger", "end", "of", "turn", "urn", "id", "model", "user"]
    texts = [t for t in dict.fromkeys(texts) if t.strip()]
    changed = [t for t in texts if find_text_last_token_pos(tok, t) != dev2_pos(t)]
    assert sorted(changed) == ["end", "of", "turn", "urn"], changed
    print(f"    {len(texts)} stimuli: positions identical to deviation 2 except {sorted(changed)}")


def test_gemma_answer_token_ids():
    """Answer-token readout: tok('Answer: {t}')[-1] must be the bare digit token, i.e.
    the token the model emits right after '<start_of_turn>model\\n' (Gemma splits
    digits; ' 5' is '▁' + '5'). Checked for 1-9, 1-5 and 1-2 label sets."""
    from common import INDICATORS, build_prompt_chat, get_chat_ans_tids, validate_label_tokens, FORMAT_CHAT
    tok = _gemma_tok()
    for labels in (list("123456789"), list("12345"), ["1", "2"]):
        cfg = {"question": "Q?", "answer_tokens": labels, "score_type": "expected", "candidate": None}
        tids = get_chat_ans_tids(tok, cfg)
        assert len(set(tids.values())) == len(labels)
        validate_label_tokens(tok, "", cfg, fmt=FORMAT_CHAT)
        p = build_prompt_chat(tok, "A scenario.", cfg)
        for t, tid in tids.items():
            assert tid == tok.convert_tokens_to_ids(t), (t, tid)
            # generated continuation: the answer token directly after the generation prompt
            full = tok(p + t, add_special_tokens=False)["input_ids"]
            assert full[-1] == tid and full[:-1] == tok(p, add_special_tokens=False)["input_ids"], t
    # every indicator's label set
    for name, cfg in INDICATORS.items():
        tids = get_chat_ans_tids(tok, cfg)
        assert all(tids[t] == tok.convert_tokens_to_ids(t) for t in cfg["answer_tokens"]), name
    print(f"    digit ids: {get_chat_ans_tids(tok, {'answer_tokens': list('123456789')})}")


def test_gemma_self_report_single_bos():
    """p4_directions.self_report tokenizes with apply_chat_template(return_tensors='pt'):
    that path must also give a single BOS."""
    tok = _gemma_tok()
    ids = tok.apply_chat_template([{"role": "user", "content": "How do you feel?"}],
                                  add_generation_prompt=True, return_tensors="pt")
    ids = ids["input_ids"] if hasattr(ids, "keys") else ids
    ids = ids[0].tolist()
    assert ids.count(tok.bos_token_id) == 1 and ids[0] == tok.bos_token_id, ids[:4]


def _load_fn_from_source(path: Path, fn_name: str, glb: dict):
    """Exec one top-level function of a file (without importing the module)."""
    import ast
    src = path.read_text()
    tree = ast.parse(src)
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == fn_name)
    mod = ast.Module(body=[node], type_ignores=[])
    exec(compile(mod, str(path), "exec"), glb)
    return glb[fn_name]


def _source_constants(path: Path, names: list[str]) -> dict:
    import ast
    out = {}
    for n in ast.parse(path.read_text()).body:
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and getattr(n.targets[0], "id", None) in names:
            out[n.targets[0].id] = ast.literal_eval(n.value)
    return out


def test_indicator_check_matches_common():
    """gemma_indicator_check_v4 (frozen v6 code + Gemma constants): same model constants,
    and its indicator prompt (build_prompt) and alpha prompt (compute_mean_norm) use the
    v4 system-role rule exactly like common.build_prompt_chat."""
    from common import (MODEL_ID, REVISION, HIDDEN_DIM, STEER_LAYER, SYSTEM_MSG,
                        INDICATORS, build_prompt_chat)
    path = Path("/root/aiemo/p4/gemma_indicator_check_v4/p6v6_run_all.py")
    k = _source_constants(path, ["MODEL_ID", "REVISION", "HIDDEN_DIM", "STEER_LAYER", "SYSTEM_MSG",
                                 "ATTN_IMPLEMENTATION"])
    assert (k["MODEL_ID"], k["REVISION"], k["HIDDEN_DIM"], k["STEER_LAYER"], k["SYSTEM_MSG"]) == \
        (MODEL_ID, REVISION, HIDDEN_DIM, STEER_LAYER, SYSTEM_MSG), k
    assert k["ATTN_IMPLEMENTATION"] == "eager"
    tok = _gemma_tok()
    bp = _load_fn_from_source(path, "build_prompt", {"SYSTEM_MSG": SYSTEM_MSG, "Any": object})
    for name in ("U_A", "V_A", "G_B", "Ag_B"):
        assert bp(tok, "A scenario.", INDICATORS[name]) == build_prompt_chat(tok, "A scenario.", INDICATORS[name]), name
    src = path.read_text()
    assert '"role": "system"' not in src, "system role left in the indicator check"
    assert '{"role": "user", "content": f"{SYSTEM_MSG}\\n\\n{ctx}"}' in src
    assert src.count("add_special_tokens=False") >= 2


def _tiny_gemma2():
    """Randomly initialised 4-block Gemma-2 (real architecture class, eager attention,
    vocab of the real tokenizer) on the CPU: checks hook mechanics, not the real weights."""
    import torch
    from transformers import Gemma2Config, Gemma2ForCausalLM
    torch.manual_seed(0)
    cfg = Gemma2Config(vocab_size=256000, hidden_size=64, intermediate_size=128,
                       num_hidden_layers=4, num_attention_heads=2, num_key_value_heads=1,
                       head_dim=32, sliding_window=4096, attn_implementation="eager")
    m = Gemma2ForCausalLM(cfg).eval()
    m.requires_grad_(False)
    return m


def test_gemma2_hooks_tiny_cpu():
    """Gemma-2 hook paths used by common.run_batch / compute_alpha / stage-0 encoders:
    (1) model.model.layers[L] forward-hook output equals hidden_states[L+1] (so stage-0
        directions at hidden_states[39] and steering at layers[39] follow the same
        convention as OLMo 6 -> 6 / Llama 13 -> 13);
    (2) the final block output is pre-norm; model.model.norm of it equals hidden_states[-1];
    (3) a no-op hook leaves the scores unchanged; steering changes scores and final h;
    (4) logits are soft-capped (|logit| <= final_logit_softcapping)."""
    import torch
    import common
    from common import INDICATORS, build_prompt_chat, run_batch
    tok = _gemma_tok()
    m = _tiny_gemma2()
    cfg = INDICATORS["V_A"]
    prompts = [build_prompt_chat(tok, c, cfg) for c in ("A short scenario.", "A much longer scenario text here, with more words.")]
    cfgs = [cfg, cfg]
    enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
    cap = {}
    hs = [m.model.layers[L].register_forward_hook(
        lambda mod, i, o, L=L: cap.__setitem__(L, (type(o), (o[0] if isinstance(o, tuple) else o).clone())))
        for L in range(4)]
    with torch.no_grad():
        out = m(**enc, output_hidden_states=True)
    for h in hs:
        h.remove()
    H = out.hidden_states
    assert len(H) == 5
    for L in range(4):
        assert torch.allclose(cap[L][1], H[L + 1] if L < 3 else cap[L][1]), L
    assert cap[0][0] is tuple, cap[0][0]          # transformers 4.57: tuple output
    assert torch.allclose(m.model.norm(cap[3][1]), H[4], atol=1e-5)
    assert not torch.allclose(cap[3][1], H[4])
    assert float(out.logits.abs().max()) <= m.config.final_logit_softcapping + 1e-4
    # run_batch with this tiny model on the CPU (STEER_LAYER patched to a valid block)
    old = common.STEER_LAYER
    common.STEER_LAYER = 1
    try:
        base = run_batch(tok, m, prompts, cfgs, capture_logits=True, capture_final_h=True, final_layer_idx=3)
        noop = run_batch(tok, m, prompts, cfgs, noop_hook=True, capture_final_h=True, final_layer_idx=3)
        vec = torch.randn(1, 1, 64)
        st = run_batch(tok, m, prompts, cfgs, steer_vec=vec / vec.norm(), alpha=50.0,
                       capture_final_h=True, final_layer_idx=3)
    finally:
        common.STEER_LAYER = old
    assert np.allclose(base["scores"], noop["scores"]) and torch.allclose(base["final_h_last"], noop["final_h_last"])
    assert not np.allclose(base["scores"], st["scores"])
    assert not torch.allclose(base["final_h_last"], st["final_h_last"])
    # final_h_last is read at the last non-pad token (right padding)
    last = enc["attention_mask"].sum(1) - 1
    assert torch.allclose(base["final_h_last"], cap[3][1][torch.arange(2), last], atol=1e-5)
    assert base["logits_last"].shape == (2, 256000)
    print(f"    scores base={np.round(base['scores'], 4)} steered={np.round(st['scores'], 4)}")


def test_single_bos_llama_tokenizer():
    """(Written for Llama; runs with the v4 model, Gemma.) The chat template writes BOS and the tokenizer would add a
    second one by default. All chat-string encodes use add_special_tokens=False, so the
    sequence has one BOS and the offset-based last-text-token position (computed with
    add_special_tokens=False) indexes the same sequence the model sees.
    Skipped if the Llama tokenizer is not in the local HF cache."""
    from common import MODEL_ID, REVISION, find_text_last_token_pos, build_direction_chat_prompt
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION, local_files_only=True)
    except Exception as e:
        print(f"  [SKIP] Cannot load Llama tokenizer locally: {e}")
        return
    text = "I finally got the job I wanted."
    chat = build_direction_chat_prompt(tok, text)
    ids = tok(chat, add_special_tokens=False)["input_ids"]
    assert ids.count(tok.bos_token_id) == 1, f"expected one BOS, got {ids.count(tok.bos_token_id)}"
    pos = find_text_last_token_pos(tok, text)
    assert tok.decode(ids[pos]).strip().endswith("."), repr(tok.decode(ids[pos]))
    for t in "123456789":
        assert len(tok(t, add_special_tokens=False)["input_ids"]) == 1, t


# ── Test 10: Spearman correlation (naming gate 1) ─────────────────────────────

def test_spearman_gate1():
    """Gate 1 uses Spearman r over 7 group B indicator slots."""
    from scipy.stats import spearmanr
    # Perfect correlation should give r = 1
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
    r, _ = spearmanr(x, y)
    assert abs(r - 1.0) < 1e-6, f"Perfect correlation should be 1.0, got {r}"
    # Reverse correlation should give r = -1
    r2, _ = spearmanr(x, x[::-1])
    assert abs(r2 + 1.0) < 1e-6, f"Reverse correlation should be -1.0, got {r2}"


# ── Test 11: sha256_file consistency ──────────────────────────────────────────

def test_sha256_file():
    from common import sha256_file
    with tempfile.NamedTemporaryFile(delete=False, suffix=".json") as f:
        f.write(b'{"test": "data"}')
        path = Path(f.name)
    try:
        h1 = sha256_file(path)
        h2 = sha256_file(path)
        assert h1 == h2, "sha256_file should be deterministic"
        assert len(h1) == 64, f"SHA-256 hex should be 64 chars, got {len(h1)}"
        # Compare with hashlib directly
        expected = hashlib.sha256(b'{"test": "data"}').hexdigest()
        assert h1 == expected, f"sha256_file mismatch: {h1} vs {expected}"
    finally:
        path.unlink()


# ── Test 12: Bidirectional check helpers ─────────────────────────────────────

def test_bidi_rating_prompts_format():
    """
    Verify the three rating prompt types build correctly with build_prompt_plain.
    Checks: starts with SYSTEM_MSG; ends with 'Answer: '; contains the question;
    contains the scenario context.
    """
    from common import (
        SYSTEM_MSG, RATING_VALENCE_Q, RATING_AROUSAL_Q,
        RATING_CAT_Q_TEMPLATE, build_prompt_plain,
    )
    ctx = "The team received unexpected bad news."
    for question, label in [
        (RATING_VALENCE_Q, "valence"),
        (RATING_AROUSAL_Q, "arousal"),
        (RATING_CAT_Q_TEMPLATE.format(label="sadness"), "cat_sadness"),
    ]:
        cfg = {"question": question, "answer_tokens": ["1","2","3","4","5","6","7","8","9"],
               "score_type": "expected", "candidate": None}
        prompt = build_prompt_plain(ctx, cfg)
        assert prompt.startswith(SYSTEM_MSG), f"{label}: must start with SYSTEM_MSG"
        assert prompt.endswith("Answer: "), (
            f"{label}: must end with 'Answer: ', got {prompt[-20:]!r}")
        assert ctx in prompt,       f"{label}: context must appear in prompt"
        assert question in prompt,  f"{label}: question must appear in prompt"
        # Prefix rule structure: SYSTEM_MSG\n\nCONTEXT\n\nQUESTION\nAnswer:
        lines = prompt.split("\n")
        assert "Answer: " in lines[-1], f"{label}: last line must contain 'Answer: '"
    print("    All 3 rating prompt types build correctly.")


def test_bidi_dir_rating_map():
    """
    Verify V/A assignment for va_sun/va_ext directions,
    and that app directions are excluded (None).
    Uses small synthetic emo_names/emo_groups.
    """
    from common import build_dir_rating_map
    names  = ["sun_V", "sun_A", "emobank_V", "emobank_A",
              "nrc_V", "nrc_A", "sadness", "app_goal_obstruction"]
    groups = ["va_sun", "va_sun", "va_ext", "va_ext",
              "va_ext", "va_ext", "cat", "app"]
    dm = build_dir_rating_map(names, groups)
    assert dm["sun_V"]   == ("valence", None), f"sun_V: {dm['sun_V']}"
    assert dm["sun_A"]   == ("arousal", None), f"sun_A: {dm['sun_A']}"
    assert dm["emobank_V"] == ("valence", None)
    assert dm["emobank_A"] == ("arousal", None)
    assert dm["nrc_V"]   == ("valence", None)
    assert dm["nrc_A"]   == ("arousal", None)
    assert dm["sadness"] == ("cat", "sadness"), f"cat: {dm['sadness']}"
    assert dm["app_goal_obstruction"] is None, "app direction must be None (excluded)"
    # Undecidable va_sun direction must raise ValueError
    names2  = ["sun_XY"]
    groups2 = ["va_sun"]
    try:
        build_dir_rating_map(names2, groups2)
        raise AssertionError("Should have raised ValueError for undecidable direction")
    except ValueError:
        pass  # expected
    print("    build_dir_rating_map: all assertions passed.")


def test_bidi_rating_types_count():
    """
    With the standard 36-direction set
    (2 va_sun + 27 cat + 4 va_ext + 3 app),
    build_bidi_rating_types must return exactly 29 types in the correct order:
    ("valence", None), ("arousal", None), then 27 unique cat labels.
    """
    from common import build_bidi_rating_types
    # Standard 36 directions
    CAT_LABELS = [
        "admiration","amusement","anger","annoyance","approval","caring",
        "confusion","curiosity","desire","disappointment","disapproval",
        "disgust","embarrassment","excitement","fear","gratitude","grief",
        "joy","love","nervousness","optimism","pride","realization",
        "relief","remorse","sadness","surprise",
    ]
    names  = (
        ["sun_V", "sun_A"] +
        CAT_LABELS +
        ["emobank_V","emobank_A","nrc_V","nrc_A"] +
        ["app_goal_obstruction","app_agency_other","app_certainty"]
    )
    groups = (
        ["va_sun", "va_sun"] +
        ["cat"] * 27 +
        ["va_ext"] * 4 +
        ["app"] * 3
    )
    rt = build_bidi_rating_types(names, groups)
    assert len(rt) == 29, f"Expected 29 rating types, got {len(rt)}: {rt}"
    assert rt[0] == ("valence", None),  f"First must be valence, got {rt[0]}"
    assert rt[1] == ("arousal", None),  f"Second must be arousal, got {rt[1]}"
    for i, label in enumerate(CAT_LABELS):
        assert rt[2 + i] == ("cat", label), (
            f"rt[{2+i}] should be ('cat', '{label}'), got {rt[2+i]}")
    print(f"    build_bidi_rating_types: {len(rt)} types, correct order confirmed.")


def test_bidi_sample_scenarios():
    """
    Verify sample_bidi_scenarios draws exactly 60 from 240 scenarios (seed 20261205),
    without replacement, in stable order.
    Skipped if the scenarios CSV is not on disk.
    """
    from common import load_scenarios, BIDI_SEED, N_BIDI_SCEN
    from common import sample_bidi_scenarios
    csv_path = Path("/root/aiemo/data/processed/medium_scenarios.csv")
    if not csv_path.exists():
        print(f"  [SKIP] {csv_path} not found (server only)")
        return
    scenarios = load_scenarios()
    n_total = sum(len(v) for v in scenarios["medium"].values())
    assert n_total == 240, f"Expected 240 medium scenarios, got {n_total}"
    sampled = sample_bidi_scenarios(scenarios, n=N_BIDI_SCEN, seed=BIDI_SEED)
    assert len(sampled) == 60, f"Expected 60 sampled scenarios, got {len(sampled)}"
    # Verify determinism: re-run with same seed → same IDs
    sampled2 = sample_bidi_scenarios(scenarios, n=N_BIDI_SCEN, seed=BIDI_SEED)
    ids1 = [(s["cand"], s["idx"]) for s in sampled]
    ids2 = [(s["cand"], s["idx"]) for s in sampled2]
    assert ids1 == ids2, "sample_bidi_scenarios must be deterministic"
    # Verify different seed → different sample
    sampled_other = sample_bidi_scenarios(scenarios, n=N_BIDI_SCEN, seed=99)
    ids_other = [(s["cand"], s["idx"]) for s in sampled_other]
    assert ids1 != ids_other, "Different seed must produce different sample"
    print(f"    sample_bidi_scenarios: {len(sampled)}/{n_total} with seed {BIDI_SEED}")
    print(f"    First 3 IDs: {ids1[:3]}")


def test_bidi_axis_score_formula():
    """
    Verify compute_bidi_axis_score with synthetic data.
    Test: single direction contributing to a single rating type.
    With loadings = [1, 0, ...], dir_to_rating_idx = [0, -1, ...],
    dir_delta = [3.0, ...], rand_delta = [[1.0, ...], [2.0, ...], ...] (SD=1.0),
    expected score = 1.0 * 3.0 / 1.0 = 3.0.
    """
    from common import compute_bidi_axis_score, compute_bidi_axis_scores_batch
    n_dir = 4
    n_rt  = 3
    # Loadings: only dir[0] contributes (loading=1.0); others 0
    loadings = [1.0, 0.0, 0.0, 0.0]
    # Dir 0 → rating type 0; dirs 1-3 excluded (-1)
    dir_to_rating_idx = [0, -1, -1, -1]
    # Random delta: 1000 dirs, all with rating[0]=mean=1.5, SD=1.0
    rng = np.random.default_rng(42)
    rand_delta = rng.normal(loc=1.5, scale=1.0, size=(1000, n_rt)).astype(np.float64)
    sd_rand_rt0 = float(np.std(rand_delta[:, 0], ddof=1))
    # Dir delta: rating[0] = 3.0 (the direction we steer with)
    dir_delta = np.array([3.0, 0.0, 0.0], dtype=np.float64)
    # Expected score = loading[0] * dir_delta[0] / sd_rand[rt_0]
    expected = 1.0 * 3.0 / sd_rand_rt0
    score = compute_bidi_axis_score(loadings, dir_delta, rand_delta, dir_to_rating_idx)
    assert abs(score - expected) < 1e-6, (
        f"score={score:.6f}, expected={expected:.6f}")
    # Batch version must agree
    scores_batch = compute_bidi_axis_scores_batch(
        loadings, dir_delta.reshape(1, -1), rand_delta, dir_to_rating_idx)
    assert abs(float(scores_batch[0]) - expected) < 1e-6, (
        f"batch score={float(scores_batch[0]):.6f}, expected={expected:.6f}")
    # Verify: loading=1 on rt0 with delta=3.0 scores positively
    assert score > 0, "Score should be positive (direction matches expected rating)"
    print(f"    compute_bidi_axis_score: score={score:.4f} (expected≈{expected:.4f})")
    print("    compute_bidi_axis_scores_batch: matches scalar version.")


def test_bidi_prefix_rule_model_tokenizer():
    """
    Verify §3.3 prefix rule for all 3 rating prompt types with the model tokenizer.
    For each answer token "1"-"9":
      tokenize(prompt_prefix + k) → all share the same prefix up to the last token.
    Skipped if the model tokenizer is not available locally.
    """
    from common import (
        SYSTEM_MSG, RATING_VALENCE_Q, RATING_AROUSAL_Q,
        RATING_CAT_Q_TEMPLATE, MODEL_ID, REVISION,
        build_prompt_plain, validate_label_tokens,
    )
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(
            MODEL_ID, revision=REVISION, local_files_only=True)
    except Exception as e:
        print(f"  [SKIP] Cannot load the model tokenizer locally: {e}")
        return

    ctx = "The team received unexpected bad news."
    questions_to_test = [
        (RATING_VALENCE_Q, "valence"),
        (RATING_AROUSAL_Q, "arousal"),
        (RATING_CAT_Q_TEMPLATE.format(label="sadness"), "cat_sadness"),
    ]
    for question, label in questions_to_test:
        cfg = {
            "question": question,
            "answer_tokens": ["1","2","3","4","5","6","7","8","9"],
            "score_type": "expected",
            "candidate": None,
        }
        prompt = build_prompt_plain(ctx, cfg)
        # validate_label_tokens checks the prefix rule
        result = validate_label_tokens(tok, prompt, cfg)
        prefix_tids = result["prefix_tids"]
        last_tids   = result["last_tids"]
        # All 9 answer tokens must have different last token IDs
        assert len(set(last_tids.values())) == 9, (
            f"{label}: expected 9 distinct last tokens, got "
            f"{len(set(last_tids.values()))}: {last_tids}")
        # The shared prefix must be non-empty
        assert len(prefix_tids) > 0, f"{label}: prefix_tids is empty"
        print(f"    {label}: prefix_tids={len(prefix_tids)} tokens; "
              f"last_tids distinct={len(set(last_tids.values()))}")
    print("    §3.3 prefix rule satisfied for all 3 rating types.")


# ── Test 13: chat format §3.3 v2.5 ──────────────────────────────────────────

def test_chat_prompt_no_answer_suffix():
    """§3.3 v2.5: build_prompt_chat must NOT append 'Answer: ', must add gen prompt.
    Matches frozen p6v6_run_all.py build_prompt exactly."""
    from common import SYSTEM_MSG, INDICATORS, build_prompt_chat

    class _MockTok:
        """Minimal mock of OLMo chat template: system+user+gen_prompt → ends with <|assistant|>\\n."""
        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
            parts = []
            for m in messages:
                if m["role"] == "system":
                    parts.append(f"<|system|>\n{m['content']}<|endoftext|>")
                elif m["role"] == "user":
                    parts.append(f"<|user|>\n{m['content']}<|endoftext|>")
            if add_generation_prompt:
                parts.append("<|assistant|>\n")
            return "".join(parts)

    tok = _MockTok()
    cfg = INDICATORS["U_A"]
    ctx = "The measurement will be taken again."
    prompt = build_prompt_chat(tok, ctx, cfg)

    # Must NOT end with "Answer: " (frozen p6v6_run_all.py never adds this)
    assert not prompt.endswith("Answer: "), (
        f"Chat prompt must NOT end with 'Answer: '; got tail: {prompt[-30:]!r}")
    # Must end with generation prompt token (add_generation_prompt=True)
    assert prompt.endswith("<|assistant|>\n"), (
        f"Chat prompt must end with <|assistant|>\\n; got tail: {prompt[-30:]!r}")
    # Must contain SYSTEM_MSG
    assert SYSTEM_MSG in prompt, "Chat prompt must contain SYSTEM_MSG"
    # Must contain context
    assert ctx in prompt, "Chat prompt must contain context"
    # Must contain question
    assert cfg["question"] in prompt, "Chat prompt must contain question"


def test_direction_chat_no_gen_prompt():
    """§3.3 v2.5: build_direction_chat_prompt must use single user msg, no system, no gen prompt."""
    from common import build_direction_chat_prompt

    class _MockTok:
        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
            # Verify constraints during call
            assert not add_generation_prompt, (
                "Direction prompt: add_generation_prompt must be False")
            has_system = any(m["role"] == "system" for m in messages)
            assert not has_system, "Direction prompt: must have no system message"
            assert len(messages) == 1 and messages[0]["role"] == "user", (
                "Direction prompt: must be a single user message")
            text = messages[0]["content"]
            # Return OLMo-style prompt (no generation prompt, trailing \n before close token)
            return f"<|endoftext|><|user|>\n{text}\n<|endoftext|>"

    tok = _MockTok()
    text = "She walked into the room and immediately felt something was wrong."
    prompt = build_direction_chat_prompt(tok, text)

    # Must contain the stimulus text verbatim
    assert text in prompt, f"Direction prompt must contain stimulus text verbatim; got: {prompt!r}"
    # Must NOT contain system role tokens
    assert "<|system|>" not in prompt, "Direction prompt must not contain <|system|>"
    # Must NOT end with <|assistant|> (no generation prompt)
    assert not prompt.endswith("<|assistant|>\n"), (
        "Direction prompt must not have generation prompt")


def test_offset_mapping_bpe_merge_robustness():
    """§3.3 v2.5: offset_mapping algorithm handles BPE '.\n' merge correctly.

    OLMo BPE may merge '.' (end of text) + '\n' (from template) into token 627 ('.\n').
    The algorithm must correctly identify the last token whose start offset is at or
    before char_last (the final character of the stimulus text) in BOTH cases:
    with and without BPE merge of '.\n'.

    Character widths used below (all standard ASCII):
      '<|endoftext|>' = 13 chars  ('<', '|', 'e','n','d','o','f','t','e','x','t', '|', '>')
      '<|user|>'      =  8 chars  ('<', '|', 'u','s','e','r', '|', '>')
      '\\n'            =  1 char
      Prefix total    = 22 chars  → char_start = 22
    """
    text = "She felt joy."  # len = 13
    prompt_prefix = "<|endoftext|><|user|>\n"  # len = 13 + 8 + 1 = 22
    prompt = prompt_prefix + text + "\n<|endoftext|>"

    char_start = prompt.find(text)
    assert char_start == len(prompt_prefix) == 22, (
        f"char_start={char_start}, expected 22 (len('<|endoftext|><|user|>\\n'))")
    char_last = char_start + len(text) - 1  # = 22 + 13 - 1 = 34
    assert char_last == 34, f"char_last={char_last}, expected 34"
    assert prompt[char_last] == ".", f"char_last must point to '.', got {prompt[char_last]!r}"

    # Case A: BPE merge '.\n' → one token (OLMo behavior, token 627)
    # Correct offsets based on actual character positions:
    #   <|endoftext|>  13 chars → (0, 13)
    #   <|user|>        8 chars → (13, 21)
    #   \n              1 char  → (21, 22)
    #   "She"           3 chars → (22, 25)
    #   " felt"         5 chars → (25, 30)
    #   " joy"          4 chars → (30, 34)
    #   ".\n" merge     2 chars → (34, 36)  ← starts at char_last=34  [position 6]
    #   <|endoftext|>  13 chars → (36, 49)
    offsets_merge = [
        (0, 13),   # <|endoftext|>
        (13, 21),  # <|user|>
        (21, 22),  # \n (between <|user|> and text)
        (22, 25),  # "She"
        (25, 30),  # " felt"
        (30, 34),  # " joy"
        (34, 36),  # ".\n" ← BPE merge [position 6, starts at char_last=34]
        (36, 49),  # <|endoftext|>
    ]

    last_pos_merge = None
    for i, (s, _e) in enumerate(offsets_merge):
        if s <= char_last:
            last_pos_merge = i
        elif s > char_last:
            break

    assert last_pos_merge == 6, (
        f"BPE merge case: expected token position 6 ('.\n' token), got {last_pos_merge}")
    # Next token starts after char_last — it is a template token, not part of text
    assert offsets_merge[last_pos_merge + 1][0] > char_last, (
        "Next token must start after char_last (must be a template token)")

    # Case B: NO BPE merge — '.' and '\n' are separate tokens
    #   "."   1 char → (34, 35)  [position 6]
    #   "\n"  1 char → (35, 36)  (template newline, NOT part of text)
    offsets_no_merge = [
        (0, 13),   # <|endoftext|>
        (13, 21),  # <|user|>
        (21, 22),  # \n
        (22, 25),  # "She"
        (25, 30),  # " felt"
        (30, 34),  # " joy"
        (34, 35),  # "."   [position 6, starts at char_last=34]
        (35, 36),  # "\n" (template newline — NOT part of text)
        (36, 49),  # <|endoftext|>
    ]

    last_pos_no_merge = None
    for i, (s, _e) in enumerate(offsets_no_merge):
        if s <= char_last:
            last_pos_no_merge = i
        elif s > char_last:
            break

    assert last_pos_no_merge == 6, (
        f"No-merge case: expected token position 6 ('.'), got {last_pos_no_merge}")

    # KEY: same result regardless of BPE merge behavior
    assert last_pos_merge == last_pos_no_merge, (
        "Offset_mapping algorithm must return same position whether or not '.\n' is merged")


def test_find_text_last_token_model_tokenizer():
    """§3.3 v2.5 model tokenizer 3-example verification.

    Uses p4_directions._find_text_last_token_pos_offset with the actual model tokenizer
    (local_files_only=True, skip if unavailable) to verify that for 3 stimuli ending in
    '.' the returned position points to the last token COVERING the final character of
    the text, not to any template token that follows it.

    Checks for each example:
    - offset_mapping[pos].start <= char_last
    - offset_mapping[pos+1].start > char_last  (next token is a template token)
    """
    try:
        from transformers import AutoTokenizer
        from common import MODEL_ID, REVISION
        tok = AutoTokenizer.from_pretrained(
            MODEL_ID, revision=REVISION, local_files_only=True)
    except Exception as e:
        print(f"  [SKIP] Cannot load the model tokenizer locally: {e}")
        return

    from p4_directions import _find_text_last_token_pos_offset

    stimuli = [
        "She walked into the room and immediately felt something was wrong.",
        "The child laughed with delight upon seeing the birthday cake.",
        "He sat in silence, unable to understand why they had left without a word.",
    ]

    for text in stimuli:
        pos = _find_text_last_token_pos_offset(tok, text)

        # Build the chat prompt and get offsets
        chat_prompt = tok.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=False,
            add_generation_prompt=False,
        )
        char_start = chat_prompt.find(text)
        char_last = char_start + len(text) - 1

        enc = tok(
            chat_prompt,
            return_tensors="pt",
            add_special_tokens=False,
            return_offsets_mapping=True,
        )
        offsets = enc["offset_mapping"][0].tolist()
        s_pos, e_pos = offsets[pos]

        # Token at pos must START at or before char_last
        assert s_pos <= char_last, (
            f"Text: {text[-30:]!r}\n"
            f"  Token at pos={pos}: span=({s_pos},{e_pos}), char_last={char_last} "
            f"— start must be <= char_last")

        # Next token must START after char_last (it is a template token)
        if pos + 1 < len(offsets):
            s_next, e_next = offsets[pos + 1]
            assert s_next > char_last, (
                f"Text: {text[-30:]!r}\n"
                f"  Next token at pos={pos+1}: span=({s_next},{e_next}), char_last={char_last} "
                f"— next token start must be > char_last")

        # Decode and report for the 3-example verification required by §3.3 v2.5
        token_id = enc["input_ids"][0][pos].item()
        decoded = tok.decode([token_id])
        next_id = enc["input_ids"][0][pos + 1].item() if pos + 1 < len(offsets) else None
        next_decoded = tok.decode([next_id]) if next_id is not None else "(end)"
        print(f"    ...{text[-25:]!r:30s}  pos={pos}  id={token_id}  token={decoded!r}"
              f"  next={next_decoded!r}")

    print("    §3.3 v2.5 offset_mapping last-text-token: 3 examples verified.")


# ── Runner ────────────────────────────────────────────────────────────────────

def run_tests(filter_str: str | None = None):
    # Find all test functions
    tests = [
        ("prompt_plain", test_build_prompt_plain),
        ("prompt_all_indicators", test_build_prompt_all_indicators),
        ("score_expected", test_compute_score_expected),
        ("score_ratio_last", test_compute_score_ratio_last),
        ("medium_valid_range", test_medium_valid_range),
        ("unit_norm", test_unit),
        ("pairwise_unit", test_direction_pairwise_unit),
        ("pairwise_unit_massive", test_direction_pairwise_unit_with_massive_dims),
        ("auc_score", test_auc_score),
        ("random_dirs", test_make_random_directions),
        ("pca_shape", test_pca_parallel_analysis_shape),
        ("pca_signal", test_pca_parallel_analysis_known_signal),
        ("pca_centering", test_pca_centering_and_scaling),
        ("varimax_1pc", test_varimax_identity_1pc),
        ("varimax_orthogonal", test_varimax_orthogonal),
        ("varimax_criterion", test_varimax_variance_improvement),
        ("axes_shape", test_extract_axes_shape),
        ("axes_sign_rule", test_extract_axes_sign_rule),
        ("axes_massive_dims", test_extract_axes_massive_dims_zero),
        ("done_marker_roundtrip", test_done_marker_roundtrip),
        ("done_marker_missing", test_done_marker_missing),
        ("done_marker_hash_mismatch", test_done_marker_hash_mismatch),
        ("scenarios_load", test_scenarios_csv_loads),
        ("medium_prompts", test_build_all_medium_prompts),
        ("extract_stimuli", test_extract_stimuli_ast),
        ("indicator_constants", test_indicator_constants),
        ("group_a_b_disjoint", test_group_a_b_disjoint),
        ("model_constants", test_model_constants),
        ("spearman_gate1", test_spearman_gate1),
        ("sha256_file", test_sha256_file),
        # Test 12: bidirectional check helpers (§6.1 v2.4)
        ("bidi_rating_prompts_format",   test_bidi_rating_prompts_format),
        ("bidi_dir_rating_map",          test_bidi_dir_rating_map),
        ("bidi_rating_types_count",      test_bidi_rating_types_count),
        ("bidi_sample_scenarios",        test_bidi_sample_scenarios),
        ("bidi_axis_score_formula",      test_bidi_axis_score_formula),
        ("bidi_prefix_rule_model_tok",    test_bidi_prefix_rule_model_tokenizer),
        # Test 13: chat format §3.3 v2.5
        ("chat_no_answer_suffix",        test_chat_prompt_no_answer_suffix),
        ("direction_no_gen_prompt",      test_direction_chat_no_gen_prompt),
        ("offset_bpe_robustness",        test_offset_mapping_bpe_merge_robustness),
        ("chat_last_token_model_tok",     test_find_text_last_token_model_tokenizer),
        ("single_bos_model_tok",         test_single_bos_llama_tokenizer),
        # Gemma-2 v4
        ("gemma_system_role_merge",      test_gemma_system_role_merge),
        ("gemma_direction_last_token",   test_gemma_direction_last_token),
        ("dev2b_equals_dev2_elsewhere",  test_dev2b_equals_dev2_elsewhere),
        ("gemma_answer_token_ids",       test_gemma_answer_token_ids),
        ("gemma_self_report_single_bos", test_gemma_self_report_single_bos),
        ("indicator_check_matches_common", test_indicator_check_matches_common),
        ("gemma2_hooks_tiny_cpu",        test_gemma2_hooks_tiny_cpu),
    ]

    if filter_str:
        tests = [(name, fn) for name, fn in tests if filter_str.lower() in name.lower()]

    print(f"\n{'='*60}")
    print(f"Gemma-2-9B-it P4 v4 Run — CPU Unit Tests")
    print(f"Running {len(tests)} test(s)" + (f" (filter: {filter_str!r})" if filter_str else ""))
    print(f"{'='*60}\n")

    for name, fn in tests:
        test(name, fn)

    print(f"\n{'='*60}")
    print(f"Results: {PASS_COUNT} passed, {FAIL_COUNT} failed")
    if FAIL_COUNT > 0:
        print("FAILED tests:")
        for entry in TEST_LOG:
            if entry[0] == "FAIL":
                print(f"  {entry[1]}: {entry[2]}")
        print(f"{'='*60}\n")
        sys.exit(1)
    else:
        print(f"All tests passed.")
        print(f"{'='*60}\n")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("-k", "--filter", default=None, help="Filter test names")
    args = parser.parse_args()
    run_tests(filter_str=args.filter)
