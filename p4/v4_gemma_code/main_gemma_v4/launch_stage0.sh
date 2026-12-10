#!/usr/bin/env bash
# launch_stage0.sh – Stage 0: direction preparation (Gemma-2-9B-it, v4)
# ============================================================
# Runs p4_directions pipeline (sun-va, cat, vad-ext, contrast) at layer 39
# for Gemma-2-9B-it, then stage0_prep.py for candidate/random dirs.
#
# §3.3 v2.5 chat format: all GPU direction subcommands use chat format.
#   - sun-va:     --fmt chat
#   - cat:        --enc-format chat
#   - vad-ext:    --enc-format chat  (--format emobank|nrc is data format)
#   - contrast:   --enc-format chat
#
# Design follows build_dirs_p3k.sh / run_p3k_prep.sh:
#   - skip-if-exists (run() pattern)
#   - wait_gpu_free.sh at /root/aiemo/code/ (not /p3/code/)
#   - p4_directions.py has NO --device flag; uses device_map=cuda implicitly
#   - sun-va: --data = raw GoEmotions (not sub400), --nrc, --ratings (cached)
#   - cat:    --data = single-label sub400 GoEmotions
#   - vad-ext: --data = EmoBank CSV or NRC file, --format = emobank|nrc
#   - contrast: --spec contrasts_v1.json --splits disc
#   - assemble: all 5 parts (sun_va, cat, vad_emobank, vad_nrc, contrast_v1)
#
# Layer fixed by the v4 layer rule (P3 rule): /root/aiemo/results/p4_v4_layer_gemma/select_layer.json chosen = 39
# (hidden_states index; steering hooks layers[39], as OLMo's choice 6 became STEER_LAYER 6).
#
# Usage:
#   CUDA_VISIBLE_DEVICES=0 bash /root/aiemo/p4/main_gemma_v4/launch_stage0.sh
# ============================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RESULTS_DIR="/root/aiemo/results/p4_main_gemma_v4"
LOG_FILE="${RESULTS_DIR}/launch_stage0.log"
VENV="/root/aiemo/venv/bin/python -u"  # -u: unbuffered, progress visible in the log
WAIT_GPU="/root/aiemo/code/wait_gpu_free.sh"
P3K_CODE="/root/aiemo/p3/code"
# §3.3 v2.5: use p4_directions.py (chat format support), not p3k_directions.py
P4_DIRS="${SCRIPT_DIR}/p4_directions.py"
GPU_MEM_THRESHOLD=30000

MODEL="google/gemma-2-9b-it"
REV="11c9b309abf73637e4b6f9a3fa1e92e615547819"
LAYER=39  # v4 layer rule (p4_v4_layer_gemma/select_layer.json)

# Data file paths (same as P3)
GE_RAW="/root/aiemo/p3/data/goemotions/goemotions_raw_all.csv"      # for sun-va
GSUB="/root/aiemo/p3/data/goemotions/goemotions_single_sub400.csv"   # for cat + select-layer
EB="/root/aiemo/p3/data/emobank/emobank.csv"
NRC="/root/aiemo/p3/data/nrc/NRC-VAD-Lexicon-v2.1/Unigrams/unigrams-NRC-VAD-Lexicon-v2.1.txt"
SPEC="${P3K_CODE}/contrasts_v1.json"

# Output directory for emotion direction parts
EMO_DIR="${RESULTS_DIR}/p3k_dirs_L${LAYER}"
# Output directory for stage0_prep outputs (massive_dims, candidate dirs, etc.)

mkdir -p "${EMO_DIR}" "${RESULTS_DIR}"
exec > >(tee -a "${LOG_FILE}") 2>&1
echo "============================================================"
echo "Stage 0 launch: $(date -Iseconds)"
echo "LAYER=${LAYER}  MODEL=${MODEL}"
echo "EMO_DIR=${EMO_DIR}"
echo "RESULTS_DIR=${RESULTS_DIR}"
echo "============================================================"

# MUST set CUDA_VISIBLE_DEVICES before any torch import.
# If caller did not set it, set here. Never hardcode cuda:0/cuda:1 in script.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
echo "[GPU] CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
nvidia-smi --query-gpu=name,memory.free,memory.total --format=csv,noheader

# ── run helper: skip if output exists, retry on failure ──────────────────────
run() {
    local out="$1"; shift
    if [ -f "$out" ]; then
        echo "  [skip] exists: $out"
        return 0
    fi
    for try in 1 2 3; do
        bash "${WAIT_GPU}" "${GPU_MEM_THRESHOLD}"
        echo "  [try ${try}] $* --out ${out}"
        ${VENV} "${P4_DIRS}" "$@" --out "${out}" && return 0
        echo "  [fail try ${try}]"
        sleep 120
    done
    echo "FAILED: $*" >&2; exit 1
}

# ── Step 1: sun-va at layer 39 ──────────────────────────────────────────────
echo ""
echo "[Step 1] sun-va at layer ${LAYER} ..."
# --ratings: self-report cache (created by Gemma on first run)
# --nrc: NRC-VAD lexicon for the nrc variant
# --out_nrc: NRC variant output
# --fmt chat: §3.3 v2.5 direction encoding format
SUN_RATINGS="${EMO_DIR}/sun_self_report.json"
run "${EMO_DIR}/sun_va_L${LAYER}.npz" \
    sun-va \
    --model "${MODEL}" --revision "${REV}" \
    --layer "${LAYER}" \
    --data "${GE_RAW}" \
    --ratings "${SUN_RATINGS}" \
    --nrc "${NRC}" \
    --out_nrc "${EMO_DIR}/sun_va_nrc_L${LAYER}.npz" \
    --fmt chat

# ── Step 2: cat (GoEmotions single-label categories) ─────────────────────
echo ""
echo "[Step 2] cat (GoEmotions categories) at layer ${LAYER} ..."
run "${EMO_DIR}/cat_L${LAYER}.npz" \
    cat \
    --model "${MODEL}" --revision "${REV}" \
    --layer "${LAYER}" \
    --data "${GSUB}" \
    --enc-format chat

# ── Step 3: vad-ext EmoBank ──────────────────────────────────────────────
echo ""
echo "[Step 3] vad-ext EmoBank at layer ${LAYER} ..."
run "${EMO_DIR}/vad_emobank_L${LAYER}.npz" \
    vad-ext \
    --model "${MODEL}" --revision "${REV}" \
    --layer "${LAYER}" \
    --data "${EB}" \
    --format emobank \
    --dims V,A \
    --name emobank \
    --save_pattern \
    --enc-format chat

# ── Step 4: vad-ext NRC ──────────────────────────────────────────────────
echo ""
echo "[Step 4] vad-ext NRC at layer ${LAYER} ..."
run "${EMO_DIR}/vad_nrc_L${LAYER}.npz" \
    vad-ext \
    --model "${MODEL}" --revision "${REV}" \
    --layer "${LAYER}" \
    --data "${NRC}" \
    --format nrc \
    --dims V,A \
    --name nrc \
    --save_pattern \
    --enc-format chat

# ── Step 5: contrast (applicability) ─────────────────────────────────────
echo ""
echo "[Step 5] contrast (applicability + ctrl + mag) at layer ${LAYER} ..."
run "${EMO_DIR}/contrast_v1_L${LAYER}.npz" \
    contrast \
    --model "${MODEL}" --revision "${REV}" \
    --layer "${LAYER}" \
    --spec "${SPEC}" \
    --splits disc \
    --enc-format chat

# ── Step 6: assemble emotion directions ─────────────────────────────────
echo ""
echo "[Step 6] assemble all parts ..."
ASSEMBLED="${EMO_DIR}/directions_L${LAYER}.npz"
if [ ! -f "${ASSEMBLED}" ]; then
    ${VENV} "${P4_DIRS}" assemble \
        --parts \
            "${EMO_DIR}/sun_va_L${LAYER}.npz" \
            "${EMO_DIR}/cat_L${LAYER}.npz" \
            "${EMO_DIR}/vad_emobank_L${LAYER}.npz" \
            "${EMO_DIR}/vad_nrc_L${LAYER}.npz" \
            "${EMO_DIR}/contrast_v1_L${LAYER}.npz" \
        --out "${ASSEMBLED}"
    echo "  assembled: $(sha256sum ${ASSEMBLED})"
else
    echo "  [skip] assembled file exists"
fi

# ── Step 7: stage0_prep.py (candidate dirs, massive dims, random dirs) ───
echo ""
echo "[Step 7] stage0_prep.py ..."
if [ ! -f /root/aiemo/results/p4_main_gemma_v4/stimuli_v3.json ]; then
    ${VENV} "${SCRIPT_DIR}/extract_stimuli.py" --out /root/aiemo/results/p4_main_gemma_v4/stimuli_v3.json
fi
bash "${WAIT_GPU}" "${GPU_MEM_THRESHOLD}"
${VENV} "${SCRIPT_DIR}/stage0_prep.py" \
    --emo-dir "${EMO_DIR}" \
    --layer "${LAYER}"

echo ""
echo "============================================================"
echo "Stage 0 complete: $(date -Iseconds)"
nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1
echo "============================================================"
