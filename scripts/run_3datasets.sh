#!/usr/bin/env bash
set -euo pipefail

# Reproducible ManiGate-KV calibration and evaluation workflow across
# ConFiQA-QA, FaithEval-CF, and ConflictQA.
# Override PYTHON_BIN, MODEL_PATH, DATA_ROOT, REF_ROOT, and OUT_ROOT as needed.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

PYTHON_BIN="${PYTHON_BIN:-python3}"
MODEL_PATH="${MODEL_PATH:-deepseek-ai/DeepSeek-R1-Distill-Llama-8B}"
DATA_ROOT="${DATA_ROOT:-${ROOT_DIR}/data/raw}"
REF_ROOT="${REF_ROOT:-${ROOT_DIR}/outputs}"
OUT_ROOT="${OUT_ROOT:-${ROOT_DIR}/outputs/manigate_kv}"

export OMP_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONDONTWRITEBYTECODE=1

run_one() {
  local ds="$1"
  local data_file="$2"
  local fpr="$3"
  local gamma="$4"
  local extra_flags="${5:-}"
  "${PYTHON_BIN}" -Bu scripts/evaluate.py     --model-path "${MODEL_PATH}"     --dataset "${ds}"     --data-file "${DATA_ROOT}/${ds}/${data_file}"     --existing-full-records "${REF_ROOT}/baselines_${ds}/eval_full_records.json"     --output-dir "${OUT_ROOT}/${ds}"     --mode full     --seed 42     --calibration-seed 42     --target-fpr "${fpr}"     --focus-gamma "${gamma}"     --kappa 1.0     --head-max-weight 1.0     --concise-ablations     ${extra_flags}
  "${PYTHON_BIN}" -B scripts/audit_run.py "${OUT_ROOT}/${ds}"
}

# Unified zero-per-dataset-tuning configuration (alpha=0.02, focus_gamma=2.5, kappa=1.0)
run_one "confiqa"    "ConFiQA-QA.json"              "0.02" "2.5" "--run-rq4"
run_one "faitheval"  "test.parquet"                 "0.02" "2.5"
run_one "conflictqa" "conflictQA-popQA-gpt4.json"   "0.02" "2.5"
