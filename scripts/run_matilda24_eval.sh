#!/usr/bin/env bash
set -euo pipefail

# Reproducible Full Matilda-24 (n=2,396, 24 benchmarks, zero LLM judge) evaluation wrapper.
# Works with any OpenAI-compatible server (vLLM, SGLang, BreadGin).
#
# Usage:
#   API_BASE=http://127.0.0.1:8000/v1 LABEL=breadchonk_v3_0 bash scripts/run_matilda24_eval.sh

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
API_BASE="${API_BASE:-http://127.0.0.1:8000/v1}"
LABEL="${LABEL:-candidate}"
WORKERS="${WORKERS:-8}"
SUITE_PATH="${SUITE_PATH:-${REPO_ROOT}/data/matilda24_suite.jsonl}"
OUT_DIR="${OUT_DIR:-${REPO_ROOT}/results/matilda24_runs}"

if [ ! -f "${SUITE_PATH}" ]; then
  echo "[matilda24] Building suite at ${SUITE_PATH}..."
  mkdir -p "$(dirname "${SUITE_PATH}")"
  PYTHONPATH="${REPO_ROOT}" "${PYTHON_BIN}" "${REPO_ROOT}/jepa_rsi/prepare_matilda24.py" --out "${SUITE_PATH}"
fi

PYTHONPATH="${REPO_ROOT}" "${PYTHON_BIN}" "${REPO_ROOT}/jepa_rsi/eval_matilda24.py" \
  --suite "${SUITE_PATH}" \
  --label "${LABEL}" \
  --out-dir "${OUT_DIR}" \
  --api-base "${API_BASE}" \
  --temperature 1.0 \
  --top-p 0.95 \
  --top-k 20 \
  --reasoning-effort high \
  --workers "${WORKERS}"
