#!/usr/bin/env bash
set -euo pipefail

# One-command portable environment bootstrap for Universal v5.4 on any CUDA Linux machine.
VENV_DIR="${VENV_DIR:-.venv-v54}"
if command -v uv >/dev/null 2>&1; then
  uv venv "$VENV_DIR" --python 3.12 || uv venv "$VENV_DIR"
  uv pip install --python "$VENV_DIR/bin/python" \
    torch transformers peft accelerate datasets safetensors tokenizers sympy scipy triton bitsandbytes
else
  python3 -m venv "$VENV_DIR"
  "$VENV_DIR/bin/pip" install -U pip
  "$VENV_DIR/bin/pip" install \
    torch transformers peft accelerate datasets safetensors tokenizers sympy scipy triton bitsandbytes
fi
echo "[setup_machine] Ready: $VENV_DIR/bin/python"
