#!/usr/bin/env bash
# Local launcher for FuzzyThink Webchat on RTX 5060 Ti 16 GB.
# Usage:
#   ./scripts/serve_5060ti.sh --mock          # CPU-only UI preview (safe while GPU is busy!)
#   ./scripts/serve_5060ti.sh --webchat-only  # Connect to an already-running vLLM/llama-server on :8000
#   ./scripts/serve_5060ti.sh --llama         # Start llama-server (Qwen3-4B-Q8_0.gguf) + Webchat on :7860
#   ./scripts/serve_5060ti.sh --vllm          # Start vLLM (Qwen/Qwen3-4B BF16, 12k ctx) + Webchat on :7860

set -euo pipefail
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${REPO_DIR}/.env/bin/python"
MODEL="${FUZZYTHINK_MODEL:-Qwen/Qwen3-4B}"
LLM_PORT="${FUZZYTHINK_LLM_PORT:-8000}"
WEB_PORT="${FUZZYTHINK_WEB_PORT:-7860}"
WEB_HOST="${FUZZYTHINK_WEB_HOST:-0.0.0.0}"
LLAMA_DIR="${FUZZYTHINK_LLAMA_DIR:-/home/alfi/Active/qwenlocal/llama-b13070}"
MODE="${1:---webchat-only}"

case "${MODE}" in
  --mock)
    echo "[FuzzyThink] Starting CPU-only mock webchat at http://127.0.0.1:${WEB_PORT}"
    exec "${PYTHON_BIN}" "${REPO_DIR}/webchat/app.py" --host "${WEB_HOST}" --port "${WEB_PORT}" --mock
    ;;
  --webchat-only)
    echo "[FuzzyThink] Starting webchat at http://127.0.0.1:${WEB_PORT} -> http://127.0.0.1:${LLM_PORT}/v1 (${MODEL})"
    exec "${PYTHON_BIN}" "${REPO_DIR}/webchat/app.py" \
      --host "${WEB_HOST}" \
      --port "${WEB_PORT}" \
      --base-url "http://127.0.0.1:${LLM_PORT}/v1" \
      --model "${MODEL}"
    ;;
  --llama)
    GGUF_PATH="${FUZZYTHINK_GGUF:-$("${PYTHON_BIN}" -c "from huggingface_hub import hf_hub_download; print(hf_hub_download('Qwen/Qwen3-4B-GGUF', 'Qwen3-4B-Q8_0.gguf'))")}"
    echo "[FuzzyThink] Launching llama-server (${GGUF_PATH}) on :${LLM_PORT}..."
    LD_LIBRARY_PATH="${LLAMA_DIR}:${LD_LIBRARY_PATH:-}" \
      "${LLAMA_DIR}/llama-server" \
      -m "${GGUF_PATH}" \
      --alias "${MODEL}" \
      --host 127.0.0.1 \
      --port "${LLM_PORT}" \
      -ngl 99 \
      -c 12288 \
      -fa on \
      --cache-reuse 256 \
      --no-webui &
    LLM_PID=$!
    trap 'kill "${LLM_PID}" 2>/dev/null || true' EXIT

    for _ in $(seq 1 60); do
      if curl -sf "http://127.0.0.1:${LLM_PORT}/v1/models" > /dev/null; then
        echo "[FuzzyThink] llama-server is ready!"
        break
      fi
      sleep 1
    done

    echo "[FuzzyThink] Starting webchat at http://127.0.0.1:${WEB_PORT}"
    "${PYTHON_BIN}" "${REPO_DIR}/webchat/app.py" \
      --host "${WEB_HOST}" \
      --port "${WEB_PORT}" \
      --base-url "http://127.0.0.1:${LLM_PORT}/v1" \
      --model "${MODEL}"
    ;;
  --vllm)
    echo "[FuzzyThink] Launching vLLM (${MODEL}) tuned for RTX 5060 Ti 16 GB on :${LLM_PORT}..."
    vllm serve "${MODEL}" \
      --host 127.0.0.1 \
      --port "${LLM_PORT}" \
      --dtype bfloat16 \
      --max-model-len 12288 \
      --gpu-memory-utilization 0.88 \
      --enable-prefix-caching \
      --max-logprobs 20 &
    VLLM_PID=$!
    trap 'kill "${VLLM_PID}" 2>/dev/null || true' EXIT

    echo "[FuzzyThink] Waiting for vLLM at http://127.0.0.1:${LLM_PORT}/v1/models ..."
    for _ in $(seq 1 120); do
      if curl -sf "http://127.0.0.1:${LLM_PORT}/v1/models" > /dev/null; then
        echo "[FuzzyThink] vLLM is ready!"
        break
      fi
      sleep 2
    done

    echo "[FuzzyThink] Starting webchat at http://127.0.0.1:${WEB_PORT}"
    "${PYTHON_BIN}" "${REPO_DIR}/webchat/app.py" \
      --host 127.0.0.1 \
      --port "${WEB_PORT}" \
      --base-url "http://127.0.0.1:${LLM_PORT}/v1" \
      --model "${MODEL}"
    ;;
  *)
    echo "Usage: $0 [--mock | --webchat-only | --vllm]"
    exit 1
    ;;
esac
