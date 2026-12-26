#!/usr/bin/env bash
# Zero-GPU-contention CPU-only Qwen3 llama-server launcher for Earth Online NPC dialogue.
#
# Pins 100% of layers and KV cache to CPU (`-ngl 0`) so Earth Online's Metal/wgpu
# renderer and MLX neural TTS keep 100% of GPU frame budget untouched.
#
# Environment overrides (all optional):
#   EO_LLAMA_SERVER     Explicit path to llama-server binary
#   EO_NPC_LLM_MODEL    Path to quantized GGUF (default: $HOME/.cache/earth-online/llm/Qwen3-1.7B-Q4_K_M.gguf)
#   EO_NPC_LLM_HOST     Bind host (default: 127.0.0.1)
#   EO_NPC_LLM_PORT     Bind port (default: 8088)
#   EO_NPC_LLM_THREADS  CPU threads for generation (default: 8)
#   EO_NPC_LLM_CTX      Total shared KV context tokens across parallel slots (default: 4096)
#   EO_NPC_LLM_PARALLEL Parallel server slots (default: 4; falls back to EO_NPC_LLM_SLOTS)
#   EO_NPC_LLM_SLOTS    Legacy alias for EO_NPC_LLM_PARALLEL

set -euo pipefail

MODEL="${EO_NPC_LLM_MODEL:-$HOME/.cache/earth-online/llm/Qwen3-1.7B-Q4_K_M.gguf}"
HOST="${EO_NPC_LLM_HOST:-127.0.0.1}"
PORT="${EO_NPC_LLM_PORT:-8088}"
THREADS="${EO_NPC_LLM_THREADS:-8}"
CTX="${EO_NPC_LLM_CTX:-4096}"
SLOTS="${EO_NPC_LLM_PARALLEL:-${EO_NPC_LLM_SLOTS:-4}}"
EXTRA_ARGS=()

usage() {
  cat <<EOF
Usage: $(basename "$0") [options] [-- <extra llama-server args>]

Starts llama-server strictly on CPU (-ngl 0 --device none, 0% GPU usage) for Earth Online
live NPC dialogue and autonomous WorldMind cognition.

Options:
  --model PATH      Path to local GGUF model (default: $MODEL)
  --host HOST       Bind address (default: $HOST)
  --port PORT       TCP port (default: $PORT)
  --threads N       CPU threads (default: $THREADS)
  --ctx N           Shared KV context size in tokens (default: $CTX)
  --parallel N      Parallel server slots -np N (default: $SLOTS)
  --slots N         Alias for --parallel N
  -h, --help        Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model)    MODEL="$2"; shift 2 ;;
    --host)     HOST="$2"; shift 2 ;;
    --port)     PORT="$2"; shift 2 ;;
    --threads)  THREADS="$2"; shift 2 ;;
    --ctx)      CTX="$2"; shift 2 ;;
    --parallel) SLOTS="$2"; shift 2 ;;
    --slots)    SLOTS="$2"; shift 2 ;;
    -h|--help)  usage; exit 0 ;;
    --)         shift; EXTRA_ARGS+=("$@"); break ;;
    *)          EXTRA_ARGS+=("$1"); shift ;;
  esac
done

LLAMA_BIN=""
if [[ -n "${EO_LLAMA_SERVER:-}" && -x "${EO_LLAMA_SERVER}" ]]; then
  LLAMA_BIN="${EO_LLAMA_SERVER}"
elif [[ -x "$HOME/.local/bin/llama-server" ]]; then
  LLAMA_BIN="$HOME/.local/bin/llama-server"
elif command -v llama-server >/dev/null 2>&1; then
  LLAMA_BIN="$(command -v llama-server)"
else
  echo "error: llama-server not found (checked \$EO_LLAMA_SERVER, \$HOME/.local/bin/llama-server, and PATH)" >&2
  exit 1
fi

if [[ ! -f "$MODEL" ]]; then
  cat >&2 <<EOF
error: GGUF model not found at: $MODEL
Cache an Apache-2.0 Qwen3 GGUF strictly outside the repository, e.g.:
  mkdir -p "\$HOME/.cache/earth-online/llm"
  curl -fL -o "\$HOME/.cache/earth-online/llm/Qwen3-1.7B-Q4_K_M.gguf" \\
    "https://huggingface.co/unsloth/Qwen3-1.7B-GGUF/resolve/main/Qwen3-1.7B-Q4_K_M.gguf"
EOF
  exit 1
fi

MAGIC="$(head -c 4 "$MODEL" 2>/dev/null || true)"
if [[ "$MAGIC" != "GGUF" ]]; then
  echo "error: '$MODEL' does not have a valid GGUF magic header (got '${MAGIC}')" >&2
  exit 1
fi

echo "[run_npc_llm] binary:  $LLAMA_BIN" >&2
echo "[run_npc_llm] model:   $MODEL" >&2
echo "[run_npc_llm] config:  CPU-only (-ngl 0), threads=$THREADS, ctx=$CTX, slots=$SLOTS" >&2
echo "[run_npc_llm] export EO_NPC_LLM_URL=\"http://${HOST}:${PORT}/v1/chat/completions\"" >&2

CMD=(
  "$LLAMA_BIN"
  -m "$MODEL"
  -ngl 0
  --device none
  -t "$THREADS"
  -c "$CTX"
  -np "$SLOTS"
  --reasoning off
  --reasoning-budget 0
  --host "$HOST"
  --port "$PORT"
)
if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
  CMD+=("${EXTRA_ARGS[@]}")
fi

exec "${CMD[@]}"
