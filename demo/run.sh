#!/usr/bin/env bash
# Browser demo: upload a picture, the Wasm guest classifies it through WebNN (Wasmtime + rustnn).
#
# Usage:    bash demo/run.sh [trtx] [port=8000]     then open http://localhost:8000 (/?sample: classify the sample)
#           trtx: also run the TensorRT-RTX host (NVIDIA GPU) next to the CPU one, with the same guest.wasm
# Needs:    what ../run.sh needs
set -euo pipefail
cd "$(dirname "$0")"
source ../scripts/env.sh
step() { echo "==> [demo] $*" >&2; }

# --- 1. Build everything ------------------------------------------------------------------------
# With ../run.sh, which also classifies the sample picture once as a check.
step "Building and checking the CPU backend (Burn)"
bash ../run.sh
SERVER_OPTIONS=()
if [ "${1:-}" = trtx ]; then
  step "Building and checking the GPU backend (TensorRT-RTX)"
  bash ../run.sh trtx
  use_trtx
  SERVER_OPTIONS+=(--trtx)
  shift
fi
PORT=${1:-8000}

# --- 2. Start the web server --------------------------------------------------------------------
# server.py starts one host process per backend and passes pictures in and answers out.
step "Starting the web server on port $PORT"
exec python3 -u server.py --port "$PORT" "${SERVER_OPTIONS[@]}"
