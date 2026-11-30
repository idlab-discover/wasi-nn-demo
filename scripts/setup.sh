#!/usr/bin/env bash
# One-time setup (Linux). Installs into deps/, safe to re-run.
# Usage: bash scripts/setup.sh [trtx] [wit]
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$ROOT"
mkdir -p "$DEPS"

echo "== onnx2webnn"
[ -d "$DEPS/onnx2webnn" ] || git clone --depth 1 https://github.com/rustnn/onnx2webnn "$DEPS/onnx2webnn"
(cd "$DEPS/onnx2webnn" && cargo build --release)

for part in "$@"; do
  case "$part" in
    trtx)
      echo "== TensorRT-RTX SDK + libclang 18"
      [ -d "$DEPS/rustnn" ] || git clone --depth 1 https://github.com/rustnn/rustnn "$DEPS/rustnn"
      make -C "$DEPS/rustnn" trtxruntime-download
      [ -d "$DEPS/libclang18-venv" ] || python3 -m venv "$DEPS/libclang18-venv"
      "$DEPS/libclang18-venv/bin/python3" -m pip install -q libclang==18.1.1
      ;;
    wit)
      echo "== webidl2wit + wasm-tools"
      [ -x "$WEBIDL2WIT" ] || cargo install --git https://github.com/wasi-gfx/webidl2wit webidl2wit-cli --root "$DEPS/webidl2wit"
      command -v wasm-tools >/dev/null || cargo install --locked wasm-tools
      ;;
    *) echo "usage: bash scripts/setup.sh [trtx] [wit]" >&2; exit 1 ;;
  esac
done
