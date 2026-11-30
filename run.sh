#!/usr/bin/env bash
# The whole pipeline: a Wasm guest runs MobileNetV2 through WebNN as WIT, the host is Wasmtime + rustnn.
# The WIT (wit/webnn.wit) is generated from the W3C WebIDL by webidl2wit
#
# Usage:    bash ./run.sh          rustnn's Burn backend (CPU)
#           bash ./run.sh trtx     rustnn's TensorRT-RTX backend (NVIDIA GPU), same guest
# Needs:    bash scripts/setup.sh  (onnx2webnn; `setup.sh trtx` for the GPU backend)
# Output:   the backend rustnn picked, then the five most likely classes
set -euo pipefail
cd "$(dirname "$0")"
source scripts/env.sh
BACKEND=${1:-burn}
case "$BACKEND" in
  burn|trtx) ;;
  *) echo "usage: bash run.sh [burn|trtx]" >&2; exit 1 ;;
esac
mkdir -p models
# progress goes to stderr, so stdout stays the classification only.
step() { echo "==> [$BACKEND] $*" >&2; }

# --- 1. The model -------------------------------------------------------------------------------
# Unaltered MobileNetV2 from the ONNX model zoo -> onnx2webnn -> .webnn (the graph) + .safetensors (the weights).
if [ ! -f models/mobilenetv2-12.webnn ]; then
  step "Downloading MobileNetV2 from the ONNX model zoo"
  curl -sfL -o models/mobilenetv2-12.onnx \
    https://github.com/onnx/models/raw/main/validated/vision/classification/mobilenet/model/mobilenetv2-12.onnx
  step "Converting it to WebNN with onnx2webnn"
  "$ONNX2WEBNN" convert \
    --model models/mobilenetv2-12.onnx --override-dim N=1 --output models/mobilenetv2-12.webnn
fi

# --- 2. Build the guest and the host ------------------------------------------------------------
# The guest (guest/ + the webnn-model library): a wasm32-wasip3 component. The same guest.wasm is used with every
# backend.
step "Building the Wasm guest"
(cd guest && cargo build --release --target wasm32-wasip3)
GUEST=guest/target/wasm32-wasip3/release/guest.wasm

if [ "$BACKEND" = trtx ]; then
  # The host with rustnn's TensorRT-RTX backend: needs the SDK, and libclang 18 to build it.
  use_trtx
  # In its own target folder, so the CPU and the GPU host exist side by side.
  step "Building the host with TensorRT-RTX"
  (cd host && cargo build --release --features trtx --target-dir target/trtx)
  HOST=host/target/trtx/release/host
else
  # The host with rustnn's default backend, Burn (Rust, CPU).
  step "Building the host with Burn"
  (cd host && cargo build --release)
  HOST=host/target/release/host
fi

# --- 3. Run -------------------------------------------------------------------------------------
# host <guest.wasm> <folder> <guest arguments...>
# The guest may only read <folder> (here this repository, seen by the guest as "."), so its paths are relative to it.
step "Classifying fixture/dog.jpg$( [ "$BACKEND" = trtx ] && echo ' (TensorRT-RTX builds its engine first: ~10 s)')"
"$HOST" "$GUEST" . \
  models/mobilenetv2-12.webnn \
  models/mobilenetv2-12.safetensors \
  fixture/dog.jpg \
  fixture/imagenet-labels.txt
