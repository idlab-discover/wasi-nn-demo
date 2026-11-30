# Shared paths and TensorRT-RTX helper for setup.sh, run.sh, generate-wit.sh, and demo/run.sh.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEPS="$ROOT/deps"

ONNX2WEBNN="$DEPS/onnx2webnn/target/release/onnx2webnn"
WEBIDL2WIT="$DEPS/webidl2wit/bin/webidl2wit"

use_trtx() {
  local sdk=("$DEPS"/rustnn/target/tensorrt-rtx/TensorRT-RTX-*)
  local libclang=("$DEPS"/libclang18-venv/lib/python3*/site-packages/clang/native/libclang.so)
  [ -d "${sdk[0]}/lib" ] && [ -f "${libclang[0]}" ] \
    || { echo "Run 'bash scripts/setup.sh trtx' first." >&2; return 1; }
  export TENSORRT_SDK_DIR="${sdk[0]}"
  export LD_LIBRARY_PATH="${sdk[0]}/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  export LIBCLANG_PATH="${libclang[0]%/*}"
}
