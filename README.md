# wasi:nn/webnn demo

**The W3C WebNN API as a WASI interface.** A WebAssembly component builds and runs an ONNX model
(MobileNetV2) through `wasi:nn/webnn`. The host is
[Wasmtime 50](https://github.com/bytecodealliance/wasmtime) (WASI 0.3) plus
[rustnn](https://github.com/rustnn/rustnn), a WebNN implementation in Rust.

- **Same `guest.wasm` on CPU and GPU.** The guest contains no ML runtime and does not know which backend the host
  picks.
- **Generated WIT, not hand-written.** [`wit/webnn.wit`](wit/webnn.wit) comes directly from the W3C WebNN WebIDL
  via [webidl2wit](https://github.com/wasi-gfx/webidl2wit) after six preprocessing edits.

Classifying [`fixture/dog.jpg`](fixture/dog.jpg) with the exact same `guest.wasm` on Burn (CPU) and
TensorRT-RTX (NVIDIA GPU):

![Browser demo comparing Burn (CPU) and TensorRT-RTX (GPU) on MobileNetV2](demo/screenshot.png)

CLI output (`bash run.sh` and `bash run.sh trtx`):

```
host: rustnn backend BurnCpu                 host: rustnn backend Trtx { cuda_device_idx: 0 }
 16.59  n02099601 golden retriever            16.59  n02099601 golden retriever
 11.24  n02099712 Labrador retriever          11.25  n02099712 Labrador retriever
 10.79  n02101388 Brittany spaniel            10.78  n02101388 Brittany spaniel
 10.33  n02099267 flat-coated retriever       10.33  n02099267 flat-coated retriever
  9.71  n02090379 redbone                      9.71  n02090379 redbone
```

## Why WebNN for WASI?

With [wasi-nn](https://github.com/WebAssembly/wasi-nn), the guest passes an opaque model file to `load` and names
its framework via `graph-encoding` (`onnx`, `openvino`, `pytorch`, …). The host must ship that runtime, which
couples the Wasm component to a specific ML framework.

With [WebNN](https://www.w3.org/TR/webnn/), the guest builds the computation graph one operator at a time
(`conv2d`, `clamp`, `add`, `gemm`, …) through `MLGraphBuilder`, just as a web page does via `navigator.ml`. The
host implements one standard operator set rather than one framework per model format, while model parsing stays in
the guest. Here, the guest reads a `.webnn` graph produced from the ONNX model by
[onnx2webnn](https://github.com/rustnn/onnx2webnn).

## This repository

1. **[`wit/webnn.wit`](wit/webnn.wit)** & **[`wit/world.wit`](wit/world.wit)**: the generated `wasi:nn/webnn`
   interface (656 lines, 7 resources, 134 functions) and the small `world app`.
2. **[`guest/src/main.rs`](guest/src/main.rs)**: the WASI 0.3 application. Decodes the image, calls
   `Model::load` / `Model::run`, prints the top 5. Zero ML code.
3. **[`webnn-model/src/lib.rs`](webnn-model/src/lib.rs)**: guest library. Parses `.webnn` +
   `.safetensors` and replays them as `wasi:nn/webnn` calls via `wit-bindgen`.
4. **[`host/src/main.rs`](host/src/main.rs)**: Wasmtime 50 + `rustnn` host. Maps the 19 imported functions onto `rustnn`.
5. **[`preprocess.py`](preprocess.py)** & **[`webidl2wit-steps.md`](webidl2wit-steps.md)**: the 6 scripted edits
   between the W3C WebNN WebIDL and `webidl2wit`, documented error by error.

## Run it

Tested on Linux x86-64. Needs `rustup`, `git` and `curl`.
`rust-toolchain.toml` installs Rust 1.100 and the `wasm32-wasip3` target automatically on first build.

```sh
bash scripts/setup.sh    # builds onnx2webnn (ONNX -> WebNN converter) into deps/
bash run.sh              # downloads MobileNetV2, converts it, builds guest and host, classifies fixture/dog.jpg
```

The first run builds `onnx2webnn`, Wasmtime, and Burn from source. On a 20-thread i7-13700H, `setup.sh` took
~4 minutes and the first `run.sh` took ~5.5 minutes. Subsequent runs take seconds.

**NVIDIA GPU (TensorRT-RTX).** Needs an NVIDIA RTX GPU with driver, plus `python3`, `make`, and `zstd`. The first
GPU run builds the TensorRT engine (~10 s).

```sh
bash scripts/setup.sh trtx   # downloads the TensorRT-RTX SDK (public, 241 MB) and installs libclang 18 into deps/
bash run.sh trtx             # runs the exact same guest.wasm on the GPU host
```

**Browser demo.** Needs `python3` (standard library only). Upload any image to compare CPU and (with `trtx`) GPU
predictions and timings side by side:

```sh
bash demo/run.sh [trtx] [port]   # open http://localhost:8000
```

## Architecture

```
Once: generate-wit.sh (output committed in wit/webnn.wit)
  WebNN WebIDL (W3C) ─► preprocess.py ─► webidl2wit ─► wit/webnn.wit

Before the run: run.sh
  mobilenetv2-12.onnx ─► onnx2webnn ─► mobilenetv2-12.webnn         graph: operators & shapes
                                       mobilenetv2-12.safetensors   weights

At runtime: one native process
┌─ host: Wasmtime 50 + rustnn ────────────────────────────────────────────────┐
│  ┌─ guest.wasm (wasm32-wasip3) ──────────────────────────────────────────┐  │
│  │ guest: decode image, print top 5                                      │  │
│  │ webnn-model: read .webnn + .safetensors, replay as WebNN calls        │  │
│  │              (create-context, constant, conv2d, ..., build, dispatch) │  │
│  └───────────────────────────────────┬───────────────────────────────────┘  │
│                  import wasi:nn/webnn: 19 functions, 298 calls              │
│  ┌───────────────────────────────────▼───────────────────────────────────┐  │
│  │ host functions ─► rustnn MLGraphBuilder ─► build ─► dispatch          │  │
│  └───────────────────────────────────┬───────────────────────────────────┘  │
│                  ┌───────────────────┴───────────────────┐                  │
│             Burn (CPU)                         TensorRT-RTX (NVIDIA)        │
│             bash run.sh                          bash run.sh trtx           │
└─────────────────────────────────────────────────────────────────────────────┘
```

The guest receives read-only access to the repository directory and no other WASI capabilities. The GPU backend is
selected when compiling the host (`--features trtx`); `guest.wasm` is never rebuilt.

| Path | Role |
|---|---|
| [`wit/`](wit) | `webnn.wit` (generated, unedited) and `world.wit` (hand-written world) |
| [`guest/`](guest/src/main.rs) | WASI 0.3 application: image preprocessing and top-5 formatting |
| [`webnn-model/`](webnn-model/src/lib.rs) | Guest library (`Model::load`, `Model::run`) |
| [`host/`](host/src/main.rs) | Wasmtime 50 + `rustnn` host implementing the 19 imported WebNN functions |
| [`demo/`](demo) | Browser demo |
| `run.sh`, `scripts/` | Model conversion, builds, and setup (paths in [`scripts/env.sh`](scripts/env.sh)) |
| `generate-wit.sh`, `preprocess.py` | Regenerates `wit/webnn.wit` from W3C WebIDL (needs `bash scripts/setup.sh wit`) |

## From WebIDL to WIT

`generate-wit.sh` fetches the W3C WebNN editor's draft WebIDL (from `w3c/webref`), applies
[`preprocess.py`](preprocess.py), and runs:

```sh
webidl2wit -i webnn-fixed.idl -o wit/webnn.wit --wit-ns wasi --wit-package nn \
  --webidl-interface webnn --webidl-singleton-interface ML
```

`--webidl-singleton-interface ML` turns `navigator.ml` into a top-level `create-context` function.

[`preprocess.py`](preprocess.py) makes six edits (see [`webidl2wit-steps.md`](webidl2wit-steps.md)):

| # | In the WebNN WebIDL | Change | Kind |
|---|---|---|---|
| 1 | `[EnforceRange]` inside `sequence<…>` | removed | `webidl2wit` parser gap |
| 2 | `readTensor` overloaded with two return types | second overload renamed `readTensorInto` | `webidl2wit` gap (WIT has no overloading) |
| 3 | `partial interface` / `partial dictionary` | merged into the main definition | `webidl2wit` gap |
| 4 | `GPUDevice`, `GPUBuffer` (WebGPU interop) | 3 members dropped | WASI choice (could import from `wasi:webgpu`) |
| 5 | `MLNumber = (bigint or unrestricted double)` | `unrestricted double` | WASI choice (`bigint` has no WIT type) |
| 6 | `AllowSharedBufferSource`, `ArrayBuffer` | `sequence<octet>` (`list<u8>`) | WASI choice (see below) |

Edit 6 is a design choice: without it, `webidl2wit` turns JavaScript's `ArrayBuffer` and typed arrays into 11 host resources, so
passing a single weight takes 3 host calls (create typed array, fill it, pass handle). Passing `list<u8>` directly
shrinks the WIT from 928 to 656 lines (18 → 7 resources) and cuts MobileNetV2 from 668 host calls to 298.

## Limits & open design questions

- **Six operators wired up.** The demo implements the 6 operators MobileNetV2 uses (`conv2d`, `clamp`, `add`, `gemm`,
  `reshape`, `average-pool2d`): 19 of the 134 WIT functions.
- **Hardcoded output shape.** One float32 input and one `[1, 1000]` output tensor.
- **No `result` error types.**.
- **Every weight is copied across.** 183 of the 298 host calls are `constant()` passing weight bytes
  as `list<u8>`. For large models (e.g. LLMs), this may be a bottleneck.

Related: [WebNN specification](https://www.w3.org/TR/webnn/) ·
[wasi-nn](https://github.com/WebAssembly/wasi-nn) · [rustnn](https://github.com/rustnn/rustnn) ·
[onnx2webnn](https://github.com/rustnn/onnx2webnn) · [webidl2wit](https://github.com/wasi-gfx/webidl2wit)
