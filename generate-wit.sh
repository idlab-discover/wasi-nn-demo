#!/usr/bin/env bash
# Regenerates wit/webnn.wit from the current W3C WebNN WebIDL with webidl2wit.
# Only needed when the WebNN specification changes: the generated file is in the repository and run.sh uses it as it
# is.
#
# Usage:    bash ./generate-wit.sh
# Needs:    bash scripts/setup.sh wit  (webidl2wit, wasm-tools)
set -euo pipefail
cd "$(dirname "$0")"
source scripts/env.sh

if [ ! -x "$WEBIDL2WIT" ] || ! command -v wasm-tools >/dev/null; then
  echo "webidl2wit or wasm-tools not found: run 'bash scripts/setup.sh wit' first" >&2
  exit 1
fi

WEBNN_IDL_URL=https://raw.githubusercontent.com/w3c/webref/main/ed/idl/webnn.idl

TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
curl -sfL "$WEBNN_IDL_URL" -o "$TMP/webnn.idl"

# The six changes the IDL needs before webidl2wit: five constructs it cannot handle, and buffers as byte lists.
python3 preprocess.py "$TMP/webnn.idl" "$TMP/webnn-fixed.idl"

# --webidl-singleton-interface ML turns navigator.ml into plain functions, so create-context needs no `ml` object.
"$WEBIDL2WIT" -i "$TMP/webnn-fixed.idl" -o wit/webnn.wit --wit-ns wasi --wit-package nn \
  --webidl-interface webnn --webidl-singleton-interface ML

wasm-tools component wit wit/ >/dev/null   # check that the WIT is valid
echo "wit/webnn.wit: $(wc -l < wit/webnn.wit) lines"
