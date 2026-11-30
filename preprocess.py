"""Six scripted edits to the W3C WebNN WebIDL before passing it to `webidl2wit`.

Edits 1-5 work around constructs `webidl2wit` cannot handle yet; edit 6 replaces JavaScript
buffer objects with plain byte lists (`list<u8>`), which fits the Wasm Component Model better.
See `webidl2wit-steps.md` for the error-by-error trace behind each step.

Usage:
    python3 preprocess.py <in.idl> <out.idl>
"""

import re
import sys
from pathlib import Path


def merge_partials(src: str, kind: str) -> str:
    """Fold every `partial <kind> Foo { ... };` block into its main `<kind> Foo { ... };`."""
    partial_block = re.compile(rf"partial {kind} (\w+) \{{(.*?)\n\}};\n", re.S)
    members: dict[str, list[str]] = {}
    for match in partial_block.finditer(src):
        members.setdefault(match.group(1), []).append(match.group(2))
    src = partial_block.sub("", src)

    for name, bodies in members.items():
        main_block = rf"(\n(?:\[[^\]]*\]\s*)?{kind} {name}\b[^{{]*\{{)(.*?)(\n\}};)"
        match = re.search(main_block, src, re.S)
        if not match:
            sys.exit(f"no main definition for {kind} {name}")
        insert_at = match.end(2)
        src = src[:insert_at] + "".join(bodies) + src[insert_at:]
    return src


def preprocess(src: str) -> str:
    # 1. Extended attributes inside `sequence<...>` fail to parse in webidl2wit.
    src = src.replace("[EnforceRange] ", "")

    # 2. `readTensor` is overloaded with two different return types; WIT has no overloading.
    src = src.replace(
        "Promise<undefined> readTensor(MLTensor tensor, AllowSharedBufferSource outputData)",
        "Promise<undefined> readTensorInto(MLTensor tensor, AllowSharedBufferSource outputData)",
    )

    # 3. `partial dictionary` / `partial interface` are unsupported: merge into main definitions.
    for kind in ("dictionary", "interface"):
        src = merge_partials(src, kind)

    # 4. Drop WebGPU interop members referencing external `GPUDevice` / `GPUBuffer` types.
    src = src.replace("  Promise<MLContext> createContext(GPUDevice gpuDevice);\n", "")
    src = re.sub(
        r"  Promise<MLTensor> createExportableTensor\(\s*MLTensorDescriptor descriptor, GPUDevice gpuDevice\);\n",
        "",
        src,
    )
    src = src.replace("  GPUBuffer exportToGPU(MLTensor tensor);\n", "")

    # 5. `bigint` has no WIT equivalent: simplify `MLNumber` to `double`.
    src = src.replace(
        "typedef (bigint or unrestricted double) MLNumber;",
        "typedef unrestricted double MLNumber;",
    )

    # 6. Replace JavaScript buffer objects with `sequence<octet>` (`list<u8>` in WIT) so bytes
    #    travel directly with calls instead of allocating host-side typed-array resources.
    #    `readTensorInto` (from step 2) writes into a caller buffer, which `list<u8>` cannot do.
    src = re.sub(r"  Promise<undefined> readTensorInto\([^)]*\);\n", "", src)
    src = src.replace("AllowSharedBufferSource", "sequence<octet>")
    src = src.replace("Promise<ArrayBuffer> readTensor(", "Promise<sequence<octet>> readTensor(")
    return src


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit("usage: preprocess.py <in.idl> <out.idl>")
    src = Path(sys.argv[1]).read_text(encoding="utf-8")
    Path(sys.argv[2]).write_text(preprocess(src), encoding="utf-8")


if __name__ == "__main__":
    main()
