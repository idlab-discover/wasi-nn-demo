# How `preprocess.py` was found: webidl2wit on the WebNN WebIDL, step by step

webidl2wit `f342f81` does not accept the W3C WebNN WebIDL as it is. 
The first five workarounds in `preprocess.py` were found by trial and error: run `webidl2wit`, fix the first thing that fails, run again, until `wasm-tools`
accepts the WIT. 
A sixth change was added afterwards: nothing fails without it, but it simplifies the interface
substantially for a Wasm guest (see step 6).

| Workarounds applied | What fails | Where |
|---|---|---|
| none | `[EnforceRange]` inside `sequence<…>` | webidl2wit parser |
| 1 | `readTensor` overloaded with different return types | webidl2wit (`todo!()` panic) |
| 1–2 | `partial dictionary` | webidl2wit (`todo!()` panic) |
| 1–3 | `gpu-device` undefined (also `gpu-buffer`, `bigint`) | `wasm-tools` on the generated WIT |
| 1–4 | `bigint` undefined | `wasm-tools` on the generated WIT |
| 1–5 | nothing: valid WIT, 928 lines | |
| 1–6 | nothing: valid WIT, 656 lines | |

Workarounds 1–3 work around features `webidl2wit` does not have yet, and could be fixed upstream. Changes 4–6 are
design choices about what the WIT interface should look like (see the end).

## Step 0: no workarounds

```
Error: failed to parse entirety of input (stopped at 2629)
```

The parser gives only a byte offset. Byte 2629 is line 114 of the IDL, the start of this dictionary:

```webidl
dictionary MLOperandDescriptor {
  required MLOperandDataType dataType;
  required sequence<[EnforceRange] unsigned long> shape;
};
```

The parser does not accept an extended attribute (`[EnforceRange]`) on a type inside `sequence<…>`, even though WebIDL
allows it.

**Fix 1:** remove `[EnforceRange] ` everywhere. It only tells a JavaScript engine to throw instead of wrapping when a
number is out of range, WIT's `u32` has no such conversion, so nothing is lost.

## Step 1: after fix 1

```
thread 'main' panicked at crates/webidl2wit/src/translations.rs:127:13:
not yet implemented: WebIDL feature [different results for overloading] for item [read-tensor] is unsupported
```

webidl2wit hits a `todo!()`. `MLContext` has two `readTensor` methods:

```webidl
Promise<ArrayBuffer> readTensor(MLTensor tensor);
Promise<undefined> readTensor(MLTensor tensor, AllowSharedBufferSource outputData);
```

WIT has no overloading.

**Fix 2:** rename the second one to `readTensorInto`. In the WIT:

```wit
read-tensor: async func(tensor: borrow<ml-tensor>) -> array-buffer;
read-tensor-into: async func(tensor: borrow<ml-tensor>, output-data: allow-shared-buffer-source);
```

## Step 2: after fixes 1–2

```
thread 'main' panicked at crates/webidl2wit/src/translations.rs:127:13:
not yet implemented: WebIDL feature [partial dictionary] for item [MLOpSupportLimits] is unsupported
```

The same `todo!()`, now for `partial`. The WebNN spec defines the base interfaces once and then adds every operator
group in its own `partial` block , for example:

```webidl
partial interface MLGraphBuilder {
  MLOperand argMin(MLOperand input, [EnforceRange] unsigned long axis,
                   optional MLArgMinMaxOptions options = {});
  MLOperand argMax(MLOperand input, [EnforceRange] unsigned long axis,
                   optional MLArgMinMaxOptions options = {});
};

partial dictionary MLOpSupportLimits {
  MLSingleInputSupportLimits argMin;
  MLSingleInputSupportLimits argMax;
};
```

**Fix 3:** move the members of every `partial` block into the main `interface`/`dictionary` of the same name and
delete the partial block. The result means exactly the same in WebIDL.

## Step 3: after fixes 1–3

webidl2wit now writes a WIT file, with warnings:

```
Type gpu-device not found. Continuing anyway.
Type bigint not found. Continuing anyway.
Type gpu-buffer not found. Continuing anyway.
```

and `wasm-tools component wit` rejects it:

```
error: type `gpu-device` does not exist
     --> out3.wit:15:16
      |
   15 |     gpu-device(gpu-device),
      |                ^---------
```

`GPUDevice` and `GPUBuffer` come from the WebGPU spec, not from this IDL file. They are used by three members for
WebGPU interop:

```webidl
Promise<MLContext> createContext(GPUDevice gpuDevice);
Promise<MLTensor> createExportableTensor(MLTensorDescriptor descriptor, GPUDevice gpuDevice);
GPUBuffer exportToGPU(MLTensor tensor);
```

(webidl2wit turns the two `createContext` overloads into one function taking a variant, which is the
`gpu-device(gpu-device)` case above.) `wasm-tools` reports only the first error; the warnings show `bigint` is missing too.

**Fix 4:** drop these three members.

## Step 4: after fixes 1–4

```
Type bigint not found. Continuing anyway.
error: type `bigint` does not exist
     --> out4.wit:462:12
      |
  462 |     bigint(bigint),
      |            ^-----
```

From `typedef (bigint or unrestricted double) MLNumber;` (used by `constant(dataType, value)`, `clamp`'s `minValue`/
`maxValue` and `pad`'s `value`). JavaScript's `bigint` has no WIT type, so webidl2wit leaves the name as it is.

**Fix 5:** `typedef unrestricted double MLNumber;`.

## Step 5: after fixes 1–5

```
--> valid WIT (928 lines)
```

The guest and the host first ran MobileNetV2 with this WIT unedited, before step 6 was introduced.

## Step 6: buffers as byte lists

Not an error. WebNN takes and returns bytes as JavaScript buffer objects:

```webidl
MLOperand constant(MLOperandDescriptor descriptor, AllowSharedBufferSource buffer);
undefined writeTensor(MLTensor tensor, AllowSharedBufferSource inputData);
Promise<ArrayBuffer> readTensor(MLTensor tensor);
```

webidl2wit turns `ArrayBuffer`, `DataView` and every typed array into a WIT resource with their JavaScript methods
(`constructor`, `set`, `slice`, ...): 11 resources and about 270 of the 928 lines. A resource lives on the host, so to pass
one weight the guest has to create a `Uint8Array` of the right length, `set` its bytes, and pass the handle to
`constant`: three host calls, and the host has to implement the array types.

**Fix 6:** `AllowSharedBufferSource` and the `ArrayBuffer` that `readTensor` returns become `sequence<octet>`, which
webidl2wit translates to `list<u8>`. `readTensorInto` (the overload renamed in fix 2) is removed: it writes into a
buffer of the caller, and a list is passed by value.

```
--> valid WIT (656 lines)
```

This is `wit/webnn.wit`, used unedited by the guest and the host. Running MobileNetV2 takes 298 host calls instead of
668, and the guest imports 19 functions and 7 resource types instead of 22 and 18.