# Execution providers (EPs)

ONNX Runtime makes two separate choices: **which library** is used (see
[onnxruntime-linking.md](onnxruntime-linking.md)) and **which execution provider** runs each
model inside it. This page covers the second.

## How an EP gets chosen

- Each `Session` is given a priority list of providers when it's built
  (`SessionBuilder::with_execution_providers`).
- Each provider in the list is tried in order. It is skipped (silently, by default) if the
  loaded library wasn't built with it, its DLLs or drivers are missing, or the hardware isn't
  there. `.error_on_failure()` on a provider makes that a hard error instead.
- ONNX Runtime then splits the graph: each node runs on the first provider that supports it,
  and anything left falls back to CPU.
- **Nothing is chosen automatically.** A library that includes DirectML or OpenVINO still runs
  everything on CPU unless the code asks for that provider. Swapping the DLL alone is not
  enough.

**Current state:** the session builders in `subject-cutout` (two constructors) and
`feature-extraction` (`build_session`) register no providers, so both models run on the CPU
provider everywhere.

## Two ways to request a provider

### Typed, through `ort` feature flags

```rust
builder.with_execution_providers([ep::OpenVINO::default().with_device_type("CPU").build()])?
```

- `ep::OpenVINO`, `ep::DirectML` and so on only exist when the matching `ort` feature is on
  (`#[cfg(feature = "openvino")]` in `ort/src/ep/mod.rs`).
- With `load-dynamic`, the feature only adds the Rust type. Without it, the feature also changes
  which pyke build is downloaded and linked, which runs into the
  [feature-unification trap](onnxruntime-linking.md#the-feature-unification-trap).

### By name, through the C API (no feature needed)

ONNX Runtime's generic `SessionOptionsAppendExecutionProvider(name, keys, values)` takes the
provider as a string. `ort` exposes the raw API (`ort::api()`) and the builder pointer
(`AsPointer::ptr_mut`), so it can be called directly:

```rust
use ort::{AsPointer, session::builder::SessionBuilder};
use std::ffi::{CStr, CString};

/// Generic `SessionOptionsAppendExecutionProvider(name, keys, values)`.
fn append_ep_by_name(b: &mut SessionBuilder, name: &str, opts: &[(&str, &str)]) -> Result<(), String> {
    let name = CString::new(name).unwrap();
    let keys: Vec<CString> = opts.iter().map(|(k, _)| CString::new(*k).unwrap()).collect();
    let vals: Vec<CString> = opts.iter().map(|(_, v)| CString::new(*v).unwrap()).collect();
    let kp: Vec<_> = keys.iter().map(|k| k.as_ptr()).collect();
    let vp: Vec<_> = vals.iter().map(|v| v.as_ptr()).collect();
    let api = ort::api();
    let status = unsafe {
        (api.SessionOptionsAppendExecutionProvider)(b.ptr_mut(), name.as_ptr(), kp.as_ptr(), vp.as_ptr(), kp.len())
    };
    if status.0.is_null() {
        return Ok(());
    }
    let msg = unsafe { CStr::from_ptr((api.GetErrorMessage)(status.0)) }.to_string_lossy().into_owned();
    unsafe { (api.ReleaseStatus)(status.0) };
    Err(msg)
}
```

- Accepted names (from ONNX Runtime's own error for an unknown name): `DML`, `QNN`,
  `OpenVINO`, `SNPE`, `XNNPACK`, `WEBNN`, `WebGPU`, `AZURE`, `JS`, `VitisAI`, `CoreML`,
  `NvTensorRtRtx`, `MIGraphX` (each also accepts its `...ExecutionProvider` form).
- **Not covered:** CUDA, TensorRT and ROCm have their own C functions; they need `ort`'s
  typed API and its features.
- Options are plain strings (for example `device_type=CPU`), so typos only show up when the
  model loads. An unknown name returns an error, and the session continues on CPU.

### Comparison

| | Feature flags | By name |
|---|---|---|
| Type safety | Typed options | Strings |
| Wiring | Forwarded features in 2 subcrates, `#[cfg]` at each use, per-crate choices | One small `unsafe` helper |
| Unification risk | Real; needs `-p` discipline | None |
| Coverage | Every EP `ort` supports | The named list above (no CUDA, TensorRT, ROCm) |

## Decision

**MVP: register providers by name.** DirectML and OpenVINO are both on the by-name list, and it
avoids the feature-unification trap without any cross-crate wiring. Revisit (move to typed
feature flags) if CUDA or TensorRT is ever needed.

Planned shape (not implemented yet):

- `runtime-config` reads a per-model priority list, for example
  `SEGMENTER_EP=openvino,dml,cpu` and `EMBEDDER_EP=cpu`, defaulting to CPU.
- The three session builders apply it and log which provider each model actually got.
- The FFI gets `configure_runtime(dylib_path, segmenter_eps, embedder_eps)`, called once before
  the recognizer is created; it uses `ort::init_from(path)`.

Choose **per model**: the measurements below show OpenVINO halving U2Net but slowing
MobileNetV4.

## Measured results

All on the dev desktop's CPU or GPU, 4 intra-op threads, dummy input (all 0.5), runs after
session load. Indicative only; benchmark on the target machine.

### DirectML (pyke static build, ONNX Runtime 1.31)

| MobileNetV4 | Placement | Run time |
|---|---|---|
| No EP requested | All 88 nodes on `CPUExecutionProvider` | about 6–7 ms |
| `ep::DirectML` | 1 fused node on `DmlExecutionProvider` | about 4.1–4.4 ms after warm-up |

The library reported DirectML as available in both cases; only the request changed placement.

### OpenVINO (`Intel.ML.OnnxRuntime.OpenVino` 1.24.1, loaded with `load-dynamic`, `api-24`)

| Model | No EP requested | OpenVINO (`device_type=CPU`) |
|---|---|---|
| U2Net int8 256² | 755 nodes on CPU, **94–122 ms** | 1 node on OpenVINO, **47–57 ms** |
| MobileNetV4 | 88 nodes on CPU, 5.4–6.6 ms | 6.9–8.5 ms (slower) |
| Session load, U2Net | 208 ms | 1.6 s (OpenVINO compiles the model; `with_cache_dir` should help on later starts) |

By-name registration (`"OpenVINO"`, built **without** `ort`'s `openvino` feature) gave the same
placement and timings (U2Net 42–56 ms).

Not yet checked: whether U2Net masks under OpenVINO differ visibly from CPU (int8 results may
differ slightly).

## Which ONNX Runtime build provides what

No single build includes every provider; each vendor ships its own.

| Package | Providers | Hardware |
|---|---|---|
| `Microsoft.ML.OnnxRuntime` | CPU | Any |
| `Microsoft.ML.OnnxRuntime.DirectML` | DirectML + CPU | Any DirectX 12 GPU on Windows (Intel, AMD, NVIDIA) |
| `Intel.ML.OnnxRuntime.OpenVino` | OpenVINO + CPU | Intel CPU, integrated GPU, NPU |
| `Microsoft.ML.OnnxRuntime.Gpu` | CUDA (+ TensorRT) + CPU | NVIDIA; CUDA and cuDNN installed separately |
| `Microsoft.ML.OnnxRuntime.QNN` | QNN | Qualcomm NPU |

ONNX Runtime has **no Vulkan provider**. WebGPU (on Dawn, which uses Vulkan, D3D12 or Metal)
is the closest, and less mature than DirectML.

## Shipping multiple builds with the C# client (plan)

Several of these NuGet packages can't be referenced normally side by side, because each drops
its own `onnxruntime.dll` into the output folder. Reference them with
`GeneratePathProperty="true" ExcludeAssets="all"` and copy each package's
`runtimes\win-x64\native\*.dll` into its own folder (`ort\directml\`, `ort\openvino\`), then pass
the chosen path to `configure_runtime`.

- MVP: ship only the DirectML build; it falls back to CPU where there's no usable GPU.
- All shipped builds must support the FFI's compiled API version (see
  [linking pitfalls](onnxruntime-linking.md#pitfalls)).
- Unverified: whether the OpenVINO plugin DLLs load from their subfolder on their own. The test
  added that folder to `PATH`. If needed, add it to the DLL search path
  (`SetDllDirectory` / `AddDllDirectory`) before loading.
