# ONNX Runtime linking

`ort` (pinned `=2.0.0-rc.15`) can get the ONNX Runtime library two ways. This project uses
both: the FFI crate loads it at runtime, the server links it in.

## The two modes

### Static (default features; used by `bin`)

- At build time `ort-sys` downloads a prebuilt ONNX Runtime from pyke's CDN, picked by target
  and the enabled EP features (table in `ort-sys/build/download/dist.tsv`), and links it
  statically. Cached under `%LOCALAPPDATA%\ort.pyke.io\dfbin\<target>\<hash>`.
- `ORT_LIB_LOCATION` / `ORT_LIB_PATH` link a custom build instead.
- Result: one self-contained binary; the library and its EP set are fixed at compile time.
- On Windows x64 the default download is pyke's **DirectML** build, which is why
  `DirectML.dll` sits next to the server binary. It is not used unless requested (see
  [execution-providers.md](execution-providers.md)).

### `load-dynamic` (used by `ffi`)

- `ort/load-dynamic` turns on `ort-sys/disable-linking`. The `ort-sys` build script then
  **returns before downloading or linking anything**, even if `download-binaries` is on
  (verified in `ort-sys/build/main.rs` and in the build outputs under
  `target/*/build/ort-sys-*/output`).
- On the first ORT call, `ort` loads the library:
  1. the path given to `ort::init_from(path)`, if called (the FFI does not call it today);
  2. else `ORT_DYLIB_PATH`;
  3. else `onnxruntime.dll` through the normal Windows DLL search order (exe directory,
     System32, `PATH`).
- It then asks for the compiled API version (`api-31` by default). An older DLL makes it panic
  with "Failed to initialize ORT API".
- The library is loaded **once per process**; switching builds needs a restart.

## Pitfalls

- **System32 copy.** Recent Windows versions ship an older `C:\Windows\System32\onnxruntime.dll`.
  If the app's own copy is missing, that one loads and the API-version panic follows.
  Calling `ort::init_from` with an explicit path avoids it.
- **Version pinning.** With `load-dynamic`, every DLL you ship must support the API version
  the FFI is compiled for. Vendor builds lag behind Microsoft's (Intel's OpenVINO package was
  1.24.1 when tested), so compile with `default-features = false` plus `api-24` (or whichever is
  oldest) if you ship them.
- **The C# app gets `onnxruntime.dll` from NuGet** (`Microsoft.ML.OnnxRuntime` 1.31.0 in
  `WpfApp1.csproj`). No C# code uses ONNX Runtime directly; the package only ships the DLL.

## The feature-unification trap

> **Known issue, not fixed (MVP).** Build the server with `cargo build -p object-recognizer-bin`.
> A plain `cargo build` at the workspace root produces a server binary that cannot load models.

When one `cargo build` compiles several crates that share a dependency, Cargo builds that
dependency **once** with the **union** of every crate's features. Checked with
`cargo tree -e features -i ort-sys`:

| Command | `ort-sys` features (relevant part) |
|---|---|
| `cargo build -p object-recognizer-bin` | `download-binaries`, `copy-dylibs` → static, as intended |
| `cargo build` / `--workspace` | the same **plus `disable-linking`**, leaked from `ffi`'s `load-dynamic` |

Consequences:

1. **Today:** a workspace-wide build turns the server into a `load-dynamic` build. It then
   looks for an `onnxruntime` library at runtime that nobody ships and panics on the first
   model load. The Dockerfile uses `-p object-recognizer-bin`, so Docker images are fine.
2. **If EP feature flags are added in the shared subcrates** (`subject-cutout`,
   `feature-extraction`), `bin` inherits them too. A static build then needs a pyke build with
   all of those EPs together. None exists for `openvino` + `directml`, so the server would fail
   to link on every target. This is why the MVP registers EPs by name instead
   (see [execution-providers.md](execution-providers.md#decision)).

Fixes when it matters:

- Add `default-members = ["bin"]` (or similar) to the root `Cargo.toml`, so a bare
  `cargo build` only builds the server.
- If EP feature flags are ever used: subcrates **forward** features
  (`openvino = ["ort/openvino"]`) instead of enabling them, every EP use sits behind
  `#[cfg(feature = "...")]`, and each top-level crate picks its own set. Always build with `-p`.

## Decision

| Consumer | Mode | Why |
|---|---|---|
| C# client (`ffi`) | `load-dynamic` | Client hardware varies. One Rust build can use whichever ONNX Runtime build is shipped next to it (DirectML, OpenVINO, …) without recompiling |
| Server (`bin`) | static | Hardware is known per deployment. One self-contained binary, no DLL to manage. Pick the pyke build per target (for example `--features openvino` on an Intel x64 Linux box) |

### Trade-offs, for reference

| | Static | `load-dynamic` |
|---|---|---|
| Shipping | One file | Ship and manage DLLs (OpenVINO adds about 100 MB of plugins) |
| Failure mode | Build-time link error | Runtime: missing DLL, wrong DLL, version panic |
| Changing EP support | Rebuild | Swap or choose a DLL, restart |
| EP combinations | Only what pyke publishes per target, or build ONNX Runtime yourself | Any build, including vendor builds |
| Rust EP features | Change which build is downloaded and linked | Only make the Rust types available; no build effect |

pyke builds available for rc.15 (from `dist.tsv`):

| Target | Builds |
|---|---|
| Windows x64 | `directml` · `webgpu` · `openvino` · `nvrtx,directml` · `cuda13,tensorrt,nvrtx,directml` |
| Linux x64 | `none` · `openvino` · `webgpu` · `nvrtx` · `migraphx` · `cuda13,tensorrt,nvrtx` |
| Linux arm64 | `none` · `cuda13,tensorrt,nvrtx` |
| Windows arm64 | `directml` |

Asking a static build for a combination that isn't listed fails at link time with "no builds
available that satisfy the requested feature set". `lax-feature-matching` instead picks the
closest build and silently leaves out the missing EPs.
