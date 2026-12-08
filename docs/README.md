# object-recognizer docs

Notes on how the project is put together and why, grouped by concern. `tasks/` holds the
original refactor plan (Tasks 1–7); the files here describe what exists and what was decided
since.

| Doc | Covers |
|---|---|
| [getting-started/rust.md](getting-started/rust.md) | **Start here (Rust):** install, models, first run, the `Recognizer` API |
| [getting-started/csharp.md](getting-started/csharp.md) | **Start here (C#):** building the bindings, csproj setup, first run, the `RecognizerWrapper` API |
| [getting-started/android.md](getting-started/android.md) | **Start here (Android/Kotlin):** JitPack dependency, shipping the models, first run, the API |
| [architecture.md](architecture.md) | Crates, the two consumers (C# app via FFI, HTTP server), request flow |
| [runtime/onnxruntime-linking.md](runtime/onnxruntime-linking.md) | Static vs `load-dynamic`, how the ONNX Runtime library is found, versions, **the workspace feature-unification trap** |
| [runtime/execution-providers.md](runtime/execution-providers.md) | How the hardware backend (CPU, DirectML, OpenVINO, …) is chosen, feature flags vs by-name registration, measured results |
| [server/http-server.md](server/http-server.md) | Endpoints, `Server-Timing`, configuration, Docker, measured latency |
| [client-integration.md](client-integration.md) | How the C# app (`windesktop-ss-generic`) uses the server and falls back to the local core |
| [evaluation.md](evaluation.md) | The `tools/eval` accuracy tool and its results |
| [backlog.md](backlog.md) | What's left to take the project from MVP to production, by priority |

## Decision log

| Date | Decision | Where |
|---|---|---|
| 2026-11-26 | C# client keeps `load-dynamic`; server stays statically linked | [linking](runtime/onnxruntime-linking.md#decision) |
| 2026-11-26 | Workspace feature unification is a known trap; not fixed yet (MVP). Always build the server with `-p object-recognizer-bin` | [linking](runtime/onnxruntime-linking.md#the-feature-unification-trap) |
| 2026-11-26 | For the MVP, request execution providers **by name** through the C API, not through `ort` feature flags | [execution providers](runtime/execution-providers.md#decision) |
| 2026-11-26 | Client sends frames to the server as JPEG (q85) after downscaling to ≤1024 px; server and local embeddings are no longer bit-identical | [client](client-integration.md#upload-format) |
| 2026-11-26 | JPEG q85 upload confirmed: no accuracy loss vs PNG on the `samplead` set | [evaluation](evaluation.md#what-it-shows) |
| 2026-11-26 | `/cutout-embed` returns a `Server-Timing` header (recv, decode, cutout, embed, total) | [server](server/http-server.md#server-timing) |
