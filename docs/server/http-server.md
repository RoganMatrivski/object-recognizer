# HTTP server (`bin`)

axum server exposing the recognizer over HTTP. OpenAPI docs at `/docs` (Scalar UI) and
`/openapi.json`.

## Endpoints

| Endpoint | Purpose |
|---|---|
| `POST /cutout-embed?side=224[&images=true]` | **Used by the C# client.** Segments the upload, squares each subject to `side`, returns one embedding per subject (and the square as base64 PNG if `images=true`) |
| `POST /cutout?side=` | Squared cutouts only, as base64 PNGs |
| `POST /embedding` | Embedding of the whole upload, no cutout |
| `/vecdb/*` | Points, search, count, export/import, maintenance on the server's own DB (the C# client doesn't use these; its DB is local) |
| `GET /health` | Liveness; the client polls it every 5 s |

Image uploads are multipart, field `image` (JPEG, PNG or WebP), up to 32 MiB.

## Server-Timing

`/cutout-embed` returns a standard `Server-Timing` header, in milliseconds:

```
server-timing: recv;dur=10.9, decode;dur=20.9, cutout;dur=116.7, embed;dur=12.9, total;dur=162.1
```

| Entry | Meaning |
|---|---|
| `recv` | Time spent receiving the request body after the handler started, i.e. how long the upload took from the server's side |
| `decode` | Image decode |
| `cutout` | Segmentation and squaring, **including any wait for the segmenter lock** |
| `encode` | Only with `images=true`: PNG/base64 of the squares |
| `embed` | Sum over all subjects |
| `total` | Whole handler, including `recv` |

Server work = `total − recv`. The C# debug page shows this split next to the client-measured
upload/wait/download. Implemented with `common::ServerTiming` (`bin/src/handler/common.rs`);
other endpoints don't send it yet.

## Configuration

- CLI: `--listen <addr>` (default `127.0.0.1:3000`), `--data-dir <path>` (vector DB), `-v`/`-vv`/`-vvv`
  for info/debug/trace logs. The trace level includes the segmenter's per-stage breakdown.
- Env: `ORT_SEG_THREADS`, `ORT_EMB_THREADS` (per-model ONNX Runtime thread counts; defaults are
  computed from physical cores in `runtime-config`), `RUST_LOG`.

## Building and Docker

- **Always build with `cargo build -p object-recognizer-bin`.** A workspace-wide build leaks
  `load-dynamic` from the FFI crate and produces a server that can't load models. See
  [the feature-unification trap](../runtime/onnxruntime-linking.md#the-feature-unification-trap).
- `bin/Dockerfile` (build from the workspace root) already uses `-p`. `.dockerignore` excludes
  `.cargo/`, so the MSVC-only `/MD` flags in `.cargo/config.toml` don't apply inside the image.
- The image links pyke's static Linux x64 CPU build. For an Intel VPS, `--features openvino` on
  `bin` selects pyke's OpenVINO build (it exists on its own for Linux x64); the EP must also be
  requested in code (see [execution-providers.md](../runtime/execution-providers.md)).

## Measured latency (2026-11-26)

`/cutout-embed`, one subject, as reported by the client debug page and `Server-Timing`.

| Setup | Upload | Client total | `recv` | Server work | Network share |
|---|---|---|---|---|---|
| Server on the dev desktop, curl from the same machine, 1080p PNG 4.4 MB | — | about 180 ms | 11 ms | about 150 ms | — |
| Client → desktop over Tailscale **relay** (DERP `sin`), 640×480 PNG 367 KB | PNG | 1698 ms | 1310 ms | 145 ms | 91% |
| Client → Tokyo VPS, PNG 369 KB | PNG | 635 ms | 201 ms | 317 ms | 50% |
| Client → Tokyo VPS, JPEG q85 40 KB | JPEG | **546 ms** | 135 ms | 312 ms | 43% |

What the numbers showed:

- The relay limited throughput to about 2–4 Mbit/s and was the whole problem in that setup. The
  client and server were on the same `172.16.30.x/24` Wi-Fi subnet, yet Tailscale didn't get a
  direct connection, probably because of Wi-Fi client isolation or the firewall.
- The client's own "upload" figure understates the real upload: it ends when the body is
  handed to the OS, which keeps sending in the background. `recv` is the reliable figure.
- On the Tokyo VPS, `cutout` takes about 262 ms against about 127 ms on the desktop. The VPS CPU is
  now the largest cost. Worth checking: `nproc`, the `ORT_SEG_THREADS` value, and
  `lscpu | grep -i vnni` (int8 U2Net is much faster with VNNI), then OpenVINO if it's an Intel CPU.
- The remaining network time on the VPS is mostly round-trip latency to Tokyo; a server closer
  to the clients (Singapore or Jakarta) would cut it.

## Known gap: lock scope

`cutout::subject_squares` and `embedding::embed` call `instance_squares` / `extract` while
holding the model mutex, so each lock covers pre- and post-processing, not just inference. The
FFI already does the narrow version (`prepare_input` → lock → `run_raw`/`run` → post-process
outside the lock). This only matters once several clients share one server; it is about a
10-line change with no output difference.
