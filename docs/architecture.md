# Architecture

## Crates

| Crate | Path | Role |
|---|---|---|
| `object-recognizer` | `src/` | Aggregate `Recognizer` (segmenter + extractor + vector DB); `into_parts` splits it for fine-grained locking |
| `object-recognizer-subject-cutout` | `subcrates/subject-cutout` | `Segmenter`: U2Net (int8, 256² input) saliency → per-subject square cutouts |
| `object-recognizer-clean-plate` | `subcrates/clean-plate` | `CleanPlate`: fixed-camera cutout by difference against an empty-scene reference; no model |
| `object-recognizer-feature-extraction` | `subcrates/feature-extraction` | `FeatureExtractor`: MobileNetV4 embedding of a cutout |
| `object-recognizer-vecdb` | `subcrates/vecdb` | `VecDb` over qdrant-edge; locks internally |
| `object-recognizer-runtime-config` | `subcrates/runtime-config` | Per-model ORT thread budgets (`ORT_SEG_THREADS`, `ORT_EMB_THREADS`) |
| `image-resize` | `subcrates/image-resize` | Fast resizing |
| `object_recognizer_ffi` | `ffi/` | `RecognizerWrapper` for C# (boltffi); one mutex per model |
| `object-recognizer-bin` | `bin/` | axum HTTP server with OpenAPI docs at `/docs` |

MobileNetV4 has no mask input; it only sees "object on a flat grey square". The U2Net mask is
used before it: the subject is cropped, its edges alpha-blended, and it's centred on a
`SQUARE_BG` canvas. `mobilenetv4_embedding.onnx` has mean/std normalization baked in (exported
with `export_mobilenet.py --bake-preprocess`), so Rust feeds pixel/255, and `SQUARE_BG`
(ImageNet mean × 255) becomes exactly 0 inside the model.

**Cutout mode** (`Segmentation` in the core, `SegmentationMode` in the FFI): `U2Net` (default)
or `CleanPlate`. Clean plate compares the frame with an empty-tray reference (colour-based, so
shadows mostly don't count; global lighting drift is divided out). The mask is made on the
tray-cropped frame first; then only the **largest** changed region is cut out tight and fitted,
aspect kept, into the 224² `SQUARE_BG` square (`PlateOutput::Zoom`), exactly like a U2Net
cutout. An empty tray gives no subject. (Until 2026-12-01 the app embedded `PlateOutput::Grey`,
the whole frame stretched to 224² with the background greyed; see
[evaluation.md](evaluation.md#clean-plate-grey-vs-zoom-2026-12-01) for why that was dropped.) It needs a
fixed camera and a reference taken from frames prepared exactly like the queries. The two modes
produce different embeddings: switching means retraining. Evaluation:
[evaluation.md](evaluation.md#clean-plate-2026-11-26).

Only two functions touch an ONNX Runtime session: `Segmenter::run_raw` and
`FeatureExtractor::run`. Everything around them (resize, normalize, mask post-processing) is
pure and runs outside the model lock (Tasks 1, 2, 5).

## Consumers

```mermaid
flowchart LR
    App["C# app (windesktop-ss-generic)"]
    FFI["object_recognizer_ffi.dll (load-dynamic)"]
    ORTd["onnxruntime.dll shipped with the app"]
    Srv["object-recognizer-bin (static ONNX Runtime)"]
    DB["Local vector DB (%APPDATA%/smartLabel/recognizer)"]

    App -->|"cutout + embed (fallback)"| FFI
    FFI --> ORTd
    App -->|"POST /cutout-embed (JPEG)"| Srv
    App -->|"search, insert, count, delete"| FFI
    FFI --> DB
```

- **Local path:** the app calls the FFI for everything (segment, embed, search).
- **Server path:** when `recognizerServerUrl` is set and `/health` passes, the app sends the
  frame to `POST /cutout-embed` and gets one embedding per subject back. **The vector DB always
  stays local**; search and inserts still go through the FFI.
- If a server request fails mid-way, the app redoes it locally and marks the server down until
  the next health check. Details in [client-integration.md](client-integration.md).

## One recognition, end to end (server path)

1. App captures a frame and downscales it so the long edge is at most 1024 px.
2. App encodes JPEG q85 (about 40 KB for 640×480) and posts it to `/cutout-embed?side=224`.
3. Server: decode → U2Net segmentation → one 224² square per subject → MobileNetV4 per square.
4. App searches the local DB once per subject embedding, merges hits (best score per point id,
   top n), then groups by SKU.
