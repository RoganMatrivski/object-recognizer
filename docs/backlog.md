# Backlog: from MVP to production

Written 2026-11-26. Ordered by how expensive an item gets the longer it waits. Sources: the
work in [README.md](README.md#decision-log), `docs/tasks/`, and review of the code.

**Next, if picking:** the version stamp, the empty-tray check, then provider selection with
`configure_runtime`. (The Task 7 question turned out not to be a bug, and the evaluation set
exists.)

## P0: before collecting real training data

Each of these changes embeddings, and changed embeddings make existing sample DBs stale.

- [x] **Task 7 normalization question: not a bug.** `mobilenetv4_embedding.onnx` was exported
  with `--bake-preprocess`: its graph starts with `(image - mean) / std` (from
  `export_mobilenet.py`). So feeding pixel/255 is correct, and `SQUARE_BG` (ImageNet mean × 255)
  normalizes to exactly 0 inside the model, which is the intended padding. Caveat: the unused
  `mobilenetv3_embedding.onnx` is **not** baked; switching back to it would need
  mean/std normalization in Rust. Keep the export's `.json` sidecar next to the model next time.
- [x] **Kiosk collects its own evidence.** Every training sample and recognition is saved
  with its photo, weight, cutout mode and tray area, plus what was actually picked; the debug
  page labels searches with a tap. See
  [client-integration.md](client-integration.md#evidence-log-real-usage-as-test-data).
  Follow-ups: teach `tools/eval` to replay `events-*.jsonl` (gallery = `sample` photos,
  queries = labeled `recognition` photos); log the item area once the FFI exposes the
  clean-plate mask; move to SQLite with the `items` table.
- [ ] **Model and embedding version stamp.** Store a model ID and embedding dimension with the
  DB and report them from `/health`. The client should refuse to mix server and local
  results, or open an old DB, across versions. Today nothing detects a mismatch.
- [x] **Evaluation set.** `tools/eval` plus the `samplead` photos; see
  [evaluation.md](evaluation.md). Still wanted: more photos per SKU, more sessions, real SKUs.
- [x] **Validate the JPEG trade-off.** No accuracy loss vs PNG
  ([evaluation.md](evaluation.md#what-it-shows)).
- [ ] **Empty tray gets classified.** The segmenter finds a "subject" on an empty tray, and it
  matches at about 0.9, above many correct matches. Needs a non-score check: segmentation
  area or confidence, the scale's weight, or trained "empty" samples.
- [ ] **Decide: drop the mask step?** On the `samplead` set, embedding the whole frame (or a
  tray crop) was about 10× faster and much better across sessions (about 80% vs 50% top-1) than U2Net
  cutouts ([evaluation.md](evaluation.md#masking-vs-no-masking-2026-11-26)). It changes every
  embedding, so decide before collecting real data. Possible shape: configurable tray crop
  rectangle per installation, "empty tray" trained as a class, U2Net kept as an option for
  multi-item weighing. **New candidate: clean plate** (diff against an empty-tray reference,
  refreshed whenever the scale reads 0 kg). First test: about 94% top-1 vs 75% for U2Net on the
  same photos, a few ms instead of ~220 ms, and it detects the empty tray
  ([evaluation.md](evaluation.md#clean-plate-2026-11-26)). Needs the v2 photo set to check
  lighting changes, shadows, bags and hands. **v2 session A (2026-11-30):** with photos
  cropped to the tray, U2Net, tray crop and clean plate are all within noise (82–89% top-1);
  the `samplead` gap came from clutter. The case for dropping U2Net is now speed, not accuracy
  ([evaluation.md](evaluation.md#photo-shoot-set-v2-session-a-2026-11-30)). Waiting on session B.
- [x] **Tray crop (ROI) in the app.** Tray setup page (drag a box on the live view), saved per
  installation, applied before every cutout method; see
  [client-integration.md](client-integration.md#tray-area-camera-crop).
- [ ] **4-corner tray mask.** An angled camera sees the tray as a trapezoid, so the rectangle
  keeps some off-tray corners; a polygon mask (grey outside) would remove them.
- [x] **Clean plate shipped behind a setting** (`segmentationMode`, default U2Net): subcrate
  `clean-plate`, core `Segmentation`, FFI `SegmentationMode` + plate calls, C# Settings toggle,
  auto refresh on the landscape Scale/Sale pages, debug page "Set empty tray". See
  [client-integration.md](client-integration.md#cutout-mode-u2net-or-clean-plate). Follow-ups:
  - [ ] Server support (`/cutout-embed` with a plate, or a plate endpoint); today plate mode is
    local only.
  - [ ] Ignore changed regions touching the frame edge (hands, people), or crop to the tray.
  - [ ] Size / weight-per-area re-ranking for look-alikes (the mask gives the area).
  - [ ] `PlateOutput::Zoom` per subject for several different items on the tray.
  - [ ] Portrait pages (`Pages/Scale`, `Pages/Sale`, `Pages/Landing`) don't refresh the plate
    or show the toggle, and saving settings there drops `segmentationMode`.
- [ ] **`u2netp` (lite mode) is broken:** the model expects 320² input but the segmenter always
  feeds 256² (`INPUT_SIZE` in `subject-cutout`). Make the input size per model, or re-export
  `u2netp` at 256. Affects `Recognizer::new_embedded_lite` and the FFI's lite option.
- [ ] **Cross-session accuracy is about 50% top-1** (with the mask step). Recognition across cameras or setups is weak
  for look-alike produce. Decide the training guidance (train per store and camera, several
  placements per product) and re-measure as the pipeline changes.

## P1: needed for a real deployment

### Runtime and execution providers
See [execution-providers.md](runtime/execution-providers.md) and
[onnxruntime-linking.md](runtime/onnxruntime-linking.md).

- [ ] Provider selection: the shared subcrates take a "configure providers" callback and
  enable no `ort` features; the by-name helper and per-model lists (`SEGMENTER_EP`,
  `EMBEDDER_EP`) live in `runtime-config`; log which provider each model got.
- [ ] FFI `configure_runtime(path: Option<String>, …)` using `ort::init_from`. A path avoids the
  System32 `onnxruntime.dll` on Windows; `None` uses the default lookup, as Android needs.
- [ ] Pick one ONNX Runtime version across Windows, Android and vendor builds; build the FFI
  with the matching `api-XX`.
- [ ] Windows client: ship the DirectML build (`ort\directml\`) and a `recognizerRuntime` setting.
- [ ] `default-members` in the root `Cargo.toml`, to close the
  [feature-unification trap](runtime/onnxruntime-linking.md#the-feature-unification-trap).

### Server
See [http-server.md](server/http-server.md).

- [ ] Narrow the model-lock scope in the handlers (`prepare_input` → lock → `run_raw`/`run` →
  post-process), as the FFI already does. Matters once two devices share one server.
- [ ] API key auth; TLS through a reverse proxy.
- [ ] Structured JSON errors, for example `422 {code: "no_subject"}`, instead of `text/plain`.
- [ ] Graceful shutdown that flushes the vector DB.
- [ ] Tests: `bin/` has none.
- [ ] Hosting: check the VPS CPU (`nproc`, `lscpu | grep -i vnni`) and `ORT_SEG_THREADS`; a region
  closer to clients; OpenVINO if it's an Intel CPU.

### Client (C#, `windesktop-ss-generic`)
- [ ] Setup docs for the network path. The Tailscale relay vs direct connection issue is
  deployment, but needs to be written down.
- [ ] Hide the Vector Search Debug page behind a flag in production builds.

### Android
Plan in the 2026-11-26 discussion. Library module: `android/` (see client-integration.md).

- [ ] Sample app (the library module exists: `android/`).
- [x] boltffi Kotlin target (`[targets.android]`, arm64 + x86_64, `boltffi pack android`).
- [ ] AAR with `onnxruntime-android` as an `api` dependency; Kotlin loads `onnxruntime` then
  `object_recognizer_ffi`; R8 keep rules for the bindings.
- [ ] 16 KB page alignment (NDK r28+, or `-Wl,-z,max-page-size=16384`), a
  `readelf -d … | grep NEEDED` check, and an AAR version matching the FFI's `api-XX`.
- [ ] Model size: about 83 MB embedded per ABI. Drop `embed-u2netp` now; later ship the models as
  uncompressed assets, copied to `filesDir` and loaded by path.
- [ ] Check the stripped `.so` size for `qdrant-edge`'s `charabia` / `jieba-rs` tokenizer
  dictionary; turn it off if full-text search isn't needed.
- [ ] XNNPACK by name (`intra_op_num_threads` on the provider, session intra-op threads = 1), and
  measure how much of U2Net it actually takes.
- [ ] (Not MVP) NNAPI: typed `nnapi` feature in the FFI's Android-only dependencies, registered
  through the callback.

## P2: quality and operations

- [ ] **Task 6:** the 1/2/4-thread benchmark, search p99 latency while inference runs, and a
  30 s soak test.
- [ ] **Task 1 test:** `instance_squares_consistency` can't fail (two calls on a black mask,
  lengths only). Replace it with a real equivalence test behind `embed-u2net`.
- [ ] **Trace bug:** `Segmenter::mask_small` reports `resize_ms` and `prep_ms` over the same span
  (visible in server logs as near-identical values).
- [ ] **CI:** build matrix for the Windows FFI, the Linux server via Docker, and Android; always
  build with `-p`; run the tests.
- [ ] **Data sync,** only if devices must share samples. Each device's DB is standalone today; the
  server has `/vecdb/export` and `/vecdb/import`.
- [ ] OpenVINO: check whether int8 U2Net masks differ visibly from CPU; use `with_cache_dir` to
  avoid the 1.6 s compile on every start.
- [ ] `Server-Timing` on the other image endpoints (only `/cutout-embed` has it).

## Housekeeping

- [x] `test-vecdb` moved to `examples/test-vecdb`, standalone (own `[workspace]`).
- [x] Profile sections in non-root packages are ignored, and Cargo warns on every build (for
  example `ffi/Cargo.toml`'s `[profile.dev.package."*"]`). Move them to the root or delete them.
- [ ] `docs/tasks/` still says `ort` rc.14; the pin is `=2.0.0-rc.15`.
- [ ] Large unused models in the repo: `u2net.onnx` (176 MB fp32), `u2net_int8.onnx`,
  `mobilenetv3_embedding.onnx`. Remove them or move them to Git LFS.
- [ ] No root `README.md`; add a short one pointing to `docs/`.
