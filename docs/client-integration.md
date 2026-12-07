# C# client integration

How the WPF app in `windesktop-ss-generic` (branch `robin/dev/ai-rewrite`) uses this project. The
code lives in that repo; paths below are relative to it.

## Entry point

Everything goes through `Services/RecognizerService.cs`:

| Method | Used by | Does |
|---|---|---|
| `ClassifyAsync(frame, topN, minScore)` | Scale and Sale pages | Embeddings per subject → search each → merge → group by SKU |
| `AddSampleAsync(frame, sku)` | Learning and Scale pages | Embeddings per subject → insert each with `{ "sku": … }` |
| `GetSampleCountsAsync`, `DeleteSkuAsync` | Learning pages | Local vector DB only |
| `SearchDebugAsync(frame, k, backend)` | Vector Search Debug page | Same path as classify, with timings; `backend` = `Auto`, `Local` or `Server` |

The vector DB is always local (`%APPDATA%\smartLabel\recognizer`), through the FFI. Only cutout
and embedding can run on the server.

## Server vs local

- **Setting:** `recognizerServerUrl` in `%APPDATA%\smartLabel\settings.json`. Empty or invalid
  means local only. Changing it takes effect without a restart.
- **Health:** `Services/Recognizer/RecognizerServerHealth.cs` polls `GET /health` every 5 s
  (2 s timeout). The server path is used only while the last check passed.
- **Request:** `Services/Recognizer/ServerEmbeddingSource.cs` posts to
  `/cutout-embed?side=224` with a 10 s timeout.
- **Fallback:** on a timeout, connection error or 5xx, the request is redone locally and the
  server is marked down until the next good health check.
- **HTTP client:** `UseProxy = false` (the Windows system proxy added hundreds of ms per
  request), idle connections kept for 5 minutes, 3 s connect timeout.

## Cutout mode: U2Net or clean plate

- **Setting:** `segmentationMode` in `settings.json` (`"u2net"`, the default, or `"cleanPlate"`);
  a checkbox under the server URL on the landscape Settings modal. Switching needs retraining
  (clear the samples): embeddings from the two modes don't match. New samples carry
  `"seg": "u2net" | "plate-zoom"` in their metadata so mixed databases can be found. Samples
  tagged `"plate"` come from the old whole-frame (Grey) cutout and must be retrained.
- **FFI:** `SetSegmentationMode`, `SetCleanPlatePixels` / `SetCleanPlate`, `ClearCleanPlate`,
  `HasCleanPlate`. In clean-plate mode every cutout entry point (`SegmentSubjectPixels`,
  classify, add sample) uses the plate, and fails with `RecognizerError.NoCleanPlate` if none is
  set or the frame size differs. It never falls back to U2Net.
- **Ghost check:** if the largest changed region looks like the surrounding empty tray in the
  frame but not in the plate, the plate was taken with something on the tray. The cutout then
  fails with `NoCleanPlate` ("the clean plate has something in it...") instead of embedding the
  ghost. (A "too much changed" limit was tried and dropped: big items such as durian or grape
  bunches cover 40–100% of the tray.)
- **Pages without a scale** (Learning, debug search) ask the user to clear the tray and take a
  new reference when the current one is missing or older than 5 minutes
  (`CleanPlateRefresher.EnsureFreshAsync`).
- **The plate** is the empty tray, downscaled like the queries (`FrameScaler`), so the sizes
  match. `RecognizerService.SetCleanPlateAsync` sets it and saves it to
  `%APPDATA%\smartLabel\recognizer\clean-plate.png`; it's reloaded at start-up, so pages
  without a scale (Learning) use the latest one.
- **Refresh:** on the landscape Scale and Sale pages, `ScaleRecognitionTrigger` calls
  `CleanPlateRefresher` once per empty period, after the scale has read empty for the settle
  time + 2 s and the image is still. This absorbs lighting changes during the day. The debug
  page also has a **Set empty tray** button and shows when the plate was set.
- **Without a plate:** classify returns no hits (logged); adding a sample fails with "Set the
  empty tray first".
- **Server:** the server only does U2Net, so clean-plate mode always runs locally (the cutout
  takes about 12 ms).

## Tray area (camera crop)

- **What:** a rectangle over the tray, as fractions of the frame (`x0,y0,x1,y1`), saved to
  `%APPDATA%\smartLabel\recognizer\tray-area.json`. No file = whole frame (old behaviour).
- **Set it:** Settings modal → "Tray area (camera crop)" → Set up, or the Debug page's
  "Tray area" button. Drag the four corners onto the tray on the live view, Save.
- **Effect:** `FrameScaler.PrepareFrame` crops to it, then downscales, before *everything*:
  local U2Net, the server upload, clean-plate queries and the clean-plate reference itself.
  The core and FFI never see the uncropped frame.
- **Changing it** clears the clean plate (its size no longer matches; the Scale page retakes it
  at the next empty tray) and means retraining, since samples were embedded from another crop.
- The value prints as the eval tool's `--roi` format, so the same box can be used in
  `tools/eval`.
- Why: on the v2 rig the camera saw the floor, a basket and the person behind the scale; see
  [evaluation.md](evaluation.md#photo-shoot-set-v2-session-a-2026-11-30).

## Evidence log (real usage as test data)

The app saves its own labeled evidence during normal use, so real usage replaces photo shoots.
Folder: `%APPDATA%\smartLabel\recognizer\evidence` (`EvidenceLog.cs`).

- **`photos/yyyy-MM-dd/<id>.jpg`:** the raw camera still (not cropped), JPEG q90. Oldest days
  are deleted once the folder passes 2 GB (`EvidenceLog.CapBytes`); events are kept.
- **`events-yyyy-MM.jsonl`:** append-only, one JSON object per line:
  - `sample`: `{id, ts, sku, source: learning|auto, weight_g?, seg, tray, image, point_ids}`.
  - `plate`: `{id, ts, seg, tray, image}`: every new empty-tray reference (raw frame, as
    JPEG), so clean-plate cutouts can be replayed offline.
    Written by `RecognizerService.AddSampleAsync`. The vector payload carries the same id as
    `ev` (plus `source`, `ts`), so a point leads back to its photo.
  - `recognition`: `{id, ts, source: scale|sale|debug, weight_g?, seg, tray, image, min_score,
    hits: [{sku, score, id}]}`.
  - `choice`: `{ts, recognition_id, sku, via: hit|catalog|barcode|debug, rank?}`. `rank` is the
    product's position in the shown hits, null if it wasn't shown. On the Scale/Sale pages it's
    the product button tapped after the recognition; no choice before the scale clears means
    abandoned. On the debug page it's the ✓ tap (or "Not listed..." picker).
- `seg` is the cutout mode, `tray` the tray area in the eval tool's `--roi` format, so the
  photos can be replayed through `tools/eval` with the same crop.
- Writes run on one background chain (in order; a choice never precedes its recognition) and
  never throw into the page.
- Not logged yet: the item's area (needs the clean-plate mask from the FFI).

## Frame preparation

- **Downscale:** `Services/Recognizer/FrameScaler.cs` shrinks the frame to at most 1024 px on
  the long edge (high-quality bicubic) **before** the local/server split. The models never need
  more: U2Net sees 256², cutouts are squared to 224.

### Upload format

- Frames are sent as **JPEG, quality 85** (`ServerEmbeddingSource.EncodeJpeg`). A 640×480 frame
  is about 40 KB, against about 370 KB as PNG.
- **Trade-off:** the server sees JPEG-compressed pixels, so its embeddings are close to, but
  not identical to, the local core's. Samples added through the server and through the local
  fallback can therefore differ slightly. Accepted for the MVP; if matching looks weaker,
  re-train the affected SKUs.
- Before this, PNG was used so both paths matched bit for bit. That cost about 10× the upload
  size, which dominated on slow links (see
  [server measurements](server/http-server.md#measured-latency-2026-11-26)).

## Debug page

`PagesLandscape/VectorSearchDebugLandscape.xaml(.cs)`:

- **Search (local)** and **Search (server)** buttons. The server button is disabled while
  the server is unreachable, and a forced server search shows an error instead of silently
  falling back.
- Both run the production path (per-subject embeddings, merged hits, no score cutoff, not
  grouped by SKU).
- Server results show the client-side split (upload, wait, download), the server's
  `Server-Timing` entries, and the server-work vs network share.
- **Copy** button copies the timing text and the hit list.

## Rebuilding the bindings

After changing `ffi/src/lib.rs`, regenerate `ffi/dist/csharp` (bindings + native DLL) from a
shell with the MSVC tools on `PATH` (a Developer Prompt, or `vcvars64.bat` first):

```
cd ffi
boltffi pack csharp --cargo-arg=--features=embed
```

`ffi/boltffi.toml` makes every boltffi build use the root `dist` profile (release, no debug info,
stripped), so don't add `--release`: cargo rejects `--release` together with `--profile`.
`ffi/Directory.Build.props` adds the `Microsoft.ML.OnnxRuntime` dependency and package metadata to
boltffi's generated csproj, so the `.nupkg` in `ffi/dist/csharp/packages/` declares it.

The FFI no longer embeds models by default, because about 80 MB of models is too large for Android.
Without `embed`, the only constructor is `new(segmenter_model_path, extractor_model_path,
vecdb_path)`, and the app ships the .onnx files. `--features=embed` brings back
`open`/`open_lite`/`open_default`/`with_model`.

The app references `ffi/dist/csharp` directly (`RecognizerFfiDir` in `WpfApp1.csproj`; the in-repo
test app `examples/wpf-test` does the same). FFI tests
that load models need ONNX Runtime: set `ORT_DYLIB_PATH` to an `onnxruntime.dll` (for example the
one in the app's `bin` folder) and run `cargo test --release -p object_recognizer_ffi`.

## Android (AAR)

With `ANDROID_NDK_HOME` set to the NDK folder:

```
cd ffi && boltffi pack android
cd ../android && ./gradlew assembleRelease
```

The AAR lands in `android/build/outputs/aar/`. `android/` only wraps `ffi/dist/android` (Kotlin
bindings + `jniLibs`) and declares `onnxruntime-android` 1.31.0 as an `api` dependency. Only
arm64-v8a and x86_64 are built: `qdrant-edge` fails on 32-bit. The app ships the model files and
passes their paths (no `embed`).

To release, push a `v*` tag. `.github/workflows/android-aar.yml` builds the AAR and attaches
it to that tag's GitHub Release as `object-recognizer.aar`. `jitpack.yml` installs it with
`android/pom.xml` instead of building the Rust code. Apps then use
`com.github.RoganMatrivski:object-recognizer:<tag>` from `https://jitpack.io`. Wait for the workflow
to finish before the first JitPack request: if JitPack builds too early, the build fails, and you
have to rebuild it from the JitPack page.

## ONNX Runtime on the client

`object_recognizer_ffi.dll` is built with `load-dynamic` and loads the `onnxruntime.dll` that the
`Microsoft.ML.OnnxRuntime` 1.31.0 NuGet package places next to the exe. See
[onnxruntime-linking.md](runtime/onnxruntime-linking.md) and
[execution-providers.md](runtime/execution-providers.md) for the plan to ship a DirectML build and
choose the provider from a setting.
