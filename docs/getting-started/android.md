# Getting started: Android (Kotlin)

`com.objectrecognizer.RecognizerWrapper` finds the objects in a photo, turns each one into an
embedding (a vector of numbers), and stores or searches those vectors in a local vector database
on the device. You **train** it with photos plus JSON metadata (for example `{"sku":"apple"}`),
then **classify** new photos: it returns the closest stored samples with their metadata and a
score.

Pipeline per photo:

1. **Cutout**: U2Net finds the subjects (or the clean-plate diff does, see below) and crops each
   one into a 224×224 square.
2. **Embed**: MobileNetV4 turns each square into a vector.
3. **Search / insert**: the vector DB (cosine similarity) stores vectors with metadata, or
   returns the nearest ones.

Requirements: minSdk 24, **arm64-v8a or x86_64** devices/emulators only (no 32-bit builds).

## Install

The AAR is published through JitPack from the GitHub releases.

`settings.gradle.kts`:

```kotlin
dependencyResolutionManagement {
    repositories {
        google()
        mavenCentral()
        maven("https://jitpack.io")
    }
}
```

`app/build.gradle.kts`:

```kotlin
dependencies {
    implementation("com.github.RoganMatrivski:object-recognizer:v0.1.1")
}
```

This also pulls in `com.microsoft.onnxruntime:onnxruntime-android:1.31.0`, which provides the
ONNX Runtime the library loads at run time. If your app pins its own `onnxruntime-android`, keep
it at 1.31 or newer.

If your app builds 32-bit ABIs, limit it to the supported ones:

```kotlin
android { defaultConfig { ndk { abiFilters += listOf("arm64-v8a", "x86_64") } } }
```

## Models

The AAR doesn't contain the models (they'd add about 80 MB). Your app ships two ONNX files and
passes their paths. Get them from the repo (Git LFS: clone, then `git lfs pull`):

| Role | File | Notes |
|---|---|---|
| Segmenter | `subcrates/subject-cutout/models/u2net_int8_256.onnx` | Default. 44 MB |
| Segmenter (lite) | `subcrates/subject-cutout/models/u2netp.onnx` | 4.5 MB, faster, rougher cutouts. Good choice on phones |
| Embedder | `subcrates/feature-extraction/model/mobilenetv4_embedding.onnx` | 34 MB |

Use one of the two segmenter files above; `u2net.onnx` and `u2net_int8.onnx` are older exports at
a different input size.

The library needs real file paths, so put the files in `src/main/assets/models/` and copy them to
app storage once (or download them on first start instead of bundling):

```kotlin
fun Context.modelFile(name: String): File {
    val out = File(filesDir, name)
    if (!out.exists()) {
        assets.open("models/$name").use { input -> out.outputStream().use { input.copyTo(it) } }
    }
    return out
}
```

## First run

```kotlin
import com.objectrecognizer.RecognizerWrapper
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.json.JSONObject

suspend fun demo(context: Context) = withContext(Dispatchers.Default) {
    val rec = RecognizerWrapper(
        context.modelFile("u2netp.onnx").path,
        context.modelFile("mobilenetv4_embedding.onnx").path,
        File(context.filesDir, "vecdb").path, // created if missing; samples persist here
    )

    // Train: one or more photos per label. Returns one id per subject found.
    val ids = rec.train(File("/path/apple.jpg").readBytes(), """{"sku":"apple"}""")
    Log.d("rec", "stored ${ids.size} sample(s)")
    rec.train(File("/path/pear.jpg").readBytes(), """{"sku":"pear"}""")

    // Classify: top 5 hits with score >= 0.5, best first.
    for (hit in rec.classify(File("/path/unknown.jpg").readBytes(), 5uL, 0.5f)) {
        val sku = JSONObject(hit.metadataJson).getString("sku")
        Log.d("rec", "%.3f  %s".format(hit.score, sku))
    }
}
```

- Calls block, and loading the models takes a moment: never call them on the main thread.
- One instance is thread-safe. Create it once (for example in a ViewModel or a singleton) and
  share it instead of opening the same `vecdb` directory twice.
- It's `AutoCloseable`: call `close()` (or `use { }`) when you're done with it.
- Counts and ids are unsigned: `topN` is a `ULong` (`5uL`), ids are `ULong`.

## Camera frames: the `*Pixels` methods

Every method that takes an encoded image (`imageBytes`: JPEG, PNG or WebP) has a `*Pixels` twin
that takes raw pixels and skips the decode: `segmentPixels`, `embedPixels`, `trainPixels`,
`classifyPixels`, `setCleanPlatePixels`. They expect **BGR24** (3 bytes per pixel, blue first),
with `stride` = bytes per row. An Android `Bitmap` is ARGB, so convert it:

```kotlin
fun Bitmap.toBgr24(): ByteArray {
    val argb = IntArray(width * height).also { getPixels(it, 0, width, 0, 0, width, height) }
    val out = ByteArray(argb.size * 3)
    for (i in argb.indices) {
        val p = argb[i]
        out[i * 3] = p.toByte()                // B
        out[i * 3 + 1] = (p shr 8).toByte()    // G
        out[i * 3 + 2] = (p shr 16).toByte()   // R
    }
    return out
}

val hits = rec.classifyPixels(
    bmp.toBgr24(), bmp.width.toUInt(), bmp.height.toUInt(), (bmp.width * 3).toUInt(), 5uL, 0.5f,
)
```

If you already have a JPEG (for example from CameraX `takePicture` to a file), pass its bytes to
the plain methods instead.

## API: `RecognizerWrapper`

Errors are thrown as `RecognizerError` (see [Errors](#errors)).

### Open

| Member | Does |
|---|---|
| `RecognizerWrapper(segmenterModelPath, extractorModelPath, vecdbPath)` | Loads both models and opens (or creates) the vector DB in `vecdbPath` |
| `close()` | Frees the native object |

### Train and classify

| Method | Returns | Does |
|---|---|---|
| `train(imageBytes, metadataJson)` | `ULongArray` | Cuts out every subject, embeds it and stores it with the metadata. One id per subject. Throws `NoSubjectFound` if nothing was found |
| `classify(imageBytes, topN, minScore)` | `List<Hit>` | Cuts out and embeds every subject, searches each, merges the results (best score per stored sample), keeps `topN` with `score >= minScore` |

`metadataJson` must be valid JSON (an object, so you can count and delete by its fields later).
Hits are samples, not labels: five training photos of an apple can give five hits with the same
`sku`. Group them yourself if you want one answer per label.

### Pipeline steps (for custom flows)

| Method | Returns | Does |
|---|---|---|
| `segment(imageBytes)` | `List<ByteArray>` | The subject cutouts, each a 224×224 square as raw RGB24 (224·224·3 bytes) |
| `embed(imageBytes)` | `FloatArray` | Embeds the whole image as one subject (no cutout). Feed it a cutout |
| `insert(vector, metadataJson)` | `ULong` | Stores one vector with metadata, returns its id |
| `search(queryVector, k)` | `List<Hit>` | The `k` nearest stored vectors, no score cutoff |

### Database

| Method | Returns | Does |
|---|---|---|
| `count()` | `ULong` | Number of stored samples |
| `countBy(key)` | `List<KeyCount>` | Samples per value of a metadata field, for example `countBy("sku")` |
| `delete(id)` | `Boolean` | Deletes one sample; `false` if the id didn't exist |
| `deleteWhere(key, value)` | `ULong` | Deletes every sample whose metadata field `key` equals `value`; returns how many |
| `clear()` | | Deletes every sample |
| `exportTo(path)` | `ULong` | Writes every sample (vector + metadata) to one file; returns the count |
| `importFrom(path, replace)` | `ULong` | Loads an export. `replace = true` clears the DB first and keeps the file's ids; `false` adds the samples with new ids |
| `optimize()` | | Compacts the DB files. Writes are already on disk without it |

### Segmentation mode

| Method | Does |
|---|---|
| `setMode(SegmentationMode.U2_NET)` | Default. U2Net finds the subjects |
| `setMode(SegmentationMode.CLEAN_PLATE)` | Diff against an empty-scene photo (see below) |
| `mode()` | The current mode |
| `setCleanPlate(imageBytes)` / `setCleanPlatePixels(...)` | Sets the empty-scene reference |
| `clearCleanPlate()` | Removes it |
| `hasCleanPlate()` | Whether one is set |

The mode and the plate live in memory only: set them again after creating the recognizer.

### Diagnostics

| Method | Returns | Does |
|---|---|---|
| `timings()` | `List<OperationTiming>` | Duration of the last call of each operation, in ms (`-1` if never called) |

### Types

| Type | Fields |
|---|---|
| `Hit` | `id` (`ULong`), `score` (`Float`, cosine similarity: higher is closer, 1.0 is identical), `metadataJson` (`String`) |
| `KeyCount` | `value` (`String`), `count` (`ULong`) |
| `OperationTiming` | `name` (`String`), `elapsedMs` (`Double`) |
| `SegmentationMode` | `U2_NET`, `CLEAN_PLATE` |

### Errors

Every failing call throws a subclass of the sealed class `RecognizerError` (an `Exception`):

| `RecognizerError.*` | When |
|---|---|
| `Initialization` | A model file is missing or invalid, ONNX Runtime can't be loaded, or the DB can't be opened |
| `ImageDecode` | The bytes aren't a JPEG/PNG/WebP, or the pixel buffer is too short for `width`/`height`/`stride` |
| `InvalidMetadata` | `metadataJson` isn't valid JSON |
| `Inference` | A model run failed |
| `VectorDb` | A database operation failed |
| `Serialization` | Stored metadata couldn't be turned back into JSON |
| `NoSubjectFound` | `train*` found no subject in the image |
| `NoCleanPlate` | Clean-plate mode with no plate set, a plate of a different size, or a plate that has something in it |

```kotlin
try {
    rec.train(bytes, json)
} catch (e: RecognizerError.NoSubjectFound) {
    // nothing in the photo
}
```

## Clean-plate mode

For a fixed camera over a tray or counter. Instead of U2Net, the cutout compares the frame with a
photo of the empty scene and keeps the largest changed region.

```kotlin
rec.setMode(SegmentationMode.CLEAN_PLATE)
rec.setCleanPlate(emptyTrayJpegBytes)
```

- The plate must have the same size as the frames you classify (same camera, same resolution).
- Retake it when the lighting changes.
- Embeddings from the two modes don't match: train and classify in the same mode. Switching means
  `clear()` and retraining.
- Without a usable plate, calls throw `NoCleanPlate`. They never fall back to U2Net.

## Building the AAR yourself

To use unreleased changes, see
[client-integration.md › Android (AAR)](../client-integration.md#android-aar): `boltffi pack android`
in `ffi/`, then `./gradlew assembleRelease` in `android/`.
