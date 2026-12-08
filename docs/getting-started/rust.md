# Getting started: Rust

The `object_recognizer` crate finds the objects in a photo, turns each one into an embedding
(a vector of numbers), and stores or searches those vectors in a local vector database. You
**train** it with photos plus some JSON metadata (for example `{"sku": "apple"}`), then
**classify** new photos: it returns the closest stored samples with their metadata and a score.

Pipeline per photo:

1. **Cutout**: U2Net finds the subjects (or the clean-plate diff does, see below) and crops each
   one into a 224×224 square.
2. **Embed**: MobileNetV4 turns each square into a vector.
3. **Search / insert**: the vector DB (qdrant-edge, cosine similarity) stores vectors with
   metadata, or returns the nearest ones.

## Install

The crates aren't on crates.io (`publish = false`), so depend on the git repo at a release tag:

```toml
[dependencies]
object_recognizer = { git = "https://github.com/RoganMatrivski/object-recognizer", tag = "v0.1.1" }
image = { version = "0.25", default-features = false, features = ["jpeg", "png", "webp"] }
serde_json = "1"
```

ONNX Runtime is linked statically: the `ort` crate downloads it at build time, so there's nothing
to install or ship next to your binary.

## Models

The library needs two ONNX files. They are stored with Git LFS in this repo, so clone it and run
`git lfs pull` to get them:

| Role | File | Notes |
|---|---|---|
| Segmenter | `subcrates/subject-cutout/models/u2net_int8_256.onnx` | Default. 44 MB |
| Segmenter (lite) | `subcrates/subject-cutout/models/u2netp.onnx` | 4.5 MB, faster, rougher cutouts |
| Embedder | `subcrates/feature-extraction/model/mobilenetv4_embedding.onnx` | 34 MB |

The segmenter always runs at 256×256. Use one of the two files above; `u2net.onnx` and
`u2net_int8.onnx` are older exports at a different input size.

Copy the files next to your app and pass their paths to `Recognizer::from_paths`.

**Embedding the models instead.** The features `embed-model` (embedder) plus `embed-u2net` or
`embed-u2netp` (segmenter) compile the models into your binary and unlock the `new_embedded*`
constructors. Cargo doesn't fetch Git LFS files for git dependencies, so these features need a
local checkout with `git lfs pull` done, used as a `path` dependency.

## First run

```rust
use object_recognizer::Recognizer;
use serde_json::{json, Value};

fn main() -> object_recognizer::Result<()> {
    let mut rec = Recognizer::from_paths(
        "models/u2net_int8_256.onnx",
        "models/mobilenetv4_embedding.onnx",
        "./vecdb", // created if missing; samples persist here
    )?;

    // Train: one or more photos per label. Returns one id per subject found.
    let apple = image::open("apple.jpg")?;
    let ids = rec.add_training_sample(&apple, &json!({ "sku": "apple" }))?;
    println!("stored {} sample(s)", ids.len());

    let pear = image::open("pear.jpg")?;
    rec.add_training_sample(&pear, &json!({ "sku": "pear" }))?;

    // Classify: top 5 hits with score >= 0.5, best first.
    let query = image::open("unknown.jpg")?;
    for hit in rec.classify_image::<Value>(&query, 5, 0.5)? {
        println!("{:.3}  {}", hit.score, hit.meta["sku"]);
    }
    Ok(())
}
```

Metadata is any `serde::Serialize` value. `classify_image::<T>` deserializes it back into `T`, so
a typed struct works as well as `serde_json::Value`.

## API: `Recognizer`

All methods return `object_recognizer::Result<T>` unless noted. Images are `image::DynamicImage`.

### Open

| Method | Does |
|---|---|
| `from_paths(segmenter, extractor, vecdb_dir)` | Loads both models from files and opens (or creates) the vector DB in `vecdb_dir`. No features needed |
| `new(segmenter, vecdb_dir)` | Segmenter from a file, embedder embedded. Needs `embed-model` |
| `new_default(segmenter)` | Same as `new`, DB in `./vecdb` |
| `new_embedded(vecdb_dir)` | Both models embedded (U2Net). Needs `embed-model` + `embed-u2net` |
| `new_embedded_lite(vecdb_dir)` | Both models embedded (U2NetP). Needs `embed-model` + `embed-u2netp` |
| `new_embedded_default()` | `new_embedded("./vecdb")` |

### Train and classify

| Method | Returns | Does |
|---|---|---|
| `add_training_sample(&img, &meta)` | `Vec<u64>` | Cuts out every subject, embeds it and stores it with `meta`. One id per subject; empty if none was found |
| `classify_image::<T>(&img, top_n, min_score)` | `Vec<Hit<T>>` | Cuts out and embeds every subject, searches each, merges the results (best score per stored sample), keeps `top_n` with `score >= min_score` |

`Hit<T>` has `id: u64`, `score: f32` (cosine similarity, higher is closer, 1.0 is identical) and
`meta: T`. Hits are samples, not labels: if you trained five photos of an apple, several hits can
carry the same `sku`. Group them yourself if you want one answer per label.

### Pipeline steps (for custom flows)

| Method | Returns | Does |
|---|---|---|
| `segment_subject(&img)` | `Vec<DynamicImage>` | The 224×224 subject squares for the current segmentation mode |
| `preprocess_image(&img)` | `Vec<DynamicImage>` | Alias of `segment_subject` |
| `generate_embedding(&square)` | `Vec<f32>` | Embeds one square (feed it the output of `segment_subject`) |
| `vector_db_insert(&vector, &meta)` | `u64` | Stores one vector with metadata, returns its id |
| `vector_db_search(&vector, k)` | `Vec<Hit<serde_json::Value>>` | The `k` nearest stored vectors, no score cutoff |
| `vector_db_load(path, mode)` | `usize` | Imports an export file; `vecdb::ImportMode::Merge` or `Replace`. Returns the count imported |
| `vector_db_save(_path)` | `()` | Compacts the DB files. Writes are already on disk; the path is ignored |

For anything else on the database (count, count by field, delete, export, clear) use the
`vecdb` field directly: `rec.vecdb.count()`, `rec.vecdb.count_by_field("sku")`,
`rec.vecdb.delete_by_id(id)`, `rec.vecdb.delete_where("sku", "apple")`,
`rec.vecdb.export(path)`, `rec.vecdb.clear()`.

### Segmentation mode

| Method | Does |
|---|---|
| `set_segmentation(Segmentation::U2Net)` | Default. U2Net finds the subjects |
| `set_segmentation(Segmentation::CleanPlate(PlateOutput::Zoom))` | Diff against an empty-scene photo (see below) |
| `set_clean_plate(&empty_scene)` | Sets the empty-scene reference |
| `clear_clean_plate()` | Removes it |

### Other

| Item | Does |
|---|---|
| `into_parts()` | Splits into `(Segmenter, FeatureExtractor, VecDb, Environment)` to drive them yourself |
| `merge_hits(hits, top_n)` | Free function: sorts by score, keeps the best hit per id, truncates to `top_n` |
| `object_recognizer::{subject_cutout, feature_extraction, vecdb, clean_plate}` | Re-exported subcrates for lower-level use |

`Recognizer` methods take `&mut self`. To share one across threads, wrap it in a `Mutex`, or use
the FFI crate's `RecognizerWrapper` (`ffi/`), which is `Send + Sync`: it locks each model
separately and doesn't lock the DB for searches.

### Errors

`object_recognizer::Error`: `Ort` (model load or inference), `FeatureExtraction`, `Segmenter`,
`VecDb`, `Image` (decode), `Io`, `CleanPlate`, and `NoCleanPlate` (clean-plate mode with no plate
set).

## Clean-plate mode

For a fixed camera over a tray or counter. Instead of U2Net, the cutout compares the frame with a
photo of the empty scene and keeps the largest changed region.

```rust
use object_recognizer::{Segmentation, clean_plate::PlateOutput};

rec.set_segmentation(Segmentation::CleanPlate(PlateOutput::Zoom));
rec.set_clean_plate(&image::open("empty_tray.jpg")?);
```

- The plate must have the same size as the frames you classify (same camera, same resize).
- Retake it when the lighting changes.
- Embeddings from the two modes don't match: train and classify in the same mode. Switching means
  clearing the DB and retraining.
- With no plate set, segmentation fails with `Error::NoCleanPlate`. It never falls back to U2Net.

## Gotchas

- Building inside this workspace: build the server with `cargo build -p object-recognizer-bin`,
  not a bare `cargo build`. See
  [the feature-unification trap](../runtime/onnxruntime-linking.md#the-feature-unification-trap).
- More on how the pieces fit: [architecture.md](../architecture.md).
