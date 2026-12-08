# Getting started: C#

`ObjectRecognizer.RecognizerWrapper` finds the objects in a photo, turns each one into an
embedding (a vector of numbers), and stores or searches those vectors in a local vector database.
You **train** it with photos plus JSON metadata (for example `{"sku":"apple"}`), then **classify**
new photos: it returns the closest stored samples with their metadata and a score.

Pipeline per photo:

1. **Cutout**: U2Net finds the subjects (or the clean-plate diff does, see below) and crops each
   one into a 224×224 square.
2. **Embed**: MobileNetV4 turns each square into a vector.
3. **Search / insert**: the vector DB (cosine similarity) stores vectors with metadata, or
   returns the nearest ones.

The bindings are generated from the Rust FFI crate (`ffi/`) by boltffi. Target: .NET 10, Windows x64.

## Install

There is no NuGet feed yet: build the bindings from this repo.

1. Prerequisites: Rust (stable), the MSVC build tools, Git LFS, and boltffi:
   ```
   cargo install boltffi_cli --version 0.32.1 --locked
   ```
2. From a shell with the MSVC tools on `PATH` (a Developer Prompt, or run `vcvars64.bat` first):
   ```
   git clone https://github.com/RoganMatrivski/object-recognizer
   cd object-recognizer
   git lfs pull
   cd ffi
   boltffi pack csharp
   ```
   This writes `ffi/dist/csharp`: the C# project `BoltFFI.CSharp.csproj`, the native
   `runtimes/win-x64/native/object_recognizer_ffi.dll`, and a `.nupkg` in `packages/`.
   Don't add `--release`: `ffi/boltffi.toml` already selects the optimized `dist` profile.
3. Reference it from your app, and ship both native DLLs next to the exe. The FFI loads ONNX
   Runtime at run time, so your app also needs `Microsoft.ML.OnnxRuntime` 1.31 or newer.
   From [`examples/wpf-test/ObjectRecognizerTest.csproj`](../../examples/wpf-test/ObjectRecognizerTest.csproj):
   ```xml
   <PropertyGroup>
     <RuntimeIdentifier>win-x64</RuntimeIdentifier>
   </PropertyGroup>

   <ItemGroup>
     <ProjectReference Include="path\to\object-recognizer\ffi\dist\csharp\BoltFFI.CSharp.csproj" />
     <PackageReference Include="Microsoft.ML.OnnxRuntime" Version="1.31.0" GeneratePathProperty="true" />
   </ItemGroup>

   <ItemGroup>
     <None Include="path\to\object-recognizer\ffi\dist\csharp\runtimes\win-x64\native\object_recognizer_ffi.dll">
       <CopyToOutputDirectory>PreserveNewest</CopyToOutputDirectory>
     </None>
   </ItemGroup>

   <Target Name="CopyOnnxRuntimeDll" AfterTargets="Build;Publish">
     <Copy SourceFiles="$(PkgMicrosoft_ML_OnnxRuntime)\runtimes\win-x64\native\onnxruntime.dll"
           DestinationFolder="$(OutputPath)" />
   </Target>
   ```

Rebuild the bindings (step 2) whenever you update the repo.

## Models

The library needs two ONNX files from the repo (Git LFS, so `git lfs pull` first). Copy them into
your app and pass their paths:

| Role | File | Notes |
|---|---|---|
| Segmenter | `subcrates/subject-cutout/models/u2net_int8_256.onnx` | Default. 44 MB |
| Segmenter (lite) | `subcrates/subject-cutout/models/u2netp.onnx` | 4.5 MB, faster, rougher cutouts |
| Embedder | `subcrates/feature-extraction/model/mobilenetv4_embedding.onnx` | 34 MB |

Use one of the two segmenter files above; `u2net.onnx` and `u2net_int8.onnx` are older exports at
a different input size.

**Embedding the models instead.** `boltffi pack csharp --cargo-arg=--features=embed` compiles the
models into `object_recognizer_ffi.dll` (about 80 MB bigger) and adds the static constructors
`Open`, `OpenLite`, `OpenDefault` and `WithModel`, so you don't ship `.onnx` files.

## First run

```csharp
using System.Text.Json;
using ObjectRecognizer;

using var rec = new RecognizerWrapper(
    "models/u2net_int8_256.onnx",
    "models/mobilenetv4_embedding.onnx",
    "vecdb"); // created if missing; samples persist here

// Train: one or more photos per label. Returns one id per subject found.
ulong[] ids = rec.Train(File.ReadAllBytes("apple.jpg"), """{"sku":"apple"}""");
Console.WriteLine($"stored {ids.Length} sample(s)");
rec.Train(File.ReadAllBytes("pear.jpg"), """{"sku":"pear"}""");

// Classify: top 5 hits with score >= 0.5, best first.
foreach (Hit hit in rec.Classify(File.ReadAllBytes("unknown.jpg"), 5, 0.5f))
{
    string sku = JsonDocument.Parse(hit.MetadataJson).RootElement.GetProperty("sku").GetString()!;
    Console.WriteLine($"{hit.Score:F3}  {sku}");
}
```

Calls are blocking and the models take a moment to load. In a UI app, create and call the
recognizer from `Task.Run`. One instance is thread-safe: share it across threads instead of
opening the same `vecdb` directory twice. Dispose it (or `using`) when done.

## Camera frames: the `*Pixels` methods

Every method that takes an encoded image (`byte[] imageBytes`: JPEG, PNG or WebP) has a
`*Pixels` twin that takes raw pixels instead and skips the decode: `SegmentPixels`, `EmbedPixels`,
`TrainPixels`, `ClassifyPixels`, `SetCleanPlatePixels`. They expect **BGR24**, which is the layout
of a `System.Drawing.Bitmap` locked as `Format24bppRgb` (and of an OpenCV `Mat` with 3 channels):

```csharp
using System.Drawing;
using System.Drawing.Imaging;
using System.Runtime.InteropServices;

static Hit[] ClassifyBitmap(RecognizerWrapper rec, Bitmap bmp)
{
    var data = bmp.LockBits(new Rectangle(0, 0, bmp.Width, bmp.Height),
        ImageLockMode.ReadOnly, PixelFormat.Format24bppRgb);
    try
    {
        var pixels = new byte[data.Stride * data.Height];
        Marshal.Copy(data.Scan0, pixels, 0, pixels.Length);
        return rec.ClassifyPixels(pixels, (uint)data.Width, (uint)data.Height,
            (uint)data.Stride, 5, 0.5f);
    }
    finally { bmp.UnlockBits(data); }
}
```

`stride` is the number of bytes per row including padding (`data.Stride`); padding is ignored.

## API: `RecognizerWrapper`

Errors are thrown as `RecognizerErrorException` (see [Errors](#errors)).

### Open

| Member | Does |
|---|---|
| `new RecognizerWrapper(segmenterModelPath, extractorModelPath, vecdbPath)` | Loads both models and opens (or creates) the vector DB in `vecdbPath` |
| `RecognizerWrapper.Open(vecdbPath)` | Embedded U2Net models. Only with `--features=embed` |
| `RecognizerWrapper.OpenLite(vecdbPath)` | Embedded U2NetP (lite). Only with `--features=embed` |
| `RecognizerWrapper.OpenDefault()` | `Open("./vecdb")`. Only with `--features=embed` |
| `RecognizerWrapper.WithModel(segmenterModelPath)` | Segmenter from a file, embedder embedded, DB in `./vecdb`. Only with `--features=embed` |
| `Dispose()` | Frees the native object |

### Train and classify

| Method | Returns | Does |
|---|---|---|
| `Train(imageBytes, metadataJson)` | `ulong[]` | Cuts out every subject, embeds it and stores it with the metadata. One id per subject. Throws `NoSubjectFound` if nothing was found |
| `Classify(imageBytes, topN, minScore)` | `Hit[]` | Cuts out and embeds every subject, searches each, merges the results (best score per stored sample), keeps `topN` with `Score >= minScore` |

`metadataJson` must be valid JSON (an object, so you can count and delete by its fields later).
Hits are samples, not labels: five training photos of an apple can give five hits with the same
`sku`. Group them yourself if you want one answer per label.

### Pipeline steps (for custom flows)

| Method | Returns | Does |
|---|---|---|
| `Segment(imageBytes)` | `byte[][]` | The subject cutouts, each a 224×224 square as raw RGB24 (224·224·3 bytes) |
| `Embed(imageBytes)` | `float[]` | Embeds the whole image as one subject (no cutout). Feed it a cutout |
| `Insert(vector, metadataJson)` | `ulong` | Stores one vector with metadata, returns its id |
| `Search(queryVector, k)` | `Hit[]` | The `k` nearest stored vectors, no score cutoff |

### Database

| Method | Returns | Does |
|---|---|---|
| `Count()` | `nuint` | Number of stored samples |
| `CountBy(key)` | `KeyCount[]` | Samples per value of a metadata field, for example `CountBy("sku")` |
| `Delete(id)` | `bool` | Deletes one sample; `false` if the id didn't exist |
| `DeleteWhere(key, value)` | `nuint` | Deletes every sample whose metadata field `key` equals `value`; returns how many |
| `Clear()` | | Deletes every sample |
| `ExportTo(path)` | `nuint` | Writes every sample (vector + metadata) to one file; returns the count |
| `ImportFrom(path, replace)` | `nuint` | Loads an export. `replace: true` clears the DB first and keeps the file's ids; `false` adds the samples with new ids |
| `Optimize()` | | Compacts the DB files. Writes are already on disk without it |

### Segmentation mode

| Method | Does |
|---|---|
| `SetMode(SegmentationMode.U2Net)` | Default. U2Net finds the subjects |
| `SetMode(SegmentationMode.CleanPlate)` | Diff against an empty-scene photo (see below) |
| `Mode()` | The current mode |
| `SetCleanPlate(imageBytes)` / `SetCleanPlatePixels(...)` | Sets the empty-scene reference |
| `ClearCleanPlate()` | Removes it |
| `HasCleanPlate()` | Whether one is set |

The mode and the plate live in memory only: set them again after creating the recognizer.

### Diagnostics

| Method | Returns | Does |
|---|---|---|
| `Timings()` | `OperationTiming[]` | Duration of the last call of each operation, in ms (`-1` if never called) |

### Types

| Type | Fields |
|---|---|
| `Hit` | `Id` (`ulong`), `Score` (`float`, cosine similarity: higher is closer, 1.0 is identical), `MetadataJson` (`string`) |
| `KeyCount` | `Value` (`string`), `Count` (`nuint`) |
| `OperationTiming` | `Name` (`string`), `ElapsedMs` (`double`) |
| `SegmentationMode` | `U2Net`, `CleanPlate` |

### Errors

Every failing call throws `RecognizerErrorException`; its `Error` property is one of:

| `RecognizerError.*` | When |
|---|---|
| `Initialization` | A model file is missing or invalid, ONNX Runtime can't be loaded, or the DB can't be opened |
| `ImageDecode` | The bytes aren't a JPEG/PNG/WebP, or the pixel buffer is too short for `width`/`height`/`stride` |
| `InvalidMetadata` | `metadataJson` isn't valid JSON |
| `Inference` | A model run failed |
| `VectorDb` | A database operation failed |
| `Serialization` | Stored metadata couldn't be turned back into JSON |
| `NoSubjectFound` | `Train*` found no subject in the image |
| `NoCleanPlate` | Clean-plate mode with no plate set, a plate of a different size, or a plate that has something in it |

```csharp
try { rec.Train(bytes, json); }
catch (RecognizerErrorException e) when (e.Error is RecognizerError.NoSubjectFound)
{
    // nothing on the tray
}
```

## Clean-plate mode

For a fixed camera over a tray or counter. Instead of U2Net, the cutout compares the frame with a
photo of the empty scene and keeps the largest changed region.

```csharp
rec.SetMode(SegmentationMode.CleanPlate);
rec.SetCleanPlate(File.ReadAllBytes("empty_tray.jpg"));
```

- The plate must have the same size as the frames you classify (same camera, same resize).
- Retake it when the lighting changes.
- Embeddings from the two modes don't match: train and classify in the same mode. Switching means
  `Clear()` and retraining.
- Without a usable plate, calls throw `NoCleanPlate`. They never fall back to U2Net.

## Gotchas

- `DllNotFoundException` for `object_recognizer_ffi` or a failing constructor about ONNX Runtime:
  one of the two native DLLs isn't next to the exe. Check the csproj steps above.
- More on ONNX Runtime loading: [onnxruntime-linking.md](../runtime/onnxruntime-linking.md).
  How the production WPF app uses this library: [client-integration.md](../client-integration.md).
