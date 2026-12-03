//! Accuracy evaluation of the recognizer on a folder of labeled photos.
//!
//! 1. Every photo goes through the same steps as the C# app's server path: downscale to
//!    `--max-edge`, encode (`--format`, `--quality`), then the core's own segmentation
//!    (`instance_squares`, 224² squares) and embedding. Embeddings are cached per pipeline
//!    configuration, so re-scoring is instant.
//! 2. Scoring happens in memory: cosine similarity (the vector DB's metric; with a few hundred
//!    points qdrant searches exhaustively, so results match) and the same merge as
//!    `ClassifyAsync` (search each subject, dedupe by point, top n, then best hit per SKU).
//!
//! Sessions are told apart by image resolution (photos from different cameras or days).
//!
//! Usage (always build with `-p`, see docs/runtime/onnxruntime-linking.md):
//!   cargo run --release -p object-recognizer-eval -- <photo dir> [--format png|jpeg] [--out report.json]

use clap::{Parser, ValueEnum};
use eyre::{Result, WrapErr, bail};
use image::{DynamicImage, ImageFormat, codecs::jpeg::JpegEncoder, imageops::FilterType};
use object_recognizer::{
    clean_plate::{self, CleanPlate, PlateOutput},
    subject_cutout::{Model, Segmenter},
};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, HashMap, HashSet},
    fs,
    path::{Path, PathBuf},
    time::Instant,
};

#[derive(Copy, Clone, Debug, ValueEnum, Serialize, Deserialize, PartialEq, Eq)]
enum Format {
    /// Lossless: what the local path and the old PNG upload see.
    Png,
    /// What the app uploads to the server today.
    Jpeg,
}

#[derive(Copy, Clone, Debug, ValueEnum, Serialize, Deserialize, PartialEq, Eq)]
enum SegMode {
    /// U2Net int8 (what the app uses), then one square per subject.
    U2net,
    /// The small U2Net (u2netp), then one square per subject.
    U2netp,
    /// No masking: embed the whole frame (stretched to the model input, as `extract` does).
    None,
    /// No masking: embed the centre square of the frame.
    CenterSquare,
    /// Clean plate (diff against the session's empty-tray photos): whole frame, background
    /// greyed out. Same framing as `none`, tray hidden.
    PlateGrey,
    /// Clean plate: per subject, a fixed-size window (half the short edge) around it,
    /// background greyed. Keeps the real size of the item.
    PlateCrop,
    /// Clean plate: per subject, a tight crop zoomed to fill the square, like the U2Net path.
    PlateZoom,
}

impl SegMode {
    fn is_plate(self) -> bool {
        matches!(self, SegMode::PlateGrey | SegMode::PlateCrop | SegMode::PlateZoom)
    }
}

#[derive(Parser)]
#[command(about = "Accuracy evaluation of the recognizer on a folder of labeled photos")]
struct Args {
    /// Folder of photos named "<label> (n).jpg" (or "<label>.jpg").
    dir: PathBuf,
    /// label,sku mapping. Labels not listed are used as their own SKU.
    #[arg(long, default_value = "tools/eval/labels.csv")]
    labels: PathBuf,
    /// Downscale so the long edge is at most this many pixels (0 = keep). The app uses 1024.
    #[arg(long, default_value_t = 1024)]
    max_edge: u32,
    /// Encoding applied after the downscale, before the core sees the image.
    #[arg(long, value_enum, default_value = "jpeg")]
    format: Format,
    /// JPEG quality (the app uses 85).
    #[arg(long, default_value_t = 85)]
    quality: u8,
    /// Masking step before the embedder.
    #[arg(long, value_enum, default_value = "u2net")]
    segmenter: SegMode,
    /// Side of the cutout squares (the app uses 224; the embedder's input is 256).
    #[arg(long, default_value_t = 224)]
    square: u32,
    /// Hits kept per search and after merging (the app classifies with 5).
    #[arg(long, default_value_t = 5)]
    top_n: usize,
    /// Write the full report as JSON.
    #[arg(long)]
    out: Option<PathBuf>,
    /// Where embeddings are cached, one file per pipeline configuration.
    #[arg(long, default_value = "target/eval-cache")]
    cache_dir: PathBuf,
    /// Recompute embeddings even if a cache file exists.
    #[arg(long)]
    no_cache: bool,
    /// Misses to print per mode.
    #[arg(long, default_value_t = 15)]
    show_misses: usize,
    /// Save every image fed to the embedder (PNG) into this folder, for eyeballing masks.
    /// Only for photos embedded in this run (use --no-cache to dump everything).
    #[arg(long)]
    dump: Option<PathBuf>,
    /// Clean plate: keep only the biggest changed region. A leakage check for photo sets not
    /// shot on a fixed rig, where clutter at the edges moves between shoots and could identify
    /// the shoot instead of the product.
    #[arg(long)]
    plate_largest: bool,
    /// plate-grey: stretch the greyed frame to this square before embedding, as the app does
    /// (224). Default: natural size (the embedder resizes it to 256² itself).
    #[arg(long)]
    grey_side: Option<u32>,
    /// Crop every photo to this region first, as fractions of the frame: "x0,y0,x1,y1"
    /// (e.g. the tray: "0.02,0.225,0.91,0.84"). Applies to every segmenter.
    #[arg(long)]
    roi: Option<String>,
}

impl Args {
    fn pipeline_key(&self) -> String {
        let edge = if self.max_edge == 0 { "full".to_string() } else { format!("max{}", self.max_edge) };
        let enc = match self.format {
            Format::Png => "png".to_string(),
            Format::Jpeg => format!("jpeg{}", self.quality),
        };
        let seg = match self.segmenter {
            SegMode::U2net => format!("u2net{}", self.square),
            SegMode::U2netp => format!("u2netp{}", self.square),
            SegMode::None => "whole".to_string(),
            SegMode::CenterSquare => "center".to_string(),
            SegMode::PlateGrey => format!("plategrey-{PLATE_VERSION}"),
            SegMode::PlateCrop => format!("platecrop-{PLATE_VERSION}"),
            SegMode::PlateZoom => format!("platezoom{}-{PLATE_VERSION}", self.square),
        };
        let largest = if self.segmenter.is_plate() && self.plate_largest { "-largest" } else { "" };
        let grey_side = match (self.segmenter, self.grey_side) {
            (SegMode::PlateGrey, Some(s)) => format!("-sq{s}"),
            _ => String::new(),
        };
        let roi = self.roi.as_ref().map(|r| format!("-roi{}", r.replace(',', "_"))).unwrap_or_default();
        format!("{edge}_{enc}_{seg}{largest}{grey_side}{roi}")
    }
}

/// What the pipeline produced for one photo (cached).
#[derive(Serialize, Deserialize, Clone)]
struct Embedded {
    file: String,
    width: u32,
    height: u32,
    /// One L2-normalized embedding per detected subject.
    embeddings: Vec<Vec<f32>>,
    pipeline_ms: f64,
    /// Segmentation (mask + squares) time, and total embedding time for all subjects.
    #[serde(default)]
    segment_ms: f64,
    #[serde(default)]
    embed_ms: f64,
    error: Option<String>,
}

#[derive(Serialize, Deserialize)]
struct Cache {
    pipeline: String,
    samples: Vec<Embedded>,
}

/// A photo with its label resolved.
struct Sample {
    e: Embedded,
    label: String,
    sku: Option<String>,
    session: String,
    /// Photo-shoot condition ("normal", "edge", "hand", ...); "" for old flat-named photos.
    tag: String,
    /// `mix__a+b` photos: the SKUs on the tray. Query-only; right if top-1 is any of them.
    mix: Vec<String>,
}

fn main() -> Result<()> {
    let args = Args::parse();
    SUBFOLDER.with(|c| *c.borrow_mut() = Some(args.dir.clone()));
    let labels = read_labels(&args.labels)?;
    let mut embedded = embed_all(&args)?;
    // Sessions without empty-tray photos can't be tested with a clean plate: leave them out
    // instead of counting them as "no subject found".
    let before = embedded.len();
    embedded.retain(|e| e.error.as_deref() != Some(NO_PLATE));
    if embedded.len() < before {
        println!("note: {} photos skipped: their session has no empty-tray photo for a clean plate", before - embedded.len());
    }

    let mut unmapped = HashSet::new();
    let samples: Vec<Sample> = embedded
        .into_iter()
        .map(|e| {
            let (label, tag) = split_tag(&label_of(&e.file));
            let mut lookup = |l: &str| match labels.get(l) {
                Some(s) => s.clone(),
                None if l.starts_with("empty") => None,
                None => {
                    unmapped.insert(l.to_string());
                    Some(l.to_string())
                }
            };
            let (sku, mix) = if label == "mix" {
                (None, tag.split('+').filter_map(|p| lookup(p.trim())).collect())
            } else {
                (lookup(&label), vec![])
            };
            let session = session_of(&e.file, e.width, e.height);
            Sample { e, label, sku, session, tag, mix }
        })
        .collect();
    if !unmapped.is_empty() {
        let mut u: Vec<_> = unmapped.into_iter().collect();
        u.sort();
        println!("note: labels not in {} (used as their own SKU): {}", args.labels.display(), u.join(", "));
    }

    print_dataset(&samples);

    let mut sessions: Vec<String> = samples.iter().map(|s| s.session.clone()).collect::<HashSet<_>>().into_iter().collect();
    sessions.sort();

    let mut modes: Vec<Mode> = vec![Mode::LeaveOneOut(None)];
    if samples.iter().any(|s| s.tag == "normal") {
        modes.push(Mode::TrainNormal);
    }
    for s in &sessions {
        modes.push(Mode::LeaveOneOut(Some(s.clone())));
    }
    for a in &sessions {
        for b in &sessions {
            if a != b {
                modes.push(Mode::Cross { train: a.clone(), test: b.clone() });
            }
        }
    }

    let mut reports = Vec::new();
    for mode in &modes {
        let report = evaluate(&samples, mode, args.top_n);
        print_report(&report, args.show_misses);
        reports.push(report);
    }

    if let Some(out) = &args.out {
        let json = serde_json::json!({
            "pipeline": args.pipeline_key(),
            "dir": args.dir,
            "top_n": args.top_n,
            "modes": reports,
        });
        fs::write(out, serde_json::to_string_pretty(&json)?)?;
        println!("\nreport written to {}", out.display());
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// Labels

fn read_labels(path: &Path) -> Result<HashMap<String, Option<String>>> {
    let text = fs::read_to_string(path).wrap_err_with(|| format!("reading {}", path.display()))?;
    let mut map = HashMap::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') || line == "label,sku" {
            continue;
        }
        let Some((label, sku)) = line.rsplit_once(',') else {
            bail!("bad line in {}: {line:?} (expected label,sku)", path.display());
        };
        let sku = sku.trim();
        map.insert(label.trim().to_string(), (!sku.is_empty()).then(|| sku.to_string()));
    }
    Ok(map)
}

/// "green apple (12).jpg" -> "green apple". A trailing scale reading from the Photo shoot page
/// ("apple__normal (3) 182g.jpg", "~" = not settled) is ignored here; see `grams_of`.
fn label_of(file: &str) -> String {
    let stem = Path::new(file).file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    let stem = match grams_of(file) {
        Some(_) => stem[..stem.rfind(' ').unwrap()].to_string(),
        None => stem,
    };
    if let Some(open) = stem.rfind(" (")
        && stem.ends_with(')')
        && stem[open + 2..stem.len() - 1].chars().all(|c| c.is_ascii_digit())
    {
        return stem[..open].trim().to_string();
    }
    stem.trim().to_string()
}

/// Photo-shoot names: "apple__normal" -> ("apple", "normal"); "mix__apple+pear" ->
/// ("mix", "apple+pear"). Old names have no tag.
fn split_tag(label: &str) -> (String, String) {
    match label.split_once("__") {
        Some((l, t)) => (l.trim().to_string(), t.trim().to_string()),
        None => (label.to_string(), String::new()),
    }
}

/// Photo-shoot layout ("A/apple__normal (1).jpg"): the folder is the session. Old flat folders:
/// sessions are told apart by resolution.
fn session_of(file: &str, w: u32, h: u32) -> String {
    match file.split_once('/') {
        Some((dir, _)) => dir.to_string(),
        None => format!("{w}x{h}"),
    }
}

/// Scale reading in a file name: "apple__normal (3) 182g.jpg" -> (182, settled = true),
/// "... 182g~.jpg" -> (182, false).
fn grams_of(file: &str) -> Option<(i32, bool)> {
    let stem = Path::new(file).file_stem()?.to_string_lossy().into_owned();
    let last = stem.rsplit_once(' ')?.1;
    let (num, settled) = match last.strip_suffix("g~") {
        Some(n) => (n, false),
        None => (last.strip_suffix('g')?, true),
    };
    Some((num.parse().ok()?, settled))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn labels_and_weights_from_file_names() {
        assert_eq!(label_of("green apple (12).jpg"), "green apple");
        assert_eq!(label_of("apple__normal (3) 182g.jpg"), "apple__normal");
        assert_eq!(label_of("empty__empty (1) -2g~.jpg"), "empty__empty");
        assert_eq!(grams_of("apple__normal (3) 182g.jpg"), Some((182, true)));
        assert_eq!(grams_of("empty__empty (1) -2g~.jpg"), Some((-2, false)));
        assert_eq!(grams_of("green apple (12).jpg"), None);
        assert_eq!(grams_of("pear 2 (1).jpg"), None);
    }
}

// ---------------------------------------------------------------------------------------------
// Embedding

fn embed_all(args: &Args) -> Result<Vec<Embedded>> {
    let key = args.pipeline_key();
    let cache_path = args.cache_dir.join(format!("{}-{key}.json", dir_tag(&args.dir)));
    let mut entries: Vec<PathBuf> = fs::read_dir(&args.dir)
        .wrap_err_with(|| format!("reading {}", args.dir.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .collect();
    for sub in entries.clone().iter().filter(|p| p.is_dir()) {
        entries.extend(fs::read_dir(sub)?.filter_map(|e| e.ok().map(|e| e.path())));
    }
    let mut files: Vec<PathBuf> = entries
        .into_iter()
        .filter(|p| {
            p.extension()
                .map(|x| matches!(x.to_string_lossy().to_ascii_lowercase().as_str(), "jpg" | "jpeg" | "png" | "webp"))
                .unwrap_or(false)
        })
        .collect();
    files.sort();
    if files.is_empty() {
        bail!("no images in {}", args.dir.display());
    }

    let mut cached: HashMap<String, Embedded> = HashMap::new();
    if !args.no_cache
        && let Ok(text) = fs::read_to_string(&cache_path)
        && let Ok(cache) = serde_json::from_str::<Cache>(&text)
        && cache.pipeline == key
    {
        cached = cache.samples.into_iter().map(|s| (s.file.clone(), s)).collect();
    }

    let todo = files.iter().filter(|p| !cached.contains_key(&file_name(p))).count();
    println!("pipeline {key}: {} photos, {} cached, {todo} to embed", files.len(), files.len() - todo);

    let plates = if args.segmenter.is_plate() && todo > 0 { load_plate_refs(&files, args)? } else { HashMap::new() };
    if let Some(d) = &args.dump {
        fs::create_dir_all(d)?;
    }

    let mut models = None;
    let mut out = Vec::with_capacity(files.len());
    let started = Instant::now();
    let mut done = 0;
    for path in &files {
        let name = file_name(path);
        if let Some(e) = cached.remove(&name) {
            out.push(e);
            continue;
        }
        if models.is_none() {
            let env = ort::init().build()?;
            let model = if args.segmenter == SegMode::U2netp { Model::U2NetP } else { Model::U2Net };
            let seg = Segmenter::embedded_with_env(model, &env)?;
            let ext = object_recognizer::create_feature_extractor(&env)?;
            models = Some((env, seg, ext));
        }
        let (_, seg, ext) = models.as_mut().unwrap();
        let e = embed_one(path, args, seg, ext, &plates);
        if let Some(err) = e.error.as_ref().filter(|e| e.as_str() != NO_PLATE) {
            eprintln!("  {name}: {err}");
        }
        out.push(e);
        done += 1;
        if done % 20 == 0 || done == todo {
            println!("  embedded {done}/{todo} ({:.0} s)", started.elapsed().as_secs_f64());
        }
    }

    if todo > 0 {
        fs::create_dir_all(&args.cache_dir)?;
        let cache = Cache { pipeline: key, samples: out.clone() };
        fs::write(&cache_path, serde_json::to_string(&cache)?)?;
    }
    Ok(out)
}

fn embed_one(
    path: &Path,
    args: &Args,
    seg: &mut Segmenter,
    ext: &mut object_recognizer::feature_extraction::FeatureExtractor,
    plates: &HashMap<String, Vec<PlateRef>>,
) -> Embedded {
    let start = Instant::now();
    let mut e = Embedded {
        file: file_name(path),
        width: 0,
        height: 0,
        embeddings: vec![],
        pipeline_ms: 0.0,
        segment_ms: 0.0,
        embed_ms: 0.0,
        error: None,
    };
    let result = (|| -> Result<Vec<Vec<f32>>> {
        let img = image::open(path)?;
        e.width = img.width();
        e.height = img.height();
        let img = prepare(img, args)?;
        let t = Instant::now();
        let inputs: Vec<DynamicImage> = match args.segmenter {
            SegMode::U2net | SegMode::U2netp => seg
                .instance_squares(&img, Some(args.square))?
                .into_iter()
                .map(DynamicImage::ImageRgb8)
                .collect(),
            SegMode::None => vec![img],
            SegMode::CenterSquare => {
                let side = img.width().min(img.height());
                vec![img.crop_imm((img.width() - side) / 2, (img.height() - side) / 2, side, side)]
            }
            SegMode::PlateGrey | SegMode::PlateCrop | SegMode::PlateZoom => {
                let session = session_of(&e.file, e.width, e.height);
                // The plate is the median of the session's empty photos, minus this photo
                // (an empty photo must not be compared with itself).
                let refs: Vec<DynamicImage> = plates
                    .get(&session)
                    .into_iter()
                    .flatten()
                    .filter(|r| r.file != e.file)
                    .map(|r| r.img.clone())
                    .collect();
                if refs.is_empty() {
                    bail!(NO_PLATE);
                }
                let plate = CleanPlate::from_images(&refs)?;
                // Not timed: in the app the plate is refreshed while the tray is empty.
                let t = Instant::now();
                let out = plate_inputs(&img, &plate, args)?;
                e.segment_ms = t.elapsed().as_secs_f64() * 1000.0;
                out
            }
        };
        if !args.segmenter.is_plate() {
            e.segment_ms = t.elapsed().as_secs_f64() * 1000.0;
        }
        if let Some(dir) = &args.dump {
            let stem = Path::new(&e.file).file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
            for (i, inp) in inputs.iter().enumerate() {
                inp.to_rgb8().save(dir.join(format!("{stem}__{i}.png")))?;
            }
        }
        let t = Instant::now();
        let out = inputs.iter().map(|i| Ok(normalize(ext.extract(i)?))).collect();
        e.embed_ms = t.elapsed().as_secs_f64() * 1000.0;
        out
    })();
    match result {
        Ok(v) => e.embeddings = v,
        Err(err) => e.error = Some(format!("{err:#}")),
    }
    e.pipeline_ms = start.elapsed().as_secs_f64() * 1000.0;
    e
}

/// Downscale and encode like the app (`FrameScaler` + `EncodeJpeg`). The app resizes with GDI+
/// HighQualityBicubic; CatmullRom is the closest filter here, so results are close, not identical.
fn prepare(img: DynamicImage, args: &Args) -> Result<DynamicImage> {
    let img = match &args.roi {
        None => img,
        Some(r) => {
            let f: Vec<f64> = r.split(',').map(|x| x.trim().parse()).collect::<Result<_, _>>().wrap_err("bad --roi")?;
            let [x0, y0, x1, y1] = f[..] else { bail!("--roi needs x0,y0,x1,y1") };
            let (w, h) = (img.width() as f64, img.height() as f64);
            let (x, y) = ((x0 * w) as u32, (y0 * h) as u32);
            img.crop_imm(x, y, ((x1 * w) as u32).saturating_sub(x).max(1), ((y1 * h) as u32).saturating_sub(y).max(1))
        }
    };
    let (w, h) = (img.width(), img.height());
    let longest = w.max(h);
    let img = if args.max_edge > 0 && longest > args.max_edge {
        let scale = args.max_edge as f64 / longest as f64;
        let nw = ((w as f64 * scale).round() as u32).max(1);
        let nh = ((h as f64 * scale).round() as u32).max(1);
        img.resize_exact(nw, nh, FilterType::CatmullRom)
    } else {
        img
    };
    let rgb = img.to_rgb8();
    Ok(match args.format {
        Format::Png => DynamicImage::ImageRgb8(rgb), // lossless round trip = same pixels
        Format::Jpeg => {
            let mut buf = Vec::new();
            JpegEncoder::new_with_quality(&mut buf, args.quality).encode_image(&rgb)?;
            image::load_from_memory_with_format(&buf, ImageFormat::Jpeg)?
        }
    })
}

// ---------------------------------------------------------------------------------------------
// Clean plate (`object_recognizer::clean_plate`): the camera is fixed, so "what changed since the
// empty-tray photo" is the subject.

const NO_PLATE: &str = "no clean plate for this session";
/// Bump when `PlateParams::default()` or the clean-plate algorithm changes: it's in the cache key.
const PLATE_VERSION: u32 = 1;

struct PlateRef {
    file: String,
    img: DynamicImage,
}

/// Every empty-tray photo, prepared like the others, grouped by session.
fn load_plate_refs(files: &[PathBuf], args: &Args) -> Result<HashMap<String, Vec<PlateRef>>> {
    let mut map: HashMap<String, Vec<PlateRef>> = HashMap::new();
    for path in files {
        let file = file_name(path);
        if !label_of(&file).starts_with("empty") {
            continue;
        }
        let img = image::open(path).wrap_err_with(|| format!("opening {file}"))?;
        let session = session_of(&file, img.width(), img.height());
        let img = prepare(img, args)?;
        map.entry(session).or_default().push(PlateRef { file, img });
    }
    for (s, refs) in &map {
        println!("clean plate: session {s} has {} empty photo(s)", refs.len());
    }
    Ok(map)
}

fn plate_inputs(img: &DynamicImage, plate: &CleanPlate, args: &Args) -> Result<Vec<DynamicImage>> {
    let mut parts = plate.subjects(img)?;
    if args.plate_largest {
        parts.truncate(1); // biggest first
    }
    // As evaluated: grey and crop at natural size (the embedder resizes), zoom at --square.
    let (output, side) = match args.segmenter {
        SegMode::PlateGrey => (PlateOutput::Grey, args.grey_side),
        SegMode::PlateCrop => (PlateOutput::Crop, None),
        SegMode::PlateZoom => (PlateOutput::Zoom, Some(args.square)),
        _ => unreachable!(),
    };
    Ok(clean_plate::cutouts(img, &parts, output, side).into_iter().map(DynamicImage::ImageRgb8).collect())
}

fn normalize(mut v: Vec<f32>) -> Vec<f32> {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 0.0 {
        v.iter_mut().for_each(|x| *x /= norm);
    }
    v
}

/// File name, prefixed with its session folder when the photo is in a subfolder of the input
/// directory ("A/apple__normal (1).jpg").
fn file_name(p: &Path) -> String {
    let name = file_name_only(p);
    let in_sub = SUBFOLDER.with(|c| c.borrow().as_ref().is_some_and(|root| p.parent() != Some(root.as_path())));
    match p.parent().and_then(|d| d.file_name()) {
        Some(d) if in_sub => format!("{}/{name}", d.to_string_lossy()),
        _ => name,
    }
}

thread_local! {
    static SUBFOLDER: std::cell::RefCell<Option<PathBuf>> = const { std::cell::RefCell::new(None) };
}

fn file_name_only(p: &Path) -> String {
    p.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default()
}

fn dir_tag(dir: &Path) -> String {
    dir.file_name().map(|s| s.to_string_lossy().replace(' ', "_")).unwrap_or_else(|| "photos".into())
}

// ---------------------------------------------------------------------------------------------
// Scoring

#[derive(Clone, Debug)]
enum Mode {
    /// Each photo is queried against all other labeled photos (of one session, or all).
    LeaveOneOut(Option<String>),
    /// Train on one session, query with another.
    Cross { train: String, test: String },
    /// Photo-shoot sets: gallery = the "normal" shots (what staff would train with), queries =
    /// every other tag (edge, hand, flip, multi, mix, empty). No near-duplicate in the gallery.
    TrainNormal,
}

impl Mode {
    fn name(&self) -> String {
        match self {
            Mode::LeaveOneOut(None) => "leave-one-out, all photos".into(),
            Mode::LeaveOneOut(Some(s)) => format!("leave-one-out, session {s}"),
            Mode::Cross { train, test } => format!("cross-session, train {train} -> query {test}"),
            Mode::TrainNormal => "train on 'normal' shots -> query every other tag".into(),
        }
    }
    fn is_query(&self, s: &Sample) -> bool {
        match self {
            Mode::LeaveOneOut(None) => true,
            Mode::LeaveOneOut(Some(sess)) => &s.session == sess,
            Mode::Cross { test, .. } => &s.session == test,
            Mode::TrainNormal => s.tag != "normal",
        }
    }
    fn in_gallery(&self, s: &Sample, query: usize, idx: usize) -> bool {
        if s.sku.is_none() || s.e.embeddings.is_empty() {
            return false;
        }
        match self {
            Mode::LeaveOneOut(None) => idx != query,
            Mode::LeaveOneOut(Some(sess)) => idx != query && &s.session == sess,
            Mode::Cross { train, .. } => &s.session == train,
            Mode::TrainNormal => s.tag == "normal",
        }
    }
}

#[derive(Serialize, Clone, Copy, PartialEq, Eq, Debug)]
#[serde(rename_all = "snake_case")]
enum Outcome {
    Top1,
    Top3,
    Wrong,
    NoSubject,
    /// The expected SKU has no samples in the gallery (can't be right; reported separately).
    NotInGallery,
    /// Negative sample (no SKU); reported by its best score.
    Negative,
    /// Two products on the tray: top-1 is one of them / is not.
    MixHit,
    MixMiss,
}

#[derive(Serialize)]
struct QueryResult {
    file: String,
    tag: String,
    expected: Option<String>,
    subjects: usize,
    /// Best hit per SKU, best first (what `ClassifyAsync` returns).
    predicted: Vec<(String, f32)>,
    /// 0-based position of the expected SKU in `predicted`.
    rank: Option<usize>,
    outcome: Outcome,
}

#[derive(Serialize, Default)]
struct SkuStat {
    queries: usize,
    top1: usize,
}

#[derive(Serialize)]
struct ModeReport {
    mode: String,
    gallery_photos: usize,
    gallery_points: usize,
    /// Queries whose SKU is in the gallery: the denominator for accuracy.
    evaluated: usize,
    top1: usize,
    top3: usize,
    no_subject: usize,
    not_in_gallery: usize,
    negatives: usize,
    top1_accuracy: f64,
    top3_accuracy: f64,
    /// Top-1 scores of correct vs wrong answers, and best scores of queries that should match
    /// nothing (negatives and SKUs not in the gallery): guidance for a min-score threshold.
    correct_top1_scores: ScoreStats,
    wrong_top1_scores: ScoreStats,
    should_not_match_scores: ScoreStats,
    per_sku: BTreeMap<String, SkuStat>,
    /// Per photo-shoot tag: (top-1, evaluated). "mix" counts a hit if top-1 is either product.
    per_tag: BTreeMap<String, (usize, usize)>,
    queries: Vec<QueryResult>,
}

#[derive(Serialize, Default)]
struct ScoreStats {
    n: usize,
    min: Option<f32>,
    mean: Option<f32>,
    max: Option<f32>,
}

impl ScoreStats {
    fn of(v: &[f32]) -> Self {
        if v.is_empty() {
            return Self::default();
        }
        let min = v.iter().cloned().fold(f32::INFINITY, f32::min);
        let max = v.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mean = v.iter().sum::<f32>() / v.len() as f32;
        Self { n: v.len(), min: Some(min), mean: Some(mean), max: Some(max) }
    }
}

fn evaluate(samples: &[Sample], mode: &Mode, top_n: usize) -> ModeReport {
    let mut queries = Vec::new();
    let mut gallery_sizes = (0usize, 0usize);

    for (qi, q) in samples.iter().enumerate() {
        if !mode.is_query(q) {
            continue;
        }
        // Gallery points: (point id, sku, embedding)
        let gallery: Vec<(usize, &str, &[f32])> = samples
            .iter()
            .enumerate()
            .filter(|(i, s)| mode.in_gallery(s, qi, *i))
            .flat_map(|(i, s)| {
                s.e.embeddings.iter().enumerate().map(move |(j, v)| (i * 1000 + j, s.sku.as_deref().unwrap(), v.as_slice()))
            })
            .collect();
        let gallery_photos = gallery.iter().map(|(id, _, _)| id / 1000).collect::<HashSet<_>>().len();
        gallery_sizes = gallery_sizes.max((gallery_photos, gallery.len()));
        let gallery_skus: HashSet<&str> = gallery.iter().map(|(_, s, _)| *s).collect();

        let predicted = classify(&q.e.embeddings, &gallery, top_n);
        let rank = q.sku.as_ref().and_then(|sku| predicted.iter().position(|(p, _)| p == sku));
        let outcome = match &q.sku {
            None if !q.mix.is_empty() => match predicted.first() {
                Some((p, _)) if q.mix.contains(p) => Outcome::MixHit,
                _ => Outcome::MixMiss,
            },
            None => Outcome::Negative,
            Some(sku) if !gallery_skus.contains(sku.as_str()) => Outcome::NotInGallery,
            Some(_) if q.e.embeddings.is_empty() => Outcome::NoSubject,
            Some(_) => match rank {
                Some(0) => Outcome::Top1,
                Some(r) if r < 3 => Outcome::Top3,
                _ => Outcome::Wrong,
            },
        };
        queries.push(QueryResult {
            file: q.e.file.clone(),
            tag: q.tag.clone(),
            expected: q.sku.clone(),
            subjects: q.e.embeddings.len(),
            predicted,
            rank,
            outcome,
        });
    }

    let count = |o: Outcome| queries.iter().filter(|q| q.outcome == o).count();
    let (top1, top3_only, wrong, no_subject) = (count(Outcome::Top1), count(Outcome::Top3), count(Outcome::Wrong), count(Outcome::NoSubject));
    let evaluated = top1 + top3_only + wrong + no_subject;
    let top_score = |q: &QueryResult| q.predicted.first().map(|p| p.1);

    let correct: Vec<f32> = queries.iter().filter(|q| q.outcome == Outcome::Top1).filter_map(top_score).collect();
    let wrong_scores: Vec<f32> = queries
        .iter()
        .filter(|q| matches!(q.outcome, Outcome::Top3 | Outcome::Wrong))
        .filter_map(top_score)
        .collect();
    let should_not: Vec<f32> = queries
        .iter()
        .filter(|q| matches!(q.outcome, Outcome::Negative | Outcome::NotInGallery))
        .filter_map(top_score)
        .collect();

    let mut per_sku: BTreeMap<String, SkuStat> = BTreeMap::new();
    for q in &queries {
        if matches!(q.outcome, Outcome::Top1 | Outcome::Top3 | Outcome::Wrong | Outcome::NoSubject) {
            let st = per_sku.entry(q.expected.clone().unwrap()).or_default();
            st.queries += 1;
            st.top1 += (q.outcome == Outcome::Top1) as usize;
        }
    }

    let mut per_tag: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    for q in &queries {
        let hit = match q.outcome {
            Outcome::Top1 | Outcome::MixHit => true,
            Outcome::Top3 | Outcome::Wrong | Outcome::NoSubject | Outcome::MixMiss => false,
            _ => continue,
        };
        let key = if q.outcome == Outcome::MixHit || q.outcome == Outcome::MixMiss {
            "mix".to_string()
        } else if q.tag.is_empty() {
            "-".into()
        } else {
            q.tag.clone()
        };
        let t = per_tag.entry(key).or_default();
        t.0 += hit as usize;
        t.1 += 1;
    }

    let pct = |n: usize| if evaluated == 0 { 0.0 } else { n as f64 / evaluated as f64 };
    ModeReport {
        mode: mode.name(),
        gallery_photos: gallery_sizes.0,
        gallery_points: gallery_sizes.1,
        evaluated,
        top1,
        top3: top1 + top3_only,
        no_subject,
        not_in_gallery: count(Outcome::NotInGallery),
        negatives: count(Outcome::Negative),
        top1_accuracy: pct(top1),
        top3_accuracy: pct(top1 + top3_only),
        correct_top1_scores: ScoreStats::of(&correct),
        wrong_top1_scores: ScoreStats::of(&wrong_scores),
        should_not_match_scores: ScoreStats::of(&should_not),
        per_sku,
        per_tag,
        queries,
    }
}

/// Same as `ClassifyAsync` / the core's classify: search each subject (top n), sort by score,
/// one entry per point, top n; then best hit per SKU, best first.
fn classify(subjects: &[Vec<f32>], gallery: &[(usize, &str, &[f32])], top_n: usize) -> Vec<(String, f32)> {
    let n = top_n.max(1);
    let mut hits: Vec<(usize, &str, f32)> = Vec::new();
    for q in subjects {
        let mut scored: Vec<(usize, &str, f32)> = gallery.iter().map(|(id, sku, v)| (*id, *sku, dot(q, v))).collect();
        scored.sort_by(|a, b| b.2.total_cmp(&a.2));
        scored.truncate(n);
        hits.extend(scored);
    }
    hits.sort_by(|a, b| b.2.total_cmp(&a.2));
    let mut seen = HashSet::new();
    hits.retain(|h| seen.insert(h.0));
    hits.truncate(n);

    let mut out: Vec<(String, f32)> = Vec::new();
    for (_, sku, score) in hits {
        if !out.iter().any(|(s, _)| s == sku) {
            out.push((sku.to_string(), score));
        }
    }
    out
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

// ---------------------------------------------------------------------------------------------
// Output

fn print_dataset(samples: &[Sample]) {
    let mut by_session: BTreeMap<&str, (usize, usize, usize, HashSet<&str>)> = BTreeMap::new();
    for s in samples {
        let e = by_session.entry(&s.session).or_default();
        e.0 += 1;
        if s.sku.is_none() {
            e.1 += 1;
        }
        if s.e.embeddings.is_empty() {
            e.2 += 1;
        }
        if let Some(sku) = &s.sku {
            e.3.insert(sku);
        }
    }
    let n = samples.len().max(1) as f64;
    let mean = |f: fn(&Sample) -> f64| samples.iter().map(f).sum::<f64>() / n;
    let subjects: usize = samples.iter().map(|s| s.e.embeddings.len()).sum();
    println!(
        "\n{} photos, {} subjects found, {} labels",
        samples.len(),
        subjects,
        samples.iter().map(|s| s.label.as_str()).collect::<HashSet<_>>().len(),
    );
    println!(
        "mean per photo (as cached): segment {:.0} ms + embed {:.0} ms; whole pipeline incl. decode {:.0} ms",
        mean(|s| s.e.segment_ms),
        mean(|s| s.e.embed_ms),
        mean(|s| s.e.pipeline_ms)
    );
    let errors: Vec<&Sample> = samples.iter().filter(|s| s.e.error.is_some()).collect();
    if let Some(first) = errors.first() {
        println!("WARNING: {} photos failed; first error: {}", errors.len(), first.e.error.as_deref().unwrap_or(""));
    }
    for (session, (n, neg, none, skus)) in by_session {
        println!("  session {session}: {n} photos, {} SKUs, {neg} negatives, {none} with no subject found", skus.len());
    }
}

fn print_report(r: &ModeReport, show_misses: usize) {
    println!("\n== {} ==", r.mode);
    println!(
        "  gallery: {} photos / {} points; evaluated {} queries ({} SKU not in gallery, {} negatives)",
        r.gallery_photos, r.gallery_points, r.evaluated, r.not_in_gallery, r.negatives
    );
    println!(
        "  top-1 {}/{} = {:.1}%   top-3 {}/{} = {:.1}%   no subject found: {}",
        r.top1,
        r.evaluated,
        r.top1_accuracy * 100.0,
        r.top3,
        r.evaluated,
        r.top3_accuracy * 100.0,
        r.no_subject
    );
    let fmt = |s: &ScoreStats| match (s.min, s.mean, s.max) {
        (Some(a), Some(b), Some(c)) => format!("n={:<3} min {a:.3}  mean {b:.3}  max {c:.3}", s.n),
        _ => "n=0".to_string(),
    };
    println!("  top-1 score, correct:        {}", fmt(&r.correct_top1_scores));
    println!("  top-1 score, wrong:          {}", fmt(&r.wrong_top1_scores));
    println!("  best score, should not match: {}", fmt(&r.should_not_match_scores));

    if r.per_tag.len() > 1 || r.per_tag.keys().any(|k| k != "-") {
        let tags: Vec<String> = r
            .per_tag
            .iter()
            .map(|(t, (h, n))| format!("{t} {h}/{n}"))
            .collect();
        println!("  top-1 per tag: {}", tags.join(", "));
    }
    let weak: Vec<String> = r
        .per_sku
        .iter()
        .filter(|(_, s)| s.top1 < s.queries)
        .map(|(sku, s)| format!("{sku} {}/{}", s.top1, s.queries))
        .collect();
    if !weak.is_empty() {
        println!("  SKUs with top-1 misses: {}", weak.join(", "));
    }

    let misses: Vec<&QueryResult> = r
        .queries
        .iter()
        .filter(|q| matches!(q.outcome, Outcome::Top3 | Outcome::Wrong | Outcome::NoSubject | Outcome::MixMiss))
        .collect();
    for q in misses.iter().take(show_misses) {
        let got = q
            .predicted
            .iter()
            .take(3)
            .map(|(s, sc)| format!("{s} {sc:.3}"))
            .collect::<Vec<_>>()
            .join(", ");
        let rank = q.rank.map(|r| format!("expected at #{}", r + 1)).unwrap_or_else(|| "expected not in top".into());
        println!(
            "    miss {:<28} want {:<13} got [{}] ({}, {} subject(s))",
            q.file,
            q.expected.as_deref().unwrap_or("-"),
            got,
            rank,
            q.subjects
        );
    }
    if misses.len() > show_misses {
        println!("    ... {} more misses (see --out report)", misses.len() - show_misses);
    }
}
