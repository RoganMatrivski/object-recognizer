//! Subject cutout for a **fixed camera**: the subject is whatever changed since a photo of the
//! empty scene (the "clean plate"). No model, a few milliseconds per frame, and an empty scene
//! comes out as "no subject" instead of a false match.
//!
//! 1. Both images are shrunk to [`PlateParams::edge`] (fast, blind to JPEG noise and 1-px shifts).
//! 2. Global lighting drift (auto exposure, white balance) is divided out: most of the frame is
//!    background, so the median photo/plate ratio per channel is the lighting change.
//! 3. A pixel changed if its **colour** changed (chromaticity), or if it got much darker than a
//!    shadow or much brighter. A shadow darkens the background without changing its colour, so it
//!    mostly stays background.
//! 4. Open (specks), close (cracks), fill holes, split into regions, drop tiny regions.
//!
//! The plate must be taken from frames of the **same size and framing** as the queries
//! (same camera, same downscale). Refresh it whenever the scene is known to be empty (for a
//! kiosk: the scale reads 0 and is steady), so lighting changes during the day are absorbed.
//!
//! Evaluation and the choice of constants: `docs/evaluation.md#clean-plate-2026-11-26`.

use image::{DynamicImage, GrayImage, Luma, RgbImage, imageops::FilterType};
use imageproc::{
    distance_transform::Norm,
    morphology::{close, dilate, open},
};
use object_recognizer_subject_cutout::{
    apply_mask, fill_holes, mask_bbox, split_instances, square_on, variables::SQUARE_BG,
};

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("clean plate is {plate:?} but the frame is {frame:?}; take the plate from the same camera and downscale")]
    SizeMismatch { plate: (u32, u32), frame: (u32, u32) },
    #[error("no images to build a clean plate from")]
    NoImages,
    /// The largest changed region is something that was in the plate and is gone now (the
    /// plate was taken with an item or a hand on the tray): the frame there looks like the
    /// surrounding empty tray. Retake the plate with the scene empty.
    #[error("the clean plate has something in it that is gone now (it wasn't taken on an empty tray); retake the empty-tray reference")]
    PlateNotEmpty,
}

pub type Result<T> = std::result::Result<T, Error>;

/// Tuning. `Default` is what was evaluated; changing it changes every embedding made from
/// clean-plate cutouts.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlateParams {
    /// Long edge of the working copy the difference runs on.
    pub edge: u32,
    /// Colour change threshold: sum of |Δ| of the chromaticities (R, G, B over R+G+B), 0–2.
    pub chroma_t: f32,
    /// Brightness ratio (photo/plate) below this is "too dark for a shadow": changed.
    pub shadow_min: f32,
    /// Brightness ratio above this is "too bright for lighting drift": changed.
    pub bright_max: f32,
    /// Under this brightness (0–255) colour is noise: compare plain RGB instead.
    pub dark_l: f32,
    /// Per-channel RGB difference for dark pixels.
    pub dark_diff: f32,
    /// Regions smaller than 1/min_area_divisor of the working copy are dropped.
    pub min_area_divisor: u32,
    /// Ring width (working pixels) around a region, used to tell an item from a "ghost" of
    /// something that was in the plate.
    pub ghost_ring: u8,
}

impl Default for PlateParams {
    fn default() -> Self {
        Self {
            edge: 256,
            chroma_t: 0.06,
            shadow_min: 0.45,
            bright_max: 1.35,
            dark_l: 30.0,
            dark_diff: 35.0,
            min_area_divisor: 200,
            ghost_ring: 4,
        }
    }
}

/// What the cutout hands to the embedder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlateOutput {
    /// The whole frame with the background greyed out (`SQUARE_BG`): one image. Same framing for
    /// every photo, so position and size on the tray are kept. Best in evaluation.
    Grey,
    /// One tight crop per subject, zoomed into a square (like the U2Net path).
    Zoom,
    /// One window of half the frame's short edge around each subject, background greyed:
    /// real scale, more detail than `Grey`.
    Crop,
}

/// An empty-scene reference.
#[derive(Clone, Debug)]
pub struct CleanPlate {
    small: RgbImage,
    width: u32,
    height: u32,
    params: PlateParams,
}

impl CleanPlate {
    /// Plate from one empty-scene frame.
    pub fn from_image(img: &DynamicImage) -> Self {
        Self::from_image_with(img, PlateParams::default())
    }

    pub fn from_image_with(img: &DynamicImage, params: PlateParams) -> Self {
        Self { small: small_of(img, params.edge), width: img.width(), height: img.height(), params }
    }

    /// Plate from several empty-scene frames: per-pixel median, so a hand or shadow in one of
    /// them drops out. All frames must be the same size.
    pub fn from_images(imgs: &[DynamicImage]) -> Result<Self> {
        Self::from_images_with(imgs, PlateParams::default())
    }

    pub fn from_images_with(imgs: &[DynamicImage], params: PlateParams) -> Result<Self> {
        let first = imgs.first().ok_or(Error::NoImages)?;
        let size = (first.width(), first.height());
        let smalls = imgs
            .iter()
            .map(|i| {
                if (i.width(), i.height()) != size {
                    return Err(Error::SizeMismatch { plate: size, frame: (i.width(), i.height()) });
                }
                Ok(small_of(i, params.edge))
            })
            .collect::<Result<Vec<_>>>()?;
        let refs: Vec<&RgbImage> = smalls.iter().collect();
        Ok(Self { small: median(&refs), width: size.0, height: size.1, params })
    }

    pub fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    pub fn params(&self) -> PlateParams {
        self.params
    }

    /// Whether `img` has the plate's size (a precondition for [`subjects`](Self::subjects)).
    pub fn fits(&self, img: &DynamicImage) -> bool {
        (img.width(), img.height()) == (self.width, self.height)
    }

    fn check(&self, img: &DynamicImage) -> Result<()> {
        if self.fits(img) {
            Ok(())
        } else {
            Err(Error::SizeMismatch { plate: self.size(), frame: (img.width(), img.height()) })
        }
    }

    /// One binary mask per changed region at working size (long edge `params.edge`), biggest
    /// first. Empty when nothing changed.
    pub fn subjects(&self, img: &DynamicImage) -> Result<Vec<GrayImage>> {
        self.check(img)?;
        let p = &self.params;
        let small = small_of(img, p.edge);
        let (w, h) = small.dimensions();

        let mut gains = [1f32; 3];
        for (c, g) in gains.iter_mut().enumerate() {
            let mut v: Vec<f32> = small
                .pixels()
                .zip(self.small.pixels())
                .filter(|(_, r)| r[c] > 10)
                .map(|(q, r)| q[c] as f32 / r[c] as f32)
                .collect();
            if !v.is_empty() {
                let mid = v.len() / 2;
                v.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
                *g = v[mid].max(0.05);
            }
        }

        let mut mask = GrayImage::new(w, h);
        for (x, y, q) in small.enumerate_pixels() {
            let r = self.small.get_pixel(x, y);
            let q = [q[0] as f32 / gains[0], q[1] as f32 / gains[1], q[2] as f32 / gains[2]];
            let r = [r[0] as f32, r[1] as f32, r[2] as f32];
            if changed(q, r, p) {
                mask.put_pixel(x, y, Luma([255]));
            }
        }
        let mask = open(&mask, Norm::LInf, 1);
        let mask = close(&mask, Norm::LInf, 3);
        let mask = fill_holes(&mask);
        Ok(split_instances(&mask, (w * h) / p.min_area_divisor.max(1)))
    }

    /// Images for the embedder, empty when nothing changed (empty scene).
    ///
    /// `side = Some(n)`: every image is n×n (`Grey` stretches the frame, like the embedder's
    /// own resize would). `None`: natural size (`Grey` = the frame, `Zoom` = the crop's long
    /// side, `Crop` = the window).
    pub fn squares(&self, img: &DynamicImage, output: PlateOutput, side: Option<u32>) -> Result<Vec<RgbImage>> {
        let parts = self.subjects(img)?;
        Ok(cutouts(img, &parts, output, side))
    }

    /// Like [`squares`](Self::squares), but only for the largest changed region: leftover
    /// glare or reflection blobs never become samples or queries of their own. At most one
    /// image; empty for an empty scene. Fails with [`Error::PlateNotEmpty`] when that region
    /// is a "ghost" of something in the plate rather than an item in the frame.
    pub fn largest_square(
        &self,
        img: &DynamicImage,
        output: PlateOutput,
        side: Option<u32>,
    ) -> Result<Vec<RgbImage>> {
        let mut parts = self.subjects(img)?;
        parts.truncate(1); // biggest first
        if let Some(mask) = parts.first()
            && self.is_ghost(&small_of(img, self.params.edge), mask)
        {
            return Err(Error::PlateNotEmpty);
        }
        Ok(cutouts(img, &parts, output, side))
    }
}

impl CleanPlate {
    /// True when `mask` marks something that was in the plate, not in the frame: inside the
    /// mask the frame matches its own surroundings (empty tray), while the plate doesn't.
    fn is_ghost(&self, small: &RgbImage, mask: &GrayImage) -> bool {
        let ring = dilate(mask, Norm::LInf, self.params.ghost_ring);
        let mean = |img: &RgbImage, inside: bool| {
            let (mut sum, mut n) = ([0f32; 3], 0f32);
            for ((px, m), r) in img.pixels().zip(mask.pixels()).zip(ring.pixels()) {
                let take = if inside { m[0] > 0 } else { m[0] == 0 && r[0] > 0 };
                if take {
                    for c in 0..3 {
                        sum[c] += px[c] as f32;
                    }
                    n += 1.0;
                }
            }
            (n > 0.0).then(|| sum.map(|v| v / n))
        };
        let (Some(fi), Some(fr), Some(pi), Some(pr)) =
            (mean(small, true), mean(small, false), mean(&self.small, true), mean(&self.small, false))
        else {
            return false;
        };
        !changed(fi, fr, &self.params) && changed(pi, pr, &self.params)
    }
}

/// Embedder inputs for already computed subject masks (see [`CleanPlate::subjects`]); lets a
/// caller filter the regions first (for example keep only the biggest).
pub fn cutouts(img: &DynamicImage, parts: &[GrayImage], output: PlateOutput, side: Option<u32>) -> Vec<RgbImage> {
    let Some(first) = parts.first() else {
        return vec![];
    };
    let (w, h) = (img.width(), img.height());
    let (sw, sh) = first.dimensions();
    // Working-size box (inclusive) -> photo box (exclusive end), padded by 2 working pixels.
    let to_photo = |(x0, y0, x1, y1): (u32, u32, u32, u32)| {
        let (x0, y0) = (x0.saturating_sub(2), y0.saturating_sub(2));
        let (x1, y1) = ((x1 + 3).min(sw), (y1 + 3).min(sh));
        (x0 * w / sw, y0 * h / sh, (x1 * w).div_ceil(sw).min(w), (y1 * h).div_ceil(sh).min(h))
    };

    match output {
        PlateOutput::Grey => {
            let mut union = GrayImage::new(sw, sh);
            for part in parts {
                for (u, q) in union.pixels_mut().zip(part.pixels()) {
                    u[0] = u[0].max(q[0]);
                }
            }
            // At the output size directly: no full-resolution blend when only n×n is needed.
            let (ow, oh) = side.map_or((w, h), |s| (s, s));
            let frame = match side {
                Some(s) => img.resize_exact(s, s, FilterType::Triangle).to_rgb8(),
                None => img.to_rgb8(),
            };
            vec![grey_outside(&frame, &upscale_mask(&union, ow, oh))]
        }
        PlateOutput::Zoom => parts
            .iter()
            .filter_map(|part| {
                let (x0, y0, x1, y1) = to_photo(mask_bbox(part)?);
                let m = upscale_mask(part, w, h);
                let m = image::imageops::crop_imm(&m, x0, y0, x1 - x0, y1 - y0).to_image();
                let rgba = apply_mask(&img.crop_imm(x0, y0, x1 - x0, y1 - y0), &m);
                Some(square_on(&rgba, SQUARE_BG, side))
            })
            .collect(),
        PlateOutput::Crop => {
            let rgb = img.to_rgb8();
            let short = w.min(h);
            parts
                .iter()
                .filter_map(|part| {
                    let (x0, y0, x1, y1) = to_photo(mask_bbox(part)?);
                    let win = (short / 2).max(x1 - x0).max(y1 - y0).min(short);
                    let (cx, cy) = ((x0 + x1) / 2, (y0 + y1) / 2);
                    let left = cx.saturating_sub(win / 2).min(w - win);
                    let top = cy.saturating_sub(win / 2).min(h - win);
                    let masked = grey_outside(&rgb, &upscale_mask(part, w, h));
                    let crop = image::imageops::crop_imm(&masked, left, top, win, win).to_image();
                    Some(match side {
                        Some(s) if s != win => image::imageops::resize(&crop, s, s, FilterType::Triangle),
                        _ => crop,
                    })
                })
                .collect()
        }
    }
}

fn small_of(img: &DynamicImage, edge: u32) -> RgbImage {
    let (w, h) = (img.width(), img.height());
    let s = w.max(h).max(1) as f64;
    let (sw, sh) = (
        ((w as f64 * edge as f64 / s).round() as u32).max(1),
        ((h as f64 * edge as f64 / s).round() as u32).max(1),
    );
    img.resize_exact(sw, sh, FilterType::Triangle).to_rgb8()
}

/// Per-pixel, per-channel median.
fn median(refs: &[&RgbImage]) -> RgbImage {
    let (w, h) = refs[0].dimensions();
    let mut out = RgbImage::new(w, h);
    let mut v = Vec::with_capacity(refs.len());
    for (x, y, q) in out.enumerate_pixels_mut() {
        for c in 0..3 {
            v.clear();
            v.extend(refs.iter().map(|r| r.get_pixel(x, y)[c]));
            v.sort_unstable();
            let n = v.len();
            q[c] = if n % 2 == 1 { v[n / 2] } else { ((v[n / 2 - 1] as u16 + v[n / 2] as u16) / 2) as u8 };
        }
    }
    out
}

fn changed(q: [f32; 3], r: [f32; 3], p: &PlateParams) -> bool {
    let (lq, lr) = ((q[0] + q[1] + q[2]) / 3.0, (r[0] + r[1] + r[2]) / 3.0);
    if lq.max(lr) < p.dark_l {
        return (0..3).any(|c| (q[c] - r[c]).abs() > p.dark_diff);
    }
    let ratio = (lq + 1.0) / (lr + 1.0);
    if !(p.shadow_min..=p.bright_max).contains(&ratio) {
        return true;
    }
    let (sq, sr) = (lq * 3.0 + 1e-3, lr * 3.0 + 1e-3);
    let dc: f32 = (0..3).map(|c| (q[c] / sq - r[c] / sr).abs()).sum();
    dc > p.chroma_t
}

/// Working-size mask -> soft mask of `w`×`h`, grown by one working pixel so edges stay inside.
fn upscale_mask(mask: &GrayImage, w: u32, h: u32) -> GrayImage {
    image::imageops::resize(&dilate(mask, Norm::LInf, 1), w, h, FilterType::Triangle)
}

/// `img` with everything outside `mask` blended to `SQUARE_BG` (the embedder's zero point).
fn grey_outside(img: &RgbImage, mask: &GrayImage) -> RgbImage {
    let mut out = img.clone();
    for (q, m) in out.pixels_mut().zip(mask.pixels()) {
        let a = m[0] as u32;
        for c in 0..3 {
            q[c] = ((q[c] as u32 * a + SQUARE_BG[c] as u32 * (255 - a) + 127) / 255) as u8;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;

    const W: u32 = 320;
    const H: u32 = 240;
    const TRAY: [u8; 3] = [150, 150, 145];

    fn scene(f: impl Fn(u32, u32) -> Option<[u8; 3]>) -> DynamicImage {
        DynamicImage::ImageRgb8(RgbImage::from_fn(W, H, |x, y| Rgb(f(x, y).unwrap_or(TRAY))))
    }

    fn block(x: u32, y: u32) -> bool {
        (100..180).contains(&x) && (60..140).contains(&y)
    }

    #[test]
    fn unchanged_scene_has_no_subject() {
        let empty = scene(|_, _| None);
        let plate = CleanPlate::from_image(&empty);
        assert!(plate.subjects(&empty).unwrap().is_empty());
        assert!(plate.squares(&empty, PlateOutput::Grey, Some(224)).unwrap().is_empty());
    }

    #[test]
    fn coloured_item_is_one_subject_in_the_right_place() {
        let plate = CleanPlate::from_image(&scene(|_, _| None));
        let item = scene(|x, y| block(x, y).then_some([200, 40, 30]));
        let parts = plate.subjects(&item).unwrap();
        assert_eq!(parts.len(), 1);
        // Working copy is 256x192 (0.8x): the block is at x 80..144, y 48..112.
        let (x0, y0, x1, y1) = mask_bbox(&parts[0]).unwrap();
        assert!((78..=82).contains(&x0) && (142..=146).contains(&x1), "x {x0}..{x1}");
        assert!((46..=50).contains(&y0) && (110..=114).contains(&y1), "y {y0}..{y1}");

        for output in [PlateOutput::Grey, PlateOutput::Zoom, PlateOutput::Crop] {
            let sq = plate.squares(&item, output, Some(224)).unwrap();
            assert_eq!(sq.len(), 1, "{output:?}");
            assert_eq!(sq[0].dimensions(), (224, 224), "{output:?}");
        }
        // Grey keeps the framing: the corner is background grey, the block centre is the item.
        let grey = &plate.squares(&item, PlateOutput::Grey, None).unwrap()[0];
        assert_eq!(grey.dimensions(), (W, H));
        assert_eq!(grey.get_pixel(2, 2).0, SQUARE_BG);
        assert_eq!(grey.get_pixel(140, 100).0, [200, 40, 30]);
    }

    #[test]
    fn shadow_is_not_a_subject() {
        let plate = CleanPlate::from_image(&scene(|_, _| None));
        // Same colour, 60% brightness: a shadow.
        let shadow = scene(|x, y| block(x, y).then_some([90, 90, 87]));
        assert!(plate.subjects(&shadow).unwrap().is_empty());
    }

    #[test]
    fn global_lighting_change_is_not_a_subject() {
        let plate = CleanPlate::from_image(&scene(|_, _| None));
        let dimmer = scene(|_, _| Some([120, 120, 116]));
        assert!(plate.subjects(&dimmer).unwrap().is_empty());
    }

    #[test]
    fn median_drops_an_object_seen_in_one_plate_only() {
        let empty = scene(|_, _| None);
        let with_hand = scene(|x, y| block(x, y).then_some([60, 40, 200]));
        let plate = CleanPlate::from_images(&[empty.clone(), with_hand, empty.clone()]).unwrap();
        assert!(plate.subjects(&empty).unwrap().is_empty());
    }

    #[test]
    fn plate_taken_with_an_item_on_it_is_rejected() {
        let plate = CleanPlate::from_image(&scene(|x, y| block(x, y).then_some([200, 40, 30])));
        let empty = scene(|_, _| None);
        assert!(matches!(
            plate.largest_square(&empty, PlateOutput::Zoom, Some(224)),
            Err(Error::PlateNotEmpty)
        ));
    }

    #[test]
    fn size_mismatch_is_an_error() {
        let plate = CleanPlate::from_image(&scene(|_, _| None));
        let other = DynamicImage::ImageRgb8(RgbImage::from_pixel(W / 2, H / 2, Rgb(TRAY)));
        assert!(!plate.fits(&other));
        assert!(matches!(plate.subjects(&other), Err(Error::SizeMismatch { .. })));
        assert!(matches!(CleanPlate::from_images(&[]), Err(Error::NoImages)));
    }
}
