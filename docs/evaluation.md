# Accuracy evaluation

`tools/eval` measures recognition accuracy on a folder of labeled photos, using the core's
own segmentation and embedding and the app's classify merge.

```
cargo run --release -p object-recognizer-eval -- <photo dir> [--format png|jpeg] [--quality 85] [--max-edge 1024] [--out report.json]
```

- **Photos:** named `<label> (n).jpg`. `tools/eval/labels.csv` maps labels to SKUs. An empty SKU
  marks a negative (for example an empty tray); an unlisted label is used as its own SKU.
- **Pipeline (`--max-edge`, `--format`, `--quality`):** the same steps as the app's upload
  (downscale, then JPEG or lossless). The app resizes with GDI+ bicubic and the tool with
  CatmullRom, so pixels are close, not identical.
- **Cache:** embeddings per pipeline go to `target/eval-cache/`, so changing `labels.csv` or the
  scoring re-runs instantly. `--no-cache` recomputes.
- **Scoring:** in memory, with cosine similarity (the vector DB's metric; at this size qdrant
  searches exhaustively, so results match) and `ClassifyAsync`'s merge (top n per subject, dedupe
  by point, top n, best hit per SKU).
- **Sessions** are told apart by image resolution, a stand-in for "different camera or day".

Modes:

| Mode | Gallery (training) | Queries |
|---|---|---|
| leave-one-out, all | every labeled photo except the query | every photo |
| leave-one-out, per session | same, within one session | that session |
| cross-session A → B | all of session A | session B |

Queries whose SKU has no training photos are reported separately ("not in gallery"), together
with negatives, as **should-not-match** scores.

## Results, `samplead` set (2026-11-26)

224 photos in two sessions: 2560×1440 (158 photos, 12 SKUs) and 3264×2448 (66 photos, 15 SKUs,
2 empty-tray negatives). Only 6 SKUs appear in both sessions. Downscaled to 1024 px.

| Mode | JPEG q85 (app today) top-1 / top-3 | PNG (lossless) top-1 / top-3 |
|---|---|---|
| Leave-one-out, all | **88.3% / 95.5%** | 85.1% / 95.0% |
| Leave-one-out, 2560×1440 | 96.2% / 99.4% | 96.2% / 99.4% |
| Leave-one-out, 3264×2448 | 75.0% / 92.2% | 68.8% / 90.6% |
| Cross, 2560×1440 → 3264×2448 (30 queries) | 56.7% / 56.7% | 56.7% / 56.7% |
| Cross, 3264×2448 → 2560×1440 (73 queries) | 47.9% / 84.9% | 46.6% / 86.3% |

### What it shows

1. **JPEG q85 costs no accuracy.** It's level with or slightly ahead of PNG everywhere; the
   differences are within noise for this size. This settles the JPEG trade-off from
   [client-integration.md](client-integration.md#upload-format).
2. **Training in one session and recognizing in another is the weak spot: about 50% top-1.**
   Photos from the same session match well (96%), but they're near-duplicates (same lighting,
   same placement), so that figure is optimistic. Cross-session misses are mostly similar-looking
   produce: green pepper ↔ green apple / tomato, red pepper ↔ apple / tomato, papaya ↔ green
   apple, green apple ↔ pear 2. **In practice, each store needs to train with its own camera and
   setup, and several placements per product help.**
3. **Empty tray still produces a "subject" and a confident match.** Both empty photos found one
   subject (the tray or its sticker) and matched `cola` at 0.88–0.90, while correct matches score
   0.61–0.99. So **a minimum-score threshold can't reject an empty tray**. It needs a separate
   check: segmentation area or confidence, the scale's weight reading, or "empty tray"
   samples trained as their own class.
4. **Scores don't separate right from wrong well.** Cross-session wrong answers reach 0.82–0.88,
   and should-not-match queries reach 0.94. A fixed `min_score` will trade misses for false
   matches; use the report's score distributions to pick one.

## Masking vs no masking (2026-11-26)

`--segmenter` chooses what goes into the embedder: `u2net` (the app today: U2Net mask → one grey
square per subject), `none` (the whole frame, stretched to 256²) or `center-square` (the centre
square of the frame). All runs: 1024 px, JPEG q85. Times are on the dev desktop.

| Setup | Mask + embed time | Leave-one-out top-1 | Cross 16:9 → 4:3 | Cross 4:3 → 16:9 (top-1 / top-3) |
|---|---|---|---|---|
| U2Net, 224 squares (app today) | 219 + 30 ms | 88.3% | 56.7% | 47.9% / 84.9% |
| U2Net, 256 squares | 219 + 31 ms | 87.4% | 60.0% | 45.2% / 84.9% |
| **No mask, whole frame** | 0 + 26 ms | **90.5%** | **80.0%** | **71.2% / 98.6%** |
| **No mask, centre square** | 1 + 24 ms | 87.8% | **86.7%** | **83.6% / 100%** |

- **Skipping the mask was both about 10× faster and much more accurate across sessions** on this
  set. Likely reason: each cutout is scaled to fill its square, so a small apple, a tomato and a
  red pepper look alike. The whole frame keeps their size relative to the tray. It also keeps
  any errors from the mask step out of the embedding.
- Centre square did best across sessions, probably because it cuts off the table and surroundings
  that differ between sessions. A calibrated **tray crop** per installation should do at least as
  well, and won't cut off items near the sides of a 16:9 frame.
- Caveats: whole-frame embedding gives one result per photo, so it can't tell apart several
  different items weighed together (the mask path can). It still matches an empty tray at
  about 0.9, but with whole frames, "empty tray" photos can simply be trained as their own class.
  It also depends more on a fixed camera position; if the camera moves, retrain.
- `--segmenter u2netp` fails on every photo: `u2netp.onnx` expects 320² input, but the segmenter
  always feeds 256² (`INPUT_SIZE`). See the backlog.
- Cutouts are made at 224 and then resized to the embedder's 256 input. Making them at 256
  didn't change accuracy, so that's not worth acting on.

## Clean plate (2026-11-26)

The kiosk camera is fixed, so the subject is "whatever changed since the empty tray". The
clean-plate modes build a reference from the session's **empty-tray photos** (per-pixel median,
leaving out the query itself), then on a 256-px copy:

1. divide out global lighting drift (median photo/plate ratio per channel);
2. mark a pixel as changed if its **colour** changed (chromaticity), or if it got much darker
   than a shadow (< 0.45×) or brighter (> 1.35×). A shadow darkens the tray without changing
   its colour, so it mostly stays background;
3. open (specks), close (cracks), fill holes, split into regions, drop regions under 0.5% of the
   image.

Then `--segmenter plate-grey` (whole frame, background grey), `plate-crop` (window of half the
short edge around each region, background grey, real scale) or `plate-zoom` (tight crop zoomed
into a square, like the U2Net path). `--plate-largest` keeps only the biggest region; `--dump
<dir>` saves what the embedder sees. Constants are at the top of the clean-plate section in
`tools/eval/src/main.rs`; bump `PLATE_VERSION` when changing them (it's in the cache key).

First test: only the 3264×2448 session has empty photos (2), so 66 photos, 64 queries,
leave-one-out within that session. All 1024 px, JPEG q85.

| Setup | Mask time | Top-1 | Top-3 | Empty tray |
|---|---|---|---|---|
| U2Net, 224 squares (app today) | ~219 ms | 75.0% | 92.2% | matched at ~0.89 |
| No mask, whole frame | 0 | 76.6% | 100% | matched at ~0.90 |
| No mask, centre square | ~1 ms | 68.8% | 95.3% | matched at ~0.91 |
| Clean plate, grey, all regions | ~37 ms | 96.9% | 100% | **detected (no subject)** |
| Clean plate, zoom, all regions | ~45 ms | 81.2% | 96.9% | detected |
| Clean plate, crop, all regions | ~56 ms | 75.0% | 92.2% | detected |
| **Clean plate, grey, biggest region only** | ~37 ms | **93.8%** | **100%** | detected |
| Clean plate, zoom, biggest region only | ~45 ms | 93.8% | 100% | detected |
| Clean plate, crop, biggest region only | ~56 ms | 93.8% | 98.4% | detected |

(Mask time includes the full-size mask upscale, which is unoptimized; the diff itself is a
few ms.)

- **Caution, leakage:** these photos weren't shot on a fixed rig. Clutter at the frame edges (a
  basket, furniture, a person) changes between shoots and shows up as extra "changed" regions.
  Photos of one product were shot together, so that clutter can identify the shoot rather than
  the product. "All regions" numbers are inflated by this; **"biggest region only" removes it**,
  and that's the fair comparison: about **94% vs 75% for U2Net**.
- With the clutter removed, grey, crop and zoom score the same. So on this set the gain comes
  from a **cleaner mask** (the clean-plate mask follows the item and nothing else), not from
  keeping real scale.
- Both empty-tray photos come out as "nothing changed", so the empty-tray false match
  disappears without any training.
- Remaining misses: red / green pepper vs tomato / apple (look-alikes), and one photo where a
  person in frame was bigger than the banana. On a kiosk, "biggest region" can't be the rule;
  hands and people need handling (ignore regions touching the frame edge, the `hand` shots in the
  photo shoot).
- Not tested yet: lighting changes between the plate and the photo (only one session had a
  plate), shadows from side lamps, clear bags. The photo shoot (`photo-shoot.md`) covers these,
  as long as it includes empty-tray shots in every lighting setup.

## Photo-shoot set v2, session A (2026-11-30)

`evalset-v2/A`: 146 photos from the Photo shoot page, 640×480, 14 products (fake fruit),
tags `normal` ×4, `edge` ×2, `flip`, `hand`, `multi` per product, plus 10 `empty` and 10 `mix`.
No `bag` shots. Session B (another day/light) isn't shot yet; the room light can't be changed,
so B will mostly test "another day".

The tool now reads this layout: the folder is the session, `product__tag` gives the tag, `mix`
photos are query-only and count as right if top-1 is either product. New mode **train on
`normal` → query every other tag**: the gallery is what staff would train with (4 clean shots
per product), the queries are the harder shots, and no near-duplicate is in the gallery.

### The rig sees more than the tray
The camera frame includes the floor, a basket, a red object that comes and goes, and the
person standing behind the scale, who also **reflects in the glossy tray**. The camera itself
doesn't move (0 px shift on all 146 photos). Without a crop, clean plate flags all of that:
every empty shot "found" a subject and "largest region" was often the person. So all numbers
below use `--roi 0.02,0.225,0.91,0.84` (tray only), for every method.

### Results with the tray crop
| Method | Mask time | Leave-one-out top-1 | Train `normal` → hard tags, top-1 / top-3 |
|---|---|---|---|
| U2Net (app today) | ~170 ms | 81.7% | 85.7% / 92.9% |
| Tray crop, no mask | 0 | 85.7% | 82.9% / 95.7% |
| Clean plate, grey (app variant) | ~8 ms | 88.9% | 82.9% / 91.4% |
| Clean plate, grey, largest region | ~8 ms | 85.7% | 87.1% / 95.7% |

(70 queries in the second column: one photo = 1.4 points, so a 3–4 point gap is noise.)

### What it shows
1. **On a clean rig, no method clearly wins on accuracy.** All four are within noise of each
   other. The big wins on `samplead` (94% vs 75%) came from that set's clutter, which U2Net
   and the whole frame suffered from and the clean plate removed. It is not evidence that
   masking hurts.
2. **Speed is the real difference:** clean plate or tray crop skip ~170 ms per photo at no
   measurable accuracy cost here.
3. **The crop to the tray matters more than the cutout method.** It should be a per-kiosk-model
   setting whatever method ships.
4. **Empty tray:** in plate mode the empty shots still produced a subject, from reflections and
   light drift on the glossy tray (the 10 empty shots were taken in 20 s at 10:02; products over
   the next 16 min, and the eval can't refresh the plate like the app does). But every method
   scores an empty tray **below every correct answer** in the train-`normal` mode (U2Net: empty
   ≤ 0.51 vs correct ≥ 0.52; tray: ≤ 0.77 vs ≥ 0.79; plate: ≤ 0.72 vs ≥ 0.71, one overlap). The
   margins are thin; the scale's weight is still the safer empty check.
5. **Weak spots:** `edge` (U2Net 10/28 in leave-one-out), `flip`, and the usual look-alikes:
   tomato / apple / red pepper / green pepper, pear / green apple / green pepper,
   potato → papaya/orange, grape 1 ↔ grape 2.

### Still open
- Session B (another day) is the real test of whether any method holds up over time.
- Clean plate with a fresh plate per lighting state (the app refreshes when the scale is empty);
  needs empty shots spread through the session.
- Reflections of people on the glossy tray: a real kiosk risk for clean plate.
- `bag` shots.

## Clean plate: Grey vs Zoom (2026-12-01)

**What went wrong on the kiosk.** Training Pear Hijau and Apel Hijau from the evidence log, the
product trained *most recently* kept winning, flipping back and forth with each new batch.
The app's clean-plate cutout was `Grey`:
- the whole tray crop (565×293) stretched to 224², so every item became ~1.9× taller than wide;
- the fruit ended up about ¼ of the image width;
- every changed patch was kept (glare, reflections, local light changes).

Those leftovers change minute by minute, so embeddings matched *when* a photo was taken more
than *what* was on the tray.

**Fix:** mask first, keep the largest region, cut it out tight and fit it (aspect kept) into
the square: `PlateOutput::Zoom` + largest, the same shape as a U2Net cutout.

**Time test** (76 evidence sample photos from 2026-12-01, tray crop, plate = per-pixel median of
the frames). Pear / Apel Hijau photos whose nearest neighbour is the right product:

| Cutout | All other photos | Excluding photos taken within 3 min |
|---|---|---|
| Tray crop, no cutout | 31/41 | 23/41 |
| Clean plate Grey (old app) | 32/41 | **23/41** |
| Clean plate Zoom (new app) | 33/41 | **31/41** |
| U2Net | 34/41 | 38/41 |

Grey collapses to near a coin flip once same-moment photos are removed; Zoom holds, close to
U2Net. On `evalset-v2` (one 16-minute session) all three are within noise (leave-one-out top-1
U2Net 81.7%, Grey 85.7%, Zoom 88.1%): a single-session set can't show this effect.

## Caveats

- Small set: 22 dummy SKUs, often 3–5 photos each. Good for comparing options, not for an
  absolute accuracy claim.
- Labels are dummy SKUs from file names (see `labels.csv`). Plural variants are merged and
  numbered variants are kept separate; check those choices against the real product list.
- `pare` is bitter gourd, not a typo for pear.
