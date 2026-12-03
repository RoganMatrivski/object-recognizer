# Photo shoot checklist (evaluation set v2)

Goal: enough photos to decide **cutout (U2Net mask) vs no mask** with confidence. Fake fruit is
fine: we're comparing methods on the same photos, not claiming real-world accuracy.

Context: the product is a **self-service kiosk with a fixed camera angle and position**, in
several kiosk **models** (one unit of each available), under room or mall lighting. Customers
place the items, so bags, hands and odd placements matter.

Training is expected to be **per kiosk model**; even the competing product can't share training
across models, because some models have very different camera angles. So the main question is:

| Question | Sessions compared |
|---|---|
| **Main:** does no-mask hold up **on one kiosk over time** (days, light, bags, hands, look-alikes)? | A vs B (same kiosk model) |
| Optional: can training be shared across kiosk models? Would be an edge over the competitor, but unlikely with very different angles | A + B vs C (another kiosk model) |

## Before you start

- [ ] **Use the real scale and the app's own camera, in its normal position.** No phone photos:
  the pictures must look like what the app sees.
- [ ] Capture with the kiosk app's **Debug → Photo shoot** page. It uses the same camera path as
  recognition, names the files for you, and shows per-tag counters. Don't crop, edit or resize
  afterwards.
- [ ] **Write the product list first**: `products.txt` in the output folder, one name per line,
  lowercase, no plurals. The Photo shoot page creates it with example names on first use; edit
  it on a PC (or via Settings → Open products.txt), then tap "Reload list". The page shows one
  button per product, so the names stay identical across sessions.
- [ ] Include **every look-alike you have**, together: apple / tomato / red pepper,
  green apple / pear / green pepper, orange / (any other round orange item), papaya / mango, etc.
  Look-alikes are where the methods differ.
- [ ] Aim for **20+ products**. Packaged items (cola, coffee box) are welcome too.

## Sessions

| Session | Kiosk | When / light | What to shoot |
|---|---|---|---|
| **A** | Kiosk model X (the main one) | Day 1, normal room light | The full per-product set below + extras |
| **B** | **Same** kiosk model X | **Another day** (or morning vs late afternoon), **different light** | The full per-product set below + extras |
| **C** (optional) | **Another** kiosk model Y | Any day | Smaller: 4 `normal` + 1 `bag` per product, 5 `empty` |

Light variation (mall-like: bright ceiling LEDs, some spotlights, some daylight). Mix these
within and across A and B:

- [ ] Room lights on / off.
- [ ] A desk lamp from the side (spotlight plus hard shadow) for some shots.
- [ ] Window or blinds open / closed, if there is one.
- [ ] Leave the kiosk camera as it is mounted.

Session C is optional. Skip it unless cross-model sharing is worth checking as a possible edge
over the competitor.

## Per product, sessions A and B: 10 photos

| # | Condition tag | How |
|---|---|---|
| 4 | `normal` | One item, roughly centred. **Turn or move it a bit between shots.** |
| 2 | `edge` | One item near an edge or corner of the tray (still fully visible) |
| 1 | `multi` | 2–3 pieces of the same product (skip if you have only one) |
| 1 | `bag` | In a clear plastic produce bag |
| 1 | `hand` | A hand in the frame, as if placing or adjusting it |
| 1 | `flip` | Unusual side up (upside down, lying on its side) |

## Extra sets, sessions A and B

| Count | Tag | How |
|---|---|---|
| 10+ | `empty` | Empty tray; vary the light, include a couple with a hand or a shadow over the tray. **Plus 2 empty shots every time you change the lighting**, before shooting products in it (the clean-plate test needs an empty reference for each lighting setup) |
| 10 | `mix` | **Two different products** together, for example apple + banana. Name both (see naming) |

## Optional, at the end of session B: camera bump test

The camera is fixed, so this only matters if a mount can shift during cleaning or maintenance.
Skip it if the mount is rigid.

- [ ] Nudge the camera slightly (a few millimetres, or a small tilt).
- [ ] Take `normal` photos of **5 products**, 2 each, tagged `bump`.
- [ ] Put the camera back.

## File naming and folders

```
evalset-v2/
  A/
    apple__normal (1).jpg
    apple__edge (1).jpg
    green apple__bag (1).jpg
    empty__empty (1).jpg
    mix__apple+banana (1).jpg
  B/
    ...
    apple__bump (1).jpg
  C/
    apple__normal (1).jpg
    apple__bag (1).jpg
    empty__empty (1).jpg
  kiosks.txt          which kiosk model each session folder was shot on
```

- Folder = session (`A`, `B`, `C`, …).
- File = `<product>__<tag> (<n>).jpg`: **two underscores** between the product and the tag.
- Mix photos: `mix__<product>+<product> (n).jpg`.
- Windows' "rename several files" naming (`name (1).jpg`, `name (2).jpg`, …) is fine.
- **Scale reading:** the Photo shoot page reads the scale (COM2, like the Scale page) and adds the
  weight in grams: `apple__normal (1) 182g.jpg`. Capture waits up to 3 s for the weight to
  settle; if it doesn't, the name gets a `~` (`182g~`). No scale connected: no weight in the name.
  Used to test weight-per-area against look-alikes (see `evaluation.md`), so **put items down
  gently and let go before tapping Capture**. Hand shots will weigh oddly; that's fine.

## Do / don't

- **Do** keep blurry or awkward shots unless they're completely unusable. Real use is messy too.
- **Do** keep the product names identical in A and B.
- **Don't** change the camera's zoom, focus or exposure settings between sessions (unless that's
  how the kiosks will really differ).
- **Do** note which kiosk unit each session was shot on, if there's more than one.
- **Don't** copy the same photo twice under different names.

## Size and time

About 20 products × 10 photos × 2 sessions + 40 extras ≈ **440 photos** for A and B (roughly an
hour each), plus, if you do it, about 20 × 5 + 5 ≈ **105 photos** for session C (about 20 minutes).

When done, put the `evalset-v2` folder somewhere Claude can read it (for example `Downloads\samples\`).

## Lessons from session A (2026-11-30)
- **Spread the empty shots through the session** (2 every ~15 minutes, and whenever someone
  moves around the kiosk), not all at once: the glossy tray reflects whoever stands nearby.
- **Stand clear of the camera's view** while shooting where possible.
- **Take the `bag` shots**: session A has none.

