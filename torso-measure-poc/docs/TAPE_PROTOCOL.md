# Tape-measure validation protocol

The prototype's output is only as meaningful as what you compare it against. A human self-measuring
a waist with a tape has **±10 cm limits of agreement** against a technician — so sloppy ground truth
can easily be worse than the thing being tested. This procedure exists to make the comparison
honest.

Budget ~30 minutes per subject.

---

## Kit

- Flexible (cloth or fibreglass) tape measure in cm — not a steel builder's tape
- Two rigid flat boards or hardback books, for width and depth (a tape cannot measure breadth)
- Coloured masking tape
- A wall, a helper, and a camera on a tripod

## Subject preparation

Tight base layer, barefoot, hair up, pockets empty. Loose clothing alone is worth several cm.

---

## 1 · Height

Barefoot, heels/buttocks/upper back against the wall, looking straight ahead. Helper places a rigid
board flat on the crown, marks the wall, then measures floor → mark.

**Three repeats.** This number propagates 1:1 into every reported measurement — a 1 cm error here is
a 1 cm error everywhere downstream.

## 2 · Mark the levels

The helper wraps coloured tape all the way around the body, parallel to the floor, at:

- **chest** — the level you want the armor to fit
- **waist** — the level you want the armor to fit

**Record which waist convention you used** and never mix conventions between subjects:

- *natural indentation* — the narrowest point between ribs and iliac crest, or
- *omphalion* — navel height

This matters more than it sounds. ISO 8559-1 defines girths but the prototype's search rule is
"minimum hull perimeter in the band", which corresponds to the natural indentation. On bodies with
no indentation the search will hit a band edge and report the measurement as **unresolved** — that
is the intended behaviour, not a bug.

Note also: ISO 8559-1 has **no** "waist breadth" or "waist depth" item. It defines chest depth, bust
depth and hip breadth, but not waist width/depth. The width and depth numbers here are ANSUR-style
breadths, not ISO quantities — do not describe them as ISO-compliant.

## 3 · Circumference

Tape snug but not compressing, level all the way round, read at the **end of a normal exhale**.
Three repeats, re-seating the tape each time.

## 4 · Width (breadth)

Hold the two boards vertically, flat against the left and right sides at the marked level, in light
contact. Measure the gap between them. Three repeats.

## 5 · Depth

Same technique, boards front and back at the marked level. Three repeats.

## 6 · Photograph immediately, tape marks still on

| Requirement | Why |
|---|---|
| Camera **level**, at subject chest height | A tilted camera shears the whole reconstruction |
| 2.5–3.5 m away | Closer exaggerates perspective; further loses body pixels |
| Plain wall **≥ 1 m behind** the subject | FM-09: the depth map needs body/background separation |
| Whole body including feet, **≥ 10 % margin** top and bottom | FM-20: both stature proxies depend on it |
| **Arms abducted 20–30°** | FM-15: arms touching the torso merge into both the mesh silhouette and the depth row, inflating chest width by ~10 cm |
| Feet hip-width, weight even, relaxed | The mesh is posed; an asymmetric stance skews the torso axis |
| End of normal exhale | Match the tape measurements |
| Portrait orientation | More body pixels |

**Take two photos, one at ~2.5 m and one at ~3.5 m.** This is free, and gives you both a
repeatability check and a perspective-sensitivity probe.

## 7 · Record

Write `ground_truth/<subject>.json`:

```json
{
  "chest_width_cm": null,
  "chest_depth_cm": null,
  "chest_circumference_cm": null,
  "waist_width_cm": null,
  "waist_depth_cm": null,
  "waist_circumference_cm": null,
  "waist_convention": "natural-indentation",
  "height_repeats_cm": [183.1, 183.0, 183.2],
  "notes": "base layer, end of exhale, 2.7 m"
}
```

Then:

```bash
npm run diff -- --subject <subject>
```

---

## Thresholds

**Gate A — your own noise.** If any three-repeat spread has SD > 1.5 cm, remeasure. Published manual
intraobserver variation on waist is ~3.1 cm; you must beat your own noise before any comparison
means anything.

**Gate B — pipeline repeatability.** The spread between your two photos must be *smaller* than the
measured-vs-tape delta. Otherwise apparent agreement is luck.

**Primary decision.** Per quantity: `|measured − tape| < |assumed − tape|`, where *assumed* is the
0.85×shoulder / hip-width baseline. The production app is choosing between two estimators — beating
the baseline is the decision. Absolute accuracy is secondary.

**Secondary.** `|measured − tape| ≤ max(3.0 cm, 4 %)`.

Calibration for that bar, from independent validation studies rather than vendor claims:

| Reference | Waist error vs tape |
|---|---|
| Consumer scanning app (MeThreeSixty) | 4.8 ± 3.8 cm MAE |
| Smartphone 3D app (2024) | 3.4 ± 2.6 cm MAE |
| Research SOTA (BodyM benchmark) | ~1.0–1.5 cm |
| Human self-measurement vs technician | ±10 cm limits of agreement |

A 1 cm target is not achievable by this approach and not required for armor, which is worn with ease.

**Sample size.** `APPROACH_VALIDATED` requires **n ≥ 3 subjects of visibly different build**, two
photos each. With n=1 you cannot separate "the method works" from "0.85 happens to be wrong for this
person in the direction the mesh happens to err" — one subject caps the verdict at
`CASE_STUDY_POSITIVE` by construction.

---

## Interpreting the result

Three fields decide what you learned:

- **`legacy_ratio_comparison`** — did measuring beat assuming? That is the whole question.
- **`perspective_correction_factor`** — if ≈ 1.0, Depth Pro's height-calibrated width has collapsed
  to a plain 2-D silhouette width, i.e. depth estimation contributed nothing *for width*. Compare
  `silhouette_2d_scaled_by_height_cm` against `depth_pro.width_cm` to see it directly. A genuine
  finding, and it would simplify the production build considerably.
- **`back_half_validated: false`** — permanent. Circumference depends on a back half that nothing
  here measures. If circumference is what the armor scaling actually needs, this design cannot
  validate it from a single front photo, and that is the answer to take back: you would need a
  second (side or rear) photo, or acceptance that the shape prior carries it.
