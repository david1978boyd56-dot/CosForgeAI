# torso-measure-poc

Measure a person's **chest and waist width and depth** from a single front-facing photo plus their
height — and check whether those measurements beat the assumption they are meant to replace.

**This is a validation prototype, not production code.** It exists to answer one question and then
be cannibalised for the parts that worked. It is ~3,400 lines, deliberately small.

> **Handing this off?** Start here, then read [`docs/FINDINGS.md`](docs/FINDINGS.md).
> If you are an AI assistant picking this up, read [`AGENTS.md`](AGENTS.md) first.

---

## The problem this addresses

A cosplay-armor web app scales STL files to fit a real person. It currently derives their chest and
waist from one manually-entered number plus two assumed ratios:

```
chest width = 0.85 × shoulder width
waist width = hip width
```

Nobody has ever checked those ratios against a real body. Armor that does not fit is the product's
whole failure mode, so the assumption is load-bearing and unvalidated.

**The question:** can MediaPipe find the right torso scan heights, SAM 3D Body's mesh supply the full
cross-section (including the back half the camera never saw), and Depth Pro's depth map ground-truth
the visible front surface — combining into one measured width and depth at chest and waist height
that can be diffed against a tape measure?

Deliberately out of scope: STL scaling, 3D viewer, auth, payments, any UI.

---

## How it works

Four stages. Each writes one JSON artifact to `out/<subject>/`, is independently re-runnable, and is
skipped if its artifact already exists (`--force` to redo).

```
                photo ─┬─────────────────────────────────────────────┐
                       │                                             │
  Stage 1  Python  ────┴──►  MediaPipe PoseLandmarker                │
                            landmarks + segmentation mask            │
                            + chest/waist search bands               │
                                     │                               │
  Stage 2  Node/TS  ◄────────────────┼───────────────────────────────┘
                            fal.ai  fal-ai/sam-3/3d-body   [~$0.02]
                            → GLB body mesh + MHR metadata
                                     │
  Stage 3  Python   ◄────────────────┤
                            Apple Depth Pro on MPS
                            → metric depth map + sampled rows
                                     │
  Stage 4  Node/TS  ◄────────────────┘   + user-entered height
                            scale mesh → slice at scan heights
                            → width, depth, circumference
                            → cross-check vs Depth Pro
                            → compare vs the 0.85 assumption
```

**Why the language split.** Node/TypeScript owns orchestration and all geometry, matching the
production stack this would port into. Python is confined to the two model sidecars. Pose detection
is Python *because it has to be* — `@mediapipe/tasks-vision` cannot run in Node (it requires a real
WebGL2 context; see [FINDINGS §3](docs/FINDINGS.md#3--mediapipe)). In the production web app that is
a non-issue: the browser is that library's native home.

### Where metric scale comes from

| Source | Trust | Role |
|---|---|---|
| **User-entered height** | ground truth | **the only source of scale for reported numbers** |
| SAM 3D Body native | low-mid | cross-check. fal exposes no camera-intrinsics input, so its scale rides on an uncontrollable internal FOV estimator |
| Depth Pro native | mid | independent cross-check |
| MediaPipe `worldLandmarks` | **zero — banned** | Google and the TF.js port of the *same model* document their units contradictorily |

Height scaling is isotropic: a **units fix, not an accuracy fix**. It cannot correct a torso whose
proportions are wrong, and stature agreement *after* scaling is tautological — never report it as
validation.

---

## Status

| | State |
|---|---|
| Stage 1 · pose | **verified working** — mediapipe 1.0.0, 15.6 ms |
| Stage 2 · sam3d | **written, never executed** — blocked on a `FAL_KEY` |
| Stage 3 · depth | **verified working** — torch 2.13.0 on MPS, 3.10 s inference |
| Stage 4 · measure | **written, never executed** — needs a mesh from stage 2 |
| `src/geometry/` | **verified** against analytic shapes (`npm run selftest`) |
| End-to-end run | **never completed** |
| Validation against a tape measure | **not started** |

Measured on an M5 Max (36 GB, macOS 26.6):

```
Depth Pro   model load 7.29 s   inference 3.10 s   fp32, MPS, 3024×2268
            model load 5.66 s   inference 5.08 s   fp16 — works, but slower
MediaPipe   inference 15.6 ms   CPU, 900×1600
```

The only previously published Apple-Silicon figure for Depth Pro was ~10 s on an M2.

**Nothing has ever produced a real measurement.** The geometry is tested against known-answer shapes
and the two model sidecars run, but the chain has never been closed because stage 2 needs a paid API
key that was never added.

---

## What needs to be done

In order. Steps 1–3 are maybe an hour; step 4 onwards is the actual research.

**1 · Add a fal.ai key.** Get one at <https://fal.ai/dashboard/keys>, then `echo 'FAL_KEY=…' > .env`.
This is the only credential the project uses. `.env` is gitignored.

**2 · Run stage 2 once and then `npm run probe`.** ~$0.02. **Do not skip the probe.** fal documents
its output only as *"3D body mesh in GLB format"* — the axis convention, centering, units, and
whether `keypoints_3d` share the mesh frame are all undocumented. The probe reads them off a real
response. Paste its output into [Probe results](#probe-results) below.

**3 · Act on what the probe says.** Stage 4 already handles both branches (it verifies keypoints fall
inside the mesh bounding box and falls back to AABB-derived axes if not), but the probe tells you
which branch you are on and whether the fallback warning is expected or a bug. If the probe reports
units that are not metres, `FM-01` will halt stage 4 — that is correct behaviour, and the fix is a
unit conversion in `loadGlbMesh`.

**4 · Get a real photo and real tape measurements.** Follow
[`docs/TAPE_PROTOCOL.md`](docs/TAPE_PROTOCOL.md) exactly — particularly arms abducted 20–30°, since
arms against the torso inflate chest width by ~10 cm. Then `npm run diff -- --subject <name>`.

**5 · Repeat for at least 3 subjects of visibly different build.** With n=1 you cannot separate "the
method works" from "0.85 happens to be wrong for this person in the direction the mesh happens to
err". One subject caps the verdict at *case-study positive* by construction.

**6 · Answer the question.** Three fields decide it:

- `legacy_ratio_comparison` — did measuring beat assuming? That is the whole point.
- `perspective_correction_factor` — if ≈ 1.0, Depth Pro's height-calibrated width has collapsed to a
  plain 2-D silhouette width, meaning depth estimation contributed nothing *for width*. That is a
  real finding and would simplify the production build considerably.
- `back_half_validated` — permanently `false`, see below.

### Known gaps, honestly

- **No default test photo ships.** No full-body standing photo was found on Wikimedia Commons with a
  licence *and* subject appropriate to default a body-measurement tool to.
  `scripts/fetch_sample_photo.sh <commons-url>` fetches any and records attribution;
  `scripts/make_synthetic_figure.py` generates a privacy-clean fixture that is fine for plumbing
  tests and **meaningless for measurement** (its proportions are invented).
- **The back half of every cross-section is never measured.** It comes from the MHR shape prior
  conditioned on a front view. Width is quadruple-checkable (mesh · Depth Pro · 2-D silhouette ·
  tape); front half-depth is double-checkable; **circumference is not validatable from one front
  photo at all**. If circumference is what the armor scaling actually needs, this design cannot
  establish it — you would need a second view. Discovering that is itself a legitimate outcome.
- **`focal_length` units in fal's metadata** (pixels vs NDC) and **whether `$0.02 per unit` means per
  request or per person** are both unresolved. Neither is guessed at in code.
- **No published Depth Pro accuracy figure exists for a human subject at centimetre level** — every
  benchmark in the paper is scene-level.

---

## Quick start

macOS on Apple Silicon. See [Running on other platforms](#running-on-other-platforms) otherwise.

```bash
brew install node python@3.12      # if you don't have them
git clone <this repo> && cd torso-measure-poc
./scripts/setup.sh                 # ~10 min, downloads ~2.7 GB. Idempotent.
```

`python@3.12` specifically: Depth Pro pins `numpy<2`, and numpy 1.26.4 publishes no cp313
macOS-arm64 wheel. 3.13+ will fail to resolve.

Then, costing nothing:

```bash
npm run selftest                                                        # geometry
npm run stage3 -- --smoke --image vendor/ml-depth-pro/data/example.jpg  # Depth Pro on MPS
```

With a photo, and a `FAL_KEY` in `.env`:

```bash
npm run stage1   -- --image data/photos/you.jpg --subject me
npm run validate -- --subject me     # go/no-go BEFORE spending money
npm run stage2   -- --subject me     # ~$0.02
npm run probe    -- --subject me     # ← read this
npm run stage3   -- --subject me
npm run stage4   -- --subject me --height-cm 183

# or all four at once
npm run all  -- --photo data/photos/you.jpg --subject me --height-cm 183
npm run diff -- --subject me
```

The `--` before flags is required — that is how `npm run` forwards arguments.

### In VS Code

Open the folder and accept the recommended extensions. Then **Cmd+Shift+P → "Tasks: Run Task"** —
every stage is there with prompts for subject, height and photo path, and the ones that cost money
are labelled. `F5` gives debug configurations for both the TypeScript and Python halves, each pinned
to the correct interpreter.

Two things worth knowing:

- **There is no build step.** Node ≥22.6 strips TypeScript types natively, so `.ts` files run and
  debug directly. `tsc` is typecheck-only (`npm run typecheck`). This is why relative imports carry
  explicit `.ts` extensions — a runtime requirement, not a style choice.
- **Two Python venvs exist on purpose** (MediaPipe wants numpy 2.x, Depth Pro pins `numpy<2`).
  VS Code can only select one; it defaults to `.venv-depth`. Switch to `.venv-pose` when editing
  `python/pose_landmarks.py`. Running is unaffected — the npm scripts and tasks name the interpreter
  explicitly.

### Environment variables

Exactly one, read from the gitignored `.env`:

| Variable | Used by | Source |
|---|---|---|
| `FAL_KEY` | stage 2 | <https://fal.ai/dashboard/keys> |

`@fal-ai/client` reads it from the environment itself — the key is never passed by hand, which also
avoids depending on fal's undocumented `Authorization` header prefix.

### Running on other platforms

Stage 3 needs PyTorch's MPS backend, which is Apple-Silicon only. On Windows/Linux with an NVIDIA
GPU, change `pick_device()` in `python/depth_pro_run.py` to prefer CUDA — the rest is portable.
Without a GPU, stage 3 will run on CPU but slowly. Stages 1, 2 and 4 are platform-independent, and
stage 4 degrades to `source: "mesh-only"` if stage 3 is absent.

---

## Output

`out/<subject>/04_measurements.json`. Full documented interfaces in `src/types.ts`; abridged:

```jsonc
{
  "source": "mesh+depth",
  "inputs": { "user_height_cm": 183.0, "missing_stages": [] },
  "mesh_frame": { "raw_mesh_height_m": 1.74, "scale_applied": 1.0517 },
  "scan_heights": {
    "chest": { "band_t": [0.10, 0.35], "rule": "local MAX of convex-hull perimeter",
               "chosen_t": 0.19, "at_band_edge": false }
  },
  "measurements": {
    "chest": {
      "mesh":      { "width_cm": 34.2, "depth_cm": 23.1,
                     "front_half_depth_cm": 12.9, "back_half_depth_cm": 10.2,
                     "circumference_hull_cm": 94.8,
                     "circumference_raw_contour_cm": 92.1,
                     "circumference_ellipse_ramanujan2_cm": 91.4 },
      "depth_pro": { "width_cm": 33.6, "width_focal_invariant": true, "front_relief_cm": 11.8 },
      "silhouette_2d_scaled_by_height_cm": 33.9,
      "agreement":  { "width_delta_cm": -0.6, "width_delta_pct": -1.8 }
    },
    "waist": { }
  },
  "back_half_validated": false,
  "perspective_correction_factor": 1.02,
  "legacy_ratio_comparison": { "chest_width_assumed_cm": 35.7,
                               "chest_width_measured_cm": 34.2,
                               "chest_width_error_cm": -1.5 },
  "ground_truth_tape": { "chest_width_cm": null },
  "warnings": [], "flags": []
}
```

Three circumference conventions are emitted side by side because the literature does not agree on
one: convex-hull perimeter (the accepted tape-measure proxy — a tape bridges concavities rather than
dipping into them), raw contour perimeter, and a Ramanujan-II ellipse fit from width and depth.

---

## Design decisions worth not undoing

Each of these prevents a *silently wrong* number — the failure mode that matters here, because a
plausible measurement that is wrong is worse than a crash.

**Every failure mode has a code, an assertion, and a flag.** Fatal ones halt; major ones flag and
continue. Full table below.

**The focal-length asymmetry.** Depth Pro computes `D_m = f_px/(w·C)` with `C` predicted
independently of the focal head, so unprojecting with that same `f_px`:

```
X = Z·(u − cx)/f_px = (u − cx)/(w·C)     ← f_px CANCELS EXACTLY
Z                    = f_px/(w·C)         ← f_px SCALES LINEARLY
```

Lateral width is therefore **immune** to focal-length error — which matters, because focal error is
Depth Pro's dominant failure mode (only 64.6–84.2 % of images land within 25 %). Depth carries it in
full. Hence Depth Pro cross-checks *width* strongly and *depth* only indicatively.

**Scan heights come from a bounded band search, not a magic ratio** — maximum hull perimeter in the
chest band, minimum in the waist band, 5 mm steps. This is the published constrained-local-search
technique. A global shoulder-to-hip sweep is unvalidated and fails on bodies with no waist
indentation; if the extremum lands on a band edge the measurement is reported **unresolved** rather
than as a number.

**Slicing follows the anatomical torso axis, never world-horizontal.** The mesh is posed; a
world-horizontal plane through a leaning torso inflates width by `1/cos θ`.

**Arms are excluded on both sides.** A chest-height plane cuts the torso *and both arms* — measuring
the union roughly doubles the width. The mesh side clusters connected components and picks the one
nearest the midline; the depth-map side applies the same rule to silhouette runs.

### Failure modes

| Code | Failure | Why it is *silent* |
|---|---|---|
| **FM-01** fatal | GLB not in metres | Height-scaling forces stature to match anyway, so output looks perfect while every ratio is wrong |
| **FM-02** fatal | keypoints and mesh in different frames | Plane origin lands off-mesh → grazing sliver → small, plausible width |
| **FM-03** fatal | slice returned nothing | — |
| **FM-12** fatal | more than one person detected | You may silently measure a reflection or a bystander |
| **FM-14** fatal | keypoint spheres in the GLB | `include_3d_keypoints` defaults to **true**; the spheres get sliced and inflate the hull |
| **FM-19** fatal | different `f_px` for `infer()` vs unprojection | Breaks the focal cancellation; widths silently become focal-dependent |
| **FM-04** major | wrong slice component kept | An arm loop gives a small plausible number; merged loops nearly double the width |
| **FM-05** major | implausible width/depth ratio | An oblique or merged section still yields numbers |
| **FM-07** major | sweep extremum on a band edge | The search never turned around, so the height is arbitrary |
| **FM-10** major | native stature disagrees with entered height | Rescaling hides it downstream |
| **FM-15** major | arms adducted against the torso | Inflates chest width by ~10 cm. Guarded on both mesh and depth sides |
| **FM-16** major | degenerate anterior axis | Front/back flip — the "front" sagitta measures the back |
| **FM-17** major | depth-map edge bleeding | Edge `Z` lands halfway to the background; width uses the median `Z` over the central 50 % instead |
| **FM-20** major | photo not full-body | Both stature proxies become meaningless |
| **FM-06 / FM-21** | `worldLandmarks` used; world-horizontal slicing | Structurally prevented |

These are live, not decorative: `FM-10` fires on the synthetic fixture because Depth Pro infers a
72 cm stature from a flat drawing.

---

## Probe results

> _Paste the output of `npm run probe -- --subject <name>` here once stage 2 has run. It resolves
> fal's undocumented GLB frame and is the highest-value missing piece of documentation in this repo._

---

## Porting to production

- **`src/geometry/` is the part worth keeping** — slicing, component-picking, hull perimeter, the
  measurement frame. Dependency-light (only `@gltf-transform/core`) and covered by `npm run selftest`.
- **Pose detection moves back into the browser.** It is Python here only because `tasks-vision`
  cannot run in Node. `src/types.ts` documents the landmark contract the browser code must produce.
- **Depth Pro needs a hosted endpoint or a CoreML export** — a 1.9 GB checkpoint per request is not
  viable server-side. The only Replicate option is an unmaintained community model; see
  [FINDINGS §2](docs/FINDINGS.md#2--apple-depth-pro).
- **Re-check the hand-written fal types.** `@fal-ai/client@1.10.1`'s shipped types are stale
  (missing `include_mhr_params`, `keypoint_names`, 10 person fields); `src/types.ts` widens them.
- **Cache the mesh.** It depends only on the photo, not the entered height, so re-measuring at a
  corrected height is free.
- **Prototype scaffolding, not architecture:** the `vendor/` clone, the artifact-per-stage `out/`
  layout, the two-venv split, skip-if-exists.

Licensing to resolve before shipping: SAM 3D Body's checkpoints are under Meta's bespoke **SAM
License** (not Apache/MIT) and gated on HuggingFace. fal lists the endpoint as `commercial`. Read
both that and fal's ToS — this prototype has not.

---

## Repo map

```
AGENTS.md                  ← read first if you are an AI assistant
docs/FINDINGS.md           ← verified facts about the 3 external dependencies; do not re-derive
docs/TAPE_PROTOCOL.md      ← how to collect ground truth and what "success" means
src/types.ts               ← every artifact shape, commented with the why
src/geometry/              ← slicing / hull / frame — the reusable part
src/probe_glb.ts           ← blocking diagnostic; run before trusting stage 4
src/selftest_geometry.ts   ← geometry vs analytic shapes; no network, no cost
python/                    ← the two model sidecars
scripts/setup.sh           ← idempotent bootstrap
.vscode/                   ← tasks, launch configs, recommended extensions
```
