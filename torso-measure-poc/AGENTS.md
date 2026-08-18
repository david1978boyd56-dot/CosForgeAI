# Instructions for an AI assistant working on this repo

You are picking this up cold. Read this file and `docs/FINDINGS.md` before writing any code. The
short version: **this project's whole purpose is to produce numbers that can be trusted, so a
plausible-looking wrong number is worse than a crash.** Most of the unusual choices here follow from
that.

---

## What this is

A throwaway validation prototype. One front-facing photo + a user-entered height → measured chest
and waist width and depth. It exists to test whether measuring beats the assumption a production app
currently uses (`chest width = 0.85 × shoulder width`, `waist width = hip width`).

It is **not** production code and should not be polished into it. See README "Porting to production"
for what transfers.

## Read in this order

1. `README.md` — aim, status, how to run
2. `docs/FINDINGS.md` — verified facts about the three external dependencies. **Several contradict
   the obvious assumption.** Do not re-derive these; do not contradict them without primary-source
   evidence.
3. `src/types.ts` — every artifact shape, heavily commented with the *why*
4. `docs/TAPE_PROTOCOL.md` — how ground truth is collected and what "success" means

---

## Hard invariants — do not break these

**1. Never guess an API schema.** The single strongest constraint the original author worked under.
If a request/response shape is not in real documentation, mark it UNVERIFIED, surface it to the user,
and write code that resolves it empirically. `src/probe_glb.ts` exists precisely because fal's GLB
frame is undocumented. A confident wrong contract is the worst possible output.

**2. User-entered height is the only source of metric scale.** SAM 3D Body's native scale and Depth
Pro's native scale are reported alongside as cross-checks and **never averaged in**. Height scaling
is isotropic — a units fix, not an accuracy fix. Never present post-scaling stature agreement as
validation; it is tautological.

**3. MediaPipe `worldLandmarks` must never enter the metric path** (FM-06). Google and the TF.js port
of the same model document their units contradictorily. They are recorded under the deliberately ugly
key `world_landmarks_meters_UNUSED`. Leave it that way.

**4. Always unproject Depth Pro with the exact `f_px` that `infer()` returned** (FM-19). Depth Pro's
`D_m = f_px/(w·C)` means `f_px` cancels exactly in lateral width but scales depth linearly.
Substituting an EXIF value post-hoc silently breaks that cancellation. This asymmetry is why Depth
Pro is a strong cross-check on *width* and only indicative on *depth*.

**5. `include_3d_keypoints: false` on every fal call** (FM-14). It defaults to **true** and injects
marker spheres into the GLB that get sliced into every cross-section.

**6. Slice along the anatomical torso axis, never world-horizontal** (FM-21). The mesh is posed.

**7. `back_half_validated` stays `false`.** Nothing in this pipeline measures the posterior half of
any cross-section — it comes from the MHR shape prior conditioned on a front view. Do not "fix" this
field. If someone wants validated circumference, that needs a second view, and saying so is a
legitimate result.

---

## The failure-mode discipline

Every way this pipeline can be *silently* wrong has a code (`FM-01` … `FM-22`), an assertion, and a
row in the README table. **Fatal** ones halt; **major** ones flag and continue.

When you add a feature, ask: *can this produce a plausible number that is wrong?* If yes, add an
assertion and a flag code rather than trusting it. Existing examples worth imitating:

- `FM-01` — if the GLB is not in metres, height-scaling forces stature to match anyway, so output
  looks perfect while every ratio is wrong. Assert raw stature ∈ [1.2, 2.2] m **before** scaling.
- `FM-04` — a chest-height plane cuts the torso *and both arms*. Measuring the union roughly doubles
  the width. Solved by connected-component clustering plus `pickTorso()`, and mirrored on the depth
  map by the torso-run rule.
- `FM-07` — if the band search's extremum lands on a band edge, the search never turned around, so
  the height is arbitrary. Report **unresolved**, not a number.
- `FM-17` — monocular depth smears at silhouette edges, so edge `Z` lands halfway to the background.
  Never use it; take the median `Z` over the central 50 % of the row.

Flags live in artifacts (`flags[]`) so a human diffing against a tape measure can tell *which stage*
was wrong.

---

## Layout

```
python/pose_landmarks.py   stage 1 — MediaPipe (Python because tasks-vision needs WebGL2; see FINDINGS §3)
src/stage02_sam3d.ts       stage 2 — fal.ai fal-ai/sam-3/3d-body
python/depth_pro_run.py    stage 3 — Depth Pro on MPS
src/stage04_measure.ts     stage 4 — slice, fuse, compare against the legacy ratios
src/geometry/              slicing / hull / frame — the part worth porting to production
src/probe_glb.ts           BLOCKING diagnostic; run before trusting stage 4
src/selftest_geometry.ts   geometry vs analytic shapes; no network, no cost
```

Each stage writes exactly one JSON artifact to `out/<subject>/` and is skipped if it exists
(`--force` to redo). Stages degrade rather than abort — only the mesh is strictly required.

## Verifying your changes

```bash
npm run selftest     # geometry vs known-answer shapes — run this after ANY geometry change
npx tsc --noEmit     # typecheck
npm run stage3 -- --smoke --image vendor/ml-depth-pro/data/example.jpg   # Depth Pro, no cost
```

There is no test framework and no CI. `selftest_geometry.ts` is the real safety net for
`src/geometry/` — it validates against an elliptical cylinder whose dimensions are known
analytically, including the torso+arms case. **Extend it rather than adding a framework.**

Stage 2 costs ~$0.02 per call. Do not loop over it. The mesh depends only on the photo, not the
entered height, so re-measuring at a corrected height is free.

## Things that will trip you up

- **TypeScript runs natively** via Node ≥22.6 type-stripping — no build step, no `tsx`. This means
  relative imports need explicit `.ts` extensions, and enums/namespaces/parameter-properties are
  unavailable. `tsc` is typecheck-only.
- **Two Python venvs on purpose.** MediaPipe wants numpy 2.x; Depth Pro pins `numpy<2`. One
  environment cannot satisfy both. `npm run stage1` and `npm run stage3` invoke the right one.
- **Python 3.12 is a hard ceiling** — numpy 1.26.4 has no cp313 macOS-arm64 wheel.
- **`npm run <script> -- --flag`** — the `--` is required to forward arguments.
- **`readArtifact()` returns null for `ok: false` artifacts**, not just missing ones. If you need to
  distinguish, read the file directly (see `src/diff.ts`).
- **`statureAlong(mesh, frame)` takes a mesh in its ORIGINAL coordinates.** After
  `toMeasurementFrame()` the up axis is local Y — use `localUpExtent()`. Getting this backwards
  silently measures the depth axis and returns a plausible wrong number. (This actually happened
  during development; the self-test caught it.)

## Reporting to the user

Be honest about what is verified versus assumed. This project's value is that its numbers can be
trusted, and that depends on the distinction being maintained in how results are described. If
something is blocked, say what is blocked and why rather than working around it silently.

The three fields that carry the real signal in `04_measurements.json`:

- `legacy_ratio_comparison` — did measuring beat assuming? The reason the project exists.
- `perspective_correction_factor` — if ≈ 1.0, height-calibrated Depth Pro width has degenerated into
  a plain 2-D silhouette width, meaning depth estimation bought nothing *for width*. A real finding
  that would simplify the production build.
- `back_half_validated` — permanently false; see invariant 7.
