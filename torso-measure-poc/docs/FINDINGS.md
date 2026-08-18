# Verified findings

Everything here was checked against primary sources (vendor OpenAPI documents, shipped library
source, upstream repos, papers) and then adversarially re-checked by a second pass that tried to
refute it. Three claims were refuted and corrected during that pass; those corrections are marked.

**This file exists so nobody has to re-derive any of it.** Several of these facts contradict the
obvious assumption, and getting one wrong produces a plausible-looking but silently wrong
measurement rather than an error.

Dated 2026-07-29. Version-sensitive claims are marked with the version they were checked against.

---

## 1 · fal.ai / SAM 3D Body

### CONFIRMED

**The endpoint is `fal-ai/sam-3/3d-body`.** Not `fal-ai/sam-3d-body` — that ID does not exist and
fal's OpenAPI service returns literal `null` for it. Triple-verified via the OpenAPI document, the
catalog API, and the npm endpoint map.

```
POST https://queue.fal.run/fal-ai/sam-3/3d-body
GET  https://queue.fal.run/fal-ai/sam-3/3d-body/requests/{request_id}
GET  https://queue.fal.run/fal-ai/sam-3/3d-body/requests/{request_id}/status
```

Schema from <https://fal.ai/api/openapi/queue/openapi.json?endpoint_id=fal-ai/sam-3/3d-body>:

| Input (exactly 5 fields) | Type | Default |
|---|---|---|
| `image_url` | string | **required** |
| `mask_url` | string \| null | null |
| `export_meshes` | bool | true |
| `include_3d_keypoints` | bool | **true** ← must be forced false, see below |
| `include_mhr_params` | bool | true |

| Output (exactly 4 fields) | Type |
|---|---|
| `model_glb` | File — combined GLB for all detected people |
| `visualization` | File |
| `metadata` | `{ num_people, people[], keypoint_names[] }` |
| `meshes` | File[] \| null — per-person **.PLY** |

**It is NOT SMPL-X.** Meta built SAM 3D Body on MHR (Momentum Human Rig). There are no `betas`,
`body_pose`, `global_orient` or `transl` fields anywhere. You get `shape_params` (45 identity
coefficients), `body_pose_params`, `global_rot`, `scale_params`, `expr_params`.

This matters enormously for reuse: **every published body-measurement toolchain assumes SMPL
topology.** SMPL-Anthropometry's landmark vertex indices (nipple 3042, belly button 3501, etc.) and
its face-segmentation-based arm filtering are all SMPL-specific and do **not** transfer to MHR's
~18,439 vertices / 36,874 triangles. That is why this project slices geometrically and picks the
torso component by connectivity instead of using vertex indices.

Converting MHR → SMPL-X requires Meta's separate optimisation-based tool at
`facebookresearch/MHR tools/mhr_smpl_conversion/`. The method is
`convert_sam3d_output_to_smpl(...)` — *no trailing `x`* (this was the one refuted claim in this
section; the `_smplx` spelling does not exist). Whether you get SMPL or SMPL-X depends on which
model instance you pass in. It needs the licensed SMPL-X model files and runs an iterative fit — not
cheap, not exact.

**No raw vertex arrays in the JSON.** You must download and parse the GLB or PLY.

**Model-side units are METRES, root-centered, OpenCV camera frame** (+X right, +Y **down**,
+Z forward). Evidence: `sam_3d_body/models/heads/mhr_head.py` contains
`curr_skinned_verts = curr_skinned_verts / 100` (MHR is natively centimetres), and `global_trans` is
zeroed so vertices are centered on the root joint — Meta's own `tools/vis_utils.py` adds
`pred_cam_t` to place a person in camera space.

**`@fal-ai/client@1.10.1`'s TypeScript types are stale.** They omit `include_mhr_params` on the
input and ~10 person fields plus `keypoint_names` on the output. `src/types.ts` hand-widens them.
Check whether this is still needed when you upgrade. Do **not** use `@fal-ai/serverless-client` —
npm-deprecated since 2024-10-10.

The client reads `FAL_KEY` from the environment itself and auto-uploads a `Blob` passed as
`image_url`, so you never hand-roll the HTTP request.

### The `include_3d_keypoints` trap

It **defaults to true**, and when true the model injects keypoint marker spheres into the GLB. Those
spheres get cut by every cross-section plane and silently inflate the convex hull perimeter. Force
it to `false`. Guarded as FM-14 (assert triangle count ≈ 36,874).

### UNVERIFIED — resolve with `npm run probe`

fal documents its output only as *"3D body mesh in GLB format"*. Four things remain unknown:

1. **Axis convention of the returned GLB.** The glTF spec mandates Y-up right-handed metres, so a
   conformant exporter *would* have flipped Meta's Y-down OpenCV frame — but no fal statement
   confirms they did.
2. **Origin / centering.** Whether fal already added `pred_cam_t`, or re-centered the scene.
3. **Whether `metadata.keypoints_3d` share the GLB frame.** fal's docs say "camera space"; upstream
   returns them root-relative. The wording is suspect.
4. **Units preserved?** Upstream divides by 100; whether fal's export keeps that is unconfirmed.

Also unresolved: **`focal_length` units** (pixels or NDC — upstream code is ambiguous), and whether
**`$0.02 per unit`** means per request or per detected person. fal's own pricing field says only
"per unit".

`src/probe_glb.ts` answers 1–3 from a single real response. Run it before trusting stage 4.

### Licensing

Meta's checkpoints are under the bespoke **SAM License** (not Apache/MIT) and are gated on
HuggingFace. fal lists the endpoint as `commercial`. Read both that and fal's ToS before shipping —
this prototype has not.

---

## 2 · Apple Depth Pro

### CONFIRMED

Repo <https://github.com/apple/ml-depth-pro>. Checkpoint
<https://ml-site.cdn-apple.com/models/depth-pro/depth_pro.pt>, **exactly 1,904,446,787 bytes**
(verified by download). The repo's `get_pretrained_models.sh` uses `wget`, which macOS does not
ship — use `curl`.

The package exports exactly two names: `create_model_and_transforms` and `load_rgb`.

```python
create_model_and_transforms(config=..., device=..., precision=...)  # accepts device= and precision=
prediction = model.infer(tensor, f_px=f_px)
prediction["depth"]          # metres, clamped to [1e-4, 1e4]
prediction["focallength_px"] # the ONLY other key
```

`DEFAULT_MONODEPTH_CONFIG_DICT.checkpoint_uri` is the **CWD-relative** string
`"./checkpoints/depth_pro.pt"`, so without overriding it the script only works when run from the
vendor directory. `python/depth_pro_run.py` uses `dataclasses.replace` to inject an absolute path.

**Python ceiling is 3.12**, because Depth Pro pins `numpy<2` and numpy 1.26.4 publishes no cp313
macOS-arm64 wheel. Confirmed empirically: the install resolved to numpy 1.26.4 on 3.12.

### MPS — measured on an M5 Max (36 GB, macOS 26.6)

```
fp32   model load 7.29 s   inference 3.10 s   (3024×2268)   ← default
fp16   model load 5.66 s   inference 5.08 s                  works, but slower
```

Depth values agree to 3 decimal places between precisions. The only prior published Apple-Silicon
datapoint was ~10 s on an M2.

**The "fp16 crashes on MPS" folklore is dead** (this was a refuted claim). The notorious
`RuntimeError: "compute_indices_weights_linear" not implemented for 'Half'` is a **CPU-fallback**
error requiring macOS < 13 *and* torch < 2.4 — the Half kernel landed in PyTorch 2.4.0, and the
fallback path that triggered it needs macOS < 13. Neither precondition is reachable on a modern Mac.
Use fp32 because it is **faster here and deterministic**, not out of fear.

### The focal-length asymmetry — the single most important fact

Depth Pro computes `D_m = f_px / (w·C)`, where `C` is the network's canonical inverse depth,
predicted **independently of** the focal head. Substituting into unprojection with that *same* `f_px`:

```
X = Z·(u − cx)/f_px = (u − cx)/(w·C)     ← f_px CANCELS EXACTLY
Z                    = f_px/(w·C)         ← f_px SCALES LINEARLY
```

So **lateral width is provably immune to focal-length error**, while **depth carries it in full**.
This matters because focal error is Depth Pro's dominant failure mode — its own Table 3 reports only
64.6–84.2 % of images within 25 % relative focal error. `cx`/`cy` likewise cancel in any extent
taken at a single `Z`, which retires the undocumented principal-point assumption *for widths*.

The first research pass concluded the opposite; the adversarial pass caught that the claim
contradicted itself mid-sentence and derived the cancellation from Depth Pro's own equation. **This
inverted a design decision** — Depth Pro became a strong cross-check on width and an
indicative-only one on depth.

**Implementation rule (FM-19, fatal):** always unproject with the exact `f_px` that `infer()`
returned. Substituting an EXIF value afterwards breaks the cancellation.

### UNVERIFIED

- **No published Depth Pro accuracy figure for a human subject at centimetre level.** Every
  benchmark in the paper is scene-level. The closest proxy is Sun-RGBD δ1 = 89 % (≈89 % of pixels
  within ±25 %, which at 3 m is ±0.75 m). Its other five benchmarks are δ1 < 61 %.
- The README warns the released checkpoint was **re-trained** and "does not match [the paper]
  exactly".

### Hosted fallback

The only Replicate option is `garg-aayush/ml-depth-pro` — an unofficial community model, last
pushed 2024-11-04, ~3k lifetime runs. Its output schema is a bare `{"type":"string","format":"uri"}`
and it is **not documented whether that URI is metric depth data or just a colourised
visualisation**. Treat as unmaintained; verify before depending on it. There is no Apple-official or
Replicate-official Depth Pro endpoint.

---

## 3 · MediaPipe

### CONFIRMED — `@mediapipe/tasks-vision` cannot run in plain Node.js

This is why pose detection is Python here. The blocker is **WebGL2**, not DOM types:
`PoseLandmarker` extends `VisionTaskRunner`, which pushes every input image through
`bindTextureToStream()` → `canvas.getContext('webgl2') || getContext('webgl')` → `gl.texImage2D(...)`.
There is no CPU pixel-upload path for vision tasks.

`delegate: 'CPU'` does **not** help — the graph still requires the wasm `kGpuService`, producing:

```
StartGraph failed: $Service "kGpuService", required by node
mediapipe_tasks_vision_pose_landmarker_poselandmarkergraph__... was not provided
```

Two Google maintainers confirmed publicly (`schmidt-sebastian`, 2024-03-22: *"Node is not a
supported runtime for these libraries (yet)"*; `tyrmullen`, 2025-10-21: *"GPU support is assumed for
MediaPipe JavaScript vision tasks… as is the case for PoseLandmarker"*). `@napi-rs/canvas` cannot
fix it — it only implements `getContext('2d')`.

**In a browser this is a non-issue.** The production app is a web app, so MediaPipe runs client-side
where it belongs. The three viable non-browser paths are: Python (chosen here), headless Chromium via
Playwright, or swapping to BlazePose via `@tensorflow-models/pose-detection` (which has its own
problems — tfjs has had no release since 2024-10, and the package has a mandatory `@mediapipe/pose`
peer dependency even on the `tfjs` runtime).

### CONFIRMED — landmarks

33 BlazePose landmarks. `11`/`12` = left/right shoulder, `23`/`24` = left/right hip. **There is no
chest, sternum, neck, waist, navel or spine landmark** — they must be synthesised.

MediaPipe's "shoulder" is a learned keypoint near the glenohumeral joint and "hip" is near the
femoral head. Neither is the ISO 8559-1 shoulder point (acromion) nor any anthropometric waist
landmark, so a shoulder→hip ratio built from them is a heuristic, not a standard.

Normalized `landmark.z` is scaled *like x* — by image **width**, not height. Mixing it with `y` on a
non-square image shears the skeleton.

### CONFIRMED — `worldLandmarks` are structurally banned here (FM-06)

Google documents them as *"Real-world 3-dimensional coordinates in meters, with the midpoint of the
hips as the origin."* The TF.js port of the **same model** documents its output as
*"Keypoints in meters in a 1m × 1m × 1m space"* — i.e. a canonical normalised body, not a calibrated
per-subject reconstruction.

These are contradictory, so the absolute scale is untrustworthy. Feeding it into a metric pipeline is
the single most likely way this project produces silently wrong numbers. They are recorded in the
artifact under the deliberately ugly key `world_landmarks_meters_UNUSED` and never read.

---

## 4 · Measurement geometry

### CONFIRMED

**Convex-hull perimeter is the accepted tape-measure proxy.** GarmentCodeData (arXiv:2405.17609):
*"The convex hull of the intersection between the mesh and the measurement plane (a planar polyline)
provides the required circumference. This mimics a tailor placing a tape measure around the body."*
A real tape bridges concavities (inter-breast cleavage, armpit crease) rather than dipping into them.

Caveat: a second literature family instead sums distances along fixed vertex paths, with no hull.
The two are **not interchangeable**. This project emits hull, raw contour, and a Ramanujan-II ellipse
estimate side by side so the convention is explicit.

**Height normalisation is a single uniform isotropic ratio** — `(m_value / old_height) × new_height`,
straight from SMPL-Anthropometry's `height_normalize_measurements`. Because it is isotropic it
preserves every shape ratio: it is a **units fix, not an accuracy fix**. It cannot correct a torso
that is proportionally wrong, and stature agreement *after* scaling is tautological.

**Scan-height selection is a constrained local search, not a global sweep.** GarmentCodeData shifts
the plane *"in the range [−2 cm, 2 cm] in 5 mm steps"* and takes *"the local maximum … for the bust
circumference and hip circumference and the local minimum for the waist circumference"*. A global
shoulder-to-hip sweep is **not validated by any paper found**, and there is evidence against it: a
2024 Journal of the Textile Institute paper (Xia et al., doi 10.1080/00405000.2024.2366705) exists
specifically because narrowest-point waist detection *"depends on 3D scans' body shape and size,
making the waist substitutes not ideal as generic ways of locating 3D waist levels."*

**Slice a posed mesh along the anatomical torso axis, never world-horizontal.** SAM 3D Body returns
a posed mesh; a world-horizontal plane through a leaning torso gives an oblique section that inflates
width by `1/cos θ`. SMPL-Anthropometry likewise uses a pelvis→spine3 normal, not world up.

**ISO 8559-1 has no "waist breadth" or "waist depth" item.** Clause 5.2 lists only hip breadth, neck
base width, bust point width, armscye front-to-back width, chest depth, bust depth, and abdomen/hip
depth. The width/depth numbers this project emits are ANSUR-style breadths — **do not describe them
as ISO-compliant.**

### Accuracy benchmarks — set expectations from these

From independent validation studies, not vendor claims:

| Reference | Waist error vs tape |
|---|---|
| Consumer scanning app (MeThreeSixty) | 4.8 ± 3.8 cm MAE |
| Professional 20-camera booth (SS20) | 6.8 ± 6.3 cm MAE |
| Smartphone 3D app (2024) | 3.4 ± 2.6 cm MAE |
| Research SOTA (BodyM benchmark) | ~1.0–1.5 cm |
| **Human self-measurement vs technician** | **±10 cm limits of agreement** |

A 1 cm target is not achievable by this approach and not required for armor, which is worn with ease.
Note the last row especially: sloppy ground truth can be worse than the thing being tested.

Vendor marketing claims ("96–97 % accuracy") do not define a denominator and cannot be converted to
cm. Do not set the bar from them.

---

## 5 · What this design fundamentally cannot establish

| Quantity | Independent sources | Confidence |
|---|---|---|
| Width | mesh · Depth Pro · 2-D silhouette · tape | **high** — quadruple-checkable |
| Front half-depth | mesh · Depth Pro (focal-scaled) | medium |
| **Back half-depth → circumference** | **mesh only** | **unvalidatable from one front photo** |

The posterior half of every cross-section comes from the MHR shape prior conditioned on a
front-facing view. **Nothing in this pipeline measures it**, and no amount of agreement among the
other sources changes that. It ships as `back_half_validated: false`.

If circumference (rather than width and depth) is what the armor scaling actually needs, this design
cannot validate it from a single front photo. You would need a second view, or explicit acceptance
that the shape prior carries it. **Establishing that is itself a legitimate outcome of the
prototype.**

---

## Sources

Primary sources consulted include: fal.ai's OpenAPI document and catalog API;
`facebookresearch/sam-3d-body` and `facebookresearch/MHR` source; `apple/ml-depth-pro` source,
issues and `pyproject.toml`; the Depth Pro paper (arXiv:2410.02073); `@mediapipe/tasks-vision`'s
shipped `vision.d.ts` and minified bundle plus MediaPipe GitHub issues #5237 and #5970; Google's
pose_landmarker documentation; GarmentCodeData (arXiv:2405.17609); SMPL-Anthropometry source;
ISO 8559-1:2017's table of contents and clause 3.1; and the validation studies cited above
(PMC9177647, PMC8230172, PMC4855335, arXiv:2210.05667).
