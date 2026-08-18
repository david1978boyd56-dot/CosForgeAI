/**
 * Artifact + API type definitions for the torso-measure prototype.
 *
 * Every stage writes exactly one JSON artifact into out/<subject>/. Each artifact carries an
 * `ok` flag and a `schema` string so a downstream stage can degrade cleanly instead of reading
 * half-written garbage.
 */

// ---------------------------------------------------------------------------
// Shared
// ---------------------------------------------------------------------------

export interface ArtifactHeader {
  schema: string;
  stage: string;
  created_at: string;
  ok: boolean;
  error: string | null;
}

/** A flag raised by a failure-mode assertion. See README "Failure modes". */
export interface Flag {
  /** e.g. "FM-04" */
  code: string;
  severity: 'fatal' | 'major' | 'info';
  message: string;
}

export type Vec2 = [number, number];
export type Vec3 = [number, number, number];

// ---------------------------------------------------------------------------
// Stage 1 — MediaPipe pose landmarks (written by python/pose_landmarks.py)
// ---------------------------------------------------------------------------

export interface NormalizedLandmark {
  i: number;
  name: string;
  /** normalized 0..1 by image WIDTH */
  x: number;
  /** normalized 0..1 by image HEIGHT */
  y: number;
  /**
   * Depth, hip-midpoint origin. Google: "roughly the same scale as x" — i.e. scaled by image
   * WIDTH, not height. Never mix with `y` on a non-square image.
   */
  z: number;
  visibility: number;
}

/**
 * A search band for a scan height, expressed as a fraction `t` along shoulder-mid -> hip-mid.
 * t=0 is the shoulder midpoint, t=1 the hip midpoint. These are heuristic search ranges, NOT
 * an anthropometric standard — the actual height is chosen inside the band by stage 4.
 */
export interface ScanBand {
  t_lo: number;
  t_hi: number;
  row_lo_px: number;
  row_hi_px: number;
}

export interface LandmarksArtifact extends ArtifactHeader {
  runtime: {
    engine: 'python-mediapipe';
    mediapipe_version: string;
    model: string;
    inference_ms: number;
  };
  image: { path: string; width: number; height: number; sha256: string };
  num_poses: number;
  landmarks_normalized: NormalizedLandmark[];
  /**
   * RECORDED FOR REFERENCE ONLY — never consumed by the metric code path (FM-06).
   * Google documents these as "meters, hip-midpoint origin"; the TF.js port of the same model
   * documents them as "meters in a 1m x 1m x 1m space". The two are contradictory, so the
   * absolute scale is untrustworthy and this prototype refuses to use it.
   */
  world_landmarks_meters_UNUSED: Array<{ i: number; x: number; y: number; z: number; visibility: number }>;
  derived: {
    shoulder_mid_px: Vec2;
    hip_mid_px: Vec2;
    shoulder_width_px: number;
    hip_width_px: number;
    torso_span_px: number;
    chest_band: ScanBand;
    waist_band: ScanBand;
    basis: string;
  };
  segmentation_mask: { path: string; width: number; height: number } | null;
  flags: Flag[];
}

// ---------------------------------------------------------------------------
// Stage 2 — fal.ai SAM 3D Body
// ---------------------------------------------------------------------------

export interface FalFile {
  url: string;
  content_type?: string | null;
  file_name?: string | null;
  file_size?: number | null;
}

/**
 * Hand-written WIDE input type.
 *
 * @fal-ai/client@1.10.1's shipped types are stale relative to the live API: `include_mhr_params`
 * is missing entirely, so TypeScript's excess-property check rejects valid input. These types are
 * transcribed from fal's live OpenAPI document:
 *   https://fal.ai/api/openapi/queue/openapi.json?endpoint_id=fal-ai/sam-3/3d-body
 */
export interface Sam3dBodyInputWide {
  image_url: string | Blob;
  mask_url?: string | null;
  export_meshes?: boolean;
  /**
   * DEFAULTS TO TRUE UPSTREAM. Must be forced to false (FM-14): when true, SAM 3D Body injects
   * keypoint marker spheres into the GLB. Those spheres get cut by every cross-section plane and
   * silently inflate the convex hull perimeter.
   */
  include_3d_keypoints?: boolean;
  include_mhr_params?: boolean;
}

/**
 * Hand-written WIDE person metadata. The shipped TS type has only 6 of these 16 fields.
 * Fields typed `unknown` are forwarded verbatim from the upstream model with no schema in fal's
 * OpenAPI (`items: {}`), so their array shapes are genuinely undocumented — introspect, don't assume.
 */
export interface Sam3dPersonWide {
  person_id: number;
  bbox: number[];
  /** UNVERIFIED whether this is pixels or NDC. Upstream code is ambiguous. */
  focal_length: number;
  /** Camera-space translation. Add to root-centered vertices to place the person in camera space. */
  pred_cam_t: number[];
  keypoints_2d?: number[][] | null;
  /** fal documents these as "camera space"; upstream is root-relative. UNVERIFIED — see probe_glb. */
  keypoints_3d?: number[][] | null;
  shape_params?: number[] | null;
  body_pose_params?: number[][] | null;
  hand_pose_params?: number[][] | null;
  global_rot?: unknown;
  pred_global_rots?: unknown;
  scale_params?: number[] | null;
  expr_params?: number[] | null;
  pred_joint_coords?: number[][] | null;
  mhr_model_params?: unknown;
  pred_pose_raw?: unknown;
}

export interface Sam3dMetadataWide {
  num_people: number;
  people: Sam3dPersonWide[];
  /** The 70 MHR keypoint names, in order. Look landmarks up BY NAME, never by hardcoded index. */
  keypoint_names?: string[] | null;
}

export interface Sam3dOutputWide {
  model_glb: FalFile;
  visualization: FalFile;
  metadata: Sam3dMetadataWide;
  meshes?: FalFile[] | null;
}

export interface Sam3dArtifact extends ArtifactHeader {
  request: {
    endpoint: string;
    request_id: string | null;
    elapsed_ms: number;
    input: Omit<Sam3dBodyInputWide, 'image_url'> & { image_url: string };
  };
  files: {
    model_glb_url: string;
    model_glb_local: string;
    visualization_url: string | null;
    visualization_local: string | null;
    meshes: Array<{ url: string; local: string }>;
  };
  /** Every field fal returned, verbatim and unmodified. This dump is what resolves open schema questions. */
  metadata_raw: Sam3dMetadataWide;
  person0_summary: {
    person_id: number;
    bbox: number[];
    focal_length: number;
    focal_length_units: string;
    pred_cam_t: number[];
  } | null;
  flags: Flag[];
}

// ---------------------------------------------------------------------------
// Stage 3 — Depth Pro (written by python/depth_pro_run.py)
// ---------------------------------------------------------------------------

/**
 * One sampled image row, unprojected to metric camera space.
 *
 * IMPORTANT (FM-19): `x_m` is computed with the exact `f_px` that `infer()` returned for this
 * image. Depth Pro's own formula is D_m = f_px / (w * C), so substituting into
 * X = Z * (u - cx) / f_px gives X = (u - cx) / (w * C) — f_px cancels EXACTLY. Lateral width is
 * therefore immune to focal-length error; `z_m` is not, and scales linearly with it.
 */
export interface DepthRow {
  label: 'chest' | 'waist' | string;
  row_px: number;
  /**
   * Left/right silhouette edge columns. `mask-torso-run` means the arms were separated out and
   * only the torso run was measured; plain `mask` means a single run was found, so the width may
   * include arm pixels (FM-15).
   */
  edges: { left_px: number; right_px: number; method: 'mask' | 'mask-torso-run' | 'depth-step' | 'none' };
  /** Contiguous silhouette runs on this row. 3 is healthy (torso + 2 arms); 1 means arms merged. */
  silhouette_runs: number;
  /** Metric lateral width, meters. INVARIANT to the focal estimate. */
  width_m: number;
  /** Median depth over the central 50% of the torso span. Edge pixels are never used (FM-17). */
  z_median_m: number;
  z_min_m: number;
  /** Sagitta of the visible front surface. Carries the full focal-length error. */
  front_relief_m: number;
  /** Downsampled raw arrays kept for auditability; full resolution lives in the .npy. */
  col_stride: number;
  z_m_sampled: number[];
  x_m_sampled: number[];
}

export interface DepthArtifact extends ArtifactHeader {
  runtime: {
    device: string;
    precision: string;
    torch: string;
    model_load_s: number;
    inference_s: number;
  };
  image: { path: string; width: number; height: number };
  camera: {
    /** The single source of truth for unprojection. Never substitute an EXIF value post-hoc. */
    f_px_used: number;
    f_px_source: 'estimated' | 'exif';
    f_px_estimated: number | null;
    f_px_exif: number | null;
    cx_assumed: number;
    cy_assumed: number;
    principal_point_note: string;
  };
  depth_stats: { min_m: number; max_m: number; median_m: number };
  /** Stature in meters as implied by the depth map alone. An independent cross-check on scale. */
  depthpro_stature_m: number | null;
  artifacts: { npy: string; preview_png: string | null };
  rows: DepthRow[];
  notes: string[];
  flags: Flag[];
}

// ---------------------------------------------------------------------------
// Stage 4 — measurements (the answer)
// ---------------------------------------------------------------------------

export interface MeshSliceMeasurement {
  width_cm: number;
  depth_cm: number;
  front_half_depth_cm: number;
  back_half_depth_cm: number;
  circumference_hull_cm: number;
  circumference_raw_contour_cm: number;
  circumference_ellipse_ramanujan2_cm: number;
  slice_segment_count: number;
  components_found: number;
  component_kept: string;
}

export interface DepthProMeasurement {
  width_cm: number | null;
  width_focal_invariant: true;
  front_relief_cm: number | null;
  edge_method: string;
}

export interface SiteMeasurement {
  mesh: MeshSliceMeasurement | null;
  depth_pro: DepthProMeasurement | null;
  /** Fourth, free width estimate. If this matches depth_pro.width_cm, depth bought us nothing. */
  silhouette_2d_scaled_by_height_cm: number | null;
  agreement: {
    width_delta_cm: number | null;
    width_delta_pct: number | null;
    front_depth_delta_cm: number | null;
  } | null;
}

export interface ScanHeightChoice {
  band_t: Vec2;
  step_mm: number;
  rule: string;
  chosen_t: number;
  mesh_up_m: number;
  image_row_px: number | null;
  /** True when the extremum landed on a band edge — the measurement is UNRESOLVED, not converged. */
  at_band_edge: boolean;
}

export interface MeasurementsArtifact extends ArtifactHeader {
  source: 'mesh+depth' | 'mesh-only' | 'depth-only' | 'none';
  inputs: {
    photo: string;
    user_height_cm: number;
    landmarks: string | null;
    sam3d: string | null;
    depth: string | null;
    missing_stages: string[];
  };
  mesh_frame: {
    up_axis: 'X' | 'Y' | 'Z';
    width_axis: 'X' | 'Y' | 'Z';
    depth_axis: 'X' | 'Y' | 'Z';
    axis_determination: string;
    raw_aabb_min: Vec3;
    raw_aabb_max: Vec3;
    raw_extent_m: Vec3;
    raw_mesh_height_m: number;
    vertex_count: number;
    triangle_count: number;
    scale_applied: number;
    scale_basis: string;
    caveats: string[];
  } | null;
  scan_heights: { chest: ScanHeightChoice | null; waist: ScanHeightChoice | null };
  measurements: { chest: SiteMeasurement; waist: SiteMeasurement };
  /**
   * FALSE, always, by construction. The back half of every cross-section comes from the MHR shape
   * prior conditioned on a front-facing view. Nothing in this pipeline measures it.
   */
  back_half_validated: false;
  /**
   * C_avg / C_torso. Near 1.0 means height-calibrated Depth Pro width has degenerated into a plain
   * 2-D silhouette width — i.e. depth estimation bought nothing for WIDTH. Decision-relevant.
   */
  perspective_correction_factor: number | null;
  scale_cross_checks: {
    user_height_cm: number;
    sam3d_native_stature_cm: number | null;
    sam3d_vs_user_pct: number | null;
    depthpro_stature_cm: number | null;
    depthpro_vs_user_pct: number | null;
    note: string;
  };
  legacy_ratio_comparison: {
    note: string;
    shoulder_width_cm: number | null;
    hip_width_cm: number | null;
    chest_width_assumed_cm: number | null;
    chest_width_measured_cm: number | null;
    chest_width_error_cm: number | null;
    waist_width_assumed_cm: number | null;
    waist_width_measured_cm: number | null;
    waist_width_error_cm: number | null;
  };
  ground_truth_tape: Record<string, number | null | string>;
  confidence_notes: string[];
  warnings: string[];
  flags: Flag[];
}
