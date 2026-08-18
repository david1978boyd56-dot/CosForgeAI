/**
 * Stage 4 - combine mesh + depth into measured chest/waist width and depth.
 *
 * SCALE POLICY (load-bearing): the user-entered height is the SINGLE source of truth for every
 * reported number. SAM 3D Body's native metric scale and Depth Pro's native metric scale are
 * reported alongside as independent cross-checks and are never averaged in. Height scaling is
 * isotropic, which makes it a UNITS fix, not an accuracy fix - it cannot correct a torso whose
 * proportions are wrong. Stature agreement after scaling is tautological and proves nothing.
 */

import fs from 'node:fs';
import path from 'node:path';
import { ARTIFACT, LEGACY_RATIOS, parseCli, PATHS } from './config.ts';
import { artifactPath, assertNoFatal, flag, readArtifact, stamp, writeArtifact } from './artifacts.ts';
import {
  aabb,
  buildFrameFromAabb,
  buildFrameFromKeypoints,
  keypointByName,
  loadGlbMesh,
  mid,
  statureAlong,
  toMeasurementFrame,
  type Frame,
  type MeshData,
} from './geometry/glb.ts';
import { clusterSegments, contourPerimeter, extentsOf, hullPerimeter, pickTorso, sliceAtY } from './geometry/slice.ts';
import { ramanujan2 } from './geometry/hull.ts';
import type {
  DepthArtifact,
  DepthRow,
  Flag,
  LandmarksArtifact,
  MeasurementsArtifact,
  MeshSliceMeasurement,
  Sam3dArtifact,
  ScanHeightChoice,
  SiteMeasurement,
  Vec3,
} from './types.ts';

const STEP_M = 0.005; // 5 mm, matching the published constrained-local-search technique
const DEFAULT_CHEST_BAND: [number, number] = [0.10, 0.35];
const DEFAULT_WAIST_BAND: [number, number] = [0.55, 0.90];
const M_TO_CM = 100;

interface SliceResult {
  y: number;
  hull: number;
  contour: number;
  measurement: MeshSliceMeasurement;
}

/** Slice once and reduce to a full measurement. Returns null when the plane misses the body. */
function measureSlice(mesh: MeshData, y: number): SliceResult | null {
  const segs = sliceAtY(mesh, y);
  if (segs.length < 8) return null;

  const clusters = clusterSegments(segs);
  const { cluster, reason } = pickTorso(clusters);
  if (cluster.length < 8) return null;

  const e = extentsOf(cluster);
  const hull = hullPerimeter(cluster);
  const contour = contourPerimeter(cluster);

  // z = 0 is the torso axis (hip-mid -> shoulder-mid) by construction of the measurement frame,
  // so it is the anatomical sagittal midline. If the axis falls outside the section, fall back to
  // the section's own centroid.
  const axisInside = e.minD <= 0 && e.maxD >= 0;
  const ref = axisInside ? 0 : e.centroid[1];
  const front = e.maxD - ref;
  const back = ref - e.minD;

  return {
    y,
    hull,
    contour,
    measurement: {
      width_cm: e.width * M_TO_CM,
      depth_cm: e.depth * M_TO_CM,
      front_half_depth_cm: front * M_TO_CM,
      back_half_depth_cm: back * M_TO_CM,
      circumference_hull_cm: hull * M_TO_CM,
      circumference_raw_contour_cm: contour * M_TO_CM,
      circumference_ellipse_ramanujan2_cm: ramanujan2(e.width / 2, e.depth / 2) * M_TO_CM,
      slice_segment_count: cluster.length,
      components_found: clusters.length,
      component_kept: axisInside ? reason : `${reason} (axis outside section; used centroid midline)`,
    },
  };
}

/**
 * Bounded band search for a scan height.
 *
 * This is the published constrained-local-search technique (GarmentCodeData shifts the plane in
 * 5 mm steps and takes the local MAXIMUM hull perimeter for bust/hip, the local MINIMUM for waist).
 * A GLOBAL shoulder-to-hip sweep is deliberately avoided: it is unvalidated and fails on bodies
 * with no waist indentation.
 */
function bandSearch(
  mesh: MeshData,
  yAt: (t: number) => number,
  band: [number, number],
  mode: 'max' | 'min',
): { choice: ScanHeightChoice; result: SliceResult } | null {
  const [tLo, tHi] = band;
  const yA = yAt(tLo);
  const yB = yAt(tHi);
  const steps = Math.max(2, Math.ceil(Math.abs(yB - yA) / STEP_M));

  let best: SliceResult | null = null;
  let bestT = tLo;
  let bestIdx = -1;

  for (let i = 0; i <= steps; i++) {
    const t = tLo + ((tHi - tLo) * i) / steps;
    const r = measureSlice(mesh, yAt(t));
    if (!r) continue;
    const better = !best || (mode === 'max' ? r.hull > best.hull : r.hull < best.hull);
    if (better) {
      best = r;
      bestT = t;
      bestIdx = i;
    }
  }
  if (!best) return null;

  return {
    choice: {
      band_t: [tLo, tHi],
      step_mm: STEP_M * 1000,
      rule: `local ${mode.toUpperCase()} of convex-hull perimeter`,
      chosen_t: Number(bestT.toFixed(4)),
      mesh_up_m: Number(best.y.toFixed(5)),
      image_row_px: null,
      // FM-07: an extremum on the band edge means the search never turned around. The value is at
      // an arbitrary height and must be reported as unresolved, not as a converged answer.
      at_band_edge: bestIdx === 0 || bestIdx === steps,
    },
    result: best,
  };
}

function nearestRow(rows: DepthRow[], label: string, rowPx: number | null): DepthRow | null {
  const pool = rows.filter((r) => r.label === label);
  if (pool.length === 0) return null;
  if (rowPx === null) return pool[Math.floor(pool.length / 2)] ?? null;
  return pool.reduce((a, b) => (Math.abs(b.row_px - rowPx) < Math.abs(a.row_px - rowPx) ? b : a));
}

export async function runMeasure(opts: {
  subject: string;
  heightCm: number;
  chestBand?: [number, number];
  waistBand?: [number, number];
  force?: boolean;
}): Promise<MeasurementsArtifact> {
  const { subject, heightCm } = opts;
  const chestBand = opts.chestBand ?? DEFAULT_CHEST_BAND;
  const waistBand = opts.waistBand ?? DEFAULT_WAIST_BAND;

  const flags: Flag[] = [];
  const warnings: string[] = [];
  const missing: string[] = [];

  const lm = readArtifact<LandmarksArtifact>(subject, ARTIFACT.landmarks);
  const sam = readArtifact<Sam3dArtifact>(subject, ARTIFACT.sam3d);
  const dep = readArtifact<DepthArtifact>(subject, ARTIFACT.depth);
  if (!lm) missing.push('01-landmarks');
  if (!sam) missing.push('02-sam3d');
  if (!dep) missing.push('03-depth');

  const empty = (): SiteMeasurement => ({
    mesh: null,
    depth_pro: null,
    silhouette_2d_scaled_by_height_cm: null,
    agreement: null,
  });

  const artifact: MeasurementsArtifact = {
    ...stamp('measurements/v1', '04-measure', true),
    source: 'none',
    inputs: {
      photo: lm?.image.path ?? 'unknown',
      user_height_cm: heightCm,
      landmarks: lm ? ARTIFACT.landmarks : null,
      sam3d: sam ? ARTIFACT.sam3d : null,
      depth: dep ? ARTIFACT.depth : null,
      missing_stages: missing,
    },
    mesh_frame: null,
    scan_heights: { chest: null, waist: null },
    measurements: { chest: empty(), waist: empty() },
    back_half_validated: false,
    perspective_correction_factor: null,
    scale_cross_checks: {
      user_height_cm: heightCm,
      sam3d_native_stature_cm: null,
      sam3d_vs_user_pct: null,
      depthpro_stature_cm: dep?.depthpro_stature_m ? dep.depthpro_stature_m * M_TO_CM : null,
      depthpro_vs_user_pct: dep?.depthpro_stature_m
        ? ((dep.depthpro_stature_m * M_TO_CM - heightCm) / heightCm) * 100
        : null,
      note:
        'Cross-checks only. Reported measurements always come from the mesh scaled by user height; ' +
        'these two native scales are never averaged in.',
    },
    legacy_ratio_comparison: {
      note: 'What the production app assumes today (chest width = 0.85 x shoulder width; waist width = hip width), for direct diffing.',
      shoulder_width_cm: null,
      hip_width_cm: null,
      chest_width_assumed_cm: null,
      chest_width_measured_cm: null,
      chest_width_error_cm: null,
      waist_width_assumed_cm: null,
      waist_width_measured_cm: null,
      waist_width_error_cm: null,
    },
    ground_truth_tape: {
      chest_width_cm: null,
      chest_depth_cm: null,
      chest_circumference_cm: null,
      waist_width_cm: null,
      waist_depth_cm: null,
      waist_circumference_cm: null,
      note: 'Fill in by hand from a tape measure (see docs/TAPE_PROTOCOL.md), then run `npm run diff`.',
    },
    confidence_notes: [
      'Benchmark context: independently-validated consumer scanning apps sit at 3.4-4.8 cm MAE on waist; ' +
        'research SOTA is ~1.0-1.5 cm; a human self-measuring with a tape has +/-10 cm limits of agreement. ' +
        'Set the success bar accordingly - 1 cm is neither achievable nor needed for armor with ease.',
      'back_half_validated is false by construction: the posterior half of every cross-section comes from ' +
        'the MHR shape prior conditioned on a front-facing view. Nothing here measures it.',
    ],
    warnings,
    flags,
  };

  if (!sam) {
    artifact.ok = false;
    artifact.error = 'no usable 02_sam3d.json - the mesh is required for any measurement';
    writeArtifact(subject, ARTIFACT.measurements, artifact);
    return artifact;
  }

  // ---- load and frame the mesh -------------------------------------------------------------
  const glbPath = path.resolve(PATHS.root, sam.files.model_glb_local);
  if (!fs.existsSync(glbPath)) throw new Error(`GLB missing: ${glbPath} (re-run stage 2)`);

  const raw = await loadGlbMesh(glbPath);
  const box = aabb(raw);

  // FM-14: keypoint marker spheres in the GLB would be sliced into every cross-section.
  if (raw.triangleCount > 36874 * 1.05) {
    flags.push(
      flag('FM-14', 'fatal', `triangle count ${raw.triangleCount} far exceeds the bare-body mesh (36874) — include_3d_keypoints was probably true`),
    );
  }

  // Build the anatomical frame, preferring MHR keypoints and verifying they share the mesh's frame.
  const person = sam.metadata_raw?.people?.[0];
  const names = sam.metadata_raw?.keypoint_names ?? [];
  let frame: Frame | null = null;

  if (person?.keypoints_3d && names.length > 0) {
    const kp = person.keypoints_3d;
    const sL = keypointByName(names, kp, 'left-shoulder');
    const sR = keypointByName(names, kp, 'right-shoulder');
    const hL = keypointByName(names, kp, 'left-hip');
    const hR = keypointByName(names, kp, 'right-hip');
    const nose = keypointByName(names, kp, 'nose');
    const eL = keypointByName(names, kp, 'left-ear');
    const eR = keypointByName(names, kp, 'right-ear');

    if (sL && sR && hL && hR) {
      // FM-02: do the keypoints actually live in the GLB's frame? fal calls them "camera space"
      // while upstream returns them root-relative, so this must be checked, not assumed.
      const inside = (p: Vec3): boolean =>
        p.every((v, a) => v >= box.min[a]! - 0.1 && v <= box.max[a]! + 0.1);
      if ([sL, sR, hL, hR].every(inside)) {
        frame = buildFrameFromKeypoints({
          hipMid: mid(hL, hR),
          shoulderMid: mid(sL, sR),
          shoulderL: sL,
          shoulderR: sR,
          nose: nose ?? undefined,
          earMid: eL && eR ? mid(eL, eR) : undefined,
        });
      } else {
        warnings.push(
          'metadata.keypoints_3d fall outside the GLB bounding box — they are in a different frame. ' +
            'Falling back to AABB axes (FM-02). Run `npm run probe` for the full diagnosis.',
        );
      }
    }
  }

  if (!frame) {
    frame = buildFrameFromAabb(raw);
    warnings.push('measurement frame derived from the AABB, not MHR keypoints — scan heights are less anatomically anchored');
  }

  // FM-16: a degenerate anterior axis flips front and back.
  if (frame.anteriorSource === 'nose-vs-ears' && frame.anteriorSeparationM < 0.03) {
    flags.push(flag('FM-16', 'major', `nose-to-ear sagittal separation only ${(frame.anteriorSeparationM * 100).toFixed(1)} cm — front/back may be flipped`));
  }

  const rawStature = statureAlong(raw, frame);

  // FM-01: if the GLB is not in metres, height-scaling would force stature to match anyway, so the
  // output would look perfect while every ratio was wrong. Halt instead.
  if (!(rawStature > 1.2 && rawStature < 2.2)) {
    flags.push(
      flag('FM-01', 'fatal', `raw mesh stature ${rawStature.toFixed(3)} is outside [1.2, 2.2] m — GLB is not in metres, or the frame is wrong`),
    );
    assertNoFatal(flags);
  }
  assertNoFatal(flags);

  const scale = heightCm / M_TO_CM / rawStature;
  const mesh = toMeasurementFrame(raw, frame, scale);
  const torsoSpan = frame.torsoSpan * scale;

  artifact.mesh_frame = {
    up_axis: 'Y',
    width_axis: 'X',
    depth_axis: 'Z',
    axis_determination:
      frame.source === 'keypoints'
        ? 'MHR keypoints: ey = hip-mid -> shoulder-mid; ex = lateral shoulder line orthogonalised; ez = ex x ey, sign from nose vs ear midpoint'
        : 'AABB fallback: up = largest extent; width = larger of the remaining two; anterior sign from the feet',
    raw_aabb_min: box.min,
    raw_aabb_max: box.max,
    raw_extent_m: box.extent,
    raw_mesh_height_m: rawStature,
    vertex_count: raw.vertexCount,
    triangle_count: raw.triangleCount,
    scale_applied: scale,
    scale_basis: 'user_height / raw_mesh_stature (uniform isotropic)',
    caveats: [
      'the mesh is POSED, not T-posed — slicing planes follow the anatomical torso axis, not world horizontal (FM-21)',
      'isotropic scaling is a units fix, not an accuracy fix: it cannot correct a proportionally wrong torso',
      `anterior direction determined by ${frame.anteriorSource}`,
    ],
  };

  artifact.scale_cross_checks.sam3d_native_stature_cm = rawStature * M_TO_CM;
  artifact.scale_cross_checks.sam3d_vs_user_pct = ((rawStature * M_TO_CM - heightCm) / heightCm) * 100;
  // FM-10/11: a native scale far from the entered height is hidden by rescaling downstream.
  for (const [name, pct] of [
    ['SAM 3D Body', artifact.scale_cross_checks.sam3d_vs_user_pct],
    ['Depth Pro', artifact.scale_cross_checks.depthpro_vs_user_pct],
  ] as const) {
    if (pct !== null && Math.abs(pct) > 10) {
      flags.push(flag('FM-10', 'major', `${name} native stature differs from the entered height by ${pct.toFixed(1)}%`));
    }
  }

  // ---- scan heights ------------------------------------------------------------------------
  // y = 0 at the hip midpoint, y = torsoSpan at the shoulder midpoint; t runs shoulder -> hip.
  const yAt = (t: number): number => torsoSpan * (1 - t);

  const chest = bandSearch(mesh, yAt, chestBand, 'max');
  const waist = bandSearch(mesh, yAt, waistBand, 'min');

  const rowFor = (t: number): number | null => {
    if (!lm) return null;
    const [, sy] = lm.derived.shoulder_mid_px;
    const [, hy] = lm.derived.hip_mid_px;
    return Math.round(sy + t * (hy - sy));
  };

  // ---- per-site assembly -------------------------------------------------------------------
  const bodyPxHeight = lm
    ? (Math.max(...lm.landmarks_normalized.map((l) => l.y)) - Math.min(...lm.landmarks_normalized.map((l) => l.y))) *
      lm.image.height
    : null;
  const cmPerPx = bodyPxHeight && bodyPxHeight > 0 ? heightCm / bodyPxHeight : null;

  let perspectiveNum = 0;
  let perspectiveDen = 0;

  for (const [site, found] of [
    ['chest', chest],
    ['waist', waist],
  ] as const) {
    const target = artifact.measurements[site];
    if (!found) {
      warnings.push(`${site}: no valid cross-section found anywhere in the search band`);
      flags.push(flag('FM-03', 'major', `${site} slice returned nothing across the whole band`));
      continue;
    }

    const sliceM = found.result.measurement;
    found.choice.image_row_px = rowFor(found.choice.chosen_t);
    artifact.scan_heights[site] = found.choice;
    target.mesh = sliceM;

    if (found.choice.at_band_edge) {
      warnings.push(
        `${site}: hull-perimeter extremum landed on a band edge (t=${found.choice.chosen_t}) — the search never ` +
          `turned around, so this height is arbitrary. Treat the ${site} numbers as UNRESOLVED, or widen --${site}-band.`,
      );
      flags.push(flag('FM-07', 'major', `${site} extremum on band edge — measurement unresolved`));
    }

    // FM-05: an oblique or arm-merged section still produces plausible-looking numbers.
    const ratio = sliceM.width_cm / Math.max(sliceM.depth_cm, 1e-6);
    if (ratio < 1.1 || ratio > 3.0) {
      flags.push(flag('FM-05', 'major', `${site} width/depth ratio ${ratio.toFixed(2)} outside [1.1, 3.0] — section may be oblique or merged with the arms`));
    }
    if (sliceM.components_found > 3) {
      warnings.push(`${site}: ${sliceM.components_found} disconnected components in the slice (expected torso + 2 arms)`);
    }

    // Depth Pro cross-check at the matching image row.
    const row = dep ? nearestRow(dep.rows, site, found.choice.image_row_px) : null;
    if (row) {
      target.depth_pro = {
        width_cm: row.width_m * M_TO_CM,
        width_focal_invariant: true,
        front_relief_cm: row.front_relief_m * M_TO_CM,
        edge_method: row.edges.method,
      };
      if (cmPerPx !== null) {
        target.silhouette_2d_scaled_by_height_cm = (row.edges.right_px - row.edges.left_px) * cmPerPx;
        if (target.silhouette_2d_scaled_by_height_cm > 0) {
          perspectiveNum += row.width_m * M_TO_CM;
          perspectiveDen += target.silhouette_2d_scaled_by_height_cm;
        }
      }
      target.agreement = {
        width_delta_cm: target.depth_pro.width_cm! - sliceM.width_cm,
        width_delta_pct: ((target.depth_pro.width_cm! - sliceM.width_cm) / sliceM.width_cm) * 100,
        front_depth_delta_cm: target.depth_pro.front_relief_cm! - sliceM.front_half_depth_cm,
      };
    }
  }

  if (perspectiveDen > 0) artifact.perspective_correction_factor = perspectiveNum / perspectiveDen;

  // ---- the comparison this prototype exists to make ----------------------------------------
  if (lm && cmPerPx !== null) {
    const shoulderCm = lm.derived.shoulder_width_px * cmPerPx;
    const hipCm = lm.derived.hip_width_px * cmPerPx;
    const L = artifact.legacy_ratio_comparison;
    L.shoulder_width_cm = shoulderCm;
    L.hip_width_cm = hipCm;
    L.chest_width_assumed_cm = shoulderCm * LEGACY_RATIOS.chestWidthFromShoulder;
    L.waist_width_assumed_cm = hipCm * LEGACY_RATIOS.waistWidthFromHip;
    L.chest_width_measured_cm = artifact.measurements.chest.mesh?.width_cm ?? null;
    L.waist_width_measured_cm = artifact.measurements.waist.mesh?.width_cm ?? null;
    if (L.chest_width_measured_cm !== null) L.chest_width_error_cm = L.chest_width_assumed_cm - L.chest_width_measured_cm;
    if (L.waist_width_measured_cm !== null) L.waist_width_error_cm = L.waist_width_assumed_cm - L.waist_width_measured_cm;
  }

  artifact.source = dep ? (sam ? 'mesh+depth' : 'depth-only') : 'mesh-only';
  artifact.ok = !flags.some((f) => f.severity === 'fatal');
  writeArtifact(subject, ARTIFACT.measurements, artifact);
  return artifact;
}

function report(a: MeasurementsArtifact): void {
  const n = (v: number | null | undefined, d = 1): string => (v === null || v === undefined ? '   —  ' : v.toFixed(d).padStart(6));
  console.log('\n' + '='.repeat(74));
  console.log(`MEASURED  (source: ${a.source}, height ${a.inputs.user_height_cm} cm)`);
  console.log('='.repeat(74));
  if (a.mesh_frame) {
    console.log(`mesh: ${a.mesh_frame.vertex_count} verts / ${a.mesh_frame.triangle_count} tris, raw stature ${a.mesh_frame.raw_mesh_height_m.toFixed(3)} m, scale x${a.mesh_frame.scale_applied.toFixed(4)}`);
  }
  for (const site of ['chest', 'waist'] as const) {
    const m = a.measurements[site];
    const h = a.scan_heights[site];
    console.log(`\n${site.toUpperCase()}${h ? `   (t=${h.chosen_t}, ${h.rule}${h.at_band_edge ? ', ** ON BAND EDGE — UNRESOLVED **' : ''})` : ''}`);
    if (m.mesh) {
      console.log(`  mesh      width ${n(m.mesh.width_cm)} cm   depth ${n(m.mesh.depth_cm)} cm   (front ${n(m.mesh.front_half_depth_cm)} / back ${n(m.mesh.back_half_depth_cm)})`);
      console.log(`            circumference: hull ${n(m.mesh.circumference_hull_cm)}  contour ${n(m.mesh.circumference_raw_contour_cm)}  ellipse ${n(m.mesh.circumference_ellipse_ramanujan2_cm)} cm`);
      console.log(`            components found: ${m.mesh.components_found} (kept: ${m.mesh.component_kept})`);
    }
    if (m.depth_pro) {
      console.log(`  depth pro width ${n(m.depth_pro.width_cm)} cm   front relief ${n(m.depth_pro.front_relief_cm)} cm  [edges: ${m.depth_pro.edge_method}]`);
    }
    if (m.silhouette_2d_scaled_by_height_cm !== null) {
      console.log(`  2-D silh. width ${n(m.silhouette_2d_scaled_by_height_cm)} cm   (free baseline — if this matches depth-pro, depth bought nothing)`);
    }
    if (m.agreement) {
      console.log(`  agreement width ${n(m.agreement.width_delta_cm)} cm (${n(m.agreement.width_delta_pct)}%)   front depth ${n(m.agreement.front_depth_delta_cm)} cm`);
    }
  }

  const L = a.legacy_ratio_comparison;
  if (L.chest_width_measured_cm !== null || L.waist_width_measured_cm !== null) {
    console.log('\nVS THE ASSUMPTION THIS REPLACES');
    console.log(`  chest  assumed ${n(L.chest_width_assumed_cm)}  measured ${n(L.chest_width_measured_cm)}  ->  assumption is off by ${n(L.chest_width_error_cm)} cm`);
    console.log(`  waist  assumed ${n(L.waist_width_assumed_cm)}  measured ${n(L.waist_width_measured_cm)}  ->  assumption is off by ${n(L.waist_width_error_cm)} cm`);
  }

  const S = a.scale_cross_checks;
  console.log('\nSCALE CROSS-CHECKS (never fused into the numbers above)');
  console.log(`  SAM 3D Body native stature ${n(S.sam3d_native_stature_cm)} cm  (${n(S.sam3d_vs_user_pct)}% vs entered)`);
  console.log(`  Depth Pro    native stature ${n(S.depthpro_stature_cm)} cm  (${n(S.depthpro_vs_user_pct)}% vs entered)`);
  if (a.perspective_correction_factor !== null) {
    console.log(`  perspective correction factor ${a.perspective_correction_factor.toFixed(3)}  ${Math.abs(a.perspective_correction_factor - 1) < 0.02 ? '(~1.0 — depth added nothing over a 2-D silhouette for WIDTH)' : ''}`);
  }
  console.log(`\n  back_half_validated: false  — the posterior half is an MHR shape prior, never measured.`);

  for (const w of a.warnings) console.log(`\n  WARNING: ${w}`);
  for (const f of a.flags) console.log(`  [${f.code}] ${f.severity.toUpperCase()}: ${f.message}`);
  console.log('='.repeat(74));
}

if (import.meta.filename === process.argv[1]) {
  const args = parseCli();
  if (args.heightCm === undefined) {
    console.error('need --height-cm <stature in cm>');
    process.exit(1);
  }
  const a = await runMeasure({
    subject: args.subject,
    heightCm: args.heightCm,
    chestBand: args.chestBand,
    waistBand: args.waistBand,
    force: args.force,
  });
  report(a);
  console.log(`\nwrote ${artifactPath(args.subject, ARTIFACT.measurements)}`);
}

export { report };
