/**
 * BLOCKING DIAGNOSTIC - run this once, on a real fal response, BEFORE trusting stage 4.
 *
 * fal documents its output only as "3D body mesh in GLB format". Four things that stage 4 depends
 * on are genuinely undocumented, and guessing any of them produces a plausible-looking but wrong
 * measurement:
 *
 *   1. Axis convention. Meta's model works in an OpenCV camera frame (+X right, +Y DOWN,
 *      +Z forward). The glTF spec mandates Y-up right-handed metres, so a spec-conformant exporter
 *      WOULD have flipped it - but no fal statement confirms that they did.
 *   2. Origin / centering. Upstream vertices are ROOT-CENTERED (global_trans is zeroed) and must
 *      have pred_cam_t added to sit in camera space. Whether fal's GLB already did that is unknown.
 *   3. Whether metadata.keypoints_3d share the GLB's frame. fal calls them "camera space";
 *      upstream returns them root-relative. The wording is suspect.
 *   4. Units. Upstream divides by 100 to get metres, but whether fal preserves that is unverified.
 *
 * Paste this script's output into the README.
 */

import fs from 'node:fs';
import path from 'node:path';
import { ARTIFACT, parseCli, PATHS } from './config.ts';
import { artifactPath, readArtifact } from './artifacts.ts';
import { aabb, loadGlbMesh } from './geometry/glb.ts';
import type { Sam3dArtifact, Vec3 } from './types.ts';

const AXIS = ['X', 'Y', 'Z'] as const;

// Upstream mhr_head.py declares 36874 faces; vis_utils implies 18439 vertices at that LOD.
const EXPECTED_TRIS = 36874;
const EXPECTED_VERTS = 18439;

function fmt(v: number): string {
  return v.toFixed(4).padStart(9);
}

function boxOf(pts: Vec3[]): { min: Vec3; max: Vec3 } {
  const min: Vec3 = [Infinity, Infinity, Infinity];
  const max: Vec3 = [-Infinity, -Infinity, -Infinity];
  for (const p of pts) {
    for (let a = 0; a < 3; a++) {
      if (p[a]! < min[a]!) min[a] = p[a]!;
      if (p[a]! > max[a]!) max[a] = p[a]!;
    }
  }
  return { min, max };
}

function fractionInside(pts: Vec3[], min: Vec3, max: Vec3, marginM = 0.05): number {
  if (pts.length === 0) return 0;
  let n = 0;
  for (const p of pts) {
    let ok = true;
    for (let a = 0; a < 3; a++) {
      if (p[a]! < min[a]! - marginM || p[a]! > max[a]! + marginM) ok = false;
    }
    if (ok) n++;
  }
  return n / pts.length;
}

const args = parseCli();
const sam = readArtifact<Sam3dArtifact>(args.subject, ARTIFACT.sam3d);
if (!sam) {
  console.error(`no usable ${ARTIFACT.sam3d} for subject "${args.subject}". Run stage 2 first.`);
  process.exit(1);
}

const glbPath = path.resolve(PATHS.root, sam.files.model_glb_local);
if (!fs.existsSync(glbPath)) {
  console.error(`GLB missing: ${glbPath}`);
  process.exit(1);
}

const mesh = await loadGlbMesh(glbPath);
const box = aabb(mesh);

console.log('='.repeat(74));
console.log('GLB PROBE  —  resolving fal\'s undocumented output frame from real data');
console.log('='.repeat(74));
console.log(`file            : ${path.relative(PATHS.root, glbPath)}`);
console.log(`vertices        : ${mesh.vertexCount}${mesh.vertexCount === EXPECTED_VERTS ? '  (matches upstream LOD)' : `  (upstream expects ${EXPECTED_VERTS})`}`);
console.log(`triangles       : ${mesh.triangleCount}${mesh.triangleCount === EXPECTED_TRIS ? '  (matches upstream)' : `  (upstream expects ${EXPECTED_TRIS})`}`);

if (mesh.triangleCount > EXPECTED_TRIS * 1.05) {
  console.log('\n  ** FM-14 WARNING ** triangle count is well above the bare-body mesh.');
  console.log('     include_3d_keypoints was probably left true, injecting keypoint marker');
  console.log('     spheres. Those get cut by every slicing plane and inflate the hull perimeter.');
}

console.log('\n--- axis-aligned bounding box (raw GLB units) ---');
console.log('axis        min       max    extent');
for (let a = 0; a < 3; a++) {
  console.log(`  ${AXIS[a]}  ${fmt(box.min[a]!)} ${fmt(box.max[a]!)} ${fmt(box.extent[a]!)}`);
}

const order = [0, 1, 2].sort((x, y) => box.extent[y]! - box.extent[x]!);
const upAx = order[0]!;
const upExtent = box.extent[upAx]!;

console.log('\n--- interpretation ---');
console.log(`largest extent  : ${AXIS[upAx]} = ${upExtent.toFixed(4)}  -> this is the body axis (up)`);

if (upExtent > 1.2 && upExtent < 2.2) {
  console.log('UNITS           : METRES (body axis lands in the plausible human stature range)');
} else if (upExtent > 120 && upExtent < 220) {
  console.log('UNITS           : CENTIMETRES (!) — divide by 100 before measuring');
} else {
  console.log(`UNITS           : ** UNRECOGNISED ** — ${upExtent.toFixed(3)} is neither ~1.7 m nor ~170 cm.`);
  console.log('                  FM-01: do NOT proceed. Height-scaling would force stature to');
  console.log('                  match anyway, so every ratio would be wrong while output looked fine.');
}

const centre = AXIS.map((n, a) => `${n}=${((box.min[a]! + box.max[a]!) / 2).toFixed(3)}`).join('  ');
console.log(`bbox centre     : ${centre}`);
console.log(
  Math.abs((box.min[upAx]! + box.max[upAx]!) / 2) < 0.15
    ? 'CENTERING       : ROOT-CENTERED (body axis straddles the origin) — pred_cam_t NOT applied'
    : 'CENTERING       : OFFSET from origin — fal may have applied pred_cam_t or re-centred the scene',
);

// Y-up vs Y-down. On a standing human the head is a narrow taper and the feet are a wide,
// flat base, so the half with the greater cross-sectional spread is the feet.
const p = mesh.positions;
const lo = box.min[upAx]!;
const spreadAxes = [0, 1, 2].filter((a) => a !== upAx);
let loSpread = 0;
let hiSpread = 0;
let loN = 0;
let hiN = 0;
for (let i = 0; i < p.length; i += 3) {
  const t = (p[i + upAx]! - lo) / upExtent;
  const r = Math.hypot(
    p[i + spreadAxes[0]!]! - (box.min[spreadAxes[0]!]! + box.max[spreadAxes[0]!]!) / 2,
    p[i + spreadAxes[1]!]! - (box.min[spreadAxes[1]!]! + box.max[spreadAxes[1]!]!) / 2,
  );
  if (t < 0.12) {
    loSpread += r;
    loN++;
  } else if (t > 0.88) {
    hiSpread += r;
    hiN++;
  }
}
const loAvg = loN ? loSpread / loN : 0;
const hiAvg = hiN ? hiSpread / hiN : 0;
console.log(
  `\nend-spread      : low-${AXIS[upAx]} ${loAvg.toFixed(3)} vs high-${AXIS[upAx]} ${hiAvg.toFixed(3)}`,
);
console.log(
  loAvg > hiAvg
    ? `ORIENTATION     : +${AXIS[upAx]} is UP (head at high ${AXIS[upAx]}, feet spread out at low ${AXIS[upAx]}) — glTF Y-up style`
    : `ORIENTATION     : +${AXIS[upAx]} is DOWN (feet at high ${AXIS[upAx]}) — OpenCV Y-down style, NOT flipped by fal`,
);

// --- do metadata.keypoints_3d share this frame? --------------------------------------------
const person = sam.metadata_raw?.people?.[0];
const names = sam.metadata_raw?.keypoint_names ?? [];
console.log('\n--- metadata.keypoints_3d frame test ---');

if (!person?.keypoints_3d || person.keypoints_3d.length === 0) {
  console.log('no keypoints_3d in the response (was include_3d_keypoints false? that only affects');
  console.log('the GLB, but this field may also be gated). Stage 4 will fall back to AABB axes.');
} else {
  const raw: Vec3[] = person.keypoints_3d.map((k) => [k[0]!, k[1]!, k[2]!]);
  const t = person.pred_cam_t ?? [0, 0, 0];
  const shifted: Vec3[] = raw.map((k) => [k[0] + (t[0] ?? 0), k[1] + (t[1] ?? 0), k[2] + (t[2] ?? 0)]);

  const rawBox = boxOf(raw);
  const fRaw = fractionInside(raw, box.min, box.max);
  const fShift = fractionInside(shifted, box.min, box.max);

  console.log(`keypoints       : ${raw.length}  (names available: ${names.length})`);
  console.log(`raw extent      : ${AXIS.map((n, a) => `${n}=${(rawBox.max[a]! - rawBox.min[a]!).toFixed(3)}`).join('  ')}`);
  console.log(`pred_cam_t      : [${t.map((v) => v.toFixed(3)).join(', ')}]`);
  console.log(`inside mesh bbox: raw ${(fRaw * 100).toFixed(0)}%   raw+pred_cam_t ${(fShift * 100).toFixed(0)}%`);

  if (fRaw > 0.9 && fRaw >= fShift) {
    console.log('VERDICT         : keypoints_3d are ALREADY in the GLB frame — use them as-is.');
  } else if (fShift > 0.9) {
    console.log('VERDICT         : keypoints_3d need pred_cam_t ADDED to match the GLB frame.');
  } else {
    console.log('VERDICT         : ** NEITHER fits ** (FM-02). keypoints and mesh are in different');
    console.log('                  frames. Stage 4 must fall back to AABB axes — do not use keypoints.');
  }

  for (const want of ['left-shoulder', 'right-shoulder', 'left-hip', 'right-hip', 'nose']) {
    const i = names.indexOf(want);
    if (i >= 0 && raw[i]) {
      console.log(`  ${want.padEnd(15)} raw [${raw[i]!.map((v) => v.toFixed(3)).join(', ')}]`);
    } else {
      console.log(`  ${want.padEnd(15)} NOT FOUND in keypoint_names`);
    }
  }
}

console.log('\n--- what stage 4 will do with this ---');
console.log(`  up axis    = ${AXIS[upAx]}`);
const rest = [0, 1, 2].filter((a) => a !== upAx).sort((x, y) => box.extent[y]! - box.extent[x]!);
console.log(`  width axis = ${AXIS[rest[0]!]}   (larger remaining extent = shoulder span)`);
console.log(`  depth axis = ${AXIS[rest[1]!]}   (smaller remaining extent = body thickness)`);
console.log('='.repeat(74));
console.log(`(artifact: ${artifactPath(args.subject, ARTIFACT.sam3d)})`);
