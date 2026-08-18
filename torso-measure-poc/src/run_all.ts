/**
 * Run all four stages in order.
 *
 * Never aborts on a stage failure: it records what failed and lets stage 4 degrade to
 * "mesh-only" / "depth-only" and still emit numbers. Only stage 2 is genuinely required.
 */

import { spawnSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { ARTIFACT, parseCli, PATHS } from './config.ts';
import { artifactPath, readArtifact } from './artifacts.ts';
import { runSam3d } from './stage02_sam3d.ts';
import { report, runMeasure } from './stage04_measure.ts';
import type { LandmarksArtifact } from './types.ts';

const args = parseCli();
if (args.heightCm === undefined) {
  console.error('need --height-cm <stature in cm>');
  process.exit(1);
}

const POSE_PY = path.join(PATHS.root, '.venv-pose', 'bin', 'python');
const DEPTH_PY = path.join(PATHS.root, '.venv-depth', 'bin', 'python');

function runPython(bin: string, script: string, argv: string[], label: string): boolean {
  if (!fs.existsSync(bin)) {
    console.log(`\n[${label}] SKIPPED — ${path.relative(PATHS.root, bin)} not found (see README setup)`);
    return false;
  }
  console.log(`\n[${label}] ${path.relative(PATHS.root, bin)} ${script} ${argv.join(' ')}`);
  const r = spawnSync(bin, [path.join(PATHS.root, 'python', script), ...argv], {
    stdio: 'inherit',
    cwd: PATHS.root,
  });
  if (r.status !== 0) console.log(`[${label}] FAILED (exit ${r.status}) — continuing so later stages can degrade`);
  return r.status === 0;
}

// ---- stage 1 ---------------------------------------------------------------------------------
const photoArg = args.photo ? path.resolve(PATHS.root, args.photo) : null;
if (photoArg && !fs.existsSync(photoArg)) {
  console.error(`photo not found: ${photoArg}`);
  process.exit(1);
}

const s1 = ['--subject', args.subject, ...(photoArg ? ['--image', photoArg] : []), ...(args.force ? ['--force'] : [])];
runPython(POSE_PY, 'pose_landmarks.py', s1, 'stage 1 · pose');

// ---- stage 2 ---------------------------------------------------------------------------------
const lm = readArtifact<LandmarksArtifact>(args.subject, ARTIFACT.landmarks);
const photo = photoArg ?? (lm ? path.resolve(PATHS.root, lm.image.path) : null);
if (!photo) {
  console.error('\nno photo available for stage 2 — pass --photo');
  process.exit(1);
}

console.log('\n[stage 2 · sam3d]');
try {
  await runSam3d({ photoPath: photo, subject: args.subject, force: args.force });
} catch (err) {
  console.log(`[stage 2] FAILED: ${(err as Error).message}`);
  console.log('[stage 2] the mesh is required — stage 4 cannot produce measurements without it.');
  process.exit(1);
}

// ---- stage 3 ---------------------------------------------------------------------------------
runPython(
  DEPTH_PY,
  'depth_pro_run.py',
  ['--subject', args.subject, ...(args.force ? ['--force'] : [])],
  'stage 3 · depth',
);

// ---- stage 4 ---------------------------------------------------------------------------------
console.log('\n[stage 4 · measure]');
const result = await runMeasure({
  subject: args.subject,
  heightCm: args.heightCm,
  chestBand: args.chestBand,
  waistBand: args.waistBand,
  force: args.force,
});
report(result);
console.log(`\nwrote ${artifactPath(args.subject, ARTIFACT.measurements)}`);
