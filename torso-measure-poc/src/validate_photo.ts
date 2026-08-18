/**
 * Go/no-go check on a photo BEFORE spending a fal.ai call on it.
 *
 * Reads the stage 1 artifact and applies the photo-protocol requirements. Run stage 1 first.
 */

import { ARTIFACT, parseCli } from './config.ts';
import { readArtifact } from './artifacts.ts';
import type { LandmarksArtifact } from './types.ts';

const args = parseCli();
const lm = readArtifact<LandmarksArtifact>(args.subject, ARTIFACT.landmarks);

if (!lm) {
  console.error(`No usable ${ARTIFACT.landmarks} for subject "${args.subject}".`);
  console.error('Run stage 1 first:');
  console.error(`  .venv-pose/bin/python python/pose_landmarks.py --image <photo> --subject ${args.subject}`);
  process.exit(1);
}

const problems: string[] = [];
const notes: string[] = [];

if (lm.num_poses !== 1) problems.push(`${lm.num_poses} people detected — the photo must contain exactly one person`);

const vis = (i: number): number => lm.landmarks_normalized[i]?.visibility ?? 0;
for (const [i, name] of [
  [11, 'left shoulder'],
  [12, 'right shoulder'],
  [23, 'left hip'],
  [24, 'right hip'],
] as const) {
  if (vis(i) < 0.7) problems.push(`${name} visibility ${vis(i).toFixed(2)} < 0.70 — torso anchors unreliable`);
}

const ys = lm.landmarks_normalized.map((l) => l.y);
const top = Math.min(...ys);
const bot = Math.max(...ys);
if (top < 0.02) problems.push('subject touches the top of frame — head may be cropped (FM-20)');
if (bot > 0.98) problems.push('subject touches the bottom of frame — feet may be cropped (FM-20)');
if (bot - top < 0.55) notes.push(`subject occupies only ${((bot - top) * 100).toFixed(0)}% of frame height — move closer or crop less`);

for (const f of lm.flags) {
  if (f.severity === 'fatal') problems.push(`[${f.code}] ${f.message}`);
  else notes.push(`[${f.code}] ${f.message}`);
}

const aspect = lm.image.width / lm.image.height;
if (aspect > 1.0) notes.push(`landscape photo (${lm.image.width}x${lm.image.height}) — portrait framing gives more body pixels`);

console.log(`photo      : ${lm.image.path}  (${lm.image.width}x${lm.image.height})`);
console.log(`poses      : ${lm.num_poses}`);
console.log(`body height: ${((bot - top) * 100).toFixed(0)}% of frame`);
console.log(`torso span : ${lm.derived.torso_span_px.toFixed(0)} px`);

for (const n of notes) console.log(`  note    : ${n}`);
for (const p of problems) console.log(`  PROBLEM : ${p}`);

if (problems.length > 0) {
  console.log('\nNOT SUITABLE — fix the above before spending a fal.ai call.');
  process.exit(1);
}
console.log('\nOK — suitable for stage 2.');
