/**
 * Diff measured numbers against hand-entered tape-measure numbers.
 *
 * Ground truth is read from ground_truth/<subject>.json when present, else from the
 * `ground_truth_tape` block inside 04_measurements.json.
 *
 * THE PRIMARY DECISION is not absolute accuracy — it is whether the measured value beats the
 * assumption it replaces. The production app is choosing between two estimators.
 */

import fs from 'node:fs';
import path from 'node:path';
import { ARTIFACT, parseCli, PATHS } from './config.ts';
import { artifactPath } from './artifacts.ts';
import type { MeasurementsArtifact } from './types.ts';

const args = parseCli();
const measPath = artifactPath(args.subject, ARTIFACT.measurements);

if (!fs.existsSync(measPath)) {
  console.error(`No ${ARTIFACT.measurements} for subject "${args.subject}". Run stage 4 first:`);
  console.error(`  npm run stage4 -- --subject ${args.subject} --height-cm <height>`);
  process.exit(1);
}

const a = JSON.parse(fs.readFileSync(measPath, 'utf8')) as MeasurementsArtifact;
if (!a.ok) {
  // Distinguish "never ran" from "ran and failed" — the file is here, it just did not succeed.
  console.error(`${ARTIFACT.measurements} exists but stage 4 did not succeed:`);
  console.error(`  ${a.error ?? '(no error recorded)'}`);
  if (a.inputs?.missing_stages?.length) console.error(`  missing stages: ${a.inputs.missing_stages.join(', ')}`);
  for (const f of a.flags ?? []) console.error(`  [${f.code}] ${f.severity.toUpperCase()}: ${f.message}`);
  process.exit(1);
}

const gtPath = path.join(PATHS.groundTruth, `${args.subject}.json`);
let gt: Record<string, unknown> = a.ground_truth_tape;
if (fs.existsSync(gtPath)) {
  gt = { ...gt, ...(JSON.parse(fs.readFileSync(gtPath, 'utf8')) as Record<string, unknown>) };
  console.log(`ground truth: ${path.relative(PATHS.root, gtPath)}`);
} else {
  console.log(`ground truth: embedded block in ${ARTIFACT.measurements} (no ${path.relative(PATHS.root, gtPath)})`);
}

const num = (v: unknown): number | null => (typeof v === 'number' && Number.isFinite(v) ? v : null);
const cell = (v: number | null, d = 1): string => (v === null ? '    — ' : v.toFixed(d).padStart(6));

interface Row {
  label: string;
  measured: number | null;
  tape: number | null;
  baseline: number | null;
}

const rows: Row[] = [];
for (const site of ['chest', 'waist'] as const) {
  const m = a.measurements[site].mesh;
  const L = a.legacy_ratio_comparison;
  rows.push({
    label: `${site} width`,
    measured: m?.width_cm ?? null,
    tape: num(gt[`${site}_width_cm`]),
    baseline: site === 'chest' ? L.chest_width_assumed_cm : L.waist_width_assumed_cm,
  });
  rows.push({ label: `${site} depth`, measured: m?.depth_cm ?? null, tape: num(gt[`${site}_depth_cm`]), baseline: null });
  rows.push({
    label: `${site} circumf. (hull)`,
    measured: m?.circumference_hull_cm ?? null,
    tape: num(gt[`${site}_circumference_cm`]),
    baseline: null,
  });
}

console.log(`subject     : ${args.subject}   height ${a.inputs.user_height_cm} cm   source ${a.source}\n`);
console.log('quantity                measured    tape    delta  |  baseline   b-delta   verdict');
console.log('-'.repeat(80));

let compared = 0;
let beats = 0;
let within = 0;

for (const r of rows) {
  const delta = r.measured !== null && r.tape !== null ? r.measured - r.tape : null;
  const bDelta = r.baseline !== null && r.tape !== null ? r.baseline - r.tape : null;

  let verdict = '';
  if (delta !== null) {
    compared++;
    // Secondary bar: within max(3.0 cm, 4%).
    const tol = Math.max(3.0, Math.abs(r.tape!) * 0.04);
    if (Math.abs(delta) <= tol) within++;
    if (bDelta !== null) {
      if (Math.abs(delta) < Math.abs(bDelta)) {
        beats++;
        verdict = 'BEATS baseline';
      } else {
        verdict = 'worse than baseline';
      }
    } else {
      verdict = Math.abs(delta) <= tol ? 'within tolerance' : 'outside tolerance';
    }
  } else if (r.tape === null) {
    verdict = 'no tape value';
  }

  console.log(
    `${r.label.padEnd(22)} ${cell(r.measured)}  ${cell(r.tape)}  ${cell(delta)}  |  ${cell(r.baseline)}  ${cell(bDelta)}   ${verdict}`,
  );
}

console.log('-'.repeat(80));

if (compared === 0) {
  console.log('\nNo tape numbers entered yet. Fill in ground_truth/<subject>.json — see docs/TAPE_PROTOCOL.md.');
  console.log('Template:');
  console.log(
    JSON.stringify(
      {
        chest_width_cm: null,
        chest_depth_cm: null,
        chest_circumference_cm: null,
        waist_width_cm: null,
        waist_depth_cm: null,
        waist_circumference_cm: null,
        waist_convention: 'natural-indentation | omphalion',
        notes: '',
      },
      null,
      2,
    ),
  );
  process.exit(0);
}

console.log(`\ncompared        : ${compared}`);
console.log(`within tolerance: ${within}/${compared}   (bar: max(3.0 cm, 4%))`);
console.log(`beats baseline  : ${beats}/${rows.filter((r) => r.baseline !== null && r.tape !== null).length}   <-- THE PRIMARY DECISION`);

if (a.warnings.length > 0) {
  console.log('\nCaveats carried from stage 4:');
  for (const w of a.warnings) console.log(`  - ${w}`);
}
console.log(
  '\nReminder: n=1 caps the verdict at CASE_STUDY_POSITIVE. APPROACH_VALIDATED needs >= 3 subjects\n' +
    'of visibly different build — otherwise you cannot separate "the method works" from "0.85 happens\n' +
    'to be wrong for this person in the direction the mesh happens to err".',
);
