/** Paths and CLI parsing. Zero dependencies — node:util.parseArgs is built in. */

import { parseArgs } from 'node:util';
import { fileURLToPath } from 'node:url';
import path from 'node:path';

export const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');

export const PATHS = {
  root: ROOT,
  out: path.join(ROOT, 'out'),
  photos: path.join(ROOT, 'data', 'photos'),
  groundTruth: path.join(ROOT, 'ground_truth'),
  vendor: path.join(ROOT, 'vendor'),
} as const;

export const ARTIFACT = {
  landmarks: '01_landmarks.json',
  mask: '01_mask.png',
  sam3d: '02_sam3d.json',
  mesh: '02_mesh.glb',
  viz: '02_viz.png',
  depth: '03_depth.json',
  depthNpy: '03_depth.npy',
  measurements: '04_measurements.json',
} as const;

export const FAL_ENDPOINT = 'fal-ai/sam-3/3d-body';

/**
 * The assumption this prototype exists to test, transcribed from the production app.
 * chest width = 0.85 x shoulder width; waist width = hip width.
 */
export const LEGACY_RATIOS = { chestWidthFromShoulder: 0.85, waistWidthFromHip: 1.0 } as const;

export interface CommonArgs {
  subject: string;
  photo?: string;
  heightCm?: number;
  force: boolean;
  chestBand?: [number, number];
  waistBand?: [number, number];
}

function parseBand(v: string | undefined, name: string): [number, number] | undefined {
  if (!v) return undefined;
  const parts = v.split(',').map((s) => Number(s.trim()));
  if (parts.length !== 2 || parts.some((n) => !Number.isFinite(n))) {
    throw new Error(`--${name} must look like "0.10,0.35"`);
  }
  const [lo, hi] = parts as [number, number];
  if (!(lo < hi)) throw new Error(`--${name}: lo must be < hi`);
  return [lo, hi];
}

export function parseCli(argv: string[] = process.argv.slice(2)): CommonArgs {
  const { values } = parseArgs({
    args: argv,
    allowPositionals: false,
    options: {
      subject: { type: 'string' },
      photo: { type: 'string' },
      'height-cm': { type: 'string' },
      'chest-band': { type: 'string' },
      'waist-band': { type: 'string' },
      force: { type: 'boolean', default: false },
    },
  });

  const heightRaw = values['height-cm'];
  const heightCm = heightRaw === undefined ? undefined : Number(heightRaw);
  if (heightCm !== undefined && (!Number.isFinite(heightCm) || heightCm < 80 || heightCm > 250)) {
    throw new Error(`--height-cm must be a plausible stature in cm (80-250), got "${heightRaw}"`);
  }

  return {
    subject: values.subject ?? 'default',
    photo: values.photo,
    heightCm,
    force: values.force ?? false,
    chestBand: parseBand(values['chest-band'], 'chest-band'),
    waistBand: parseBand(values['waist-band'], 'waist-band'),
  };
}
