/**
 * GLB loading and construction of the anatomical measurement frame.
 *
 * @gltf-transform/core's NodeIO is pure Node (no DOM, one transitive dependency). Its accessor
 * arrays are in PRIMITIVE-LOCAL space, so node world matrices must be applied by hand — skipping
 * that silently slices the wrong plane on any model whose root node carries a scale or rotation.
 */

import { NodeIO } from '@gltf-transform/core';
import type { Vec2, Vec3 } from '../types.ts';
import type { MeshArrays } from './slice.ts';

export interface MeshData extends MeshArrays {
  vertexCount: number;
  triangleCount: number;
}

export interface Aabb {
  min: Vec3;
  max: Vec3;
  extent: Vec3;
}

const TRIANGLES = 4;

export async function loadGlbMesh(path: string): Promise<MeshData> {
  const doc = await new NodeIO().read(path);
  const root = doc.getRoot();
  const scene = root.getDefaultScene() ?? root.listScenes()[0];
  if (!scene) throw new Error(`GLB has no scene: ${path}`);

  const nodes: ReturnType<typeof root.listNodes> = [];
  for (const child of scene.listChildren()) child.traverse((n) => nodes.push(n));

  const positions: number[] = [];
  const indices: number[] = [];

  for (const node of nodes) {
    const mesh = node.getMesh();
    if (!mesh) continue;
    const m = node.getWorldMatrix();

    for (const prim of mesh.listPrimitives()) {
      if (prim.getMode() !== TRIANGLES) continue;
      const posAcc = prim.getAttribute('POSITION');
      if (!posAcc) continue;

      const src = posAcc.getArray();
      if (!src) continue;
      const count = posAcc.getCount();
      const base = positions.length / 3;

      for (let i = 0; i < count; i++) {
        const x = src[i * 3]!;
        const y = src[i * 3 + 1]!;
        const z = src[i * 3 + 2]!;
        // glTF matrices are column-major.
        positions.push(
          m[0]! * x + m[4]! * y + m[8]! * z + m[12]!,
          m[1]! * x + m[5]! * y + m[9]! * z + m[13]!,
          m[2]! * x + m[6]! * y + m[10]! * z + m[14]!,
        );
      }

      const idxAcc = prim.getIndices();
      if (idxAcc) {
        const ia = idxAcc.getArray();
        if (!ia) continue;
        for (let i = 0; i < ia.length; i++) indices.push(base + ia[i]!);
      } else {
        for (let i = 0; i < count; i++) indices.push(base + i);
      }
    }
  }

  if (positions.length === 0) throw new Error(`GLB contained no triangle geometry: ${path}`);

  return {
    positions: new Float32Array(positions),
    indices: new Uint32Array(indices),
    vertexCount: positions.length / 3,
    triangleCount: indices.length / 3,
  };
}

export function aabb(mesh: MeshArrays): Aabb {
  const p = mesh.positions;
  const min: Vec3 = [Infinity, Infinity, Infinity];
  const max: Vec3 = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < p.length; i += 3) {
    for (let a = 0; a < 3; a++) {
      const v = p[i + a]!;
      if (v < min[a]!) min[a] = v;
      if (v > max[a]!) max[a] = v;
    }
  }
  return { min, max, extent: [max[0] - min[0], max[1] - min[1], max[2] - min[2]] };
}

// --- small vec3 helpers -----------------------------------------------------

const sub = (a: Vec3, b: Vec3): Vec3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const dot = (a: Vec3, b: Vec3): number => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a: Vec3, b: Vec3): Vec3 => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
];
const len = (a: Vec3): number => Math.hypot(a[0], a[1], a[2]);
const norm = (a: Vec3): Vec3 => {
  const l = len(a);
  if (l < 1e-12) throw new Error('cannot normalise a zero-length vector');
  return [a[0] / l, a[1] / l, a[2] / l];
};
const scale3 = (a: Vec3, s: number): Vec3 => [a[0] * s, a[1] * s, a[2] * s];
export const mid = (a: Vec3, b: Vec3): Vec3 => [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2];

/**
 * Orthonormal anatomical frame.
 *   ey = torso axis, hip-mid -> shoulder-mid (local "up")
 *   ex = lateral (left/right), orthogonalised against ey -> "width"
 *   ez = ex x ey, sign-corrected so +Z is ANTERIOR (front, camera-facing) -> "depth"
 * `origin` is the hip midpoint, so local y = 0 at the hips.
 */
export interface Frame {
  origin: Vec3;
  ex: Vec3;
  ey: Vec3;
  ez: Vec3;
  torsoSpan: number;
  source: 'keypoints' | 'aabb';
  anteriorSource: 'nose-vs-ears' | 'feet-heuristic';
  anteriorSeparationM: number;
}

export function buildFrameFromKeypoints(k: {
  hipMid: Vec3;
  shoulderMid: Vec3;
  shoulderL: Vec3;
  shoulderR: Vec3;
  nose?: Vec3;
  earMid?: Vec3;
}): Frame {
  const axis = sub(k.shoulderMid, k.hipMid);
  const torsoSpan = len(axis);
  const ey = norm(axis);

  const lateralRaw = sub(k.shoulderL, k.shoulderR);
  const ex = norm(sub(lateralRaw, scale3(ey, dot(lateralRaw, ey))));
  let ez = norm(cross(ex, ey));

  // Fix the anterior sign. The nose is decisively in front of the ear midpoint (FM-16).
  let anteriorSource: Frame['anteriorSource'] = 'nose-vs-ears';
  let sep = 0;
  if (k.nose && k.earMid) {
    const facing = sub(k.nose, k.earMid);
    sep = Math.abs(dot(facing, ez));
    if (dot(facing, ez) < 0) ez = scale3(ez, -1);
  } else {
    anteriorSource = 'feet-heuristic';
  }

  return { origin: k.hipMid, ex, ey, ez, torsoSpan, source: 'keypoints', anteriorSource, anteriorSeparationM: sep };
}

/**
 * Fallback frame when keypoints are unavailable or turn out not to share the mesh's coordinate
 * frame. Uses the AABB: for a standing human the tallest extent is the body axis, and of the
 * remaining two the wider is shoulder span (~0.45 m) versus body depth (~0.25 m).
 *
 * Anterior sign comes from the feet: toes extend forward much further than heels extend back, so
 * the foot centroid sits anterior to the whole-body centroid.
 */
export function buildFrameFromAabb(mesh: MeshArrays): Frame {
  const box = aabb(mesh);
  const order = [0, 1, 2].sort((a, b) => box.extent[b]! - box.extent[a]!);
  const upAx = order[0]!;
  const [wAx, dAx] = box.extent[order[1]!]! >= box.extent[order[2]!]!
    ? [order[1]!, order[2]!]
    : [order[2]!, order[1]!];

  const unit = (a: number): Vec3 => {
    const v: Vec3 = [0, 0, 0];
    v[a] = 1;
    return v;
  };
  const ey = unit(upAx);
  const ex = unit(wAx);
  let ez = norm(cross(ex, ey));

  // Feet heuristic for the anterior direction.
  const p = mesh.positions;
  const lo = box.min[upAx]!;
  const cutoff = lo + box.extent[upAx]! * 0.04;
  let footSum = 0;
  let footN = 0;
  let allSum = 0;
  let allN = 0;
  for (let i = 0; i < p.length; i += 3) {
    const d = p[i + dAx]!;
    allSum += d;
    allN++;
    if (p[i + upAx]! <= cutoff) {
      footSum += d;
      footN++;
    }
  }
  const sep = footN > 0 && allN > 0 ? footSum / footN - allSum / allN : 0;
  if (sep * ez[dAx]! < 0) ez = scale3(ez, -1);

  const originArr: Vec3 = [0, 0, 0];
  originArr[upAx] = lo + box.extent[upAx]! * 0.47; // approximate hip height on a standing figure
  originArr[wAx] = (box.min[wAx]! + box.max[wAx]!) / 2;
  originArr[dAx] = (box.min[dAx]! + box.max[dAx]!) / 2;

  return {
    origin: originArr,
    ex,
    ey,
    ez,
    torsoSpan: box.extent[upAx]! * 0.29, // rough hip->shoulder span as a fraction of stature
    source: 'aabb',
    anteriorSource: 'feet-heuristic',
    anteriorSeparationM: Math.abs(sep),
  };
}

/**
 * Rewrite every vertex into the measurement frame, so that afterwards
 * x = width, y = torso axis, z = anterior depth. Optionally applies a uniform metric scale.
 */
export function toMeasurementFrame(mesh: MeshData, f: Frame, scale = 1): MeshData {
  const src = mesh.positions;
  const out = new Float32Array(src.length);
  for (let i = 0; i < src.length; i += 3) {
    const r: Vec3 = [src[i]! - f.origin[0], src[i + 1]! - f.origin[1], src[i + 2]! - f.origin[2]];
    out[i] = dot(r, f.ex) * scale;
    out[i + 1] = dot(r, f.ey) * scale;
    out[i + 2] = dot(r, f.ez) * scale;
  }
  return { ...mesh, positions: out };
}

/** Project a world-space point into the measurement frame. */
export function pointToFrame(pt: Vec3, f: Frame, scale = 1): Vec3 {
  const r = sub(pt, f.origin);
  return [dot(r, f.ex) * scale, dot(r, f.ey) * scale, dot(r, f.ez) * scale];
}

/** Look up an MHR keypoint by name. Names come from fal's `metadata.keypoint_names`. */
export function keypointByName(names: string[], kps: number[][], name: string): Vec3 | undefined {
  const i = names.indexOf(name);
  if (i < 0) return undefined;
  const k = kps[i];
  if (!k || k.length < 3) return undefined;
  return [k[0]!, k[1]!, k[2]!];
}

/**
 * Extent of the mesh along the frame's up axis — the stature proxy.
 *
 * Call this on a mesh in its ORIGINAL coordinates, together with the frame derived from it. Once
 * a mesh has been through `toMeasurementFrame` its up axis is local Y and `f.ey` no longer
 * applies; use `localUpExtent` instead. (Passing a transformed mesh here silently measures
 * whichever world axis `f.ey` happens to point along, which yields a plausible wrong number.)
 */
export function statureAlong(mesh: MeshData, f: Frame): number {
  const p = mesh.positions;
  let lo = Infinity;
  let hi = -Infinity;
  for (let i = 0; i < p.length; i += 3) {
    const r: Vec3 = [p[i]! - f.origin[0], p[i + 1]! - f.origin[1], p[i + 2]! - f.origin[2]];
    const y = dot(r, f.ey);
    if (y < lo) lo = y;
    if (y > hi) hi = y;
  }
  return hi - lo;
}

/** Extent along local Y, for a mesh already transformed by `toMeasurementFrame`. */
export function localUpExtent(mesh: MeshArrays): number {
  const p = mesh.positions;
  let lo = Infinity;
  let hi = -Infinity;
  for (let i = 1; i < p.length; i += 3) {
    const v = p[i]!;
    if (v < lo) lo = v;
    if (v > hi) hi = v;
  }
  return hi - lo;
}

export const vec = { sub, dot, cross, len, norm, scale3, mid };
export type { Vec2, Vec3 };
