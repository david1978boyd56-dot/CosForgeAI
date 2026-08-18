/**
 * Triangle-mesh cross-sectioning.
 *
 * All functions here operate on a mesh ALREADY transformed into the measurement frame
 * (see geometry/glb.ts `toMeasurementFrame`), where:
 *   local Y = torso axis (hip-mid -> shoulder-mid), so slicing planes are y = const
 *   local X = lateral (left/right)  -> "width"
 *   local Z = anterior/posterior    -> "depth", +Z is ANTERIOR (front, camera-facing)
 *
 * Slicing in this frame rather than with a world-horizontal plane is load-bearing: the SAM 3D
 * Body mesh is POSED, not T-posed, and a world-horizontal plane through a leaning torso yields an
 * oblique section that inflates width by 1/cos(theta) (FM-21).
 */

import type { Vec2 } from '../types.ts';
import { convexHull2D, polygonPerimeter } from './hull.ts';

/** A 2-D segment in (width, depth) coordinates, meters. */
export interface Seg2D {
  a: Vec2;
  b: Vec2;
}

export interface MeshArrays {
  positions: Float32Array;
  indices: Uint32Array;
}

/**
 * Intersect the mesh with the plane y = h.
 *
 * Standard signed-distance method: for each triangle, classify vertices by sign of (y - h). A
 * triangle that straddles the plane crosses exactly two edges; emit one segment joining those two
 * crossings, projected onto (x, z).
 *
 * Note there is deliberately NO loop stitching. The sum of these segments' lengths already IS the
 * contour perimeter, and the convex hull needs only an unordered point set, so ordering the loop
 * would be ~150 lines of code that buys nothing.
 */
export function sliceAtY(mesh: MeshArrays, h: number): Seg2D[] {
  const { positions: p, indices: idx } = mesh;
  const segs: Seg2D[] = [];
  const EPS = 1e-7;

  for (let t = 0; t < idx.length; t += 3) {
    const i0 = idx[t]! * 3;
    const i1 = idx[t + 1]! * 3;
    const i2 = idx[t + 2]! * 3;

    // Signed distance to the plane, snapped to avoid degenerate zero-length segments.
    let d0 = p[i0 + 1]! - h;
    let d1 = p[i1 + 1]! - h;
    let d2 = p[i2 + 1]! - h;
    if (Math.abs(d0) < EPS) d0 = 0;
    if (Math.abs(d1) < EPS) d1 = 0;
    if (Math.abs(d2) < EPS) d2 = 0;

    // Entirely on one side (or entirely in-plane) -> no crossing.
    if ((d0 > 0 && d1 > 0 && d2 > 0) || (d0 < 0 && d1 < 0 && d2 < 0)) continue;
    if (d0 === 0 && d1 === 0 && d2 === 0) continue;

    const hits: Vec2[] = [];
    edgeCross(p, i0, i1, d0, d1, hits);
    edgeCross(p, i1, i2, d1, d2, hits);
    edgeCross(p, i2, i0, d2, d0, hits);

    if (hits.length >= 2) {
      const a = hits[0]!;
      const b = hits[1]!;
      if (Math.hypot(b[0] - a[0], b[1] - a[1]) > EPS) segs.push({ a, b });
    }
  }
  return segs;
}

function edgeCross(p: Float32Array, ia: number, ib: number, da: number, db: number, out: Vec2[]): void {
  if (da === 0) {
    out.push([p[ia]!, p[ia + 2]!]);
    return;
  }
  // db === 0 is emitted when that edge is visited from its own side, avoiding duplicates.
  if (db === 0) return;
  if (da * db > 0) return;
  const t = da / (da - db);
  out.push([p[ia]! + t * (p[ib]! - p[ia]!), p[ia + 2]! + t * (p[ib + 2]! - p[ia + 2]!)]);
}

/**
 * Group segments into connected components by welding endpoints onto a grid.
 *
 * At chest height a horizontal plane cuts the torso AND both arms, giving 3 components. Measuring
 * the union of them would roughly double the reported width (FM-04).
 */
export function clusterSegments(segs: Seg2D[], weldTolM = 0.02): Seg2D[][] {
  if (segs.length === 0) return [];
  const parent = new Int32Array(segs.length).map((_, i) => i);
  const find = (x: number): number => {
    let r = x;
    while (parent[r] !== r) r = parent[r]!;
    while (parent[x] !== r) {
      const n = parent[x]!;
      parent[x] = r;
      x = n;
    }
    return r;
  };
  const union = (a: number, b: number): void => {
    const ra = find(a);
    const rb = find(b);
    if (ra !== rb) parent[rb] = ra;
  };

  // Bucket endpoints on a weld-sized grid; any two segments sharing a bucket are connected.
  const buckets = new Map<string, number[]>();
  const key = (v: Vec2): string => `${Math.round(v[0] / weldTolM)},${Math.round(v[1] / weldTolM)}`;
  segs.forEach((s, i) => {
    for (const v of [s.a, s.b]) {
      // Also probe neighbouring cells so points either side of a cell boundary still weld.
      const gx = Math.round(v[0] / weldTolM);
      const gy = Math.round(v[1] / weldTolM);
      for (let dx = -1; dx <= 1; dx++) {
        for (let dy = -1; dy <= 1; dy++) {
          const arr = buckets.get(`${gx + dx},${gy + dy}`);
          if (arr) for (const j of arr) union(i, j);
        }
      }
      const k = key(v);
      const arr = buckets.get(k);
      if (arr) arr.push(i);
      else buckets.set(k, [i]);
    }
  });

  const groups = new Map<number, Seg2D[]>();
  segs.forEach((s, i) => {
    const r = find(i);
    const g = groups.get(r);
    if (g) g.push(s);
    else groups.set(r, [s]);
  });
  return [...groups.values()];
}

export interface Extents {
  width: number;
  depth: number;
  minW: number;
  maxW: number;
  minD: number;
  maxD: number;
  centroid: Vec2;
}

export function extentsOf(segs: Seg2D[]): Extents {
  let minW = Infinity;
  let maxW = -Infinity;
  let minD = Infinity;
  let maxD = -Infinity;
  let sw = 0;
  let sd = 0;
  let n = 0;
  for (const s of segs) {
    for (const v of [s.a, s.b]) {
      if (v[0] < minW) minW = v[0];
      if (v[0] > maxW) maxW = v[0];
      if (v[1] < minD) minD = v[1];
      if (v[1] > maxD) maxD = v[1];
      sw += v[0];
      sd += v[1];
      n++;
    }
  }
  if (n === 0) return { width: 0, depth: 0, minW: 0, maxW: 0, minD: 0, maxD: 0, centroid: [0, 0] };
  return { width: maxW - minW, depth: maxD - minD, minW, maxW, minD, maxD, centroid: [sw / n, sd / n] };
}

/**
 * Pick the torso component: the one whose centroid is nearest the body midline (local x = 0,
 * which is the torso axis by construction of the measurement frame).
 *
 * Ties are broken toward the component with more segments, since an arm section is far smaller
 * than a torso section.
 */
export function pickTorso(clusters: Seg2D[][]): { cluster: Seg2D[]; index: number; reason: string } {
  if (clusters.length === 0) return { cluster: [], index: -1, reason: 'no-components' };
  if (clusters.length === 1) return { cluster: clusters[0]!, index: 0, reason: 'single-component' };

  let best = 0;
  let bestScore = Infinity;
  clusters.forEach((c, i) => {
    const e = extentsOf(c);
    // Distance of the component centroid from the midline, penalised for tiny components.
    const score = Math.abs(e.centroid[0]) - 0.001 * c.length;
    if (score < bestScore) {
      bestScore = score;
      best = i;
    }
  });
  return { cluster: clusters[best]!, index: best, reason: 'nearest-midline' };
}

/** Sum of raw segment lengths — this IS the contour perimeter, no ordering required. */
export function contourPerimeter(segs: Seg2D[]): number {
  let sum = 0;
  for (const s of segs) sum += Math.hypot(s.b[0] - s.a[0], s.b[1] - s.a[1]);
  return sum;
}

export function pointsOf(segs: Seg2D[]): Vec2[] {
  const out: Vec2[] = [];
  for (const s of segs) {
    out.push(s.a, s.b);
  }
  return out;
}

/**
 * Convex-hull perimeter — the accepted tape-measure proxy.
 *
 * GarmentCodeData (arXiv:2405.17609): "The convex hull of the intersection between the mesh and
 * the measurement plane (a planar polyline) provides the required circumference. This mimics a
 * tailor placing a tape measure around the body." A real tape bridges concavities (inter-breast
 * cleavage, armpit crease) rather than dipping into them, which the raw contour does not.
 */
export function hullPerimeter(segs: Seg2D[]): number {
  return polygonPerimeter(convexHull2D(pointsOf(segs)));
}
