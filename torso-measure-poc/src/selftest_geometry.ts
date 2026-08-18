/**
 * Self-test for the slicing / hull / component-picking math, using synthetic meshes whose true
 * dimensions are known analytically.
 *
 * Worth running before spending money on a fal.ai call: it isolates the geometry from every
 * external dependency, so a failure here is unambiguously our bug rather than a bad reconstruction.
 *
 *   node src/selftest_geometry.ts
 */

import { aabb, buildFrameFromAabb, localUpExtent, statureAlong, toMeasurementFrame, type MeshData } from './geometry/glb.ts';
import { clusterSegments, contourPerimeter, extentsOf, hullPerimeter, pickTorso, sliceAtY } from './geometry/slice.ts';
import { ramanujan2 } from './geometry/hull.ts';

let failures = 0;

function check(label: string, actual: number, expected: number, tolerance: number): void {
  const delta = Math.abs(actual - expected);
  const ok = delta <= tolerance;
  if (!ok) failures++;
  console.log(
    `  ${ok ? 'PASS' : 'FAIL'}  ${label.padEnd(38)} got ${actual.toFixed(5)}  want ${expected.toFixed(5)}  (+/-${tolerance})`,
  );
}

/**
 * An open elliptical cylinder aligned to the local frame: x = width (semi-axis a),
 * y = up, z = depth (semi-axis b). Optionally offset laterally, to fake an arm.
 */
function ellipticalCylinder(a: number, b: number, yLo: number, yHi: number, segments = 128, xOffset = 0): MeshData {
  const positions: number[] = [];
  const indices: number[] = [];
  for (let i = 0; i < segments; i++) {
    const th = (i / segments) * Math.PI * 2;
    const x = xOffset + a * Math.cos(th);
    const z = b * Math.sin(th);
    positions.push(x, yLo, z, x, yHi, z);
  }
  for (let i = 0; i < segments; i++) {
    const c = i * 2;
    const n = ((i + 1) % segments) * 2;
    indices.push(c, n, c + 1, n, n + 1, c + 1);
  }
  return {
    positions: new Float32Array(positions),
    indices: new Uint32Array(indices),
    vertexCount: positions.length / 3,
    triangleCount: indices.length / 3,
  };
}

function merge(...meshes: MeshData[]): MeshData {
  const positions: number[] = [];
  const indices: number[] = [];
  let base = 0;
  for (const m of meshes) {
    positions.push(...m.positions);
    for (const i of m.indices) indices.push(base + i);
    base += m.vertexCount;
  }
  return {
    positions: new Float32Array(positions),
    indices: new Uint32Array(indices),
    vertexCount: positions.length / 3,
    triangleCount: indices.length / 3,
  };
}

// --- 1. a single elliptical torso ------------------------------------------------------------
console.log('\n[1] elliptical cylinder, semi-axes a=0.18 (width) b=0.12 (depth)');
{
  const A = 0.18;
  const B = 0.12;
  const mesh = ellipticalCylinder(A, B, -0.5, 0.5);
  const segs = sliceAtY(mesh, 0);
  const e = extentsOf(segs);

  // Each side quad is 2 triangles and both straddle the mid-height plane, so 128 quads -> 256
  // segments. The perimeter check below is what proves they tile the ellipse without overlap.
  check('slice produced segments', segs.length, 256, 1);
  check('width', e.width, 2 * A, 1e-4);
  check('depth', e.depth, 2 * B, 1e-4);
  // A 128-gon inscribed in the ellipse is marginally shorter than the true perimeter.
  check('hull perimeter ~ Ramanujan II', hullPerimeter(segs), ramanujan2(A, B), 5e-4);
  check('contour perimeter ~ hull (convex shape)', contourPerimeter(segs), hullPerimeter(segs), 1e-6);
}

// --- 2. torso + two arms: the component-picking problem --------------------------------------
console.log('\n[2] torso + two arms (the chest-height failure mode, FM-04)');
{
  const A = 0.18;
  const B = 0.12;
  const torso = ellipticalCylinder(A, B, -0.5, 0.5, 128, 0);
  const armL = ellipticalCylinder(0.05, 0.05, -0.5, 0.5, 48, 0.32);
  const armR = ellipticalCylinder(0.05, 0.05, -0.5, 0.5, 48, -0.32);
  const mesh = merge(torso, armL, armR);

  const segs = sliceAtY(mesh, 0);
  const clusters = clusterSegments(segs);
  const naive = extentsOf(segs);
  const { cluster, reason } = pickTorso(clusters);
  const picked = extentsOf(cluster);

  check('components found', clusters.length, 3, 0);
  console.log(`        component kept: ${reason}`);
  // Measuring the union spans arm-tip to arm-tip: 0.32 + 0.05 each side = 0.74 m.
  check('naive union width (the bug)', naive.width, 0.74, 1e-3);
  check('torso width after picking', picked.width, 2 * A, 1e-4);
  check('torso depth after picking', picked.depth, 2 * B, 1e-4);
  check('hull of picked torso', hullPerimeter(cluster), ramanujan2(A, B), 5e-4);
}

// --- 3. AABB frame inference + isotropic height scaling --------------------------------------
console.log('\n[3] AABB frame inference and height scaling');
{
  // Build a body-like shape in a Z-up frame with an arbitrary origin, then let the code find it.
  const A = 0.20;
  const B = 0.13;
  const H = 1.70;
  const raw = ellipticalCylinder(A, B, 0, H);
  // Rotate x,y,z -> x,z,y so "up" is the Z axis, and shift away from the origin.
  const p = raw.positions;
  const rot = new Float32Array(p.length);
  for (let i = 0; i < p.length; i += 3) {
    rot[i] = p[i]! + 3.0;
    rot[i + 1] = p[i + 2]! - 1.5;
    rot[i + 2] = p[i + 1]! + 7.0;
  }
  const mesh: MeshData = { ...raw, positions: rot };

  const box = aabb(mesh);
  check('raw extent along true up (Z)', box.extent[2]!, H, 1e-3);

  const frame = buildFrameFromAabb(mesh);
  const stature = statureAlong(mesh, frame);
  check('statureAlong finds the body axis', stature, H, 1e-3);

  const targetCm = 183;
  const scale = targetCm / 100 / stature;
  const scaled = toMeasurementFrame(mesh, frame, scale);
  // After toMeasurementFrame the up axis is local Y — use localUpExtent, not statureAlong.
  check('scaled stature == entered height', localUpExtent(scaled), targetCm / 100, 1e-3);

  // Isotropic scaling preserves every ratio - a units fix, not an accuracy fix.
  const segs = sliceAtY(scaled, 0);
  if (segs.length > 0) {
    const e = extentsOf(segs);
    check('width/depth ratio survives scaling', e.width / e.depth, A / B, 1e-3);
  }
}

// --- 4. degenerate inputs --------------------------------------------------------------------
console.log('\n[4] degenerate inputs return empty rather than throwing');
{
  const mesh = ellipticalCylinder(0.18, 0.12, -0.5, 0.5);
  check('slice above the mesh is empty', sliceAtY(mesh, 99).length, 0, 0);
  check('slice below the mesh is empty', sliceAtY(mesh, -99).length, 0, 0);
  check('extents of nothing is zero', extentsOf([]).width, 0, 0);
  check('hull of nothing is zero', hullPerimeter([]), 0, 0);
  check('clusters of nothing is zero', clusterSegments([]).length, 0, 0);
}

console.log(failures === 0 ? '\nSUCCESS — all geometry checks passed\n' : `\nFAILED — ${failures} check(s) failed\n`);
process.exit(failures === 0 ? 0 : 1);
