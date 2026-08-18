/** 2-D convex hull, perimeters, and the ellipse-circumference fallback. */

import type { Vec2 } from '../types.ts';

/**
 * Andrew's monotone chain. Returns the hull in counter-clockwise order, without repeating the
 * first point. Returns the input (deduped) when fewer than 3 distinct points survive.
 */
export function convexHull2D(points: Vec2[]): Vec2[] {
  const pts = dedupe(points).sort((a, b) => (a[0] === b[0] ? a[1] - b[1] : a[0] - b[0]));
  if (pts.length < 3) return pts;

  const cross = (o: Vec2, a: Vec2, b: Vec2): number =>
    (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);

  const build = (src: Vec2[]): Vec2[] => {
    const out: Vec2[] = [];
    for (const p of src) {
      while (out.length >= 2 && cross(out[out.length - 2]!, out[out.length - 1]!, p) <= 0) out.pop();
      out.push(p);
    }
    out.pop();
    return out;
  };

  return [...build(pts), ...build([...pts].reverse())];
}

function dedupe(points: Vec2[]): Vec2[] {
  const seen = new Set<string>();
  const out: Vec2[] = [];
  for (const p of points) {
    // 0.1 mm quantisation — well below any measurement we care about.
    const k = `${Math.round(p[0] * 1e4)},${Math.round(p[1] * 1e4)}`;
    if (seen.has(k)) continue;
    seen.add(k);
    out.push(p);
  }
  return out;
}

/** Closed-polygon perimeter (wraps last -> first). */
export function polygonPerimeter(poly: Vec2[]): number {
  if (poly.length < 2) return 0;
  let sum = 0;
  for (let i = 0; i < poly.length; i++) {
    const a = poly[i]!;
    const b = poly[(i + 1) % poly.length]!;
    sum += Math.hypot(b[0] - a[0], b[1] - a[1]);
  }
  return sum;
}

/**
 * Ramanujan's second approximation to the ellipse circumference, with semi-axes a and b.
 *   pi (a + b) (1 + 3h / (10 + sqrt(4 - 3h)))   where h = ((a-b)/(a+b))^2
 * Error is O(h^5) — far below any error that matters at body scale.
 */
export function ramanujan2(a: number, b: number): number {
  if (a <= 0 || b <= 0) return 0;
  const s = a + b;
  const h = ((a - b) / s) ** 2;
  return Math.PI * s * (1 + (3 * h) / (10 + Math.sqrt(4 - 3 * h)));
}
