///|
/// Combined signed-distance field: a pulsing disc (2D sphere) and a
/// rotating box, smooth-unioned (k = 0.25), returned as the raw
/// signed distance (negative inside, positive outside). Time animates
/// the sphere center/radius and the box rotation, in the spirit of
/// the upstream pulsing radius.
///
/// Ported math (not copied verbatim) from `typegpu/sdf.ts` in
/// example-gpu-workbench (`sdDisk(p, radius)` with
/// `radius = baseRadius + pulse * sin(seconds * speed)`, painted via
/// `smoothstep(0.02, 0, dist)`), combined with the smooth-union and
/// box SDF idioms of `typegpu/ray-marching.ts` (`smoothShapeUnion`,
/// `sdBox`) from the same workbench. License: MIT, Copyright
/// (c) 2026 Yifeng "Evan" Wang (`LICENSE` at the workbench root).
/// (The disc-only coverage form already lives in
/// `workbench_circles.mbt`; this file ports the shape-set field.)
///
/// Simplifications: ONE marked fn computes the whole scene field
/// inline (the generator does not inline unmarked helper fns, so
/// per-shape helpers would lower to undefined externals): `sdDisk` is
/// `length(p - c) - r`, the box is the standard 2D `sdBox`
/// (`length(max(q, 0)) + min(max(qx, qy), 0)`, `q = abs(rot(p - bc))
/// - b`, half extents 0.35x0.25) rotated by `-0.5 * t` about its
/// center, and the smooth-min is the upstream polynomial form
/// (`h = clamp((k - |a - b|) / k, 0, 1)` via `max`, `m = h*h`,
/// `min(a, b) - m*k/4`, k = 0.25). The blue-disc/background color mix
/// and the smoothstep coverage are dropped: the caller thresholds or
/// fades the raw distance itself. No host helpers defined;
/// `sin`/`cos`/`sqrt`/`abs`/`min`/`max` are WGSL externals.
/// @gpu
pub fn workbench_sdf(
  u : Double,
  v : Double,
  t : Double,
  aspect : Double,
) -> Double {
  let px = (u - 0.5) * 2.0 * aspect
  let py = (v - 0.5) * 2.0
  let scx = 0.35 * sin(t)
  let scy = 0.2 * cos(0.7 * t)
  let sr = 0.45 + 0.1 * sin(1.3 * t)
  let sdx = px - scx
  let sdy = py - scy
  let dsph = sqrt(sdx * sdx + sdy * sdy) - sr
  let bcx = 0.0 - 0.3
  let bcy = 0.0 - 0.1
  let blx = px - bcx
  let bly = py - bcy
  let csb = cos(0.0 - 0.5 * t)
  let snb = sin(0.0 - 0.5 * t)
  let brx = blx * csb - bly * snb
  let bry = blx * snb + bly * csb
  let qx = abs(brx) - 0.35
  let qy = abs(bry) - 0.25
  let ox = max(qx, 0.0)
  let oy = max(qy, 0.0)
  let dbox = sqrt(ox * ox + oy * oy) + min(max(qx, qy), 0.0)
  let hh = max(0.25 - abs(dsph - dbox), 0.0) / 0.25
  let mm = hh * hh
  min(dsph, dbox) - mm * 0.25 * 0.25
}
