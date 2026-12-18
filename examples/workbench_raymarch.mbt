///|
/// Ray-marched SDF scene, scalarized to a single value: sphere-trace
/// the ray from a fixed camera through the (u, v) point against a
/// smooth-unioned pair of animated spheres and a rotating box over a
/// floor plane; return the hit depth falloff, with the upstream
/// checkerboard parity darkening floor hits. A miss returns 0.
///
/// Ported math (not copied verbatim) from the fragment/`rayMarch`
/// bodies in `typegpu/ray-marching.ts` in example-gpu-workbench
/// (upstream `rendering/ray-marching`). License: MIT, Copyright
/// (c) 2026 Yifeng "Evan" Wang (`LICENSE` at the workbench root).
///
/// Simplifications: all `vec3`/`mat4x4` values are unrolled to scalar
/// components (rotations about X then Z, sphere offsets, box SDF),
/// matching upstream's `rotMatZ(-t) * rotMatX(-0.6t)`, the animated
/// sphere offsets, and the `smoothShapeUnion` distance formula
/// (`min - m*k/4`) inlined twice (sphere/sphere k=0.1, then with the
/// box k=0.2) before a plain `min` with the floor plane `sdPlane(p,
/// (0,1,0), 0)`. The marching loop is bounded to 64 steps (upstream
/// 1000) with the same max distance 30 and surface epsilon 0.001.
/// `sdBoxFrame3d` (hollow frame) becomes a solid `sdBox` of half size
/// 0.7. Dropped: scene colors, normal estimation, orbiting-light
/// diffuse, soft shadows, and the `pow(.., 0.7)` fog — the return is
/// the scalar depth/checker value (gallery contract), so lighting is
/// approximated by the depth falloff alone, and the floor-vs-shape
/// hit kind (tracked during the march) only selects the checker
/// darkening. No host helpers defined; `sin`/`cos`/`sqrt`/`abs`/
/// `min`/`max`/`floor`/`fract`/`clamp` are WGSL externals.
/// @gpu
pub fn workbench_raymarch(
  u : Double,
  v : Double,
  t : Double,
  aspect : Double,
) -> Double {
  let px = (u - 0.5) * 2.0 * aspect
  let py = (v - 0.5) * 2.0
  let rlen = sqrt(px * px + py * py + 1.0)
  let rdx = px / rlen
  let rdy = py / rlen
  let rdz = 1.0 / rlen
  let csx = cos(0.0 - 0.6 * t)
  let snx = sin(0.0 - 0.6 * t)
  let csz = cos(0.0 - t)
  let snz = sin(0.0 - t)
  let o1x = cos(t * 2.0) * 0.8
  let o1y = sin(t * 3.0) * 0.3
  let o1z = sin(t * 2.0) * 0.8
  let o2x = cos(t * 2.0 + 3.14) * 0.8
  let o2y = sin(t * 3.0 + 1.57) * 0.3
  let o2z = sin(t * 2.0 + 3.14) * 0.8
  let mut total = 0.0
  let mut hit_kind = 0.0
  for _step in 0..<64 {
    let sx = rdx * total
    let sy = 2.0 + rdy * total
    let sz = 3.0 + rdz * total
    let lx = sx
    let ly = sy - 2.0
    let lz = sz - 6.0
    let ry1 = ly * csx - lz * snx
    let rz1 = ly * snx + lz * csx
    let rx = lx * csz - ry1 * snz
    let ry = lx * snz + ry1 * csz
    let qx = abs(rx) - 0.7
    let qy = abs(ry) - 0.7
    let qz = abs(rz1) - 0.7
    let ox = max(qx, 0.0)
    let oy = max(qy, 0.0)
    let oz = max(qz, 0.0)
    let dbox = sqrt(ox * ox + oy * oy + oz * oz) +
      min(max(qx, max(qy, qz)), 0.0)
    let da = sqrt(
        (lx - o1x) * (lx - o1x) +
        (ly - o1y) * (ly - o1y) +
        (lz - o1z) * (lz - o1z),
      ) -
      0.5
    let db = sqrt(
        (lx - o2x) * (lx - o2x) +
        (ly - o2y) * (ly - o2y) +
        (lz - o2z) * (lz - o2z),
      ) -
      0.3
    let h1 = max(0.1 - abs(da - db), 0.0) / 0.1
    let dsph = min(da, db) - h1 * h1 * 0.1 * 0.25
    let h2 = max(0.2 - abs(dsph - dbox), 0.0) / 0.2
    let dshape = min(dsph, dbox) - h2 * h2 * 0.2 * 0.25
    let dplane = sy
    let sd = min(dshape, dplane)
    total += sd
    if sd < 0.001 {
      hit_kind = 1.0
      if dplane <= dshape {
        hit_kind = 2.0
      }
      break
    }
    if total > 30.0 {
      break
    }
  }
  let mut value = 0.0
  if hit_kind > 0.5 {
    let depth = clamp(1.0 - total / 30.0, 0.0, 1.0)
    value = depth
    if hit_kind > 1.5 {
      let fx = rdx * total
      let fz = 3.0 + rdz * total
      let chk = fract(abs(floor(fx * 2.0) + floor(fz * 2.0)) * 0.5) * 2.0
      value = depth * (1.0 - chk * 0.8)
    }
  }
  value
}
