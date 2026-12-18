///|
/// Pulsing disc coverage: signed distance to a circle whose radius
/// oscillates with time, turned into a soft-edged inside mask in
/// [0, 1]. The caller paints the interior/exterior colors.
///
/// Ported math (not copied verbatim) from `typegpu/sdf.ts` in
/// example-gpu-workbench: `sdDisk(p, radius)` with
/// `radius = baseRadius + pulse * sin(seconds * speed)`, painted via
/// `smoothstep(0.02, 0, dist)`. The same edge-fade idiom appears in
/// the fragment of `typegpu/circles.ts` (`clamp((r - 0.9) * 20, 0,
// 0.5)` mix), which is why this file carries the circles name.

///|
/// License: MIT, Copyright (c) 2026 Yifeng "Evan" Wang (`LICENSE` at
/// the workbench root).
///
/// Simplifications: `@typegpu/sdf`'s `sdDisk` is inlined as
/// `length(p) - radius`; `std.smoothstep(0.02, 0, x)` is inlined as
/// clamp + cubic; the blue-disc/background color mix is dropped in
/// favor of the scalar coverage (gallery contract). Upstream's
/// instanced-geometry scene in `circles.ts` (1000 triangulated disks)
/// is not ported — geometry instantiation has no place in a per-pixel
/// field body. No host helpers defined; `sin`/`sqrt`/`clamp` are
/// WGSL externals.
/// @gpu
pub fn workbench_circles(
  u : Double,
  v : Double,
  t : Double,
  base_radius : Double,
  pulse : Double,
  speed : Double,
) -> Double {
  let px = (u - 0.5) * 2.0
  let py = (v - 0.5) * 2.0
  let radius = base_radius + pulse * sin(t * speed)
  let dist = sqrt(px * px + py * py) - radius
  let tt = clamp(1.0 - dist / 0.02, 0.0, 1.0)
  tt * tt * (3.0 - 2.0 * tt)
}
