///|
/// Bulge/pinch warp: scale the aspect-corrected delta from the center
/// by a falloff-weighted factor (negative strength magnifies, positive
/// pinches, as upstream).
///
/// Ported math (not copied verbatim) from `bulgeUV` in
/// `guest/shaders/src/gpu/kit/warpMaps.ts` (Holt shader kit,
/// herdr-moonbit-migration worktree). License: MIT, repo-root
/// `LICENSE`, Copyright (c) 2026 Yifeng "Evan" Wang (no per-file
/// contributor header in the kit sources; the repo-root MIT license
/// governs the tree).
///
/// Simplifications: `vec2f` args unrolled to scalars; upstream's
/// `1.0 - center.y` flip (the `transformPosition` y-flip convention)
/// is dropped so `center` is given directly in uv space, matching the
/// gallery contract; `std.smoothstep` is inlined as clamp + cubic;
/// `max(..., 0.0001)` guards keep the divisions finite where the
/// upstream smoothstep edge degenerates at zero radius/falloff.
/// `strength` keeps upstream's sign convention (negative = bulge).
/// No host helpers defined; `sqrt`/`min`/`max`/`clamp` are WGSL externals.
/// @gpu
pub fn holt_warp_bulge(
  u : Double,
  v : Double,
  center_x : Double,
  center_y : Double,
  strength : Double,
  radius : Double,
  falloff : Double,
  aspect : Double,
) -> Vec2f {
  let effect_radius = radius * 0.5
  let inner_radius = effect_radius * max(1.0 - falloff - 0.001, 0.0)
  let dx = u * aspect - center_x * aspect
  let dy = v - center_y
  let dist = sqrt(dx * dx + dy * dy)
  let edge = max(effect_radius - inner_radius, 0.0001)
  let s = clamp((dist - inner_radius) / edge, 0.0, 1.0)
  let smooth = s * s * (3.0 - 2.0 * s)
  let smooth_falloff = 1.0 - smooth
  let nd = dist / max(effect_radius, 0.0001)
  let quad = max(0.0, 1.0 - nd * nd)
  let total = smooth_falloff * quad
  let scale_factor = 1.0 - strength * total
  vec2f(center_x + dx / aspect * scale_factor, center_y + dy * scale_factor)
}
