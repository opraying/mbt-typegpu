///|
/// UV transform about an anchor: center at anchor, scale, stretch to
/// square space by aspect, rotate, stretch back, offset, un-center.
///
/// Ported math (not copied verbatim) from `applyUVTransform` in
/// `guest/shaders/src/gpu/kit/uvTransform.ts` (Holt shader kit,
/// herdr-moonbit-migration worktree). License: MIT, repo-root
/// `LICENSE`, Copyright (c) 2026 Yifeng "Evan" Wang (no per-file
/// contributor header in the kit sources; the repo-root MIT license
/// governs the tree).
///
/// Simplifications: the upstream `vec2f` argument is unrolled into
/// scalar `u`/`v` parameters and the degree->radian fold inlines as a
/// numeric literal (upstream `Math.PI / 180` captured as a constant).
/// No division guards: like upstream, the caller must pass a non-zero
/// `scale` and `aspect`. No host helpers are defined here (these files
/// are uncompiled generator inputs); `sin`/`cos` resolve as WGSL
/// externals, mirroring `gallery_shaders.mbt`.
/// @gpu
pub fn holt_uv_transform(
  u : Double,
  v : Double,
  offset_x : Double,
  offset_y : Double,
  rotation_deg : Double,
  scale : Double,
  anchor_x : Double,
  anchor_y : Double,
  aspect : Double,
) -> Vec2f {
  let rotation_rad = rotation_deg * 0.0174532925
  let cos_angle = cos(rotation_rad)
  let sin_angle = sin(rotation_rad)
  let centered_x = (u - anchor_x) / scale
  let centered_y = (v - anchor_y) / scale
  let square_x = centered_x * aspect
  let square_y = centered_y
  let rotated_x = square_x * cos_angle - square_y * sin_angle
  let rotated_y = square_x * sin_angle + square_y * cos_angle
  vec2f(
    rotated_x / aspect - offset_x + anchor_x,
    rotated_y - offset_y + anchor_y,
  )
}
