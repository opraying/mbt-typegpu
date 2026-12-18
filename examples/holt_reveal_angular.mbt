///|
/// Angular (clock-sweep) reveal coverage coordinate in [0, 1]:
/// 0 at `start_deg`, sweeping around the center. `mode` picks the
/// sweep direction (0 = cw, 1 = ccw, 2 = both wedges meeting on the
/// far side), mirroring upstream's runtime-f32 mode. The caller turns
/// the coordinate into an alpha multiplier (upstream `revealMask`
/// tail: smoothstep over progress/feather) — app-side, like the
/// gallery's `radial_wipe_mask` contract inverted.
///
/// Ported math (not copied verbatim) from `angularCoord` in
/// `guest/shaders/src/gpu/kit/reveal.ts` (Holt shader kit,
/// herdr-moonbit-migration worktree). License: MIT, repo-root
/// `LICENSE`, Copyright (c) 2026 Yifeng "Evan" Wang (no per-file
/// contributor header in the kit sources; the repo-root MIT license
/// governs the tree).
///
/// Simplifications: `vec2f` args unrolled to scalars; upstream's
/// `1.0 - center.y` flip dropped so `center` is in uv space (gallery
/// contract); upstream `std.select` chains rewritten as guarded
/// assignments; `DEG_TO_RAD`/`TWO_PI` inline as literals. Aspect
/// handling keeps upstream's UV-scaled delta. No host helpers
/// defined; `atan2`/`floor`/`min` are WGSL externals.
/// @gpu
pub fn holt_reveal_angular(
  u : Double,
  v : Double,
  aspect : Double,
  center_x : Double,
  center_y : Double,
  start_deg : Double,
  mode : Double,
) -> Double {
  let rel_x = (u - center_x) * aspect
  let rel_y = v - center_y
  let ang = atan2(rel_y, rel_x)
  let start = start_deg * 0.0174532925
  let raw = (ang - start) / 6.2831853
  let frac = raw - floor(raw)
  let ccw = 1.0 - frac
  let both = min(frac, 1.0 - frac) * 2.0
  let mut coord = frac
  if mode > 0.5 {
    coord = ccw
  }
  if mode > 1.5 {
    coord = both
  }
  coord
}
