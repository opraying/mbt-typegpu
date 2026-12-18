///|
/// Disco-light field, scalarized: iterate an aspect-corrected point
/// five times (`fract` warp by `1.3 * sin(t)`, recenter), accumulate
/// a radial sine weight times a cosine-palette intensity, return the
/// normalized total as a [0, 1] value. Fragment-side colorization is
/// app-specific (upstream builds a vec3 palette color per iteration).
///
/// Ported math (not copied verbatim) from the fragment body in
/// `typegpu/disco.ts` in example-gpu-workbench (upstream example
/// `rendering/disco`, pattern1). License: MIT, Copyright (c) 2026
/// Yifeng "Evan" Wang (`LICENSE` at the workbench root).
///
/// Simplifications: the upstream accumulator is `vec3` (cosine
/// palette `a + b * cos(2PI * (c * t + e))`); here only the green
/// channel (a=0.59, b=0.42, c=0.48, e=0.13) stands in as scalar
/// intensity. `std.smoothstep(0.0, 0.1, x)` is inlined as clamp +
/// cubic, with a `max(..., 0.001)` guard on its reciprocal weight
/// (upstream divides by the raw smoothstep). The 5-iteration loop,
/// `exp` radial falloff, and aspect correction are kept; the total
/// is clamped to [0, 1] for the gallery value contract (upstream
/// returns the unnormalized HDR accumulation). No host helpers
/// defined; `sin`/`cos`/`exp`/`sqrt`/`fract`/`abs`/`clamp`/`max` are
/// WGSL externals.
/// @gpu
pub fn workbench_disco(
  u : Double,
  v : Double,
  t : Double,
  aspect : Double,
) -> Double {
  let mut px = (u - 0.5) * 2.0
  let mut py = (v - 0.5) * 2.0
  if aspect > 1.0 {
    px = px * aspect
  }
  if aspect <= 1.0 {
    py = py / aspect
  }
  let olen = sqrt(px * px + py * py)
  let mut cx = px
  let mut cy = py
  let mut total = 0.0
  for _ in 0..<5 {
    let w = 1.3 * sin(t)
    cx = fract(cx * w) - 0.5
    cy = fract(cy * w) - 0.5
    let clen = sqrt(cx * cx + cy * cy)
    let radial = clen * exp(0.0 - olen * 2.0)
    let waved = sin(radial * 8.0 + t) / 8.0
    let s = clamp(abs(waved) / 0.1, 0.0, 1.0)
    let smooth = s * s * (3.0 - 2.0 * s)
    let weight = 0.06 / max(smooth, 0.001)
    let phase = olen + t * 0.9
    let pal = 0.59 + 0.42 * cos(6.28318 * (0.48 * phase + 0.13))
    total += weight * pal
  }
  clamp(total * 0.08, 0.0, 1.0)
}
