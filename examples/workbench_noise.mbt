///|
/// Animated value-noise field (4-octave fbm) in [0, 1]: hash lattice
/// sampled at `scale`, octaves doubling/halving per iteration, the
/// domain drifting with `t` (upstream's perlin3d time slice). The
/// caller colorizes the value.
///
/// Ported math (not copied verbatim) from the fragment body in
/// `typegpu/noise.ts` in example-gpu-workbench (upstream example
/// `rendering/perlin-noise`, exponential sharpening variant).
/// License: MIT, Copyright (c) 2026 Yifeng "Evan" Wang (`LICENSE` at
/// the workbench root).
///
/// Simplification: upstream samples `perlin3d` from `@typegpu/noise`
/// (a device gradient cache — a library call, not a WGSL builtin, so
/// it cannot lower as a bare external). It is approximated here by
/// analytic hash value noise (`fract(sin(dot) * 43758.5453)` corners,
/// cubic-smoothed bilinear interpolation), keeping the same field
/// role: grid-scaled, time-animated, octave-summed. Upstream's
/// exponential sharpening (`sign(n) * pow(abs(n), 1 - sharpness)`)
/// and dark/light color mix are dropped; callers needing contrast
/// can apply `pow(value, k)` app-side. No host helpers defined;
/// `sin`/`floor`/`fract` are WGSL externals.
/// @gpu
pub fn workbench_noise(
  u : Double,
  v : Double,
  t : Double,
  scale : Double,
) -> Double {
  let px0 = u + t * 0.13
  let py0 = v + t * 0.07
  let mut freq = scale
  let mut amp = 0.5
  let mut sum = 0.0
  let mut norm = 0.0
  for _ in 0..<4 {
    let gx = px0 * freq
    let gy = py0 * freq
    let ix = floor(gx)
    let iy = floor(gy)
    let fx = gx - ix
    let fy = gy - iy
    let sx = fx * fx * (3.0 - 2.0 * fx)
    let sy = fy * fy * (3.0 - 2.0 * fy)
    let h00 = fract(sin(ix * 127.1 + iy * 311.7) * 43758.5453)
    let h10 = fract(sin((ix + 1.0) * 127.1 + iy * 311.7) * 43758.5453)
    let h01 = fract(sin(ix * 127.1 + (iy + 1.0) * 311.7) * 43758.5453)
    let h11 = fract(sin((ix + 1.0) * 127.1 + (iy + 1.0) * 311.7) * 43758.5453)
    let top = h00 + (h10 - h00) * sx
    let bot = h01 + (h11 - h01) * sx
    let n = top + (bot - top) * sy
    sum += n * amp
    norm += amp
    freq = freq * 2.0
    amp = amp * 0.5
  }
  sum / norm
}
