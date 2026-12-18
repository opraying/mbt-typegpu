///|
/// Damped wave-field step: one invocation per cell advances the
/// height field by the wave equation `next = (avg - prev) * damp`
/// (avg = half the sum of the four neighbours — upstream's
/// two-history formulation, not the textbook quarter-sum), then
/// subtracts the pointer splat, and writes `wave_next`.
///
/// Ported math (not copied verbatim) from the `propagateKernel`
/// body in `guest/shaders/src/gpu/kit/waves.ts` (Holt shader kit,
/// herdr-moonbit-migration worktree): the interior guard, flat
/// `idx = cy * gridSize + cx`, `(left + right + up + down) * 0.5`,
/// `prev` read back from the buffer being overwritten,
/// `dampFactor = 1 - damping * 0.004` (`DAMPING_SCALE`), and the
/// Gaussian cursor injection truncated at 3 sigma with the
/// edge-shifted/rescaled falloff (`BRUSH_EDGE = exp(-9)`,
/// gain `1 / (1 - BRUSH_EDGE)`). License: MIT, repo-root `LICENSE`,
/// Copyright (c) 2026 Yifeng "Evan" Wang (no per-file contributor
/// header in the kit sources; the repo-root MIT license governs).
///
/// Simplifications vs upstream: the square `resolution` grid becomes
/// a rectangular `width` x `height` uniform param pair, and the
/// dropped 1-cell border becomes edge replication — neighbour
/// coordinates are clamped into range with guarded assignments
/// (the `min`/`max` clamp idiom; support's host `min`/`max` stubs
/// are `Double`-only, so `Int32` lines use the if-guard form of
/// `holt_reveal_angular`), keeping every index expression in
/// bounds for in-range invocations. Upstream's 2-history ping-pong
/// (read buffer overwritten as t-2) becomes three explicit storage
/// arrays — `wave_prev` (t-2), `wave_curr` (t-1, neighbour source),
/// `wave_next` (t, written) — so the caller rotates buffer roles
/// between steps instead of relying on in-place overwrite. The
/// splat's aspect select (`aspect >= 1` widens x, else shrinks y)
/// is kept via guarded assignments. Dropped: the gradient-to-
/// texture kernel, the host runtime (ping-pong pair, pointer
/// velocity tracker, dt clamp, derived settle window). Remaining
/// scalar params (`width`, `height`, `dt`, `damping`, `cursor_x`,
/// `cursor_y`, `cursor_speed`, `radius`, `aspect`) bundle into the
/// generated uniform struct after the storage buffers, per the
/// compute convention. Index expressions are uncast like the
/// cocos-app `life_compute.mbt` copy (WGSL lowering emits them
/// directly); the `gid` bounds guard drops out-of-grid invocations
/// before any read or write. No host helpers defined here; `exp`
/// is a WGSL external (host stub in `support.mbt`), and the
/// `i32`/`f32` conversions are WGSL builtins with host stubs in
/// `support.mbt`; storage names below lower to the
/// `var<storage>` buffers in declaration order.
pub let wave_prev : StorageArray[Double] = []

///|
pub let wave_curr : StorageArray[Double] = []

///|
pub let wave_next : StorageArray[Double] = []

///|
/// @compute(8, 8, 1)
pub fn holt_wave_step(
  gid : Vec3u,
  width : Int32,
  height : Int32,
  dt : Double,
  damping : Double,
  cursor_x : Double,
  cursor_y : Double,
  cursor_speed : Double,
  radius : Double,
  aspect : Double,
) -> Unit {
  let cx = i32(gid.x)
  let cy = i32(gid.y)
  if cx < width && cy < height {
    let idx = cy * width + cx
    let mut lx = cx - 1
    if lx < 0 {
      lx = 0
    }
    let mut rx = cx + 1
    if rx > width - 1 {
      rx = width - 1
    }
    let mut uy = cy - 1
    if uy < 0 {
      uy = 0
    }
    let mut dy = cy + 1
    if dy > height - 1 {
      dy = height - 1
    }
    let left = wave_curr[cy * width + lx]
    let right = wave_curr[cy * width + rx]
    let up = wave_curr[uy * width + cx]
    let down = wave_curr[dy * width + cx]
    let avg = (left + right + up + down) * 0.5
    let prev = wave_prev[idx]
    let damp_factor = 1.0 - damping * 0.004
    let mut next = (avg - prev) * damp_factor
    let cell_x = (f32(cx) + 0.5) / f32(width)
    let cell_y = (f32(cy) + 0.5) / f32(height)
    let mut ddx = cell_x - cursor_x
    let mut ddy = cell_y - cursor_y
    if aspect >= 1.0 {
      ddx = ddx * aspect
    }
    if aspect < 1.0 {
      ddy = ddy / aspect
    }
    let dist_sq = ddx * ddx + ddy * ddy
    let limit = radius * 3.0
    if dist_sq < limit * limit && cursor_speed > 0.01 {
      let influence = (
          exp(0.0 - dist_sq / (radius * radius)) - 0.00012340980408667956
        ) *
        1.000123425035946
      next = next - influence * cursor_speed * dt * 3.0
    }
    wave_next[idx] = next
  }
}
