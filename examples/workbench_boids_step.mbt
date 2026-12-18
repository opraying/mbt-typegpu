///|
/// Boids compute step (reduced): one invocation per boid scans a
/// bounded number of neighbours (`scan_limit`, so the kernel is
/// O(count * scan_limit) and the caller keeps both small), accumulates
/// upstream's separation/alignment/cohesion steering, caps the speed,
/// wraps the domain, and writes the next position/velocity into the
/// ping-pong output buffers.
///
/// Ported math (not copied verbatim) from the `simulate` kernel in
/// `typegpu/boids.ts` in example-gpu-workbench (TypeGPU docs boids
/// simulation). License: MIT, Copyright (c) 2026 Yifeng "Evan" Wang
/// (`LICENSE` at the workbench root).
///
/// Simplifications vs upstream: upstream keeps 1000 boids in a struct
/// storage array `{ position: vec2f, velocity: vec2f }`, scans ALL
/// others per boid, and drives the six preset weights from a uniform
/// struct; the speed cap is `clamp(length(v), 0, 0.01) * normalize(v)`
/// and the domain wrap uses `(1 + triangleSize) * 2` with
/// `triangleSize = 0.03`, applied via `fract`. Here positions and
/// velocities are flat `StorageArray[Double]` pairs (x at `2*i`, y at
/// `2*i + 1`, read buffers `boid_pos`/`boid_vel`, write buffers
/// `next_pos`/`next_vel`), the neighbour scan is bounded by the
/// `scan_limit` uniform (pass `scan_limit >= count` for the full
/// upstream scan), distances compare squared radii (no `sqrt` in the
/// inner loop), the speed cap is a guarded rescale (same bound, no
/// normalize of a zero vector), and the wrap domain / max speed /
/// radii / weights are uniform params instead of compile-time
/// constants. Neighbour counts accumulate as `Double` so the body
/// needs no numeric conversions. The render/instancing half and the
/// buffer swap are caller concerns, as upstream.
/// No host helpers defined here; `i32`/`sqrt`/`fract` are WGSL
/// externals on device (`sqrt`/`fract` host stubs in `support.mbt`).
pub let boid_pos : StorageArray[Double] = []

///|
pub let boid_vel : StorageArray[Double] = []

///|
pub let next_pos : StorageArray[Double] = []

///|
pub let next_vel : StorageArray[Double] = []

///|
/// @compute(64, 1, 1)
pub fn workbench_boids_step(
  gid : Vec3u,
  count : Int32,
  scan_limit : Int32,
  sep_dist : Double,
  sep_strength : Double,
  ali_dist : Double,
  ali_strength : Double,
  coh_dist : Double,
  coh_strength : Double,
  max_speed : Double,
  domain : Double,
) -> Unit {
  let i = i32(gid.x)
  if i < count {
    let mut scan = count
    if scan_limit > 0 && scan_limit < count {
      scan = scan_limit
    }
    let px = boid_pos[2 * i]
    let py = boid_pos[2 * i + 1]
    let mut vx = boid_vel[2 * i]
    let mut vy = boid_vel[2 * i + 1]
    let sep_r2 = sep_dist * sep_dist
    let ali_r2 = ali_dist * ali_dist
    let coh_r2 = coh_dist * coh_dist
    let mut sep_x = 0.0
    let mut sep_y = 0.0
    let mut ali_x = 0.0
    let mut ali_y = 0.0
    let mut ali_c = 0.0
    let mut coh_x = 0.0
    let mut coh_y = 0.0
    let mut coh_c = 0.0
    for j in 0..<scan {
      if j != i {
        let ox = boid_pos[2 * j]
        let oy = boid_pos[2 * j + 1]
        let dx = px - ox
        let dy = py - oy
        let dist2 = dx * dx + dy * dy
        if dist2 < sep_r2 {
          sep_x += dx
          sep_y += dy
        }
        if dist2 < ali_r2 {
          ali_x += boid_vel[2 * j]
          ali_y += boid_vel[2 * j + 1]
          ali_c += 1.0
        }
        if dist2 < coh_r2 {
          coh_x += ox
          coh_y += oy
          coh_c += 1.0
        }
      }
    }
    if ali_c > 0.0 {
      ali_x = ali_x / ali_c
      ali_y = ali_y / ali_c
    }
    if coh_c > 0.0 {
      coh_x = coh_x / coh_c - px
      coh_y = coh_y / coh_c - py
    }
    vx += sep_strength * sep_x + ali_strength * ali_x + coh_strength * coh_x
    vy += sep_strength * sep_y + ali_strength * ali_y + coh_strength * coh_y
    let speed = sqrt(vx * vx + vy * vy)
    if speed > max_speed {
      vx = vx * max_speed / speed
      vy = vy * max_speed / speed
    }
    let npx = (fract((px + vx) / domain + 0.5) - 0.5) * domain
    let npy = (fract((py + vy) / domain + 0.5) - 0.5) * domain
    next_pos[2 * i] = npx
    next_pos[2 * i + 1] = npy
    next_vel[2 * i] = vx
    next_vel[2 * i + 1] = vy
  }
}
