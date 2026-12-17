///|
/// Pure frame-loop math helpers: easing curves, sub-stepped spring-damper
/// integration, clamped elapsed-time progression, and texture-dimension capping.

///|
/// Maximum sub-step size (in seconds) for stable semi-implicit Euler spring
/// integration across frame hitches.
let spring_max_substep : Double = 1.0 / 60.0

///|
/// Standard easing curves for procedural animation.
#derive(Eq, Debug)
pub(all) enum EasingKind {
  Linear
  EaseIn
  EaseOut
  EaseInOut
  CubicOut
}

///|
/// Evaluate easing `kind` on normalized progress `t` (clamped to `[0.0, 1.0]`).
pub fn apply_easing(kind : EasingKind, t : Double) -> Double {
  let u = if t <= 0.0 { 0.0 } else if t >= 1.0 { 1.0 } else { t }
  match kind {
    Linear => u
    EaseIn => u * u
    EaseOut => {
      let inv = 1.0 - u
      1.0 - inv * inv
    }
    EaseInOut =>
      if u < 0.5 {
        2.0 * u * u
      } else {
        let k = -2.0 * u + 2.0
        1.0 - k * k / 2.0
      }
    CubicOut => {
      let inv = 1.0 - u
      1.0 - inv * inv * inv
    }
  }
}

///|
/// Advance a damped spring `(current, velocity)` toward `target` over `dt`
/// seconds using sub-stepped semi-implicit Euler integration, returning
/// `(next_position, next_velocity)`.
pub fn apply_spring(
  current : Double,
  target : Double,
  velocity : Double,
  stiffness : Double,
  damping : Double,
  dt : Double,
) -> (Double, Double) {
  if dt <= 0.0 {
    return (current, velocity)
  }
  let steps = if dt > spring_max_substep {
    @math.ceil(dt / spring_max_substep).to_int().max(1)
  } else {
    1
  }
  let h = dt / steps.to_double()
  let mut pos = current
  let mut vel = velocity
  for _ in 0..<steps {
    let force = stiffness * (target - pos)
    vel += (force - damping * vel) * h
    pos += vel * h
  }
  (pos, vel)
}

///|
/// Accumulate elapsed shader time in seconds from millisecond timestamps
/// `(prev_ms, now_ms)`, clamping negative deltas to `0.0` and large deltas to
/// `max_dt` seconds.
pub fn derive_elapsed_time(
  prev_ms : Double,
  now_ms : Double,
  prev_elapsed : Double,
  max_dt~ : Double = 0.1,
) -> Double {
  let raw_dt = (now_ms - prev_ms) / 1000.0
  let clamped_dt = if raw_dt <= 0.0 {
    0.0
  } else if max_dt <= 0.0 {
    0.0
  } else if raw_dt > max_dt {
    max_dt
  } else {
    raw_dt
  }
  prev_elapsed + clamped_dt
}

///|
/// Clamp `(width, height)` to `[1, max_dim]` while preserving aspect ratio.
pub fn clamp_to_texture_cap(
  width : Int32,
  height : Int32,
  max_dim : Int32,
) -> (Int32, Int32) {
  let cap = max_dim.max(1)
  let w = width.max(1)
  let h = height.max(1)
  if w <= cap && h <= cap {
    return (w, h)
  }
  let scale = (cap.to_double() / w.to_double()).min(
    cap.to_double() / h.to_double(),
  )
  let cw = @math.round(w.to_double() * scale).to_int().max(1).min(cap)
  let ch = @math.round(h.to_double() * scale).to_int().max(1).min(cap)
  (cw, ch)
}
