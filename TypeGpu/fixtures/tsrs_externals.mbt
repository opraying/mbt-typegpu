pub let ext_scale : Float = 2.5
pub let ext_count : Int = 7
pub let ext_offset : Vec3f = vec3f(1.0, 2.0, 3.0)

/// @gpu
pub fn f(a : Float) -> Float {
  let a1 = sin(a)
  let b = cos(a * ext_scale)
  let c = ext_offset.z
  let d = ext_count
  return a1 + b + c + d + ext_scale
}

/// @gpu
pub fn g(o : Vec2f) -> Float {
  let a = cfg.multiplier
  let b = cfg.zero
  let c = cfg.multiplier
  let d = o["k"]
  return a + b + c + d
}
