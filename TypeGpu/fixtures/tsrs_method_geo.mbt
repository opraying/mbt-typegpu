/// @gpu
pub fn geo(v : Vec3f) -> Float {
  let n = v.normalize()
  let l = v.length()
  let d = v.dot(n)
  let a = v.abs()
  return d + l + a.x
}

/// @gpu
pub fn multi(v : Vec4f) -> Vec4f {
  clamp(
    v,
    vec4f(
      0.0,
      0.0,
      0.0,
      0.0
    ),
    vec4f(1.0, 1.0, 1.0, 1.0)
  )
}
