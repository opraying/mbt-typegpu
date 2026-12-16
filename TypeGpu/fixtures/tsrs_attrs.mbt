/// @vertex
/// @ret(builtin(position))
pub fn attrs_vs_main(
  pos : Vec3f, // @location(0)
  uv : Vec2f, // @location(1)
  vi : UInt, // @builtin(vertex_index)
) -> Vec4f {
  let x = pos.x + uv.x
  let y = pos.y + uv.y
  return vec4f(x, y, pos.z, f32(vi))
}

/// @fragment
/// @ret(location(0))
pub fn attrs_fs_main(
  shade : Float, // @location(0) @interpolate(flat)
  ff : Bool, // @builtin(front_facing)
) -> Vec4f {
  let base = if ff { shade } else { 0.0 }
  return vec4f(base, shade, 0.0, 1.0)
}

/// @gpu
pub fn attrs_control(a : Float, b : Float) -> Float {
  return a * b + 1.0
}
