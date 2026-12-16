/// @vertex
pub fn vs_main(pos : Vec3f) -> Vec4f {
  return vec4f(pos.x, pos.y, pos.z, 1.0)
}

/// @fragment
pub fn fs_main(color : Vec4f) -> Vec4f {
  let r = color.x + color.y
  return vec4f(r, color.z, color.w, 1.0)
}
