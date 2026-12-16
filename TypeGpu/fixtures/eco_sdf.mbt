/// Port of @typegpu/sdf (2d + 3d core distance functions) as
/// MoonBit marked fns, following the upstream implementations
/// (Inigo Quilez formulations). Not ported: sdBezier /
/// sdBezierApprox (iterative root-finding pair), sdTriangle3d,
/// sdRhombus3d, sdBoxFrame3d (long-form), and the jump-flood
/// runtime (see docs/TSRS_PARITY.md).

/// @gpu
pub fn sd_disk(point : Vec2f, radius : Float) -> Float {
  length(point) - radius
}

/// @gpu
pub fn sd_box2d(point : Vec2f, size : Vec2f) -> Float {
  let q = point.abs() - size
  length(q.max(vec2f(0.0, 0.0))) + min(max(q.x, q.y), 0.0)
}

/// @gpu
pub fn sd_rounded_box2d(point : Vec2f, size : Vec2f, corner_radius : Float) -> Float {
  let q = point.abs() - size + vec2f(corner_radius, corner_radius)
  length(q.max(vec2f(0.0, 0.0))) + min(max(q.x, q.y), 0.0) - corner_radius
}

/// @gpu
pub fn sd_line(point : Vec2f, a : Vec2f, b : Vec2f) -> Float {
  let pa = point - a
  let ba = b - a
  let h = clamp(dot(pa, ba) / dot(ba, ba), 0.0, 1.0)
  distance(pa, ba * h)
}

/// @gpu
pub fn sd_pie(point : Vec2f, sc : Vec2f, radius : Float) -> Float {
  let q = vec2f(abs(point.x), point.y)
  let l = length(q) - radius
  let m = distance(q, sc * clamp(dot(q, sc), 0.0, radius))
  max(l, m * sign(sc.y * q.x - sc.x * q.y))
}

/// @gpu
pub fn sd_arc(position : Vec2f, sc : Vec2f, radius : Float) -> Float {
  let pos = vec2f(abs(position.x), position.y)
  if sc.y * pos.x > sc.x * pos.y {
    return length(pos - sc * radius)
  }
  abs(length(pos) - radius)
}

/// @gpu
pub fn sd_sphere(point : Vec3f, radius : Float) -> Float {
  length(point) - radius
}

/// @gpu
pub fn sd_box3d(point : Vec3f, size : Vec3f) -> Float {
  let q = point.abs() - size
  length(q.max(vec3f(0.0, 0.0, 0.0))) + min(max(q.x, max(q.y, q.z)), 0.0)
}

/// @gpu
pub fn sd_rounded_box3d(point : Vec3f, size : Vec3f, corner_radius : Float) -> Float {
  let q = point.abs() - size + vec3f(corner_radius, corner_radius, corner_radius)
  length(q.max(vec3f(0.0, 0.0, 0.0))) + min(max(q.x, max(q.y, q.z)), 0.0) - corner_radius
}

/// @gpu
pub fn sd_plane(point : Vec3f, normal : Vec3f, height : Float) -> Float {
  dot(point, normal) - height
}

/// @gpu
pub fn sd_line3d(point : Vec3f, a : Vec3f, b : Vec3f) -> Float {
  let pa = point - a
  let ba = b - a
  let h = clamp(dot(pa, ba) / dot(ba, ba), 0.0, 1.0)
  distance(pa, ba * h)
}

/// @gpu
pub fn sd_capsule(point : Vec3f, a : Vec3f, b : Vec3f, radius : Float) -> Float {
  let pa = point - a
  let ba = b - a
  let h = clamp(dot(pa, ba) / dot(ba, ba), 0.0, 1.0)
  length(pa - ba * h) - radius
}

/// @gpu
pub fn sd_capped_cylinder(p : Vec3f, r : Float, h : Float) -> Float {
  let radial = length(vec2f(p.x, p.z))
  let q = vec2f(radial - r, abs(p.y) - h)
  min(max(q.x, q.y), 0.0) + length(q.max(vec2f(0.0, 0.0)))
}
