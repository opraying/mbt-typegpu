pub let ext_comptime : Vec4f = vec4f(1.0, 2.0, 3.0, 4.0)

/// @gpu
pub fn f() -> Float {
  let a = ext_comptime.x
  let b = ext_runtime().y
  return a + b
}
