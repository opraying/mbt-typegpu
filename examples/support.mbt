///|
/// Host support for the ported examples: the `Vec2f` host type and
/// WGSL-named helpers. The marked example bodies call these by bare
/// name; TypeGPU lowering emits the WGSL builtins of the same names,
/// while these bodies let the examples also compile (and sanity-run)
/// as ordinary MoonBit.

///|
pub struct Vec2f {
  x : Double
  y : Double
}

///|
pub fn Vec2f::Vec2f(x : Double, y : Double) -> Vec2f {
  { x, y, }
}

///|
fn vec2f(x : Double, y : Double) -> Vec2f {
  Vec2f(x, y)
}

///|
fn sin(x : Double) -> Double {
  @libm.sin(x)
}

///|
fn cos(x : Double) -> Double {
  @libm.cos(x)
}

///|
fn atan2(y : Double, x : Double) -> Double {
  @libm.atan2(y, x)
}

///|
fn exp(x : Double) -> Double {
  @libm.exp(x)
}

///|
fn sqrt(x : Double) -> Double {
  if x <= 0.0 {
    0.0
  } else {
    let mut r = x
    for _ in 0..<10 {
      r = 0.5 * (r + x / r)
    }
    r
  }
}

///|
fn floor(x : Double) -> Double {
  x.to_int().to_double()
}

///|
fn fract(x : Double) -> Double {
  x - floor(x)
}

///|
fn abs(x : Double) -> Double {
  x.abs()
}

///|
fn min(x : Double, y : Double) -> Double {
  if x < y { x } else { y }
}

///|
fn max(x : Double, y : Double) -> Double {
  if x > y { x } else { y }
}

///|
fn clamp(x : Double, lo : Double, hi : Double) -> Double {
  if x < lo { lo } else if x > hi { hi } else { x }
}

///|
/// Host stub for compute kernels' `gid` builtin param (the generator
/// maps the type name textually; device side is `vec3<u32>`).
pub struct Vec3u {
  x : UInt32
  y : UInt32
  z : UInt32
}

///|
pub fn Vec3u::Vec3u(x : UInt32, y : UInt32, z : UInt32) -> Vec3u {
  { x, y, z, }
}

///|
/// Host stub for the generator's storage convention: the prebuild
/// scans `StorageArray[T]` annotations textually; on the host it is
/// simply an array alias.
pub type StorageArray[T] = Array[T]

///|
/// Host scalar-conversion stubs for compute kernel bodies (device
/// side resolves to WGSL `i32(...)`/`u32(...)` constructors).
fn i32(x : UInt32) -> Int32 {
  x.reinterpret_as_int()
}

///|
/// Host stub for the generator's `f32(...)` scalar conversion (device
/// side resolves to WGSL `f32(...)`; the generator skips it as an
/// external, like `i32`/`u32`).
fn f32(x : Int32) -> Double {
  x.to_double()
}


///|
/// (support: host types/helpers for the ported examples)
