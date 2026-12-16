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
  if x < y {
    x
  } else {
    y
  }
}

///|
fn max(x : Double, y : Double) -> Double {
  if x > y {
    x
  } else {
    y
  }
}

///|
fn clamp(x : Double, lo : Double, hi : Double) -> Double {
  if x < lo {
    lo
  } else if x > hi {
    hi
  } else {
    x
  }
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

///|
/// Host-side hex color parsing (upstream @typegpu/color comptime
/// functions): `"#RRGGBB"` / `"RRGGBBAA"` strings or packed
/// integers to sRGB components in [0, 1].
pub fn parse_hex_color(hex : String) -> (Double, Double, Double, Double) {
  let text = hex.trim()
  let all_chars : Array[Char] = text.iter().collect()
  let start = if all_chars.length() > 0 && all_chars[0] == '#' { 1 } else { 0 }
  let cs : Array[Char] = []
  for i in start..<all_chars.length() {
    cs.push(all_chars[i])
  }
  if cs.length() != 6 && cs.length() != 8 {
    abort("hex_to_rgb: expected a 6- or 8-digit hex string")
  }
  let byte_at = fn(i : Int32) -> Double {
    let hi = hex_digit_val(cs[i])
    let lo = hex_digit_val(cs[i + 1])
    (hi * 16 + lo).to_double() / 255.0
  }
  let alpha = if cs.length() == 8 { byte_at(6) } else { 1.0 }
  (byte_at(0), byte_at(2), byte_at(4), alpha)
}

///|
fn hex_digit_val(c : Char) -> Int32 {
  match c {
    '0' => 0
    '1' => 1
    '2' => 2
    '3' => 3
    '4' => 4
    '5' => 5
    '6' => 6
    '7' => 7
    '8' => 8
    '9' => 9
    'a' | 'A' => 10
    'b' | 'B' => 11
    'c' | 'C' => 12
    'd' | 'D' => 13
    'e' | 'E' => 14
    'f' | 'F' => 15
    _ => abort("hex_to_rgb: invalid hex digit")
  }
}
