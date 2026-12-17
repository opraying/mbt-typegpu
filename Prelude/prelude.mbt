///|
/// Official TypeGPU host prelude (`opraying/typegpu/Prelude`): WGSL-aligned
/// vector/matrix types, scalar conversions, componentwise math helpers, and
/// module-resource stand-ins compiled identically on native and JS targets.

///|
fn div_i32(a : Int32, b : Int32) -> Int32 {
  if b == 0 || (a == -2147483648 && b == -1) {
    a
  } else {
    a / b
  }
}

///|
fn div_u32(a : UInt32, b : UInt32) -> UInt32 {
  if b == 0U {
    a
  } else {
    a / b
  }
}

///|
fn min_f64(a : Double, b : Double) -> Double {
  if a != a {
    b
  } else if b != b {
    a
  } else if a < b {
    a
  } else {
    b
  }
}

///|
fn max_f64(a : Double, b : Double) -> Double {
  if a != a {
    b
  } else if b != b {
    a
  } else if a > b {
    a
  } else {
    b
  }
}

///|
fn min_i32(a : Int32, b : Int32) -> Int32 {
  if a < b {
    a
  } else {
    b
  }
}

///|
fn max_i32(a : Int32, b : Int32) -> Int32 {
  if a > b {
    a
  } else {
    b
  }
}

///|
fn min_u32(a : UInt32, b : UInt32) -> UInt32 {
  if a < b {
    a
  } else {
    b
  }
}

///|
fn max_u32(a : UInt32, b : UInt32) -> UInt32 {
  if a > b {
    a
  } else {
    b
  }
}

///|
fn abs_i32(a : Int32) -> Int32 {
  if a < 0 && a != -2147483648 {
    -a
  } else {
    a
  }
}

///|
fn round_half_to_even(x : Double) -> Double {
  if x != x || x == 0.0 {
    return x
  }
  let f = x.floor()
  let diff = x - f
  let res = if diff < 0.5 {
    f
  } else if diff > 0.5 {
    f + 1.0
  } else {
    let h = (f * 0.5).floor()
    if f - h * 2.0 == 0.0 {
      f
    } else {
      f + 1.0
    }
  }
  if res == 0.0 && x < 0.0 {
    -0.0
  } else {
    res
  }
}

///|
/// 2-component f32 host vector mirroring WGSL `vec2f`.
#derive(Eq, Debug)
pub(all) struct Vec2f {
  x : Double
  y : Double
}

///|
/// 3-component f32 host vector mirroring WGSL `vec3f`.
#derive(Eq, Debug)
pub(all) struct Vec3f {
  x : Double
  y : Double
  z : Double
}

///|
/// 4-component f32 host vector mirroring WGSL `vec4f`.
#derive(Eq, Debug)
pub(all) struct Vec4f {
  x : Double
  y : Double
  z : Double
  w : Double
}

///|
/// 2-component i32 host vector mirroring WGSL `vec2i`.
#derive(Eq, Debug)
pub(all) struct Vec2i {
  x : Int32
  y : Int32
}

///|
/// 3-component i32 host vector mirroring WGSL `vec3i`.
#derive(Eq, Debug)
pub(all) struct Vec3i {
  x : Int32
  y : Int32
  z : Int32
}

///|
/// 4-component i32 host vector mirroring WGSL `vec4i`.
#derive(Eq, Debug)
pub(all) struct Vec4i {
  x : Int32
  y : Int32
  z : Int32
  w : Int32
}

///|
/// 2-component u32 host vector mirroring WGSL `vec2u`.
#derive(Eq, Debug)
pub(all) struct Vec2u {
  x : UInt32
  y : UInt32
}

///|
/// 3-component u32 host vector mirroring WGSL `vec3u`.
#derive(Eq, Debug)
pub(all) struct Vec3u {
  x : UInt32
  y : UInt32
  z : UInt32
}

///|
/// 4-component u32 host vector mirroring WGSL `vec4u`.
#derive(Eq, Debug)
pub(all) struct Vec4u {
  x : UInt32
  y : UInt32
  z : UInt32
  w : UInt32
}

///|
/// Construct a `Vec2f`.
pub fn vec2f(x : Double, y : Double) -> Vec2f {
  { x, y, }
}

///|
/// Construct a `Vec3f`.
pub fn vec3f(x : Double, y : Double, z : Double) -> Vec3f {
  { x, y, z, }
}

///|
/// Construct a `Vec4f`.
pub fn vec4f(x : Double, y : Double, z : Double, w : Double) -> Vec4f {
  { x, y, z, w, }
}

///|
/// Construct a `Vec2i`.
pub fn vec2i(x : Int32, y : Int32) -> Vec2i {
  { x, y, }
}

///|
/// Construct a `Vec3i`.
pub fn vec3i(x : Int32, y : Int32, z : Int32) -> Vec3i {
  { x, y, z, }
}

///|
/// Construct a `Vec4i`.
pub fn vec4i(x : Int32, y : Int32, z : Int32, w : Int32) -> Vec4i {
  { x, y, z, w, }
}

///|
/// Construct a `Vec2u`.
pub fn vec2u(x : UInt32, y : UInt32) -> Vec2u {
  { x, y, }
}

///|
/// Construct a `Vec3u`.
pub fn vec3u(x : UInt32, y : UInt32, z : UInt32) -> Vec3u {
  { x, y, z, }
}

///|
/// Construct a `Vec4u`.
pub fn vec4u(x : UInt32, y : UInt32, z : UInt32, w : UInt32) -> Vec4u {
  { x, y, z, w, }
}

///|
/// Componentwise addition for `Vec2f`.
pub impl Add for Vec2f with fn add(self, o) {
  { x: self.x + o.x, y: self.y + o.y, }
}

///|
/// Componentwise subtraction for `Vec2f`.
pub impl Sub for Vec2f with fn sub(self, o) {
  { x: self.x - o.x, y: self.y - o.y, }
}

///|
/// Componentwise multiplication for `Vec2f`.
pub impl Mul for Vec2f with fn mul(self, o) {
  { x: self.x * o.x, y: self.y * o.y, }
}

///|
/// Componentwise division for `Vec2f`.
pub impl Div for Vec2f with fn div(self, o) {
  { x: self.x / o.x, y: self.y / o.y, }
}

///|
/// Componentwise negation for `Vec2f`.
pub impl Neg for Vec2f with fn neg(self) {
  { x: -self.x, y: -self.y, }
}

///|
/// Componentwise addition for `Vec3f`.
pub impl Add for Vec3f with fn add(self, o) {
  { x: self.x + o.x, y: self.y + o.y, z: self.z + o.z, }
}

///|
/// Componentwise subtraction for `Vec3f`.
pub impl Sub for Vec3f with fn sub(self, o) {
  { x: self.x - o.x, y: self.y - o.y, z: self.z - o.z, }
}

///|
/// Componentwise multiplication for `Vec3f`.
pub impl Mul for Vec3f with fn mul(self, o) {
  { x: self.x * o.x, y: self.y * o.y, z: self.z * o.z, }
}

///|
/// Componentwise division for `Vec3f`.
pub impl Div for Vec3f with fn div(self, o) {
  { x: self.x / o.x, y: self.y / o.y, z: self.z / o.z, }
}

///|
/// Componentwise negation for `Vec3f`.
pub impl Neg for Vec3f with fn neg(self) {
  { x: -self.x, y: -self.y, z: -self.z, }
}

///|
/// Componentwise addition for `Vec4f`.
pub impl Add for Vec4f with fn add(self, o) {
  { x: self.x + o.x, y: self.y + o.y, z: self.z + o.z, w: self.w + o.w, }
}

///|
/// Componentwise subtraction for `Vec4f`.
pub impl Sub for Vec4f with fn sub(self, o) {
  { x: self.x - o.x, y: self.y - o.y, z: self.z - o.z, w: self.w - o.w, }
}

///|
/// Componentwise multiplication for `Vec4f`.
pub impl Mul for Vec4f with fn mul(self, o) {
  { x: self.x * o.x, y: self.y * o.y, z: self.z * o.z, w: self.w * o.w, }
}

///|
/// Componentwise division for `Vec4f`.
pub impl Div for Vec4f with fn div(self, o) {
  { x: self.x / o.x, y: self.y / o.y, z: self.z / o.z, w: self.w / o.w, }
}

///|
/// Componentwise negation for `Vec4f`.
pub impl Neg for Vec4f with fn neg(self) {
  { x: -self.x, y: -self.y, z: -self.z, w: -self.w, }
}

///|
/// Componentwise addition for `Vec2i`.
pub impl Add for Vec2i with fn add(self, o) {
  { x: self.x + o.x, y: self.y + o.y, }
}

///|
/// Componentwise subtraction for `Vec2i`.
pub impl Sub for Vec2i with fn sub(self, o) {
  { x: self.x - o.x, y: self.y - o.y, }
}

///|
/// Componentwise multiplication for `Vec2i`.
pub impl Mul for Vec2i with fn mul(self, o) {
  { x: self.x * o.x, y: self.y * o.y, }
}

///|
/// Componentwise WGSL-safe division for `Vec2i`.
pub impl Div for Vec2i with fn div(self, o) {
  { x: div_i32(self.x, o.x), y: div_i32(self.y, o.y), }
}

///|
/// Componentwise negation for `Vec2i`.
pub impl Neg for Vec2i with fn neg(self) {
  { x: -self.x, y: -self.y, }
}

///|
/// Componentwise addition for `Vec3i`.
pub impl Add for Vec3i with fn add(self, o) {
  { x: self.x + o.x, y: self.y + o.y, z: self.z + o.z, }
}

///|
/// Componentwise subtraction for `Vec3i`.
pub impl Sub for Vec3i with fn sub(self, o) {
  { x: self.x - o.x, y: self.y - o.y, z: self.z - o.z, }
}

///|
/// Componentwise multiplication for `Vec3i`.
pub impl Mul for Vec3i with fn mul(self, o) {
  { x: self.x * o.x, y: self.y * o.y, z: self.z * o.z, }
}

///|
/// Componentwise WGSL-safe division for `Vec3i`.
pub impl Div for Vec3i with fn div(self, o) {
  { x: div_i32(self.x, o.x), y: div_i32(self.y, o.y), z: div_i32(self.z, o.z), }
}

///|
/// Componentwise negation for `Vec3i`.
pub impl Neg for Vec3i with fn neg(self) {
  { x: -self.x, y: -self.y, z: -self.z, }
}

///|
/// Componentwise addition for `Vec4i`.
pub impl Add for Vec4i with fn add(self, o) {
  { x: self.x + o.x, y: self.y + o.y, z: self.z + o.z, w: self.w + o.w, }
}

///|
/// Componentwise subtraction for `Vec4i`.
pub impl Sub for Vec4i with fn sub(self, o) {
  { x: self.x - o.x, y: self.y - o.y, z: self.z - o.z, w: self.w - o.w, }
}

///|
/// Componentwise multiplication for `Vec4i`.
pub impl Mul for Vec4i with fn mul(self, o) {
  { x: self.x * o.x, y: self.y * o.y, z: self.z * o.z, w: self.w * o.w, }
}

///|
/// Componentwise WGSL-safe division for `Vec4i`.
pub impl Div for Vec4i with fn div(self, o) {
  {
    x: div_i32(self.x, o.x),
    y: div_i32(self.y, o.y),
    z: div_i32(self.z, o.z),
    w: div_i32(self.w, o.w),
  }
}

///|
/// Componentwise negation for `Vec4i`.
pub impl Neg for Vec4i with fn neg(self) {
  { x: -self.x, y: -self.y, z: -self.z, w: -self.w, }
}

///|
/// Componentwise addition for `Vec2u`.
pub impl Add for Vec2u with fn add(self, o) {
  { x: self.x + o.x, y: self.y + o.y, }
}

///|
/// Componentwise subtraction for `Vec2u`.
pub impl Sub for Vec2u with fn sub(self, o) {
  { x: self.x - o.x, y: self.y - o.y, }
}

///|
/// Componentwise multiplication for `Vec2u`.
pub impl Mul for Vec2u with fn mul(self, o) {
  { x: self.x * o.x, y: self.y * o.y, }
}

///|
/// Componentwise WGSL-safe division for `Vec2u`.
pub impl Div for Vec2u with fn div(self, o) {
  { x: div_u32(self.x, o.x), y: div_u32(self.y, o.y), }
}

///|
/// Componentwise addition for `Vec3u`.
pub impl Add for Vec3u with fn add(self, o) {
  { x: self.x + o.x, y: self.y + o.y, z: self.z + o.z, }
}

///|
/// Componentwise subtraction for `Vec3u`.
pub impl Sub for Vec3u with fn sub(self, o) {
  { x: self.x - o.x, y: self.y - o.y, z: self.z - o.z, }
}

///|
/// Componentwise multiplication for `Vec3u`.
pub impl Mul for Vec3u with fn mul(self, o) {
  { x: self.x * o.x, y: self.y * o.y, z: self.z * o.z, }
}

///|
/// Componentwise WGSL-safe division for `Vec3u`.
pub impl Div for Vec3u with fn div(self, o) {
  { x: div_u32(self.x, o.x), y: div_u32(self.y, o.y), z: div_u32(self.z, o.z), }
}

///|
/// Componentwise addition for `Vec4u`.
pub impl Add for Vec4u with fn add(self, o) {
  { x: self.x + o.x, y: self.y + o.y, z: self.z + o.z, w: self.w + o.w, }
}

///|
/// Componentwise subtraction for `Vec4u`.
pub impl Sub for Vec4u with fn sub(self, o) {
  { x: self.x - o.x, y: self.y - o.y, z: self.z - o.z, w: self.w - o.w, }
}

///|
/// Componentwise multiplication for `Vec4u`.
pub impl Mul for Vec4u with fn mul(self, o) {
  { x: self.x * o.x, y: self.y * o.y, z: self.z * o.z, w: self.w * o.w, }
}

///|
/// Componentwise WGSL-safe division for `Vec4u`.
pub impl Div for Vec4u with fn div(self, o) {
  {
    x: div_u32(self.x, o.x),
    y: div_u32(self.y, o.y),
    z: div_u32(self.z, o.z),
    w: div_u32(self.w, o.w),
  }
}

///|
/// Scale a `Vec2f` by scalar `s`.
pub fn Vec2f::scale(self : Vec2f, s : Double) -> Vec2f {
  { x: self.x * s, y: self.y * s, }
}

///|
/// Componentwise absolute value of `Vec2f`.
pub fn Vec2f::abs(self : Vec2f) -> Vec2f {
  { x: self.x.abs(), y: self.y.abs(), }
}

///|
/// Componentwise floor of `Vec2f`.
pub fn Vec2f::floor(self : Vec2f) -> Vec2f {
  { x: self.x.floor(), y: self.y.floor(), }
}

///|
/// Componentwise ceiling of `Vec2f`.
pub fn Vec2f::ceil(self : Vec2f) -> Vec2f {
  { x: self.x.ceil(), y: self.y.ceil(), }
}

///|
/// Componentwise minimum of `self` and `o`.
pub fn Vec2f::min(self : Vec2f, o : Vec2f) -> Vec2f {
  { x: min_f64(self.x, o.x), y: min_f64(self.y, o.y), }
}

///|
/// Componentwise maximum of `self` and `o`.
pub fn Vec2f::max(self : Vec2f, o : Vec2f) -> Vec2f {
  { x: max_f64(self.x, o.x), y: max_f64(self.y, o.y), }
}

///|
/// Dot product of `self` and `o`.
pub fn Vec2f::dot(self : Vec2f, o : Vec2f) -> Double {
  self.x * o.x + self.y * o.y
}

///|
/// Euclidean length of `self`.
pub fn Vec2f::length(self : Vec2f) -> Double {
  self.dot(self).sqrt()
}

///|
/// Scale a `Vec3f` by scalar `s`.
pub fn Vec3f::scale(self : Vec3f, s : Double) -> Vec3f {
  { x: self.x * s, y: self.y * s, z: self.z * s, }
}

///|
/// Componentwise absolute value of `Vec3f`.
pub fn Vec3f::abs(self : Vec3f) -> Vec3f {
  { x: self.x.abs(), y: self.y.abs(), z: self.z.abs(), }
}

///|
/// Componentwise floor of `Vec3f`.
pub fn Vec3f::floor(self : Vec3f) -> Vec3f {
  { x: self.x.floor(), y: self.y.floor(), z: self.z.floor(), }
}

///|
/// Componentwise ceiling of `Vec3f`.
pub fn Vec3f::ceil(self : Vec3f) -> Vec3f {
  { x: self.x.ceil(), y: self.y.ceil(), z: self.z.ceil(), }
}

///|
/// Componentwise minimum of `self` and `o`.
pub fn Vec3f::min(self : Vec3f, o : Vec3f) -> Vec3f {
  { x: min_f64(self.x, o.x), y: min_f64(self.y, o.y), z: min_f64(self.z, o.z), }
}

///|
/// Componentwise maximum of `self` and `o`.
pub fn Vec3f::max(self : Vec3f, o : Vec3f) -> Vec3f {
  { x: max_f64(self.x, o.x), y: max_f64(self.y, o.y), z: max_f64(self.z, o.z), }
}

///|
/// Dot product of `self` and `o`.
pub fn Vec3f::dot(self : Vec3f, o : Vec3f) -> Double {
  self.x * o.x + self.y * o.y + self.z * o.z
}

///|
/// Euclidean length of `self`.
pub fn Vec3f::length(self : Vec3f) -> Double {
  self.dot(self).sqrt()
}

///|
/// Return the `.xy` swizzle of `Vec3f`.
pub fn Vec3f::xy(self : Vec3f) -> Vec2f {
  { x: self.x, y: self.y, }
}

///|
/// Scale a `Vec4f` by scalar `s`.
pub fn Vec4f::scale(self : Vec4f, s : Double) -> Vec4f {
  { x: self.x * s, y: self.y * s, z: self.z * s, w: self.w * s, }
}

///|
/// Componentwise absolute value of `Vec4f`.
pub fn Vec4f::abs(self : Vec4f) -> Vec4f {
  { x: self.x.abs(), y: self.y.abs(), z: self.z.abs(), w: self.w.abs(), }
}

///|
/// Componentwise floor of `Vec4f`.
pub fn Vec4f::floor(self : Vec4f) -> Vec4f {
  {
    x: self.x.floor(),
    y: self.y.floor(),
    z: self.z.floor(),
    w: self.w.floor(),
  }
}

///|
/// Componentwise ceiling of `Vec4f`.
pub fn Vec4f::ceil(self : Vec4f) -> Vec4f {
  { x: self.x.ceil(), y: self.y.ceil(), z: self.z.ceil(), w: self.w.ceil(), }
}

///|
/// Componentwise minimum of `self` and `o`.
pub fn Vec4f::min(self : Vec4f, o : Vec4f) -> Vec4f {
  {
    x: min_f64(self.x, o.x),
    y: min_f64(self.y, o.y),
    z: min_f64(self.z, o.z),
    w: min_f64(self.w, o.w),
  }
}

///|
/// Componentwise maximum of `self` and `o`.
pub fn Vec4f::max(self : Vec4f, o : Vec4f) -> Vec4f {
  {
    x: max_f64(self.x, o.x),
    y: max_f64(self.y, o.y),
    z: max_f64(self.z, o.z),
    w: max_f64(self.w, o.w),
  }
}

///|
/// Dot product of `self` and `o`.
pub fn Vec4f::dot(self : Vec4f, o : Vec4f) -> Double {
  self.x * o.x + self.y * o.y + self.z * o.z + self.w * o.w
}

///|
/// Euclidean length of `self`.
pub fn Vec4f::length(self : Vec4f) -> Double {
  self.dot(self).sqrt()
}

///|
/// Return the `.xy` swizzle of `Vec4f`.
pub fn Vec4f::xy(self : Vec4f) -> Vec2f {
  { x: self.x, y: self.y, }
}

///|
/// Return the `.xyz` swizzle of `Vec4f`.
pub fn Vec4f::xyz(self : Vec4f) -> Vec3f {
  { x: self.x, y: self.y, z: self.z, }
}

///|
/// Componentwise absolute value of `Vec2i`.
pub fn Vec2i::abs(self : Vec2i) -> Vec2i {
  { x: abs_i32(self.x), y: abs_i32(self.y), }
}

///|
/// Componentwise minimum of `self` and `o`.
pub fn Vec2i::min(self : Vec2i, o : Vec2i) -> Vec2i {
  { x: min_i32(self.x, o.x), y: min_i32(self.y, o.y), }
}

///|
/// Componentwise maximum of `self` and `o`.
pub fn Vec2i::max(self : Vec2i, o : Vec2i) -> Vec2i {
  { x: max_i32(self.x, o.x), y: max_i32(self.y, o.y), }
}

///|
/// Componentwise absolute value of `Vec3i`.
pub fn Vec3i::abs(self : Vec3i) -> Vec3i {
  { x: abs_i32(self.x), y: abs_i32(self.y), z: abs_i32(self.z), }
}

///|
/// Componentwise minimum of `self` and `o`.
pub fn Vec3i::min(self : Vec3i, o : Vec3i) -> Vec3i {
  { x: min_i32(self.x, o.x), y: min_i32(self.y, o.y), z: min_i32(self.z, o.z), }
}

///|
/// Componentwise maximum of `self` and `o`.
pub fn Vec3i::max(self : Vec3i, o : Vec3i) -> Vec3i {
  { x: max_i32(self.x, o.x), y: max_i32(self.y, o.y), z: max_i32(self.z, o.z), }
}

///|
/// Componentwise absolute value of `Vec4i`.
pub fn Vec4i::abs(self : Vec4i) -> Vec4i {
  {
    x: abs_i32(self.x),
    y: abs_i32(self.y),
    z: abs_i32(self.z),
    w: abs_i32(self.w),
  }
}

///|
/// Componentwise minimum of `self` and `o`.
pub fn Vec4i::min(self : Vec4i, o : Vec4i) -> Vec4i {
  {
    x: min_i32(self.x, o.x),
    y: min_i32(self.y, o.y),
    z: min_i32(self.z, o.z),
    w: min_i32(self.w, o.w),
  }
}

///|
/// Componentwise maximum of `self` and `o`.
pub fn Vec4i::max(self : Vec4i, o : Vec4i) -> Vec4i {
  {
    x: max_i32(self.x, o.x),
    y: max_i32(self.y, o.y),
    z: max_i32(self.z, o.z),
    w: max_i32(self.w, o.w),
  }
}

///|
/// Componentwise minimum of `self` and `o`.
pub fn Vec2u::min(self : Vec2u, o : Vec2u) -> Vec2u {
  { x: min_u32(self.x, o.x), y: min_u32(self.y, o.y), }
}

///|
/// Componentwise maximum of `self` and `o`.
pub fn Vec2u::max(self : Vec2u, o : Vec2u) -> Vec2u {
  { x: max_u32(self.x, o.x), y: max_u32(self.y, o.y), }
}

///|
/// Componentwise minimum of `self` and `o`.
pub fn Vec3u::min(self : Vec3u, o : Vec3u) -> Vec3u {
  { x: min_u32(self.x, o.x), y: min_u32(self.y, o.y), z: min_u32(self.z, o.z), }
}

///|
/// Componentwise maximum of `self` and `o`.
pub fn Vec3u::max(self : Vec3u, o : Vec3u) -> Vec3u {
  { x: max_u32(self.x, o.x), y: max_u32(self.y, o.y), z: max_u32(self.z, o.z), }
}

///|
/// Componentwise minimum of `self` and `o`.
pub fn Vec4u::min(self : Vec4u, o : Vec4u) -> Vec4u {
  {
    x: min_u32(self.x, o.x),
    y: min_u32(self.y, o.y),
    z: min_u32(self.z, o.z),
    w: min_u32(self.w, o.w),
  }
}

///|
/// Componentwise maximum of `self` and `o`.
pub fn Vec4u::max(self : Vec4u, o : Vec4u) -> Vec4u {
  {
    x: max_u32(self.x, o.x),
    y: max_u32(self.y, o.y),
    z: max_u32(self.z, o.z),
    w: max_u32(self.w, o.w),
  }
}

///|
/// Column-major 2x2 f32 host matrix mirroring WGSL `mat2x2f`.
#derive(Eq, Debug)
pub(all) struct Mat2f {
  c0 : Vec2f
  c1 : Vec2f
}

///|
/// Column-major 3x3 f32 host matrix mirroring WGSL `mat3x3f`.
#derive(Eq, Debug)
pub(all) struct Mat3f {
  c0 : Vec3f
  c1 : Vec3f
  c2 : Vec3f
}

///|
/// Column-major 4x4 f32 host matrix mirroring WGSL `mat4x4f`.
#derive(Eq, Debug)
pub(all) struct Mat4f {
  c0 : Vec4f
  c1 : Vec4f
  c2 : Vec4f
  c3 : Vec4f
}

///|
/// Default zero `Vec2f`.
pub impl Default for Vec2f with fn default() {
  { x: 0.0, y: 0.0, }
}

///|
/// Default zero `Vec3f`.
pub impl Default for Vec3f with fn default() {
  { x: 0.0, y: 0.0, z: 0.0, }
}

///|
/// Default zero `Vec4f`.
pub impl Default for Vec4f with fn default() {
  { x: 0.0, y: 0.0, z: 0.0, w: 0.0, }
}

///|
/// Type alias matching WGSL `mat2x2f` naming.
pub type Mat2x2f = Mat2f

///|
/// Type alias matching WGSL `mat3x3f` naming.
pub type Mat3x3f = Mat3f

///|
/// Type alias matching WGSL `mat4x4f` naming.
pub type Mat4x4f = Mat4f

///|
/// Construct a `Mat2f` from its column vectors.
pub fn mat2x2f(c0 : Vec2f, c1 : Vec2f) -> Mat2f {
  { c0, c1, }
}

///|
/// Alias constructor `mat2f` forwarding to `mat2x2f`.
pub fn mat2f(c0 : Vec2f, c1 : Vec2f) -> Mat2f {
  mat2x2f(c0, c1)
}

///|
/// Construct a `Mat3f` from its column vectors.
pub fn mat3x3f(c0 : Vec3f, c1 : Vec3f, c2 : Vec3f) -> Mat3f {
  { c0, c1, c2, }
}

///|
/// Alias constructor `mat3f` forwarding to `mat3x3f`.
pub fn mat3f(c0 : Vec3f, c1 : Vec3f, c2 : Vec3f) -> Mat3f {
  mat3x3f(c0, c1, c2)
}

///|
/// Construct a `Mat4f` from its column vectors.
pub fn mat4x4f(c0 : Vec4f, c1 : Vec4f, c2 : Vec4f, c3 : Vec4f) -> Mat4f {
  { c0, c1, c2, c3, }
}

///|
/// Alias constructor `mat4f` forwarding to `mat4x4f`.
pub fn mat4f(c0 : Vec4f, c1 : Vec4f, c2 : Vec4f, c3 : Vec4f) -> Mat4f {
  mat4x4f(c0, c1, c2, c3)
}

///|
/// 2x2 identity matrix.
pub fn Mat2f::identity() -> Mat2f {
  { c0: vec2f(1.0, 0.0), c1: vec2f(0.0, 1.0), }
}

///|
/// Multiply `Mat2f` by column vector `v`.
pub fn Mat2f::mul_vec(self : Mat2f, v : Vec2f) -> Vec2f {
  self.c0.scale(v.x) + self.c1.scale(v.y)
}

///|
/// Matrix product of two `Mat2f` values.
pub impl Mul for Mat2f with fn mul(self, o) {
  { c0: self.mul_vec(o.c0), c1: self.mul_vec(o.c1), }
}

///|
/// Transpose of `Mat2f`.
pub fn Mat2f::transpose(self : Mat2f) -> Mat2f {
  { c0: vec2f(self.c0.x, self.c1.x), c1: vec2f(self.c0.y, self.c1.y), }
}

///|
/// 3x3 identity matrix.
pub fn Mat3f::identity() -> Mat3f {
  {
    c0: vec3f(1.0, 0.0, 0.0),
    c1: vec3f(0.0, 1.0, 0.0),
    c2: vec3f(0.0, 0.0, 1.0),
  }
}

///|
/// Multiply `Mat3f` by column vector `v`.
pub fn Mat3f::mul_vec(self : Mat3f, v : Vec3f) -> Vec3f {
  self.c0.scale(v.x) + self.c1.scale(v.y) + self.c2.scale(v.z)
}

///|
/// Matrix product of two `Mat3f` values.
pub impl Mul for Mat3f with fn mul(self, o) {
  { c0: self.mul_vec(o.c0), c1: self.mul_vec(o.c1), c2: self.mul_vec(o.c2), }
}

///|
/// Transpose of `Mat3f`.
pub fn Mat3f::transpose(self : Mat3f) -> Mat3f {
  {
    c0: vec3f(self.c0.x, self.c1.x, self.c2.x),
    c1: vec3f(self.c0.y, self.c1.y, self.c2.y),
    c2: vec3f(self.c0.z, self.c1.z, self.c2.z),
  }
}

///|
/// 4x4 identity matrix.
pub fn Mat4f::identity() -> Mat4f {
  {
    c0: vec4f(1.0, 0.0, 0.0, 0.0),
    c1: vec4f(0.0, 1.0, 0.0, 0.0),
    c2: vec4f(0.0, 0.0, 1.0, 0.0),
    c3: vec4f(0.0, 0.0, 0.0, 1.0),
  }
}

///|
/// Multiply `Mat4f` by column vector `v`.
pub fn Mat4f::mul_vec(self : Mat4f, v : Vec4f) -> Vec4f {
  self.c0.scale(v.x) +
  self.c1.scale(v.y) +
  self.c2.scale(v.z) +
  self.c3.scale(v.w)
}

///|
/// Matrix product of two `Mat4f` values.
pub impl Mul for Mat4f with fn mul(self, o) {
  {
    c0: self.mul_vec(o.c0),
    c1: self.mul_vec(o.c1),
    c2: self.mul_vec(o.c2),
    c3: self.mul_vec(o.c3),
  }
}

///|
/// Transpose of `Mat4f`.
pub fn Mat4f::transpose(self : Mat4f) -> Mat4f {
  {
    c0: vec4f(self.c0.x, self.c1.x, self.c2.x, self.c3.x),
    c1: vec4f(self.c0.y, self.c1.y, self.c2.y, self.c3.y),
    c2: vec4f(self.c0.z, self.c1.z, self.c2.z, self.c3.z),
    c3: vec4f(self.c0.w, self.c1.w, self.c2.w, self.c3.w),
  }
}

///|
/// Host scalars accepted by the WGSL-style `f32`/`i32`/`u32` conversions.
pub(open) trait WgslScalar {
  fn wgsl_to_f64(Self) -> Double
  fn wgsl_to_i32(Self) -> Int32
  fn wgsl_to_u32(Self) -> UInt32
}

///|
/// Convert `Double` to WGSL scalar float representation.
pub impl WgslScalar for Double with fn wgsl_to_f64(self) {
  self
}

///|
/// Saturating float-to-`i32` conversion mirroring WGSL `i32(f32)`.
pub impl WgslScalar for Double with fn wgsl_to_i32(self) {
  if self != self {
    0
  } else if self >= 2147483647.0 {
    2147483647
  } else if self <= -2147483648.0 {
    -2147483648
  } else {
    self.trunc().to_int()
  }
}

///|
/// Saturating float-to-`u32` conversion mirroring WGSL `u32(f32)`.
pub impl WgslScalar for Double with fn wgsl_to_u32(self) {
  if self != self || self <= 0.0 {
    0U
  } else if self >= 4294967295.0 {
    0xFFFF_FFFFU
  } else {
    self.trunc().to_int64().to_uint()
  }
}

///|
/// Convert `Int` to WGSL scalar float representation.
pub impl WgslScalar for Int32 with fn wgsl_to_f64(self) {
  self.to_double()
}

///|
/// Identity `i32(Int32)`.
pub impl WgslScalar for Int32 with fn wgsl_to_i32(self) {
  self
}

///|
/// Bit-preserving signed-to-unsigned conversion mirroring WGSL `u32(i32)`.
pub impl WgslScalar for Int32 with fn wgsl_to_u32(self) {
  self.reinterpret_as_uint()
}

///|
/// Convert `UInt` to WGSL scalar float representation.
pub impl WgslScalar for UInt32 with fn wgsl_to_f64(self) {
  self.to_double()
}

///|
/// Bit-preserving unsigned-to-signed conversion mirroring WGSL `i32(u32)`.
pub impl WgslScalar for UInt32 with fn wgsl_to_i32(self) {
  self.reinterpret_as_int()
}

///|
/// Identity `u32(UInt32)`.
pub impl WgslScalar for UInt32 with fn wgsl_to_u32(self) {
  self
}

///|
/// Convert `Bool` to WGSL scalar float representation (`1.0` / `0.0`).
pub impl WgslScalar for Bool with fn wgsl_to_f64(self) {
  if self {
    1.0
  } else {
    0.0
  }
}

///|
/// Boolean conversion mirroring WGSL `i32(bool)`.
pub impl WgslScalar for Bool with fn wgsl_to_i32(self) {
  if self {
    1
  } else {
    0
  }
}

///|
/// Boolean conversion mirroring WGSL `u32(bool)`.
pub impl WgslScalar for Bool with fn wgsl_to_u32(self) {
  if self {
    1U
  } else {
    0U
  }
}

///|
/// Scalar conversion mirroring WGSL `f32(x)`.
pub fn[T : WgslScalar] f32(x : T) -> Double {
  T::wgsl_to_f64(x)
}

///|
/// Scalar conversion mirroring WGSL `i32(x)` (bit-preserving for `u32`, saturating truncation for floats).
pub fn[T : WgslScalar] i32(x : T) -> Int32 {
  T::wgsl_to_i32(x)
}

///|
/// Scalar conversion mirroring WGSL `u32(x)` (bit-preserving for `i32`, saturating truncation for floats).
pub fn[T : WgslScalar] u32(x : T) -> UInt32 {
  T::wgsl_to_u32(x)
}

///|
/// Componentwise float values (`Double`, `Vec2f`, `Vec3f`, `Vec4f`) accepted by the WGSL math helpers.
pub(open) trait FloatLike {
  fn map_f(Self, (Double) -> Double) -> Self
  fn zip_f(Self, Self, (Double, Double) -> Double) -> Self
  fn zip3_f(Self, Self, Self, (Double, Double, Double) -> Double) -> Self
  fn sum_f(Self) -> Double
}

///|
/// `FloatLike` instance for scalar `Double`.
pub impl FloatLike for Double with fn map_f(self, f) {
  f(self)
}

///|
/// Componentwise binary lift for `Double`.
pub impl FloatLike for Double with fn zip_f(self, o, f) {
  f(self, o)
}

///|
/// Componentwise ternary lift for `Double`.
pub impl FloatLike for Double with fn zip3_f(self, b, c, f) {
  f(self, b, c)
}

///|
/// Component sum for `Double`.
pub impl FloatLike for Double with fn sum_f(self) {
  self
}

///|
/// `FloatLike` instance for `Vec2f`.
pub impl FloatLike for Vec2f with fn map_f(self, f) {
  { x: f(self.x), y: f(self.y), }
}

///|
/// Componentwise binary lift for `Vec2f`.
pub impl FloatLike for Vec2f with fn zip_f(self, o, f) {
  { x: f(self.x, o.x), y: f(self.y, o.y), }
}

///|
/// Componentwise ternary lift for `Vec2f`.
pub impl FloatLike for Vec2f with fn zip3_f(self, b, c, f) {
  { x: f(self.x, b.x, c.x), y: f(self.y, b.y, c.y), }
}

///|
/// Component sum for `Vec2f`.
pub impl FloatLike for Vec2f with fn sum_f(self) {
  self.x + self.y
}

///|
/// `FloatLike` instance for `Vec3f`.
pub impl FloatLike for Vec3f with fn map_f(self, f) {
  { x: f(self.x), y: f(self.y), z: f(self.z), }
}

///|
/// Componentwise binary lift for `Vec3f`.
pub impl FloatLike for Vec3f with fn zip_f(self, o, f) {
  { x: f(self.x, o.x), y: f(self.y, o.y), z: f(self.z, o.z), }
}

///|
/// Componentwise ternary lift for `Vec3f`.
pub impl FloatLike for Vec3f with fn zip3_f(self, b, c, f) {
  { x: f(self.x, b.x, c.x), y: f(self.y, b.y, c.y), z: f(self.z, b.z, c.z), }
}

///|
/// Component sum for `Vec3f`.
pub impl FloatLike for Vec3f with fn sum_f(self) {
  self.x + self.y + self.z
}

///|
/// `FloatLike` instance for `Vec4f`.
pub impl FloatLike for Vec4f with fn map_f(self, f) {
  { x: f(self.x), y: f(self.y), z: f(self.z), w: f(self.w), }
}

///|
/// Componentwise binary lift for `Vec4f`.
pub impl FloatLike for Vec4f with fn zip_f(self, o, f) {
  {
    x: f(self.x, o.x),
    y: f(self.y, o.y),
    z: f(self.z, o.z),
    w: f(self.w, o.w),
  }
}

///|
/// Componentwise ternary lift for `Vec4f`.
pub impl FloatLike for Vec4f with fn zip3_f(self, b, c, f) {
  {
    x: f(self.x, b.x, c.x),
    y: f(self.y, b.y, c.y),
    z: f(self.z, b.z, c.z),
    w: f(self.w, b.w, c.w),
  }
}

///|
/// Component sum for `Vec4f`.
pub impl FloatLike for Vec4f with fn sum_f(self) {
  self.x + self.y + self.z + self.w
}

///|
/// Componentwise sine (`@math.sin`).
pub fn[T : FloatLike] sin(x : T) -> T {
  T::map_f(x, v => @math.sin(v))
}

///|
/// Componentwise cosine (`@math.cos`).
pub fn[T : FloatLike] cos(x : T) -> T {
  T::map_f(x, v => @math.cos(v))
}

///|
/// Componentwise tangent (`@math.tan`).
pub fn[T : FloatLike] tan(x : T) -> T {
  T::map_f(x, v => @math.tan(v))
}

///|
/// Componentwise arc sine (`@math.asin`).
pub fn[T : FloatLike] asin(x : T) -> T {
  T::map_f(x, v => @math.asin(v))
}

///|
/// Componentwise arc cosine (`@math.acos`).
pub fn[T : FloatLike] acos(x : T) -> T {
  T::map_f(x, v => @math.acos(v))
}

///|
/// Componentwise arc tangent (`@math.atan`).
pub fn[T : FloatLike] atan(x : T) -> T {
  T::map_f(x, v => @math.atan(v))
}

///|
/// Componentwise two-argument arc tangent (`@math.atan2`).
pub fn[T : FloatLike] atan2(y : T, x : T) -> T {
  T::zip_f(y, x, (yv, xv) => @math.atan2(yv, xv))
}

///|
/// Componentwise square root.
pub fn[T : FloatLike] sqrt(x : T) -> T {
  T::map_f(x, v => v.sqrt())
}

///|
/// Componentwise inverse square root (`1.0 / sqrt(x)`).
pub fn[T : FloatLike] inversesqrt(x : T) -> T {
  T::map_f(x, v => 1.0 / v.sqrt())
}

///|
/// Componentwise natural exponential (`@math.exp`).
pub fn[T : FloatLike] exp(x : T) -> T {
  T::map_f(x, v => @math.exp(v))
}

///|
/// Componentwise base-2 exponential (`pow(2, x)`).
pub fn[T : FloatLike] exp2(x : T) -> T {
  T::map_f(x, v => @math.pow(2.0, v))
}

///|
/// Componentwise natural logarithm (`@math.ln`).
pub fn[T : FloatLike] log(x : T) -> T {
  T::map_f(x, v => @math.ln(v))
}

///|
/// Componentwise base-2 logarithm (`@math.log2`).
pub fn[T : FloatLike] log2(x : T) -> T {
  T::map_f(x, v => @math.log2(v))
}

///|
/// Componentwise power `x^y`.
pub fn[T : FloatLike] pow(x : T, y : T) -> T {
  T::zip_f(x, y, (a, b) => @math.pow(a, b))
}

///|
/// Componentwise absolute value.
pub fn[T : FloatLike] abs(x : T) -> T {
  T::map_f(x, v => v.abs())
}

///|
/// Componentwise WGSL sign (`1.0`, `-1.0`, or `0.0`).
pub fn[T : FloatLike] sign(x : T) -> T {
  T::map_f(x, v => if v > 0.0 { 1.0 } else if v < 0.0 { -1.0 } else { 0.0 })
}

///|
/// Componentwise floor toward negative infinity.
pub fn[T : FloatLike] floor(x : T) -> T {
  T::map_f(x, v => v.floor())
}

///|
/// Componentwise ceiling toward positive infinity.
pub fn[T : FloatLike] ceil(x : T) -> T {
  T::map_f(x, v => v.ceil())
}

///|
/// Componentwise round half to even (WGSL `round`).
pub fn[T : FloatLike] round(x : T) -> T {
  T::map_f(x, round_half_to_even)
}

///|
/// Componentwise truncation toward zero.
pub fn[T : FloatLike] trunc(x : T) -> T {
  T::map_f(x, v => v.trunc())
}

///|
/// Componentwise fractional part `x - floor(x)`.
pub fn[T : FloatLike] fract(x : T) -> T {
  T::map_f(x, v => v - v.floor())
}

///|
/// Componentwise minimum.
pub fn[T : FloatLike] min(a : T, b : T) -> T {
  T::zip_f(a, b, min_f64)
}

///|
/// Componentwise maximum.
pub fn[T : FloatLike] max(a : T, b : T) -> T {
  T::zip_f(a, b, max_f64)
}

///|
/// Componentwise clamp to `[lo, hi]`.
pub fn[T : FloatLike] clamp(x : T, lo : T, hi : T) -> T {
  T::zip3_f(x, lo, hi, (vx, vlo, vhi) => min_f64(max_f64(vx, vlo), vhi))
}

///|
/// Componentwise linear interpolation `a + (b - a) * t`.
pub fn[T : FloatLike] mix(a : T, b : T, t : T) -> T {
  T::zip3_f(a, b, t, (va, vb, vt) => va + (vb - va) * vt)
}

///|
/// Componentwise step function: `1.0` when `x >= edge`, else `0.0`.
pub fn[T : FloatLike] step(edge : T, x : T) -> T {
  T::zip_f(edge, x, (ve, vx) => if vx >= ve { 1.0 } else { 0.0 })
}

///|
/// Componentwise Hermite smoothstep between `edge0` and `edge1`.
pub fn[T : FloatLike] smoothstep(edge0 : T, edge1 : T, x : T) -> T {
  T::zip3_f(edge0, edge1, x, fn(e0, e1, vx) {
    let denom = e1 - e0
    let t = if denom == 0.0 {
      if vx >= e1 {
        1.0
      } else {
        0.0
      }
    } else {
      min_f64(max_f64((vx - e0) / denom, 0.0), 1.0)
    }
    t * t * (3.0 - 2.0 * t)
  })
}

///|
/// Componentwise clamp to `[0.0, 1.0]`.
pub fn[T : FloatLike] saturate(x : T) -> T {
  T::map_f(x, v => min_f64(max_f64(v, 0.0), 1.0))
}

///|
/// Dot product over scalar or float vector values.
pub fn[T : FloatLike] dot(a : T, b : T) -> Double {
  T::zip_f(a, b, (va, vb) => va * vb).sum_f()
}

///|
/// Euclidean norm over scalar or float vector values.
pub fn[T : FloatLike] length(x : T) -> Double {
  dot(x, x).sqrt()
}

///|
/// Euclidean distance between `a` and `b`.
pub fn[T : FloatLike] distance(a : T, b : T) -> Double {
  length(T::zip_f(a, b, (va, vb) => va - vb))
}

///|
/// Unit vector in the direction of `x` (returns zero when `length(x) == 0.0`).
pub fn[T : FloatLike] normalize(x : T) -> T {
  let len = length(x)
  if len == 0.0 {
    x
  } else {
    T::map_f(x, v => v / len)
  }
}

///|
/// Reflection direction `i - 2 * dot(n, i) * n`.
pub fn[T : FloatLike] reflect(i : T, n : T) -> T {
  let k = 2.0 * dot(n, i)
  T::zip_f(i, n, (vi, vn) => vi - k * vn)
}

///|
/// 3D cross product of `a` and `b`.
pub fn cross(a : Vec3f, b : Vec3f) -> Vec3f {
  {
    x: a.y * b.z - a.z * b.y,
    y: a.z * b.x - a.x * b.z,
    z: a.x * b.y - a.y * b.x,
  }
}

///|
/// Component selection mirroring WGSL `select(f, t, cond)`.
pub fn[T] select(f : T, t : T, cond : Bool) -> T {
  if cond {
    t
  } else {
    f
  }
}

///|
/// Host placeholder for WGSL `discard;` (no-op on CPU).
pub fn discard() -> Unit {
  ()
}

///|
/// Host placeholder for WGSL `workgroupBarrier()` (no-op on CPU).
pub fn workgroup_barrier() -> Unit {
  ()
}

///|
/// Host placeholder for WGSL `storageBarrier()` (no-op on CPU).
pub fn storage_barrier() -> Unit {
  ()
}

///|
/// Host placeholder for WGSL `textureBarrier()` (no-op on CPU).
pub fn texture_barrier() -> Unit {
  ()
}

///|
/// Host placeholder for storage buffer annotations (`StorageArray[T]`), scanned
/// textually by `scripts/prebuild.mbtx`.
pub type StorageArray[T] = Array[T]

///|
/// Host placeholder for `@group(1)` module-scope uniform bindings
/// (`UniformVar[T]`), scanned textually by `scripts/prebuild.mbtx`.
#derive(Eq, Debug)
pub(all) struct UniformVar[T] {
  value : T
}

///|
/// Construct a `UniformVar` placeholder holding `value`.
pub fn[T] UniformVar::new(value : T) -> UniformVar[T] {
  { value, }
}

///|
/// Default-initialized `UniformVar` placeholder (`UniformVar::default()`).
pub fn[T : Default] UniformVar::default() -> UniformVar[T] {
  { value: T::default(), }
}

///|
/// Read the host value wrapped in `UniformVar`.
pub fn[T] UniformVar::get(self : UniformVar[T]) -> T {
  self.value
}

///|
/// Host placeholder for `var<workgroup>` module-scope variables
/// (`WorkgroupVar[T]`), scanned textually by `scripts/prebuild.mbtx`.
#derive(Eq, Debug)
pub(all) struct WorkgroupVar[T] {
  mut value : T
}

///|
/// Construct a `WorkgroupVar` placeholder holding `value`.
pub fn[T] WorkgroupVar::new(value : T) -> WorkgroupVar[T] {
  { value, }
}

///|
/// Default-initialized `WorkgroupVar` placeholder (`WorkgroupVar::default()`).
pub fn[T : Default] WorkgroupVar::default() -> WorkgroupVar[T] {
  { value: T::default(), }
}

///|
/// Read the host value wrapped in `WorkgroupVar`.
pub fn[T] WorkgroupVar::get(self : WorkgroupVar[T]) -> T {
  self.value
}

///|
/// Update the host value wrapped in `WorkgroupVar`.
pub fn[T] WorkgroupVar::set(self : WorkgroupVar[T], v : T) -> Unit {
  self.value = v
}

///|
/// Host placeholder for `texture_2d<f32>` bindings (`Texture2d`), scanned
/// textually by `scripts/prebuild.mbtx`.
#derive(Eq, Debug)
pub(all) struct Texture2d {
  width : Int32
  height : Int32
}

///|
/// Host placeholder for `sampler` bindings (`Sampler`), scanned textually by
/// `scripts/prebuild.mbtx`.
#derive(Eq, Debug)
pub(all) struct Sampler {
  filtering : Bool
}
