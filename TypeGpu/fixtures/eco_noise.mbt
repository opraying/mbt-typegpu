/// Port of @typegpu/noise core hashes/generators as pure
/// MoonBit marked fns. The upstream package models generators
/// as stateful slots with `seed.$` mutation; the MoonBit form
/// is functional — each step takes a seed value and returns the
/// next seed (the BPETER sample value is `.y` of the next seed):
///
///   let s1 = bpeter_next(s0)
///   let sample = s1.y
///
/// Not ported: perlin2d/perlin3d (cache-backed permutation
/// layouts in the upstream package; a pure hash-based gradient
/// noise would be a different algorithm) and the shell/slot
/// plumbing (see docs/TSRS_PARITY.md).

/// @gpu
pub fn rotl(x : UInt32, k : UInt32) -> UInt32 {
  (x << k) | (x >> (32U - k))
}

/// @gpu
pub fn u32_to_01(x : UInt32) -> Float {
  f32(x >> 8) * (1.0 / 16777216.0)
}

/// @gpu
pub fn hash(value : UInt32) -> UInt32 {
  let mut x = value ^ (value >> 17)
  x *= 0xED5AD4BB
  x ^= x >> 11
  x *= 0xAC4C1B51
  x ^= x >> 15
  x *= 0x31848BAB
  x ^= x >> 14
  x
}

/// @gpu
pub fn scramble_seed(value : Float) -> UInt32 {
  hash(bitcast_u32(value) ^ 0x4AB57DFB)
}

/// @gpu
pub fn scramble_seed2(value : Vec2f) -> Vec2u {
  vec2u(
    hash(bitcast_u32(value.x) ^ 0x4AB57DFB),
    hash(bitcast_u32(value.y) ^ 0xACDEDA47)
  )
}

/// @gpu
pub fn scramble_seed3(value : Vec3f) -> Vec3u {
  vec3u(
    hash(bitcast_u32(value.x) ^ 0x4AB57DFB),
    hash(bitcast_u32(value.y) ^ 0xACDEDA47),
    hash(bitcast_u32(value.z) ^ 0xBCA0294B)
  )
}

/// @gpu
pub fn scramble_seed4(value : Vec4f) -> Vec4u {
  vec4u(
    hash(bitcast_u32(value.x) ^ 0x4AB57DFB),
    hash(bitcast_u32(value.y) ^ 0xACDEDA47),
    hash(bitcast_u32(value.z) ^ 0xBCA0294B),
    hash(bitcast_u32(value.w) ^ 0xD94A5F35)
  )
}

/// @gpu
pub fn bpeter_seed(value : Float) -> Vec2f {
  let scrambled = scramble_seed(value)
  vec2f(
    u32_to_01(hash(scrambled)) * 2.0 - 1.0,
    u32_to_01(hash(rotl(scrambled, 16U))) * 2.0 - 1.0
  )
}

/// @gpu
pub fn bpeter_next(seed : Vec2f) -> Vec2f {
  let a = dot(seed, vec2f(23.14077926, 232.61690225))
  let b = dot(seed, vec2f(54.47856553, 345.84153136))
  vec2f(
    fract(cos(a) * 136.8168),
    fract(cos(b) * 534.7645)
  )
}

/// @gpu
pub fn bpeter_sample(seed : Vec2f) -> Float {
  bpeter_next(seed).y
}

/// @gpu
pub fn lcg32_next(seed : UInt32) -> UInt32 {
  seed * 0x19660D + 0x3C6EF35F
}

/// @gpu
pub fn lcg32_sample(seed : UInt32) -> Float {
  f32(lcg32_next(seed)) / 4294967296.0
}
