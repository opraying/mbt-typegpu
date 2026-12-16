/// @gpu
pub fn bitwise_mix(a : UInt32, b : UInt32) -> UInt32 {
  let x = a & b | 2
  let y = x ^ (a << 2)
  let z = y >> 1
  z & 0xFF
}

/// @gpu
pub fn shift_accum(a : UInt32) -> UInt32 {
  let mut acc = a
  acc <<= 3
  acc |= 1
  acc &= 0xFFFF
  acc >>= 2
  acc ^= 5
  acc
}
