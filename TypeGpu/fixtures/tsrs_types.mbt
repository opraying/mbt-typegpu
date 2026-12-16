/// @gpu
pub fn boolvec_pick(a : Vec2f, b : Vec2f) -> Vec2f {
  let m = a < b
  return if m { a } else { b }
}

/// @gpu
pub fn frexp_parts(x : Float) -> Float {
  let m = frexp(x).mantissa
  let e = frexp(x).exp
  return m + f32(e)
}

/// @gpu
pub fn modf_parts(x : Float) -> Float {
  let fr = modf(x).fract
  let wh = modf(x).whole
  return fr + wh
}

/// @gpu
pub fn method_abs(x : Float) -> Float {
  return x.abs()
}

/// @gpu
pub fn method_clamp(v : Vec2f) -> Vec2f {
  let c = v.clamp(vec2f(0.0, 0.0), vec2f(1.0, 1.0))
  return c
}

/// @gpu
pub fn bitcast_conv(u : UInt) -> Float {
  return bitcast_f32(u)
}

/// @gpu
pub let counter : StorageArray[AtomicU32] = []

/// @gpu
pub fn atomic_add(idx : Int, delta : UInt) -> UInt {
  return atomicAdd(counter[idx], delta)
}

/// @gpu
pub fn texture_sample(tex : Texture2d, samp : SamplerT, uv : Vec2f) -> Vec4f {
  return textureSample(tex, samp, uv)
}
