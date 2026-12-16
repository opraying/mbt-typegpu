/// @gpu
pub fn f(a : Float) -> Float {
  let v = [a, 2, 3]
  return v[0] + v[1] + v[2]
}

/// @gpu
pub fn g(a : Array[Float]) -> Float {
  let mut s = 0.0
  for x in a {
    s += x
  }
  return s
}
