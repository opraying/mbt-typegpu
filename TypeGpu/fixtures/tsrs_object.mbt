/// @gpu
pub fn f(a : Float) -> Float {
  let o = { x: a, y: 2 }
  return o.x + o.y
}

/// @gpu
pub fn g(x : Float, y : Float) -> Float {
  let p = { x, y }
  return p.x + p.y
}
