/// @gpu
pub fn f(a : Float, b : Bool) -> Float {
  let x = -a
  let y = !b
  let z = ~a
  let w = +a
  return x + (if y { 1.0 } else { 0.0 }) + z + w
}
