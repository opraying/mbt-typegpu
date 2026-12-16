pub let count_mutable : Float = 0.0

/// @gpu
pub fn main(a : Float, b : Float) -> Unit {
  let mut c = a + b + 2.0
  c += 2.0 * b
  count_mutable += 3.0
}
