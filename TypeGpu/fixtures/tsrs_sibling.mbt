/// @gpu
pub fn helper(a : Float) -> Float {
  a * 2.0
}

pub fn plain_helper(a : Float) -> Float {
  a + 1.0
}

/// @gpu
pub fn main_fn(x : Float) -> Float {
  helper(x) + plain_helper(x)
}
