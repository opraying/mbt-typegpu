/// @gpu
pub fn outer(x : Float) -> Float {
  /// @gpu
  fn inner(a : Float) -> Float {
    a * 3.0
  }
  inner(x) + 1.0
}

/// @gpu
pub fn outer2(x : Float) -> Float {
  if x > 0.0 {
    /// @gpu
    fn pos(a : Float) -> Float {
      a + 2.0
    }
    return pos(x)
  } else {
    return x
  }
}
