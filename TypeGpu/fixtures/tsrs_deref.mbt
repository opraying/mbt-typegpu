pub let counter = make_counter()

/// @gpu
pub fn deref() -> Float {
  let a = counter.$.x
  counter.$.y += a
  a
}
