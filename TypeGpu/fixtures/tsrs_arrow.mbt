/// @gpu
pub let add_scaled = (a : Float, b : Float) => {
  let s = a + b
  return s * 2.0
}

/// @gpu
let halve = (a : Float) -> Float => {
  return a / 2.0
}

let ignored_arrow = (a : Float) -> Float => {
  return a + 1.0
}

/// @gpu
pub fn control_scale(a : Float) -> Float {
  return a * 3.0
}
