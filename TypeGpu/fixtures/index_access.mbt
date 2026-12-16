/// @gpu
pub fn f(a : Array[Float], i : Int, o : Vec2f) -> Float {
  let x = a[i]
  let y = o.x
  return x + y
}
