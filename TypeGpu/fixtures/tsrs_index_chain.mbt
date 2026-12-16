/// @gpu
pub fn f(a : Array[Float], i : Int, o : Vec4f) -> Float {
  let p = a
  let x = p[i]
  let y = o.xy
  let z = o.zw
  let n = a[i][i]
  return x + y.x + z.y + n
}
