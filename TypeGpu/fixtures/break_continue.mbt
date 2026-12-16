/// @gpu
pub fn f(a : Int) -> Int {
  let mut s = 0
  for i in 0..<a {
    if i == 2 {
      continue
    }
    if i == 5 {
      break
    }
    s += i
  }
  return s
}
