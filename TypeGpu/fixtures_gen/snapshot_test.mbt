///|
/// Snapshot parity tests: generated registrations (from
/// `TypeGpu/fixtures/*.mbt` via `scripts/prebuild.mbtx`) lowered to
/// WGSL and compared against goldens derived from the TSRS
/// `ts_ext_typegpu` cases' semantics.

///|
fn strip_ws(s : String) -> String {
  let b = StringBuilder()
  let mut in_str = false
  let mut esc = false
  for c in s {
    if esc {
      b.write_char(c)
      esc = false
    } else if in_str && c == '\\' {
      b.write_char(c)
      esc = true
    } else if c == '"' {
      in_str = !in_str
      b.write_char(c)
    } else if in_str || !c.is_whitespace() {
      b.write_char(c)
    }
  }
  b.to_string()
}

///|
fn assert_tinyest(f : @TypeGpu.GpuFn, expected : String) -> Unit {
  try {
    assert_eq(strip_ws(f.to_tinyest()), strip_ws(expected))
  } catch {
    err => abort(err.to_string())
  }
}


///|
test "snapshot logical: tinyest + wgsl" {
  assert_tinyest(
    @fixtures_gen.logical_f_gpu_fn,
    "{v:2,name:\"f\",ast:{params:[{type:\"i\",name:\"a\"},{type:\"i\",name:\"b\"},{type:\"i\",name:\"c\"}],body:[0,[[10,[3,[3,\"a\",\"&&\",\"b\"],\"||\",\"c\"]]]]},externals:{}}",
  )
  assert_eq(
    @fixtures_gen.logical_f_gpu_fn.to_wgsl(),
    "fn f(a: bool, b: bool, c: bool) -> bool {\n  return ((a && b) || c);\n}\n",
  )
}

///|
test "snapshot unary: tinyest + wgsl" {
  assert_tinyest(
    @fixtures_gen.unary_f_gpu_fn,
    "{v:2,name:\"f\",ast:{params:[{type:\"i\",name:\"a\"},{type:\"i\",name:\"b\"}],body:[0,[[13,\"x\",[4,\"-\",\"a\"]],[13,\"y\",[4,\"!\",\"b\"]],[13,\"z\",[4,\"~\",\"a\"]],[13,\"w\",[4,\"+\",\"a\"]],[10,[1,[1,[1,\"x\",\"+\",[105,\"y\",[5,\"1\"],[5,\"0\"]]],\"+\",\"z\"],\"+\",\"w\"]]]]},externals:{}}",
  )
  assert_eq(
    @fixtures_gen.unary_f_gpu_fn.to_wgsl(),
    "fn f(a: f32, b: bool) -> f32 {\n  let x = -(a);\n  let y = !(b);\n  let z = f32(~(i32(a)));\n  let w = (a);\n  return (((x + select(0.0, 1.0, y)) + z) + w);\n}\n",
  )
}

///|
test "snapshot literals: tinyest + wgsl" {
  assert_tinyest(
    @fixtures_gen.literals_f_gpu_fn,
    "{v:2,name:\"f\",ast:{params:[],body:[0,[[13,\"a\",[5,\"1\"]],[13,\"b\",[5,\"1.5\"]],[13,\"c\",[5,\"16\"]],[13,\"d\",[5,\"1000\"]],[13,\"e\",true],[13,\"g\",false],[13,\"h\",[106]],[10,[1,[1,[1,\"a\",\"+\",\"b\"],\"+\",\"c\"],\"+\",\"d\"]]]]},externals:{}}",
  )
  assert_eq(
    @fixtures_gen.literals_f_gpu_fn.to_wgsl(),
    "fn f() -> f32 {\n  let a = 1;\n  let b = 1.5;\n  let c = 16;\n  let d = 1000.0;\n  let e = true;\n  let g = false;\n  let h = 0.0;\n  return (((f32(a) + b) + f32(c)) + d);\n}\n",
  )
}

///|
test "snapshot index_access: wgsl" {
  assert_eq(
    @fixtures_gen.index_access_f_gpu_fn.to_wgsl(),
    "fn f(a: array<f32>, i: i32, o: vec2f) -> f32 {\n  let x = a[i];\n  let y = o.x;\n  return (x + y);\n}\n",
  )
}

///|
test "snapshot numeric_ops: wgsl" {
  assert_eq(
    @fixtures_gen.numeric_ops_main_gpu_fn.to_wgsl(),
    "fn main(a: f32, b: f32) {\n  var c = ((a + b) + 2.0);\n  c += (2.0 * b);\n  count_mutable += 3.0;\n}\n",
  )
}

///|
test "snapshot break_continue: wgsl" {
  assert_eq(
    @fixtures_gen.break_continue_f_gpu_fn.to_wgsl(),
    "fn f(a: i32) -> i32 {\n  var s = 0;\n  for (var i = 0; (i < a); i++) {\n    if ((i == 2)) {\n      continue;\n    }\n    if ((i == 5)) {\n      break;\n    }\n    s += i;\n  }\n  return s;\n}\n",
  )
}

///|
test "snapshot switch: wgsl" {
  assert_eq(
    @fixtures_gen.switch_f_gpu_fn.to_wgsl(),
    "fn f(a: i32) -> i32 {\n  switch (a) {\n    case 1: {\n      return 10;\n    }\n    case 2: {\n      return 20;\n    }\n    default: {\n      return 0;\n    }\n  }\n}\n",
  )
}

///|
test "snapshot externals_calls: wgsl" {
  assert_eq(
    @fixtures_gen.externals_calls_f_gpu_fn.to_wgsl(),
    "fn f() -> f32 {\n  let a = vec4f(1.0, 2.0, 3.0, 4.0).x;\n  let b = ext_runtime().y;\n  return (a + b);\n}\n",
  )
}

///|
test "snapshot break_continue: tinyest" {
  assert_tinyest(
    @fixtures_gen.break_continue_f_gpu_fn,
    "{v:2,name:\"f\",ast:{params:[{type:\"i\",name:\"a\"}],body:[0,[[12,\"s\",[5,\"0\"]],[14,[12,\"i\",[5,\"0\"]],[1,\"i\",\"<\",\"a\"],[102,\"++\",\"i\"],[0,[[11,[1,\"i\",\"===\",[5,\"2\"]],[0,[[16]]]],[11,[1,\"i\",\"===\",[5,\"5\"]],[0,[[17]]]],[2,\"s\",\"+=\",\"i\"]]]],[10,\"s\"]]]},externals:{}}",
  )
}

///|
test "snapshot switch: tinyest" {
  assert_tinyest(
    @fixtures_gen.switch_f_gpu_fn,
    "{v:2,name:\"f\",ast:{params:[{type:\"i\",name:\"a\"}],body:[0,[[19,\"a\",[[[5,\"1\"],[[10,[5,\"10\"]]]],[[5,\"2\"],[[10,[5,\"20\"]]]],[null,[[10,[5,\"0\"]]]]]]]]},externals:{}}",
  )
}

