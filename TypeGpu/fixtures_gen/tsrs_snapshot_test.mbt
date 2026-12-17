///|
/// TSRS snapshot parity tests for categories not covered by
/// `snapshot_test.mbt`: externals with args / comptime scalars /
/// repeated usages / computed access (`externals-calls`,
/// `externals-multiple-usages-of-one-external`,
/// `externals-computed-prop-access`), array literals and for-of
/// (`tinyest-ast-array`, `tinyest-ast-for-of`), nested index /
/// swizzle-member chains (`tinyest-ast-index-access`), and literal
/// edges (`tinyest-ast-literals`, `tinyest-ast-unary`).
/// `assert_tinyest` / `strip_ws` are reused from
/// `snapshot_test.mbt` (same package).

///|
test "tsrs externals f: calls with args + comptime inlining (wgsl)" {
  assert_eq(
    @fixtures_gen.tsrs_externals_f_gpu_fn.to_wgsl(),
    "fn f(a: f32) -> f32 {\n  let a1 = sin(a);\n  let b = cos((a * 2.5));\n  let c = vec3f(1.0, 2.0, 3.0).z;\n  let d = 7;\n  return ((((a1 + b) + c) + f32(d)) + 2.5);\n}\n",
  )
}

///|
test "tsrs externals g: repeated nested member usages + computed access" {
  assert_tinyest(
    @fixtures_gen.tsrs_externals_g_gpu_fn, "{v:2,name:\"g\",ast:{params:[{type:\"i\",name:\"o\"}],body:[0,[[13,\"a\",[7,\"cfg\",\"multiplier\"]],[13,\"b\",[7,\"cfg\",\"zero\"]],[13,\"c\",[7,\"cfg\",\"multiplier\"]],[13,\"d\",[8,\"o\",[103,\"k\"]]],[10,[1,[1,[1,\"a\",\"+\",\"b\"],\"+\",\"c\"],\"+\",\"d\"]]]]},externals:{\"cfg.multiplier\":() => cfg.multiplier,\"cfg.zero\":() => cfg.zero}}",
  )
  assert_eq(
    @fixtures_gen.tsrs_externals_g_gpu_fn.to_wgsl(),
    "fn g(o: vec2f) -> f32 {\n  let a = cfg.multiplier;\n  let b = cfg.zero;\n  let c = cfg.multiplier;\n  let d = o.k;\n  return (((a + b) + c) + d);\n}\n",
  )
}

///|
test "tsrs array literal (tinyest-ast-array): tinyest + wgsl" {
  assert_tinyest(
    @fixtures_gen.tsrs_array_forof_f_gpu_fn, "{v:2,name:\"f\",ast:{params:[{type:\"i\",name:\"a\"}],body:[0,[[13,\"v\",[100,[\"a\",[5,\"2\"],[5,\"3\"]]]],[10,[1,[1,[8,\"v\",[5,\"0\"]],\"+\",[8,\"v\",[5,\"1\"]]],\"+\",[8,\"v\",[5,\"2\"]]]]]]},externals:{}}",
  )
  assert_eq(
    @fixtures_gen.tsrs_array_forof_f_gpu_fn.to_wgsl(),
    "fn f(a: f32) -> f32 {\n  let v = array<f32, 3>(a, f32(2), f32(3));\n  return ((v[0] + v[1]) + v[2]);\n}\n",
  )
}

///|
test "tsrs for-of (tinyest-ast-for-of): tinyest + wgsl" {
  assert_tinyest(
    @fixtures_gen.tsrs_array_forof_g_gpu_fn, "{v:2,name:\"g\",ast:{params:[{type:\"i\",name:\"a\"}],body:[0,[[12,\"s\",[5,\"0\"]],[18,[13,\"x\"],\"a\",[0,[[2,\"s\",\"+=\",\"x\"]]]],[10,\"s\"]]]},externals:{}}",
  )
  assert_eq(
    @fixtures_gen.tsrs_array_forof_g_gpu_fn.to_wgsl(),
    "fn g(a: array<f32>) -> f32 {\n  var s = 0.0;\n  for (var _idx1 = 0u; _idx1 < arrayLength(a); _idx1++) {\n    let x = a[_idx1];\n    s += x;\n  }\n  return s;\n}\n",
  )
}

///|
test "tsrs index chain: alias + nested index + swizzles" {
  assert_tinyest(
    @fixtures_gen.tsrs_index_chain_f_gpu_fn, "{v:2,name:\"f\",ast:{params:[{type:\"i\",name:\"a\"},{type:\"i\",name:\"i\"},{type:\"i\",name:\"o\"}],body:[0,[[13,\"p\",\"a\"],[13,\"x\",[8,\"p\",\"i\"]],[13,\"y\",[7,\"o\",\"xy\"]],[13,\"z\",[7,\"o\",\"zw\"]],[13,\"n\",[8,[8,\"a\",\"i\"],\"i\"]],[10,[1,[1,[1,\"x\",\"+\",[7,\"y\",\"x\"]],\"+\",[7,\"z\",\"y\"]],\"+\",\"n\"]]]]},externals:{}}",
  )
  assert_eq(
    @fixtures_gen.tsrs_index_chain_f_gpu_fn.to_wgsl(),
    "fn f(a: array<f32>, i: i32, o: vec4f) -> f32 {\n  let p = a;\n  let x = p[i];\n  let y = o.xy;\n  let z = o.zw;\n  let n = a[i][i];\n  return (((x + y.x) + z.y) + n);\n}\n",
  )
}

///|
test "tsrs literals edge: negative + hex + negative exponent" {
  assert_tinyest(
    @fixtures_gen.tsrs_literals_edge_f_gpu_fn, "{v:2,name:\"f\",ast:{params:[],body:[0,[[13,\"a\",[4,\"-\",[5,\"1\"]]],[13,\"b\",[4,\"-\",[5,\"1.5\"]]],[13,\"c\",[5,\"255\"]],[13,\"d\",[5,\"0.02\"]],[13,\"e\",[4,\"-\",[5,\"16\"]]],[10,[1,[1,[1,[1,\"a\",\"+\",\"b\"],\"+\",\"c\"],\"+\",\"d\"],\"+\",\"e\"]]]]},externals:{}}",
  )
  assert_eq(
    @fixtures_gen.tsrs_literals_edge_f_gpu_fn.to_wgsl(),
    "fn f() -> f32 {\n  let a = -(1);\n  let b = -(1.5);\n  let c = 255;\n  let d = 0.02;\n  let e = -(16);\n  return ((((f32(a) + b) + f32(c)) + d) + f32(e));\n}\n",
  )
}

///|
test "bitwise ops fixture: wgsl for & | ^ << >> and compound assigns" {
  assert_eq(
    @fixtures_gen.bitwise_ops_bitwise_mix_gpu_fn.to_wgsl(),
    "fn bitwise_mix(a: u32, b: u32) -> u32 {\n  let x = ((a & b) | u32(2));\n  let y = (x ^ (a << u32(2)));\n  let z = (y >> u32(1));\n  return (z & u32(255));\n}\n",
  )
  assert_eq(
    @fixtures_gen.bitwise_ops_shift_accum_gpu_fn.to_wgsl(),
    "fn shift_accum(a: u32) -> u32 {\n  var acc = a;\n  acc <<= u32(3);\n  acc |= u32(1);\n  acc &= u32(65535);\n  acc >>= u32(2);\n  acc ^= u32(5);\n  return acc;\n}\n",
  )
}

///|
test "tsrs computed external access (externals-computed-prop-access)" {
  assert_tinyest(
    @fixtures_gen.tsrs_computed_ext_computed_gpu_fn, "{v:2,name:\"computed\",ast:{params:[],body:[0,[[13,\"a\",[8,\"ext\",[103,\"n\"]]],\"a\"]]},externals:{\"ext\":() => ext}}",
  )
  assert_eq(
    @fixtures_gen.tsrs_computed_ext_computed_gpu_fn.to_wgsl(),
    "fn computed() -> f32 {\n  let a = ext.n;\n  return a;\n}\n",
  )
}

///|
test "tsrs index access co-located (tinyest-ast-index-access)" {
  assert_tinyest(
    @fixtures_gen.tsrs_index_access_f_gpu_fn, "{v:2,name:\"f\",ast:{params:[{type:\"i\",name:\"a\"},{type:\"i\",name:\"i\"},{type:\"i\",name:\"o\"}],body:[0,[[13,\"x\",[8,\"a\",\"i\"]],[13,\"y\",[8,\"o\",[103,\"k\"]]],[10,[1,\"x\",\"+\",\"y\"]]]]},externals:{}}",
  )
  assert_eq(
    @fixtures_gen.tsrs_index_access_f_gpu_fn.to_wgsl(),
    "fn f(a: array<f32>, i: i32, o: vec2f) -> f32 {\n  let x = a[i];\n  let y = o.k;\n  return (x + y);\n}\n",
  )
}

///|
test "tsrs logical + coalesce nested (tinyest-ast-logical)" {
  assert_tinyest(
    @fixtures_gen.tsrs_logical_coalesce_f_gpu_fn, "{v:2,name:\"f\",ast:{params:[{type:\"i\",name:\"a\"},{type:\"i\",name:\"b\"},{type:\"i\",name:\"c\"}],body:[0,[[10,[3,[3,\"a\",\"&&\",\"b\"],\"||\",[3,\"c\",\"??\",\"a\"]]]]]},externals:{}}",
  )
  // `??` degrades to its left operand in WGSL lowering (documented
  // approximation: numbers/bools are never null in typed WGSL).
  assert_eq(
    @fixtures_gen.tsrs_logical_coalesce_f_gpu_fn.to_wgsl(),
    "fn f(a: bool, b: bool, c: bool) -> bool {\n  return ((a && b) || c);\n}\n",
  )
}

///|
test "tsrs method geo + multi-line call args" {
  assert_eq(
    @fixtures_gen.tsrs_method_geo_geo_gpu_fn.to_wgsl(),
    "fn geo(v: vec3f) -> f32 {\n  let n = normalize(v);\n  let l = length(v);\n  let d = dot(v, n);\n  let a = abs(v);\n  return ((d + l) + a.x);\n}\n",
  )
  assert_eq(
    @fixtures_gen.tsrs_method_geo_multi_gpu_fn.to_wgsl(),
    "fn multi(v: vec4f) -> vec4f {\n  return clamp(v, vec4f(0.0, 0.0, 0.0, 0.0), vec4f(1.0, 1.0, 1.0, 1.0));\n}\n",
  )
}

///|
test "tsrs sibling calls: FnRef single-fn vs lower_module body inclusion" {
  assert_eq(
    @fixtures_gen.tsrs_sibling_main_fn_gpu_fn.to_wgsl(),
    "fn main_fn(x: f32) -> f32 {\n  return (helper(x) + plain_helper(x));\n}\n",
  )
  assert_eq(
    @TypeGpu.lower_module([
      @fixtures_gen.tsrs_sibling_main_fn_gpu_fn, @fixtures_gen.tsrs_sibling_helper_gpu_fn,
    ]),
    "fn main_fn(x: f32) -> f32 {\n  return (helper(x) + plain_helper(x));\n}\n\nfn helper(a: f32) -> f32 {\n  return (a * 2.0);\n}\n",
  )
}

///|
test "tsrs externals calls tinyest externals map (externals-calls)" {
  assert_tinyest(
    @fixtures_gen.externals_calls_f_gpu_fn, "{v:2,name:\"f\",ast:{params:[],body:[0,[[13,\"a\",[7,\"ext_comptime\",\"x\"]],[13,\"b\",[7,[6,\"ext_runtime\",[]],\"y\"]],[10,[1,\"a\",\"+\",\"b\"]]]]},externals:{\"ext_comptime.x\":() => 1,\"ext_comptime\":() => [1,2,3,4],\"ext_runtime\":() => ext_runtime}}",
  )
}

///|
test "tsrs deref member (externals-dereference / shells-wraps-globalt shapes)" {
  assert_tinyest(
    @fixtures_gen.tsrs_deref_deref_gpu_fn, "{v:2,name:\"deref\",ast:{params:[],body:[0,[[13,\"a\",[7,[7,\"counter\",\"$\"],\"x\"]],[2,[7,[7,\"counter\",\"$\"],\"y\"],\"+=\",\"a\"],\"a\"]]},externals:{\"counter.x\":() => counter.x,\"counter.y\":() => counter.y}}",
  )
  assert_eq(
    @fixtures_gen.tsrs_deref_deref_gpu_fn.to_wgsl(),
    "fn deref() -> f32 {\n  let a = counter.x;\n  counter.y += a;\n  return a;\n}\n",
  )
}

///|
test "tsrs nested marked fns lift to top-level registrations" {
  assert_eq(
    @fixtures_gen.tsrs_nested_outer_gpu_fn.to_wgsl(),
    "fn outer(x: f32) -> f32 {\n  {\n  }\n  return (inner(x) + 1.0);\n}\n",
  )
  assert_eq(
    @TypeGpu.lower_module([
      @fixtures_gen.tsrs_nested_outer_gpu_fn, @fixtures_gen.tsrs_nested_inner_gpu_fn,
    ]),
    "fn outer(x: f32) -> f32 {\n  {\n  }\n  return (inner(x) + 1.0);\n}\n\nfn inner(a: f32) -> f32 {\n  return (a * 3.0);\n}\n",
  )
}
