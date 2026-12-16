///|
/// Generator-gap snapshots: object literals (`tinyest-ast-object`,
/// kind 104; WGSL vec-constructor approximation by field count in
/// `wgsl.mbt`) incl. shorthand fields, and `??` coalesce (kind 3
/// logical; WGSL lowering emits the left operand). `assert_tinyest`
/// is reused from `snapshot_test.mbt` (same package).

///|
test "tsrs object literal: tinyest + wgsl" {
  assert_tinyest(
    @fixtures_gen.tsrs_object_f_gpu_fn,
    "{v:2,name:\"f\",ast:{params:[{type:\"i\",name:\"a\"}],body:[0,[[13,\"o\",[104,{x:\"a\",y:[5,\"2\"]}]],[10,[1,[7,\"o\",\"x\"],\"+\",[7,\"o\",\"y\"]]]]]},externals:{}}",
  )
  assert_eq(
    @fixtures_gen.tsrs_object_f_gpu_fn.to_wgsl(),
    "fn f(a: f32) -> f32 {\n  let o = vec2f(a, 2);\n  return (o.x + o.y);\n}\n",
  )
}

///|
test "tsrs object shorthand fields: tinyest + wgsl" {
  assert_tinyest(
    @fixtures_gen.tsrs_object_g_gpu_fn,
    "{v:2,name:\"g\",ast:{params:[{type:\"i\",name:\"x\"},{type:\"i\",name:\"y\"}],body:[0,[[13,\"p\",[104,{x:\"x\",y:\"y\"}]],[10,[1,[7,\"p\",\"x\"],\"+\",[7,\"p\",\"y\"]]]]]},externals:{}}",
  )
  assert_eq(
    @fixtures_gen.tsrs_object_g_gpu_fn.to_wgsl(),
    "fn g(x: f32, y: f32) -> f32 {\n  let p = vec2f(x, y);\n  return (p.x + p.y);\n}\n",
  )
}

///|
test "tsrs coalesce: tinyest + wgsl" {
  assert_tinyest(
    @fixtures_gen.tsrs_coalesce_f_gpu_fn,
    "{v:2,name:\"f\",ast:{params:[{type:\"i\",name:\"a\"},{type:\"i\",name:\"b\"}],body:[0,[[10,[3,\"a\",\"??\",\"b\"]]]]},externals:{}}",
  )
  assert_eq(
    @fixtures_gen.tsrs_coalesce_f_gpu_fn.to_wgsl(),
    "fn f(a: f32, b: f32) -> f32 {\n  return a;\n}\n",
  )
}
