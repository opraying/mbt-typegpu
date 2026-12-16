///|
/// Snapshot tests for arrow-let markers (`tsrs_arrow.mbt`) and
/// `@vertex` / `@fragment` entry markers (`tsrs_entries.mbt`).
/// Referencing the generated lets proves the marked arrows (and
/// the plain-fn control) registered; the unmarked arrow let in
/// `tsrs_arrow.mbt` produced no registration (generator reported
/// 3 marked fns: 2 arrows + control).

///|
test "tsrs arrow add_scaled (no explicit ret): tinyest + wgsl" {
  assert_tinyest(
    @fixtures_gen.tsrs_arrow_add_scaled_gpu_fn,
    "{v:2,name:\"add_scaled\",ast:{params:[{type:\"i\",name:\"a\"},{type:\"i\",name:\"b\"}],body:[0,[[13,\"s\",[1,\"a\",\"+\",\"b\"]],[10,[1,\"s\",\"*\",[5,\"2\"]]]]]},externals:{}}",
  )
  assert_eq(
    @fixtures_gen.tsrs_arrow_add_scaled_gpu_fn.to_wgsl(),
    "fn add_scaled(a: f32, b: f32) -> f32 {\n  let s = (a + b);\n  return (s * 2.0);\n}\n",
  )
}

///|
test "tsrs arrow halve (explicit -> Float ret): tinyest + wgsl" {
  assert_tinyest(
    @fixtures_gen.tsrs_arrow_halve_gpu_fn,
    "{v:2,name:\"halve\",ast:{params:[{type:\"i\",name:\"a\"}],body:[0,[[10,[1,\"a\",\"/\",[5,\"2\"]]]]]},externals:{}}",
  )
  assert_eq(
    @fixtures_gen.tsrs_arrow_halve_gpu_fn.to_wgsl(),
    "fn halve(a: f32) -> f32 {\n  return (a / 2.0);\n}\n",
  )
}

///|
test "tsrs arrow control_scale (plain fn control): tinyest + wgsl" {
  assert_tinyest(
    @fixtures_gen.tsrs_arrow_control_scale_gpu_fn,
    "{v:2,name:\"control_scale\",ast:{params:[{type:\"i\",name:\"a\"}],body:[0,[[10,[1,\"a\",\"*\",[5,\"3\"]]]]]},externals:{}}",
  )
  assert_eq(
    @fixtures_gen.tsrs_arrow_control_scale_gpu_fn.to_wgsl(),
    "fn control_scale(a: f32) -> f32 {\n  return (a * 3.0);\n}\n",
  )
}

///|
test "tsrs entries vs_main (@vertex): entry kind + tinyest + wgsl" {
  assert_eq(
    @fixtures_gen.tsrs_entries_vs_main_gpu_fn.entry,
    @TypeGpu.EntryKind::Vertex,
  )
  assert_tinyest(
    @fixtures_gen.tsrs_entries_vs_main_gpu_fn,
    "{v:2,name:\"vs_main\",ast:{params:[{type:\"i\",name:\"pos\"}],body:[0,[[10,[6,\"vec4f\",[[7,\"pos\",\"x\"],[7,\"pos\",\"y\"],[7,\"pos\",\"z\"],[5,\"1\"]]]]]]},externals:{\"vec4f\":() => vec4f},entry:\"vertex\"}",
  )
  assert_eq(
    @fixtures_gen.tsrs_entries_vs_main_gpu_fn.to_wgsl(),
    "fn vs_main(pos: vec3f) -> vec4f {\n  return vec4f(pos.x, pos.y, pos.z, 1.0);\n}\n",
  )
}

///|
test "tsrs entries fs_main (@fragment): entry kind + tinyest + wgsl" {
  assert_eq(
    @fixtures_gen.tsrs_entries_fs_main_gpu_fn.entry,
    @TypeGpu.EntryKind::Fragment,
  )
  assert_tinyest(
    @fixtures_gen.tsrs_entries_fs_main_gpu_fn,
    "{v:2,name:\"fs_main\",ast:{params:[{type:\"i\",name:\"color\"}],body:[0,[[13,\"r\",[1,[7,\"color\",\"x\"],\"+\",[7,\"color\",\"y\"]]],[10,[6,\"vec4f\",[\"r\",[7,\"color\",\"z\"],[7,\"color\",\"w\"],[5,\"1\"]]]]]]},externals:{\"vec4f\":() => vec4f}}",
  )
  assert_eq(
    @fixtures_gen.tsrs_entries_fs_main_gpu_fn.to_wgsl(),
    "fn fs_main(color: vec4f) -> vec4f {\n  let r = (color.x + color.y);\n  return vec4f(r, color.z, color.w, 1.0);\n}\n",
  )
}
