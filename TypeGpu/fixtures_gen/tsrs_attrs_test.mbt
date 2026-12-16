///|
/// Snapshot tests for param-attribute syntax (`tsrs_attrs.mbt`):
/// trailing `// @location(...)` / `@builtin(...)` /
/// `@interpolate(...)` comments on parameters and a
/// `/// @ret(...)` doc line for the return decoration. Attrs
/// trigger the `@vertex`/`@fragment` stage line (entries compat
/// rule); the plain `@gpu` control emits no `param_attrs` and
/// lowers to a bare `fn`.

///|
test "tsrs attrs vs_main (@vertex): param_attrs + ret_attr + wgsl" {
  let f = @fixtures_gen.tsrs_attrs_attrs_vs_main_gpu_fn
  assert_eq(f.entry, @TypeGpu.EntryKind::Vertex)
  assert_eq(f.param_attrs.length(), 3)
  assert_eq(f.param_attrs[0].location, Some(0))
  assert_eq(f.param_attrs[0].builtin, None)
  assert_eq(f.param_attrs[0].interpolate, None)
  assert_eq(f.param_attrs[1].location, Some(1))
  assert_eq(f.param_attrs[2].builtin, Some("vertex_index"))
  assert_eq(f.param_attrs[2].location, None)
  assert_eq(f.ret_attr, Some("builtin(position)"))
  assert_eq(
    f.to_wgsl(),
    "@vertex\nfn attrs_vs_main(@location(0) pos: vec3f, @location(1) uv: vec2f, @builtin(vertex_index) vi: u32) -> @builtin(position) vec4f {\n  let x = (pos.x + uv.x);\n  let y = (pos.y + uv.y);\n  return vec4f(x, y, pos.z, f32(vi));\n}\n",
  )
}

///|
test "tsrs attrs fs_main (@fragment): interpolate + builtin + wgsl" {
  let f = @fixtures_gen.tsrs_attrs_attrs_fs_main_gpu_fn
  assert_eq(f.entry, @TypeGpu.EntryKind::Fragment)
  assert_eq(f.param_attrs.length(), 2)
  assert_eq(f.param_attrs[0].location, Some(0))
  assert_eq(f.param_attrs[0].interpolate, Some("flat"))
  assert_eq(f.param_attrs[1].builtin, Some("front_facing"))
  assert_eq(f.ret_attr, Some("location(0)"))
  assert_eq(
    f.to_wgsl(),
    "@fragment\nfn attrs_fs_main(@location(0) @interpolate(flat) shade: f32, @builtin(front_facing) ff: bool) -> @location(0) vec4f {\n  let base = select(0.0, shade, ff);\n  return vec4f(base, shade, 0.0, 1.0);\n}\n",
  )
}

///|
test "tsrs attrs control (@gpu, no attrs): no param_attrs, bare fn" {
  let f = @fixtures_gen.tsrs_attrs_attrs_control_gpu_fn
  assert_eq(f.param_attrs.length(), 0)
  assert_eq(f.ret_attr, None)
  assert_eq(f.to_wgsl().contains("@location"), false)
  assert_eq(
    f.to_wgsl(),
    "fn attrs_control(a: f32, b: f32) -> f32 {\n  return ((a * b) + 1.0);\n}\n",
  )
}
