///|
/// Entry-declaration tests: `@vertex`/`@fragment` stage lines,
/// `@location`/`@builtin`/`@interpolate` parameter prefixes,
/// `ret_attr` return decoration, the bare-`fn` compat rule for
/// undecorated vertex/fragment entries (stage line only when
/// decorations are present), and `full_screen_triangle`.
///
/// All goldens are exact WGSL text; pre-existing bare-fn goldens
/// in `typegpu_test.mbt`/`typegpu_compute_test.mbt` pin the
/// undecorated path byte-for-byte.

///|
fn pa_location(n : Int32) -> @TypeGpu.ParamAttr {
  { location: Some(n), builtin: None, interpolate: None, }
}

///|
fn pa_builtin(name : String) -> @TypeGpu.ParamAttr {
  { location: None, builtin: Some(name), interpolate: None, }
}

///|
fn pa_none() -> @TypeGpu.ParamAttr {
  { location: None, builtin: None, interpolate: None, }
}

///|
fn return_pos() -> @TypeGpu.Stmt {
  @TypeGpu.Stmt::Block([
    @TypeGpu.Stmt::Return(
      Some(
        @TypeGpu.Expr::Call("vec4f", [
          @TypeGpu.Expr::Var("pos"),
          @TypeGpu.Expr::Num("1.0"),
        ]),
      ),
    ),
  ])
}

///|
test "vertex entry: @location + @builtin params, @builtin(position) return" {
  let f = @TypeGpu.GpuFn::new(
    "vs",
    params=[
      { name: "pos", ty: @TypeGpu.WgslType::Vec3f, },
      { name: "vi", ty: @TypeGpu.WgslType::U32, },
    ],
    param_attrs=[pa_location(0), pa_builtin("vertex_index")],
    ret=Some(@TypeGpu.WgslType::Vec4f),
    ret_attr=Some("builtin(position)"),
    entry=@TypeGpu.EntryKind::Vertex,
    body=return_pos(),
  )
  assert_eq(
    f.to_wgsl(),
    "@vertex\nfn vs(@location(0) pos: vec3f, @builtin(vertex_index) vi: u32) -> @builtin(position) vec4f {\n  return vec4f(pos, 1.0);\n}\n",
  )
}

///|
test "fragment entry: ret_attr location(0) triggers @fragment" {
  let f = @TypeGpu.GpuFn::new(
    "fs",
    params=[{ name: "pos", ty: @TypeGpu.WgslType::Vec3f, }],
    ret=Some(@TypeGpu.WgslType::Vec4f),
    ret_attr=Some("location(0)"),
    entry=@TypeGpu.EntryKind::Fragment,
    body=return_pos(),
  )
  assert_eq(
    f.to_wgsl(),
    "@fragment\nfn fs(pos: vec3f) -> @location(0) vec4f {\n  return vec4f(pos, 1.0);\n}\n",
  )
}

///|
test "fragment entry: @builtin(position) vec4f input" {
  let f = @TypeGpu.GpuFn::new(
    "fs",
    params=[{ name: "pos", ty: @TypeGpu.WgslType::Vec4f, }],
    param_attrs=[pa_builtin("position")],
    ret=Some(@TypeGpu.WgslType::Vec4f),
    ret_attr=Some("location(0)"),
    entry=@TypeGpu.EntryKind::Fragment,
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(Some(@TypeGpu.Expr::Var("pos"))),
    ]),
  )
  assert_eq(
    f.to_wgsl(),
    "@fragment\nfn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {\n  return pos;\n}\n",
  )
}

///|
test "fragment entry: @interpolate(flat) and @interpolate(perspective, center)" {
  let f = @TypeGpu.GpuFn::new(
    "fs",
    params=[
      { name: "shade", ty: @TypeGpu.WgslType::F32, },
      { name: "centered", ty: @TypeGpu.WgslType::F32, },
    ],
    param_attrs=[
      { location: Some(0), builtin: None, interpolate: Some("flat"), },
      {
        location: Some(1),
        builtin: None,
        interpolate: Some("perspective, center"),
      },
    ],
    ret=Some(@TypeGpu.WgslType::Vec4f),
    entry=@TypeGpu.EntryKind::Fragment,
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Call("vec4f", [
            @TypeGpu.Expr::Var("shade"),
            @TypeGpu.Expr::Var("centered"),
            @TypeGpu.Expr::Var("shade"),
            @TypeGpu.Expr::Num("1.0"),
          ]),
        ),
      ),
    ]),
  )
  assert_eq(
    f.to_wgsl(),
    "@fragment\nfn fs(@location(0) @interpolate(flat) shade: f32, @location(1) @interpolate(perspective, center) centered: f32) -> vec4f {\n  return vec4f(shade, centered, shade, 1.0);\n}\n",
  )
}

///|
test "bare vertex entry (no attrs / all-None attr) stays bare fn" {
  let bare = @TypeGpu.GpuFn::new(
    "vs",
    params=[{ name: "pos", ty: @TypeGpu.WgslType::Vec3f, }],
    ret=Some(@TypeGpu.WgslType::Vec4f),
    entry=@TypeGpu.EntryKind::Vertex,
    body=return_pos(),
  )
  assert_eq(
    bare.to_wgsl(),
    "fn vs(pos: vec3f) -> vec4f {\n  return vec4f(pos, 1.0);\n}\n",
  )
  let none_attr = @TypeGpu.GpuFn::new(
    "vs2",
    params=[{ name: "pos", ty: @TypeGpu.WgslType::Vec3f, }],
    param_attrs=[pa_none()],
    ret=Some(@TypeGpu.WgslType::Vec4f),
    entry=@TypeGpu.EntryKind::Vertex,
    body=return_pos(),
  )
  assert_eq(
    none_attr.to_wgsl(),
    "fn vs2(pos: vec3f) -> vec4f {\n  return vec4f(pos, 1.0);\n}\n",
  )
}

///|
test "shorter param_attrs: trailing params undecorated" {
  let f = @TypeGpu.GpuFn::new(
    "vs",
    params=[
      { name: "pos", ty: @TypeGpu.WgslType::Vec3f, },
      { name: "uv", ty: @TypeGpu.WgslType::Vec2f, },
    ],
    param_attrs=[pa_location(0)],
    ret=Some(@TypeGpu.WgslType::Vec4f),
    ret_attr=Some("builtin(position)"),
    entry=@TypeGpu.EntryKind::Vertex,
    body=return_pos(),
  )
  assert_eq(
    f.to_wgsl(),
    "@vertex\nfn vs(@location(0) pos: vec3f, uv: vec2f) -> @builtin(position) vec4f {\n  return vec4f(pos, 1.0);\n}\n",
  )
}

///|
test "compute entry: ParamAttr.builtin wins over name convention (not uniform-packed)" {
  let f = @TypeGpu.GpuFn::new(
    "step",
    params=[
      { name: "idx", ty: @TypeGpu.WgslType::Vec3u, },
      { name: "n", ty: @TypeGpu.WgslType::I32, },
    ],
    param_attrs=[pa_builtin("global_invocation_id")],
    entry=@TypeGpu.EntryKind::Compute(8, 8, 1),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::ExprStmt(@TypeGpu.Expr::Var("idx")),
    ]),
  )
  assert_eq(
    f.to_wgsl(),
    "struct step_params { n: i32, };\n@group(0) @binding(0) var<uniform> step_u_params: step_params;\n@compute @workgroup_size(8, 8, 1)\nfn step(@builtin(global_invocation_id) idx: vec3u) {\n  idx;\n}\n",
  )
}

///|
test "full_screen_triangle: @vertex + vertex_index + @builtin(position)" {
  let f = @TypeGpu.full_screen_triangle()
  assert_eq(f.entry, @TypeGpu.EntryKind::Vertex) catch {
    err => abort(err.to_string())
  }
  assert_eq(
    f.to_wgsl(),
    "@vertex\nfn full_screen_triangle(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4f {\n  let positions = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));\n  return vec4f(positions[(vi % u32(3))], 0.0, 1.0);\n}\n",
  )
}

///|
test "tinyest serialization carries entry decorations as extension fields" {
  let f = @TypeGpu.GpuFn::new(
    "vs",
    params=[{ name: "pos", ty: @TypeGpu.WgslType::Vec3f, }],
    param_attrs=[pa_location(0)],
    ret=Some(@TypeGpu.WgslType::Vec4f),
    ret_attr=Some("builtin(position)"),
    entry=@TypeGpu.EntryKind::Vertex,
    body=return_pos(),
  )
  let text = f.to_tinyest()
  assert_eq(text.contains("entry:\"vertex\""), true) catch {
    err => abort(err.to_string())
  }
  assert_eq(text.contains("param_attrs:[{location:0}]"), true) catch {
    err => abort(err.to_string())
  }
  assert_eq(text.contains("ret_attr:\"builtin(position)\""), true) catch {
    err => abort(err.to_string())
  }
  assert_contains(text, "\"vs\"")
}

///|
test "entries struct IO: vertex ret_fields emit struct + object return" {
  let wgsl = @TypeGpu.full_screen_triangle_uv().to_wgsl()
  assert_contains(wgsl, "struct full_screen_triangle_uv_out {")
  assert_contains(wgsl, "@builtin(position) pos: vec4f")
  assert_contains(wgsl, "@location(0) uv: vec2f")
  assert_contains(wgsl, "@vertex\n")
  assert_contains(wgsl, "return full_screen_triangle_uv_out(")
  assert_contains(wgsl, "-> full_screen_triangle_uv_out")
}
