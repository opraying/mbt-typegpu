///|
/// Pipeline-inference tests (`pipeline.mbt`): pure vertex-attrib
/// coverage (`check_vertex_attribs` returning `String?`), target
/// resolution, and `FakeExecutor` round-trips for
/// `create_render_pipeline2` / `create_compute_pipeline2`
/// (recorded WGSL, entry points, targets, vertex buffers, and
/// layouts) — no real GPU needed, works on native and js.

///|
fn pipe_pa_location(n : Int32) -> @TypeGpu.ParamAttr {
  { location: Some(n), builtin: None, interpolate: None, }
}

///|
fn pipe_pa_builtin(name : String) -> @TypeGpu.ParamAttr {
  { location: None, builtin: Some(name), interpolate: None, }
}

///|
fn pipe_assert_contains(haystack : String, needle : String) -> Unit {
  assert_eq(haystack.contains(needle), true) catch {
    err => abort(err.to_string())
  }
}

///|
fn pipe_vertex_fn() -> @TypeGpu.GpuFn {
  @TypeGpu.GpuFn::new(
    "vs",
    params=[
      { name: "pos", ty: @TypeGpu.WgslType::Vec3f, },
      { name: "uv", ty: @TypeGpu.WgslType::Vec2f, },
    ],
    param_attrs=[pipe_pa_location(0), pipe_pa_location(1)],
    ret=Some(@TypeGpu.WgslType::Vec4f),
    ret_attr=Some("builtin(position)"),
    entry=@TypeGpu.EntryKind::Vertex,
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Call("vec4f", [
            @TypeGpu.Expr::Var("pos"),
            @TypeGpu.Expr::Num("1.0"),
          ]),
        ),
      ),
    ]),
  )
}

///|
fn pipe_fragment_fn() -> @TypeGpu.GpuFn {
  @TypeGpu.GpuFn::new(
    "fs",
    ret=Some(@TypeGpu.WgslType::Vec4f),
    ret_attr=Some("location(0)"),
    entry=@TypeGpu.EntryKind::Fragment,
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Call("vec4f", [
            @TypeGpu.Expr::Num("1.0"),
            @TypeGpu.Expr::Num("0.0"),
            @TypeGpu.Expr::Num("0.0"),
            @TypeGpu.Expr::Num("1.0"),
          ]),
        ),
      ),
    ]),
  )
}

///|
fn pipe_compute_fn() -> @TypeGpu.GpuFn {
  @TypeGpu.GpuFn::new(
    "step",
    params=[{ name: "x", ty: @TypeGpu.WgslType::I32, }],
    entry=@TypeGpu.EntryKind::Compute(8, 8, 1),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Assign(
        @TypeGpu.Expr::Index(
          @TypeGpu.Expr::Var("cells"),
          @TypeGpu.Expr::Call("u32", [@TypeGpu.Expr::Var("x")]),
        ),
        "=",
        @TypeGpu.Expr::Call("u32", [@TypeGpu.Expr::Num("1")]),
      ),
    ]),
    storage=[("cells", @TypeGpu.WgslType::U32)],
  )
}

///|
fn pipe_vertex_layout() -> @TypeGpu.VertexLayoutInfo {
  @TypeGpu.vertex_layout_for(
    @TypeGpu.StructOf("Vert", [
      ("pos", @TypeGpu.Layout::Vec3f),
      ("uv", @TypeGpu.Layout::Vec2f),
    ]),
  )
}

///|
test "pipeline check_vertex_attribs: matching locations pass" {
  let result = @TypeGpu.check_vertex_attribs(pipe_vertex_fn(), [
    pipe_vertex_layout(),
  ])
  assert_eq(result, None) catch {
    err => abort(err.to_string())
  }
  // Extra attributes the shader does not consume are allowed:
  // a third field at location 2 does not fail the check.
  let wide = @TypeGpu.vertex_layout_for(
    @TypeGpu.StructOf("Wide", [
      ("pos", @TypeGpu.Layout::Vec3f),
      ("uv", @TypeGpu.Layout::Vec2f),
      ("shade", @TypeGpu.Layout::F32),
    ]),
  )
  assert_eq(@TypeGpu.check_vertex_attribs(pipe_vertex_fn(), [wide]), None) catch {
    err => abort(err.to_string())
  }
  // Builtin-only params (full_screen_triangle's vertex_index)
  // need no vertex buffers at all.
  assert_eq(
    @TypeGpu.check_vertex_attribs(@TypeGpu.full_screen_triangle(), []),
    None,
  ) catch {
    err => abort(err.to_string())
  }
}

///|
test "pipeline check_vertex_attribs: missing and duplicate locations fail" {
  // Missing: only location 0 is declared, uv needs location 1.
  let pos_only = @TypeGpu.vertex_layout_for(
    @TypeGpu.StructOf("PosOnly", [("pos", @TypeGpu.Layout::Vec3f)]),
  )
  let missing = @TypeGpu.check_vertex_attribs(pipe_vertex_fn(), [pos_only])
  match missing {
    Some(msg) => {
      pipe_assert_contains(msg, "uv")
      pipe_assert_contains(msg, "@location(1)")
    }
    None => abort("expected a missing-location mismatch")
  }
  // Duplicate across layouts: both layouts declare location 0
  // (vertex_layout_for numbers each layout from 0).
  let dup = @TypeGpu.check_vertex_attribs(pipe_vertex_fn(), [
    pipe_vertex_layout(),
    pipe_vertex_layout(),
  ])
  match dup {
    Some(msg) => pipe_assert_contains(msg, "duplicate")
    None => abort("expected a duplicate-location mismatch")
  }
  // Duplicate @location among the vertex parameters themselves.
  let dup_params = @TypeGpu.GpuFn::new(
    "vs_dup",
    params=[
      { name: "a", ty: @TypeGpu.WgslType::Vec3f, },
      { name: "b", ty: @TypeGpu.WgslType::Vec3f, },
    ],
    param_attrs=[pipe_pa_location(0), pipe_pa_location(0)],
    ret=Some(@TypeGpu.WgslType::Vec4f),
    ret_attr=Some("builtin(position)"),
    entry=@TypeGpu.EntryKind::Vertex,
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(Some(@TypeGpu.Expr::Var("a"))),
    ]),
  )
  let dup_param_result = @TypeGpu.check_vertex_attribs(dup_params, [
    pipe_vertex_layout(),
  ])
  match dup_param_result {
    Some(msg) => pipe_assert_contains(msg, "duplicate")
    None => abort("expected a duplicate-param-location mismatch")
  }
  // Negative location on a parameter.
  let neg_params = @TypeGpu.GpuFn::new(
    "vs_neg",
    params=[{ name: "a", ty: @TypeGpu.WgslType::Vec3f, }],
    param_attrs=[pipe_pa_location(-1)],
    ret=Some(@TypeGpu.WgslType::Vec4f),
    ret_attr=Some("builtin(position)"),
    entry=@TypeGpu.EntryKind::Vertex,
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(Some(@TypeGpu.Expr::Var("a"))),
    ]),
  )
  let neg_result = @TypeGpu.check_vertex_attribs(neg_params, [
    pipe_vertex_layout(),
  ])
  match neg_result {
    Some(msg) => pipe_assert_contains(msg, "negative")
    None => abort("expected a negative-location mismatch")
  }
  // A builtin-only vertex fn with a stray location param attr set
  // is still fine when the location is covered; sanity-check the
  // helper for the builtin constructor used in entries tests.
  ignore(pipe_pa_builtin("vertex_index"))
}

///|
test "pipeline resolve_color_targets: explicit wins, else derived opaque" {
  let explicit : @gpu.ColorTargetState = {
    format: @gpu.TextureFormat::BGRA8Unorm,
    blend: None,
    write_mask: @gpu.COLOR_WRITE_ALL,
  }
  let with_explicit = @TypeGpu.PipelineDesc::new(
    pipe_vertex_fn(),
    fragment=pipe_fragment_fn(),
    targets=[explicit],
    format=@gpu.TextureFormat::RGBA8Unorm,
  )
  let resolved = @TypeGpu.resolve_color_targets(with_explicit)
  assert_eq(resolved.length(), 1) catch {
    err => abort(err.to_string())
  }
  assert_eq(resolved[0].format, @gpu.TextureFormat::BGRA8Unorm) catch {
    err => abort(err.to_string())
  }
  // Derived: single opaque target at desc.format.
  let derived_desc = @TypeGpu.PipelineDesc::new(
    pipe_vertex_fn(),
    fragment=pipe_fragment_fn(),
    format=@gpu.TextureFormat::BGRA8Unorm,
  )
  let derived = @TypeGpu.resolve_color_targets(derived_desc)
  assert_eq(derived.length(), 1) catch {
    err => abort(err.to_string())
  }
  assert_eq(derived[0].format, @gpu.TextureFormat::BGRA8Unorm) catch {
    err => abort(err.to_string())
  }
  assert_eq(derived[0].write_mask, @gpu.COLOR_WRITE_ALL) catch {
    err => abort(err.to_string())
  }
  match derived[0].blend {
    None => ()
    Some(_) => abort("derived target must be opaque (blend=None)")
  }
}

///|
test "pipeline create_render_pipeline2 on FakeExecutor records module and pipeline" {
  let fake = @gpu.FakeExecutor::new()
  let device = @gpu.GpuDevice::new(fake)
  let desc = @TypeGpu.PipelineDesc::new(
    pipe_vertex_fn(),
    fragment=pipe_fragment_fn(),
    vertex_layouts=[pipe_vertex_layout()],
    format=@gpu.TextureFormat::BGRA8Unorm,
  )
  ignore(@TypeGpu.create_render_pipeline2(device, desc, label="render"))
  // Temporary shader module is released once the pipeline is created.
  assert_eq(fake.shaders.length(), 0) catch {
    err => abort(err.to_string())
  }
  assert_true(fake.calls.any(fn(c) { c.has_prefix("create_shader ") }))
  assert_true(fake.calls.any(fn(c) { c.has_prefix("releaseShader ") }))
  let wgsl = @TypeGpu.lower_module([pipe_vertex_fn(), pipe_fragment_fn()])
  pipe_assert_contains(wgsl, "@vertex\n")
  pipe_assert_contains(wgsl, "@fragment\n")
  pipe_assert_contains(wgsl, "fn vs(")
  pipe_assert_contains(wgsl, "fn fs(")
  pipe_assert_contains(wgsl, "@location(0)")
  // One recorded render pipeline: auto layout (0), named entries,
  // derived target at BGRA8Unorm, one vertex buffer (stride 20:
  // vec3f + vec2f packed) with locations 0 and 1.
  assert_eq(fake.render_pipelines.length(), 1) catch {
    err => abort(err.to_string())
  }
  for (_, recorded) in fake.render_pipelines {
    assert_eq(recorded.layout, 0U) catch {
      err => abort(err.to_string())
    }
    assert_eq(recorded.vertex_entry_point, "vs") catch {
      err => abort(err.to_string())
    }
    assert_eq(recorded.vertex_buffers.length(), 1) catch {
      err => abort(err.to_string())
    }
    assert_eq(recorded.vertex_buffers[0].array_stride, 20UL) catch {
      err => abort(err.to_string())
    }
    assert_eq(recorded.vertex_buffers[0].attributes.length(), 2) catch {
      err => abort(err.to_string())
    }
    assert_eq(recorded.vertex_buffers[0].attributes[0].shader_location, 0U) catch {
      err => abort(err.to_string())
    }
    assert_eq(recorded.vertex_buffers[0].attributes[1].shader_location, 1U) catch {
      err => abort(err.to_string())
    }
    assert_eq(recorded.primitive.topology, @gpu.PrimitiveTopology::TriangleList) catch {
      err => abort(err.to_string())
    }
    match recorded.fragment {
      Some(stage) => {
        assert_eq(stage.entry_point, "fs") catch {
          err => abort(err.to_string())
        }
        assert_eq(stage.targets.length(), 1) catch {
          err => abort(err.to_string())
        }
        match stage.targets[0] {
          Some(target) => {
            assert_eq(target.format, @gpu.TextureFormat::BGRA8Unorm) catch {
              err => abort(err.to_string())
            }
            assert_eq(target.write_mask, @gpu.COLOR_WRITE_ALL) catch {
              err => abort(err.to_string())
            }
            match target.blend {
              None => ()
              Some(_) => abort("derived target must be opaque")
            }
          }
          None => abort("derived target slot must be Some")
        }
      }
      None => abort("expected a fragment stage")
    }
  }
}

///|
test "pipeline create_render_pipeline2 with explicit bind group and targets" {
  let fake = @gpu.FakeExecutor::new()
  let device = @gpu.GpuDevice::new(fake)
  let uniform_layout = @TypeGpu.StructOf("Params", [("t", @TypeGpu.Layout::F32)])
  let uniform_buf = @TypeGpu.create_uniform_buffer(
    device,
    uniform_layout,
    @TypeGpu.Value::FieldsOf([@TypeGpu.Value::ScalarF(1.0)]),
    label="params",
  )
  let named = @TypeGpu.bind_group_layout_named(device, [
    ("u", @TypeGpu.DeclaredBinding::UniformBuffer(uniform_buf, uniform_layout)),
  ])
  // Explicit targets win over desc.format.
  let explicit : @gpu.ColorTargetState = {
    format: @gpu.TextureFormat::RGBA8Unorm,
    blend: None,
    write_mask: @gpu.COLOR_WRITE_ALL,
  }
  let desc = @TypeGpu.PipelineDesc::new(
    pipe_vertex_fn(),
    fragment=pipe_fragment_fn(),
    bind_groups=[named],
    vertex_layouts=[pipe_vertex_layout()],
    targets=[explicit],
    format=@gpu.TextureFormat::BGRA8Unorm,
  )
  ignore(@TypeGpu.create_render_pipeline2(device, desc, label="explicit"))
  assert_eq(fake.render_pipelines.length(), 1) catch {
    err => abort(err.to_string())
  }
  for (_, recorded) in fake.render_pipelines {
    // Explicit pipeline layout (non-auto handle 0).
    assert_eq(recorded.layout != 0U, true) catch {
      err => abort(err.to_string())
    }
    match recorded.fragment {
      Some(stage) =>
        match stage.targets[0] {
          Some(target) =>
            assert_eq(target.format, @gpu.TextureFormat::RGBA8Unorm) catch {
              err => abort(err.to_string())
            }
          None => abort("explicit target slot must be Some")
        }
      None => abort("expected a fragment stage")
    }
  }
  // A pipeline layout was assembled from the named layout.
  let mut saw_pipeline_layout = false
  for call in fake.calls {
    if call.contains("create_pipeline_layout") {
      saw_pipeline_layout = true
    }
  }
  assert_eq(saw_pipeline_layout, true) catch {
    err => abort(err.to_string())
  }
  uniform_buf.destroy()
}

///|
test "pipeline full_screen_triangle end-to-end on FakeExecutor" {
  let fake = @gpu.FakeExecutor::new()
  let device = @gpu.GpuDevice::new(fake)
  let desc = @TypeGpu.PipelineDesc::new(
    @TypeGpu.full_screen_triangle(),
    fragment=pipe_fragment_fn(),
    format=@gpu.TextureFormat::RGBA8Unorm,
  )
  ignore(@TypeGpu.create_render_pipeline2(device, desc, label="fst"))
  assert_eq(fake.shaders.length(), 0) catch {
    err => abort(err.to_string())
  }
  let wgsl = @TypeGpu.lower_module([
    @TypeGpu.full_screen_triangle(),
    pipe_fragment_fn(),
  ])
  pipe_assert_contains(wgsl, "@vertex\n")
  pipe_assert_contains(wgsl, "@builtin(position)")
  pipe_assert_contains(wgsl, "@builtin(vertex_index)")
  pipe_assert_contains(wgsl, "@fragment\n")
  assert_eq(fake.render_pipelines.length(), 1) catch {
    err => abort(err.to_string())
  }
  for (_, recorded) in fake.render_pipelines {
    assert_eq(recorded.vertex_entry_point, "full_screen_triangle") catch {
      err => abort(err.to_string())
    }
    // No vertex layouts: the triangle comes from vertex_index.
    assert_eq(recorded.vertex_buffers.length(), 0) catch {
      err => abort(err.to_string())
    }
  }
}

///|
test "pipeline create_compute_pipeline2 on FakeExecutor records module and pipeline" {
  let fake = @gpu.FakeExecutor::new()
  let device = @gpu.GpuDevice::new(fake)
  ignore(
    @TypeGpu.create_compute_pipeline2(
      device,
      pipe_compute_fn(),
      [],
      label="compute",
    ),
  )
  // Temporary shader, derived BGL, and pipeline layout are released after pipeline creation.
  assert_eq(fake.shaders.length(), 0) catch {
    err => abort(err.to_string())
  }
  assert_eq(fake.bind_group_layouts.length(), 0) catch {
    err => abort(err.to_string())
  }
  assert_true(fake.calls.any(fn(c) { c.has_prefix("create_shader ") }))
  assert_true(fake.calls.any(fn(c) { c.has_prefix("releaseShader ") }))
  assert_true(
    fake.calls.any(fn(c) { c.has_prefix("create_bind_group_layout ") }),
  )
  assert_true(fake.calls.any(fn(c) { c.has_prefix("releaseBindGroupLayout ") }))
  assert_true(fake.calls.any(fn(c) { c.has_prefix("create_pipeline_layout ") }))
  assert_true(fake.calls.any(fn(c) { c.has_prefix("releasePipelineLayout ") }))
  let wgsl = @TypeGpu.lower_module([pipe_compute_fn()])
  pipe_assert_contains(wgsl, "@compute @workgroup_size(8, 8, 1)\n")
  pipe_assert_contains(
    wgsl, "@group(0) @binding(0) var<storage, read_write> cells: array<u32>;",
  )
  pipe_assert_contains(wgsl, "fn step(")
  assert_eq(fake.compute_pipelines.length(), 1) catch {
    err => abort(err.to_string())
  }
  for (_, recorded) in fake.compute_pipelines {
    assert_eq(recorded.entry_point, "step") catch {
      err => abort(err.to_string())
    }
    // Empty bind_groups with declared storage: explicit layout
    // derived from the fn (non-zero pipeline layout handle).
    assert_eq(recorded.layout != 0U, true) catch {
      err => abort(err.to_string())
    }
  }
  // Inspect the derived BGL explicitly: binding 0 = storage buffer (cells),
  // binding 1 = uniform (params: x).
  let derived = @TypeGpu.derive_compute_layout(device, pipe_compute_fn())
  defer derived.layout.release()
  let mut found_storage = false
  let mut found_uniform = false
  for (_, desc) in fake.bind_group_layouts {
    for e in desc.entries {
      match e.layout {
        @gpu.BindingLayout::Buffer(@gpu.BufferBindingType::Storage) =>
          if e.binding == 0U {
            found_storage = true
          }
        @gpu.BindingLayout::Buffer(@gpu.BufferBindingType::Uniform) =>
          if e.binding == 1U {
            found_uniform = true
          }
        _ => ()
      }
    }
  }
  assert_eq(found_storage, true) catch {
    err => abort(err.to_string())
  }
  assert_eq(found_uniform, true) catch {
    err => abort(err.to_string())
  }
}

///|
fn pipe_varying_vertex() -> @TypeGpu.GpuFn {
  @TypeGpu.GpuFn::new(
    "vs_out",
    params=[
      { name: "pos", ty: @TypeGpu.WgslType::Vec3f, },
      { name: "shade", ty: @TypeGpu.WgslType::F32, },
    ],
    param_attrs=[pipe_pa_location(0), pipe_pa_location(1)],
    ret_fields=[
      {
        name: "pos",
        ty: @TypeGpu.WgslType::Vec4f,
        attr: { location: None, builtin: Some("position"), interpolate: None, },
      },
      {
        name: "color",
        ty: @TypeGpu.WgslType::Vec4f,
        attr: { location: Some(0), builtin: None, interpolate: None, },
      },
    ],
    entry=@TypeGpu.EntryKind::Vertex,
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::ObjectLit([
            (
              "pos",
              @TypeGpu.Expr::Call("vec4f", [
                @TypeGpu.Expr::Var("pos"),
                @TypeGpu.Expr::Num("1.0"),
              ]),
            ),
            (
              "color",
              @TypeGpu.Expr::Call("vec4f", [
                @TypeGpu.Expr::Var("shade"),
                @TypeGpu.Expr::Var("shade"),
                @TypeGpu.Expr::Var("shade"),
                @TypeGpu.Expr::Num("1.0"),
              ]),
            ),
          ]),
        ),
      ),
    ]),
  )
}

///|
fn pipe_varying_fragment(loc : Int32, ty : @TypeGpu.WgslType) -> @TypeGpu.GpuFn {
  @TypeGpu.GpuFn::new(
    "fs_in",
    params=[{ name: "color", ty, }],
    param_attrs=[pipe_pa_location(loc)],
    ret=Some(@TypeGpu.WgslType::Vec4f),
    ret_attr=Some("location(0)"),
    entry=@TypeGpu.EntryKind::Fragment,
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(Some(@TypeGpu.Expr::Var("color"))),
    ]),
  )
}

///|
test "pipeline check_varyings: match, missing, type mismatch" {
  let vs = pipe_varying_vertex()
  assert_eq(
    @TypeGpu.check_varyings(
      vs,
      Some(pipe_varying_fragment(0, @TypeGpu.WgslType::Vec4f)),
    ),
    None,
  ) catch {
    err => abort(err.to_string())
  }
  match
    @TypeGpu.check_varyings(
      vs,
      Some(pipe_varying_fragment(1, @TypeGpu.WgslType::Vec4f)),
    ) {
    Some(msg) => pipe_assert_contains(msg, "no matching vertex output")
    None => abort("expected varying mismatch for @location(1)")
  }
  match
    @TypeGpu.check_varyings(
      vs,
      Some(pipe_varying_fragment(0, @TypeGpu.WgslType::Vec3f)),
    ) {
    Some(msg) => pipe_assert_contains(msg, "type mismatch")
    None => abort("expected varying type mismatch at @location(0)")
  }
  assert_eq(@TypeGpu.check_varyings(vs, None), None) catch {
    err => abort(err.to_string())
  }
}

///|
test "pipeline check_storage_coverage: covered, missing, wrong index" {
  let fake = @gpu.FakeExecutor::new()
  let device = @gpu.GpuDevice::new(fake)
  let buf = @TypeGpu.create_uniform_buffer(
    device,
    @TypeGpu.Layout::F32,
    @TypeGpu.Value::ScalarF(0.0),
  ) catch {
    @gpu.GpuError(msg) => abort(msg)
  }
  let named = @TypeGpu.bind_group_layout_named(device, [
    (
      "cells",
      @TypeGpu.DeclaredBinding::UniformBuffer(buf, @TypeGpu.Layout::F32),
    ),
  ]) catch {
    @gpu.GpuError(msg) => abort(msg)
  }
  // The (never-written) `cells` buffer is inferred `read`
  // access, so coverage now requires a readonly-storage kind.
  let named_storage = @TypeGpu.bind_group_layout_named(device, [
    (
      "cells",
      @TypeGpu.DeclaredBinding::ReadonlyStorageBuffer(buf, @TypeGpu.Layout::U32),
    ),
  ]) catch {
    @gpu.GpuError(msg) => abort(msg)
  }
  let compute_fn = @TypeGpu.GpuFn::new(
    "step",
    entry=@TypeGpu.EntryKind::Compute(8, 8, 1),
    body=@TypeGpu.Stmt::Block([]),
    storage=[("cells", @TypeGpu.WgslType::U32)],
  )
  assert_eq(
    @TypeGpu.check_storage_coverage([compute_fn], [named_storage]),
    None,
  ) catch {
    err => abort(err.to_string())
  }
  // Wrong-kind binding under the right name must be flagged.
  match @TypeGpu.check_storage_coverage([compute_fn], [named]) {
    Some(msg) => pipe_assert_contains(msg, "wrong kind")
    None => abort("expected wrong-kind storage coverage failure")
  }
  let other_fn = @TypeGpu.GpuFn::new(
    "step2",
    entry=@TypeGpu.EntryKind::Compute(8, 8, 1),
    body=@TypeGpu.Stmt::Block([]),
    storage=[("other", @TypeGpu.WgslType::U32)],
  )
  match @TypeGpu.check_storage_coverage([other_fn], [named]) {
    Some(msg) => pipe_assert_contains(msg, "not covered")
    None => abort("expected storage coverage failure for 'other'")
  }
  match @TypeGpu.check_storage_coverage([compute_fn], []) {
    Some(_) => ()
    None => abort("expected storage coverage failure with no layouts")
  }
}

///|
test "pipeline check_varyings: missing @builtin(position) fails" {
  let vs = @TypeGpu.GpuFn::new(
    "vs_nopos",
    ret_fields=[
      {
        name: "color",
        ty: @TypeGpu.WgslType::Vec4f,
        attr: { location: Some(0), builtin: None, interpolate: None, },
      },
    ],
    entry=@TypeGpu.EntryKind::Vertex,
    body=@TypeGpu.Stmt::Block([]),
  )
  match
    @TypeGpu.check_varyings(
      vs,
      Some(pipe_varying_fragment(0, @TypeGpu.WgslType::Vec4f)),
    ) {
    Some(msg) => pipe_assert_contains(msg, "@builtin(position)")
    None => abort("expected missing-position varying failure")
  }
}

///|
test "pipeline check_vertex_attribs: format family mismatch" {
  let vs = pipe_vertex_fn()
  let bad_layout : @TypeGpu.VertexLayoutInfo = {
    stride: 20U,
    step_mode: @gpu.VertexStepMode::Vertex,
    attribs: [
      {
        buffer_slot: 0U,
        format: @gpu.VertexFormat::Float32x2,
        offset: 0U,
        shader_location: 0U,
      },
      {
        buffer_slot: 0U,
        format: @gpu.VertexFormat::Float32x2,
        offset: 12U,
        shader_location: 1U,
      },
    ],
  }
  match @TypeGpu.check_vertex_attribs(vs, [bad_layout]) {
    Some(msg) => pipe_assert_contains(msg, "incompatible")
    None => abort("expected vertex format incompatibility failure")
  }
  assert_eq(@TypeGpu.check_vertex_attribs(vs, [pipe_vertex_layout()]), None) catch {
    err => abort(err.to_string())
  }
}
