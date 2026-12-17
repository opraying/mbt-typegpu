///|
/// Round-2 regression tests for `pipeline.mbt` / `declare.mbt` /
/// `schema.mbt` fixes: storage access derivation
/// (`ReadOnlyStorage` vs `Storage`), merged-module storage
/// coverage, trailing runtime-array minimum binding size,
/// uniform nested-struct sharing, merged `@align` emission, and
/// normalized vertex formats.

///|
fn r2_assert_contains(haystack : String, needle : String) -> Unit {
  assert_eq(haystack.contains(needle), true) catch {
    err => abort(err.to_string())
  }
}

///|
fn r2_readonly_compute_fn() -> @TypeGpu.GpuFn {
  @TypeGpu.GpuFn::new(
    "reader",
    params=[{ name: "x", ty: @TypeGpu.WgslType::I32, }],
    entry=@TypeGpu.EntryKind::Compute(8, 8, 1),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Let(
        "v",
        false,
        @TypeGpu.Expr::Index(
          @TypeGpu.Expr::Var("cells"),
          @TypeGpu.Expr::Num("0"),
        ),
      ),
    ]),
    storage=[("cells", @TypeGpu.WgslType::U32)],
  )
}

///|
fn r2_readwrite_compute_fn() -> @TypeGpu.GpuFn {
  @TypeGpu.GpuFn::new(
    "writer",
    params=[{ name: "x", ty: @TypeGpu.WgslType::I32, }],
    entry=@TypeGpu.EntryKind::Compute(8, 8, 1),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Assign(
        @TypeGpu.Expr::Index(
          @TypeGpu.Expr::Var("cells"),
          @TypeGpu.Expr::Num("0"),
        ),
        "=",
        @TypeGpu.Expr::Num("1"),
      ),
    ]),
    storage=[("cells", @TypeGpu.WgslType::U32)],
  )
}

///|
test "round2 derive_compute_layout: read-only vs read-write storage" {
  let fake = @gpu.FakeExecutor::new()
  let device = @gpu.GpuDevice::new(fake)
  let named_read = @TypeGpu.derive_compute_layout(
    device,
    r2_readonly_compute_fn(),
  ) catch {
    @gpu.GpuError(msg) => abort(msg)
  }
  assert_eq(named_read.kinds.get(0U), Some("readonly_storage")) catch {
    err => abort(err.to_string())
  }
  assert_eq(named_read.binding_index("cells"), Some(0U)) catch {
    err => abort(err.to_string())
  }
  // The params uniform is registered under its lowered name.
  assert_eq(named_read.binding_index("reader_u_params"), Some(1U)) catch {
    err => abort(err.to_string())
  }
  assert_eq(named_read.kinds.get(1U), Some("uniform")) catch {
    err => abort(err.to_string())
  }
  let named_write = @TypeGpu.derive_compute_layout(
    device,
    r2_readwrite_compute_fn(),
  ) catch {
    @gpu.GpuError(msg) => abort(msg)
  }
  assert_eq(named_write.kinds.get(0U), Some("storage")) catch {
    err => abort(err.to_string())
  }
  let mut found_readonly = false
  let mut found_storage = false
  for (_, desc) in fake.bind_group_layouts {
    for e in desc.entries {
      match e.layout {
        @gpu.BindingLayout::Buffer(@gpu.BufferBindingType::ReadOnlyStorage) =>
          if e.binding == 0U {
            found_readonly = true
          }
        @gpu.BindingLayout::Buffer(@gpu.BufferBindingType::Storage) =>
          if e.binding == 0U {
            found_storage = true
          }
        _ => ()
      }
    }
  }
  assert_eq(found_readonly, true) catch {
    err => abort(err.to_string())
  }
  assert_eq(found_storage, true) catch {
    err => abort(err.to_string())
  }
}

///|
test "round2 create_compute_pipeline2 derives ReadOnlyStorage layout" {
  let fake = @gpu.FakeExecutor::new()
  let device = @gpu.GpuDevice::new(fake)
  ignore(
    @TypeGpu.create_compute_pipeline2(
      device,
      r2_readonly_compute_fn(),
      [],
      label="round2-reader",
    ),
  )
  assert_eq(fake.compute_pipelines.length(), 1) catch {
    err => abort(err.to_string())
  }
  for (_, recorded) in fake.compute_pipelines {
    assert_eq(recorded.layout != 0U, true) catch {
      err => abort(err.to_string())
    }
  }
  // Derived BGL is cleaned up after pipeline creation; Inspect via derive_compute_layout.
  assert_eq(fake.bind_group_layouts.length(), 0) catch {
    err => abort(err.to_string())
  }
  let derived = @TypeGpu.derive_compute_layout(device, r2_readonly_compute_fn())
  defer derived.layout.release()
  let mut found_readonly = false
  for (_, desc) in fake.bind_group_layouts {
    for e in desc.entries {
      match e.layout {
        @gpu.BindingLayout::Buffer(@gpu.BufferBindingType::ReadOnlyStorage) =>
          if e.binding == 0U {
            found_readonly = true
          }
        _ => ()
      }
    }
  }
  assert_eq(found_readonly, true) catch {
    err => abort(err.to_string())
  }
}

///|
fn r2_writing_fn(
  name : String,
  entry : @TypeGpu.EntryKind,
  storage_name : String,
) -> @TypeGpu.GpuFn {
  @TypeGpu.GpuFn::new(
    name,
    entry~,
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Assign(
        @TypeGpu.Expr::Index(
          @TypeGpu.Expr::Var(storage_name),
          @TypeGpu.Expr::Num("0"),
        ),
        "=",
        @TypeGpu.Expr::Num("1"),
      ),
    ]),
    storage=[(storage_name, @TypeGpu.WgslType::U32)],
  )
}

///|
test "round2 check_storage_coverage merged module bindings" {
  let fake = @gpu.FakeExecutor::new()
  let device = @gpu.GpuDevice::new(fake)
  let buf = @TypeGpu.create_uniform_buffer(
    device,
    @TypeGpu.Layout::F32,
    @TypeGpu.Value::ScalarF(0.0),
  ) catch {
    @gpu.GpuError(msg) => abort(msg)
  }
  let fa = r2_writing_fn("va", @TypeGpu.EntryKind::Vertex, "a")
  let fb = r2_writing_fn("fb", @TypeGpu.EntryKind::Fragment, "b")
  // Merged numbering: a@0, b@1 (not both at 0).
  let named = @TypeGpu.bind_group_layout_named(device, [
    ("a", @TypeGpu.DeclaredBinding::StorageBuffer(buf, @TypeGpu.Layout::U32)),
    ("b", @TypeGpu.DeclaredBinding::StorageBuffer(buf, @TypeGpu.Layout::U32)),
  ]) catch {
    @gpu.GpuError(msg) => abort(msg)
  }
  assert_eq(@TypeGpu.check_storage_coverage([fa, fb], [named]), None) catch {
    err => abort(err.to_string())
  }
  // `a` is written, so readonly_storage for it is the wrong kind.
  let named_bad = @TypeGpu.bind_group_layout_named(device, [
    (
      "a",
      @TypeGpu.DeclaredBinding::ReadonlyStorageBuffer(buf, @TypeGpu.Layout::U32),
    ),
    ("b", @TypeGpu.DeclaredBinding::StorageBuffer(buf, @TypeGpu.Layout::U32)),
  ]) catch {
    @gpu.GpuError(msg) => abort(msg)
  }
  match @TypeGpu.check_storage_coverage([fa, fb], [named_bad]) {
    Some(msg) => {
      r2_assert_contains(msg, "wrong kind")
      r2_assert_contains(msg, "'a'")
      r2_assert_contains(msg, "expected storage")
    }
    None => abort("expected wrong-kind failure for merged 'a'")
  }
  // A binding with no recorded kind at all must fail (no leniency).
  let bare_names : Map[String, UInt32] = Map([])
  bare_names["a"] = 0U
  bare_names["b"] = 1U
  let bare : @TypeGpu.NamedLayout = {
    layout: named.layout,
    index: 0U,
    names: bare_names,
    kinds: Map([]),
  }
  match @TypeGpu.check_storage_coverage([fa, fb], [bare]) {
    Some(msg) => r2_assert_contains(msg, "no kind recorded")
    None => abort("expected missing-kind failure for merged storage")
  }
}

///|
test "round2 min_binding_size_of trailing runtime array has no outer round-up" {
  let layout = @TypeGpu.Layout::StructOf("S", [
    ("v", @TypeGpu.Layout::Vec4f),
    ("rt", @TypeGpu.Layout::RuntimeArrayOf(@TypeGpu.Layout::F32)),
  ])
  assert_eq(
    @TypeGpu.min_binding_size_of(layout, @TypeGpu.AddressSpace::Storage),
    20,
  ) catch {
    err => abort(err.to_string())
  }
}

///|
test "round2 is_host_shareable uniform nested structs and aligned runtime" {
  let inner = @TypeGpu.Layout::StructOf("Inner", [("x", @TypeGpu.Layout::F32)])
  let bare = @TypeGpu.Layout::StructOf("OuterBare", [
    ("inner", inner),
    ("tail", @TypeGpu.Layout::F32),
  ])
  assert_eq(
    @TypeGpu.is_host_shareable(bare, @TypeGpu.AddressSpace::Uniform),
    false,
  ) catch {
    err => abort(err.to_string())
  }
  let wrapped = @TypeGpu.Layout::StructOf("OuterWrapped", [
    ("inner", @TypeGpu.Layout::Aligned(16, inner)),
    ("tail", @TypeGpu.Layout::F32),
  ])
  assert_eq(
    @TypeGpu.is_host_shareable(wrapped, @TypeGpu.AddressSpace::Uniform),
    true,
  ) catch {
    err => abort(err.to_string())
  }
  let with_runtime = @TypeGpu.Layout::StructOf("WithRt", [
    ("n", @TypeGpu.Layout::U32),
    (
      "data",
      @TypeGpu.Layout::Aligned(
        16,
        @TypeGpu.Layout::RuntimeArrayOf(@TypeGpu.Layout::F32),
      ),
    ),
  ])
  assert_eq(
    @TypeGpu.is_host_shareable(with_runtime, @TypeGpu.AddressSpace::Storage),
    true,
  ) catch {
    err => abort(err.to_string())
  }
  // Bare scalar uniform array fails WGSL %16 stride check; Vec4f / Aligned(16, F32) pass.
  assert_eq(
    @TypeGpu.is_host_shareable(
      @TypeGpu.Layout::ArrayOf(@TypeGpu.Layout::F32, 4),
      @TypeGpu.AddressSpace::Uniform,
    ),
    false,
  ) catch {
    err => abort(err.to_string())
  }
  assert_eq(
    @TypeGpu.is_host_shareable(
      @TypeGpu.Layout::ArrayOf(@TypeGpu.Layout::Vec4f, 4),
      @TypeGpu.AddressSpace::Uniform,
    ),
    true,
  ) catch {
    err => abort(err.to_string())
  }
  // Directly decorated ArrayOf elements are invalid WGSL; wrap in StructOf instead.
  assert_eq(
    @TypeGpu.is_host_shareable(
      @TypeGpu.Layout::ArrayOf(
        @TypeGpu.Layout::Aligned(16, @TypeGpu.Layout::F32),
        4,
      ),
      @TypeGpu.AddressSpace::Uniform,
    ),
    false,
  ) catch {
    err => abort(err.to_string())
  }
  assert_eq(
    @TypeGpu.is_host_shareable(
      @TypeGpu.Layout::ArrayOf(
        @TypeGpu.StructOf("WrappedAligned", [
          ("v", @TypeGpu.Layout::Aligned(16, @TypeGpu.Layout::F32)),
        ]),
        4,
      ),
      @TypeGpu.AddressSpace::Uniform,
    ),
    true,
  ) catch {
    err => abort(err.to_string())
  }
  // An @align below the inner alignment is not shareable.
  assert_eq(
    @TypeGpu.is_host_shareable(
      @TypeGpu.Layout::Aligned(2, @TypeGpu.Layout::Vec4f),
      @TypeGpu.AddressSpace::Storage,
    ),
    false,
  ) catch {
    err => abort(err.to_string())
  }
}

///|
test "round2 wgsl_struct merges nested Aligned wrappers into one @align" {
  let s = @TypeGpu.Layout::StructOf("M", [
    (
      "a",
      @TypeGpu.Layout::Aligned(
        16,
        @TypeGpu.Layout::Aligned(8, @TypeGpu.Layout::F32),
      ),
    ),
    ("b", @TypeGpu.Layout::Aligned(2, @TypeGpu.Layout::Vec4f)),
  ])
  assert_eq(
    @TypeGpu.wgsl_struct(s),
    "struct M {\n  @align(16) a: f32,\n  @align(16) b: vec4f,\n}",
  ) catch {
    err => abort(err.to_string())
  }
}

///|
fn r2_vertex_fn(ty : @TypeGpu.WgslType) -> @TypeGpu.GpuFn {
  @TypeGpu.GpuFn::new(
    "r2vs",
    params=[{ name: "v", ty, }],
    param_attrs=[{ location: Some(0), builtin: None, interpolate: None, }],
    ret=Some(@TypeGpu.WgslType::Vec4f),
    ret_attr=Some("builtin(position)"),
    entry=@TypeGpu.EntryKind::Vertex,
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(@TypeGpu.Expr::Call("vec4f", [@TypeGpu.Expr::Num("1.0")])),
      ),
    ]),
  )
}

///|
fn r2_vertex_layout(format : @gpu.VertexFormat) -> @TypeGpu.VertexLayoutInfo {
  {
    stride: 16U,
    step_mode: @gpu.VertexStepMode::Vertex,
    attribs: [{ buffer_slot: 0U, format, offset: 0U, shader_location: 0U, }],
  }
}

///|
test "round2 vertex formats: unorm/snorm feed float vectors" {
  assert_eq(
    @TypeGpu.check_vertex_attribs(r2_vertex_fn(@TypeGpu.WgslType::Vec4f), [
      r2_vertex_layout(@gpu.VertexFormat::Unorm8x4),
    ]),
    None,
  ) catch {
    err => abort(err.to_string())
  }
  assert_eq(
    @TypeGpu.check_vertex_attribs(r2_vertex_fn(@TypeGpu.WgslType::Vec2f), [
      r2_vertex_layout(@gpu.VertexFormat::Snorm16x2),
    ]),
    None,
  ) catch {
    err => abort(err.to_string())
  }
  assert_eq(
    @TypeGpu.check_vertex_attribs(r2_vertex_fn(@TypeGpu.WgslType::Vec2h), [
      r2_vertex_layout(@gpu.VertexFormat::Unorm16x2),
    ]),
    None,
  ) catch {
    err => abort(err.to_string())
  }
  match
    @TypeGpu.check_vertex_attribs(r2_vertex_fn(@TypeGpu.WgslType::Vec2f), [
      r2_vertex_layout(@gpu.VertexFormat::Unorm8x4),
    ]) {
    Some(msg) => r2_assert_contains(msg, "incompatible")
    None => abort("expected width mismatch for Unorm8x4 into vec2")
  }
}
