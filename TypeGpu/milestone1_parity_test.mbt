///|
/// Milestone 1 regression & parity tests (discard;, canonical matrix
/// constructors, matrix column indexing, pack2x16float/unpack2x16float
/// simulation, upstream alignment/contiguity, derive_compute_layout
/// min_binding_size).

///|
fn m1_assert_not_contains(haystack : String, needle : String) -> Unit {
  assert_eq(haystack.contains(needle), false) catch {
    err => abort(err.to_string())
  }
}

///|
fn m1_find_layout_entries(
  fake : @gpu.FakeExecutor,
  idx_from_end : Int32,
) -> Array[@gpu.BindGroupLayoutEntry] {
  let keys : Array[UInt32] = []
  for k, _ in fake.bind_group_layouts {
    keys.push(k)
  }
  keys.sort()
  let handle = keys[keys.length() - 1 - idx_from_end]
  fake.bind_group_layouts.get(handle).unwrap().entries
}

///|
test "m1 wgsl: discard() lowers to discard; in ExprStmt and tail positions" {
  // Middle statement (ExprStmt) + std.discard
  let frag_mid = @TypeGpu.GpuFn::new(
    "frag_mid",
    params=[{ name: "alpha", ty: @TypeGpu.WgslType::F32, }],
    ret=Some(@TypeGpu.WgslType::Vec4f),
    entry=@TypeGpu.EntryKind::Fragment,
    as_entry=true,
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::If(
        @TypeGpu.Expr::Bin(
          @TypeGpu.BinOp::Lt,
          @TypeGpu.Expr::Var("alpha"),
          @TypeGpu.Expr::Num("0.5"),
        ),
        @TypeGpu.Stmt::Block([
          @TypeGpu.Stmt::ExprStmt(@TypeGpu.Expr::Call("discard", [])),
        ]),
        None,
      ),
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Call("vec4f", [
            @TypeGpu.Expr::Num("1.0"),
            @TypeGpu.Expr::Num("1.0"),
            @TypeGpu.Expr::Num("1.0"),
            @TypeGpu.Expr::Var("alpha"),
          ]),
        ),
      ),
    ]),
  )
  let w_mid = frag_mid.to_wgsl()
  assert_contains(w_mid, "discard;")
  m1_assert_not_contains(w_mid, "discard()")

  // Tail-position ExprStmt (inside tail-if branch of value-returning fn)
  // using `std.discard` spelling.
  let frag_tail = @TypeGpu.GpuFn::new(
    "frag_tail",
    params=[{ name: "keep", ty: @TypeGpu.WgslType::Bool, }],
    ret=Some(@TypeGpu.WgslType::F32),
    entry=@TypeGpu.EntryKind::Fragment,
    as_entry=true,
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::If(
        @TypeGpu.Expr::Var("keep"),
        @TypeGpu.Stmt::Block([
          @TypeGpu.Stmt::ExprStmt(@TypeGpu.Expr::Num("1.0")),
        ]),
        Some(
          @TypeGpu.Stmt::Block([
            @TypeGpu.Stmt::ExprStmt(@TypeGpu.Expr::Call("std.discard", [])),
          ]),
        ),
      ),
    ]),
  )
  let w_tail = frag_tail.to_wgsl()
  assert_contains(w_tail, "discard;")
  m1_assert_not_contains(w_tail, "discard()")
  m1_assert_not_contains(w_tail, "return discard")
}

///|
test "m1 wgsl: canonical mat4x4f / d.mat4x4f / mat2f / mat3f constructors" {
  let f = @TypeGpu.GpuFn::new(
    "mat_ctors",
    params=[],
    ret=None,
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Let(
        "m2",
        false,
        @TypeGpu.Expr::Call("mat2f", [
          @TypeGpu.Expr::Num("1.0"),
          @TypeGpu.Expr::Num("0.0"),
          @TypeGpu.Expr::Num("0.0"),
          @TypeGpu.Expr::Num("1.0"),
        ]),
      ),
      @TypeGpu.Stmt::Let("m3", false, @TypeGpu.Expr::Call("mat3f", [])),
      @TypeGpu.Stmt::Let("m4a", false, @TypeGpu.Expr::Call("mat4x4f", [])),
      @TypeGpu.Stmt::Let("m4b", false, @TypeGpu.Expr::Call("d.mat4x4f", [])),
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Member(
            @TypeGpu.Expr::Index(
              @TypeGpu.Expr::Var("m4a"),
              @TypeGpu.Expr::Num("0"),
            ),
            "xy",
          ),
        ),
      ),
    ]),
  )
  let wgsl = f.to_wgsl()
  assert_contains(wgsl, "-> vec2f")
  assert_contains(wgsl, "let m2 = mat2x2f(")
  assert_contains(wgsl, "let m3 = mat3x3f()")
  assert_contains(wgsl, "let m4a = mat4x4f()")
  assert_contains(wgsl, "let m4b = mat4x4f()")
  assert_contains(wgsl, "return m4a[0].xy;")
  m1_assert_not_contains(wgsl, "mat2f(")
  m1_assert_not_contains(wgsl, "mat3f(")
  m1_assert_not_contains(wgsl, "d.mat4x4f")
}

///|
test "m1 wgsl: matrix column indexing m[i] types as Vec2f/Vec3f/Vec4f" {
  let f4 = @TypeGpu.GpuFn::new(
    "m4_col",
    params=[
      { name: "m", ty: @TypeGpu.WgslType::Mat4f, },
      { name: "v", ty: @TypeGpu.WgslType::Vec2f, },
    ],
    ret=Some(@TypeGpu.WgslType::Vec2f),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Bin(
            @TypeGpu.BinOp::Add,
            @TypeGpu.Expr::Member(
              @TypeGpu.Expr::Index(
                @TypeGpu.Expr::Var("m"),
                @TypeGpu.Expr::Num("0"),
              ),
              "xy",
            ),
            @TypeGpu.Expr::Var("v"),
          ),
        ),
      ),
    ]),
  )
  let w4 = f4.to_wgsl()
  assert_contains(w4, "(m[0].xy + v)")
  m1_assert_not_contains(w4, "vec4f(")

  let f3 = @TypeGpu.GpuFn::new(
    "m3_col",
    params=[
      { name: "m", ty: @TypeGpu.WgslType::Mat3x3f, },
      { name: "v", ty: @TypeGpu.WgslType::Vec3f, },
    ],
    ret=Some(@TypeGpu.WgslType::Vec3f),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Bin(
            @TypeGpu.BinOp::Add,
            @TypeGpu.Expr::Index(
              @TypeGpu.Expr::Var("m"),
              @TypeGpu.Expr::Num("1"),
            ),
            @TypeGpu.Expr::Var("v"),
          ),
        ),
      ),
    ]),
  )
  let w3 = f3.to_wgsl()
  assert_contains(w3, "(m[1] + v)")
  m1_assert_not_contains(w3, "vec3f(")

  let f2 = @TypeGpu.GpuFn::new(
    "m2_col",
    params=[
      { name: "m", ty: @TypeGpu.WgslType::Mat2x2f, },
      { name: "v", ty: @TypeGpu.WgslType::Vec2f, },
    ],
    ret=Some(@TypeGpu.WgslType::Vec2f),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Bin(
            @TypeGpu.BinOp::Add,
            @TypeGpu.Expr::Index(
              @TypeGpu.Expr::Var("m"),
              @TypeGpu.Expr::Num("1"),
            ),
            @TypeGpu.Expr::Var("v"),
          ),
        ),
      ),
    ]),
  )
  let w2 = f2.to_wgsl()
  assert_contains(w2, "(m[1] + v)")
  m1_assert_not_contains(w2, "vec2f(")
}

///|
test "m1 simulate: pack2x16float / unpack2x16float round-trip" {
  let pack_fn = @TypeGpu.GpuFn::new(
    "p2h",
    params=[{ name: "v", ty: @TypeGpu.WgslType::Vec2f, }],
    ret=Some(@TypeGpu.WgslType::U32),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(@TypeGpu.Expr::Call("pack2x16float", [@TypeGpu.Expr::Var("v")])),
      ),
    ]),
  )
  let unpack_fn = @TypeGpu.GpuFn::new(
    "u2h",
    params=[{ name: "bits", ty: @TypeGpu.WgslType::U32, }],
    ret=Some(@TypeGpu.WgslType::Vec2f),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Call("unpack2x16float", [@TypeGpu.Expr::Var("bits")]),
        ),
      ),
    ]),
  )

  // Normal + negative: (1.0 -> 0x3C00, -2.5 -> 0xC100)
  let b1 = match
    @TypeGpu.simulate(pack_fn, [@TypeGpu.SimValue::VecF([1.0, -2.5])]) {
    @TypeGpu.SimValue::UInt(u) => u
    _ => abort("expected UInt")
  }
  assert_eq(b1, 0xC1003C00U) catch {
    err => abort(err.to_string())
  }
  assert_eq(
    @TypeGpu.simulate(unpack_fn, [@TypeGpu.SimValue::UInt(b1)]),
    @TypeGpu.SimValue::VecF([1.0, -2.5]),
  ) catch {
    err => abort(err.to_string())
  }

  // +0.0 (0x0000) and -0.0 (0x8000)
  let neg_zero = -0.0
  let b2 = match
    @TypeGpu.simulate(pack_fn, [@TypeGpu.SimValue::VecF([0.0, neg_zero])]) {
    @TypeGpu.SimValue::UInt(u) => u
    _ => abort("expected UInt")
  }
  assert_eq(b2, 0x80000000U) catch {
    err => abort(err.to_string())
  }
  match @TypeGpu.simulate(unpack_fn, [@TypeGpu.SimValue::UInt(b2)]) {
    @TypeGpu.SimValue::VecF(xs) => {
      assert_eq(xs[0], 0.0) catch {
        err => abort(err.to_string())
      }
      assert_eq(xs[1], 0.0) catch {
        err => abort(err.to_string())
      }
      assert_eq(1.0 / xs[1] < 0.0, true) catch {
        err => abort(err.to_string())
      }
    }
    _ => abort("expected VecF")
  }

  // Subnormal (2^-20 -> 0x0010) and +Inf (0x7C00)
  let sub = 1.0 / 1048576.0
  let pos_inf = 1.0 / 0.0
  let b3 = match
    @TypeGpu.simulate(pack_fn, [@TypeGpu.SimValue::VecF([sub, pos_inf])]) {
    @TypeGpu.SimValue::UInt(u) => u
    _ => abort("expected UInt")
  }
  assert_eq(b3, 0x7C000010U) catch {
    err => abort(err.to_string())
  }
  assert_eq(
    @TypeGpu.simulate(unpack_fn, [@TypeGpu.SimValue::UInt(b3)]),
    @TypeGpu.SimValue::VecF([sub, pos_inf]),
  ) catch {
    err => abort(err.to_string())
  }

  // NaN preservation
  let nan = 0.0 / 0.0
  let b4 = match
    @TypeGpu.simulate(pack_fn, [@TypeGpu.SimValue::VecF([nan, 2.0])]) {
    @TypeGpu.SimValue::UInt(u) => u
    _ => abort("expected UInt")
  }
  match @TypeGpu.simulate(unpack_fn, [@TypeGpu.SimValue::UInt(b4)]) {
    @TypeGpu.SimValue::VecF(xs) => {
      assert_eq(xs[0] != xs[0], true) catch {
        err => abort(err.to_string())
      }
      assert_eq(xs[1], 2.0) catch {
        err => abort(err.to_string())
      }
    }
    _ => abort("expected VecF")
  }
}

///|
test "m1 schema/declare: upstream alignment, shareability, and vec3 contiguity" {
  let arr_f32 = @TypeGpu.Layout::ArrayOf(@TypeGpu.Layout::F32, 4)
  assert_eq(@TypeGpu.stride_of(arr_f32, @TypeGpu.AddressSpace::Uniform), 4) catch {
    err => abort(err.to_string())
  }
  assert_eq(
    @TypeGpu.is_host_shareable(arr_f32, @TypeGpu.AddressSpace::Uniform),
    false,
  ) catch {
    err => abort(err.to_string())
  }

  let arr_aligned = @TypeGpu.Layout::ArrayOf(
    @TypeGpu.Layout::Aligned(16, @TypeGpu.Layout::F32),
    4,
  )
  assert_eq(
    @TypeGpu.is_host_shareable(arr_aligned, @TypeGpu.AddressSpace::Uniform),
    false,
  ) catch {
    err => abort(err.to_string())
  }
  let arr_wrapped = @TypeGpu.Layout::ArrayOf(
    @TypeGpu.StructOf("WrappedCell", [
      ("v", @TypeGpu.Layout::Aligned(16, @TypeGpu.Layout::F32)),
    ]),
    4,
  )
  assert_eq(
    @TypeGpu.is_host_shareable(arr_wrapped, @TypeGpu.AddressSpace::Uniform),
    true,
  ) catch {
    err => abort(err.to_string())
  }

  assert_eq(
    @TypeGpu.align_of(
      @TypeGpu.StructOf("Empty", []),
      @TypeGpu.AddressSpace::Uniform,
    ),
    1,
  ) catch {
    err => abort(err.to_string())
  }
  assert_eq(
    @TypeGpu.align_of(
      @TypeGpu.Layout::UnstructOf([
        ("a", @TypeGpu.Layout::F32),
        ("b", @TypeGpu.Layout::Vec4f),
      ]),
      @TypeGpu.AddressSpace::Uniform,
    ),
    1,
  ) catch {
    err => abort(err.to_string())
  }
  assert_eq(
    @TypeGpu.align_of(
      @TypeGpu.Layout::UnstructOf([
        ("a", @TypeGpu.Layout::Aligned(16, @TypeGpu.Layout::F32)),
        ("b", @TypeGpu.Layout::Vec4f),
      ]),
      @TypeGpu.AddressSpace::Uniform,
    ),
    16,
  ) catch {
    err => abort(err.to_string())
  }

  assert_eq(
    @TypeGpu.is_contiguous(
      @TypeGpu.Layout::Vec3f,
      @TypeGpu.AddressSpace::Uniform,
    ),
    true,
  ) catch {
    err => abort(err.to_string())
  }
  let particle = @TypeGpu.StructOf("Particle", [
    ("pos", @TypeGpu.Layout::Vec3f),
    ("mass", @TypeGpu.Layout::F32),
  ])
  assert_eq(
    @TypeGpu.is_contiguous(particle, @TypeGpu.AddressSpace::Storage),
    true,
  ) catch {
    err => abort(err.to_string())
  }
}

///|
test "m1 pipeline: derive_compute_layout min_binding_size parity on FakeExecutor" {
  let fake = @gpu.FakeExecutor::new()
  let device = @gpu.GpuDevice::new(fake)

  let f = @TypeGpu.GpuFn::new(
    "scale_buf",
    params=[{ name: "scale", ty: @TypeGpu.WgslType::F32, }],
    storage=[("data", @TypeGpu.WgslType::F32)],
    entry=@TypeGpu.EntryKind::Compute(1, 1, 1),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Assign(
        @TypeGpu.Expr::Index(
          @TypeGpu.Expr::Var("data"),
          @TypeGpu.Expr::Num("0"),
        ),
        "=",
        @TypeGpu.Expr::Bin(
          @TypeGpu.BinOp::Mul,
          @TypeGpu.Expr::Index(
            @TypeGpu.Expr::Var("data"),
            @TypeGpu.Expr::Num("0"),
          ),
          @TypeGpu.Expr::Var("scale"),
        ),
      ),
    ]),
  )
  let derived = @TypeGpu.derive_compute_layout(device, f) catch {
    @gpu.GpuError(msg) => abort(msg)
  }
  assert_eq(derived.binding_index("data"), Some(0U)) catch {
    err => abort(err.to_string())
  }
  assert_eq(derived.binding_index("scale_buf_u_params"), Some(1U)) catch {
    err => abort(err.to_string())
  }
  let d_entries = m1_find_layout_entries(fake, 0)
  assert_eq(d_entries.length(), 2) catch {
    err => abort(err.to_string())
  }
  // Storage F32 min_binding_size == 4, uniform F32 struct min_binding_size == 4.
  assert_eq(d_entries[0].min_binding_size, Some(4UL)) catch {
    err => abort(err.to_string())
  }
  assert_eq(d_entries[1].min_binding_size, Some(4UL)) catch {
    err => abort(err.to_string())
  }

  let sbuf = @TypeGpu.create_storage_buffer(
    device,
    @TypeGpu.f32_array_layout(1),
    @TypeGpu.Value::ElemsOf([@TypeGpu.Value::ScalarF(1.0)]),
  )
  let ubuf = @TypeGpu.create_uniform_buffer(
    device,
    @TypeGpu.Layout::F32,
    @TypeGpu.Value::ScalarF(2.0),
  )
  let named = @TypeGpu.bind_group_layout_named(
    device,
    [
      (
        "data",
        @TypeGpu.DeclaredBinding::StorageBuffer(
          sbuf,
          @TypeGpu.Layout::RuntimeArrayOf(@TypeGpu.Layout::F32),
        ),
      ),
      ("u", @TypeGpu.DeclaredBinding::UniformBuffer(ubuf, @TypeGpu.Layout::F32)),
    ],
    visibility=@gpu.SHADER_STAGE_COMPUTE,
  ) catch {
    @gpu.GpuError(msg) => abort(msg)
  }
  ignore(named)
  let n_entries = m1_find_layout_entries(fake, 0)
  assert_eq(d_entries[0].min_binding_size, n_entries[0].min_binding_size) catch {
    err => abort(err.to_string())
  }
  assert_eq(d_entries[1].min_binding_size, n_entries[1].min_binding_size) catch {
    err => abort(err.to_string())
  }

  // Vec3f storage entry -> 16UL; F32 + Vec3f uniform struct -> round_up(16 + 12, 16) = 32UL.
  let f2 = @TypeGpu.GpuFn::new(
    "vec3_and_params",
    params=[
      { name: "a", ty: @TypeGpu.WgslType::F32, },
      { name: "v", ty: @TypeGpu.WgslType::Vec3f, },
    ],
    storage=[("pts", @TypeGpu.WgslType::Vec3f)],
    entry=@TypeGpu.EntryKind::Compute(1, 1, 1),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Assign(
        @TypeGpu.Expr::Index(@TypeGpu.Expr::Var("pts"), @TypeGpu.Expr::Num("0")),
        "=",
        @TypeGpu.Expr::Var("v"),
      ),
    ]),
  )
  ignore(
    @TypeGpu.derive_compute_layout(device, f2) catch {
      @gpu.GpuError(msg) => abort(msg)
    },
  )
  let d2_entries = m1_find_layout_entries(fake, 0)
  assert_eq(d2_entries[0].min_binding_size, Some(16UL)) catch {
    err => abort(err.to_string())
  }
  assert_eq(d2_entries[1].min_binding_size, Some(32UL)) catch {
    err => abort(err.to_string())
  }
  sbuf.destroy()
  ubuf.destroy()
}

///|
test "m1 review regressions: return discard, FnRef d.mat4x4f, sim mat2f/mat3f, f16 min_binding_size" {
  // Return(Some(Call("discard", []))) must emit `discard;` (not `return discard();`)
  let ret_disc = @TypeGpu.GpuFn::new(
    "ret_discard_frag",
    params=[{ name: "alpha", ty: @TypeGpu.WgslType::F32, }],
    ret=Some(@TypeGpu.WgslType::Vec4f),
    entry=@TypeGpu.EntryKind::Fragment,
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::If(
        @TypeGpu.Expr::Bin(
          @TypeGpu.BinOp::Lt,
          @TypeGpu.Expr::Var("alpha"),
          @TypeGpu.Expr::Num("0.1"),
        ),
        @TypeGpu.Stmt::Block([
          @TypeGpu.Stmt::Return(Some(@TypeGpu.Expr::Call("std.discard", []))),
        ]),
        None,
      ),
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Call("vec4f", [
            @TypeGpu.Expr::Num("1.0"),
            @TypeGpu.Expr::Num("1.0"),
            @TypeGpu.Expr::Num("1.0"),
            @TypeGpu.Expr::Var("alpha"),
          ]),
        ),
      ),
    ]),
  )
  let disc_wgsl = ret_disc.to_wgsl()
  assert_contains(disc_wgsl, "discard;")
  m1_assert_not_contains(disc_wgsl, "return discard")

  // d.mat4x4f shadowed by FnRef must normalize to mat4x4f and type as Mat4f
  let shadow_mat = @TypeGpu.GpuFn::new(
    "shadow_mat4",
    externals={ "d.mat4x4f": @TypeGpu.External::FnRef("d.mat4x4f") },
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Let(
        "m",
        false,
        @TypeGpu.Expr::Call("d.mat4x4f", [@TypeGpu.Expr::Num("1.0")]),
      ),
      @TypeGpu.Stmt::Let(
        "col",
        false,
        @TypeGpu.Expr::Index(@TypeGpu.Expr::Var("m"), @TypeGpu.Expr::Num("0")),
      ),
      @TypeGpu.Stmt::Return(Some(@TypeGpu.Expr::Var("col"))),
    ]),
  )
  let sm_wgsl = shadow_mat.to_wgsl()
  assert_contains(sm_wgsl, "let m = mat4x4f(1.0);")
  m1_assert_not_contains(sm_wgsl, "d.mat4x4f")
  assert_contains(sm_wgsl, "-> vec4f")

  // simulate handles mat2f and mat3f aliases cleanly
  let sim_m2 = @TypeGpu.GpuFn::new(
    "sim_m2",
    externals={ "d.mat2f": @TypeGpu.External::FnRef("d.mat2f") },
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(@TypeGpu.Expr::Call("d.mat2f", [@TypeGpu.Expr::Num("2.0")])),
      ),
    ]),
  )
  assert_eq(
    @TypeGpu.simulate(sim_m2, []),
    @TypeGpu.SimValue::MatF(2, 2, [2.0, 0.0, 0.0, 2.0]),
  ) catch {
    err => abort(err.to_string())
  }
  let sim_m3 = @TypeGpu.GpuFn::new(
    "sim_m3",
    externals={ "mat3f": @TypeGpu.External::FnRef("mat3f") },
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(@TypeGpu.Expr::Call("mat3f", [@TypeGpu.Expr::Num("3.0")])),
      ),
    ]),
  )
  assert_eq(
    @TypeGpu.simulate(sim_m3, []),
    @TypeGpu.SimValue::MatF(3, 3, [3.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 3.0]),
  ) catch {
    err => abort(err.to_string())
  }

  // Single-F16 uniform param derives min_binding_size == 2 matching min_binding_size_of(F16, Uniform)
  let fake = @gpu.FakeExecutor::new()
  let device = @gpu.GpuDevice::new(fake)
  let f16_fn = @TypeGpu.GpuFn::new(
    "f16_param",
    params=[{ name: "h", ty: @TypeGpu.WgslType::F16, }],
    storage=[("out_h", @TypeGpu.WgslType::F16)],
    entry=@TypeGpu.EntryKind::Compute(1, 1, 1),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Assign(
        @TypeGpu.Expr::Index(
          @TypeGpu.Expr::Var("out_h"),
          @TypeGpu.Expr::Num("0"),
        ),
        "=",
        @TypeGpu.Expr::Var("h"),
      ),
    ]),
  )
  ignore(
    @TypeGpu.derive_compute_layout(device, f16_fn) catch {
      @gpu.GpuError(msg) => abort(msg)
    },
  )
  let f16_entries = m1_find_layout_entries(fake, 0)
  assert_eq(f16_entries[0].min_binding_size, Some(2UL)) catch {
    err => abort(err.to_string())
  }
  assert_eq(f16_entries[1].min_binding_size, Some(2UL)) catch {
    err => abort(err.to_string())
  }
}
