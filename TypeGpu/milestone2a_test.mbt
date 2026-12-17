///|
/// Milestone 2A unit tests: `Stmt::While`, `WgslType::Struct`/`Ptr`,
/// `ShaderBinding` (`BindingKind` 8 variants + `StorageStruct` read/rw inference),
/// `ShaderVar` (`Const`/`Private`/`Workgroup`), `resolve_module` transitive DFS,
/// `derive_bind_group_layouts`, and `simulate` struct/array/deep-copy/while execution.

///|
fn m2a_assert_not_contains(haystack : String, needle : String) -> Unit {
  assert_eq(haystack.contains(needle), false) catch {
    err => abort(err.to_string())
  }
}

///|
fn m2a_count_occurrences(haystack : String, needle : String) -> Int32 {
  let parts : Array[String] = haystack
    .split(needle)
    .map(v => v.to_owned())
    .collect()
  parts.length() - 1
}

///|
test "m2a while: wgsl, tinyest [15,...], and simulate with continue/break" {
  // While i < 10: skip i == 5 (continue), break at i == 8, sum kept i values:
  // 0+1+2+3+4+6+7 = 23.
  let while_fn = @TypeGpu.GpuFn::new(
    "while_sum",
    params=[{ name: "limit", ty: @TypeGpu.WgslType::I32, }],
    ret=Some(@TypeGpu.WgslType::I32),
    entry=@TypeGpu.EntryKind::Compute(1, 1, 1),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Let("i", true, @TypeGpu.Expr::Num("0")),
      @TypeGpu.Stmt::Let("acc", true, @TypeGpu.Expr::Num("0")),
      @TypeGpu.Stmt::While(
        @TypeGpu.Expr::Bin(
          @TypeGpu.BinOp::Lt,
          @TypeGpu.Expr::Var("i"),
          @TypeGpu.Expr::Var("limit"),
        ),
        @TypeGpu.Stmt::Block([
          @TypeGpu.Stmt::Let("cur", false, @TypeGpu.Expr::Var("i")),
          @TypeGpu.Stmt::Assign(
            @TypeGpu.Expr::Var("i"),
            "+=",
            @TypeGpu.Expr::Num("1"),
          ),
          @TypeGpu.Stmt::If(
            @TypeGpu.Expr::Bin(
              @TypeGpu.BinOp::Eq,
              @TypeGpu.Expr::Var("cur"),
              @TypeGpu.Expr::Num("5"),
            ),
            @TypeGpu.Stmt::Block([@TypeGpu.Stmt::Continue]),
            None,
          ),
          @TypeGpu.Stmt::If(
            @TypeGpu.Expr::Bin(
              @TypeGpu.BinOp::Eq,
              @TypeGpu.Expr::Var("cur"),
              @TypeGpu.Expr::Num("8"),
            ),
            @TypeGpu.Stmt::Block([@TypeGpu.Stmt::Break]),
            None,
          ),
          @TypeGpu.Stmt::Assign(
            @TypeGpu.Expr::Var("acc"),
            "+=",
            @TypeGpu.Expr::Var("cur"),
          ),
        ]),
      ),
      @TypeGpu.Stmt::Return(Some(@TypeGpu.Expr::Var("acc"))),
    ]),
  )
  let wgsl = while_fn.to_wgsl()
  assert_contains(wgsl, "while ((i < while_sum_u_params.limit)) {")
  assert_contains(wgsl, "continue;")
  assert_contains(wgsl, "break;")

  let tiny = while_fn.to_tinyest()
  assert_contains(tiny, "[15,")

  let sim_res = @TypeGpu.simulate(while_fn, [@TypeGpu.SimValue::Int(10)])
  assert_eq(sim_res, @TypeGpu.SimValue::Int(23)) catch {
    err => abort(err.to_string())
  }
}

///|
test "panic m2a while: simulate hits fuel limit on non-terminating loop" {
  let inf_fn = @TypeGpu.GpuFn::new(
    "inf_loop",
    ret=Some(@TypeGpu.WgslType::I32),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Let("k", true, @TypeGpu.Expr::Num("0")),
      @TypeGpu.Stmt::While(
        @TypeGpu.Expr::Bool(true),
        @TypeGpu.Stmt::Block([
          @TypeGpu.Stmt::Assign(
            @TypeGpu.Expr::Var("k"),
            "+=",
            @TypeGpu.Expr::Num("1"),
          ),
        ]),
      ),
      @TypeGpu.Stmt::Return(Some(@TypeGpu.Expr::Var("k"))),
    ]),
  )
  ignore(@TypeGpu.simulate(inf_fn, [], fuel=25))
}

///|
test "m2a structs: nested dedup, member typing, ptr params, ctor, arrayLength on bindings" {
  let inner_ty = @TypeGpu.WgslType::Struct("Inner", [
    ("vel", @TypeGpu.WgslType::Vec2f),
    ("weight", @TypeGpu.WgslType::F32),
  ])
  let outer_ty = @TypeGpu.WgslType::Struct("Outer", [
    ("pos", @TypeGpu.WgslType::Vec2f),
    ("inner", inner_ty),
  ])
  let helper_fn = @TypeGpu.GpuFn::new(
    "shift_pos",
    params=[
      {
        name: "p",
        ty: @TypeGpu.WgslType::Ptr(
          "storage, read_write",
          @TypeGpu.WgslType::Vec2f,
        ),
      },
      { name: "local_in", ty: @TypeGpu.WgslType::Ptr("function", inner_ty), },
    ],
    ret=Some(@TypeGpu.WgslType::Vec2f),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Call("vec2f", [
            @TypeGpu.Expr::Member(
              @TypeGpu.Expr::Member(@TypeGpu.Expr::Var("local_in"), "vel"),
              "x",
            ),
            @TypeGpu.Expr::Member(@TypeGpu.Expr::Var("p"), "y"),
          ]),
        ),
      ),
    ]),
  )
  let main_fn = @TypeGpu.GpuFn::new(
    "main_struct",
    params=[{ name: "dt", ty: @TypeGpu.WgslType::F32, }],
    ret=Some(@TypeGpu.WgslType::F32),
    bindings=[
      {
        group: 0U,
        binding: 0U,
        name: "items",
        kind: @TypeGpu.BindingKind::StorageReadWrite(outer_ty),
      },
      {
        group: 0U,
        binding: 1U,
        name: "ro_inner",
        kind: @TypeGpu.BindingKind::StorageStruct(inner_ty),
      },
    ],
    deps=[helper_fn],
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Let(
        "n",
        false,
        @TypeGpu.Expr::Call("arrayLength", [@TypeGpu.Expr::Var("items")]),
      ),
      @TypeGpu.Stmt::Let(
        "constructed",
        false,
        @TypeGpu.Expr::Call("Inner", [
          @TypeGpu.Expr::Call("vec2f", [
            @TypeGpu.Expr::Num("1.0"),
            @TypeGpu.Expr::Num("2.0"),
          ]),
          @TypeGpu.Expr::Var("dt"),
        ]),
      ),
      @TypeGpu.Stmt::Assign(
        @TypeGpu.Expr::Member(
          @TypeGpu.Expr::Index(
            @TypeGpu.Expr::Var("items"),
            @TypeGpu.Expr::Num("0u"),
          ),
          "inner",
        ),
        "=",
        @TypeGpu.Expr::Var("constructed"),
      ),
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Bin(
            @TypeGpu.BinOp::Add,
            @TypeGpu.Expr::Member(
              @TypeGpu.Expr::Member(
                @TypeGpu.Expr::Index(
                  @TypeGpu.Expr::Var("items"),
                  @TypeGpu.Expr::Num("0u"),
                ),
                "inner",
              ),
              "weight",
            ),
            @TypeGpu.Expr::Bin(
              @TypeGpu.BinOp::Add,
              @TypeGpu.Expr::Member(@TypeGpu.Expr::Var("ro_inner"), "weight"),
              @TypeGpu.Expr::Call("f32", [@TypeGpu.Expr::Var("n")]),
            ),
          ),
        ),
      ),
    ]),
  )
  let wgsl = @TypeGpu.resolve_module([main_fn])
  // Deduplicated structs emitted once, Inner before Outer.
  assert_eq(m2a_count_occurrences(wgsl, "struct Inner {"), 1) catch {
    err => abort(err.to_string())
  }
  assert_eq(m2a_count_occurrences(wgsl, "struct Outer {"), 1) catch {
    err => abort(err.to_string())
  }
  assert_contains(wgsl, "ptr<storage, vec2f, read_write>")
  assert_contains(wgsl, "ptr<function, Inner>")
  assert_contains(wgsl, "var<storage, read_write> items: array<Outer>;")
  assert_contains(wgsl, "var<storage, read> ro_inner: Inner;")
  assert_contains(wgsl, "Inner(vec2f(1.0, 2.0), dt)")
  assert_contains(wgsl, "arrayLength(&items)")
}

///|
test "m2a bindings and module vars: all 8 BindingKind variants and Const/Private/Workgroup" {
  let state_ty = @TypeGpu.WgslType::Struct("State", [
    ("count", @TypeGpu.WgslType::U32),
  ])
  let cs_fn = @TypeGpu.GpuFn::new(
    "all_bindings_cs",
    entry=@TypeGpu.EntryKind::Compute(4, 1, 1),
    bindings=[
      {
        group: 0U,
        binding: 0U,
        name: "u_cfg",
        kind: @TypeGpu.BindingKind::Uniform(@TypeGpu.WgslType::Vec4f),
      },
      {
        group: 0U,
        binding: 1U,
        name: "ro_buf",
        kind: @TypeGpu.BindingKind::StorageRead(@TypeGpu.WgslType::F32),
      },
      {
        group: 0U,
        binding: 2U,
        name: "rw_buf",
        kind: @TypeGpu.BindingKind::StorageReadWrite(@TypeGpu.WgslType::U32),
      },
      {
        group: 0U,
        binding: 3U,
        name: "ro_state",
        kind: @TypeGpu.BindingKind::StorageStruct(state_ty),
      },
      {
        group: 0U,
        binding: 4U,
        name: "rw_state",
        kind: @TypeGpu.BindingKind::StorageStruct(state_ty),
      },
      {
        group: 1U,
        binding: 0U,
        name: "src_tex",
        kind: @TypeGpu.BindingKind::Texture(@TypeGpu.WgslType::Texture2d),
      },
      {
        group: 1U,
        binding: 1U,
        name: "lin_samp",
        kind: @TypeGpu.BindingKind::Sampler,
      },
      {
        group: 1U,
        binding: 2U,
        name: "cmp_samp",
        kind: @TypeGpu.BindingKind::ComparisonSampler,
      },
      {
        group: 1U,
        binding: 3U,
        name: "dst_tex",
        kind: @TypeGpu.BindingKind::StorageTexture("rgba8unorm", "write"),
      },
    ],
    module_vars=[
      @TypeGpu.ShaderVar::Const(
        "MAGIC",
        @TypeGpu.WgslType::U32,
        @TypeGpu.Expr::Num("7u"),
      ),
      @TypeGpu.ShaderVar::Private(
        "scratch_acc",
        @TypeGpu.WgslType::F32,
        Some(@TypeGpu.Expr::Num("0.5")),
      ),
      @TypeGpu.ShaderVar::Private("scratch_zero", @TypeGpu.WgslType::I32, None),
      @TypeGpu.ShaderVar::Workgroup(
        "tile",
        @TypeGpu.WgslType::ArrayOf(@TypeGpu.WgslType::U32),
      ),
    ],
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Assign(
        @TypeGpu.Expr::Member(@TypeGpu.Expr::Var("rw_state"), "count"),
        "=",
        @TypeGpu.Expr::Bin(
          @TypeGpu.BinOp::Add,
          @TypeGpu.Expr::Member(@TypeGpu.Expr::Var("ro_state"), "count"),
          @TypeGpu.Expr::Var("MAGIC"),
        ),
      ),
      @TypeGpu.Stmt::Assign(
        @TypeGpu.Expr::Index(
          @TypeGpu.Expr::Var("rw_buf"),
          @TypeGpu.Expr::Num("0u"),
        ),
        "=",
        @TypeGpu.Expr::Member(@TypeGpu.Expr::Var("rw_state"), "count"),
      ),
    ]),
  )
  let wgsl = @TypeGpu.resolve_module([cs_fn])
  assert_contains(wgsl, "@group(0) @binding(0) var<uniform> u_cfg: vec4f;")
  assert_contains(
    wgsl, "@group(0) @binding(1) var<storage, read> ro_buf: array<f32>;",
  )
  assert_contains(
    wgsl, "@group(0) @binding(2) var<storage, read_write> rw_buf: array<u32>;",
  )
  assert_contains(
    wgsl, "@group(0) @binding(3) var<storage, read> ro_state: State;",
  )
  assert_contains(
    wgsl, "@group(0) @binding(4) var<storage, read_write> rw_state: State;",
  )
  assert_contains(wgsl, "@group(1) @binding(0) var src_tex: texture_2d<f32>;")
  assert_contains(wgsl, "@group(1) @binding(1) var lin_samp: sampler;")
  assert_contains(
    wgsl, "@group(1) @binding(2) var cmp_samp: sampler_comparison;",
  )
  assert_contains(
    wgsl, "@group(1) @binding(3) var dst_tex: texture_storage_2d<rgba8unorm, write>;",
  )
  assert_contains(wgsl, "const MAGIC: u32 = 7u;")
  assert_contains(wgsl, "var<private> scratch_acc: f32 = 0.5;")
  assert_contains(wgsl, "var<private> scratch_zero: i32;")
  assert_contains(wgsl, "var<workgroup> tile: array<u32>;")
  assert_contains(wgsl, "@compute @workgroup_size(4, 1, 1)")
}

///|
test "m2a resolve_module: transitive deps diamond dedup and empty parity" {
  let plain = @TypeGpu.GpuFn::new(
    "plain_double",
    params=[{ name: "x", ty: @TypeGpu.WgslType::F32, }],
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Bin(
            @TypeGpu.BinOp::Mul,
            @TypeGpu.Expr::Var("x"),
            @TypeGpu.Expr::Num("2.0"),
          ),
        ),
      ),
    ]),
  )
  assert_eq(@TypeGpu.resolve_module([plain]), plain.to_wgsl()) catch {
    err => abort(err.to_string())
  }

  let leaf = @TypeGpu.GpuFn::new(
    "diamond_leaf",
    params=[{ name: "x", ty: @TypeGpu.WgslType::F32, }],
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Bin(
            @TypeGpu.BinOp::Add,
            @TypeGpu.Expr::Var("x"),
            @TypeGpu.Expr::Num("1.0"),
          ),
        ),
      ),
    ]),
  )
  let left = @TypeGpu.GpuFn::new(
    "diamond_left",
    params=[{ name: "x", ty: @TypeGpu.WgslType::F32, }],
    ret=Some(@TypeGpu.WgslType::F32),
    deps=[leaf],
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(@TypeGpu.Expr::Call("diamond_leaf", [@TypeGpu.Expr::Var("x")])),
      ),
    ]),
  )
  let right = @TypeGpu.GpuFn::new(
    "diamond_right",
    params=[{ name: "x", ty: @TypeGpu.WgslType::F32, }],
    ret=Some(@TypeGpu.WgslType::F32),
    deps=[leaf],
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Bin(
            @TypeGpu.BinOp::Mul,
            @TypeGpu.Expr::Call("diamond_leaf", [@TypeGpu.Expr::Var("x")]),
            @TypeGpu.Expr::Num("2.0"),
          ),
        ),
      ),
    ]),
  )
  let top = @TypeGpu.GpuFn::new(
    "diamond_top",
    params=[{ name: "x", ty: @TypeGpu.WgslType::F32, }],
    ret=Some(@TypeGpu.WgslType::F32),
    deps=[left, right],
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Bin(
            @TypeGpu.BinOp::Add,
            @TypeGpu.Expr::Call("diamond_left", [@TypeGpu.Expr::Var("x")]),
            @TypeGpu.Expr::Call("diamond_right", [@TypeGpu.Expr::Var("x")]),
          ),
        ),
      ),
    ]),
  )
  let wgsl = @TypeGpu.resolve_module([top])
  assert_eq(m2a_count_occurrences(wgsl, "fn diamond_leaf("), 1) catch {
    err => abort(err.to_string())
  }
  assert_eq(m2a_count_occurrences(wgsl, "fn diamond_left("), 1) catch {
    err => abort(err.to_string())
  }
  assert_eq(m2a_count_occurrences(wgsl, "fn diamond_right("), 1) catch {
    err => abort(err.to_string())
  }
  assert_eq(m2a_count_occurrences(wgsl, "fn diamond_top("), 1) catch {
    err => abort(err.to_string())
  }
  m2a_assert_not_contains(wgsl, "fn diamond_top(\nfn diamond_leaf(")

  // simulate also follows deps without needing separate module array!
  let res = @TypeGpu.simulate(top, [@TypeGpu.SimValue::Scalar(3.0)])
  // left(3) = 4, right(3) = 8 => 12
  assert_eq(res, @TypeGpu.SimValue::Scalar(12.0)) catch {
    err => abort(err.to_string())
  }
}

///|
test "m2a simulate structs: construct, member access, nested Elems assign, Let deep copy, module_vars" {
  let particle_ty = @TypeGpu.WgslType::Struct("Particle", [
    ("pos", @TypeGpu.WgslType::Vec2f),
    ("tag", @TypeGpu.WgslType::I32),
  ])
  let sim_fn = @TypeGpu.GpuFn::new(
    "step_particle",
    params=[{ name: "idx", ty: @TypeGpu.WgslType::U32, }],
    ret=Some(particle_ty),
    bindings=[
      {
        group: 0U,
        binding: 0U,
        name: "particles",
        kind: @TypeGpu.BindingKind::StorageReadWrite(particle_ty),
      },
    ],
    module_vars=[
      @TypeGpu.ShaderVar::Const(
        "SCALE",
        @TypeGpu.WgslType::F32,
        @TypeGpu.Expr::Num("2.0"),
      ),
      @TypeGpu.ShaderVar::Private(
        "bias",
        @TypeGpu.WgslType::F32,
        Some(@TypeGpu.Expr::Num("1.0")),
      ),
    ],
    body=@TypeGpu.Stmt::Block([
      // Let MUST deep copy struct value so mutating `local_p` does not touch `particles[idx]`.
      @TypeGpu.Stmt::Let(
        "local_p",
        true,
        @TypeGpu.Expr::Index(
          @TypeGpu.Expr::Var("particles"),
          @TypeGpu.Expr::Var("idx"),
        ),
      ),
      @TypeGpu.Stmt::Assign(
        @TypeGpu.Expr::Member(
          @TypeGpu.Expr::Member(@TypeGpu.Expr::Var("local_p"), "pos"),
          "x",
        ),
        "=",
        @TypeGpu.Expr::Num("999.0"),
      ),
      // Mutate `particles[idx].pos.x` directly in place by SCALE + bias = 3.0.
      @TypeGpu.Stmt::Assign(
        @TypeGpu.Expr::Member(
          @TypeGpu.Expr::Member(
            @TypeGpu.Expr::Index(
              @TypeGpu.Expr::Var("particles"),
              @TypeGpu.Expr::Var("idx"),
            ),
            "pos",
          ),
          "x",
        ),
        "+=",
        @TypeGpu.Expr::Bin(
          @TypeGpu.BinOp::Add,
          @TypeGpu.Expr::Var("SCALE"),
          @TypeGpu.Expr::Var("bias"),
        ),
      ),
      @TypeGpu.Stmt::Let(
        "cnt",
        false,
        @TypeGpu.Expr::Call("arrayLength", [@TypeGpu.Expr::Var("particles")]),
      ),
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Call("Particle", [
            @TypeGpu.Expr::Member(
              @TypeGpu.Expr::Index(
                @TypeGpu.Expr::Var("particles"),
                @TypeGpu.Expr::Var("idx"),
              ),
              "pos",
            ),
            @TypeGpu.Expr::Call("i32", [@TypeGpu.Expr::Var("cnt")]),
          ]),
        ),
      ),
    ]),
  )
  let p0 : Map[String, @TypeGpu.SimValue] = {
    "pos": @TypeGpu.SimValue::VecF([1.0, 2.0]),
    "tag": @TypeGpu.SimValue::Int(5),
  }
  let p1 : Map[String, @TypeGpu.SimValue] = {
    "pos": @TypeGpu.SimValue::VecF([10.0, 20.0]),
    "tag": @TypeGpu.SimValue::Int(6),
  }
  let externals : Map[String, @TypeGpu.SimValue] = {
    "particles": @TypeGpu.SimValue::Elems([
      @TypeGpu.SimValue::Struct(p0),
      @TypeGpu.SimValue::Struct(p1),
    ]),
  }
  let res = @TypeGpu.simulate(sim_fn, [@TypeGpu.SimValue::UInt(0U)], externals~)
  let expected_ret = @TypeGpu.SimValue::Struct({
    "pos": @TypeGpu.SimValue::VecF([4.0, 2.0]),
    "tag": @TypeGpu.SimValue::Int(2),
  })
  assert_eq(res, expected_ret) catch {
    err => abort(err.to_string())
  }
  let after_elems = match externals.get("particles") {
    Some(@TypeGpu.SimValue::Elems(xs)) => xs
    _ => abort("expected particles Elems")
  }
  assert_eq(
    after_elems[0],
    @TypeGpu.SimValue::Struct({
      "pos": @TypeGpu.SimValue::VecF([4.0, 2.0]),
      "tag": @TypeGpu.SimValue::Int(5),
    }),
  ) catch {
    err => abort(err.to_string())
  }
}

///|
test "m2a pipeline: derive_bind_group_layouts multi-group and empty fallback" {
  let fake = @gpu.FakeExecutor::new()
  let device = @gpu.GpuDevice::new(fake)
  let inner_ty = @TypeGpu.WgslType::Struct("InnerInfo", [
    ("vel", @TypeGpu.WgslType::Vec2f),
    ("weight", @TypeGpu.WgslType::F32),
  ])
  let vert = @TypeGpu.GpuFn::new(
    "m2a_vert",
    entry=@TypeGpu.EntryKind::Vertex,
    as_entry=true,
    bindings=[
      {
        group: 1U,
        binding: 0U,
        name: "u_mvp",
        kind: @TypeGpu.BindingKind::Uniform(@TypeGpu.WgslType::Mat4f),
      },
      {
        group: 0U,
        binding: 2U,
        name: "u_tint",
        kind: @TypeGpu.BindingKind::Uniform(@TypeGpu.WgslType::Vec4f),
      },
    ],
    body=@TypeGpu.Stmt::Block([]),
  )
  let frag = @TypeGpu.GpuFn::new(
    "m2a_frag",
    entry=@TypeGpu.EntryKind::Fragment,
    as_entry=true,
    bindings=[
      {
        group: 0U,
        binding: 0U,
        name: "tex",
        kind: @TypeGpu.BindingKind::Texture(@TypeGpu.WgslType::Texture2d),
      },
      {
        group: 0U,
        binding: 1U,
        name: "samp",
        kind: @TypeGpu.BindingKind::Sampler,
      },
      {
        group: 0U,
        binding: 2U,
        name: "u_tint",
        kind: @TypeGpu.BindingKind::Uniform(@TypeGpu.WgslType::Vec4f),
      },
      {
        group: 0U,
        binding: 3U,
        name: "ro_info",
        kind: @TypeGpu.BindingKind::StorageStruct(inner_ty),
      },
    ],
    body=@TypeGpu.Stmt::Block([]),
  )
  let layouts = @TypeGpu.derive_bind_group_layouts(
    device,
    [vert, frag],
    label="m2a",
  ) catch {
    @gpu.GpuError(msg) => abort(msg)
  }
  defer (for nl in layouts {
    nl.layout.release()
  })
  assert_eq(layouts.length(), 2) catch {
    err => abort(err.to_string())
  }
  // Group 0 has 4 entries, Group 1 has 1 entry (in creation order: Group 0 then Group 1).
  let g1_entries = m1_find_layout_entries(fake, 0)
  let g0_entries = m1_find_layout_entries(fake, 1)
  assert_eq(g0_entries.length(), 4) catch {
    err => abort(err.to_string())
  }
  assert_eq(g1_entries.length(), 1) catch {
    err => abort(err.to_string())
  }
  // Shared binding (group=0, binding=2) has VERTEX | FRAGMENT visibility and 16B min_binding_size.
  assert_eq(
    g0_entries[2].visibility,
    @gpu.SHADER_STAGE_VERTEX | @gpu.SHADER_STAGE_FRAGMENT,
  ) catch {
    err => abort(err.to_string())
  }
  assert_eq(g0_entries[2].min_binding_size, Some(16UL)) catch {
    err => abort(err.to_string())
  }
  // StorageStruct(InnerInfo) is ReadOnlyStorage with aligned size 16B.
  assert_eq(
    g0_entries[3].layout,
    @gpu.BindingLayout::Buffer(@gpu.BufferBindingType::ReadOnlyStorage),
  ) catch {
    err => abort(err.to_string())
  }
  assert_eq(g0_entries[3].min_binding_size, Some(16UL)) catch {
    err => abort(err.to_string())
  }
  assert_eq(g1_entries[0].visibility, @gpu.SHADER_STAGE_VERTEX) catch {
    err => abort(err.to_string())
  }
  assert_eq(g1_entries[0].min_binding_size, Some(64UL)) catch {
    err => abort(err.to_string())
  }

  // Empty derive_compute_layout fallback succeeds cleanly without panicking.
  let empty_cs = @TypeGpu.GpuFn::new(
    "empty_cs",
    entry=@TypeGpu.EntryKind::Compute(1, 1, 1),
    body=@TypeGpu.Stmt::Block([]),
  )
  let empty_layout = @TypeGpu.derive_compute_layout(device, empty_cs) catch {
    @gpu.GpuError(msg) => abort(msg)
  }
  empty_layout.layout.release()
}

///|
test "m2a review p0-1: derive_bind_group_layouts propagates entry stage visibility to helper deps" {
  let fake = @gpu.FakeExecutor::new()
  let device = @gpu.GpuDevice::new(fake)

  let helper = @TypeGpu.GpuFn::new(
    "helper_cfg",
    params=[{ name: "x", ty: @TypeGpu.WgslType::F32, }],
    ret=Some(@TypeGpu.WgslType::F32),
    bindings=[
      {
        group: 1U,
        binding: 0U,
        name: "cfg",
        kind: @TypeGpu.BindingKind::Uniform(@TypeGpu.WgslType::F32),
      },
    ],
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Bin(
            @TypeGpu.BinOp::Add,
            @TypeGpu.Expr::Var("x"),
            @TypeGpu.Expr::Var("cfg"),
          ),
        ),
      ),
    ]),
  )
  let cs_entry = @TypeGpu.GpuFn::new(
    "cs_uses_helper",
    entry=@TypeGpu.EntryKind::Compute(1, 1, 1),
    as_entry=true,
    deps=[helper],
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Let(
        "y",
        false,
        @TypeGpu.Expr::Call("helper_cfg", [@TypeGpu.Expr::Num("1.0")]),
      ),
      @TypeGpu.Stmt::ExprStmt(@TypeGpu.Expr::Var("y")),
    ]),
  )

  let layouts = @TypeGpu.derive_bind_group_layouts(device, [cs_entry]) catch {
    @gpu.GpuError(msg) => abort(msg)
  }
  assert_eq(layouts.length(), 1) catch {
    err => abort(err.to_string())
  }
  assert_eq(layouts[0].index, 1U) catch {
    err => abort(err.to_string())
  }
  let entries = m1_find_layout_entries(fake, 0)
  assert_eq(entries[0].visibility, @gpu.SHADER_STAGE_COMPUTE) catch {
    err => abort(err.to_string())
  }
  layouts[0].layout.release()
}

///|
test "m2a review p0-2: interprocedural Ptr write infers read_write in resolve_module and layout" {
  let state_ty = @TypeGpu.WgslType::Struct("State", [
    ("count", @TypeGpu.WgslType::U32),
    ("arr", @TypeGpu.WgslType::ArrayOf(@TypeGpu.WgslType::F32)),
  ])
  let inc = @TypeGpu.GpuFn::new(
    "inc",
    params=[
      {
        name: "st",
        ty: @TypeGpu.WgslType::Ptr("storage, read_write", state_ty),
      },
    ],
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Assign(
        @TypeGpu.Expr::Member(@TypeGpu.Expr::Var("st"), "count"),
        "+=",
        @TypeGpu.Expr::Num("1u"),
      ),
    ]),
  )
  let cs = @TypeGpu.GpuFn::new(
    "cs_inc",
    entry=@TypeGpu.EntryKind::Compute(1, 1, 1),
    as_entry=true,
    bindings=[
      {
        group: 0U,
        binding: 0U,
        name: "state",
        kind: @TypeGpu.BindingKind::StorageStruct(state_ty),
      },
    ],
    deps=[inc],
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::ExprStmt(
        @TypeGpu.Expr::Call("inc", [@TypeGpu.Expr::Var("state")]),
      ),
    ]),
  )

  let wgsl = @TypeGpu.resolve_module([cs])
  assert_contains(wgsl, "var<storage, read_write> state: State;")

  let fake = @gpu.FakeExecutor::new()
  let device = @gpu.GpuDevice::new(fake)
  let layouts = @TypeGpu.derive_bind_group_layouts(device, [cs]) catch {
    @gpu.GpuError(msg) => abort(msg)
  }
  assert_eq(layouts[0].kinds.get(0U), Some("storage")) catch {
    err => abort(err.to_string())
  }
  layouts[0].layout.release()
}

///|
test "m2a review p0-3: simulate shares Const and Private module_vars across helpers and resets per call" {
  let helper = @TypeGpu.GpuFn::new(
    "bump_shared",
    params=[{ name: "delta", ty: @TypeGpu.WgslType::F32, }],
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Assign(
        @TypeGpu.Expr::Var("acc"),
        "+=",
        @TypeGpu.Expr::Bin(
          @TypeGpu.BinOp::Mul,
          @TypeGpu.Expr::Var("delta"),
          @TypeGpu.Expr::Var("SCALE"),
        ),
      ),
      @TypeGpu.Stmt::Return(Some(@TypeGpu.Expr::Var("acc"))),
    ]),
  )
  let entry = @TypeGpu.GpuFn::new(
    "run_shared",
    params=[{ name: "x", ty: @TypeGpu.WgslType::F32, }],
    ret=Some(@TypeGpu.WgslType::F32),
    module_vars=[
      @TypeGpu.ShaderVar::Const(
        "SCALE",
        @TypeGpu.WgslType::F32,
        @TypeGpu.Expr::Num("2.0"),
      ),
      @TypeGpu.ShaderVar::Private(
        "acc",
        @TypeGpu.WgslType::F32,
        Some(@TypeGpu.Expr::Num("1.0")),
      ),
    ],
    deps=[helper],
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Let(
        "first",
        false,
        @TypeGpu.Expr::Call("bump_shared", [@TypeGpu.Expr::Var("x")]),
      ),
      @TypeGpu.Stmt::Let(
        "second",
        false,
        @TypeGpu.Expr::Call("bump_shared", [@TypeGpu.Expr::Var("x")]),
      ),
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Bin(
            @TypeGpu.BinOp::Add,
            @TypeGpu.Expr::Var("first"),
            @TypeGpu.Expr::Var("second"),
          ),
        ),
      ),
    ]),
  )

  // acc starts at 1.0:
  // first = 1.0 + 3.0 * 2.0 = 7.0
  // second = 7.0 + 3.0 * 2.0 = 13.0
  // total = 20.0
  let out1 = @TypeGpu.simulate(entry, [@TypeGpu.SimValue::Scalar(3.0)])
  assert_eq(out1, @TypeGpu.SimValue::Scalar(20.0)) catch {
    err => abort(err.to_string())
  }
  let out2 = @TypeGpu.simulate_module([helper, entry], "run_shared", [
    @TypeGpu.SimValue::Scalar(1.0),
  ])
  // Fresh invocation resets acc = 1.0: (1 + 2) + (3 + 2) = 8.0
  assert_eq(out2, @TypeGpu.SimValue::Scalar(8.0)) catch {
    err => abort(err.to_string())
  }
}

///|
test "m2a review p1-4 & p1-7: reserved struct fields filter/type and arrayLength(&state.arr)" {
  let cfg_ty = @TypeGpu.WgslType::Struct("Cfg", [
    ("filter", @TypeGpu.WgslType::F32),
    ("type", @TypeGpu.WgslType::U32),
    ("arr", @TypeGpu.WgslType::ArrayOf(@TypeGpu.WgslType::F32)),
  ])
  let cs = @TypeGpu.GpuFn::new(
    "cs_reserved",
    entry=@TypeGpu.EntryKind::Compute(1, 1, 1),
    as_entry=true,
    bindings=[
      {
        group: 0U,
        binding: 0U,
        name: "state",
        kind: @TypeGpu.BindingKind::StorageStruct(cfg_ty),
      },
    ],
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Let(
        "n",
        false,
        @TypeGpu.Expr::Call("arrayLength", [
          @TypeGpu.Expr::Member(@TypeGpu.Expr::Var("state"), "arr"),
        ]),
      ),
      @TypeGpu.Stmt::Let(
        "prev_filter",
        false,
        @TypeGpu.Expr::Index(
          @TypeGpu.Expr::Var("state"),
          @TypeGpu.Expr::Str("filter"),
        ),
      ),
      @TypeGpu.Stmt::Assign(
        @TypeGpu.Expr::Member(@TypeGpu.Expr::Var("state"), "type"),
        "=",
        @TypeGpu.Expr::Var("n"),
      ),
      @TypeGpu.Stmt::Assign(
        @TypeGpu.Expr::Index(
          @TypeGpu.Expr::Var("state"),
          @TypeGpu.Expr::Str("filter"),
        ),
        "=",
        @TypeGpu.Expr::Bin(
          @TypeGpu.BinOp::Add,
          @TypeGpu.Expr::Var("prev_filter"),
          @TypeGpu.Expr::Num("1.0"),
        ),
      ),
    ]),
  )

  let wgsl = @TypeGpu.resolve_module([cs])
  assert_contains(wgsl, "filter_: f32,")
  assert_contains(wgsl, "type_: u32,")
  assert_contains(wgsl, "arrayLength(&state.arr)")
  assert_contains(wgsl, "state.type_ = n;")
  assert_contains(wgsl, "state.filter_ = (prev_filter + 1.0);")
}

///|
test "m2a review p1-5 & p1-6: Color { r, g, b } ObjectLit avoids swizzle and ForOf deep-copies" {
  let color_ty = @TypeGpu.WgslType::Struct("Color", [
    ("r", @TypeGpu.WgslType::F32),
    ("g", @TypeGpu.WgslType::F32),
    ("b", @TypeGpu.WgslType::F32),
  ])
  let item_ty = @TypeGpu.WgslType::Struct("Item", [
    ("v", @TypeGpu.WgslType::F32),
  ])
  let fn_obj = @TypeGpu.GpuFn::new(
    "make_color",
    params=[
      { name: "r", ty: @TypeGpu.WgslType::F32, },
      { name: "g", ty: @TypeGpu.WgslType::F32, },
      { name: "b", ty: @TypeGpu.WgslType::F32, },
    ],
    ret=Some(color_ty),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::ObjectLit([
            ("b", @TypeGpu.Expr::Var("b")),
            ("g", @TypeGpu.Expr::Var("g")),
            ("r", @TypeGpu.Expr::Var("r")),
          ]),
        ),
      ),
    ]),
  )
  let c = @TypeGpu.simulate(fn_obj, [
    @TypeGpu.SimValue::Scalar(0.25),
    @TypeGpu.SimValue::Scalar(0.5),
    @TypeGpu.SimValue::Scalar(0.75),
  ])
  match c {
    @TypeGpu.SimValue::Struct(m) => {
      assert_eq(m.get("r"), Some(@TypeGpu.SimValue::Scalar(0.25))) catch {
        err => abort(err.to_string())
      }
      assert_eq(m.get("g"), Some(@TypeGpu.SimValue::Scalar(0.5))) catch {
        err => abort(err.to_string())
      }
      assert_eq(m.get("b"), Some(@TypeGpu.SimValue::Scalar(0.75))) catch {
        err => abort(err.to_string())
      }
    }
    _ => abort("expected Color struct")
  }

  let for_of_fn = @TypeGpu.GpuFn::new(
    "sum_without_aliasing",
    params=[{ name: "items", ty: @TypeGpu.WgslType::ArrayOf(item_ty), }],
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Let("sum", true, @TypeGpu.Expr::Num("0.0")),
      @TypeGpu.Stmt::ForOf(
        "it",
        true,
        @TypeGpu.Expr::Var("items"),
        @TypeGpu.Stmt::Block([
          @TypeGpu.Stmt::Assign(
            @TypeGpu.Expr::Member(@TypeGpu.Expr::Var("it"), "v"),
            "+=",
            @TypeGpu.Expr::Num("10.0"),
          ),
          @TypeGpu.Stmt::Assign(
            @TypeGpu.Expr::Var("sum"),
            "+=",
            @TypeGpu.Expr::Member(@TypeGpu.Expr::Var("it"), "v"),
          ),
        ]),
      ),
      @TypeGpu.Stmt::Return(Some(@TypeGpu.Expr::Var("sum"))),
    ]),
  )
  let src_items = @TypeGpu.SimValue::Elems([
    @TypeGpu.SimValue::Struct(
      Map::from_array([("v", @TypeGpu.SimValue::Scalar(1.0))]),
    ),
    @TypeGpu.SimValue::Struct(
      Map::from_array([("v", @TypeGpu.SimValue::Scalar(2.0))]),
    ),
  ])
  let ext : Map[String, @TypeGpu.SimValue] = Map::from_array([
    ("arr", src_items),
  ])
  // Mutating local ForOf variable `it` must not mutate source elements in `src_items`.
  let sum = @TypeGpu.simulate(
    for_of_fn,
    [ext.get("arr").unwrap()],
    externals=ext,
  )
  assert_eq(sum, @TypeGpu.SimValue::Scalar(23.0)) catch {
    err => abort(err.to_string())
  }
  match ext.get("arr") {
    Some(@TypeGpu.SimValue::Elems(xs)) =>
      match xs[0] {
        @TypeGpu.SimValue::Struct(m) =>
          assert_eq(m.get("v"), Some(@TypeGpu.SimValue::Scalar(1.0))) catch {
            err => abort(err.to_string())
          }
        _ => abort("expected struct item")
      }
    _ => abort("expected elems")
  }
}

///|
test "panic m2a resolve: conflicting param types on duplicate dep fn" {
  let state_ty = @TypeGpu.WgslType::Struct("DupState", [
    ("x", @TypeGpu.WgslType::F32),
  ])
  let f1 = @TypeGpu.GpuFn::new(
    "helper_dup",
    params=[{ name: "p", ty: @TypeGpu.WgslType::F32, }],
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(Some(@TypeGpu.Expr::Var("p"))),
    ]),
  )
  let f2 = @TypeGpu.GpuFn::new(
    "helper_dup",
    params=[{ name: "p", ty: state_ty, }],
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(@TypeGpu.Expr::Member(@TypeGpu.Expr::Var("p"), "x")),
      ),
    ]),
  )
  let _ = @TypeGpu.resolve_module([f1, f2])
}

///|
test "panic m2a resolve: cross-category global name collision aborts" {
  let f = @TypeGpu.GpuFn::new(
    "dup_global",
    storage=[("shared", @TypeGpu.WgslType::F32)],
    module_vars=[
      @TypeGpu.ShaderVar::Private("shared", @TypeGpu.WgslType::F32, None),
    ],
    body=@TypeGpu.Stmt::Block([]),
  )
  let _ = @TypeGpu.resolve_module([f])
}
