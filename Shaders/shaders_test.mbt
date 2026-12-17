///|
/// Unit and FakeExecutor runtime tests for `Shaders` (`expr`, `uniform_store`,
/// `frame`, `composer`, and `pass_manager`).

///|
fn assert_approx(
  actual : Double,
  expected : Double,
  tol~ : Double = 1.0e-5,
) -> Unit {
  if (actual - expected).abs() > tol {
    abort("expected \{expected} (+/- \{tol}), got \{actual}")
  }
}

///|
test "expr: composable constructors, memoized as_local, call_fn, tex_sample" {
  let color_fn = @Color.linear_to_srgb_fn()
  let hoisted = @Shaders.as_local(
    "base",
    @Shaders.tex_sample("rtt_0", @Shaders.LinearClamp, @Shaders.var_("uv")),
  )
  let expr = @Shaders.vec4_rgb_a(
    @Shaders.call_fn(color_fn, [@Shaders.prop(hoisted, "rgb")]),
    @Shaders.mul(
      @Shaders.prop(hoisted, "a"),
      @Shaders.add(
        @Shaders.uniform("hero-1", "opacity"),
        @Shaders.sys("aspect"),
      ),
    ),
  )
  let (preamble, lowered, deps, reads, samplers) = @Shaders.emit_shader_expr(
    expr,
  )
  // `as_local` emits a single `let` even though `hoisted` is referenced twice.
  assert_eq(preamble.length(), 1)
  assert_eq(deps.length(), 1)
  assert_eq(deps[0].name, color_fn.name)
  assert_eq(reads, ["rtt_0"])
  assert_eq(samplers, [@Shaders.LinearClamp])

  // Verify full WGSL lowering succeeds with `full_screen_triangle_vs_fn`.
  let u_ty = @Shaders.combined_uniform_wgsl_ty([
    {
      node_id: "hero-1",
      struct_key: @Shaders.node_struct_key("hero-1"),
      fields: [
        {
          name: "opacity",
          ty: @Shaders.UniformFieldType::F32,
          default_value: @TypeGpu.Value::ScalarF(1.0),
        },
      ],
    },
  ])
  let stmts = preamble.copy()
  stmts.push(@TypeGpu.Stmt::Return(Some(lowered)))
  let frag = @TypeGpu.GpuFn::new(
    "test_expr_frag",
    params=[{ name: "uv", ty: @TypeGpu.WgslType::Vec2f, }],
    param_attrs=[{ location: Some(0), builtin: None, interpolate: None, }],
    ret=Some(@TypeGpu.WgslType::Vec4f),
    entry=@TypeGpu.EntryKind::Fragment,
    as_entry=true,
    bindings=[
      {
        group: 0U,
        binding: 0U,
        name: "shader_uniforms",
        kind: @TypeGpu.BindingKind::Uniform(u_ty),
      },
      {
        group: 1U,
        binding: 0U,
        name: @Shaders.texture_binding_name("rtt_0"),
        kind: @TypeGpu.BindingKind::Texture(@TypeGpu.WgslType::Texture2d),
      },
      {
        group: 2U,
        binding: 0U,
        name: @Shaders.sampler_binding_name(@Shaders.LinearClamp),
        kind: @TypeGpu.BindingKind::Sampler,
      },
    ],
    deps=deps[:],
    body=@TypeGpu.Stmt::Block(stmts),
  )
  let wgsl = @TypeGpu.resolve_module([
    @Shaders.full_screen_triangle_vs_fn(),
    frag,
  ])
  assert_true(wgsl.contains("textureSample(t_rtt_0, s_linear_clamp, uv)"))
  assert_true(wgsl.contains("shader_uniforms.n_hero_1.opacity"))
  assert_true(wgsl.contains("shader_uniforms._sys.aspect"))
  assert_true(wgsl.contains("linear_to_srgb("))
}

///|
test "uniform_store: sanitization, empty struct skip, 16B alignment, dirty patch & flush" {
  assert_eq(@Shaders.sanitize_id("my-node.1"), "my_node_1")
  assert_eq(@Shaders.sanitize_field_name("loop"), "f_loop")
  assert_eq(@Shaders.sanitize_field_name("sampler"), "f_sampler")
  assert_eq(@Shaders.sanitize_field_name("0size"), "f_0size")
  assert_eq(@Shaders.sanitize_field_name("speed"), "speed")

  let specs : Array[@Shaders.NodeUniformSpec] = [
    // Empty node must be omitted from ShaderUniforms so WGSL gets no `struct {}`.
    {
      node_id: "empty-node",
      struct_key: @Shaders.node_struct_key("empty-node"),
      fields: [],
    },
    {
      node_id: "grad-1",
      struct_key: @Shaders.node_struct_key("grad-1"),
      fields: [
        {
          name: "loop",
          ty: @Shaders.UniformFieldType::F32,
          default_value: @TypeGpu.Value::ScalarF(1.0),
        },
        {
          name: "tint",
          ty: @Shaders.UniformFieldType::Vec4f,
          default_value: @TypeGpu.Value::VecOf([0.25, 0.5, 0.75, 1.0]),
        },
      ],
    },
  ]
  let combined_layout = @Shaders.combined_uniform_layout(specs[:])
  assert_true(
    @TypeGpu.is_host_shareable(combined_layout, @TypeGpu.AddressSpace::Uniform),
  )
  let wgsl_text = @TypeGpu.uniform_struct_wgsl(
    "ShaderUniforms", combined_layout,
  )
  assert_false(wgsl_text.contains("empty_node"))
  assert_true(wgsl_text.contains("n_grad_1"))
  let combined_wgsl_ty = @Shaders.combined_uniform_wgsl_ty(specs[:])
  let probe_fn = @TypeGpu.GpuFn::new(
    "probe_u",
    params=[{ name: "uv", ty: @TypeGpu.WgslType::Vec2f, }],
    param_attrs=[{ location: Some(0), builtin: None, interpolate: None, }],
    ret=Some(@TypeGpu.WgslType::Vec4f),
    entry=@TypeGpu.EntryKind::Fragment,
    as_entry=true,
    bindings=[
      {
        group: 0U,
        binding: 0U,
        name: "shader_uniforms",
        kind: @TypeGpu.BindingKind::Uniform(combined_wgsl_ty),
      },
    ],
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Call("vec4f", [
            @TypeGpu.Expr::Num("0.0"),
            @TypeGpu.Expr::Num("0.0"),
            @TypeGpu.Expr::Num("0.0"),
            @TypeGpu.Expr::Num("1.0"),
          ]),
        ),
      ),
    ]),
  )
  let module_wgsl = @TypeGpu.resolve_module([
    @Shaders.full_screen_triangle_vs_fn(),
    probe_fn,
  ])
  assert_true(module_wgsl.contains("f_loop:"))
  assert_false(module_wgsl.contains("empty_node"))

  let fake = @gpu.FakeExecutor::new()
  let device = @gpu.GpuDevice::new(fake)
  let root = @TypeGpu.Root::new(device)
  let store = @Shaders.UniformStore::new(root, specs[:])
  assert_false(store.is_dirty())
  let writes_before = fake.calls
    .filter(fn(c) { c.has_prefix("write_buffer") })
    .length()
  store.flush()
  let writes_after_noop = fake.calls
    .filter(fn(c) { c.has_prefix("write_buffer") })
    .length()
  assert_eq(writes_after_noop, writes_before)

  let next_sys = @Shaders.default_system_uniforms()
  next_sys.time = 2.5
  next_sys.viewport_w = 800.0
  next_sys.viewport_h = 600.0
  next_sys.aspect = 800.0 / 600.0
  store.set_system(next_sys)
  store.set_field("grad-1", "loop", @TypeGpu.Value::ScalarF(3.5))
  assert_true(store.is_dirty())
  store.flush()
  assert_false(store.is_dirty())

  let unpacked = store.buffer.read()
  match unpacked {
    FieldsOf(top) => {
      // `_sys` + `n_grad_1` (empty-node skipped).
      assert_eq(top.length(), 2)
      match top[0] {
        FieldsOf(sys_fields) => {
          assert_eq(sys_fields[0], @TypeGpu.Value::ScalarF(2.5))
          assert_eq(sys_fields[1], @TypeGpu.Value::VecOf([800.0, 600.0]))
        }
        _ => abort("expected FieldsOf for _sys")
      }
      match top[1] {
        FieldsOf(node_fields) =>
          assert_eq(node_fields[0], @TypeGpu.Value::ScalarF(3.5))
        _ => abort("expected FieldsOf for n_grad_1")
      }
    }
    _ => abort("expected top-level FieldsOf")
  }
  root.dispose()
}

///|
test "frame: easing, spring, elapsed time, and texture cap helpers" {
  assert_approx(@Shaders.apply_easing(@Shaders.Linear, -0.5), 0.0)
  assert_approx(@Shaders.apply_easing(@Shaders.Linear, 0.5), 0.5)
  assert_approx(@Shaders.apply_easing(@Shaders.EaseIn, 0.5), 0.25)
  assert_approx(@Shaders.apply_easing(@Shaders.EaseOut, 0.5), 0.75)
  assert_approx(@Shaders.apply_easing(@Shaders.EaseInOut, 0.5), 0.5)
  assert_approx(@Shaders.apply_easing(@Shaders.CubicOut, 0.5), 0.875)
  assert_approx(@Shaders.apply_easing(@Shaders.CubicOut, 1.5), 1.0)

  let (p1, v1) = @Shaders.apply_spring(0.0, 1.0, 0.0, 200.0, 28.0, 0.1)
  assert_true(p1 > 0.0 && p1 <= 1.5)
  assert_true(v1.abs() < 50.0)

  assert_approx(@Shaders.derive_elapsed_time(100.0, 116.0, 1.0), 1.016)
  assert_approx(@Shaders.derive_elapsed_time(100.0, 50.0, 1.0), 1.0)
  assert_approx(@Shaders.derive_elapsed_time(0.0, 5000.0, 1.0, max_dt=0.1), 1.1)

  assert_eq(@Shaders.clamp_to_texture_cap(4000, 2000, 2048), (2048, 1024))
  assert_eq(@Shaders.clamp_to_texture_cap(640, 480, 2048), (640, 480))
  assert_eq(@Shaders.clamp_to_texture_cap(0, -5, 2048), (1, 1))
}

///|
#warnings("-reserved_keyword")
test "composer: multi-node blend + mask + RTT + UV transform + tonemap" {
  let solid_def = @Shaders.ShaderDef::new(
    "SolidColor",
    uniform_fields=[
      {
        name: "color",
        ty: @Shaders.UniformFieldType::Vec4f,
        default_value: @TypeGpu.Value::VecOf([1.0, 0.0, 0.0, 1.0]),
      },
    ],
    build_fragment=fn(ctx) { @Shaders.uniform(ctx.node_id, "color") },
  )
  let mask_def = @Shaders.ShaderDef::new("MaskShape", build_fragment=fn(_ctx) {
    @Shaders.vec4(
      @Shaders.lit_f(1.0),
      @Shaders.lit_f(1.0),
      @Shaders.lit_f(1.0),
      @Shaders.lit_f(0.5),
    )
  })
  let blur_def = @Shaders.ShaderDef::new(
    "BoxTintFilter",
    requires_rtt=true,
    requires_child=true,
    uniform_fields=[
      {
        name: "gain",
        ty: @Shaders.UniformFieldType::F32,
        default_value: @TypeGpu.Value::ScalarF(0.8),
      },
    ],
    build_fragment=fn(ctx) {
      let key = ctx.child_tex_key.unwrap()
      let s = @Shaders.tex_sample(key, @Shaders.LinearClamp, ctx.uv)
      @Shaders.vec4_rgb_a(
        @Shaders.mul(
          @Shaders.prop(s, "rgb"),
          @Shaders.uniform(ctx.node_id, "gain"),
        ),
        @Shaders.prop(s, "a"),
      )
    },
  )

  let bg = @Shaders.ShaderNode::new("bg", solid_def)
  let mask_child = @Shaders.ShaderNode::new("mask-circle", mask_def)
  let masked_fg = @Shaders.ShaderNode::new(
    "fg",
    solid_def,
    blend_mode=@kit.BlendMode::Multiply,
    opacity=0.75,
    mask_type=Some(@kit.MaskType::Alpha),
    transform={ ..@kit.default_transform(), scale: 1.5, offset_x: 0.1, },
    children=[mask_child],
  )
  let filter_root = @Shaders.ShaderNode::new("filter", blur_def, children=[
    bg, masked_fg,
  ])
  let opts : @Shaders.ComposeOptions = {
    tone_mapping: @kit.ToneMappingMode::Aces,
    output_srgb: true,
    flip_y: true,
    premultiply_alpha: false,
  }
  let ir = @Shaders.compose_graph([filter_root], options=opts)
  // Masked fg creates mask RTT + transform RTT, and filter creates child RTT -> 3 RTTs + 1 Canvas.
  assert_eq(ir.rtt_keys.length(), 3)
  assert_eq(ir.passes.length(), 4)
  match ir.passes[3].target {
    Canvas => ()
    Rtt(_) => abort("expected final pass to target Canvas")
  }
  let vs = @Shaders.full_screen_triangle_vs_fn()
  assert_true(
    @TypeGpu.check_varyings(vs, Some(ir.passes[3].fragment_fn)) is None,
  )
  let final_wgsl = @TypeGpu.resolve_module([vs, ir.passes[3].fragment_fn])
  assert_true(final_wgsl.contains("linear_to_srgb("))
  assert_true(final_wgsl.contains("t_rtt_"))
  assert_true(final_wgsl.contains("s_linear_clamp"))

  // Changing only uniform_values keeps `structural_hash` identical.
  let fg_recolored = @Shaders.ShaderNode::new(
    "fg",
    solid_def,
    blend_mode=@kit.BlendMode::Multiply,
    opacity=0.75,
    mask_type=Some(@kit.MaskType::Alpha),
    transform={ ..@kit.default_transform(), scale: 1.5, offset_x: 0.1, },
    uniform_values=Map([("color", @TypeGpu.Value::VecOf([0.0, 1.0, 0.0, 1.0]))]),
    children=[mask_child],
  )
  let ir2 = @Shaders.compose_graph(
    [@Shaders.ShaderNode::new("filter", blur_def, children=[bg, fg_recolored])],
    options=opts,
  )
  assert_eq(ir2.structural_hash, ir.structural_hash)

  // Changing tone mapping invalidates `structural_hash`.
  let ir3 = @Shaders.compose_graph([filter_root], options={
    ..opts,
    tone_mapping: @kit.ToneMappingMode::Reinhard,
  })
  assert_true(ir3.structural_hash != ir.structural_hash)
}

///|
test "panic composer: duplicate node id aborts" {
  let def = @Shaders.ShaderDef::new("Flat", build_fragment=fn(_ctx) {
    @Shaders.vec4(
      @Shaders.lit_f(1.0),
      @Shaders.lit_f(0.0),
      @Shaders.lit_f(0.0),
      @Shaders.lit_f(1.0),
    )
  })
  let _ = @Shaders.compose_graph([
    @Shaders.ShaderNode::new("dup", def),
    @Shaders.ShaderNode::new("dup", def),
  ])
}

///|
test "pass_manager: FakeExecutor render, sparse bind groups, cache hit, resize, dispose" {
  let fake = @gpu.FakeExecutor::new()
  let device = @gpu.GpuDevice::new(fake)
  let root = @TypeGpu.Root::new(device)

  let gen_def = @Shaders.ShaderDef::new(
    "Gen",
    requires_rtt=true,
    uniform_fields=[
      {
        name: "color",
        ty: @Shaders.UniformFieldType::Vec4f,
        default_value: @TypeGpu.Value::VecOf([0.2, 0.4, 0.6, 1.0]),
      },
    ],
    build_fragment=fn(ctx) { @Shaders.uniform(ctx.node_id, "color") },
  )
  let ir = @Shaders.compose_graph([@Shaders.ShaderNode::new("g0", gen_def)])
  let store = @Shaders.UniformStore::new(root, ir.uniform_specs[:])
  let pm = @Shaders.PassManager::new(root, width=64, height=64)
  pm.set_composition(ir, store)
  assert_eq(pm.texture_count(), 1)
  assert_eq(pm.pass_count(), 2)
  assert_eq(pm.pipeline_count(), 2)

  let target_tex = root.typed_texture(
    64,
    64,
    @gpu.TextureFormat::RGBA8Unorm,
    usages=@gpu.TEXTURE_USAGE_RENDER_ATTACHMENT | @gpu.TEXTURE_USAGE_COPY_SRC,
  )
  let target_view = target_tex.view()
  pm.render(target_view)
  assert_eq(fake.render_passes.length(), 2)

  // Re-setting an identical composition hits the pipeline cache (no new pipelines).
  let pipelines_before = fake.render_pipelines.length()
  pm.set_composition(ir, store)
  assert_eq(fake.render_pipelines.length(), pipelines_before)

  // Resize no-op returns false; actual resize recreates RTT textures and repaints.
  assert_false(pm.resize(64, 64))
  assert_true(pm.resize(128, 96))
  match pm.rtt_texture(ir.rtt_keys[0]) {
    Some(rt) => {
      assert_eq(rt.width, 128)
      assert_eq(rt.height, 96)
    }
    None => abort("expected RTT texture after resize")
  }
  let passes_before_repaint = fake.render_passes.length()
  pm.repaint_rtt()
  assert_eq(fake.render_passes.length(), passes_before_repaint + 1)

  pm.dispose()
  pm.dispose()
  root.dispose()
}

///|
test "pass_manager: group-0-only single-pass execution without RTT or textures" {
  let fake = @gpu.FakeExecutor::new()
  let device = @gpu.GpuDevice::new(fake)
  let root = @TypeGpu.Root::new(device)

  let flat_def = @Shaders.ShaderDef::new(
    "FlatColor",
    uniform_fields=[
      {
        name: "type",
        ty: @Shaders.UniformFieldType::Vec3f,
        default_value: @TypeGpu.Value::VecOf([0.2, 0.5, 0.8]),
      },
    ],
    build_fragment=fn(ctx) {
      @Shaders.vec4_rgb_a(
        @Shaders.uniform(ctx.node_id, "type"),
        @Shaders.lit_f(1.0),
      )
    },
  )
  let ir = @Shaders.compose_graph(
    [@Shaders.ShaderNode::new("flat", flat_def)],
    options={ ..@Shaders.default_compose_options(), output_srgb: false, },
  )
  assert_eq(ir.rtt_keys.length(), 0)
  assert_eq(ir.passes.length(), 1)
  let vs_flip = @Shaders.full_screen_triangle_vs_fn(flip_y=true)
  assert_true(vs_flip.to_wgsl().contains("(1.0 -"))
  let canvas_wgsl = @TypeGpu.resolve_module([
    @Shaders.full_screen_triangle_vs_fn(),
    ir.passes[0].fragment_fn,
  ])
  assert_false(canvas_wgsl.contains("linear_to_srgb("))
  assert_true(canvas_wgsl.contains("f_type"))

  let store = @Shaders.UniformStore::new(root, ir.uniform_specs[:])
  let pm = @Shaders.PassManager::new(root, width=32, height=32)
  pm.set_composition(ir, store)
  assert_eq(pm.texture_count(), 0)
  assert_eq(pm.pass_count(), 1)
  assert_false(pm.resize(64, 64))

  let target_tex = root.typed_texture(
    32,
    32,
    @gpu.TextureFormat::RGBA8Unorm,
    usages=@gpu.TEXTURE_USAGE_RENDER_ATTACHMENT,
  )
  let target_view = target_tex.view()
  pm.render(target_view)
  assert_eq(fake.render_passes.length(), 1)
  pm.dispose()
  root.dispose()
}

///|
test "composer: EdgeMode variants and premultiply_alpha update hash and WGSL" {
  let vs = @Shaders.full_screen_triangle_vs_fn()
  let flat_def = @Shaders.ShaderDef::new("FlatEdge", build_fragment=fn(_ctx) {
    @Shaders.vec4(
      @Shaders.lit_f(0.8),
      @Shaders.lit_f(0.4),
      @Shaders.lit_f(0.2),
      @Shaders.lit_f(0.5),
    )
  })
  let make_node = fn(edges : @kit.EdgeMode) -> @Shaders.ShaderNode {
    @Shaders.ShaderNode::new("edge_node", flat_def, transform={
      ..@kit.default_transform(),
      scale: 1.5,
      edges,
    })
  }
  let ir_t = @Shaders.compose_graph([make_node(@kit.EdgeMode::Transparent)])
  let ir_w = @Shaders.compose_graph([make_node(@kit.EdgeMode::Wrap)])
  let ir_m = @Shaders.compose_graph([make_node(@kit.EdgeMode::Mirror)])
  let ir_s = @Shaders.compose_graph([make_node(@kit.EdgeMode::Stretch)])
  assert_true(ir_t.structural_hash != ir_w.structural_hash)
  assert_true(ir_w.structural_hash != ir_m.structural_hash)
  assert_true(ir_m.structural_hash != ir_s.structural_hash)

  let wgsl_t = @TypeGpu.resolve_module([vs, ir_t.passes[1].fragment_fn])
  let wgsl_w = @TypeGpu.resolve_module([vs, ir_w.passes[1].fragment_fn])
  let wgsl_m = @TypeGpu.resolve_module([vs, ir_m.passes[1].fragment_fn])
  assert_true(wgsl_t.contains("step("))
  assert_true(wgsl_w.contains("s_linear_repeat"))
  assert_true(wgsl_m.contains("fract(") && wgsl_m.contains("abs("))

  let opts_straight = {
    ..@Shaders.default_compose_options(),
    output_srgb: false,
    premultiply_alpha: false,
  }
  let opts_premul = { ..opts_straight, premultiply_alpha: true, }
  let ir_straight = @Shaders.compose_graph(
    [@Shaders.ShaderNode::new("p0", flat_def)],
    options=opts_straight,
  )
  let ir_premul = @Shaders.compose_graph(
    [@Shaders.ShaderNode::new("p0", flat_def)],
    options=opts_premul,
  )
  assert_true(ir_straight.structural_hash != ir_premul.structural_hash)
  let fn_premul = ir_premul.passes[0].fragment_fn
  let premul_out = @TypeGpu.simulate_module(
    [fn_premul],
    fn_premul.name,
    [@TypeGpu.SimValue::VecF([0.5, 0.5])],
    externals=Map([]),
  )
  match premul_out {
    @TypeGpu.SimValue::VecF(xs) => {
      assert_true((xs[0] - 0.4).abs() < 1.0e-4)
      assert_true((xs[1] - 0.2).abs() < 1.0e-4)
      assert_true((xs[2] - 0.1).abs() < 1.0e-4)
      assert_true((xs[3] - 0.5).abs() < 1.0e-4)
    }
    _ => abort("expected VecF from premultiplied canvas pass")
  }
}

///|
test "panic composer: empty node id aborts" {
  let def = @Shaders.ShaderDef::new("Flat", build_fragment=fn(_ctx) {
    @Shaders.vec4(
      @Shaders.lit_f(1.0),
      @Shaders.lit_f(0.0),
      @Shaders.lit_f(0.0),
      @Shaders.lit_f(1.0),
    )
  })
  let _ = @Shaders.compose_graph([@Shaders.ShaderNode::new("", def)])
}
