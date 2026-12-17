///|
/// Tests for all 8 lighting, glass/frost, shadow/glow, and SDF shape
/// `ShaderDef` constructors: composition via `compose_graph`, WGSL lowering
/// via `@TypeGpu.resolve_module`, standalone vs child-RTT sampling, and CPU
/// shader simulation via `@TypeGpu.simulate_module`.

///|
fn ls_test_value_to_sim(v : @TypeGpu.Value) -> @TypeGpu.SimValue {
  match v {
    ScalarF(x) => @TypeGpu.SimValue::Scalar(x)
    ScalarI(i) => @TypeGpu.SimValue::Int(i.to_int())
    ScalarU(u) => @TypeGpu.SimValue::UInt(u)
    ScalarB(b) => @TypeGpu.SimValue::Bool(b)
    ScalarH(h) => @TypeGpu.SimValue::Scalar(h.to_int().to_double())
    VecOf(xs) => @TypeGpu.SimValue::VecF(xs.copy())
    FieldsOf(fs) => {
      let elems : Array[@TypeGpu.SimValue] = []
      for item in fs {
        elems.push(ls_test_value_to_sim(item))
      }
      @TypeGpu.SimValue::Elems(elems)
    }
    ElemsOf(es) => {
      let elems : Array[@TypeGpu.SimValue] = []
      for item in es {
        elems.push(ls_test_value_to_sim(item))
      }
      @TypeGpu.SimValue::Elems(elems)
    }
  }
}

///|
fn ls_test_sim_externals_for(
  ir : @Shaders.CompositionIR,
  sys~ : @Shaders.SystemUniformValues = @Shaders.default_system_uniforms(),
) -> Map[String, @TypeGpu.SimValue] {
  let root_fields : Map[String, @TypeGpu.SimValue] = Map([])
  let sys_map : Map[String, @TypeGpu.SimValue] = Map([
    ("time", @TypeGpu.SimValue::Scalar(sys.time)),
    ("viewport_size", @TypeGpu.SimValue::VecF([sys.viewport_w, sys.viewport_h])),
    (
      "logical_viewport_size",
      @TypeGpu.SimValue::VecF([sys.logical_w, sys.logical_h]),
    ),
    ("aspect", @TypeGpu.SimValue::Scalar(sys.aspect)),
    ("pointer", @TypeGpu.SimValue::VecF([sys.pointer_x, sys.pointer_y])),
    ("pointer_active", @TypeGpu.SimValue::Scalar(sys.pointer_active)),
  ])
  root_fields["_sys"] = @TypeGpu.SimValue::Struct(sys_map)
  for spec in ir.uniform_specs {
    let node_map : Map[String, @TypeGpu.SimValue] = Map([])
    for field in spec.fields {
      let fname = @Shaders.sanitize_field_name(field.name)
      node_map[fname] = ls_test_value_to_sim(field.default_value)
    }
    root_fields[spec.struct_key] = @TypeGpu.SimValue::Struct(node_map)
  }
  Map([("shader_uniforms", @TypeGpu.SimValue::Struct(root_fields))])
}

///|
fn ls_test_rtt_child_generator_def() -> @Shaders.ShaderDef {
  @Shaders.ShaderDef::new("TestGradientChild", requires_rtt=true, build_fragment=fn(
    ctx,
  ) {
    @Shaders.vec4(
      @Shaders.prop(ctx.uv, "x"),
      @Shaders.prop(ctx.uv, "y"),
      @Shaders.lit_f(0.75),
      @Shaders.lit_f(1.0),
    )
  })
}

///|
fn ls_test_resolve_canvas_wgsl(ir : @Shaders.CompositionIR) -> String raise {
  let vs = @Shaders.full_screen_triangle_vs_fn()
  let last = ir.passes[ir.passes.length() - 1]
  assert_true(@TypeGpu.check_varyings(vs, Some(last.fragment_fn)) is None)
  @TypeGpu.resolve_module([vs, last.fragment_fn])
}

///|
fn ls_test_expect_vec4f(v : @TypeGpu.SimValue) -> Array[Double] raise {
  match v {
    @TypeGpu.SimValue::VecF(xs) => {
      assert_eq(xs.length(), 4)
      xs
    }
    _ => abort("expected VecF(4)")
  }
}

///|
test "lighting_shapes: compose all 5 child filters with RTT child and standalone" {
  let child_def = ls_test_rtt_child_generator_def()
  let filters : Array[(String, @Shaders.ShaderDef, String)] = [
    ("glass", @Effects.glass_def(), "glass_composite("),
    ("fluted", @Effects.fluted_glass_def(), "chromatic_aberration_offset("),
    ("frost", @Effects.frost_def(), "scramble_seed2("),
    ("shadow", @Effects.drop_shadow_def(), "unpremultiply_alpha("),
    ("glow", @Effects.glow_def(), "blend_luminance("),
  ]
  for entry in filters {
    let (id, fdef, expected_fn) = entry
    // 1. Standalone composition (ctx.child = None, ctx.child_tex_key = None)
    let standalone_ir = @Shaders.compose_graph([
      @Shaders.ShaderNode::new("\{id}_alone", fdef),
    ])
    let standalone_wgsl = ls_test_resolve_canvas_wgsl(standalone_ir)
    assert_true(standalone_wgsl.contains("fn frag_pass_canvas("))

    // 2. Child RTT pipeline feeding the filter
    let child_node = @Shaders.ShaderNode::new("\{id}_bg", child_def)
    let parent_node = @Shaders.ShaderNode::new(id, fdef, children=[child_node])
    let ir = @Shaders.compose_graph([parent_node])
    assert_true(ir.rtt_keys.length() >= 1)
    assert_true(ir.passes.length() >= 2)
    let vs = @Shaders.full_screen_triangle_vs_fn()
    for pass in ir.passes {
      let wgsl = @TypeGpu.resolve_module([vs, pass.fragment_fn])
      assert_true(wgsl.length() > 0)
    }
    let canvas_wgsl = ls_test_resolve_canvas_wgsl(ir)
    assert_true(canvas_wgsl.contains("textureSample("))

    // 3. Multi-tap child_tex_key path lowers cleanly to WGSL with expected helper + textureSample
    let direct_expr = (fdef.build_fragment)({
      node_id: id,
      uv: @Shaders.var_("uv"),
      child: None,
      child_tex_key: Some("rtt_0"),
      aspect: @Shaders.sys("aspect"),
    })
    let (pre, ret, deps, reads, samplers) = @Shaders.emit_shader_expr(
      direct_expr,
    )
    assert_eq(reads, ["rtt_0"])
    assert_eq(samplers, [@Shaders.SharedSamplerKind::LinearClamp])
    let stmts = pre.copy()
    stmts.push(@TypeGpu.Stmt::Return(Some(ret)))
    let direct_fn = @TypeGpu.GpuFn::new(
      "frag_direct_" + id,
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
          kind: @TypeGpu.BindingKind::Uniform(ir.combined_uniform_ty),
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
          name: @Shaders.sampler_binding_name(
            @Shaders.SharedSamplerKind::LinearClamp,
          ),
          kind: @TypeGpu.BindingKind::Sampler,
        },
      ],
      deps=deps[:],
      body=@TypeGpu.Stmt::Block(stmts),
    )
    let direct_wgsl = @TypeGpu.resolve_module([vs, direct_fn])
    assert_true(direct_wgsl.contains(expected_fn))
    assert_true(direct_wgsl.contains("textureSample(t_rtt_0, s_linear_clamp,"))
  }
}

///|
test "lighting_shapes: compose godrays, goo, and all 4 SdfShapeKind variants" {
  let generators : Array[(String, @Shaders.ShaderDef, String)] = [
    ("godrays", @Effects.godrays_def(), "fbm_2d("),
    ("goo", @Effects.goo_def(), "op_smooth_union("),
    (
      "shape_circle",
      @Effects.sdf_shape_def(kind=@Effects.SdfShapeKind::Circle),
      "sd_disk(",
    ),
    (
      "shape_rbox",
      @Effects.sdf_shape_def(kind=@Effects.SdfShapeKind::RoundedBox),
      "sd_rounded_box2d(",
    ),
    (
      "shape_arc",
      @Effects.sdf_shape_def(kind=@Effects.SdfShapeKind::Arc),
      "sd_arc(",
    ),
    (
      "shape_hex",
      @Effects.sdf_shape_def(kind=@Effects.SdfShapeKind::Hexagon),
      "sd_hexagon2d(",
    ),
  ]
  for entry in generators {
    let (id, def, expected_fn) = entry
    let ir = @Shaders.compose_graph([@Shaders.ShaderNode::new(id, def)])
    assert_eq(ir.passes.length(), 1)
    let wgsl = ls_test_resolve_canvas_wgsl(ir)
    assert_true(wgsl.contains(expected_fn))
  }
}

///|
test "lighting_shapes: sdf_shape_def can mask a child generator via compose_graph" {
  let bg = @Shaders.ShaderNode::new("bg", @Effects.godrays_def())
  let mask = @Shaders.ShaderNode::new(
    "mask",
    @Effects.sdf_shape_def(kind=@Effects.SdfShapeKind::Hexagon),
  )
  let masked = @Shaders.ShaderNode::new(
    "masked",
    ls_test_rtt_child_generator_def(),
    mask_type=Some(@kit.MaskType::Alpha),
    children=[bg, mask],
  )
  let ir = @Shaders.compose_graph([masked])
  let wgsl = ls_test_resolve_canvas_wgsl(ir)
  assert_true(wgsl.contains("mask_alpha("))
}

///|
test "lighting_shapes: simulate_module verifies center vs corner contrast for sdf_shape, godrays, goo" {
  let opts : @Shaders.ComposeOptions = {
    tone_mapping: @kit.ToneMappingMode::Linear,
    output_srgb: false,
    flip_y: false,
    premultiply_alpha: false,
  }

  // 1. sdf_shape_def(Circle): center (0.5, 0.5) is opaque white, corner (0.05, 0.05) is transparent.
  let circle_ir = @Shaders.compose_graph(
    [
      @Shaders.ShaderNode::new(
        "c0",
        @Effects.sdf_shape_def(kind=@Effects.SdfShapeKind::Circle),
      ),
    ],
    options=opts,
  )
  let circle_fn = circle_ir.passes[0].fragment_fn
  let circle_ext = ls_test_sim_externals_for(circle_ir)
  let c_center = ls_test_expect_vec4f(
    @TypeGpu.simulate_module(
      [circle_fn],
      circle_fn.name,
      [@TypeGpu.SimValue::VecF([0.5, 0.5])],
      externals=circle_ext,
    ),
  )
  let c_corner = ls_test_expect_vec4f(
    @TypeGpu.simulate_module(
      [circle_fn],
      circle_fn.name,
      [@TypeGpu.SimValue::VecF([0.05, 0.05])],
      externals=circle_ext,
    ),
  )
  assert_true(c_center[3] > 0.99)
  assert_true(c_corner[3] < 0.01)

  // 2. godrays_def(): near light_pos (0.5, 0.25) is brighter/higher alpha than far corner (0.95, 0.95).
  let rays_ir = @Shaders.compose_graph(
    [@Shaders.ShaderNode::new("gr0", @Effects.godrays_def())],
    options=opts,
  )
  let rays_fn = rays_ir.passes[0].fragment_fn
  let rays_ext = ls_test_sim_externals_for(rays_ir)
  let gr_center = ls_test_expect_vec4f(
    @TypeGpu.simulate_module(
      [rays_fn],
      rays_fn.name,
      [@TypeGpu.SimValue::VecF([0.5, 0.25])],
      externals=rays_ext,
    ),
  )
  let gr_corner = ls_test_expect_vec4f(
    @TypeGpu.simulate_module(
      [rays_fn],
      rays_fn.name,
      [@TypeGpu.SimValue::VecF([0.95, 0.95])],
      externals=rays_ext,
    ),
  )
  let gr_center_lum = gr_center[0] + gr_center[1] + gr_center[2]
  let gr_corner_lum = gr_corner[0] + gr_corner[1] + gr_corner[2]
  assert_true(gr_center_lum > gr_corner_lum + 0.1)
  assert_true(gr_center[3] > gr_corner[3] + 0.05)

  // 3. goo_def(): center (0.5, 0.5) is inside merged metaball (alpha ~ 1.0, green-lit), corner (0.05, 0.05) is outside (alpha ~ 0.0).
  let goo_ir = @Shaders.compose_graph(
    [@Shaders.ShaderNode::new("goo0", @Effects.goo_def())],
    options=opts,
  )
  let goo_fn = goo_ir.passes[0].fragment_fn
  let goo_ext = ls_test_sim_externals_for(goo_ir)
  let goo_center = ls_test_expect_vec4f(
    @TypeGpu.simulate_module(
      [goo_fn],
      goo_fn.name,
      [@TypeGpu.SimValue::VecF([0.5, 0.5])],
      externals=goo_ext,
    ),
  )
  let goo_corner = ls_test_expect_vec4f(
    @TypeGpu.simulate_module(
      [goo_fn],
      goo_fn.name,
      [@TypeGpu.SimValue::VecF([0.05, 0.05])],
      externals=goo_ext,
    ),
  )
  assert_true(goo_center[3] > 0.95)
  assert_true(goo_center[1] > 0.2)
  assert_true(goo_corner[3] < 0.01)

  // 4. sdf_shape_def(Arc) halves arc_aperture: pi rad yields upper semicircle only.
  let arc_ir = @Shaders.compose_graph(
    [
      @Shaders.ShaderNode::new(
        "arc0",
        @Effects.sdf_shape_def(kind=@Effects.SdfShapeKind::Arc),
        uniform_values=Map([
          ("arc_aperture", @TypeGpu.Value::ScalarF(3.141592653589793)),
        ]),
      ),
    ],
    options=opts,
  )
  let arc_fn = arc_ir.passes[0].fragment_fn
  let mut arc_ext_map = ls_test_sim_externals_for(arc_ir)
  match arc_ext_map.get("shader_uniforms") {
    Some(@TypeGpu.SimValue::Struct(root_map)) => {
      let updated_root = root_map.copy()
      match updated_root.get("n_arc0") {
        Some(@TypeGpu.SimValue::Struct(n_map)) => {
          let updated_n = n_map.copy()
          updated_n["arc_aperture"] = @TypeGpu.SimValue::Scalar(
            3.141592653589793,
          )
          updated_root["n_arc0"] = @TypeGpu.SimValue::Struct(updated_n)
          arc_ext_map = Map([
            ("shader_uniforms", @TypeGpu.SimValue::Struct(updated_root)),
          ])
        }
        _ => ()
      }
    }
    _ => ()
  }
  let arc_top = ls_test_expect_vec4f(
    @TypeGpu.simulate_module(
      [arc_fn],
      arc_fn.name,
      [@TypeGpu.SimValue::VecF([0.5, 0.8])],
      externals=arc_ext_map,
    ),
  )
  let arc_bottom = ls_test_expect_vec4f(
    @TypeGpu.simulate_module(
      [arc_fn],
      arc_fn.name,
      [@TypeGpu.SimValue::VecF([0.5, 0.2])],
      externals=arc_ext_map,
    ),
  )
  assert_true(arc_top[3] > 0.9 && arc_bottom[3] < 0.05)

  // 5. glass_def divides horizontal refraction by aspect.
  let glass_ir = @Shaders.compose_graph(
    [
      @Shaders.ShaderNode::new("glass0", @Effects.glass_def(), children=[
        @Shaders.ShaderNode::new("bg", ls_test_rtt_child_generator_def()),
      ]),
    ],
    options=opts,
  )
  let glass_wgsl = ls_test_resolve_canvas_wgsl(glass_ir)
  assert_true(glass_wgsl.contains("glass_aspect"))
}
