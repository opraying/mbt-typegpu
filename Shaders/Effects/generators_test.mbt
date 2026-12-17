///|
/// Composition, WGSL lowering, and CPU `simulate_module` verification tests for
/// the 12 procedural generators in `Shaders/Effects/generators.mbt`.

///|
fn gen_test_value_to_sim(v : @TypeGpu.Value) -> @TypeGpu.SimValue {
  match v {
    @TypeGpu.Value::ScalarF(x) => @TypeGpu.SimValue::Scalar(x)
    @TypeGpu.Value::ScalarI(x) => @TypeGpu.SimValue::Int(x.to_int())
    @TypeGpu.Value::ScalarU(x) => @TypeGpu.SimValue::UInt(x)
    @TypeGpu.Value::ScalarB(b) => @TypeGpu.SimValue::Bool(b)
    @TypeGpu.Value::ScalarH(h) =>
      @TypeGpu.SimValue::Scalar(h.to_int().to_double())
    @TypeGpu.Value::VecOf(xs) => @TypeGpu.SimValue::VecF(xs)
    @TypeGpu.Value::FieldsOf(fs) | @TypeGpu.Value::ElemsOf(fs) =>
      @TypeGpu.SimValue::Elems(fs.map(gen_test_value_to_sim))
  }
}

///|
fn gen_test_uniform_externals(
  ir : @Shaders.CompositionIR,
  system~ : @Shaders.SystemUniformValues = @Shaders.default_system_uniforms(),
) -> Map[String, @TypeGpu.SimValue] {
  let root_fields : Map[String, @TypeGpu.SimValue] = Map([
    (
      "_sys",
      @TypeGpu.SimValue::Struct(
        Map([
          ("time", @TypeGpu.SimValue::Scalar(system.time)),
          (
            "viewport_size",
            @TypeGpu.SimValue::VecF([system.viewport_w, system.viewport_h]),
          ),
          (
            "logical_viewport_size",
            @TypeGpu.SimValue::VecF([system.logical_w, system.logical_h]),
          ),
          ("aspect", @TypeGpu.SimValue::Scalar(system.aspect)),
          (
            "pointer",
            @TypeGpu.SimValue::VecF([system.pointer_x, system.pointer_y]),
          ),
          ("pointer_active", @TypeGpu.SimValue::Scalar(system.pointer_active)),
        ]),
      ),
    ),
  ])
  for spec in ir.uniform_specs {
    if spec.fields.is_empty() {
      continue
    }
    let node_fields : Map[String, @TypeGpu.SimValue] = Map([])
    for f in spec.fields {
      node_fields[@Shaders.sanitize_field_name(f.name)] = gen_test_value_to_sim(
        f.default_value,
      )
    }
    root_fields[spec.struct_key] = @TypeGpu.SimValue::Struct(node_fields)
  }
  Map([("shader_uniforms", @TypeGpu.SimValue::Struct(root_fields))])
}

///|
fn gen_test_eval_uv(
  node : @Shaders.ShaderNode,
  u : Double,
  v : Double,
  system~ : @Shaders.SystemUniformValues = @Shaders.default_system_uniforms(),
) -> Array[Double] raise Error {
  let ir = @Shaders.compose_graph([node], options={
    ..@Shaders.default_compose_options(),
    output_srgb: false,
  })
  let frag = ir.passes[ir.passes.length() - 1].fragment_fn
  let externals = gen_test_uniform_externals(ir, system~)
  let res = @TypeGpu.simulate_module(
    [frag],
    frag.name,
    [@TypeGpu.SimValue::VecF([u, v])],
    externals~,
  )
  let rgba = match res {
    @TypeGpu.SimValue::VecF(xs) => xs
    _ => abort("expected VecF from fragment shader")
  }
  assert_eq(rgba.length(), 4)
  for c in rgba {
    assert_false(c.is_nan())
    assert_false(c.is_inf())
    assert_true(c >= 0.0 && c <= 1.0)
  }
  rgba
}

///|
fn gen_test_color_diff(a : Array[Double], b : Array[Double]) -> Double {
  let mut diff = 0.0
  for i in 0..<4 {
    let d = (a[i] - b[i]).abs()
    if d > diff {
      diff = d
    }
  }
  diff
}

///|
test "generators: all 12 definitions lower cleanly to WGSL with expected uniforms and kit helpers" {
  let vs = @Shaders.full_screen_triangle_vs_fn()
  let cases : Array[(String, @Shaders.ShaderDef, Array[String])] = [
    (
      "aurora",
      @Effects.aurora_def(),
      [
        "fn wave_stack(", "fn fbm_2d(", "color_a", "color_b", "color_c", "speed",
        "intensity", "curtain_count",
      ],
    ),
    (
      "mesh",
      @Effects.mesh_gradient_def(),
      ["color_a", "color_b", "color_c", "color_d", "speed", "warp"],
    ),
    (
      "flowing",
      @Effects.flowing_gradient_def(),
      ["angle", "speed", "scale", "color_a", "color_b", "color_c"],
    ),
    (
      "conic",
      @Effects.conic_gradient_def(),
      ["center", "angle", "color_a", "color_b", "color_c"],
    ),
    (
      "diamond",
      @Effects.diamond_gradient_def(),
      ["center", "scale", "color_a", "color_b"],
    ),
    (
      "wheel",
      @Effects.color_wheel_def(),
      ["fn hsl_to_rgb(", "center", "radius", "rotation"],
    ),
    (
      "plasma",
      @Effects.plasma_noise_def(),
      ["scale", "speed", "intensity", "color_a", "color_b"],
    ),
    (
      "fractal",
      @Effects.fractal_noise_def(),
      ["fn fbm_2d(", "scale", "speed", "contrast", "color_a", "color_b"],
    ),
    (
      "voronoi",
      @Effects.voronoi_cells_def(),
      ["fn voronoi_2d(", "scale", "jitter", "speed", "color_a", "color_b"],
    ),
    (
      "dotgrid",
      @Effects.dot_grid_def(),
      [
        "fn tile_grid(", "fn aa_step(", "scale", "dot_radius", "fg_color", "bg_color",
      ],
    ),
    (
      "checker",
      @Effects.checkerboard_def(),
      ["fn tile_grid(", "scale", "color_a", "color_b"],
    ),
    (
      "contour",
      @Effects.contour_lines_def(),
      [
        "fn fbm_2d(", "fn aa_step(", "scale", "levels", "line_width", "fg_color",
        "bg_color",
      ],
    ),
  ]
  assert_eq(@Effects.all_generator_defs().length(), 12)
  for entry in cases {
    let (node_id, def, needles) = entry
    assert_true(def.accepts_uv)
    assert_false(def.requires_rtt)
    assert_false(def.requires_child)
    let ir = @Shaders.compose_graph([@Shaders.ShaderNode::new(node_id, def)])
    assert_eq(ir.rtt_keys.length(), 0)
    assert_eq(ir.passes.length(), 1)
    let pass = ir.passes[0]
    match pass.target {
      Canvas => ()
      Rtt(_) => abort("expected single Canvas pass for standalone generator")
    }
    assert_true(@TypeGpu.check_varyings(vs, Some(pass.fragment_fn)) is None)
    let wgsl = @TypeGpu.resolve_module([vs, pass.fragment_fn])
    assert_true(wgsl.contains("fn frag_pass_canvas("))
    assert_true(wgsl.contains(@Shaders.node_struct_key(node_id)))
    for needle in needles {
      assert_true(wgsl.contains(needle))
    }
  }
}

///|
test "generators: node helper builders propagate custom uniforms" {
  let nodes = [
    @Effects.aurora_node("g_aurora", intensity=0.75, curtain_count=3.0),
    @Effects.mesh_gradient_node("g_mesh", warp=0.5),
    @Effects.flowing_gradient_node("g_flow", angle=30.0, scale=2.0),
    @Effects.conic_gradient_node("g_conic", angle=90.0),
    @Effects.diamond_gradient_node("g_diamond", scale=0.9),
    @Effects.color_wheel_node("g_wheel", radius=0.4, rotation=45.0),
    @Effects.plasma_noise_node("g_plasma", scale=6.0),
    @Effects.fractal_noise_node("g_fractal", contrast=1.5),
    @Effects.voronoi_cells_node("g_voronoi", jitter=0.6),
    @Effects.dot_grid_node("g_dot", scale=10.0, dot_radius=0.25),
    @Effects.checkerboard_node("g_check", scale=6.0),
    @Effects.contour_lines_node("g_contour", levels=8.0, line_width=0.1),
  ]
  assert_eq(nodes.length(), 12)
  let ir = @Shaders.compose_graph(nodes[:])
  assert_eq(ir.uniform_specs.length(), 12)
  let wgsl = @TypeGpu.resolve_module([
    @Shaders.full_screen_triangle_vs_fn(),
    ir.passes[0].fragment_fn,
  ])
  assert_true(wgsl.contains("n_g_aurora"))
  assert_true(wgsl.contains("n_g_contour"))
}

///|
test "generators: CPU simulate_module produces bounded [0,1] varied output across UVs" {
  let sys = @Shaders.default_system_uniforms()
  sys.time = 0.75

  // 1. Aurora (wave_stack + fbm_2d)
  let aur_a = gen_test_eval_uv(
    @Effects.aurora_node("aur"),
    0.2,
    0.2,
    system=sys,
  )
  let aur_b = gen_test_eval_uv(
    @Effects.aurora_node("aur"),
    0.75,
    0.6,
    system=sys,
  )
  assert_true(gen_test_color_diff(aur_a, aur_b) > 0.01)

  // 2. MeshGradient (4-anchor warped field)
  let mesh_a = gen_test_eval_uv(
    @Effects.mesh_gradient_node("mesh"),
    0.2,
    0.2,
    system=sys,
  )
  let mesh_b = gen_test_eval_uv(
    @Effects.mesh_gradient_node("mesh"),
    0.75,
    0.6,
    system=sys,
  )
  assert_true(gen_test_color_diff(mesh_a, mesh_b) > 0.05)

  // 3. FlowingGradient
  let flow_a = gen_test_eval_uv(
    @Effects.flowing_gradient_node("flow"),
    0.2,
    0.2,
    system=sys,
  )
  let flow_b = gen_test_eval_uv(
    @Effects.flowing_gradient_node("flow"),
    0.8,
    0.2,
    system=sys,
  )
  assert_true(gen_test_color_diff(flow_a, flow_b) > 0.05)

  // 4. ConicGradient
  let conic_a = gen_test_eval_uv(
    @Effects.conic_gradient_node("conic"),
    0.2,
    0.2,
    system=sys,
  )
  let conic_b = gen_test_eval_uv(
    @Effects.conic_gradient_node("conic"),
    0.75,
    0.6,
    system=sys,
  )
  assert_true(gen_test_color_diff(conic_a, conic_b) > 0.05)

  // 5. DiamondGradient
  let diam_a = gen_test_eval_uv(
    @Effects.diamond_gradient_node("diam"),
    0.2,
    0.2,
    system=sys,
  )
  let diam_b = gen_test_eval_uv(
    @Effects.diamond_gradient_node("diam"),
    0.75,
    0.6,
    system=sys,
  )
  assert_true(gen_test_color_diff(diam_a, diam_b) > 0.1)

  // 6. ColorWheel (hsl_to_rgb + atan2)
  let wh_a = gen_test_eval_uv(
    @Effects.color_wheel_node("wh"),
    0.2,
    0.2,
    system=sys,
  )
  let wh_b = gen_test_eval_uv(
    @Effects.color_wheel_node("wh"),
    0.75,
    0.6,
    system=sys,
  )
  assert_true(gen_test_color_diff(wh_a, wh_b) > 0.1)

  // 7. PlasmaNoise
  let pls_a = gen_test_eval_uv(
    @Effects.plasma_noise_node("pls"),
    0.2,
    0.2,
    system=sys,
  )
  let pls_b = gen_test_eval_uv(
    @Effects.plasma_noise_node("pls"),
    0.75,
    0.6,
    system=sys,
  )
  assert_true(gen_test_color_diff(pls_a, pls_b) > 0.05)

  // 8. FractalNoise (fbm_2d)
  let fbm_a = gen_test_eval_uv(
    @Effects.fractal_noise_node("fbm"),
    0.2,
    0.2,
    system=sys,
  )
  let fbm_b = gen_test_eval_uv(
    @Effects.fractal_noise_node("fbm"),
    0.75,
    0.6,
    system=sys,
  )
  assert_true(gen_test_color_diff(fbm_a, fbm_b) > 0.02)

  // 9. VoronoiCells (voronoi_2d)
  let vor_a = gen_test_eval_uv(
    @Effects.voronoi_cells_node("vor"),
    0.2,
    0.2,
    system=sys,
  )
  let mut vor_max_diff = 0.0
  for uv in [(0.75, 0.6), (0.41, 0.33), (0.63, 0.77), (0.12, 0.84)] {
    let vor_b = gen_test_eval_uv(
      @Effects.voronoi_cells_node("vor"),
      uv.0,
      uv.1,
      system=sys,
    )
    let d = gen_test_color_diff(vor_a, vor_b)
    if d > vor_max_diff {
      vor_max_diff = d
    }
  }
  assert_true(vor_max_diff > 0.05)

  // 10. DotGrid (tile_grid + aa_step)
  let dot_a = gen_test_eval_uv(
    @Effects.dot_grid_node("dot", scale=2.0, dot_radius=0.28),
    0.2,
    0.2,
    system=sys,
  )
  let dot_b = gen_test_eval_uv(
    @Effects.dot_grid_node("dot", scale=2.0, dot_radius=0.28),
    0.75,
    0.6,
    system=sys,
  )
  assert_true(gen_test_color_diff(dot_a, dot_b) > 0.5)

  // 11. Checkerboard (tile_grid)
  let chk_a = gen_test_eval_uv(
    @Effects.checkerboard_node("chk", scale=4.0),
    0.2,
    0.2,
    system=sys,
  )
  let chk_b = gen_test_eval_uv(
    @Effects.checkerboard_node("chk", scale=4.0),
    0.75,
    0.6,
    system=sys,
  )
  assert_true(gen_test_color_diff(chk_a, chk_b) > 0.4)

  // 12. ContourLines (fbm_2d + aa_step): sample across multiple UVs to hit both
  // contour lines and background.
  let cnt_a = gen_test_eval_uv(
    @Effects.contour_lines_node("cnt", scale=5.0, levels=8.0, line_width=0.2),
    0.2,
    0.2,
    system=sys,
  )
  let cnt_b = gen_test_eval_uv(
    @Effects.contour_lines_node("cnt", scale=5.0, levels=8.0, line_width=0.2),
    0.75,
    0.6,
    system=sys,
  )
  let mut cnt_max_diff = gen_test_color_diff(cnt_a, cnt_b)
  for uv in [(0.13, 0.41), (0.37, 0.29), (0.52, 0.67), (0.83, 0.19)] {
    let s = gen_test_eval_uv(
      @Effects.contour_lines_node("cnt", scale=5.0, levels=8.0, line_width=0.2),
      uv.0,
      uv.1,
      system=sys,
    )
    let d = gen_test_color_diff(cnt_a, s)
    if d > cnt_max_diff {
      cnt_max_diff = d
    }
  }
  assert_true(cnt_max_diff > 0.1)

  // Animated generators respond to `_sys.time`.
  let sys_later = @Shaders.default_system_uniforms()
  sys_later.time = 2.5
  let aur_later = gen_test_eval_uv(
    @Effects.aurora_node("aur"),
    0.35,
    0.55,
    system=sys_later,
  )
  let aur_earlier = gen_test_eval_uv(
    @Effects.aurora_node("aur"),
    0.35,
    0.55,
    system=sys,
  )
  assert_true(gen_test_color_diff(aur_earlier, aur_later) > 0.01)

  // ConicGradient and ColorWheel stay finite at exact center (atan2(0, 0) guard).
  let conic_center = gen_test_eval_uv(
    @Effects.conic_gradient_node("conic_c"),
    0.5,
    0.5,
    system=sys,
  )
  let wheel_center = gen_test_eval_uv(
    @Effects.color_wheel_node("wheel_c"),
    0.5,
    0.5,
    system=sys,
  )
  assert_true(conic_center[3] > 0.9)
  assert_true(wheel_center[3] > 0.9)
}
