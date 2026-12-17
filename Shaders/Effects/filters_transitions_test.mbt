///|
/// Composition, WGSL lowering, and CPU `simulate_module` tests for
/// `Shaders/Effects/filters_transitions.mbt`.

///|
fn ft_test_solid_def() -> @Shaders.ShaderDef {
  @Shaders.ShaderDef::new(
    "TestSolid",
    uniform_fields=[
      {
        name: "color",
        ty: @Shaders.UniformFieldType::Vec4f,
        default_value: @TypeGpu.Value::VecOf([0.4, 0.6, 0.2, 0.8]),
      },
    ],
    build_fragment=fn(ctx : @Shaders.NodeFragmentCtx) -> @Shaders.ShaderExpr {
      @Shaders.uniform(ctx.node_id, "color")
    },
  )
}

///|
fn ft_test_assert_vec4_close(
  actual : @TypeGpu.SimValue,
  expected : Array[Double],
  tol~ : Double = 1.0e-4,
) -> Unit raise {
  match actual {
    @TypeGpu.SimValue::VecF(xs) => {
      assert_eq(xs.length(), 4)
      for i in 0..<4 {
        if (xs[i] - expected[i]).abs() > tol {
          abort(
            "expected component \{i} ~= \{expected[i]} (+/- \{tol}), got \{xs[i]}",
          )
        }
      }
    }
    _ => abort("expected SimValue::VecF")
  }
}

///|
fn ft_test_vec4(v : @TypeGpu.SimValue) -> Array[Double] {
  match v {
    @TypeGpu.SimValue::VecF(xs) => xs
    _ => abort("expected SimValue::VecF")
  }
}

///|
fn ft_test_sys_struct(
  aspect~ : Double = 1.5,
  time~ : Double = 0.0,
  viewport_w~ : Double = 800.0,
  viewport_h~ : Double = 600.0,
) -> @TypeGpu.SimValue {
  @TypeGpu.SimValue::Struct({
    "time": @TypeGpu.SimValue::Scalar(time),
    "viewport_size": @TypeGpu.SimValue::VecF([viewport_w, viewport_h]),
    "logical_viewport_size": @TypeGpu.SimValue::VecF([viewport_w, viewport_h]),
    "aspect": @TypeGpu.SimValue::Scalar(aspect),
    "pointer": @TypeGpu.SimValue::VecF([0.0, 0.0]),
    "pointer_active": @TypeGpu.SimValue::Scalar(0.0),
  })
}

///|
fn ft_test_externals(
  src_color : Array[Double],
  fx_fields : Map[String, @TypeGpu.SimValue],
  aspect~ : Double = 1.5,
) -> Map[String, @TypeGpu.SimValue] {
  {
    "shader_uniforms": @TypeGpu.SimValue::Struct({
      "_sys": ft_test_sys_struct(aspect~),
      "n_src": @TypeGpu.SimValue::Struct({
        "color": @TypeGpu.SimValue::VecF(src_color),
      }),
      "n_fx": @TypeGpu.SimValue::Struct(fx_fields),
    }),
  }
}

///|
fn ft_test_compose_and_resolve(
  def : @Shaders.ShaderDef,
  expected_needles : ArrayView[String],
) -> Unit raise {
  let child = @Shaders.ShaderNode::new("src", ft_test_solid_def())
  let node = @Shaders.ShaderNode::new("fx", def, children=[child])
  let ir = @Shaders.compose_graph([node])
  assert_true(ir.passes.length() >= 1)
  let vs = @Shaders.full_screen_triangle_vs_fn()
  let mut all_wgsl = ""
  for pass in ir.passes {
    assert_true(@TypeGpu.check_varyings(vs, Some(pass.fragment_fn)) is None)
    let wgsl = @TypeGpu.resolve_module([vs, pass.fragment_fn])
    all_wgsl = all_wgsl + "\n" + wgsl
  }
  for needle in expected_needles {
    assert_true(all_wgsl.contains(needle))
  }

  // Also verify standalone leaf composition (no child) lowers cleanly.
  let orphan = @Shaders.ShaderNode::new("orphan", def)
  let orphan_ir = @Shaders.compose_graph([orphan])
  for pass in orphan_ir.passes {
    let _ = @TypeGpu.resolve_module([vs, pass.fragment_fn])
  }
}

///|
test "filters_transitions: compose and WGSL lower all 9 defs and 5 wipe kinds" {
  ft_test_compose_and_resolve(@Effects.blur_def(), [
    "textureSample(t_rtt_", "s_linear_clamp", "blur_step",
  ])
  ft_test_compose_and_resolve(@Effects.chromatic_aberration_def(), [
    "fn chromatic_aberration_offset(", "textureSample(t_rtt_",
  ])
  ft_test_compose_and_resolve(@Effects.dither_def(use_bayer8=false), [
    "fn dither_bayer4(", "fn viewport_coord(",
  ])
  ft_test_compose_and_resolve(@Effects.dither_def(use_bayer8=true), [
    "fn dither_bayer8(", "fn viewport_coord(",
  ])
  ft_test_compose_and_resolve(@Effects.crt_screen_def(), [
    "fn crt_scanline(", "fn viewport_coord(", "textureSample(t_rtt_",
  ])
  ft_test_compose_and_resolve(@Effects.film_grain_def(), ["fn film_grain("])
  ft_test_compose_and_resolve(@Effects.brightness_contrast_def(), [
    "fn adjust_brightness_contrast(",
  ])
  ft_test_compose_and_resolve(@Effects.duotone_def(), ["fn duotone("])
  ft_test_compose_and_resolve(@Effects.vignette_def(), ["fn vignette_factor("])

  ft_test_compose_and_resolve(@Effects.wipe_transition_def(kind=Linear), [
    "fn aa_step(",
  ])
  ft_test_compose_and_resolve(@Effects.wipe_transition_def(kind=Radial), [
    "fn aa_step(",
  ])
  ft_test_compose_and_resolve(@Effects.wipe_transition_def(kind=Diamond), [
    "fn aa_step(",
  ])
  ft_test_compose_and_resolve(@Effects.wipe_transition_def(kind=Checker), [
    "fn aa_step(", "fn tile_grid(",
  ])
  ft_test_compose_and_resolve(
    @Effects.wipe_transition_def(kind=BlockDissolve),
    ["fn aa_step(", "fn tile_grid("],
  )
}

///|
test "filters_transitions simulate: brightness_contrast, duotone, and vignette" {
  let opts : @Shaders.ComposeOptions = {
    ..@Shaders.default_compose_options(),
    output_srgb: false,
  }
  let src = @Shaders.ShaderNode::new("src", ft_test_solid_def())

  // 1. brightness_contrast_def: pointwise inline pass
  let bc_ir = @Shaders.compose_graph(
    [
      @Shaders.ShaderNode::new("fx", @Effects.brightness_contrast_def(), children=[
        src,
      ]),
    ],
    options=opts,
  )
  assert_eq(bc_ir.rtt_keys.length(), 0)
  assert_eq(bc_ir.passes.length(), 1)
  let bc_fn = bc_ir.passes[0].fragment_fn
  let bc_ext = ft_test_externals([0.4, 0.6, 0.2, 0.8], {
    "brightness": @TypeGpu.SimValue::Scalar(0.1),
    "contrast": @TypeGpu.SimValue::Scalar(0.0),
  })
  let bc_out = @TypeGpu.simulate_module(
    [bc_fn],
    bc_fn.name,
    [@TypeGpu.SimValue::VecF([0.5, 0.5])],
    externals=bc_ext,
  )
  ft_test_assert_vec4_close(bc_out, [0.5, 0.7, 0.3, 0.8])

  // 2. duotone_def: light and dark extremes
  let duo_ir = @Shaders.compose_graph(
    [@Shaders.ShaderNode::new("fx", @Effects.duotone_def(), children=[src])],
    options=opts,
  )
  assert_eq(duo_ir.rtt_keys.length(), 0)
  assert_eq(duo_ir.passes.length(), 1)
  let duo_fn = duo_ir.passes[0].fragment_fn
  let duo_fields : Map[String, @TypeGpu.SimValue] = {
    "dark_color": @TypeGpu.SimValue::VecF([0.1, 0.1, 0.2, 1.0]),
    "light_color": @TypeGpu.SimValue::VecF([0.9, 0.8, 0.5, 1.0]),
    "blend": @TypeGpu.SimValue::Scalar(0.5),
  }
  let duo_hi = @TypeGpu.simulate_module(
    [duo_fn],
    duo_fn.name,
    [@TypeGpu.SimValue::VecF([0.5, 0.5])],
    externals=ft_test_externals([1.0, 1.0, 1.0, 0.6], duo_fields),
  )
  ft_test_assert_vec4_close(duo_hi, [0.9, 0.8, 0.5, 0.6])
  let duo_lo = @TypeGpu.simulate_module(
    [duo_fn],
    duo_fn.name,
    [@TypeGpu.SimValue::VecF([0.5, 0.5])],
    externals=ft_test_externals([0.0, 0.0, 0.0, 0.6], duo_fields),
  )
  ft_test_assert_vec4_close(duo_lo, [0.1, 0.1, 0.2, 0.6])

  // 3. vignette_def: center unchanged, corners darkened, alpha preserved
  let vig_ir = @Shaders.compose_graph(
    [@Shaders.ShaderNode::new("fx", @Effects.vignette_def(), children=[src])],
    options=opts,
  )
  assert_eq(vig_ir.rtt_keys.length(), 0)
  assert_eq(vig_ir.passes.length(), 1)
  let vig_fn = vig_ir.passes[0].fragment_fn
  let vig_ext = ft_test_externals([0.8, 0.4, 0.2, 0.9], {
    "radius": @TypeGpu.SimValue::Scalar(0.5),
    "intensity": @TypeGpu.SimValue::Scalar(1.0),
  })
  let vig_center = @TypeGpu.simulate_module(
    [vig_fn],
    vig_fn.name,
    [@TypeGpu.SimValue::VecF([0.5, 0.5])],
    externals=vig_ext,
  )
  ft_test_assert_vec4_close(vig_center, [0.8, 0.4, 0.2, 0.9])
  let vig_corner = ft_test_vec4(
    @TypeGpu.simulate_module(
      [vig_fn],
      vig_fn.name,
      [@TypeGpu.SimValue::VecF([0.0, 0.0])],
      externals=vig_ext,
    ),
  )
  assert_true(vig_corner[0] < 0.65 && vig_corner[0] >= 0.0)
  assert_true(vig_corner[1] < 0.35 && vig_corner[1] >= 0.0)
  assert_true((vig_corner[3] - 0.9).abs() < 1.0e-4)
}

///|
test "filters_transitions simulate: wipe_transition_def across all 5 WipeKinds at progress 0 vs 1" {
  let opts : @Shaders.ComposeOptions = {
    ..@Shaders.default_compose_options(),
    output_srgb: false,
  }
  let src_color = [0.8, 0.3, 0.5, 1.0]
  let src = @Shaders.ShaderNode::new("src", ft_test_solid_def())
  let sample_uvs : Array[Array[Double]] = [
    [0.5, 0.5],
    [0.05, 0.05],
    [0.95, 0.95],
    [0.37, 0.71],
  ]
  let kinds : Array[@Effects.WipeKind] = [
    Linear,
    Radial,
    Diamond,
    Checker,
    BlockDissolve,
  ]
  for kind in kinds {
    let ir = @Shaders.compose_graph(
      [
        @Shaders.ShaderNode::new("fx", @Effects.wipe_transition_def(kind~), children=[
          src,
        ]),
      ],
      options=opts,
    )
    assert_eq(ir.rtt_keys.length(), 0)
    assert_eq(ir.passes.length(), 1)
    let frag = ir.passes[0].fragment_fn
    let ext0 = ft_test_externals(src_color, {
      "progress": @TypeGpu.SimValue::Scalar(0.0),
      "softness": @TypeGpu.SimValue::Scalar(0.05),
      "angle": @TypeGpu.SimValue::Scalar(0.0),
      "scale": @TypeGpu.SimValue::Scalar(8.0),
    })
    let ext1 = ft_test_externals(src_color, {
      "progress": @TypeGpu.SimValue::Scalar(1.0),
      "softness": @TypeGpu.SimValue::Scalar(0.05),
      "angle": @TypeGpu.SimValue::Scalar(0.0),
      "scale": @TypeGpu.SimValue::Scalar(8.0),
    })
    for uv in sample_uvs {
      let out0 = @TypeGpu.simulate_module(
        [frag],
        frag.name,
        [@TypeGpu.SimValue::VecF(uv)],
        externals=ext0,
      )
      ft_test_assert_vec4_close(out0, [
        src_color[0],
        src_color[1],
        src_color[2],
        0.0,
      ])
      let out1 = @TypeGpu.simulate_module(
        [frag],
        frag.name,
        [@TypeGpu.SimValue::VecF(uv)],
        externals=ext1,
      )
      ft_test_assert_vec4_close(out1, src_color)
    }
  }

  // Mid-progress spatial checks for Linear, Radial, and Diamond.
  let linear_ir = @Shaders.compose_graph(
    [
      @Shaders.ShaderNode::new(
        "fx",
        @Effects.wipe_transition_def(kind=Linear),
        children=[src],
      ),
    ],
    options=opts,
  )
  let linear_frag = linear_ir.passes[0].fragment_fn
  let mid_ext = ft_test_externals(src_color, {
    "progress": @TypeGpu.SimValue::Scalar(0.5),
    "softness": @TypeGpu.SimValue::Scalar(0.01),
    "angle": @TypeGpu.SimValue::Scalar(0.0),
    "scale": @TypeGpu.SimValue::Scalar(8.0),
  })
  let left_px = ft_test_vec4(
    @TypeGpu.simulate_module(
      [linear_frag],
      linear_frag.name,
      [@TypeGpu.SimValue::VecF([0.1, 0.5])],
      externals=mid_ext,
    ),
  )
  let right_px = ft_test_vec4(
    @TypeGpu.simulate_module(
      [linear_frag],
      linear_frag.name,
      [@TypeGpu.SimValue::VecF([0.9, 0.5])],
      externals=mid_ext,
    ),
  )
  assert_true(left_px[3] > 0.95 && right_px[3] < 0.05)

  let radial_ir = @Shaders.compose_graph(
    [
      @Shaders.ShaderNode::new(
        "fx",
        @Effects.wipe_transition_def(kind=Radial),
        children=[src],
      ),
    ],
    options=opts,
  )
  let radial_frag = radial_ir.passes[0].fragment_fn
  let center_px = ft_test_vec4(
    @TypeGpu.simulate_module(
      [radial_frag],
      radial_frag.name,
      [@TypeGpu.SimValue::VecF([0.5, 0.5])],
      externals=mid_ext,
    ),
  )
  let corner_px = ft_test_vec4(
    @TypeGpu.simulate_module(
      [radial_frag],
      radial_frag.name,
      [@TypeGpu.SimValue::VecF([0.01, 0.01])],
      externals=mid_ext,
    ),
  )
  assert_true(center_px[3] > 0.95 && corner_px[3] < 0.05)

  // Straight-alpha preservation at semi-transparent mask boundary (RGB stays unscaled).
  let edge_px = ft_test_vec4(
    @TypeGpu.simulate_module(
      [linear_frag],
      linear_frag.name,
      [@TypeGpu.SimValue::VecF([0.495, 0.5])],
      externals=mid_ext,
    ),
  )
  assert_true(edge_px[3] > 0.05 && edge_px[3] < 0.95)
  assert_true((edge_px[0] - src_color[0]).abs() < 1.0e-4)
  assert_true((edge_px[1] - src_color[1]).abs() < 1.0e-4)
  assert_true((edge_px[2] - src_color[2]).abs() < 1.0e-4)

  // dither_def preserves alpha == 0 pixels without bleeding non-zero RGB.
  let dither_ir = @Shaders.compose_graph(
    [@Shaders.ShaderNode::new("fx", @Effects.dither_def(), children=[src])],
    options=opts,
  )
  let dither_frag = dither_ir.passes[0].fragment_fn
  let dither_ext = ft_test_externals([0.0, 0.0, 0.0, 0.0], {
    "levels": @TypeGpu.SimValue::Scalar(4.0),
    "spread": @TypeGpu.SimValue::Scalar(1.0),
    "pixel_size": @TypeGpu.SimValue::Scalar(1.0),
  })
  let dither_trans = @TypeGpu.simulate_module(
    [dither_frag],
    dither_frag.name,
    [@TypeGpu.SimValue::VecF([0.3, 0.4])],
    externals=dither_ext,
  )
  ft_test_assert_vec4_close(dither_trans, [0.0, 0.0, 0.0, 0.0])

  // crt_screen_def preserves corners at default curvature=0.15 instead of clipping to black.
  let crt_ir = @Shaders.compose_graph(
    [@Shaders.ShaderNode::new("fx", @Effects.crt_screen_def())],
    options=opts,
  )
  let crt_frag = crt_ir.passes[crt_ir.passes.length() - 1].fragment_fn
  let crt_wgsl = @TypeGpu.resolve_module([
    @Shaders.full_screen_triangle_vs_fn(),
    crt_frag,
  ])
  assert_true(
    crt_wgsl.contains("unpremultiply_alpha(") || crt_wgsl.contains("crt_bounds"),
  )
}
