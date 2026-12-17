///|
/// WGSL lowering and CPU `simulate` tests for `Shaders/Kit` core modules
/// (`blend.mbt`, `mask.mbt`, `color_ops.mbt`, `coords_fields.mbt`).

///|
fn kc_approx(a : Double, b : Double, tol~ : Double = 1.0e-4) -> Bool {
  (a - b).abs() < tol
}

///|
fn kc_assert_scalar_close(
  actual : @TypeGpu.SimValue,
  expected : Double,
  tol~ : Double = 1.0e-4,
) -> Unit raise Error {
  match actual {
    @TypeGpu.SimValue::Scalar(x) => {
      assert_true(!x.is_nan())
      assert_true(kc_approx(x, expected, tol~))
    }
    _ => abort("expected Scalar")
  }
}

///|
fn kc_assert_vec2_close(
  actual : @TypeGpu.SimValue,
  expected : Array[Double],
  tol~ : Double = 1.0e-4,
) -> Unit raise Error {
  match actual {
    @TypeGpu.SimValue::VecF(xs) => {
      assert_eq(xs.length(), 2)
      for i in 0..<2 {
        assert_true(!xs[i].is_nan())
        assert_true(kc_approx(xs[i], expected[i], tol~))
      }
    }
    _ => abort("expected VecF(2)")
  }
}

///|
fn kc_assert_vec3_close(
  actual : @TypeGpu.SimValue,
  expected : Array[Double],
  tol~ : Double = 1.0e-4,
) -> Unit raise Error {
  match actual {
    @TypeGpu.SimValue::VecF(xs) => {
      assert_eq(xs.length(), 3)
      for i in 0..<3 {
        assert_true(!xs[i].is_nan())
        assert_true(kc_approx(xs[i], expected[i], tol~))
      }
    }
    _ => abort("expected VecF(3)")
  }
}

///|
fn kc_assert_vec4_close(
  actual : @TypeGpu.SimValue,
  expected : Array[Double],
  tol~ : Double = 1.0e-4,
) -> Unit raise Error {
  match actual {
    @TypeGpu.SimValue::VecF(xs) => {
      assert_eq(xs.length(), 4)
      for i in 0..<4 {
        assert_true(!xs[i].is_nan())
        assert_true(kc_approx(xs[i], expected[i], tol~))
      }
    }
    _ => abort("expected VecF(4)")
  }
}

///|
fn kc_assert_no_nan_vec4(actual : @TypeGpu.SimValue) -> Unit raise Error {
  match actual {
    @TypeGpu.SimValue::VecF(xs) => {
      assert_eq(xs.length(), 4)
      for x in xs {
        assert_true(!x.is_nan() && !x.is_inf())
      }
    }
    _ => abort("expected VecF(4)")
  }
}

///|
test "kit core: all blend, mask, color, and coords_fields fns lower cleanly to WGSL" {
  let pure_fns : Array[@TypeGpu.GpuFn] = [
    @Kit.luminance_fn(),
    @Kit.unpremultiply_alpha_fn(),
    @Kit.blend_normal_fn(),
    @Kit.blend_normal_oklch_fn(),
    @Kit.blend_normal_oklab_fn(),
    @Kit.blend_multiply_fn(),
    @Kit.blend_screen_fn(),
    @Kit.blend_linear_dodge_fn(),
    @Kit.blend_overlay_fn(),
    @Kit.blend_difference_fn(),
    @Kit.blend_color_dodge_fn(),
    @Kit.blend_exclusion_fn(),
    @Kit.blend_color_fn(),
    @Kit.blend_luminosity_fn(),
    @Kit.blend_darken_fn(),
    @Kit.blend_lighten_fn(),
    @Kit.blend_color_burn_fn(),
    @Kit.blend_linear_burn_fn(),
    @Kit.blend_soft_light_fn(),
    @Kit.blend_hard_light_fn(),
    @Kit.blend_hue_fn(),
    @Kit.blend_saturation_fn(),
    @Kit.mask_alpha_fn(),
    @Kit.mask_alpha_inverted_fn(),
    @Kit.mask_luminance_fn(),
    @Kit.mask_luminance_inverted_fn(),
    @Kit.tonemap_linear_fn(),
    @Kit.tonemap_cineon_fn(),
    @Kit.tonemap_agx_fn(),
    @Kit.tonemap_unreal_fn(),
    @Kit.tonemap_fn_for(@Kit.ToneMappingMode::Reinhard),
    @Kit.tonemap_fn_for(@Kit.ToneMappingMode::Aces),
    @Kit.tonemap_fn_for(@Kit.ToneMappingMode::Neutral),
    @Kit.tonemap_fn_for(@Kit.ToneMappingMode::Hable),
    @Kit.p3_to_srgb_fn(),
    @Kit.srgb_to_p3_fn(),
    @Kit.oklab_to_oklch_fn(),
    @Kit.oklch_to_oklab_fn(),
    @Kit.rgb_to_hsl_fn(),
    @Kit.hsl_to_rgb_fn(),
    @Kit.adjust_brightness_contrast_fn(),
    @Kit.adjust_exposure_fn(),
    @Kit.duotone_fn(),
    @Kit.grayscale_fn(),
    @Kit.viewport_coord_fn(),
    @Kit.aspect_of_fn(),
    @Kit.apply_uv_transform_fn(),
    @Kit.apply_inverse_uv_transform_fn(),
    @Kit.apply_rect_clip_mask_fn(),
    @Kit.aa_step_fn(),
    @Kit.aa_mask_fn(),
    @Kit.tile_grid_fn(),
    @Kit.tile_hex_fn(),
    @Kit.tile_brick_fn(),
    @Kit.fbm_2d_fn(),
    @Kit.fbm_3d_fn(),
    @Kit.curl_noise_2d_fn(),
    @Kit.voronoi_2d_fn(),
    @Kit.wave_stack_fn(),
  ]
  let wgsl = @TypeGpu.resolve_module(pure_fns[:])
  assert_true(!wgsl.contains("for (let "))
  for
    sig in [
      "fn blend_normal(", "fn blend_normal_oklch(", "fn blend_normal_oklab(", "fn blend_hue(",
      "fn blend_saturation(", "fn unpremultiply_alpha(", "fn mask_alpha(", "fn mask_luminance_inverted(",
      "fn tonemap_linear(", "fn tonemap_agx(", "fn tonemap_unreal(", "fn p3_to_srgb(",
      "fn srgb_to_p3(", "fn rgb_to_hsl(", "fn hsl_to_rgb(", "fn duotone(", "fn grayscale(",
      "fn apply_uv_transform(", "fn apply_inverse_uv_transform(", "fn apply_rect_clip_mask(",
      "fn tile_hex(", "fn tile_brick(", "fn fbm_2d(", "fn fbm_3d(", "fn curl_noise_2d(",
      "fn voronoi_2d(", "fn wave_stack(",
    ] {
    assert_true(wgsl.contains(sig))
  }
  let stops_wgsl = @TypeGpu.resolve_module([@Kit.sample_color_stops_fn()])
  assert_true(!stops_wgsl.contains("for (let "))
  assert_true(stops_wgsl.contains("struct ColorStopGpu {"))
  assert_true(stops_wgsl.contains("fn sample_color_stops("))
}

///|
test "kit blend simulate: compositing, all 20 modes, and NaN safety" {
  let lum = @TypeGpu.simulate(@Kit.luminance_fn(), [
    @TypeGpu.SimValue::VecF([1.0, 1.0, 1.0]),
  ])
  kc_assert_scalar_close(lum, 1.0)

  let unpremul = @TypeGpu.simulate(@Kit.unpremultiply_alpha_fn(), [
    @TypeGpu.SimValue::VecF([0.4, 0.2, 0.1, 0.5]),
  ])
  kc_assert_vec4_close(unpremul, [0.8, 0.4, 0.2, 0.5])

  let unpremul_zero = @TypeGpu.simulate(@Kit.unpremultiply_alpha_fn(), [
    @TypeGpu.SimValue::VecF([0.5, 0.5, 0.5, 0.0]),
  ])
  kc_assert_vec4_close(unpremul_zero, [0.0, 0.0, 0.0, 0.0])

  let base = @TypeGpu.SimValue::VecF([0.6, 0.4, 0.2, 1.0])
  let over = @TypeGpu.SimValue::VecF([0.5, 0.5, 0.8, 1.0])
  kc_assert_vec4_close(
    @TypeGpu.simulate(@Kit.blend_fn_for(@Kit.BlendMode::Multiply), [
      base,
      over,
      @TypeGpu.SimValue::Scalar(1.0),
    ]),
    [0.3, 0.2, 0.16, 1.0],
  )
  kc_assert_vec4_close(
    @TypeGpu.simulate(@Kit.blend_fn_for(@Kit.BlendMode::Difference), [
      base,
      over,
      @TypeGpu.SimValue::Scalar(1.0),
    ]),
    [0.1, 0.1, 0.6, 1.0],
  )
  kc_assert_vec4_close(
    @TypeGpu.simulate(@Kit.blend_fn_for(@Kit.BlendMode::NormalOklab), [
      base,
      over,
      @TypeGpu.SimValue::Scalar(0.5),
    ]),
    [0.5764, 0.4533, 0.4832, 1.0],
    tol=0.05,
  )

  // NaN-safety on degenerate achromatic / white / black inputs across all 20 modes.
  let gray = @TypeGpu.SimValue::VecF([0.5, 0.5, 0.5, 1.0])
  let white = @TypeGpu.SimValue::VecF([1.0, 1.0, 1.0, 1.0])
  let black = @TypeGpu.SimValue::VecF([0.0, 0.0, 0.0, 1.0])
  let modes : Array[@Kit.BlendMode] = [
    Normal,
    NormalOklch,
    NormalOklab,
    Multiply,
    Screen,
    LinearDodge,
    Overlay,
    Difference,
    ColorDodge,
    Exclusion,
    Color,
    Luminosity,
    Darken,
    Lighten,
    ColorBurn,
    LinearBurn,
    SoftLight,
    HardLight,
    Hue,
    Saturation,
  ]
  for mode in modes {
    let f = @Kit.blend_fn_for(mode)
    kc_assert_no_nan_vec4(
      @TypeGpu.simulate(f, [gray, white, @TypeGpu.SimValue::Scalar(0.75)]),
    )
    kc_assert_no_nan_vec4(
      @TypeGpu.simulate(f, [black, gray, @TypeGpu.SimValue::Scalar(0.0)]),
    )
  }
}

///|
test "kit mask simulate: alpha and luminance masks" {
  let target = @TypeGpu.SimValue::VecF([0.8, 0.4, 0.2, 0.5])
  let mask = @TypeGpu.SimValue::VecF([1.0, 1.0, 1.0, 0.4])
  kc_assert_vec4_close(
    @TypeGpu.simulate(@Kit.mask_fn_for(@Kit.MaskType::Alpha), [target, mask]),
    [0.8, 0.4, 0.2, 0.2],
  )
  kc_assert_vec4_close(
    @TypeGpu.simulate(@Kit.mask_fn_for(@Kit.MaskType::AlphaInverted), [
      target, mask,
    ]),
    [0.8, 0.4, 0.2, 0.3],
  )
  kc_assert_vec4_close(
    @TypeGpu.simulate(@Kit.mask_fn_for(@Kit.MaskType::Luminance), [target, mask]),
    [0.8, 0.4, 0.2, 0.5],
  )
  let dark_mask = @TypeGpu.SimValue::VecF([0.0, 0.0, 0.0, 1.0])
  kc_assert_vec4_close(
    @TypeGpu.simulate(@Kit.mask_fn_for(@Kit.MaskType::LuminanceInverted), [
      target, dark_mask,
    ]),
    [0.8, 0.4, 0.2, 0.5],
  )
}

///|
test "kit color_ops simulate: tonemappers, color conversions, stops, and filters" {
  // Linear passthrough keeps HDR > 1.
  kc_assert_vec3_close(
    @TypeGpu.simulate(@Kit.tonemap_fn_for(@Kit.ToneMappingMode::Linear), [
      @TypeGpu.SimValue::VecF([2.5, 1.0, 0.5]),
    ]),
    [2.5, 1.0, 0.5],
  )
  // Tone curves remain monotonic and bounded.
  let lo = @TypeGpu.SimValue::VecF([0.25, 0.25, 0.25])
  let hi = @TypeGpu.SimValue::VecF([4.0, 4.0, 4.0])
  for
    mode in [
      @Kit.ToneMappingMode::Reinhard,
      Cineon,
      Aces,
      Agx,
      Neutral,
      Hable,
      Unreal,
    ] {
    let f = @Kit.tonemap_fn_for(mode)
    match (@TypeGpu.simulate(f, [lo]), @TypeGpu.simulate(f, [hi])) {
      (@TypeGpu.SimValue::VecF(a), @TypeGpu.SimValue::VecF(b)) =>
        assert_true(a[0] > 0.0 && a[0] < b[0] && b[0] <= 1.02)
      _ => abort("expected VecF")
    }
  }

  // P3 <-> sRGB roundtrip.
  let srgb = @TypeGpu.SimValue::VecF([0.75, 0.35, 0.2])
  let p3 = @TypeGpu.simulate(@Kit.srgb_to_p3_fn(), [srgb])
  let srgb_rt = @TypeGpu.simulate(@Kit.p3_to_srgb_fn(), [p3])
  kc_assert_vec3_close(srgb_rt, [0.75, 0.35, 0.2], tol=1.0e-4)

  // OKLab <-> OKLCh roundtrip.
  let lab = @TypeGpu.SimValue::VecF([0.65, 0.12, -0.08])
  let lch = @TypeGpu.simulate(@Kit.oklab_to_oklch_fn(), [lab])
  let lab_rt = @TypeGpu.simulate(@Kit.oklch_to_oklab_fn(), [lch])
  kc_assert_vec3_close(lab_rt, [0.65, 0.12, -0.08], tol=1.0e-5)

  // RGB <-> HSL roundtrip including negative-hue magenta case.
  let magenta = @TypeGpu.SimValue::VecF([0.8, 0.2, 0.5])
  let hsl = @TypeGpu.simulate(@Kit.rgb_to_hsl_fn(), [magenta])
  let magenta_rt = @TypeGpu.simulate(@Kit.hsl_to_rgb_fn(), [hsl])
  kc_assert_vec3_close(magenta_rt, [0.8, 0.2, 0.5], tol=1.0e-4)

  // Color stops packing and sampling.
  let stops : Array[@Kit.ColorStop] = [
    { position: 1.0, r: 0.0, g: 0.0, b: 1.0, a: 1.0, },
    { position: 0.0, r: 1.0, g: 0.0, b: 0.0, a: 1.0, },
  ]
  let packed = @Kit.pack_stops(stops[:])
  assert_eq(packed.length(), 2)
  let sim_stops = @TypeGpu.SimValue::Elems([
    @TypeGpu.SimValue::Struct({
      "color": @TypeGpu.SimValue::VecF([1.0, 0.0, 0.0, 1.0]),
      "position": @TypeGpu.SimValue::Scalar(0.0),
    }),
    @TypeGpu.SimValue::Struct({
      "color": @TypeGpu.SimValue::VecF([0.0, 0.0, 1.0, 1.0]),
      "position": @TypeGpu.SimValue::Scalar(1.0),
    }),
  ])
  let ext : Map[String, @TypeGpu.SimValue] = { "color_stops": sim_stops }
  kc_assert_vec4_close(
    @TypeGpu.simulate(
      @Kit.sample_color_stops_fn(),
      [@TypeGpu.SimValue::Scalar(0.5), @TypeGpu.SimValue::UInt(2U)],
      externals=ext,
    ),
    [0.5, 0.0, 0.5, 1.0],
  )
  kc_assert_vec4_close(
    @TypeGpu.simulate(
      @Kit.sample_color_stops_fn(),
      [@TypeGpu.SimValue::Scalar(0.5), @TypeGpu.SimValue::UInt(0U)],
      externals=ext,
    ),
    [0.0, 0.0, 0.0, 0.0],
  )

  // Brightness/contrast, exposure, grayscale, duotone.
  let c = @TypeGpu.SimValue::VecF([0.4, 0.6, 0.2, 0.8])
  kc_assert_vec4_close(
    @TypeGpu.simulate(@Kit.adjust_brightness_contrast_fn(), [
      c,
      @TypeGpu.SimValue::Scalar(0.1),
      @TypeGpu.SimValue::Scalar(0.0),
    ]),
    [0.5, 0.7, 0.3, 0.8],
  )
  kc_assert_vec4_close(
    @TypeGpu.simulate(@Kit.adjust_exposure_fn(), [
      c,
      @TypeGpu.SimValue::Scalar(2.0),
    ]),
    [0.8, 1.2, 0.4, 0.8],
  )
  kc_assert_vec4_close(
    @TypeGpu.simulate(@Kit.grayscale_fn(), [
      @TypeGpu.SimValue::VecF([1.0, 1.0, 1.0, 0.7]),
    ]),
    [1.0, 1.0, 1.0, 0.7],
  )
  kc_assert_vec4_close(
    @TypeGpu.simulate(@Kit.duotone_fn(), [
      @TypeGpu.SimValue::VecF([1.0, 1.0, 1.0, 0.6]),
      @TypeGpu.SimValue::VecF([0.1, 0.1, 0.2, 1.0]),
      @TypeGpu.SimValue::VecF([0.9, 0.8, 0.5, 1.0]),
      @TypeGpu.SimValue::Scalar(0.5),
    ]),
    [0.9, 0.8, 0.5, 0.6],
  )
}

///|
test "kit coords_fields simulate: transforms, clip mask, tilings, and fields" {
  let def = @Kit.default_transform()
  assert_false(@Kit.needs_transformation(def))
  assert_true(@Kit.needs_transformation({ ..def, scale: 1.5, }))

  kc_assert_vec2_close(
    @TypeGpu.simulate(@Kit.viewport_coord_fn(), [
      @TypeGpu.SimValue::VecF([0.25, 0.5]),
      @TypeGpu.SimValue::VecF([800.0, 600.0]),
    ]),
    [200.0, 300.0],
  )
  kc_assert_scalar_close(
    @TypeGpu.simulate(@Kit.aspect_of_fn(), [
      @TypeGpu.SimValue::VecF([1920.0, 1080.0]),
    ]),
    1920.0 / 1080.0,
  )

  // UV transform + inverse UV transform roundtrip.
  let uv_in = @TypeGpu.SimValue::VecF([0.72, 0.31])
  let args_tail : Array[@TypeGpu.SimValue] = [
    @TypeGpu.SimValue::Scalar(0.15),
    @TypeGpu.SimValue::Scalar(-0.08),
    @TypeGpu.SimValue::Scalar(37.0),
    @TypeGpu.SimValue::Scalar(1.4),
    @TypeGpu.SimValue::Scalar(0.4),
    @TypeGpu.SimValue::Scalar(0.6),
    @TypeGpu.SimValue::Scalar(1.6),
  ]
  let fwd_args : Array[@TypeGpu.SimValue] = [uv_in]
  for a in args_tail {
    fwd_args.push(a)
  }
  let transformed = @TypeGpu.simulate(@Kit.apply_uv_transform_fn(), fwd_args)
  let inv_args : Array[@TypeGpu.SimValue] = [transformed]
  for a in args_tail {
    inv_args.push(a)
  }
  let roundtrip = @TypeGpu.simulate(
    @Kit.apply_inverse_uv_transform_fn(),
    inv_args,
  )
  kc_assert_vec2_close(roundtrip, [0.72, 0.31], tol=1.0e-5)

  // Rectangular clip mask: center inside = 1, far outside = 0.
  kc_assert_scalar_close(
    @TypeGpu.simulate(@Kit.apply_rect_clip_mask_fn(), [
      @TypeGpu.SimValue::VecF([0.5, 0.5]),
      @TypeGpu.SimValue::Scalar(0.5),
      @TypeGpu.SimValue::Scalar(0.5),
      @TypeGpu.SimValue::Scalar(0.25),
      @TypeGpu.SimValue::Scalar(0.25),
      @TypeGpu.SimValue::Scalar(0.05),
      @TypeGpu.SimValue::Scalar(15.0),
      @TypeGpu.SimValue::Scalar(1.5),
      @TypeGpu.SimValue::Scalar(0.01),
    ]),
    1.0,
  )
  kc_assert_scalar_close(
    @TypeGpu.simulate(@Kit.apply_rect_clip_mask_fn(), [
      @TypeGpu.SimValue::VecF([0.99, 0.99]),
      @TypeGpu.SimValue::Scalar(0.5),
      @TypeGpu.SimValue::Scalar(0.5),
      @TypeGpu.SimValue::Scalar(0.25),
      @TypeGpu.SimValue::Scalar(0.25),
      @TypeGpu.SimValue::Scalar(0.05),
      @TypeGpu.SimValue::Scalar(0.0),
      @TypeGpu.SimValue::Scalar(1.0),
      @TypeGpu.SimValue::Scalar(0.0),
    ]),
    0.0,
  )

  // AA step and mask.
  kc_assert_scalar_close(
    @TypeGpu.simulate(@Kit.aa_step_fn(), [
      @TypeGpu.SimValue::Scalar(0.5),
      @TypeGpu.SimValue::Scalar(0.5),
      @TypeGpu.SimValue::Scalar(0.1),
    ]),
    0.5,
  )
  kc_assert_scalar_close(
    @TypeGpu.simulate(@Kit.aa_mask_fn(), [
      @TypeGpu.SimValue::Scalar(-0.2),
      @TypeGpu.SimValue::Scalar(0.05),
    ]),
    1.0,
  )

  // Tilings: grid, hex, brick.
  kc_assert_vec4_close(
    @TypeGpu.simulate(@Kit.tile_grid_fn(), [
      @TypeGpu.SimValue::VecF([2.25, 3.75]),
    ]),
    [0.25, 0.75, 2.0, 3.0],
  )
  kc_assert_vec4_close(
    @TypeGpu.simulate(@Kit.tile_brick_fn(), [
      @TypeGpu.SimValue::VecF([0.25, 1.5]),
    ]),
    [0.75, 0.5, 0.0, 1.0],
  )
  match
    @TypeGpu.simulate(@Kit.tile_hex_fn(), [
      @TypeGpu.SimValue::VecF([0.8660254, 0.5]),
    ]) {
    @TypeGpu.SimValue::VecF(xs) => {
      assert_eq(xs.length(), 4)
      assert_true(kc_approx(xs[0], 0.0, tol=1.0e-4))
      assert_true(kc_approx(xs[1], 0.0, tol=1.0e-4))
    }
    _ => abort("expected VecF(4)")
  }

  // FBM, curl, Voronoi, and wave_stack.
  match
    @TypeGpu.simulate(@Kit.fbm_2d_fn(), [
      @TypeGpu.SimValue::VecF([1.25, 2.5]),
      @TypeGpu.SimValue::Int(4),
      @TypeGpu.SimValue::Scalar(2.0),
      @TypeGpu.SimValue::Scalar(0.5),
    ]) {
    @TypeGpu.SimValue::Scalar(v) =>
      assert_true(!v.is_nan() && v >= -1.5 && v <= 1.5)
    _ => abort("expected Scalar")
  }
  match
    @TypeGpu.simulate(@Kit.fbm_3d_fn(), [
      @TypeGpu.SimValue::VecF([1.25, 2.5, 0.75]),
      @TypeGpu.SimValue::Int(3),
      @TypeGpu.SimValue::Scalar(2.0),
      @TypeGpu.SimValue::Scalar(0.5),
    ]) {
    @TypeGpu.SimValue::Scalar(v) =>
      assert_true(!v.is_nan() && v >= -1.5 && v <= 1.5)
    _ => abort("expected Scalar")
  }
  match
    @TypeGpu.simulate(@Kit.curl_noise_2d_fn(), [
      @TypeGpu.SimValue::VecF([1.25, 2.5]),
      @TypeGpu.SimValue::Scalar(0.01),
    ]) {
    @TypeGpu.SimValue::VecF(xs) => {
      assert_eq(xs.length(), 2)
      assert_true(!xs[0].is_nan() && !xs[1].is_nan())
    }
    _ => abort("expected VecF(2)")
  }
  kc_assert_vec2_close(
    @TypeGpu.simulate(@Kit.voronoi_2d_fn(), [
      @TypeGpu.SimValue::VecF([2.5, 3.5]),
      @TypeGpu.SimValue::Scalar(0.0),
    ]),
    [0.0, 1.0],
    tol=1.0e-5,
  )
  match
    @TypeGpu.simulate(@Kit.voronoi_2d_fn(), [
      @TypeGpu.SimValue::VecF([2.3, 3.7]),
      @TypeGpu.SimValue::Scalar(1.0),
    ]) {
    @TypeGpu.SimValue::VecF(xs) => {
      assert_eq(xs.length(), 2)
      assert_true(xs[0] >= 0.0 && xs[0] <= xs[1])
    }
    _ => abort("expected VecF(2)")
  }
  match
    @TypeGpu.simulate(@Kit.wave_stack_fn(), [
      @TypeGpu.SimValue::VecF([1.5, -0.7]),
      @TypeGpu.SimValue::Scalar(0.4),
      @TypeGpu.SimValue::Int(4),
      @TypeGpu.SimValue::Scalar(2.0),
      @TypeGpu.SimValue::Scalar(0.5),
    ]) {
    @TypeGpu.SimValue::Scalar(v) =>
      assert_true(!v.is_nan() && v >= -1.0 && v <= 1.0)
    _ => abort("expected Scalar")
  }
}
