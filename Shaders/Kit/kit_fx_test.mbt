///|
/// Tests for `Shaders/Kit/blur.mbt` and `Shaders/Kit/effects_kit.mbt`:
/// WGSL lowering, Gaussian weight normalization, compute blur simulation,
/// `SeparableBlurRunner` `FakeExecutor` caching, and CPU `simulate` verification
/// of all effects-kit functions.

///|
fn kft_approx(a : Double, b : Double, tol~ : Double = 1.0e-4) -> Bool {
  (a - b).abs() < tol
}

///|
fn kft_scalar(v : @TypeGpu.SimValue) -> Double {
  match v {
    @TypeGpu.SimValue::Scalar(x) => x
    _ => abort("expected SimValue::Scalar")
  }
}

///|
fn kft_vec(v : @TypeGpu.SimValue) -> Array[Double] {
  match v {
    @TypeGpu.SimValue::VecF(xs) => xs
    _ => abort("expected SimValue::VecF")
  }
}

///|
fn kft_sum(xs : Array[Double]) -> Double {
  let mut s = 0.0
  for x in xs {
    s += x
  }
  s
}

///|
test "kit fx: WGSL lowering for compute blur kernels and all effects fns" {
  let blur_wgsl = @TypeGpu.resolve_module([
    @Kit.blur_h_compute_fn(),
    @Kit.blur_v_compute_fn(),
  ])
  for
    needle in [
      "fn blur_h(", "fn blur_v(", "@workgroup_size(8, 8, 1)", "texture_storage_2d<rgba8unorm, write>",
      "var<storage, read> weights: array<f32>", "var<uniform> blur_params: vec4f",
      "textureDimensions(out_tex)", "textureLoad(src_tex,", "textureStore(out_tex,",
    ] {
    assert_true(blur_wgsl.contains(needle))
  }

  let fx_wgsl = @TypeGpu.resolve_module([
    @Kit.sdf_space_uv_fn(),
    @Kit.glass_composite_fn(),
    @Kit.bevel_lighting_fn(),
    @Kit.emboss_fn(),
    @Kit.neon_glow_fn(),
    @Kit.thin_film_fn(),
    @Kit.chromatic_aberration_offset_fn(),
    @Kit.dither_bayer4_fn(),
    @Kit.dither_bayer8_fn(),
    @Kit.vignette_factor_fn(),
    @Kit.crt_scanline_fn(),
    @Kit.film_grain_fn(),
  ])
  for
    name in [
      "fn sdf_space_uv(", "fn glass_composite(", "fn bevel_lighting(", "fn emboss(",
      "fn neon_glow(", "fn thin_film(", "fn chromatic_aberration_offset(", "fn dither_bayer4(",
      "fn dither_bayer8(", "fn vignette_factor(", "fn crt_scanline(", "fn film_grain(",
    ] {
    assert_true(fx_wgsl.contains(name))
  }
}

///|
test "kit blur: fixed and truncated Gaussian weight normalization" {
  let fixed0 = @Kit.build_fixed_weights(0)
  assert_eq(fixed0.length(), 3)
  assert_true(kft_approx(kft_sum(fixed0), 1.0))
  assert_true(kft_approx(fixed0[0], fixed0[2]))

  let fixed8 = @Kit.build_fixed_weights(8)
  assert_eq(fixed8.length(), 17)
  assert_true(kft_approx(kft_sum(fixed8), 1.0))
  assert_true(fixed8[8] > fixed8[7] && fixed8[7] > fixed8[0])
  for i in 0..<8 {
    assert_true(kft_approx(fixed8[i], fixed8[16 - i]))
  }

  // Radius <= 0.5 collapses to unit center impulse
  for r in [0.0, 0.25, 0.5] {
    let w = @Kit.build_truncated_weights(r, half_kernel=6)
    assert_eq(w.length(), 13)
    assert_true(kft_approx(kft_sum(w), 1.0))
    assert_true(kft_approx(w[6], 1.0))
    assert_true(kft_approx(w[5], 0.0))
    assert_eq(@Kit.blur_active_half(r, half_kernel=6), 0)
  }

  // Larger radii truncate cleanly and renormalize to 1.0
  for r in [1.0, 2.5, 6.0, 24.0] {
    let w = @Kit.build_truncated_weights(r, half_kernel=12)
    assert_eq(w.length(), 25)
    assert_true(kft_approx(kft_sum(w), 1.0))
    for i in 0..<12 {
      assert_true(kft_approx(w[i], w[24 - i]))
    }
  }
}

///|
test "kit blur: CPU simulate blur_h and blur_v on 5x5 impulse + SeparableBlurRunner FakeExecutor" {
  let w = 5
  let h = 5
  let hk = 4
  let src_data = Array::make(w * h * 4, 0.0)
  // Impulse at center (2, 2)
  let c_idx = (2 * w + 2) * 4
  src_data[c_idx] = 1.0
  src_data[c_idx + 1] = 0.5
  src_data[c_idx + 2] = 0.25
  src_data[c_idx + 3] = 1.0

  // radius = 1.2 -> active_half = 2, fitting completely inside 5x5 around (2, 2)
  let weights = @Kit.build_truncated_weights(1.2, half_kernel=hk)
  let ah = @Kit.blur_active_half(1.2, half_kernel=hk)
  assert_eq(ah, 2)
  let inter_data = Array::make(w * h * 4, 0.0)
  let out_data = Array::make(w * h * 4, 0.0)
  let src_tex = @TypeGpu.SimValue::TextureData(w, h, src_data)
  let inter_tex = @TypeGpu.SimValue::TextureData(w, h, inter_data)
  let out_tex = @TypeGpu.SimValue::TextureData(w, h, out_data)
  let params_val = @TypeGpu.SimValue::VecF([
    ah.to_double(),
    w.to_double(),
    h.to_double(),
    1.0,
  ])
  let weights_val = @TypeGpu.SimValue::VecF(weights)

  let h_fn = @Kit.blur_h_compute_fn()
  let h_ext : Map[String, @TypeGpu.SimValue] = {
    "src_tex": src_tex,
    "out_tex": inter_tex,
    "weights": weights_val,
    "blur_params": params_val,
  }
  for y in 0..<h {
    for x in 0..<w {
      ignore(
        @TypeGpu.simulate(
          h_fn,
          [
            @TypeGpu.SimValue::VecU([
              x.reinterpret_as_uint(),
              y.reinterpret_as_uint(),
              0U,
            ]),
          ],
          externals=h_ext,
        ),
      )
    }
  }

  // Horizontal pass: center preserves peak, horizontal neighbors receive symmetric spread, vertical neighbors stay 0
  let h_center = inter_data[(2 * w + 2) * 4]
  let h_left = inter_data[(2 * w + 1) * 4]
  let h_right = inter_data[(2 * w + 3) * 4]
  let h_up = inter_data[(1 * w + 2) * 4]
  assert_true(h_center > h_left && h_left > 0.0)
  assert_true(kft_approx(h_left, h_right))
  assert_true(kft_approx(h_up, 0.0))

  let v_fn = @Kit.blur_v_compute_fn()
  let v_ext : Map[String, @TypeGpu.SimValue] = {
    "src_tex": inter_tex,
    "out_tex": out_tex,
    "weights": weights_val,
    "blur_params": params_val,
  }
  for y in 0..<h {
    for x in 0..<w {
      ignore(
        @TypeGpu.simulate(
          v_fn,
          [
            @TypeGpu.SimValue::VecU([
              x.reinterpret_as_uint(),
              y.reinterpret_as_uint(),
              0U,
            ]),
          ],
          externals=v_ext,
        ),
      )
    }
  }

  // 2D separable result: center is global peak, cardinal neighbors match, corners > 0, total energy preserved
  let v_center = out_data[(2 * w + 2) * 4]
  let v_left = out_data[(2 * w + 1) * 4]
  let v_right = out_data[(2 * w + 3) * 4]
  let v_up = out_data[(1 * w + 2) * 4]
  let v_down = out_data[(3 * w + 2) * 4]
  let v_corner = out_data[(1 * w + 1) * 4]
  assert_true(v_center > v_left && v_left > v_corner && v_corner > 0.0)
  assert_true(kft_approx(v_left, v_right))
  assert_true(kft_approx(v_left, v_up))
  assert_true(kft_approx(v_up, v_down))
  let mut r_energy = 0.0
  let mut a_energy = 0.0
  for i in 0..<(w * h) {
    r_energy += out_data[i * 4]
    a_energy += out_data[i * 4 + 3]
  }
  assert_true(kft_approx(r_energy, 1.0))
  assert_true(kft_approx(a_energy, 1.0))

  // Radius <= 0.5 passthrough keeps impulse unblurred
  let pass_out = Array::make(w * h * 4, 0.0)
  let pass_ext : Map[String, @TypeGpu.SimValue] = {
    "src_tex": src_tex,
    "out_tex": @TypeGpu.SimValue::TextureData(w, h, pass_out),
    "weights": @TypeGpu.SimValue::VecF(
      @Kit.build_truncated_weights(0.2, half_kernel=hk),
    ),
    "blur_params": @TypeGpu.SimValue::VecF([
      0.0,
      w.to_double(),
      h.to_double(),
      1.0,
    ]),
  }
  for y in 0..<h {
    for x in 0..<w {
      ignore(
        @TypeGpu.simulate(
          h_fn,
          [
            @TypeGpu.SimValue::VecU([
              x.reinterpret_as_uint(),
              y.reinterpret_as_uint(),
              0U,
            ]),
          ],
          externals=pass_ext,
        ),
      )
    }
  }
  assert_true(kft_approx(pass_out[c_idx], 1.0))
  assert_true(kft_approx(pass_out[(2 * w + 1) * 4], 0.0))

  // FakeExecutor pipeline + cached H/V-pass bind group reuse + dispose check
  let fake = @gpu.FakeExecutor::new()
  let device = @gpu.GpuDevice::new(fake)
  let root = @TypeGpu.Root::new(device)
  let gpu_src = root.typed_texture(16, 16, @gpu.TextureFormat::RGBA8Unorm)
  let gpu_src2 = root.typed_texture(16, 16, @gpu.TextureFormat::RGBA8Unorm)
  let runner = @Kit.SeparableBlurRunner::new(
    root,
    16,
    16,
    half_kernel=8,
    label="blur16",
  )
  let bg_after_new = fake.bind_groups.length()
  let out1 = runner.run(root, gpu_src, radius=3.0)
  let bg_after_run1 = fake.bind_groups.length()
  let out2 = runner.run(root, gpu_src, radius=6.0)
  let bg_after_run2 = fake.bind_groups.length()
  let out3 = runner.run(root, gpu_src2, radius=4.0)
  let bg_after_run3 = fake.bind_groups.length()
  assert_eq(out1.width, 16)
  assert_eq(out2.height, 16)
  assert_eq(out3.width, 16)
  assert_eq(fake.compute_pipelines.length(), 2)
  assert_eq(bg_after_new, 1)
  assert_eq(bg_after_run1, bg_after_new + 1)
  // Re-running with the same source texture reuses the cached H-pass bind group.
  assert_eq(bg_after_run2, bg_after_run1)
  // Switching source textures disposes the old transient sub-root and keeps live count steady.
  assert_eq(bg_after_run3, bg_after_run2)
  runner.dispose()
  runner.dispose()
  root.dispose()
}

///|
test "kit fx simulate: sdf_space_uv, glass_composite, bevel_lighting, emboss, neon_glow, thin_film" {
  // sdf_space_uv: center -> (0.5, 0.5), aspect scaling on X
  let uv_c = kft_vec(
    @TypeGpu.simulate(@Kit.sdf_space_uv_fn(), [
      @TypeGpu.SimValue::VecF([0.5, 0.5]),
      @TypeGpu.SimValue::Scalar(1.0),
      @TypeGpu.SimValue::Scalar(0.0),
      @TypeGpu.SimValue::VecF([0.5, 0.5]),
      @TypeGpu.SimValue::Scalar(1.0),
    ]),
  )
  assert_true(kft_approx(uv_c[0], 0.5) && kft_approx(uv_c[1], 0.5))

  let uv_rot = kft_vec(
    @TypeGpu.simulate(@Kit.sdf_space_uv_fn(), [
      @TypeGpu.SimValue::VecF([0.5, 0.5]),
      @TypeGpu.SimValue::Scalar(1.0),
      @TypeGpu.SimValue::Scalar(90.0),
      @TypeGpu.SimValue::VecF([0.75, 0.5]),
      @TypeGpu.SimValue::Scalar(2.0),
    ]),
  )
  // dx_ac = 0.25 * 2 = 0.5, rot=90 -> rdx = 0, rdy = -0.5 -> (0.5, 0.0)
  assert_true(kft_approx(uv_rot[0], 0.5) && kft_approx(uv_rot[1], 0.0))

  // glass_composite: outside SDF passes through base_color; inside applies tint/lighting
  let glass_out = kft_vec(
    @TypeGpu.simulate(@Kit.glass_composite_fn(), [
      @TypeGpu.SimValue::VecF([0.2, 0.4, 0.6, 1.0]), // base_color
      @TypeGpu.SimValue::VecF([0.9, 0.9, 0.9, 1.0]), // blurred
      @TypeGpu.SimValue::Scalar(0.2), // sdf_raw > 0 (outside)
      @TypeGpu.SimValue::Scalar(1.0), // scale
      @TypeGpu.SimValue::Scalar(1.0), // grad_x
      @TypeGpu.SimValue::Scalar(0.0), // grad_y
      @TypeGpu.SimValue::VecF([512.0, 512.0]), // viewport_size
      @TypeGpu.SimValue::Scalar(0.5), // edge_softness
      @TypeGpu.SimValue::Scalar(45.0), // light_angle
      @TypeGpu.SimValue::Scalar(0.5), // highlight
      @TypeGpu.SimValue::VecF([1.0, 1.0, 1.0]), // highlight_color
      @TypeGpu.SimValue::Scalar(0.5), // highlight_softness
      @TypeGpu.SimValue::Scalar(0.5), // fresnel
      @TypeGpu.SimValue::VecF([1.0, 1.0, 1.0]), // fresnel_color
      @TypeGpu.SimValue::Scalar(0.5), // fresnel_softness
      @TypeGpu.SimValue::Scalar(0.3), // thickness
      @TypeGpu.SimValue::VecF([1.0, 0.0, 0.0]), // tint_color
      @TypeGpu.SimValue::Scalar(0.5), // tint_intensity
      @TypeGpu.SimValue::Scalar(0.0), // tint_preserve_luminosity
      @TypeGpu.SimValue::Scalar(0.0), // cutout
      @TypeGpu.SimValue::Scalar(0.0), // volumetric
    ]),
  )
  assert_true(kft_approx(glass_out[0], 0.2) && kft_approx(glass_out[3], 1.0))

  let glass_in = kft_vec(
    @TypeGpu.simulate(@Kit.glass_composite_fn(), [
      @TypeGpu.SimValue::VecF([0.2, 0.4, 0.6, 1.0]),
      @TypeGpu.SimValue::VecF([0.8, 0.8, 0.8, 1.0]),
      @TypeGpu.SimValue::Scalar(-0.2), // sdf_raw < 0 (inside)
      @TypeGpu.SimValue::Scalar(1.0),
      @TypeGpu.SimValue::Scalar(0.0),
      @TypeGpu.SimValue::Scalar(0.0),
      @TypeGpu.SimValue::VecF([512.0, 512.0]),
      @TypeGpu.SimValue::Scalar(0.5),
      @TypeGpu.SimValue::Scalar(45.0),
      @TypeGpu.SimValue::Scalar(0.0),
      @TypeGpu.SimValue::VecF([1.0, 1.0, 1.0]),
      @TypeGpu.SimValue::Scalar(0.5),
      @TypeGpu.SimValue::Scalar(0.0),
      @TypeGpu.SimValue::VecF([1.0, 1.0, 1.0]),
      @TypeGpu.SimValue::Scalar(0.5),
      @TypeGpu.SimValue::Scalar(0.3),
      @TypeGpu.SimValue::VecF([1.0, 0.0, 0.0]),
      @TypeGpu.SimValue::Scalar(0.5),
      @TypeGpu.SimValue::Scalar(0.0),
      @TypeGpu.SimValue::Scalar(1.0),
      @TypeGpu.SimValue::Scalar(0.0),
    ]),
  )
  assert_true(glass_in[0] > glass_in[1] && kft_approx(glass_in[3], 1.0))

  // bevel_lighting: lit rim has higher diffuse than opposite rim; interior face has sin_tilt == 0
  let bevel_lit = kft_vec(
    @TypeGpu.simulate(@Kit.bevel_lighting_fn(), [
      @TypeGpu.SimValue::Scalar(-0.02),
      @TypeGpu.SimValue::VecF([1.0, 0.0]),
      @TypeGpu.SimValue::Scalar(0.1),
      @TypeGpu.SimValue::Scalar(0.0),
      @TypeGpu.SimValue::Scalar(0.0),
      @TypeGpu.SimValue::Scalar(16.0),
    ]),
  )
  let bevel_dark = kft_vec(
    @TypeGpu.simulate(@Kit.bevel_lighting_fn(), [
      @TypeGpu.SimValue::Scalar(-0.02),
      @TypeGpu.SimValue::VecF([-1.0, 0.0]),
      @TypeGpu.SimValue::Scalar(0.1),
      @TypeGpu.SimValue::Scalar(0.0),
      @TypeGpu.SimValue::Scalar(0.0),
      @TypeGpu.SimValue::Scalar(16.0),
    ]),
  )
  let bevel_face = kft_vec(
    @TypeGpu.simulate(@Kit.bevel_lighting_fn(), [
      @TypeGpu.SimValue::Scalar(-0.2),
      @TypeGpu.SimValue::VecF([1.0, 0.0]),
      @TypeGpu.SimValue::Scalar(0.1),
      @TypeGpu.SimValue::Scalar(0.0),
      @TypeGpu.SimValue::Scalar(0.0),
      @TypeGpu.SimValue::Scalar(16.0),
    ]),
  )
  assert_true(bevel_lit[0] > bevel_dark[0])
  assert_true(bevel_lit[2] > 0.7 && kft_approx(bevel_face[2], 0.0))
  assert_true(kft_approx(bevel_face[3], 1.0))

  // emboss: flat field outside passes child_color; sloped boundary boosts lit side and darkens shadow side
  let emb_flat = kft_vec(
    @TypeGpu.simulate(@Kit.emboss_fn(), [
      @TypeGpu.SimValue::VecF([0.4, 0.5, 0.6, 1.0]),
      @TypeGpu.SimValue::Scalar(0.2),
      @TypeGpu.SimValue::Scalar(0.2),
      @TypeGpu.SimValue::Scalar(0.2),
      @TypeGpu.SimValue::Scalar(0.2),
      @TypeGpu.SimValue::Scalar(0.2),
      @TypeGpu.SimValue::Scalar(0.2),
      @TypeGpu.SimValue::Scalar(0.2),
      @TypeGpu.SimValue::Scalar(1.0),
      @TypeGpu.SimValue::Scalar(0.0),
      @TypeGpu.SimValue::Scalar(1.0),
      @TypeGpu.SimValue::Scalar(1.0),
      @TypeGpu.SimValue::Scalar(0.0),
    ]),
  )
  assert_true(
    kft_approx(emb_flat[0], 0.4) &&
    kft_approx(emb_flat[1], 0.5) &&
    kft_approx(emb_flat[3], 1.0),
  )

  let emb_lit = kft_vec(
    @TypeGpu.simulate(@Kit.emboss_fn(), [
      @TypeGpu.SimValue::VecF([0.4, 0.4, 0.4, 1.0]),
      @TypeGpu.SimValue::Scalar(0.0),
      @TypeGpu.SimValue::Scalar(0.003), // height drops left->right so surface normal points +x
      @TypeGpu.SimValue::Scalar(-0.003),
      @TypeGpu.SimValue::Scalar(0.0),
      @TypeGpu.SimValue::Scalar(0.0),
      @TypeGpu.SimValue::Scalar(0.0),
      @TypeGpu.SimValue::Scalar(0.0),
      @TypeGpu.SimValue::Scalar(1.0),
      @TypeGpu.SimValue::Scalar(0.0), // light along +x hits +x normal
      @TypeGpu.SimValue::Scalar(1.5),
      @TypeGpu.SimValue::Scalar(0.5),
      @TypeGpu.SimValue::Scalar(0.0),
    ]),
  )
  let emb_shadow = kft_vec(
    @TypeGpu.simulate(@Kit.emboss_fn(), [
      @TypeGpu.SimValue::VecF([0.4, 0.4, 0.4, 1.0]),
      @TypeGpu.SimValue::Scalar(0.0),
      @TypeGpu.SimValue::Scalar(0.003),
      @TypeGpu.SimValue::Scalar(-0.003),
      @TypeGpu.SimValue::Scalar(0.0),
      @TypeGpu.SimValue::Scalar(0.0),
      @TypeGpu.SimValue::Scalar(0.0),
      @TypeGpu.SimValue::Scalar(0.0),
      @TypeGpu.SimValue::Scalar(1.0),
      @TypeGpu.SimValue::Scalar(180.0), // light along -x casts shadow on +x normal
      @TypeGpu.SimValue::Scalar(1.5),
      @TypeGpu.SimValue::Scalar(0.5),
      @TypeGpu.SimValue::Scalar(0.0),
    ]),
  )
  assert_true(emb_lit[0] > 0.4 && emb_shadow[0] < 0.4)

  // neon_glow: 0 inside, positive near outside, decays with distance
  let g_in = kft_scalar(
    @TypeGpu.simulate(@Kit.neon_glow_fn(), [
      @TypeGpu.SimValue::Scalar(-0.05),
      @TypeGpu.SimValue::Scalar(0.1),
      @TypeGpu.SimValue::Scalar(1.0),
    ]),
  )
  let g_near = kft_scalar(
    @TypeGpu.simulate(@Kit.neon_glow_fn(), [
      @TypeGpu.SimValue::Scalar(0.01),
      @TypeGpu.SimValue::Scalar(0.1),
      @TypeGpu.SimValue::Scalar(1.0),
    ]),
  )
  let g_far = kft_scalar(
    @TypeGpu.simulate(@Kit.neon_glow_fn(), [
      @TypeGpu.SimValue::Scalar(0.2),
      @TypeGpu.SimValue::Scalar(0.1),
      @TypeGpu.SimValue::Scalar(1.0),
    ]),
  )
  assert_true(kft_approx(g_in, 0.0))
  assert_true(g_near > g_far && g_far > 0.0)

  // thin_film: 0 outside, bright iridescent rim inside edge
  let tf_out = kft_vec(
    @TypeGpu.simulate(@Kit.thin_film_fn(), [
      @TypeGpu.SimValue::Scalar(0.1),
      @TypeGpu.SimValue::Scalar(1.0),
      @TypeGpu.SimValue::Scalar(1.0),
      @TypeGpu.SimValue::Scalar(0.0),
      @TypeGpu.SimValue::Scalar(0.5),
      @TypeGpu.SimValue::Scalar(0.5),
      @TypeGpu.SimValue::Scalar(0.5),
      @TypeGpu.SimValue::Scalar(1.0),
      @TypeGpu.SimValue::Scalar(0.0),
      @TypeGpu.SimValue::Scalar(0.0),
      @TypeGpu.SimValue::Scalar(0.0),
      @TypeGpu.SimValue::Scalar(1.0),
      @TypeGpu.SimValue::Scalar(1.0),
      @TypeGpu.SimValue::Scalar(0.0),
    ]),
  )
  let tf_rim = kft_vec(
    @TypeGpu.simulate(@Kit.thin_film_fn(), [
      @TypeGpu.SimValue::Scalar(-0.01),
      @TypeGpu.SimValue::Scalar(1.0),
      @TypeGpu.SimValue::Scalar(1.0),
      @TypeGpu.SimValue::Scalar(0.0),
      @TypeGpu.SimValue::Scalar(0.02),
      @TypeGpu.SimValue::Scalar(0.5),
      @TypeGpu.SimValue::Scalar(0.5),
      @TypeGpu.SimValue::Scalar(1.0),
      @TypeGpu.SimValue::Scalar(0.0),
      @TypeGpu.SimValue::Scalar(0.0),
      @TypeGpu.SimValue::Scalar(0.0),
      @TypeGpu.SimValue::Scalar(1.0),
      @TypeGpu.SimValue::Scalar(1.0),
      @TypeGpu.SimValue::Scalar(0.0),
    ]),
  )
  assert_true(kft_approx(tf_out[3], 0.0))
  assert_true(tf_rim[3] > 0.5 && tf_rim[0] + tf_rim[1] + tf_rim[2] > 0.1)
}

///|
test "kit fx simulate: chromatic aberration, Bayer 4x4/8x8, vignette, CRT scanline, film grain" {
  // chromatic_aberration_offset
  let ca_r = kft_vec(
    @TypeGpu.simulate(@Kit.chromatic_aberration_offset_fn(), [
      @TypeGpu.SimValue::VecF([0.5, 0.5]),
      @TypeGpu.SimValue::Scalar(0.0),
      @TypeGpu.SimValue::Scalar(1.0),
      @TypeGpu.SimValue::Scalar(2.0),
      @TypeGpu.SimValue::Scalar(1.0),
    ]),
  )
  assert_true(kft_approx(ca_r[0], 0.55) && kft_approx(ca_r[1], 0.5))

  // dither_bayer4: all 16 thresholds in 0..3 x 0..3 are distinct multiples of 1/16
  let b4_fn = @Kit.dither_bayer4_fn()
  let seen4 = Array::make(16, false)
  for y in 0..<4 {
    for x in 0..<4 {
      let val = kft_scalar(
        @TypeGpu.simulate(b4_fn, [
          @TypeGpu.SimValue::VecF([x.to_double(), y.to_double()]),
        ]),
      )
      let idx = (val * 16.0 + 0.5).to_int()
      assert_true(idx >= 0 && idx < 16)
      assert_true(!seen4[idx])
      seen4[idx] = true
    }
  }
  assert_true(seen4.all(fn(b : Bool) -> Bool { b }))

  // dither_bayer8: all 64 thresholds in 0..7 x 0..7 are distinct multiples of 1/64
  let b8_fn = @Kit.dither_bayer8_fn()
  let seen8 = Array::make(64, false)
  for y in 0..<8 {
    for x in 0..<8 {
      let val = kft_scalar(
        @TypeGpu.simulate(b8_fn, [
          @TypeGpu.SimValue::VecF([x.to_double(), y.to_double()]),
        ]),
      )
      let idx = (val * 64.0 + 0.5).to_int()
      assert_true(idx >= 0 && idx < 64)
      assert_true(!seen8[idx])
      seen8[idx] = true
    }
  }
  assert_true(seen8.all(fn(b : Bool) -> Bool { b }))

  // vignette_factor: center is 1.0, corner < 1.0, intensity=0 -> 1.0
  let vig_fn = @Kit.vignette_factor_fn()
  let vig_center = kft_scalar(
    @TypeGpu.simulate(vig_fn, [
      @TypeGpu.SimValue::VecF([0.5, 0.5]),
      @TypeGpu.SimValue::Scalar(1.5),
      @TypeGpu.SimValue::Scalar(0.5),
      @TypeGpu.SimValue::Scalar(1.0),
    ]),
  )
  let vig_corner = kft_scalar(
    @TypeGpu.simulate(vig_fn, [
      @TypeGpu.SimValue::VecF([0.0, 0.0]),
      @TypeGpu.SimValue::Scalar(1.5),
      @TypeGpu.SimValue::Scalar(0.5),
      @TypeGpu.SimValue::Scalar(1.0),
    ]),
  )
  assert_true(kft_approx(vig_center, 1.0))
  assert_true(vig_corner < 0.8 && vig_corner >= 0.0)

  // crt_scanline: wave spans [1 - intensity, 1]
  let crt_fn = @Kit.crt_scanline_fn()
  let crt_peak = kft_scalar(
    @TypeGpu.simulate(crt_fn, [
      @TypeGpu.SimValue::Scalar(0.75), // sin(0.75 * 1 * 2pi) = -1 -> factor 1.0
      @TypeGpu.SimValue::Scalar(1.0),
      @TypeGpu.SimValue::Scalar(0.4),
    ]),
  )
  let crt_trough = kft_scalar(
    @TypeGpu.simulate(crt_fn, [
      @TypeGpu.SimValue::Scalar(0.25), // sin(0.25 * 1 * 2pi) = +1 -> factor 0.6
      @TypeGpu.SimValue::Scalar(1.0),
      @TypeGpu.SimValue::Scalar(0.4),
    ]),
  )
  assert_true(kft_approx(crt_peak, 1.0))
  assert_true(kft_approx(crt_trough, 0.6))

  // film_grain: strength 0 preserves color; strength > 0 affects shadows more than highlights and preserves alpha
  let fg_fn = @Kit.film_grain_fn()
  let fg_zero = kft_vec(
    @TypeGpu.simulate(fg_fn, [
      @TypeGpu.SimValue::VecF([0.3, 0.4, 0.5, 0.75]),
      @TypeGpu.SimValue::VecF([0.25, 0.75]),
      @TypeGpu.SimValue::VecF([128.0, 128.0]),
      @TypeGpu.SimValue::Scalar(0.0),
      @TypeGpu.SimValue::Scalar(1.5),
      @TypeGpu.SimValue::Scalar(1.0),
    ]),
  )
  assert_true(
    kft_approx(fg_zero[0], 0.3) &&
    kft_approx(fg_zero[1], 0.4) &&
    kft_approx(fg_zero[2], 0.5) &&
    kft_approx(fg_zero[3], 0.75),
  )

  let fg_dark = kft_vec(
    @TypeGpu.simulate(fg_fn, [
      @TypeGpu.SimValue::VecF([0.1, 0.1, 0.1, 0.8]),
      @TypeGpu.SimValue::VecF([0.37, 0.61]),
      @TypeGpu.SimValue::VecF([256.0, 256.0]),
      @TypeGpu.SimValue::Scalar(2.0),
      @TypeGpu.SimValue::Scalar(2.0),
      @TypeGpu.SimValue::Scalar(0.5),
    ]),
  )
  let fg_bright = kft_vec(
    @TypeGpu.simulate(fg_fn, [
      @TypeGpu.SimValue::VecF([0.9, 0.9, 0.9, 0.8]),
      @TypeGpu.SimValue::VecF([0.37, 0.61]),
      @TypeGpu.SimValue::VecF([256.0, 256.0]),
      @TypeGpu.SimValue::Scalar(2.0),
      @TypeGpu.SimValue::Scalar(2.0),
      @TypeGpu.SimValue::Scalar(0.5),
    ]),
  )
  assert_true(kft_approx(fg_dark[3], 0.8) && kft_approx(fg_bright[3], 0.8))
  assert_true((fg_dark[0] - 0.1).abs() > (fg_bright[0] - 0.9).abs())
}
