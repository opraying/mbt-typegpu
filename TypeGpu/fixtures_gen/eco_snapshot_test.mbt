///|
/// Ecosystem ports (@typegpu/color, @typegpu/sdf, @typegpu/noise
/// cores in fixtures/eco_*.mbt): WGSL shape pins plus simulate
/// numeric spot checks against known values.

///|
fn eco_contains(haystack : String, needle : String) -> Unit {
  assert_eq(haystack.contains(needle), true) catch {
    err => abort(err.to_string())
  }
}

///|
test "eco color wgsl shapes" {
  eco_contains(
    @fixtures_gen.eco_color_srgb_to_linear_gpu_fn.to_wgsl(),
    "pow(((rgb.x + 0.055) / 1.055), 2.4)",
  )
  eco_contains(
    @fixtures_gen.eco_color_linear_rgb_to_oklab_gpu_fn.to_wgsl(),
    "0.4122214708 * rgb.x",
  )
  eco_contains(
    @fixtures_gen.eco_color_hsv_to_rgb_gpu_fn.to_wgsl(),
    "switch ((i32(i) % 6))",
  )
  eco_contains(
    @fixtures_gen.eco_color_rgb_to_ycbcr_gpu_fn.to_wgsl(),
    "return (rgb * m);",
  )
}

///|
test "eco sdf wgsl shapes" {
  eco_contains(
    @fixtures_gen.eco_sdf_sd_pie_gpu_fn.to_wgsl(),
    "max(l, (m * sign(",
  )
  eco_contains(
    @fixtures_gen.eco_sdf_sd_box3d_gpu_fn.to_wgsl(),
    "length(max(q, vec3f(0.0, 0.0, 0.0)))",
  )
  eco_contains(
    @fixtures_gen.eco_sdf_sd_capsule_gpu_fn.to_wgsl(),
    "length((pa - (ba * vec3f(h, h, h)))) - radius",
  )
  eco_contains(
    @fixtures_gen.eco_sdf_sd_arc_gpu_fn.to_wgsl(),
    "if (((sc.y * pos.x) > (sc.x * pos.y)))",
  )
}

///|
test "eco noise wgsl: exact u32 hash constants (no float rounding)" {
  let wgsl = @fixtures_gen.eco_noise_hash_gpu_fn.to_wgsl()
  eco_contains(wgsl, "u32(3982152891)")
  eco_contains(wgsl, "u32(2890668881)")
  eco_contains(wgsl, "u32(830770091)")
  assert_eq(wgsl.contains(".0)"), false)
}

///|
test "eco simulate numeric spot checks" {
  let near = fn(actual : Double, expected : Double) -> Bool {
    (actual - expected).abs() < 0.001
  }
  // sd_sphere at center = -radius; sd_disk likewise.
  assert_eq(
    @TypeGpu.simulate(@fixtures_gen.eco_sdf_sd_sphere_gpu_fn, [
      @TypeGpu.SimValue::VecF([0.0, 0.0, 0.0]),
      @TypeGpu.SimValue::Scalar(2.0),
    ]),
    @TypeGpu.SimValue::Scalar(-2.0),
  )
  assert_eq(
    @TypeGpu.simulate(@fixtures_gen.eco_sdf_sd_disk_gpu_fn, [
      @TypeGpu.SimValue::VecF([3.0, 4.0]),
      @TypeGpu.SimValue::Scalar(1.0),
    ]),
    @TypeGpu.SimValue::Scalar(4.0),
  )
  // srgb_to_linear(0.5) ~= 0.2140411 per-channel.
  match
    @TypeGpu.simulate(@fixtures_gen.eco_color_srgb_to_linear_gpu_fn, [
      @TypeGpu.SimValue::VecF([0.5, 0.5, 0.5]),
    ]) {
    @TypeGpu.SimValue::VecF(c) => assert_true(near(c[0], 0.2140411))
    _ => abort("expected VecF result")
  }
  // Oklab of linear white is L=1, a=b~=0. (Module simulation:
  // linear_rgb_to_oklab calls the sibling cbrt helper.)
  match
    @TypeGpu.simulate_module(
      [
        @fixtures_gen.eco_color_cbrt_gpu_fn, @fixtures_gen.eco_color_linear_rgb_to_oklab_gpu_fn,
      ],
      "linear_rgb_to_oklab",
      [@TypeGpu.SimValue::VecF([1.0, 1.0, 1.0])],
    ) {
    @TypeGpu.SimValue::VecF(c) => {
      assert_true(near(c[0], 1.0))
      assert_true(near(c[1], 0.0))
      assert_true(near(c[2], 0.0))
    }
    _ => abort("expected VecF result")
  }
  // LCG32 first step from seed 1: 1*1664525 + 1013904223.
  assert_eq(
    @TypeGpu.simulate(@fixtures_gen.eco_noise_lcg32_next_gpu_fn, [
      @TypeGpu.SimValue::UInt(1U),
    ]),
    @TypeGpu.SimValue::UInt(1015568748U),
  )
  // Murmur finalizer fixes 0.
  assert_eq(
    @TypeGpu.simulate(@fixtures_gen.eco_noise_hash_gpu_fn, [
      @TypeGpu.SimValue::UInt(0U),
    ]),
    @TypeGpu.SimValue::UInt(0U),
  )
  // BPETER next-seed components stay in [0, 1) (fract output).
  match
    @TypeGpu.simulate(@fixtures_gen.eco_noise_bpeter_next_gpu_fn, [
      @TypeGpu.SimValue::VecF([0.25, -0.5]),
    ]) {
    @TypeGpu.SimValue::VecF(c) => {
      assert_true(c[0] >= 0.0 && c[0] < 1.0)
      assert_true(c[1] >= 0.0 && c[1] < 1.0)
    }
    _ => abort("expected VecF result")
  }
}
