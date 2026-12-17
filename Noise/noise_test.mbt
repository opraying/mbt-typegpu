///|
/// Unit tests for `opraying/typegpu/Noise` (WGSL lowering, CPU simulate PRNGs,
/// random distributions, Perlin 2D/3D, permutation table, and StaticPerlinCache).

///|
fn as_f(v : @TypeGpu.SimValue) -> Double {
  match v {
    @TypeGpu.SimValue::Scalar(x) => x
    _ => abort("expected Scalar")
  }
}

///|
fn as_vec(v : @TypeGpu.SimValue) -> Array[Double] {
  match v {
    @TypeGpu.SimValue::VecF(xs) => xs
    _ => abort("expected VecF")
  }
}

///|
test "noise: all_fns lower to valid WGSL with private xoro_seed and Perlin fns" {
  let wgsl = @TypeGpu.resolve_module(@Noise.all_fns()[:])
  assert_true(wgsl.contains("var<private> xoro_seed: vec2u;"))
  for
    name in [
      "fn rotl(", "fn u32_to_01(", "fn hash(", "fn bpeter_next(", "fn lcg32_next(",
      "fn xoroshiro64ss_next(", "fn rand_normal(", "fn rand_cauchy(", "fn rand_on_unit_sphere(",
      "fn perlin_2d_sample(", "fn perlin_2d_sample_with_gradient(", "fn perlin_3d_sample(",
    ] {
    assert_true(wgsl.contains(name))
  }
}

///|
test "noise simulate: xoroshiro64ss, lcg32, bpeter, and rand distributions" {
  // LCG32 & BPETER determinism.
  let l0 = @TypeGpu.simulate(@Noise.lcg32_sample_fn(), [
    @TypeGpu.SimValue::UInt(42U),
  ])
  let l1 = @TypeGpu.simulate(@Noise.lcg32_sample_fn(), [
    @TypeGpu.SimValue::UInt(42U),
  ])
  assert_true(as_f(l0) >= 0.0 && as_f(l0) < 1.0)
  assert_eq(as_f(l0), as_f(l1))

  let bp_s = @TypeGpu.simulate(@Noise.bpeter_seed_fn(), [
    @TypeGpu.SimValue::Scalar(3.5),
  ])
  let bp_v = as_f(@TypeGpu.simulate(@Noise.bpeter_sample_fn(), [bp_s]))
  assert_true(bp_v >= 0.0 && bp_v < 1.0)

  // Multi-step stateful XOROSHIRO64STARSTAR driver: same seed -> identical stream.
  let driver = @TypeGpu.GpuFn::new(
    "xoro_driver",
    params=[{ name: "s", ty: @TypeGpu.WgslType::F32, }],
    ret=Some(@TypeGpu.WgslType::Vec4f),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::ExprStmt(
        @TypeGpu.Expr::Call("xoroshiro64ss_seed", [@TypeGpu.Expr::Var("s")]),
      ),
      @TypeGpu.Stmt::ExprStmt(
        @TypeGpu.Expr::Call("vec4f", [
          @TypeGpu.Expr::Call("xoroshiro64ss_sample", []),
          @TypeGpu.Expr::Call("xoroshiro64ss_sample", []),
          @TypeGpu.Expr::Call("rand_uniform_exclusive", []),
          @TypeGpu.Expr::Call("rand_bernoulli", [@TypeGpu.Expr::Num("0.5")]),
        ]),
      ),
    ]),
    deps=[
      @Noise.xoroshiro64ss_seed_fn(),
      @Noise.xoroshiro64ss_sample_fn(),
      @Noise.rand_uniform_exclusive_fn(),
      @Noise.rand_bernoulli_fn(),
    ],
  )
  let d1 = as_vec(@TypeGpu.simulate(driver, [@TypeGpu.SimValue::Scalar(7.25)]))
  let d2 = as_vec(@TypeGpu.simulate(driver, [@TypeGpu.SimValue::Scalar(7.25)]))
  assert_eq(d1.length(), 4)
  for i in 0..<4 {
    assert_eq(d1[i], d2[i])
  }
  assert_true(d1[0] >= 0.0 && d1[0] < 1.0)
  assert_true(d1[1] >= 0.0 && d1[1] < 1.0)
  assert_true(d1[0] != d1[1])
  assert_true(d1[2] > 0.0 && d1[2] < 1.0)
  assert_true(d1[3] == 0.0 || d1[3] == 1.0)

  // Unit circle / sphere / hemisphere geometric invariants.
  let c_on = as_vec(@TypeGpu.simulate(@Noise.rand_on_unit_circle_fn(), []))
  let c_len = (c_on[0] * c_on[0] + c_on[1] * c_on[1]).sqrt()
  assert_true((c_len - 1.0).abs() < 1.0e-5)

  let c_in = as_vec(@TypeGpu.simulate(@Noise.rand_in_unit_circle_fn(), []))
  assert_true(c_in[0] * c_in[0] + c_in[1] * c_in[1] <= 1.0 + 1.0e-5)

  let s_on = as_vec(@TypeGpu.simulate(@Noise.rand_on_unit_sphere_fn(), []))
  let s_len = (s_on[0] * s_on[0] + s_on[1] * s_on[1] + s_on[2] * s_on[2]).sqrt()
  assert_true((s_len - 1.0).abs() < 1.0e-5)

  let s_in = as_vec(@TypeGpu.simulate(@Noise.rand_in_unit_sphere_fn(), []))
  assert_true(
    s_in[0] * s_in[0] + s_in[1] * s_in[1] + s_in[2] * s_in[2] <= 1.0 + 1.0e-4,
  )

  let n = [0.0, 1.0, 0.0]
  let hemi = as_vec(
    @TypeGpu.simulate(@Noise.rand_on_unit_hemisphere_fn(), [
      @TypeGpu.SimValue::VecF(n),
    ]),
  )
  assert_true(hemi[1] >= -1.0e-5)

  let norm_v = as_f(
    @TypeGpu.simulate(@Noise.rand_normal_fn(), [
      @TypeGpu.SimValue::Scalar(10.0),
      @TypeGpu.SimValue::Scalar(2.0),
    ]),
  )
  let exp_v = as_f(
    @TypeGpu.simulate(@Noise.rand_exponential_fn(), [
      @TypeGpu.SimValue::Scalar(1.5),
    ]),
  )
  let cau_v = as_f(
    @TypeGpu.simulate(@Noise.rand_cauchy_fn(), [
      @TypeGpu.SimValue::Scalar(0.0),
      @TypeGpu.SimValue::Scalar(1.0),
    ]),
  )
  assert_true(!norm_v.is_nan() && exp_v > 0.0 && !cau_v.is_nan())
}

///|
test "noise perlin: 2D/3D lattice zeros, gradient parity, permutation table & StaticPerlinCache" {
  // Perlin 2D vanishes at integer lattice corners.
  let p2_zero = as_f(
    @TypeGpu.simulate(@Noise.perlin_2d_sample_fn(), [
      @TypeGpu.SimValue::VecF([3.0, 4.0]),
    ]),
  )
  assert_true(p2_zero.abs() < 1.0e-6)

  // Analytical gradient vs central finite difference at interior point (2.37, -1.61).
  let px = 2.37
  let py = -1.61
  let wg = as_vec(
    @TypeGpu.simulate(@Noise.perlin_2d_sample_with_gradient_fn(), [
      @TypeGpu.SimValue::VecF([px, py]),
    ]),
  )
  let sample_mid = as_f(
    @TypeGpu.simulate(@Noise.perlin_2d_sample_fn(), [
      @TypeGpu.SimValue::VecF([px, py]),
    ]),
  )
  assert_true((wg[0] - sample_mid).abs() < 1.0e-5)
  let eps = 1.0e-3
  let dx = (
      as_f(
        @TypeGpu.simulate(@Noise.perlin_2d_sample_fn(), [
          @TypeGpu.SimValue::VecF([px + eps, py]),
        ]),
      ) -
      as_f(
        @TypeGpu.simulate(@Noise.perlin_2d_sample_fn(), [
          @TypeGpu.SimValue::VecF([px - eps, py]),
        ]),
      )
    ) /
    (2.0 * eps)
  let dy = (
      as_f(
        @TypeGpu.simulate(@Noise.perlin_2d_sample_fn(), [
          @TypeGpu.SimValue::VecF([px, py + eps]),
        ]),
      ) -
      as_f(
        @TypeGpu.simulate(@Noise.perlin_2d_sample_fn(), [
          @TypeGpu.SimValue::VecF([px, py - eps]),
        ]),
      )
    ) /
    (2.0 * eps)
  assert_true((wg[1] - dx).abs() < 5.0e-3)
  assert_true((wg[2] - dy).abs() < 5.0e-3)

  // Perlin 3D vanishes at integer lattice corner and evaluates non-zero interior.
  let p3_zero = as_f(
    @TypeGpu.simulate(@Noise.perlin_3d_sample_fn(), [
      @TypeGpu.SimValue::VecF([1.0, 2.0, 3.0]),
    ]),
  )
  assert_true(p3_zero.abs() < 1.0e-6)
  let p3_mid = as_f(
    @TypeGpu.simulate(@Noise.perlin_3d_sample_fn(), [
      @TypeGpu.SimValue::VecF([1.35, 2.65, -0.45]),
    ]),
  )
  assert_true(p3_mid >= -1.0 && p3_mid <= 1.0)

  // Permutation table structure (512 entries, doubled [0..255] permutation).
  let table = @Noise.create_perlin_table(seed=99U)
  assert_eq(table.length(), 512)
  let seen = Array::make(256, false)
  for k in 0..<256 {
    assert_eq(table[k], table[k + 256])
    seen[table[k].reinterpret_as_int()] = true
  }
  for ok in seen {
    assert_true(ok)
  }

  // StaticPerlinCache allocation & slot specialization via FakeExecutor.
  let exec = @gpu.FakeExecutor::new()
  let device = @gpu.GpuDevice::new(exec)
  let root = @TypeGpu.Root::new(device)
  defer root.dispose()
  let cache = @Noise.StaticPerlinCache::new(root, 4, 4)
  defer cache.destroy()
  assert_eq(cache.width, 4)
  assert_eq(cache.height, 4)
  assert_eq(@TypeGpu.size_of(cache.buffer.layout, cache.buffer.space), 128)
  let cached_sample = cache.bind_fn(@Noise.perlin_2d_sample_fn())
  let cached_wgsl = @TypeGpu.resolve_module([cached_sample])
  assert_true(
    cached_wgsl.contains("var<storage, read> perlin_cache: array<vec2f>;"),
  )
  assert_true(cached_wgsl.contains("fn perlin_2d_cached_gradient("))
  assert_true(!cached_wgsl.contains("perlin_2d_gradient"))
  assert_true(!cached_wgsl.contains("xoro_seed"))

  // Outer shader specialization recursively strips dead perlin_2d_gradient + xoro_seed.
  let outer_shader = @TypeGpu.GpuFn::new(
    "outer_perlin",
    params=[{ name: "uv", ty: @TypeGpu.WgslType::Vec2f, }],
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Call("perlin_2d_sample", [@TypeGpu.Expr::Var("uv")]),
        ),
      ),
    ]),
    deps=[@Noise.perlin_2d_sample_fn()],
  )
  let bound_outer = cache.bind_fn(outer_shader)
  let outer_wgsl = @TypeGpu.resolve_module([bound_outer])
  assert_true(outer_wgsl.contains("fn perlin_2d_cached_gradient("))
  assert_true(!outer_wgsl.contains("fn perlin_2d_gradient("))
  assert_true(!outer_wgsl.contains("var<private> xoro_seed"))

  // Negative-coordinate Perlin 2D & additional RNG/distribution smoke checks.
  let neg_p = as_f(
    @TypeGpu.simulate(@Noise.perlin_2d_sample_fn(), [
      @TypeGpu.SimValue::VecF([-2.25, -3.75]),
    ]),
  )
  assert_true(neg_p >= -1.0 && neg_p <= 1.0)
  let on_cube = as_vec(@TypeGpu.simulate(@Noise.rand_on_unit_cube_fn(), []))
  assert_eq(on_cube.length(), 3)
  let in_hemi = as_vec(
    @TypeGpu.simulate(@Noise.rand_in_unit_hemisphere_fn(), [
      @TypeGpu.SimValue::VecF([0.0, 0.0, 1.0]),
    ]),
  )
  assert_true(in_hemi[2] >= 0.0)
}
