///|
/// Unit tests for `opraying/typegpu/Sdf` (WGSL lowering, CPU simulate parity,
/// smooth operators, and JFA compute kernels).

///|
fn sdf_approx(a : Double, b : Double, tol~ : Double = 1.0e-5) -> Bool {
  (a - b).abs() < tol
}

///|
fn assert_scalar_close(
  actual : @TypeGpu.SimValue,
  expected : Double,
  tol~ : Double = 1.0e-5,
) -> Unit raise Error {
  match actual {
    @TypeGpu.SimValue::Scalar(x) => assert_true(sdf_approx(x, expected, tol~))
    _ => abort("expected Scalar")
  }
}

///|
test "sdf: all 2D/3D primitives and operators lower to valid WGSL" {
  let wgsl = @TypeGpu.resolve_module(@Sdf.all_fns()[:])
  for
    name in [
      "fn sd_disk(", "fn sd_box2d(", "fn sd_hexagon2d(", "fn sd_bezier(", "fn sd_torus(",
      "fn sd_capped_torus(", "fn sd_box_frame3d(", "fn sd_triangle3d(", "fn sd_rhombus3d(",
      "fn op_smooth_union(", "fn op_smooth_difference(", "fn op_extrude_z(",
    ] {
    assert_true(wgsl.contains(name))
  }
  let init_wgsl = @TypeGpu.resolve_module([@Sdf.jfa_init_seeds_fn()])
  let step_wgsl = @TypeGpu.resolve_module([@Sdf.jfa_step_fn()])
  let dist_wgsl = @TypeGpu.resolve_module([@Sdf.jfa_distance_fn()])
  assert_true(init_wgsl.contains("fn jfa_init_seeds("))
  assert_true(step_wgsl.contains("fn jfa_step("))
  assert_true(dist_wgsl.contains("fn jfa_distance("))
}

///|
test "sdf simulate: 2D/3D primitives and smooth operators match analytic distances" {
  assert_scalar_close(
    @TypeGpu.simulate(@Sdf.sd_disk_fn(), [
      @TypeGpu.SimValue::VecF([3.0, 4.0]),
      @TypeGpu.SimValue::Scalar(2.0),
    ]),
    3.0,
  )
  assert_scalar_close(
    @TypeGpu.simulate(@Sdf.sd_box2d_fn(), [
      @TypeGpu.SimValue::VecF([0.5, 0.2]),
      @TypeGpu.SimValue::VecF([1.0, 1.0]),
    ]),
    -0.5,
  )
  assert_scalar_close(
    @TypeGpu.simulate(@Sdf.sd_hexagon2d_fn(), [
      @TypeGpu.SimValue::VecF([0.0, 1.0]),
      @TypeGpu.SimValue::Scalar(1.0),
    ]),
    0.0,
  )
  // Quadratic Bezier straight line (0,0)->(1,0)->(2,0) evaluated at (1, 3) -> distance 3.
  assert_scalar_close(
    @TypeGpu.simulate(@Sdf.sd_bezier_fn(), [
      @TypeGpu.SimValue::VecF([1.0, 3.0]),
      @TypeGpu.SimValue::VecF([0.0, 0.0]),
      @TypeGpu.SimValue::VecF([1.0, 0.0]),
      @TypeGpu.SimValue::VecF([2.0, 0.0]),
    ]),
    3.0,
    tol=1.0e-4,
  )
  assert_scalar_close(
    @TypeGpu.simulate(@Sdf.sd_torus_fn(), [
      @TypeGpu.SimValue::VecF([3.0, 0.0, 0.0]),
      @TypeGpu.SimValue::Scalar(2.0),
      @TypeGpu.SimValue::Scalar(0.5),
    ]),
    0.5,
  )
  assert_scalar_close(
    @TypeGpu.simulate(@Sdf.sd_triangle3d_fn(), [
      @TypeGpu.SimValue::VecF([0.2, 0.2, 2.0]),
      @TypeGpu.SimValue::VecF([0.0, 0.0, 0.0]),
      @TypeGpu.SimValue::VecF([1.0, 0.0, 0.0]),
      @TypeGpu.SimValue::VecF([0.0, 1.0, 0.0]),
    ]),
    2.0,
  )
  assert_scalar_close(
    @TypeGpu.simulate(@Sdf.sd_rhombus3d_fn(), [
      @TypeGpu.SimValue::VecF([0.0, 0.0, 0.0]),
      @TypeGpu.SimValue::Scalar(1.0),
      @TypeGpu.SimValue::Scalar(1.0),
      @TypeGpu.SimValue::Scalar(0.5),
      @TypeGpu.SimValue::Scalar(0.0),
    ]),
    -0.5,
  )
  assert_scalar_close(
    @TypeGpu.simulate(@Sdf.op_smooth_union_fn(), [
      @TypeGpu.SimValue::Scalar(0.0),
      @TypeGpu.SimValue::Scalar(0.0),
      @TypeGpu.SimValue::Scalar(1.0),
    ]),
    -0.25,
  )
  assert_scalar_close(
    @TypeGpu.simulate(@Sdf.op_extrude_z_fn(), [
      @TypeGpu.SimValue::VecF([0.0, 0.0, 2.5]),
      @TypeGpu.SimValue::Scalar(-0.5),
      @TypeGpu.SimValue::Scalar(1.0),
    ]),
    1.5,
  )
}

///|
test "sdf jfa: simulate kernels + JumpFloodRunner FakeExecutor pipeline setup" {
  // CPU simulate small 3x3 JFA: single interior seed at (1, 1)
  let mask_data = Array::make(3 * 3 * 4, 0.0)
  mask_data[(1 * 3 + 1) * 4] = 1.0
  let ping_elems : Array[@TypeGpu.SimValue] = Array::make(
    9,
    @TypeGpu.SimValue::VecI([-1, -1, -1, -1]),
  )
  let pong_elems : Array[@TypeGpu.SimValue] = Array::make(
    9,
    @TypeGpu.SimValue::VecI([-1, -1, -1, -1]),
  )
  let init_ext : Map[String, @TypeGpu.SimValue] = {
    "seed_mask": @TypeGpu.SimValue::TextureData(3, 3, mask_data),
    "seeds": @TypeGpu.SimValue::Elems(ping_elems),
  }
  let init_fn = @Sdf.jfa_init_seeds_fn()
  for y in 0..<3 {
    for x in 0..<3 {
      ignore(
        @TypeGpu.simulate(
          init_fn,
          [
            @TypeGpu.SimValue::VecU([
              x.reinterpret_as_uint(),
              y.reinterpret_as_uint(),
              0U,
            ]),
          ],
          externals=init_ext,
        ),
      )
    }
  }
  let step_fn = @Sdf.jfa_step_fn()
  let step_ext : Map[String, @TypeGpu.SimValue] = {
    "src_seeds": init_ext.get("seeds").unwrap(),
    "dst_seeds": @TypeGpu.SimValue::Elems(pong_elems),
    "jfa_params": @TypeGpu.SimValue::VecU([3U, 3U, 1U, 0U]),
  }
  for y in 0..<3 {
    for x in 0..<3 {
      ignore(
        @TypeGpu.simulate(
          step_fn,
          [
            @TypeGpu.SimValue::VecU([
              x.reinterpret_as_uint(),
              y.reinterpret_as_uint(),
              0U,
            ]),
          ],
          externals=step_ext,
        ),
      )
    }
  }
  let dist_fn = @Sdf.jfa_distance_fn()
  let out_tex = @TypeGpu.SimValue::TextureData(
    3,
    3,
    Array::make(3 * 3 * 4, 0.0),
  )
  let out_dist = @TypeGpu.SimValue::VecF(Array::make(9, 0.0))
  let dist_ext : Map[String, @TypeGpu.SimValue] = {
    "seeds": step_ext.get("dst_seeds").unwrap(),
    "out_sdf": out_tex,
    "out_dist": out_dist,
  }
  for y in 0..<3 {
    for x in 0..<3 {
      ignore(
        @TypeGpu.simulate(
          dist_fn,
          [
            @TypeGpu.SimValue::VecU([
              x.reinterpret_as_uint(),
              y.reinterpret_as_uint(),
              0U,
            ]),
          ],
          externals=dist_ext,
        ),
      )
    }
  }
  match dist_ext.get("out_dist") {
    Some(@TypeGpu.SimValue::VecF(ds)) => {
      // Corner (0, 0) distance to seed (1, 1) is sqrt(2)
      assert_true(sdf_approx(ds[0], 1.41421356, tol=1.0e-5))
      // Center seed (1, 1) distance to nearest exterior seed is -1
      assert_true(sdf_approx(ds[4], -1.0, tol=1.0e-5))
    }
    _ => abort("expected VecF out_dist")
  }

  // FakeExecutor pipeline execution + repeated run reuses cached bind groups
  let fake = @gpu.FakeExecutor::new()
  let device = @gpu.GpuDevice::new(fake)
  let root = @TypeGpu.Root::new(device)
  let mask_tex = root.typed_texture(4, 4, @gpu.TextureFormat::RGBA8Unorm)
  let runner = @Sdf.JumpFloodRunner::new(root, 4, 4, label="jfa4")
  let bg_after_new = fake.bind_groups.length()
  let _ = runner.run(root, mask_tex)
  let bg_after_run1 = fake.bind_groups.length()
  let _ = runner.run(root, mask_tex)
  let bg_after_run2 = fake.bind_groups.length()
  assert_eq(fake.compute_pipelines.length(), 3)
  assert_eq(bg_after_new, 4)
  assert_eq(bg_after_run1, bg_after_new + 1)
  assert_eq(bg_after_run2, bg_after_run1 + 1)
  root.dispose()
}

///|
test "sdf regression: empty/full JFA masks, curved sd_bezier, primitives, and operators" {
  // Curved Bezier exercising trigonometric h < 0 branch: (0,0)->(1,2)->(2,0) evaluated at (1,0)
  let d_curved = @TypeGpu.simulate(@Sdf.sd_bezier_fn(), [
    @TypeGpu.SimValue::VecF([1.0, 0.0]),
    @TypeGpu.SimValue::VecF([0.0, 0.0]),
    @TypeGpu.SimValue::VecF([1.0, 2.0]),
    @TypeGpu.SimValue::VecF([2.0, 0.0]),
  ])
  match d_curved {
    @TypeGpu.SimValue::Scalar(v) => assert_true(v > 0.5 && v < 1.1)
    _ => abort("expected Scalar")
  }

  // Additional 2D/3D primitives & operators simulate sanity
  assert_scalar_close(
    @TypeGpu.simulate(@Sdf.sd_sphere_fn(), [
      @TypeGpu.SimValue::VecF([0.0, 3.0, 4.0]),
      @TypeGpu.SimValue::Scalar(2.0),
    ]),
    3.0,
  )
  assert_scalar_close(
    @TypeGpu.simulate(@Sdf.sd_box3d_fn(), [
      @TypeGpu.SimValue::VecF([0.5, 0.2, 0.1]),
      @TypeGpu.SimValue::VecF([1.0, 1.0, 1.0]),
    ]),
    -0.5,
  )
  assert_scalar_close(
    @TypeGpu.simulate(@Sdf.sd_rounded_box2d_fn(), [
      @TypeGpu.SimValue::VecF([0.0, 0.0]),
      @TypeGpu.SimValue::VecF([2.0, 1.0]),
      @TypeGpu.SimValue::Scalar(0.25),
    ]),
    -1.0,
  )
  assert_scalar_close(
    @TypeGpu.simulate(@Sdf.op_union_fn(), [
      @TypeGpu.SimValue::Scalar(3.0),
      @TypeGpu.SimValue::Scalar(-1.0),
    ]),
    -1.0,
  )
  assert_scalar_close(
    @TypeGpu.simulate(@Sdf.op_smooth_difference_fn(), [
      @TypeGpu.SimValue::Scalar(-2.0),
      @TypeGpu.SimValue::Scalar(-0.5),
      @TypeGpu.SimValue::Scalar(0.5),
    ]),
    0.5,
    tol=0.6,
  )
  assert_scalar_close(
    @TypeGpu.simulate(@Sdf.op_extrude_x_fn(), [
      @TypeGpu.SimValue::VecF([3.0, 0.0, 0.0]),
      @TypeGpu.SimValue::Scalar(-1.0),
      @TypeGpu.SimValue::Scalar(2.0),
    ]),
    1.0,
  )

  // Empty seed mask (no interior seeds) -> jfa_distance yields positive FLT_MAX, never negative!
  let empty_ext : Map[String, @TypeGpu.SimValue] = {
    "seeds": @TypeGpu.SimValue::Elems([@TypeGpu.SimValue::VecI([-1, -1, 0, 0])]),
    "out_sdf": @TypeGpu.SimValue::TextureData(1, 1, [0.0, 0.0, 0.0, 0.0]),
    "out_dist": @TypeGpu.SimValue::VecF([0.0]),
  }
  ignore(
    @TypeGpu.simulate(
      @Sdf.jfa_distance_fn(),
      [@TypeGpu.SimValue::VecU([0U, 0U, 0U])],
      externals=empty_ext,
    ),
  )
  match empty_ext.get("out_dist") {
    Some(@TypeGpu.SimValue::VecF(ds)) => assert_true(ds[0] > 1.0e30)
    _ => abort("expected VecF")
  }

  // Full seed mask (no exterior seeds) -> jfa_distance yields negative -FLT_MAX.
  let full_ext : Map[String, @TypeGpu.SimValue] = {
    "seeds": @TypeGpu.SimValue::Elems([@TypeGpu.SimValue::VecI([0, 0, -1, -1])]),
    "out_sdf": @TypeGpu.SimValue::TextureData(1, 1, [0.0, 0.0, 0.0, 0.0]),
    "out_dist": @TypeGpu.SimValue::VecF([0.0]),
  }
  ignore(
    @TypeGpu.simulate(
      @Sdf.jfa_distance_fn(),
      [@TypeGpu.SimValue::VecU([0U, 0U, 0U])],
      externals=full_ext,
    ),
  )
  match full_ext.get("out_dist") {
    Some(@TypeGpu.SimValue::VecF(ds)) => assert_true(ds[0] < -1.0e30)
    _ => abort("expected VecF")
  }
}
