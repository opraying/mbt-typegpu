///|
/// Real-GPU validation for opraying/typegpu: lowered WGSL from
/// generated `GpuFn`s is compiled and dispatched through the
/// `create_*_pipeline2` / `declare_*` runtime layer on a real
/// device (WebGPUNative executor over wgpu-native; Metal on
/// macOS), and results are compared against the CPU `simulate`
/// interpreter. Native-only package (`GpuLiveTest`).

///|
test "gpu live: game of life step matches simulate on real Metal" {
  let exec = @GpuLiveTest.new_executor()
  defer exec.destroy()
  let device = @gpu.GpuDevice::new(exec)
  let root = @TypeGpu.Root::new(device)
  defer root.dispose()

  let f = @GpuLiveTest.gol_gpu_fn()
  // 8x8 glider at (1,0) (2,1) (0,2) (1,2) (2,2).
  let cells : Array[UInt32] = Array::makei(64, _ => 0U)
  let alive : Array[(Int32, Int32)] = [(1, 0), (2, 1), (0, 2), (1, 2), (2, 2)]
  for (x, y) in alive {
    cells[y * 8 + x] = 1U
  }
  let next : Array[UInt32] = Array::makei(64, _ => 0U)

  let named = root.compute_layout(f, label="gol")
  let pipeline = root.compute_pipeline(f, bind_groups=[named], label="gol")
  let layout_rt = @TypeGpu.Layout::RuntimeArrayOf(@TypeGpu.Layout::U32)
  let cells_buf = @GpuLiveTest.storage_buf(
    device,
    layout_rt,
    @GpuLiveTest.u32_elems(cells),
    label="cells",
  )
  defer cells_buf.destroy()
  let next_buf = @GpuLiveTest.storage_buf(
    device,
    layout_rt,
    @GpuLiveTest.u32_elems(next),
    label="next",
  )
  defer next_buf.destroy()
  let params_layout = @TypeGpu.StructOf("Params", [
    ("width", @TypeGpu.Layout::I32),
    ("height", @TypeGpu.Layout::I32),
  ])
  let params_buf = root.uniform_buffer(
    params_layout,
    @TypeGpu.Value::FieldsOf([
      @TypeGpu.Value::ScalarI(8L),
      @TypeGpu.Value::ScalarI(8L),
    ]),
    label="gol-params",
  )
  let bg = device.create_bind_group(named.layout, [
    { binding: 0U, resource: cells_buf.as_binding(), },
    { binding: 1U, resource: next_buf.as_binding(), },
    { binding: 2U, resource: params_buf.as_binding(), },
  ])
  defer bg.release()
  let encoder = device.create_command_encoder(label="gol-step")
  let pass = encoder.begin_compute_pass()
  pass.set_pipeline(pipeline)
  pass.set_bind_group(0U, bg)
  pass.dispatch_workgroups(1U)
  pass.end()
  let cmd = encoder.finish()
  ignore(device.submit([cmd]))

  let out = next_buf.read()
  assert_eq(out.length(), 256)
  let gpu_next : Array[UInt32] = Array::makei(64, i => {
    @GpuLiveTest.u32_le(out, i * 4)
  })

  // CPU reference: run the same kernel per invocation via simulate.
  let sim_cells : Array[UInt32] = Array::makei(64, i => cells[i])
  let sim_next : Array[UInt32] = Array::makei(64, _ => 0U)
  let externals : Map[String, @TypeGpu.SimValue] = {
    "cells": @TypeGpu.SimValue::VecU(sim_cells),
    "next_cells": @TypeGpu.SimValue::VecU(sim_next),
  }
  for y in 0..<8 {
    for x in 0..<8 {
      ignore(
        @TypeGpu.simulate(
          f,
          [
            @TypeGpu.SimValue::VecU([
              x.reinterpret_as_uint(),
              y.reinterpret_as_uint(),
              0U,
            ]),
            @TypeGpu.SimValue::Int(8),
            @TypeGpu.SimValue::Int(8),
          ],
          externals~,
        ),
      )
    }
  }
  let gol_errors = device.take_uncaptured_errors()
  // simulate updates storage through the externals map in place.
  let sim_next_final : Array[UInt32] = match externals.get("next_cells") {
    Some(@TypeGpu.SimValue::VecU(a)) => a
    _ => abort("simulate GoL: next_cells missing from externals")
  }
  assert_eq(gpu_next, sim_next_final)
  // Glider invariant: still 5 live cells after one step.
  let mut alive_count = 0
  for v in gpu_next {
    if v == 1U {
      alive_count += 1
    }
  }
  assert_eq(alive_count, 5)
  assert_eq(gol_errors, [])
}

///|
test "gpu live: matmul matches simulate on real Metal" {
  let exec = @GpuLiveTest.new_executor()
  defer exec.destroy()
  let device = @gpu.GpuDevice::new(exec)
  let root = @TypeGpu.Root::new(device)
  defer root.dispose()

  let f = @GpuLiveTest.matmul_gpu_fn()
  // A (2x3) = [1..6], B (3x2) = [7..12].
  let a : Array[Double] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
  let b : Array[Double] = [7.0, 8.0, 9.0, 10.0, 11.0, 12.0]
  let out_init : Array[Double] = [0.0, 0.0, 0.0, 0.0]

  let named = root.compute_layout(f, label="matmul")
  let pipeline = root.compute_pipeline(f, bind_groups=[named], label="matmul")
  let layout_rt = @TypeGpu.Layout::RuntimeArrayOf(@TypeGpu.Layout::F32)
  let a_buf = @GpuLiveTest.storage_buf(
    device,
    layout_rt,
    @GpuLiveTest.f32_elems(a),
    label="mat-a",
  )
  defer a_buf.destroy()
  let b_buf = @GpuLiveTest.storage_buf(
    device,
    layout_rt,
    @GpuLiveTest.f32_elems(b),
    label="mat-b",
  )
  defer b_buf.destroy()
  let out_buf = @GpuLiveTest.storage_buf(
    device,
    layout_rt,
    @GpuLiveTest.f32_elems(out_init),
    label="mat-out",
  )
  defer out_buf.destroy()
  let params_layout = @TypeGpu.StructOf("Params", [
    ("rows", @TypeGpu.Layout::I32),
    ("shared", @TypeGpu.Layout::I32),
    ("cols", @TypeGpu.Layout::I32),
  ])
  let params_buf = root.uniform_buffer(
    params_layout,
    @TypeGpu.Value::FieldsOf([
      @TypeGpu.Value::ScalarI(2L),
      @TypeGpu.Value::ScalarI(3L),
      @TypeGpu.Value::ScalarI(2L),
    ]),
    label="matmul-params",
  )
  let bg = device.create_bind_group(named.layout, [
    { binding: 0U, resource: a_buf.as_binding(), },
    { binding: 1U, resource: b_buf.as_binding(), },
    { binding: 2U, resource: out_buf.as_binding(), },
    { binding: 3U, resource: params_buf.as_binding(), },
  ])
  defer bg.release()
  let encoder = device.create_command_encoder(label="matmul")
  let pass = encoder.begin_compute_pass()
  pass.set_pipeline(pipeline)
  pass.set_bind_group(0U, bg)
  pass.dispatch_workgroups(1U)
  pass.end()
  let cmd = encoder.finish()
  ignore(device.submit([cmd]))

  let out = out_buf.read()
  assert_eq(out.length(), 16)
  let gpu_out : Array[Double] = Array::makei(4, i => {
    @GpuLiveTest.f32_bits_le(out, i * 4)
  })

  let sim_a : Array[Double] = Array::makei(6, i => a[i])
  let sim_b : Array[Double] = Array::makei(6, i => b[i])
  let sim_out : Array[Double] = Array::makei(4, _ => 0.0)
  let externals : Map[String, @TypeGpu.SimValue] = {
    "mat_a": @TypeGpu.SimValue::VecF(sim_a),
    "mat_b": @TypeGpu.SimValue::VecF(sim_b),
    "mat_out": @TypeGpu.SimValue::VecF(sim_out),
  }
  for row in 0..<2 {
    for col in 0..<2 {
      ignore(
        @TypeGpu.simulate(
          f,
          [
            @TypeGpu.SimValue::VecU([
              row.reinterpret_as_uint(),
              col.reinterpret_as_uint(),
              0U,
            ]),
            @TypeGpu.SimValue::Int(2),
            @TypeGpu.SimValue::Int(3),
            @TypeGpu.SimValue::Int(2),
          ],
          externals~,
        ),
      )
    }
  }
  // Hand-computed expectation: [1*7+2*9+3*11, 1*8+2*10+3*12,
  // 4*7+5*9+6*11, 4*8+5*10+6*12] = [58, 64, 139, 154].
  let mat_errors = device.take_uncaptured_errors()
  let sim_out_final : Array[Double] = match externals.get("mat_out") {
    Some(@TypeGpu.SimValue::VecF(a)) => a
    _ => abort("simulate matmul: mat_out missing from externals")
  }
  let expected : Array[Double] = [58.0, 64.0, 139.0, 154.0]
  for i in 0..<4 {
    assert_true((gpu_out[i] - expected[i]).abs() < 0.001)
    assert_true((sim_out_final[i] - expected[i]).abs() < 0.001)
  }
  assert_eq(mat_errors, [])
}

///|
test "gpu live: struct-IO fullscreen triangle renders uv gradient on real Metal" {
  let exec = @GpuLiveTest.new_executor()
  defer exec.destroy()
  let device = @gpu.GpuDevice::new(exec)
  let root = @TypeGpu.Root::new(device)
  defer root.dispose()

  let frag = @TypeGpu.GpuFn::new(
    "fs_uv",
    params=[{ name: "uv", ty: @TypeGpu.WgslType::Vec2f, }],
    param_attrs=[{ location: Some(0), builtin: None, interpolate: None, }],
    ret=Some(@TypeGpu.WgslType::Vec4f),
    entry=@TypeGpu.EntryKind::Fragment,
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Call("vec4f", [
            @TypeGpu.Expr::Member(@TypeGpu.Expr::Var("uv"), "x"),
            @TypeGpu.Expr::Member(@TypeGpu.Expr::Var("uv"), "y"),
            @TypeGpu.Expr::Num("0.5"),
            @TypeGpu.Expr::Num("1.0"),
          ]),
        ),
      ),
    ]),
  )
  let desc = @TypeGpu.PipelineDesc::new(
    @TypeGpu.full_screen_triangle_uv(),
    fragment=frag,
  )
  let pipeline = root.render_pipeline(desc, label="uvtri")

  let w = 32
  let h = 32
  let tex = root.texture2(
    w,
    h,
    @gpu.TextureFormat::RGBA8Unorm,
    usages=@gpu.TEXTURE_USAGE_RENDER_ATTACHMENT | @gpu.TEXTURE_USAGE_COPY_SRC,
    label="uv-target",
  )
  let view = root.texture_view(tex)
  let encoder = device.create_command_encoder(label="uv-render")
  let pass = encoder.begin_render_pass([
    Some({
      view: view.handle,
      resolve_target: None,
      load: @gpu.LoadOp::Clear,
      store: @gpu.StoreOp::Store,
      clear: { r: 0.0, g: 0.0, b: 0.0, a: 1.0, },
    }),
  ])
  pass.set_pipeline(pipeline)
  pass.draw(3U)
  pass.end()
  let cmd = encoder.finish()
  ignore(device.submit([cmd]))

  let rgba = tex.read_rgba8()
  assert_eq(rgba.length(), 4096)
  // Center pixel (16,16): uv ~= (0.516, 0.484) -> bytes ~(131, 123, 128, 255).
  let center = 2112
  let cr = rgba[center].to_int()
  let cg = rgba[center + 1].to_int()
  let cb = rgba[center + 2].to_int()
  let ca = rgba[center + 3].to_int()
  assert_true(cr >= 124 && cr <= 138)
  assert_true(cg >= 116 && cg <= 130)
  assert_true(cb >= 121 && cb <= 134)
  assert_eq(ca, 255)
  assert_eq(device.take_uncaptured_errors(), [])
}

///|
test "gpu live: boids step matches simulate on real Metal" {
  let exec = @GpuLiveTest.new_executor()
  defer exec.destroy()
  let device = @gpu.GpuDevice::new(exec)
  let root = @TypeGpu.Root::new(device)
  defer root.dispose()

  let f = @GpuLiveTest.boids_gpu_fn()
  let count = 3
  let pos : Array[Double] = [0.0, 0.0, 0.1, 0.0, 0.0, 0.1]
  let vel : Array[Double] = [0.01, 0.0, 0.0, 0.01, -0.01, 0.0]
  let zero6 : Array[Double] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

  let named = root.compute_layout(f, label="boids")
  let pipeline = root.compute_pipeline(f, bind_groups=[named], label="boids")
  let layout_rt = @TypeGpu.Layout::RuntimeArrayOf(@TypeGpu.Layout::F32)
  let pos_buf = @GpuLiveTest.storage_buf(
    device,
    layout_rt,
    @GpuLiveTest.f32_elems(pos),
    label="boid-pos",
  )
  defer pos_buf.destroy()
  let vel_buf = @GpuLiveTest.storage_buf(
    device,
    layout_rt,
    @GpuLiveTest.f32_elems(vel),
    label="boid-vel",
  )
  defer vel_buf.destroy()
  let next_pos_buf = @GpuLiveTest.storage_buf(
    device,
    layout_rt,
    @GpuLiveTest.f32_elems(zero6),
    label="next-pos",
  )
  defer next_pos_buf.destroy()
  let next_vel_buf = @GpuLiveTest.storage_buf(
    device,
    layout_rt,
    @GpuLiveTest.f32_elems(zero6),
    label="next-vel",
  )
  defer next_vel_buf.destroy()
  let params_layout = @TypeGpu.StructOf("Params", [
    ("count", @TypeGpu.Layout::I32),
    ("scan_limit", @TypeGpu.Layout::I32),
    ("sep_dist", @TypeGpu.Layout::F32),
    ("sep_strength", @TypeGpu.Layout::F32),
    ("ali_dist", @TypeGpu.Layout::F32),
    ("ali_strength", @TypeGpu.Layout::F32),
    ("coh_dist", @TypeGpu.Layout::F32),
    ("coh_strength", @TypeGpu.Layout::F32),
    ("max_speed", @TypeGpu.Layout::F32),
    ("domain", @TypeGpu.Layout::F32),
  ])
  let params_buf = root.uniform_buffer(
    params_layout,
    @TypeGpu.Value::FieldsOf([
      @TypeGpu.Value::ScalarI(3L),
      @TypeGpu.Value::ScalarI(3L),
      @TypeGpu.Value::ScalarF(0.05),
      @TypeGpu.Value::ScalarF(0.1),
      @TypeGpu.Value::ScalarF(0.2),
      @TypeGpu.Value::ScalarF(0.1),
      @TypeGpu.Value::ScalarF(0.2),
      @TypeGpu.Value::ScalarF(0.1),
      @TypeGpu.Value::ScalarF(0.02),
      @TypeGpu.Value::ScalarF(2.0),
    ]),
    label="boids-params",
  )
  let bg = device.create_bind_group(named.layout, [
    { binding: 0U, resource: pos_buf.as_binding(), },
    { binding: 1U, resource: vel_buf.as_binding(), },
    { binding: 2U, resource: next_pos_buf.as_binding(), },
    { binding: 3U, resource: next_vel_buf.as_binding(), },
    { binding: 4U, resource: params_buf.as_binding(), },
  ])
  defer bg.release()
  let encoder = device.create_command_encoder(label="boids-step")
  let pass = encoder.begin_compute_pass()
  pass.set_pipeline(pipeline)
  pass.set_bind_group(0U, bg)
  pass.dispatch_workgroups(1U)
  pass.end()
  let cmd = encoder.finish()
  ignore(device.submit([cmd]))

  let gpu_pos_bytes = next_pos_buf.read()
  let gpu_vel_bytes = next_vel_buf.read()
  let gpu_pos : Array[Double] = Array::makei(6, i => {
    @GpuLiveTest.f32_bits_le(gpu_pos_bytes, i * 4)
  })
  let gpu_vel : Array[Double] = Array::makei(6, i => {
    @GpuLiveTest.f32_bits_le(gpu_vel_bytes, i * 4)
  })

  let sim_pos : Array[Double] = Array::makei(6, i => pos[i])
  let sim_vel : Array[Double] = Array::makei(6, i => vel[i])
  let sim_next_pos : Array[Double] = Array::makei(6, _ => 0.0)
  let sim_next_vel : Array[Double] = Array::makei(6, _ => 0.0)
  let externals : Map[String, @TypeGpu.SimValue] = {
    "boid_pos": @TypeGpu.SimValue::VecF(sim_pos),
    "boid_vel": @TypeGpu.SimValue::VecF(sim_vel),
    "next_pos": @TypeGpu.SimValue::VecF(sim_next_pos),
    "next_vel": @TypeGpu.SimValue::VecF(sim_next_vel),
  }
  for i in 0..<count {
    ignore(
      @TypeGpu.simulate(
        f,
        [
          @TypeGpu.SimValue::VecU([i.reinterpret_as_uint(), 0U, 0U]),
          @TypeGpu.SimValue::Int(3),
          @TypeGpu.SimValue::Int(3),
          @TypeGpu.SimValue::Scalar(0.05),
          @TypeGpu.SimValue::Scalar(0.1),
          @TypeGpu.SimValue::Scalar(0.2),
          @TypeGpu.SimValue::Scalar(0.1),
          @TypeGpu.SimValue::Scalar(0.2),
          @TypeGpu.SimValue::Scalar(0.1),
          @TypeGpu.SimValue::Scalar(0.02),
          @TypeGpu.SimValue::Scalar(2.0),
        ],
        externals~,
      ),
    )
  }
  let final_pos : Array[Double] = match externals.get("next_pos") {
    Some(@TypeGpu.SimValue::VecF(a)) => a
    _ => abort("simulate boids: next_pos missing from externals")
  }
  let final_vel : Array[Double] = match externals.get("next_vel") {
    Some(@TypeGpu.SimValue::VecF(a)) => a
    _ => abort("simulate boids: next_vel missing from externals")
  }
  for i in 0..<6 {
    assert_true((gpu_pos[i] - final_pos[i]).abs() < 0.0001)
    assert_true((gpu_vel[i] - final_vel[i]).abs() < 0.0001)
  }
  assert_eq(device.take_uncaptured_errors(), [])
}

///|
test "gpu live: m2a struct storage array + while + resolve_module matches simulate on real Metal" {
  let exec = @GpuLiveTest.new_executor()
  defer exec.destroy()
  let device = @gpu.GpuDevice::new(exec)
  let root = @TypeGpu.Root::new(device)
  defer root.dispose()

  let boid_ty = @TypeGpu.WgslType::Struct("Boid", [
    ("pos", @TypeGpu.WgslType::Vec2f),
    ("vel", @TypeGpu.WgslType::Vec2f),
  ])
  let helper_b = @TypeGpu.GpuFn::new(
    "m2a_scale_vel",
    params=[
      { name: "v", ty: @TypeGpu.WgslType::Vec2f, },
      { name: "s", ty: @TypeGpu.WgslType::F32, },
    ],
    ret=Some(@TypeGpu.WgslType::Vec2f),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Bin(
            @TypeGpu.BinOp::Mul,
            @TypeGpu.Expr::Var("v"),
            @TypeGpu.Expr::Var("s"),
          ),
        ),
      ),
    ]),
  )
  let step_pos = @TypeGpu.GpuFn::new(
    "m2a_step_pos",
    params=[
      { name: "p", ty: @TypeGpu.WgslType::Vec2f, },
      { name: "v", ty: @TypeGpu.WgslType::Vec2f, },
      { name: "step_dt", ty: @TypeGpu.WgslType::F32, },
    ],
    ret=Some(@TypeGpu.WgslType::Vec2f),
    deps=[helper_b],
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Bin(
            @TypeGpu.BinOp::Add,
            @TypeGpu.Expr::Var("p"),
            @TypeGpu.Expr::Call("m2a_scale_vel", [
              @TypeGpu.Expr::Var("v"),
              @TypeGpu.Expr::Var("step_dt"),
            ]),
          ),
        ),
      ),
    ]),
  )
  let f = @TypeGpu.GpuFn::new(
    "m2a_boids_while",
    params=[{ name: "gid", ty: @TypeGpu.WgslType::Vec3u, }],
    param_attrs=[
      {
        location: None,
        builtin: Some("global_invocation_id"),
        interpolate: None,
      },
    ],
    entry=@TypeGpu.EntryKind::Compute(4, 1, 1),
    bindings=[
      {
        group: 0U,
        binding: 0U,
        name: "boids",
        kind: @TypeGpu.BindingKind::StorageReadWrite(boid_ty),
      },
      {
        group: 0U,
        binding: 1U,
        name: "dt",
        kind: @TypeGpu.BindingKind::Uniform(@TypeGpu.WgslType::F32),
      },
    ],
    deps=[step_pos],
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Let(
        "idx",
        false,
        @TypeGpu.Expr::Member(@TypeGpu.Expr::Var("gid"), "x"),
      ),
      @TypeGpu.Stmt::Let("k", true, @TypeGpu.Expr::Num("0")),
      @TypeGpu.Stmt::While(
        @TypeGpu.Expr::Bin(
          @TypeGpu.BinOp::Lt,
          @TypeGpu.Expr::Var("k"),
          @TypeGpu.Expr::Num("3"),
        ),
        @TypeGpu.Stmt::Block([
          @TypeGpu.Stmt::Assign(
            @TypeGpu.Expr::Member(
              @TypeGpu.Expr::Index(
                @TypeGpu.Expr::Var("boids"),
                @TypeGpu.Expr::Var("idx"),
              ),
              "pos",
            ),
            "=",
            @TypeGpu.Expr::Call("m2a_step_pos", [
              @TypeGpu.Expr::Member(
                @TypeGpu.Expr::Index(
                  @TypeGpu.Expr::Var("boids"),
                  @TypeGpu.Expr::Var("idx"),
                ),
                "pos",
              ),
              @TypeGpu.Expr::Member(
                @TypeGpu.Expr::Index(
                  @TypeGpu.Expr::Var("boids"),
                  @TypeGpu.Expr::Var("idx"),
                ),
                "vel",
              ),
              @TypeGpu.Expr::Var("dt"),
            ]),
          ),
          @TypeGpu.Stmt::Assign(
            @TypeGpu.Expr::Var("k"),
            "+=",
            @TypeGpu.Expr::Num("1"),
          ),
        ]),
      ),
    ]),
  )

  let pipeline = @TypeGpu.create_compute_pipeline2(
    device,
    f,
    [],
    label="m2a-boids",
  )
  defer pipeline.release()
  let layouts = @TypeGpu.derive_bind_group_layouts(
    device,
    [f],
    label="m2a-boids-bgl",
  )
  defer (for nl in layouts {
    nl.layout.release()
  })
  assert_eq(layouts.length(), 1)

  let init_pos : Array[(Double, Double)] = [
    (0.0, 1.0),
    (2.0, -1.0),
    (-3.0, 4.0),
    (10.0, -5.0),
  ]
  let init_vel : Array[(Double, Double)] = [
    (0.5, -0.25),
    (1.0, 0.5),
    (0.25, 0.75),
    (-1.5, 2.0),
  ]
  let boid_layout = @TypeGpu.StructOf("Boid", [
    ("pos", @TypeGpu.Layout::Vec2f),
    ("vel", @TypeGpu.Layout::Vec2f),
  ])
  let boid_elems : Array[@TypeGpu.Value] = Array::makei(4, i => {
    @TypeGpu.Value::FieldsOf([
      @TypeGpu.Value::VecOf([init_pos[i].0, init_pos[i].1]),
      @TypeGpu.Value::VecOf([init_vel[i].0, init_vel[i].1]),
    ])
  })
  let boids_buf = @GpuLiveTest.storage_buf(
    device,
    @TypeGpu.Layout::RuntimeArrayOf(boid_layout),
    @TypeGpu.Value::ElemsOf(boid_elems),
    label="m2a-boids",
  )
  defer boids_buf.destroy()
  let dt_val = 0.1
  let dt_buf = root.uniform_buffer(
    @TypeGpu.Layout::F32,
    @TypeGpu.Value::ScalarF(dt_val),
    label="m2a-dt",
  )
  let bg = device.create_bind_group(layouts[0].layout, [
    { binding: 0U, resource: boids_buf.as_binding(), },
    { binding: 1U, resource: dt_buf.as_binding(), },
  ])
  defer bg.release()

  let encoder = device.create_command_encoder(label="m2a-boids-step")
  let pass = encoder.begin_compute_pass()
  pass.set_pipeline(pipeline)
  pass.set_bind_group(0U, bg)
  pass.dispatch_workgroups(1U)
  pass.end()
  let cmd = encoder.finish()
  ignore(device.submit([cmd]))

  let out = boids_buf.read()
  assert_eq(out.length(), 64)

  // CPU simulate reference via simulate_module (per global invocation).
  let sim_boids : Array[@TypeGpu.SimValue] = Array::makei(4, i => {
    @TypeGpu.SimValue::Struct({
      "pos": @TypeGpu.SimValue::VecF([init_pos[i].0, init_pos[i].1]),
      "vel": @TypeGpu.SimValue::VecF([init_vel[i].0, init_vel[i].1]),
    })
  })
  let externals : Map[String, @TypeGpu.SimValue] = {
    "boids": @TypeGpu.SimValue::Elems(sim_boids),
    "dt": @TypeGpu.SimValue::Scalar(dt_val),
  }
  for i in 0..<4 {
    ignore(
      @TypeGpu.simulate_module(
        [helper_b, step_pos, f],
        "m2a_boids_while",
        [@TypeGpu.SimValue::VecU([i.reinterpret_as_uint(), 0U, 0U])],
        externals~,
      ),
    )
  }
  let sim_after = match externals.get("boids") {
    Some(@TypeGpu.SimValue::Elems(xs)) => xs
    _ => abort("simulate m2a_boids_while: boids missing")
  }
  for i in 0..<4 {
    let base = i * 16
    let gx = @GpuLiveTest.f32_bits_le(out, base)
    let gy = @GpuLiveTest.f32_bits_le(out, base + 4)
    let gvx = @GpuLiveTest.f32_bits_le(out, base + 8)
    let gvy = @GpuLiveTest.f32_bits_le(out, base + 12)
    let (spos, svel) = match sim_after[i] {
      @TypeGpu.SimValue::Struct(fields) =>
        match (fields.get("pos"), fields.get("vel")) {
          (Some(@TypeGpu.SimValue::VecF(p)), Some(@TypeGpu.SimValue::VecF(v))) =>
            (p, v)
          _ => abort("simulate boid pos/vel malformed")
        }
      _ => abort("simulate boid entry malformed")
    }
    assert_true((gx - spos[0]).abs() < 0.00001)
    assert_true((gy - spos[1]).abs() < 0.00001)
    assert_true((gvx - svel[0]).abs() < 0.00001)
    assert_true((gvy - svel[1]).abs() < 0.00001)
  }
  assert_eq(device.take_uncaptured_errors(), [])
}

///|
test "gpu live: m2a texture + sampler + uniform + discard render pass on real Metal" {
  let exec = @GpuLiveTest.new_executor()
  defer exec.destroy()
  let device = @gpu.GpuDevice::new(exec)
  let root = @TypeGpu.Root::new(device)
  defer root.dispose()

  let vert = @TypeGpu.full_screen_triangle_uv()
  let frag = @TypeGpu.GpuFn::new(
    "m2a_tex_frag",
    params=[{ name: "uv", ty: @TypeGpu.WgslType::Vec2f, }],
    param_attrs=[{ location: Some(0), builtin: None, interpolate: None, }],
    ret=Some(@TypeGpu.WgslType::Vec4f),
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
        name: "tint",
        kind: @TypeGpu.BindingKind::Uniform(@TypeGpu.WgslType::Vec4f),
      },
    ],
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::If(
        @TypeGpu.Expr::Log(
          @TypeGpu.LogOp::And,
          @TypeGpu.Expr::Bin(
            @TypeGpu.BinOp::Lt,
            @TypeGpu.Expr::Member(@TypeGpu.Expr::Var("uv"), "x"),
            @TypeGpu.Expr::Num("0.5"),
          ),
          @TypeGpu.Expr::Bin(
            @TypeGpu.BinOp::Lt,
            @TypeGpu.Expr::Member(@TypeGpu.Expr::Var("uv"), "y"),
            @TypeGpu.Expr::Num("0.5"),
          ),
        ),
        @TypeGpu.Stmt::Block([
          @TypeGpu.Stmt::ExprStmt(@TypeGpu.Expr::Call("discard", [])),
        ]),
        None,
      ),
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Bin(
            @TypeGpu.BinOp::Mul,
            @TypeGpu.Expr::Call("textureSample", [
              @TypeGpu.Expr::Var("tex"),
              @TypeGpu.Expr::Var("samp"),
              @TypeGpu.Expr::Var("uv"),
            ]),
            @TypeGpu.Expr::Var("tint"),
          ),
        ),
      ),
    ]),
  )

  let layouts = @TypeGpu.derive_bind_group_layouts(
    device,
    [vert, frag],
    label="m2a-tex-bgl",
  )
  defer (for nl in layouts {
    nl.layout.release()
  })
  let desc = @TypeGpu.PipelineDesc::new(
    vert,
    fragment=frag,
    bind_groups=layouts,
  )
  let pipeline = root.render_pipeline(desc, label="m2a-tex-pipe")

  // 2x2 RGBA8 source texture (row 0 = top v<0.5, row 1 = bottom v>=0.5):
  //   (0,0): (11,22,33,255)   [discarded quadrant]
  //   (1,0): (255,0,0,255)    [Red -> bottom-right in 4x4 target]
  //   (0,1): (0,255,0,255)    [Green -> top-left in 4x4 target]
  //   (1,1): (0,0,255,255)    [Blue -> top-right in 4x4 target]
  let src_tex = root.texture2(
    2,
    2,
    @gpu.TextureFormat::RGBA8Unorm,
    usages=@gpu.TEXTURE_USAGE_TEXTURE_BINDING | @gpu.TEXTURE_USAGE_COPY_DST,
    label="m2a-src-tex",
  )
  let src_view = root.texture_view(src_tex)
  let src_bytes = Bytes::from_array([
    b'\x0b', b'\x16', b'\x21', b'\xff', b'\xff', b'\x00', b'\x00', b'\xff', b'\x00',
    b'\xff', b'\x00', b'\xff', b'\x00', b'\x00', b'\xff', b'\xff',
  ])
  device.write_texture(src_tex, src_bytes[:], bytes_per_row=8U)

  let samp = device.create_sampler(
    mag_filter=@gpu.FilterMode::Nearest,
    min_filter=@gpu.FilterMode::Nearest,
    label="m2a-nearest",
  )
  defer samp.release()

  let tint_buf = root.uniform_buffer(
    @TypeGpu.Layout::Vec4f,
    @TypeGpu.Value::VecOf([1.0, 1.0, 1.0, 1.0]),
    label="m2a-tint",
  )

  let bg = device.create_bind_group(layouts[0].layout, [
    { binding: 0U, resource: src_view.as_binding(), },
    { binding: 1U, resource: samp.as_binding(), },
    { binding: 2U, resource: tint_buf.as_binding(), },
  ])
  defer bg.release()

  let dst_tex = root.texture2(
    4,
    4,
    @gpu.TextureFormat::RGBA8Unorm,
    usages=@gpu.TEXTURE_USAGE_RENDER_ATTACHMENT | @gpu.TEXTURE_USAGE_COPY_SRC,
    label="m2a-dst-tex",
  )
  let dst_view = root.texture_view(dst_tex)
  let encoder = device.create_command_encoder(label="m2a-render")
  let pass = encoder.begin_render_pass([
    Some({
      view: dst_view.handle,
      resolve_target: None,
      load: @gpu.LoadOp::Clear,
      store: @gpu.StoreOp::Store,
      clear: { r: 0.0, g: 0.0, b: 0.0, a: 0.0, },
    }),
  ])
  pass.set_pipeline(pipeline)
  pass.set_bind_group(0U, bg)
  pass.draw(3U)
  pass.end()
  let cmd = encoder.finish()
  ignore(device.submit([cmd]))

  let rgba = dst_tex.read_rgba8()
  assert_eq(rgba.length(), 64)
  for py in 0..<4 {
    for px in 0..<4 {
      let off = (py * 4 + px) * 4
      let r = rgba[off].to_int()
      let g = rgba[off + 1].to_int()
      let b = rgba[off + 2].to_int()
      let a = rgba[off + 3].to_int()
      if px < 2 && py < 2 {
        // Top-left: u < 0.5, v > 0.5 => Green (0, 255, 0, 255)
        assert_eq((r, g, b, a), (0, 255, 0, 255))
      } else if px >= 2 && py < 2 {
        // Top-right: u > 0.5, v > 0.5 => Blue (0, 0, 255, 255)
        assert_eq((r, g, b, a), (0, 0, 255, 255))
      } else if px < 2 && py >= 2 {
        // Bottom-left: u < 0.5, v < 0.5 => Discarded => clear (0, 0, 0, 0)
        assert_eq((r, g, b, a), (0, 0, 0, 0))
      } else {
        // Bottom-right: u > 0.5, v < 0.5 => Red (255, 0, 0, 255)
        assert_eq((r, g, b, a), (255, 0, 0, 255))
      }
    }
  }
  assert_eq(device.take_uncaptured_errors(), [])
}

///|
test "gpu live: m3 TypedBuffer patch preserves sibling GPU-written field on Metal" {
  let exec = @GpuLiveTest.new_executor()
  defer exec.destroy()
  let device = @gpu.GpuDevice::new(exec)
  let root = @TypeGpu.Root::new(device)
  defer root.dispose()

  let cam_layout = @TypeGpu.Layout::StructOf("Cam", [
    ("pos", @TypeGpu.Layout::Vec4f),
    ("fov", @TypeGpu.Layout::F32),
  ])
  let scene_layout = @TypeGpu.Layout::StructOf("Scene", [
    ("cam", cam_layout),
    ("flag", @TypeGpu.Layout::U32),
    ("tint", @TypeGpu.Layout::Vec4f),
  ])
  let cam_wgsl = @TypeGpu.WgslType::Struct("Cam", [
    ("pos", @TypeGpu.WgslType::Vec4f),
    ("fov", @TypeGpu.WgslType::F32),
  ])
  let scene_wgsl = @TypeGpu.WgslType::Struct("Scene", [
    ("cam", cam_wgsl),
    ("flag", @TypeGpu.WgslType::U32),
    ("tint", @TypeGpu.WgslType::Vec4f),
  ])

  let init = @TypeGpu.Value::FieldsOf([
    @TypeGpu.Value::FieldsOf([
      @TypeGpu.Value::VecOf([1.0, 2.0, 3.0, 4.0]),
      @TypeGpu.Value::ScalarF(0.5),
    ]),
    @TypeGpu.Value::ScalarU(0U),
    @TypeGpu.Value::VecOf([0.0, 0.0, 0.0, 0.0]),
  ])
  let scene_buf = root.typed_storage(
    scene_layout,
    initial=Some(init),
    label="m3-scene",
  )
  let k_buf = root.typed_uniform(
    @TypeGpu.Layout::F32,
    initial=Some(@TypeGpu.Value::ScalarF(7.0)),
    label="m3-k",
  )

  let cs = @TypeGpu.GpuFn::new(
    "m3_write_flag",
    entry=@TypeGpu.EntryKind::Compute(1, 1, 1),
    bindings=[
      {
        group: 0U,
        binding: 0U,
        name: "scene",
        kind: @TypeGpu.BindingKind::StorageStruct(scene_wgsl),
      },
      {
        group: 0U,
        binding: 1U,
        name: "k",
        kind: @TypeGpu.BindingKind::Uniform(@TypeGpu.WgslType::F32),
      },
    ],
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Assign(
        @TypeGpu.Expr::Member(@TypeGpu.Expr::Var("scene"), "flag"),
        "=",
        @TypeGpu.Expr::Call("u32", [@TypeGpu.Expr::Var("k")]),
      ),
    ]),
  )

  let h = root.compute_handle(cs, label="m3-scene-h")
  ignore(
    h
    .with_named_group(root, h.layouts[0], [
      ("scene", scene_buf.as_binding()),
      ("k", k_buf.as_binding()),
    ])
    .dispatch_workgroups(1U),
  )

  // Sparse patch nested cam.pos and sibling tint without touching GPU-written flag or fov.
  scene_buf.patch([
    ("cam.pos", @TypeGpu.Value::VecOf([9.0, 8.0, 7.0, 6.0])),
    ("tint", @TypeGpu.Value::VecOf([0.25, 0.5, 0.75, 1.0])),
  ])

  let expected = @TypeGpu.Value::FieldsOf([
    @TypeGpu.Value::FieldsOf([
      @TypeGpu.Value::VecOf([9.0, 8.0, 7.0, 6.0]),
      @TypeGpu.Value::ScalarF(0.5),
    ]),
    @TypeGpu.Value::ScalarU(7U),
    @TypeGpu.Value::VecOf([0.25, 0.5, 0.75, 1.0]),
  ])
  assert_eq(scene_buf.read(), expected)
  assert_eq(device.take_uncaptured_errors(), [])
}

///|
test "gpu live: m3 GuardedComputePipeline dispatch_threads tail safety on Metal" {
  let exec = @GpuLiveTest.new_executor()
  defer exec.destroy()
  let device = @gpu.GpuDevice::new(exec)
  let root = @TypeGpu.Root::new(device)
  defer root.dispose()

  let cs = @TypeGpu.GpuFn::new(
    "m3_guarded_fill",
    params=[{ name: "gid", ty: @TypeGpu.WgslType::Vec3u, }],
    param_attrs=[
      {
        location: None,
        builtin: Some("global_invocation_id"),
        interpolate: None,
      },
    ],
    entry=@TypeGpu.EntryKind::Compute(64, 1, 1),
    bindings=[
      {
        group: 0U,
        binding: 0U,
        name: "out",
        kind: @TypeGpu.BindingKind::StorageReadWrite(@TypeGpu.WgslType::U32),
      },
    ],
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Assign(
        @TypeGpu.Expr::Index(
          @TypeGpu.Expr::Var("out"),
          @TypeGpu.Expr::Member(@TypeGpu.Expr::Var("gid"), "x"),
        ),
        "=",
        @TypeGpu.Expr::Bin(
          @TypeGpu.BinOp::Add,
          @TypeGpu.Expr::Member(@TypeGpu.Expr::Var("gid"), "x"),
          @TypeGpu.Expr::Num("1u"),
        ),
      ),
    ]),
  )

  let zeros : Array[@TypeGpu.Value] = Array::makei(100, _ => {
    @TypeGpu.Value::ScalarU(0U)
  })
  let out_buf = root.typed_storage(
    @TypeGpu.Layout::RuntimeArrayOf(@TypeGpu.Layout::U32),
    initial=Some(@TypeGpu.Value::ElemsOf(zeros)),
    label="m3-guarded-out",
  )

  root
  .guarded_compute(cs, label="m3-guarded")
  .dispatch_threads(root, [("out", out_buf.as_binding())], 70U)

  match out_buf.read() {
    @TypeGpu.Value::ElemsOf(xs) => {
      assert_eq(xs.length(), 100)
      for i in 0..<70 {
        assert_eq(xs[i], @TypeGpu.Value::ScalarU((i + 1).reinterpret_as_uint()))
      }
      for i in 70..<100 {
        assert_eq(xs[i], @TypeGpu.Value::ScalarU(0U))
      }
    }
    _ => abort("expected ElemsOf")
  }
  assert_eq(device.take_uncaptured_errors(), [])
}

///|
test "gpu live: m3 Unorm8x4 packed vertex color + instancing + texture render on Metal" {
  let exec = @GpuLiveTest.new_executor()
  defer exec.destroy()
  let device = @gpu.GpuDevice::new(exec)
  let root = @TypeGpu.Root::new(device)
  defer root.dispose()

  let vs = @TypeGpu.GpuFn::new(
    "m3_inst_vs",
    params=[
      { name: "pos", ty: @TypeGpu.WgslType::Vec2f, },
      { name: "color", ty: @TypeGpu.WgslType::Vec4f, },
      { name: "offset", ty: @TypeGpu.WgslType::Vec2f, },
    ],
    param_attrs=[
      { location: Some(0), builtin: None, interpolate: None, },
      { location: Some(1), builtin: None, interpolate: None, },
      { location: Some(2), builtin: None, interpolate: None, },
    ],
    ret_fields=[
      {
        name: "pos",
        ty: @TypeGpu.WgslType::Vec4f,
        attr: { location: None, builtin: Some("position"), interpolate: None, },
      },
      {
        name: "color",
        ty: @TypeGpu.WgslType::Vec4f,
        attr: { location: Some(0), builtin: None, interpolate: None, },
      },
      {
        name: "uv",
        ty: @TypeGpu.WgslType::Vec2f,
        attr: { location: Some(1), builtin: None, interpolate: None, },
      },
    ],
    entry=@TypeGpu.EntryKind::Vertex,
    as_entry=true,
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Let(
        "wp",
        false,
        @TypeGpu.Expr::Bin(
          @TypeGpu.BinOp::Add,
          @TypeGpu.Expr::Var("pos"),
          @TypeGpu.Expr::Var("offset"),
        ),
      ),
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::ObjectLit([
            (
              "pos",
              @TypeGpu.Expr::Call("vec4f", [
                @TypeGpu.Expr::Var("wp"),
                @TypeGpu.Expr::Num("0.0"),
                @TypeGpu.Expr::Num("1.0"),
              ]),
            ),
            ("color", @TypeGpu.Expr::Var("color")),
            (
              "uv",
              @TypeGpu.Expr::Call("vec2f", [
                @TypeGpu.Expr::Bin(
                  @TypeGpu.BinOp::Mul,
                  @TypeGpu.Expr::Bin(
                    @TypeGpu.BinOp::Add,
                    @TypeGpu.Expr::Member(@TypeGpu.Expr::Var("wp"), "x"),
                    @TypeGpu.Expr::Num("1.0"),
                  ),
                  @TypeGpu.Expr::Num("0.5"),
                ),
                @TypeGpu.Expr::Num("0.5"),
              ]),
            ),
          ]),
        ),
      ),
    ]),
  )

  let fs = @TypeGpu.GpuFn::new(
    "m3_inst_fs",
    params=[
      { name: "color", ty: @TypeGpu.WgslType::Vec4f, },
      { name: "uv", ty: @TypeGpu.WgslType::Vec2f, },
    ],
    param_attrs=[
      { location: Some(0), builtin: None, interpolate: None, },
      { location: Some(1), builtin: None, interpolate: None, },
    ],
    ret=Some(@TypeGpu.WgslType::Vec4f),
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
    ],
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Bin(
            @TypeGpu.BinOp::Mul,
            @TypeGpu.Expr::Var("color"),
            @TypeGpu.Expr::Call("textureSample", [
              @TypeGpu.Expr::Var("tex"),
              @TypeGpu.Expr::Var("samp"),
              @TypeGpu.Expr::Var("uv"),
            ]),
          ),
        ),
      ),
    ]),
  )

  let vert_l = @TypeGpu.Layout::DisarrayOf(
    @TypeGpu.Layout::UnstructOf([
      ("pos", @TypeGpu.Layout::Vec2f),
      ("color", @TypeGpu.Layout::VertexPacked(Unorm8x4)),
    ]),
    6,
  )
  let cval = @TypeGpu.Value::VecOf([1.0, 128.0 / 255.0, 1.0, 1.0])
  let quad_coords : Array[(Double, Double)] = [
    (-1.0, -1.0),
    (0.0, -1.0),
    (0.0, 1.0),
    (-1.0, -1.0),
    (0.0, 1.0),
    (-1.0, 1.0),
  ]
  let v_elems : Array[@TypeGpu.Value] = quad_coords.map(fn(xy) {
    @TypeGpu.Value::FieldsOf([@TypeGpu.Value::VecOf([xy.0, xy.1]), cval])
  })
  let vbuf = root.typed_buffer(
    vert_l,
    initial=Some(@TypeGpu.Value::ElemsOf(v_elems)),
    usages=@gpu.BUFFER_USAGE_VERTEX,
    label="m3-verts",
  )

  let inst_l = @TypeGpu.Layout::DisarrayOf(
    @TypeGpu.Layout::UnstructOf([("offset", @TypeGpu.Layout::Vec2f)]),
    2,
  )
  let ibuf = root.typed_buffer(
    inst_l,
    initial=Some(
      @TypeGpu.Value::ElemsOf([
        @TypeGpu.Value::FieldsOf([@TypeGpu.Value::VecOf([0.0, 0.0])]),
        @TypeGpu.Value::FieldsOf([@TypeGpu.Value::VecOf([1.0, 0.0])]),
      ]),
    ),
    usages=@gpu.BUFFER_USAGE_VERTEX,
    label="m3-insts",
  )

  let layouts = @TypeGpu.derive_bind_group_layouts(
    device,
    [vs, fs],
    label="m3-render",
  )
  defer (for nl in layouts {
    nl.layout.release()
  })
  let desc = @TypeGpu.PipelineDesc::new(vs, fragment=fs, bind_groups=layouts, vertex_layouts=[
    vbuf.vertex_layout(
      buffer_slot=0U,
      step_mode=@gpu.VertexStepMode::Vertex,
      base_location=0,
    ),
    ibuf.vertex_layout(
      buffer_slot=1U,
      step_mode=@gpu.VertexStepMode::Instance,
      base_location=2,
    ),
  ])

  let src_tex = root.typed_texture(
    2,
    1,
    @gpu.TextureFormat::RGBA8Unorm,
    label="m3-src-2x1",
  )
  let src_view = src_tex.view()
  let texels = Bytes::from_array([
    b'\xff', b'\xff', b'\x00', b'\xff', b'\x00', b'\xff', b'\xff', b'\xff',
  ])
  src_tex.write(texels, bytes_per_row=8U)
  let samp = root.sampler2({
    ..@TypeGpu.default_sampler_props(),
    mag_filter: @gpu.FilterMode::Nearest,
    min_filter: @gpu.FilterMode::Nearest,
  })
  let bg = root.bind_group(layouts[0], [
    ("tex", src_view.as_binding()),
    ("samp", samp.as_binding()),
  ])

  let dst_tex = root.typed_texture(
    4,
    4,
    @gpu.TextureFormat::RGBA8Unorm,
    usages=@gpu.TEXTURE_USAGE_RENDER_ATTACHMENT | @gpu.TEXTURE_USAGE_COPY_SRC,
    label="m3-dst-4x4",
  )
  let dst_view = dst_tex.view()

  root
  .render_handle(desc, label="m3-inst-render")
  .with_vertex(0U, vbuf)
  .with_vertex(1U, ibuf)
  .with_bind_group(0U, bg)
  .draw_once(
    dst_view,
    clear_color=Some({ r: 0.0, g: 0.0, b: 0.0, a: 1.0, }),
    vertex_count=6U,
    instance_count=2U,
  )

  let rgba = dst_tex.raw.read_rgba8()
  assert_eq(rgba.length(), 64)
  for py in 0..<4 {
    for px in 0..<4 {
      let off = (py * 4 + px) * 4
      let r = rgba[off].to_int()
      let g = rgba[off + 1].to_int()
      let b = rgba[off + 2].to_int()
      let a = rgba[off + 3].to_int()
      let (er, eg, eb, ea) = if px < 2 {
        (255, 128, 0, 255)
      } else {
        (0, 128, 255, 255)
      }
      assert_true((r - er).abs() <= 1)
      assert_true((g - eg).abs() <= 1)
      assert_true((b - eb).abs() <= 1)
      assert_true((a - ea).abs() <= 1)
    }
  }
  assert_eq(device.take_uncaptured_errors(), [])
}

///|
test "gpu live: m3 named bind_group + derive_compute_layout interop on Metal" {
  let exec = @GpuLiveTest.new_executor()
  defer exec.destroy()
  let device = @gpu.GpuDevice::new(exec)
  let root = @TypeGpu.Root::new(device)
  defer root.dispose()

  let f = @TypeGpu.GpuFn::new(
    "m3_legacy_scale",
    params=[
      { name: "gid", ty: @TypeGpu.WgslType::Vec3u, },
      { name: "scale", ty: @TypeGpu.WgslType::F32, },
    ],
    param_attrs=[
      {
        location: None,
        builtin: Some("global_invocation_id"),
        interpolate: None,
      },
    ],
    storage=[("data", @TypeGpu.WgslType::F32)],
    entry=@TypeGpu.EntryKind::Compute(4, 1, 1),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Assign(
        @TypeGpu.Expr::Index(
          @TypeGpu.Expr::Var("data"),
          @TypeGpu.Expr::Member(@TypeGpu.Expr::Var("gid"), "x"),
        ),
        "*=",
        @TypeGpu.Expr::Var("scale"),
      ),
    ]),
  )

  let named = root.compute_layout(f, label="m3-legacy")
  let data_vals : Array[Double] = [1.5, -2.0, 4.0, 0.25]
  let data_buf = root.typed_storage(
    @TypeGpu.Layout::ArrayOf(@TypeGpu.Layout::F32, 4),
    initial=Some(
      @TypeGpu.Value::ElemsOf(data_vals.map(v => @TypeGpu.Value::ScalarF(v))),
    ),
    label="m3-data",
  )
  let scale_val = 3.0
  let params_buf = root.typed_uniform(
    @TypeGpu.Layout::StructOf("Params", [("scale", @TypeGpu.Layout::F32)]),
    initial=Some(@TypeGpu.Value::FieldsOf([@TypeGpu.Value::ScalarF(scale_val)])),
    label="m3-params",
  )
  ignore(
    root
    .compute_handle(f, bind_groups=[named], label="m3-legacy-pipe")
    .with_named_group(root, named, [
      ("data", data_buf.as_binding()),
      ("m3_legacy_scale_u_params", params_buf.as_binding()),
    ])
    .dispatch_workgroups(1U),
  )

  let sim_data : Array[Double] = data_vals.copy()
  let externals : Map[String, @TypeGpu.SimValue] = {
    "data": @TypeGpu.SimValue::VecF(sim_data),
  }
  for i in 0..<4 {
    ignore(
      @TypeGpu.simulate(
        f,
        [
          @TypeGpu.SimValue::VecU([i.reinterpret_as_uint(), 0U, 0U]),
          @TypeGpu.SimValue::Scalar(scale_val),
        ],
        externals~,
      ),
    )
  }
  match (data_buf.read(), externals.get("data")) {
    (@TypeGpu.Value::ElemsOf(gxs), Some(@TypeGpu.SimValue::VecF(sxs))) => {
      assert_eq(gxs.length(), 4)
      for i in 0..<4 {
        match gxs[i] {
          @TypeGpu.Value::ScalarF(gv) =>
            assert_true((gv - sxs[i]).abs() < 0.0001)
          _ => abort("expected ScalarF")
        }
      }
    }
    _ => abort("expected ElemsOf and VecF")
  }
  assert_eq(device.take_uncaptured_errors(), [])
}

///|
test "gpu live: m3 StorageStruct + atomics (atomicAdd) on Metal" {
  let exec = @GpuLiveTest.new_executor()
  defer exec.destroy()
  let device = @gpu.GpuDevice::new(exec)
  let root = @TypeGpu.Root::new(device)
  defer root.dispose()

  let counter_wgsl = @TypeGpu.WgslType::Struct("Counter", [
    ("hits", @TypeGpu.WgslType::AtomicU32),
    ("total", @TypeGpu.WgslType::AtomicU32),
  ])
  let counter_layout = @TypeGpu.Layout::StructOf("Counter", [
    ("hits", @TypeGpu.Layout::AtomicU32),
    ("total", @TypeGpu.Layout::AtomicU32),
  ])

  let cs = @TypeGpu.GpuFn::new(
    "m3_atomic_counter",
    params=[{ name: "gid", ty: @TypeGpu.WgslType::Vec3u, }],
    param_attrs=[
      {
        location: None,
        builtin: Some("global_invocation_id"),
        interpolate: None,
      },
    ],
    entry=@TypeGpu.EntryKind::Compute(64, 1, 1),
    bindings=[
      {
        group: 0U,
        binding: 0U,
        name: "counter",
        kind: @TypeGpu.BindingKind::StorageStruct(counter_wgsl),
      },
    ],
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::ExprStmt(
        @TypeGpu.Expr::Call("atomicAdd", [
          @TypeGpu.Expr::Member(@TypeGpu.Expr::Var("counter"), "hits"),
          @TypeGpu.Expr::Num("1u"),
        ]),
      ),
      @TypeGpu.Stmt::ExprStmt(
        @TypeGpu.Expr::Call("atomicAdd", [
          @TypeGpu.Expr::Member(@TypeGpu.Expr::Var("counter"), "total"),
          @TypeGpu.Expr::Member(@TypeGpu.Expr::Var("gid"), "x"),
        ]),
      ),
    ]),
  )

  let counter_buf = root.typed_storage(
    counter_layout,
    initial=Some(
      @TypeGpu.Value::FieldsOf([
        @TypeGpu.Value::ScalarU(0U),
        @TypeGpu.Value::ScalarU(0U),
      ]),
    ),
    label="m3-counter",
  )
  let h = root.compute_handle(cs, label="m3-atomic-h")
  ignore(
    h
    .with_named_group(root, h.layouts[0], [
      ("counter", counter_buf.as_binding()),
    ])
    .dispatch_workgroups(2U),
  )

  assert_eq(
    counter_buf.read(),
    @TypeGpu.Value::FieldsOf([
      @TypeGpu.Value::ScalarU(128U),
      @TypeGpu.Value::ScalarU(8128U),
    ]),
  )
  assert_eq(device.take_uncaptured_errors(), [])
}

///|
test "gpu live: m3 TypedTexture::generate_mipmaps and optional TimestampQuerySet on Metal" {
  let exec = @GpuLiveTest.new_executor()
  defer exec.destroy()
  let device = @gpu.GpuDevice::new(exec)
  let root = @TypeGpu.Root::new(device)
  defer root.dispose()

  let mip_tex = root.typed_texture(
    4,
    4,
    @gpu.TextureFormat::RGBA8Unorm,
    usages=@gpu.TEXTURE_USAGE_TEXTURE_BINDING |
      @gpu.TEXTURE_USAGE_RENDER_ATTACHMENT |
      @gpu.TEXTURE_USAGE_COPY_DST |
      @gpu.TEXTURE_USAGE_COPY_SRC,
    mip_level_count=3,
    label="m3-mipmap",
  )
  let src_pixels = FixedArray::make(64, b'\x00')
  for i in 0..<16 {
    src_pixels[i * 4] = b'\x40' // 64
    src_pixels[i * 4 + 1] = b'\x80' // 128
    src_pixels[i * 4 + 2] = b'\xc0' // 192
    src_pixels[i * 4 + 3] = b'\xff' // 255
  }
  mip_tex.write(src_pixels.unsafe_reinterpret_as_bytes(), bytes_per_row=16U)
  mip_tex.generate_mipmaps()

  let read_buf = root.buffer(
    size=256UL,
    usage=@gpu.BUFFER_USAGE_COPY_DST | @gpu.BUFFER_USAGE_COPY_SRC,
    label="m3-mip1x1",
  )
  let enc = device.create_command_encoder(label="m3-mip-read")
  enc.copy_texture_to_buffer(
    mip_tex.raw,
    mip_level=2U,
    read_buf,
    bytes_per_row=256U,
    rows_per_image=1U,
    width=1U,
    height=1U,
  )
  ignore(device.submit([enc.finish()]))

  let px = read_buf.read(size=4UL)
  assert_eq(px.length(), 4)
  assert_true((px[0].to_int() - 64).abs() <= 2)
  assert_true((px[1].to_int() - 128).abs() <= 2)
  assert_true((px[2].to_int() - 192).abs() <= 2)
  assert_true((px[3].to_int() - 255).abs() <= 2)

  // Optional timestamp-query check when adapter exposes the feature.
  if device.has_feature("timestamp-query") {
    let qs = root.timestamp_query_set(count=2, label="m3-live-ts")
    let tenc = device.create_command_encoder(label="m3-live-ts-enc")
    let pass = tenc.begin_compute_pass(timestamp_writes=qs.timestamp_writes())
    pass.end()
    let deltas = qs.resolve_ns(root, tenc, query_count=2U)
    assert_eq(deltas.length(), 1)
  }
  assert_eq(device.take_uncaptured_errors(), [])
}

///|
test "m4 live: SDF + Oklab + ACES tonemap + linear_to_srgb fragment pass" {
  let exec = @GpuLiveTest.new_executor()
  defer exec.destroy()
  let device = @gpu.GpuDevice::new(exec)
  let root = @TypeGpu.Root::new(device)
  defer root.dispose()

  let vs = @TypeGpu.GpuFn::new(
    "m4_fsq_vs",
    params=[{ name: "vid", ty: @TypeGpu.WgslType::U32, }],
    param_attrs=[
      { location: None, builtin: Some("vertex_index"), interpolate: None, },
    ],
    ret_fields=[
      {
        name: "pos",
        ty: @TypeGpu.WgslType::Vec4f,
        attr: { location: None, builtin: Some("position"), interpolate: None, },
      },
      {
        name: "uv",
        ty: @TypeGpu.WgslType::Vec2f,
        attr: { location: Some(0), builtin: None, interpolate: None, },
      },
    ],
    entry=@TypeGpu.EntryKind::Vertex,
    as_entry=true,
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Let(
        "x",
        false,
        @TypeGpu.Expr::Bin(
          @TypeGpu.BinOp::Sub,
          @TypeGpu.Expr::Call("f32", [
            @TypeGpu.Expr::Bin(
              @TypeGpu.BinOp::Shl,
              @TypeGpu.Expr::Bin(
                @TypeGpu.BinOp::BitAnd,
                @TypeGpu.Expr::Var("vid"),
                @TypeGpu.Expr::Num("1u"),
              ),
              @TypeGpu.Expr::Num("2u"),
            ),
          ]),
          @TypeGpu.Expr::Num("1.0"),
        ),
      ),
      @TypeGpu.Stmt::Let(
        "y",
        false,
        @TypeGpu.Expr::Bin(
          @TypeGpu.BinOp::Sub,
          @TypeGpu.Expr::Call("f32", [
            @TypeGpu.Expr::Bin(
              @TypeGpu.BinOp::Shl,
              @TypeGpu.Expr::Bin(
                @TypeGpu.BinOp::BitAnd,
                @TypeGpu.Expr::Var("vid"),
                @TypeGpu.Expr::Num("2u"),
              ),
              @TypeGpu.Expr::Num("1u"),
            ),
          ]),
          @TypeGpu.Expr::Num("1.0"),
        ),
      ),
      @TypeGpu.Stmt::Let(
        "uv",
        false,
        @TypeGpu.Expr::Bin(
          @TypeGpu.BinOp::Add,
          @TypeGpu.Expr::Bin(
            @TypeGpu.BinOp::Mul,
            @TypeGpu.Expr::Call("vec2f", [
              @TypeGpu.Expr::Var("x"),
              @TypeGpu.Expr::Var("y"),
            ]),
            @TypeGpu.Expr::Num("0.5"),
          ),
          @TypeGpu.Expr::Num("0.5"),
        ),
      ),
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::ObjectLit([
            (
              "pos",
              @TypeGpu.Expr::Call("vec4f", [
                @TypeGpu.Expr::Var("x"),
                @TypeGpu.Expr::Var("y"),
                @TypeGpu.Expr::Num("0.0"),
                @TypeGpu.Expr::Num("1.0"),
              ]),
            ),
            ("uv", @TypeGpu.Expr::Var("uv")),
          ]),
        ),
      ),
    ]),
  )

  let fs = @TypeGpu.GpuFn::new(
    "m4_sdf_color_fs",
    params=[{ name: "uv", ty: @TypeGpu.WgslType::Vec2f, }],
    param_attrs=[{ location: Some(0), builtin: None, interpolate: None, }],
    ret=Some(@TypeGpu.WgslType::Vec4f),
    entry=@TypeGpu.EntryKind::Fragment,
    as_entry=true,
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Let(
        "p",
        false,
        @TypeGpu.Expr::Bin(
          @TypeGpu.BinOp::Mul,
          @TypeGpu.Expr::Bin(
            @TypeGpu.BinOp::Sub,
            @TypeGpu.Expr::Var("uv"),
            @TypeGpu.Expr::Call("vec2f", [@TypeGpu.Expr::Num("0.5")]),
          ),
          @TypeGpu.Expr::Num("2.0"),
        ),
      ),
      @TypeGpu.Stmt::Let(
        "d",
        false,
        @TypeGpu.Expr::Call("sd_disk", [
          @TypeGpu.Expr::Var("p"),
          @TypeGpu.Expr::Num("0.45"),
        ]),
      ),
      @TypeGpu.Stmt::Let(
        "t",
        false,
        @TypeGpu.Expr::Call("smoothstep", [
          @TypeGpu.Expr::Num("-0.05"),
          @TypeGpu.Expr::Num("0.05"),
          @TypeGpu.Expr::Var("d"),
        ]),
      ),
      @TypeGpu.Stmt::Let(
        "warm_lab",
        false,
        @TypeGpu.Expr::Call("vec3f", [
          @TypeGpu.Expr::Num("0.78"),
          @TypeGpu.Expr::Num("0.14"),
          @TypeGpu.Expr::Num("0.09"),
        ]),
      ),
      @TypeGpu.Stmt::Let(
        "cool_lab",
        false,
        @TypeGpu.Expr::Call("vec3f", [
          @TypeGpu.Expr::Num("0.28"),
          @TypeGpu.Expr::Num("-0.03"),
          @TypeGpu.Expr::Num("-0.09"),
        ]),
      ),
      @TypeGpu.Stmt::Let(
        "lab",
        false,
        @TypeGpu.Expr::Call("mix", [
          @TypeGpu.Expr::Var("warm_lab"),
          @TypeGpu.Expr::Var("cool_lab"),
          @TypeGpu.Expr::Var("t"),
        ]),
      ),
      @TypeGpu.Stmt::Let(
        "lin",
        false,
        @TypeGpu.Expr::Call("oklab_to_linear_rgb", [@TypeGpu.Expr::Var("lab")]),
      ),
      @TypeGpu.Stmt::Let(
        "toned",
        false,
        @TypeGpu.Expr::Call("aces", [@TypeGpu.Expr::Var("lin")]),
      ),
      @TypeGpu.Stmt::Let(
        "srgb",
        false,
        @TypeGpu.Expr::Call("linear_to_srgb", [@TypeGpu.Expr::Var("toned")]),
      ),
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Call("vec4f", [
            @TypeGpu.Expr::Var("srgb"),
            @TypeGpu.Expr::Num("1.0"),
          ]),
        ),
      ),
    ]),
    deps=[
      @Sdf.sd_disk_fn(),
      @Color.oklab_to_linear_rgb_fn(),
      @Color.aces_fn(),
      @Color.linear_to_srgb_fn(),
    ],
  )

  let dst_tex = root.typed_texture(
    32,
    32,
    @gpu.TextureFormat::RGBA8Unorm,
    usages=@gpu.TEXTURE_USAGE_RENDER_ATTACHMENT | @gpu.TEXTURE_USAGE_COPY_SRC,
    label="m4-sdf-color-dst",
  )
  let desc = @TypeGpu.PipelineDesc::new(vs, fragment=fs)
  root
  .render_handle(desc, label="m4-sdf-color-pipe")
  .draw_once(
    dst_tex.view(),
    clear_color=Some({ r: 0.0, g: 0.0, b: 0.0, a: 1.0, }),
    vertex_count=3U,
  )

  let rgba = dst_tex.raw.read_rgba8()
  assert_eq(rgba.length(), 32 * 32 * 4)

  // Verify center pixel (16, 16) and corner pixel (0, 0) against CPU simulate_module.
  let fs_mods = [
    @Sdf.sd_disk_fn(),
    @Color.oklab_to_linear_rgb_fn(),
    @Color.aces_fn(),
    @Color.linear_to_srgb_fn(),
    fs,
  ]
  for coord in [(16, 16), (0, 0)] {
    let px = coord.0
    let py = coord.1
    let u = (px.to_double() + 0.5) / 32.0
    let v_coord = 1.0 - (py.to_double() + 0.5) / 32.0
    let sim_res = @TypeGpu.simulate_module(fs_mods, "m4_sdf_color_fs", [
      @TypeGpu.SimValue::VecF([u, v_coord]),
    ])
    let sim_rgba = match sim_res {
      @TypeGpu.SimValue::VecF(cs) => cs
      _ => abort("expected VecF from m4_sdf_color_fs")
    }
    let off = (py * 32 + px) * 4
    for c in 0..<3 {
      let gpu_v = rgba[off + c].to_int().to_double() / 255.0
      assert_true((gpu_v - sim_rgba[c]).abs() <= 0.02)
    }
  }
  let center_r = rgba[(16 * 32 + 16) * 4].to_int()
  let corner_r = rgba[0].to_int()
  assert_true(center_r > corner_r + 80)
  assert_eq(device.take_uncaptured_errors(), [])
}

///|
test "m4 live: Sdf JumpFloodRunner computes GPU distance map on Metal" {
  let exec = @GpuLiveTest.new_executor()
  defer exec.destroy()
  let device = @gpu.GpuDevice::new(exec)
  let root = @TypeGpu.Root::new(device)
  defer root.dispose()

  let w = 32
  let h = 32
  let seed_bytes = FixedArray::make(w * h * 4, b'\x00')
  for y in 0..<h {
    for x in 0..<w {
      let dx = x - 16
      let dy = y - 16
      let off = (y * w + x) * 4
      if dx * dx + dy * dy <= 36 {
        seed_bytes[off] = b'\xff'
        seed_bytes[off + 1] = b'\xff'
        seed_bytes[off + 2] = b'\xff'
      }
      seed_bytes[off + 3] = b'\xff'
    }
  }
  let seed_mask = root.typed_texture(
    w,
    h,
    @gpu.TextureFormat::RGBA8Unorm,
    usages=@gpu.TEXTURE_USAGE_TEXTURE_BINDING | @gpu.TEXTURE_USAGE_COPY_DST,
    label="m4-jfa-mask",
  )
  seed_mask.write(seed_bytes.unsafe_reinterpret_as_bytes(), bytes_per_row=128U)

  let runner = @Sdf.JumpFloodRunner::new(root, w, h, label="m4-jfa")
  let dist_buf = runner.run(root, seed_mask)
  let dist_raw = dist_buf.raw.read()
  assert_eq(dist_raw.length(), w * h * 4)

  let center_d = @GpuLiveTest.f32_bits_le(dist_raw, (16 * w + 16) * 4)
  let corner_d = @GpuLiveTest.f32_bits_le(dist_raw, 0)
  let expected_corner = (16.0 * 16.0 + 16.0 * 16.0).sqrt() - 6.0
  assert_true(center_d <= -4.0)
  assert_true((corner_d - expected_corner).abs() <= 2.5)
  assert_eq(device.take_uncaptured_errors(), [])
}

///|
test "shaders live: multi-pass ShaderGraph (Aurora + SdfShape mask + Glass RTT + ACES) on Metal" {
  let exec = @GpuLiveTest.new_executor()
  defer exec.destroy()
  let device = @gpu.GpuDevice::new(exec)
  let root = @TypeGpu.Root::new(device)
  defer root.dispose()

  let aurora_bg = @Shaders.ShaderNode::new("aurora_bg", @Effects.aurora_def())
  let shape_mask = @Shaders.ShaderNode::new(
    "shape_mask",
    @Effects.sdf_shape_def(kind=Circle),
  )
  let glass_root = @Shaders.ShaderNode::new(
    "glass_top",
    @Effects.glass_def(),
    mask_type=Some(@shaders_kit.MaskType::Alpha),
    children=[aurora_bg, shape_mask],
  )
  let opts : @Shaders.ComposeOptions = {
    ..@Shaders.default_compose_options(),
    tone_mapping: @shaders_kit.ToneMappingMode::Aces,
    output_srgb: true,
  }
  let ir = @Shaders.compose_graph([glass_root], options=opts)
  assert_true(ir.rtt_keys.length() >= 2)
  assert_true(ir.passes.length() >= 3)

  let sys_vals = @Shaders.default_system_uniforms()
  sys_vals.time = 1.25
  sys_vals.viewport_w = 32.0
  sys_vals.viewport_h = 32.0
  sys_vals.logical_w = 32.0
  sys_vals.logical_h = 32.0
  sys_vals.aspect = 1.0

  let store = @Shaders.UniformStore::new(
    root,
    ir.uniform_specs[:],
    initial_system=sys_vals,
    label="live-shaders-u",
  )
  let pm = @Shaders.PassManager::new(
    root,
    width=32,
    height=32,
    canvas_format=@gpu.TextureFormat::RGBA8Unorm,
    rtt_format=@gpu.TextureFormat::RGBA8Unorm,
  )
  defer pm.dispose()
  pm.set_composition(ir, store)
  assert_eq(device.take_uncaptured_errors(), [])
  assert_true(pm.pass_count() >= 3)
  assert_true(pm.texture_count() >= 2)

  let dst_tex = root.typed_texture(
    32,
    32,
    @gpu.TextureFormat::RGBA8Unorm,
    usages=@gpu.TEXTURE_USAGE_RENDER_ATTACHMENT | @gpu.TEXTURE_USAGE_COPY_SRC,
    label="live-shaders-dst",
  )
  pm.render(
    dst_tex.view(),
    clear_color=Some({ r: 0.0, g: 0.0, b: 0.0, a: 1.0, }),
  )

  let rgba = dst_tex.raw.read_rgba8()
  assert_eq(rgba.length(), 32 * 32 * 4)
  let mut min_lum = 999
  let mut max_lum = 0
  for i in 0..<(32 * 32) {
    let off = i * 4
    let lum = rgba[off].to_int() +
      rgba[off + 1].to_int() +
      rgba[off + 2].to_int()
    if lum < min_lum {
      min_lum = lum
    }
    if lum > max_lum {
      max_lum = lum
    }
  }
  assert_true(max_lum > min_lum + 10)
  assert_eq(device.take_uncaptured_errors(), [])
}

///|
test "shaders live: SeparableBlurRunner Gaussian H+V compute pass on Metal" {
  let exec = @GpuLiveTest.new_executor()
  defer exec.destroy()
  let device = @gpu.GpuDevice::new(exec)
  let root = @TypeGpu.Root::new(device)
  defer root.dispose()

  let w = 32
  let h = 32
  let src_bytes = FixedArray::make(w * h * 4, b'\x00')
  for y in 0..<h {
    for x in 0..<w {
      let off = (y * w + x) * 4
      if x >= 14 && x < 18 && y >= 14 && y < 18 {
        src_bytes[off] = b'\xff'
        src_bytes[off + 1] = b'\xff'
        src_bytes[off + 2] = b'\xff'
      }
      src_bytes[off + 3] = b'\xff'
    }
  }
  let src_tex = root.typed_texture(
    w,
    h,
    @gpu.TextureFormat::RGBA8Unorm,
    usages=@gpu.TEXTURE_USAGE_TEXTURE_BINDING | @gpu.TEXTURE_USAGE_COPY_DST,
    label="live-blur-src",
  )
  src_tex.write(src_bytes.unsafe_reinterpret_as_bytes(), bytes_per_row=128U)

  let runner = @shaders_kit.SeparableBlurRunner::new(
    root,
    w,
    h,
    half_kernel=12,
    label="live-blur",
  )
  defer runner.dispose()
  let out_tex = runner.run(root, src_tex, radius=4.0)
  let out_tex2 = runner.run(root, src_tex, radius=4.0)
  let rgba = out_tex2.raw.read_rgba8()
  assert_eq(out_tex.width, w)
  assert_eq(rgba.length(), w * h * 4)

  let center_r = rgba[(16 * w + 16) * 4].to_int()
  let near_r = rgba[(16 * w + 19) * 4].to_int()
  let corner_r = rgba[0].to_int()
  assert_true(center_r > 40)
  assert_true(near_r > 5 && near_r < center_r)
  assert_true(corner_r < 5)
  assert_eq(device.take_uncaptured_errors(), [])
}

///|
test "shaders live: asymmetric RTT orientation, scalar uniforms, set_field/flush, resize & dispose on Metal" {
  let exec = @GpuLiveTest.new_executor()
  defer exec.destroy()
  let device = @gpu.GpuDevice::new(exec)
  let root = @TypeGpu.Root::new(device)
  defer root.dispose()

  // Top-half red (y < 0.5 in top-left UV space), bottom-half blue (y >= 0.5).
  let asym_def = @Shaders.ShaderDef::new("AsymSplit", accepts_uv=true, build_fragment=fn(
    ctx,
  ) {
    let is_bottom = @Shaders.gt(@Shaders.prop(ctx.uv, "y"), @Shaders.lit_f(0.5))
    @Shaders.call("select", [
      @Shaders.vec4(
        @Shaders.lit_f(1.0),
        @Shaders.lit_f(0.0),
        @Shaders.lit_f(0.0),
        @Shaders.lit_f(1.0),
      ),
      @Shaders.vec4(
        @Shaders.lit_f(0.0),
        @Shaders.lit_f(0.0),
        @Shaders.lit_f(1.0),
        @Shaders.lit_f(1.0),
      ),
      is_bottom,
    ])
  })
  // Chain through scalar-uniform RTT blur (radius=0) and scalar-uniform vignette (intensity=0).
  let src_node = @Shaders.ShaderNode::new("asym_src", asym_def)
  let blur_node = @Shaders.ShaderNode::new(
    "fx_blur",
    @Effects.blur_def(),
    uniform_values=Map([("radius", @TypeGpu.Value::ScalarF(0.0))]),
    children=[src_node],
  )
  let vig_node = @Shaders.ShaderNode::new(
    "fx_vig",
    @Effects.vignette_def(),
    uniform_values=Map([
      ("radius", @TypeGpu.Value::ScalarF(0.8)),
      ("intensity", @TypeGpu.Value::ScalarF(0.0)),
    ]),
    children=[blur_node],
  )
  let ir = @Shaders.compose_graph([vig_node])
  assert_eq(ir.rtt_keys.length(), 1)
  assert_eq(ir.passes.length(), 2)

  let sys_vals = @Shaders.default_system_uniforms()
  sys_vals.viewport_w = 32.0
  sys_vals.viewport_h = 32.0
  sys_vals.logical_w = 32.0
  sys_vals.logical_h = 32.0
  sys_vals.aspect = 1.0

  let store = @Shaders.UniformStore::new(
    root,
    ir.uniform_specs[:],
    initial_system=sys_vals,
    label="live-asym-u",
  )
  let pm = @Shaders.PassManager::new(
    root,
    width=32,
    height=32,
    canvas_format=@gpu.TextureFormat::RGBA8Unorm,
    rtt_format=@gpu.TextureFormat::RGBA8Unorm,
  )
  defer pm.dispose()
  pm.set_composition(ir, store)
  assert_eq(device.take_uncaptured_errors(), [])

  let dst32 = root.typed_texture(
    32,
    32,
    @gpu.TextureFormat::RGBA8Unorm,
    usages=@gpu.TEXTURE_USAGE_RENDER_ATTACHMENT | @gpu.TEXTURE_USAGE_COPY_SRC,
    label="live-asym-dst32",
  )
  pm.render(dst32.view(), clear_color=Some({ r: 0.0, g: 0.0, b: 0.0, a: 1.0, }))
  let rgba0 = dst32.raw.read_rgba8()
  assert_eq(rgba0.length(), 32 * 32 * 4)
  // Row 2 must stay RED and Row 29 must stay BLUE across RTT boundary (flip_y=true default).
  let top_off = (2 * 32 + 16) * 4
  let bot_off = (29 * 32 + 16) * 4
  assert_true(rgba0[top_off].to_int() > 200 && rgba0[top_off + 2].to_int() < 30)
  assert_true(rgba0[bot_off + 2].to_int() > 200 && rgba0[bot_off].to_int() < 30)
  let corner_before = rgba0[0].to_int()

  // Update scalar-only node uniforms via set_field + flush and verify corner darkens cleanly.
  store.set_field("fx_vig", "radius", @TypeGpu.Value::ScalarF(1.0))
  store.set_field("fx_vig", "intensity", @TypeGpu.Value::ScalarF(1.0))
  assert_true(store.is_dirty())
  store.flush()
  pm.render(dst32.view(), clear_color=Some({ r: 0.0, g: 0.0, b: 0.0, a: 1.0, }))
  let rgba1 = dst32.raw.read_rgba8()
  let corner_after = rgba1[0].to_int()
  assert_true(corner_before > 200)
  assert_true(corner_after < corner_before - 100)

  // Resize RTT targets to 16x16 and verify clean orientation + dispose.
  assert_true(pm.resize(16, 16))
  let dst16 = root.typed_texture(
    16,
    16,
    @gpu.TextureFormat::RGBA8Unorm,
    usages=@gpu.TEXTURE_USAGE_RENDER_ATTACHMENT | @gpu.TEXTURE_USAGE_COPY_SRC,
    label="live-asym-dst16",
  )
  pm.render(dst16.view(), clear_color=Some({ r: 0.0, g: 0.0, b: 0.0, a: 1.0, }))
  let rgba16 = dst16.raw.read_rgba8()
  let top16 = (6 * 16 + 8) * 4
  let bot16 = (9 * 16 + 8) * 4
  assert_true(
    rgba16[top16].to_int() > 200 &&
    rgba16[top16 + 2].to_int() < 30 &&
    rgba16[bot16 + 2].to_int() > 200 &&
    rgba16[bot16].to_int() < 30 &&
    rgba16[0].to_int() < 30,
  )
  assert_eq(device.take_uncaptured_errors(), [])
}
