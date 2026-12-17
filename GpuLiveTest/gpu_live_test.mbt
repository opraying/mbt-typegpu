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
