///|
/// GPU Jump Flood Algorithm (JFA) compute kernels and pipeline runner for
/// exact 2D signed/unsigned Euclidean distance field generation from a seed
/// `TypedTexture` (`RGBA8Unorm`, red channel > 0.5 marks interior seeds).

///|
/// Compute kernel `jfa_init_seeds` (8x8 workgroup): reads `seed_mask`
/// (`texture_2d<f32>`) and initializes `seeds` (`array<vec4i>`) per pixel
/// `(best_in_x, best_in_y, best_out_x, best_out_y)` with invalid sentinel `-1`.
pub fn jfa_init_seeds_fn() -> @TypeGpu.GpuFn {
  let gid = v("gid")
  let size = v("size")
  @TypeGpu.GpuFn::new(
    "jfa_init_seeds",
    params=[{ name: "gid", ty: @TypeGpu.WgslType::Vec3u, }],
    param_attrs=[
      {
        location: None,
        builtin: Some("global_invocation_id"),
        interpolate: None,
      },
    ],
    entry=@TypeGpu.EntryKind::Compute(8, 8, 1),
    as_entry=true,
    bindings=[
      {
        group: 0U,
        binding: 0U,
        name: "seed_mask",
        kind: @TypeGpu.BindingKind::Texture(@TypeGpu.WgslType::Texture2d),
      },
      {
        group: 0U,
        binding: 1U,
        name: "seeds",
        kind: @TypeGpu.BindingKind::StorageReadWrite(@TypeGpu.WgslType::Vec4i),
      },
    ],
    body=@TypeGpu.Stmt::Block([
      let_("size", call("textureDimensions", [v("seed_mask")])),
      @TypeGpu.Stmt::If(
        @TypeGpu.Expr::Log(
          @TypeGpu.LogOp::Or,
          @TypeGpu.Expr::Bin(
            @TypeGpu.BinOp::GtEq,
            mem(gid, "x"),
            mem(size, "x"),
          ),
          @TypeGpu.Expr::Bin(
            @TypeGpu.BinOp::GtEq,
            mem(gid, "y"),
            mem(size, "y"),
          ),
        ),
        @TypeGpu.Stmt::Block([@TypeGpu.Stmt::Return(None)]),
        None,
      ),
      let_(
        "px",
        call("vec2i", [
          call("i32", [mem(gid, "x")]),
          call("i32", [mem(gid, "y")]),
        ]),
      ),
      let_(
        "mask_val",
        mem(call("textureLoad", [v("seed_mask"), v("px"), num("0")]), "x"),
      ),
      let_("lin_idx", add(mul(mem(gid, "y"), mem(size, "x")), mem(gid, "x"))),
      let_("invalid", num("-1")),
      let_("sx", mem(v("px"), "x")),
      let_("sy", mem(v("px"), "y")),
      @TypeGpu.Stmt::If(
        @TypeGpu.Expr::Bin(@TypeGpu.BinOp::Gt, v("mask_val"), num("0.5")),
        @TypeGpu.Stmt::Block([
          @TypeGpu.Stmt::Assign(
            @TypeGpu.Expr::Index(v("seeds"), v("lin_idx")),
            "=",
            call("vec4i", [v("sx"), v("sy"), v("invalid"), v("invalid")]),
          ),
        ]),
        Some(
          @TypeGpu.Stmt::Block([
            @TypeGpu.Stmt::Assign(
              @TypeGpu.Expr::Index(v("seeds"), v("lin_idx")),
              "=",
              call("vec4i", [v("invalid"), v("invalid"), v("sx"), v("sy")]),
            ),
          ]),
        ),
      ),
    ]),
  )
}

///|
/// Compute kernel `jfa_step` (8x8 workgroup): evaluates 3x3 neighbors at stride
/// `jfa_params.z` (`jfa_params = vec4u(width, height, radius, 0)`) from `src_seeds`
/// into `dst_seeds`, keeping closest interior and exterior seed coordinates.
pub fn jfa_step_fn() -> @TypeGpu.GpuFn {
  let gid = v("gid")
  let w = mem(v("jfa_params"), "x")
  let h = mem(v("jfa_params"), "y")
  let radius = mem(v("jfa_params"), "z")
  let px = v("px")
  let py = v("py")
  @TypeGpu.GpuFn::new(
    "jfa_step",
    params=[{ name: "gid", ty: @TypeGpu.WgslType::Vec3u, }],
    param_attrs=[
      {
        location: None,
        builtin: Some("global_invocation_id"),
        interpolate: None,
      },
    ],
    entry=@TypeGpu.EntryKind::Compute(8, 8, 1),
    as_entry=true,
    bindings=[
      {
        group: 0U,
        binding: 0U,
        name: "src_seeds",
        kind: @TypeGpu.BindingKind::StorageRead(@TypeGpu.WgslType::Vec4i),
      },
      {
        group: 0U,
        binding: 1U,
        name: "dst_seeds",
        kind: @TypeGpu.BindingKind::StorageReadWrite(@TypeGpu.WgslType::Vec4i),
      },
      {
        group: 0U,
        binding: 2U,
        name: "jfa_params",
        kind: @TypeGpu.BindingKind::Uniform(@TypeGpu.WgslType::Vec4u),
      },
    ],
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::If(
        @TypeGpu.Expr::Log(
          @TypeGpu.LogOp::Or,
          @TypeGpu.Expr::Bin(@TypeGpu.BinOp::GtEq, mem(gid, "x"), w),
          @TypeGpu.Expr::Bin(@TypeGpu.BinOp::GtEq, mem(gid, "y"), h),
        ),
        @TypeGpu.Stmt::Block([@TypeGpu.Stmt::Return(None)]),
        None,
      ),
      let_("px", call("i32", [mem(gid, "x")])),
      let_("py", call("i32", [mem(gid, "y")])),
      let_("iw", call("i32", [w])),
      let_("ih", call("i32", [h])),
      let_("step", call("i32", [radius])),
      mut_("best_in_x", num("-1")),
      mut_("best_in_y", num("-1")),
      mut_("best_out_x", num("-1")),
      mut_("best_out_y", num("-1")),
      mut_("best_in_d2", num("2147483647")),
      mut_("best_out_d2", num("2147483647")),
      @TypeGpu.Stmt::For(
        mut_("dy", num("-1")),
        @TypeGpu.Expr::Bin(@TypeGpu.BinOp::LtEq, v("dy"), num("1")),
        @TypeGpu.Stmt::Assign(v("dy"), "+=", num("1")),
        @TypeGpu.Stmt::Block([
          @TypeGpu.Stmt::For(
            mut_("dx", num("-1")),
            @TypeGpu.Expr::Bin(@TypeGpu.BinOp::LtEq, v("dx"), num("1")),
            @TypeGpu.Stmt::Assign(v("dx"), "+=", num("1")),
            @TypeGpu.Stmt::Block([
              let_("nx", add(px, mul(v("dx"), v("step")))),
              let_("ny", add(py, mul(v("dy"), v("step")))),
              @TypeGpu.Stmt::If(
                @TypeGpu.Expr::Log(
                  @TypeGpu.LogOp::And,
                  @TypeGpu.Expr::Log(
                    @TypeGpu.LogOp::And,
                    @TypeGpu.Expr::Bin(@TypeGpu.BinOp::GtEq, v("nx"), num("0")),
                    @TypeGpu.Expr::Bin(@TypeGpu.BinOp::Lt, v("nx"), v("iw")),
                  ),
                  @TypeGpu.Expr::Log(
                    @TypeGpu.LogOp::And,
                    @TypeGpu.Expr::Bin(@TypeGpu.BinOp::GtEq, v("ny"), num("0")),
                    @TypeGpu.Expr::Bin(@TypeGpu.BinOp::Lt, v("ny"), v("ih")),
                  ),
                ),
                @TypeGpu.Stmt::Block([
                  let_(
                    "s",
                    @TypeGpu.Expr::Index(
                      v("src_seeds"),
                      add(mul(v("ny"), v("iw")), v("nx")),
                    ),
                  ),
                  @TypeGpu.Stmt::If(
                    @TypeGpu.Expr::Bin(
                      @TypeGpu.BinOp::GtEq,
                      mem(v("s"), "x"),
                      num("0"),
                    ),
                    @TypeGpu.Stmt::Block([
                      let_("ddx", sub(px, mem(v("s"), "x"))),
                      let_("ddy", sub(py, mem(v("s"), "y"))),
                      let_(
                        "d2",
                        add(mul(v("ddx"), v("ddx")), mul(v("ddy"), v("ddy"))),
                      ),
                      @TypeGpu.Stmt::If(
                        @TypeGpu.Expr::Bin(
                          @TypeGpu.BinOp::Lt,
                          v("d2"),
                          v("best_in_d2"),
                        ),
                        @TypeGpu.Stmt::Block([
                          @TypeGpu.Stmt::Assign(v("best_in_d2"), "=", v("d2")),
                          @TypeGpu.Stmt::Assign(
                            v("best_in_x"),
                            "=",
                            mem(v("s"), "x"),
                          ),
                          @TypeGpu.Stmt::Assign(
                            v("best_in_y"),
                            "=",
                            mem(v("s"), "y"),
                          ),
                        ]),
                        None,
                      ),
                    ]),
                    None,
                  ),
                  @TypeGpu.Stmt::If(
                    @TypeGpu.Expr::Bin(
                      @TypeGpu.BinOp::GtEq,
                      mem(v("s"), "z"),
                      num("0"),
                    ),
                    @TypeGpu.Stmt::Block([
                      let_("odx", sub(px, mem(v("s"), "z"))),
                      let_("ody", sub(py, mem(v("s"), "w"))),
                      let_(
                        "od2",
                        add(mul(v("odx"), v("odx")), mul(v("ody"), v("ody"))),
                      ),
                      @TypeGpu.Stmt::If(
                        @TypeGpu.Expr::Bin(
                          @TypeGpu.BinOp::Lt,
                          v("od2"),
                          v("best_out_d2"),
                        ),
                        @TypeGpu.Stmt::Block([
                          @TypeGpu.Stmt::Assign(v("best_out_d2"), "=", v("od2")),
                          @TypeGpu.Stmt::Assign(
                            v("best_out_x"),
                            "=",
                            mem(v("s"), "z"),
                          ),
                          @TypeGpu.Stmt::Assign(
                            v("best_out_y"),
                            "=",
                            mem(v("s"), "w"),
                          ),
                        ]),
                        None,
                      ),
                    ]),
                    None,
                  ),
                ]),
                None,
              ),
            ]),
          ),
        ]),
      ),
      @TypeGpu.Stmt::Assign(
        @TypeGpu.Expr::Index(v("dst_seeds"), add(mul(py, v("iw")), px)),
        "=",
        call("vec4i", [
          v("best_in_x"),
          v("best_in_y"),
          v("best_out_x"),
          v("best_out_y"),
        ]),
      ),
    ]),
  )
}

///|
/// Compute kernel `jfa_distance` (8x8 workgroup): converts converged `seeds`
/// into unsigned normalized distance in `out_sdf` (`rgba8unorm`, `write_only`)
/// and signed pixel distance into `out_dist` (`array<f32>`), dividing texture
/// output by `max(width, height)` for visualization and `RGBA8Unorm` readback.
pub fn jfa_distance_fn() -> @TypeGpu.GpuFn {
  let gid = v("gid")
  let size = v("size")
  let px = call("f32", [mem(gid, "x")])
  let py = call("f32", [mem(gid, "y")])
  let dist_to = fn(sx : @TypeGpu.Expr, sy : @TypeGpu.Expr) -> @TypeGpu.Expr {
    call("length", [
      sub(
        call("vec2f", [px, py]),
        call("vec2f", [call("f32", [sx]), call("f32", [sy])]),
      ),
    ])
  }
  @TypeGpu.GpuFn::new(
    "jfa_distance",
    params=[{ name: "gid", ty: @TypeGpu.WgslType::Vec3u, }],
    param_attrs=[
      {
        location: None,
        builtin: Some("global_invocation_id"),
        interpolate: None,
      },
    ],
    entry=@TypeGpu.EntryKind::Compute(8, 8, 1),
    as_entry=true,
    bindings=[
      {
        group: 0U,
        binding: 0U,
        name: "seeds",
        kind: @TypeGpu.BindingKind::StorageRead(@TypeGpu.WgslType::Vec4i),
      },
      {
        group: 0U,
        binding: 1U,
        name: "out_sdf",
        kind: @TypeGpu.BindingKind::StorageTexture("rgba8unorm", "write"),
      },
      {
        group: 0U,
        binding: 2U,
        name: "out_dist",
        kind: @TypeGpu.BindingKind::StorageReadWrite(@TypeGpu.WgslType::F32),
      },
    ],
    body=@TypeGpu.Stmt::Block([
      let_("size", call("textureDimensions", [v("out_sdf")])),
      @TypeGpu.Stmt::If(
        @TypeGpu.Expr::Log(
          @TypeGpu.LogOp::Or,
          @TypeGpu.Expr::Bin(
            @TypeGpu.BinOp::GtEq,
            mem(gid, "x"),
            mem(size, "x"),
          ),
          @TypeGpu.Expr::Bin(
            @TypeGpu.BinOp::GtEq,
            mem(gid, "y"),
            mem(size, "y"),
          ),
        ),
        @TypeGpu.Stmt::Block([@TypeGpu.Stmt::Return(None)]),
        None,
      ),
      let_("lin_idx", add(mul(mem(gid, "y"), mem(size, "x")), mem(gid, "x"))),
      let_("s", @TypeGpu.Expr::Index(v("seeds"), v("lin_idx"))),
      mut_("d_in", num("3.40282346e38")),
      mut_("d_out", num("3.40282346e38")),
      @TypeGpu.Stmt::If(
        @TypeGpu.Expr::Bin(@TypeGpu.BinOp::GtEq, mem(v("s"), "x"), num("0")),
        @TypeGpu.Stmt::Block([
          @TypeGpu.Stmt::Assign(
            v("d_in"),
            "=",
            dist_to(mem(v("s"), "x"), mem(v("s"), "y")),
          ),
        ]),
        None,
      ),
      @TypeGpu.Stmt::If(
        @TypeGpu.Expr::Bin(@TypeGpu.BinOp::GtEq, mem(v("s"), "z"), num("0")),
        @TypeGpu.Stmt::Block([
          @TypeGpu.Stmt::Assign(
            v("d_out"),
            "=",
            dist_to(mem(v("s"), "z"), mem(v("s"), "w")),
          ),
        ]),
        None,
      ),
      // Positive outside seed region, negative inside seed region.
      let_("signed_d", sub(v("d_in"), v("d_out"))),
      @TypeGpu.Stmt::Assign(
        @TypeGpu.Expr::Index(v("out_dist"), v("lin_idx")),
        "=",
        v("signed_d"),
      ),
      let_(
        "max_dim",
        call("f32", [call("max", [mem(size, "x"), mem(size, "y")])]),
      ),
      let_(
        "norm_d",
        call("saturate", [
          div(call("max", [v("signed_d"), num("0.0")]), v("max_dim")),
        ]),
      ),
      let_(
        "coord",
        call("vec2i", [
          call("i32", [mem(gid, "x")]),
          call("i32", [mem(gid, "y")]),
        ]),
      ),
      @TypeGpu.Stmt::ExprStmt(
        call("textureStore", [
          v("out_sdf"),
          v("coord"),
          call("vec4f", [v("norm_d"), v("norm_d"), v("norm_d"), num("1.0")]),
        ]),
      ),
    ]),
  )
}

///|
/// Self-contained Jump Flood Algorithm pipeline set over two ping-pong
/// `TypedBuffer`s and a normalized `RGBA8Unorm` `TypedTexture` distance map.
pub struct JumpFloodRunner {
  width : Int32
  height : Int32
  ping : @TypeGpu.TypedBuffer
  pong : @TypeGpu.TypedBuffer
  params : @TypeGpu.TypedBuffer
  out_dist : @TypeGpu.TypedBuffer
  out_tex : @TypeGpu.TypedTexture
  priv init_pipe : @TypeGpu.ComputePipelineHandle
  priv step_pipe : @TypeGpu.ComputePipelineHandle
  priv dist_pipe : @TypeGpu.ComputePipelineHandle
  priv step_bg_ping_to_pong : @gpu.GpuBindGroup
  priv step_bg_pong_to_ping : @gpu.GpuBindGroup
  priv dist_bg_ping : @gpu.GpuBindGroup
  priv dist_bg_pong : @gpu.GpuBindGroup
}

///|
/// Allocate all JFA ping-pong storage buffers, output distance buffer/texture,
/// cached bind groups, and compute pipelines tracked on `root` for
/// `width x height` pixels.
pub fn JumpFloodRunner::new(
  root : @TypeGpu.Root,
  width : Int32,
  height : Int32,
  label~ : String = "jfa",
) -> JumpFloodRunner raise @gpu.GpuError {
  let w = width.max(1)
  let h = height.max(1)
  let count = w * h
  let seed_layout = @TypeGpu.Layout::ArrayOf(@TypeGpu.Layout::Vec4i, count)
  let ping = root.typed_storage(seed_layout, label=label + "-ping")
  let pong = root.typed_storage(seed_layout, label=label + "-pong")
  let params = root.typed_uniform(
    @TypeGpu.Layout::Vec4u,
    initial=Some(
      @TypeGpu.Value::VecOf([w.to_double(), h.to_double(), 1.0, 0.0]),
    ),
    label=label + "-params",
  )
  let out_dist = root.typed_storage(
    @TypeGpu.Layout::ArrayOf(@TypeGpu.Layout::F32, count),
    label=label + "-dist",
  )
  let out_tex = root.typed_texture(
    w,
    h,
    @gpu.TextureFormat::RGBA8Unorm,
    usages=@gpu.TEXTURE_USAGE_STORAGE_BINDING |
      @gpu.TEXTURE_USAGE_COPY_SRC |
      @gpu.TEXTURE_USAGE_TEXTURE_BINDING,
    label=label + "-tex",
  )
  let out_view = out_tex.view()
  let init_pipe = root.compute_handle(
    jfa_init_seeds_fn(),
    label=label + "-init",
  )
  let step_pipe = root.compute_handle(jfa_step_fn(), label=label + "-step")
  let dist_pipe = root.compute_handle(jfa_distance_fn(), label=label + "-dist")
  let step_bg_ping_to_pong = root.bind_group(
    step_pipe.layouts[0],
    [
      ("src_seeds", ping.as_binding()),
      ("dst_seeds", pong.as_binding()),
      ("jfa_params", params.as_binding()),
    ],
    label=label + "-step-p2p",
  )
  let step_bg_pong_to_ping = root.bind_group(
    step_pipe.layouts[0],
    [
      ("src_seeds", pong.as_binding()),
      ("dst_seeds", ping.as_binding()),
      ("jfa_params", params.as_binding()),
    ],
    label=label + "-step-p2p2",
  )
  let dist_bg_ping = root.bind_group(
    dist_pipe.layouts[0],
    [
      ("seeds", ping.as_binding()),
      ("out_sdf", out_view.as_binding()),
      ("out_dist", out_dist.as_binding()),
    ],
    label=label + "-dist-ping",
  )
  let dist_bg_pong = root.bind_group(
    dist_pipe.layouts[0],
    [
      ("seeds", pong.as_binding()),
      ("out_sdf", out_view.as_binding()),
      ("out_dist", out_dist.as_binding()),
    ],
    label=label + "-dist-pong",
  )
  {
    width: w,
    height: h,
    ping,
    pong,
    params,
    out_dist,
    out_tex,
    init_pipe,
    step_pipe,
    dist_pipe,
    step_bg_ping_to_pong,
    step_bg_pong_to_ping,
    dist_bg_ping,
    dist_bg_pong,
  }
}

///|
/// Execute JFA (`init_seeds`, power-of-two `step(radius)` passes down to `1`,
/// and `distance` extraction) on `seed_mask` and return `self.out_dist`.
pub fn JumpFloodRunner::run(
  self : JumpFloodRunner,
  root : @TypeGpu.Root,
  seed_mask : @TypeGpu.TypedTexture,
) -> @TypeGpu.TypedBuffer raise @gpu.GpuError {
  if seed_mask.width != self.width || seed_mask.height != self.height {
    abort(
      "Sdf JumpFloodRunner::run: seed_mask dimensions (\{seed_mask.width}x\{seed_mask.height}) != runner (\{self.width}x\{self.height})",
    )
  }
  let wg_x = ((self.width + 7) / 8).reinterpret_as_uint()
  let wg_y = ((self.height + 7) / 8).reinterpret_as_uint()
  let mask_view = seed_mask.view()

  ignore(
    self.init_pipe
    .with_named_group(root, self.init_pipe.layouts[0], [
      ("seed_mask", mask_view.as_binding()),
      ("seeds", self.ping.as_binding()),
    ])
    .dispatch_workgroups(wg_x, y=wg_y),
  )

  let max_dim = self.width.max(self.height)
  let mut radius = 1
  while radius * 2 < max_dim {
    radius *= 2
  }
  let mut src_is_ping = true
  while radius >= 1 {
    self.params.write(
      @TypeGpu.Value::VecOf([
        self.width.to_double(),
        self.height.to_double(),
        radius.to_double(),
        0.0,
      ]),
    )
    let step_bg = if src_is_ping {
      self.step_bg_ping_to_pong
    } else {
      self.step_bg_pong_to_ping
    }
    ignore(
      self.step_pipe
      .with_bind_group(0U, step_bg)
      .dispatch_workgroups(wg_x, y=wg_y),
    )
    src_is_ping = !src_is_ping
    radius /= 2
  }

  let dist_bg = if src_is_ping { self.dist_bg_ping } else { self.dist_bg_pong }
  ignore(
    self.dist_pipe
    .with_bind_group(0U, dist_bg)
    .dispatch_workgroups(wg_x, y=wg_y),
  )
  self.out_dist
}
