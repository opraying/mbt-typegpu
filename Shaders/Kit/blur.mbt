///|
/// Separable 2-pass Gaussian compute blur kernels (`blur_h_compute_fn`,
/// `blur_v_compute_fn`), Gaussian weight builders (`build_fixed_weights`,
/// `build_truncated_weights`), and the self-contained `SeparableBlurRunner`.

///|
fn bl_v(name : String) -> @TypeGpu.Expr {
  @TypeGpu.Expr::Var(name)
}

///|
fn bl_num(lit : String) -> @TypeGpu.Expr {
  @TypeGpu.Expr::Num(lit)
}

///|
fn bl_add(a : @TypeGpu.Expr, b : @TypeGpu.Expr) -> @TypeGpu.Expr {
  @TypeGpu.Expr::Bin(@TypeGpu.BinOp::Add, a, b)
}

///|
fn bl_sub(a : @TypeGpu.Expr, b : @TypeGpu.Expr) -> @TypeGpu.Expr {
  @TypeGpu.Expr::Bin(@TypeGpu.BinOp::Sub, a, b)
}

///|
fn bl_mul(a : @TypeGpu.Expr, b : @TypeGpu.Expr) -> @TypeGpu.Expr {
  @TypeGpu.Expr::Bin(@TypeGpu.BinOp::Mul, a, b)
}

///|
fn bl_div(a : @TypeGpu.Expr, b : @TypeGpu.Expr) -> @TypeGpu.Expr {
  @TypeGpu.Expr::Bin(@TypeGpu.BinOp::Div, a, b)
}

///|
fn bl_neg(e : @TypeGpu.Expr) -> @TypeGpu.Expr {
  @TypeGpu.Expr::Un(@TypeGpu.UnOp::Neg, e)
}

///|
fn bl_call(name : String, args : Array[@TypeGpu.Expr]) -> @TypeGpu.Expr {
  @TypeGpu.Expr::Call(name, args)
}

///|
fn bl_mem(obj : @TypeGpu.Expr, prop : String) -> @TypeGpu.Expr {
  @TypeGpu.Expr::Member(obj, prop)
}

///|
fn bl_idx(obj : @TypeGpu.Expr, index : @TypeGpu.Expr) -> @TypeGpu.Expr {
  @TypeGpu.Expr::Index(obj, index)
}

///|
fn bl_let(name : String, init : @TypeGpu.Expr) -> @TypeGpu.Stmt {
  @TypeGpu.Stmt::Let(name, false, init)
}

///|
fn bl_mut(name : String, init : @TypeGpu.Expr) -> @TypeGpu.Stmt {
  @TypeGpu.Stmt::Let(name, true, init)
}

///|
/// Build symmetric normalized Gaussian weights over `[-hk, +hk]` where
/// `hk = half_kernel.max(1)` (returned array length `2 * hk + 1`, sum `1.0`).
pub fn build_fixed_weights(half_kernel : Int32) -> Array[Double] {
  let hk = half_kernel.max(1)
  let size = hk * 2 + 1
  let sigma = hk.to_double() / 3.0
  let denom = 2.0 * sigma * sigma
  let weights : Array[Double] = Array(capacity=size)
  let mut sum = 0.0
  for i = -hk; i <= hk; i = i + 1 {
    let fi = i.to_double()
    let w = @math.exp(-(fi * fi) / denom)
    weights.push(w)
    sum += w
  }
  for idx in 0..<size {
    weights[idx] = weights[idx] / sum
  }
  weights
}

///|
/// Compute the active half-kernel radius for `radius` clamped to
/// `[0, half_kernel.max(1)]`. Radii `<= 0.5` collapse to `0` (single-tap
/// passthrough).
pub fn blur_active_half(radius : Double, half_kernel~ : Int32 = 24) -> Int32 {
  let hk = half_kernel.max(1)
  if radius <= 0.5 {
    0
  } else {
    (radius * 1.5).ceil().to_int().max(1).min(hk)
  }
}

///|
/// Build truncated and renormalized Gaussian weights of length
/// `2 * half_kernel.max(1) + 1` summing to `1.0`. Taps outside `active_half`
/// (`clamp(ceil(radius * 1.5), 1, hk)`) are zero-padded; `radius <= 0.5`
/// produces a center-only unit impulse `[0, ..., 1.0, ..., 0]`.
pub fn build_truncated_weights(
  radius : Double,
  half_kernel~ : Int32 = 24,
) -> Array[Double] {
  let hk = half_kernel.max(1)
  let size = hk * 2 + 1
  let weights = Array::make(size, 0.0)
  if radius <= 0.5 {
    weights[hk] = 1.0
    return weights
  }
  let ah = blur_active_half(radius, half_kernel=hk)
  let sigma = (radius * 0.5).max(0.001)
  let denom = 2.0 * sigma * sigma
  let mut total = 0.0
  for i = -ah; i <= ah; i = i + 1 {
    let fi = i.to_double()
    let w = @math.exp(-(fi * fi) / denom)
    weights[i + hk] = w
    total += w
  }
  if total > 0.0 {
    for idx in 0..<size {
      weights[idx] = weights[idx] / total
    }
  } else {
    weights[hk] = 1.0
  }
  weights
}

///|
fn make_separable_blur_compute_fn(
  name : String,
  is_vertical : Bool,
) -> @TypeGpu.GpuFn {
  let gid = bl_v("gid")
  let size = bl_v("size")
  let src_dims = bl_v("src_dims")
  let params = bl_v("blur_params")
  let sample_coord_expr = if is_vertical {
    let sy = bl_call("clamp", [
      bl_add(bl_v("cy_i"), bl_v("off")),
      bl_num("0"),
      bl_v("max_y"),
    ])
    bl_call("vec2i", [bl_v("cx_i"), sy])
  } else {
    let sx = bl_call("clamp", [
      bl_add(bl_v("cx_i"), bl_v("off")),
      bl_num("0"),
      bl_v("max_x"),
    ])
    bl_call("vec2i", [sx, bl_v("cy_i")])
  }
  @TypeGpu.GpuFn::new(
    name,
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
        name: "src_tex",
        kind: @TypeGpu.BindingKind::Texture(@TypeGpu.WgslType::Texture2d),
      },
      {
        group: 0U,
        binding: 1U,
        name: "out_tex",
        kind: @TypeGpu.BindingKind::StorageTexture("rgba8unorm", "write"),
      },
      {
        group: 0U,
        binding: 2U,
        name: "weights",
        kind: @TypeGpu.BindingKind::StorageRead(@TypeGpu.WgslType::F32),
      },
      {
        group: 0U,
        binding: 3U,
        name: "blur_params",
        kind: @TypeGpu.BindingKind::Uniform(@TypeGpu.WgslType::Vec4f),
      },
    ],
    body=@TypeGpu.Stmt::Block([
      bl_let("size", bl_call("textureDimensions", [bl_v("out_tex")])),
      @TypeGpu.Stmt::If(
        @TypeGpu.Expr::Log(
          @TypeGpu.LogOp::Or,
          @TypeGpu.Expr::Bin(
            @TypeGpu.BinOp::GtEq,
            bl_mem(gid, "x"),
            bl_mem(size, "x"),
          ),
          @TypeGpu.Expr::Bin(
            @TypeGpu.BinOp::GtEq,
            bl_mem(gid, "y"),
            bl_mem(size, "y"),
          ),
        ),
        @TypeGpu.Stmt::Block([@TypeGpu.Stmt::Return(None)]),
        None,
      ),
      bl_let("src_dims", bl_call("textureDimensions", [bl_v("src_tex")])),
      bl_let("in_w", bl_call("f32", [bl_mem(src_dims, "x")])),
      bl_let("in_h", bl_call("f32", [bl_mem(src_dims, "y")])),
      bl_let(
        "max_x",
        bl_call("max", [
          bl_sub(bl_call("i32", [bl_v("in_w")]), bl_num("1")),
          bl_num("0"),
        ]),
      ),
      bl_let(
        "max_y",
        bl_call("max", [
          bl_sub(bl_call("i32", [bl_v("in_h")]), bl_num("1")),
          bl_num("0"),
        ]),
      ),
      bl_let(
        "len_i",
        bl_call("i32", [bl_call("arrayLength", [bl_v("weights")])]),
      ),
      bl_let("half_k", bl_div(bl_sub(bl_v("len_i"), bl_num("1")), bl_num("2"))),
      bl_let(
        "raw_ah",
        bl_call("i32", [bl_call("round", [bl_mem(params, "x")])]),
      ),
      bl_let(
        "ah",
        bl_call("min", [
          bl_call("max", [bl_v("raw_ah"), bl_num("0")]),
          bl_v("half_k"),
        ]),
      ),
      bl_let(
        "r_scale",
        bl_call("select", [
          bl_num("1.0"),
          bl_mem(params, "w"),
          @TypeGpu.Expr::Bin(
            @TypeGpu.BinOp::Gt,
            bl_mem(params, "w"),
            bl_num("0.0"),
          ),
        ]),
      ),
      bl_let(
        "cx_f",
        bl_sub(
          bl_div(
            bl_mul(
              bl_add(bl_call("f32", [bl_mem(gid, "x")]), bl_num("0.5")),
              bl_v("in_w"),
            ),
            bl_call("f32", [bl_mem(size, "x")]),
          ),
          bl_num("0.5"),
        ),
      ),
      bl_let(
        "cy_f",
        bl_sub(
          bl_div(
            bl_mul(
              bl_add(bl_call("f32", [bl_mem(gid, "y")]), bl_num("0.5")),
              bl_v("in_h"),
            ),
            bl_call("f32", [bl_mem(size, "y")]),
          ),
          bl_num("0.5"),
        ),
      ),
      bl_let(
        "cx_i",
        bl_call("clamp", [
          bl_call("i32", [bl_call("round", [bl_v("cx_f")])]),
          bl_num("0"),
          bl_v("max_x"),
        ]),
      ),
      bl_let(
        "cy_i",
        bl_call("clamp", [
          bl_call("i32", [bl_call("round", [bl_v("cy_f")])]),
          bl_num("0"),
          bl_v("max_y"),
        ]),
      ),
      bl_mut(
        "acc",
        bl_call("vec4f", [
          bl_num("0.0"),
          bl_num("0.0"),
          bl_num("0.0"),
          bl_num("0.0"),
        ]),
      ),
      @TypeGpu.Stmt::For(
        bl_mut("k", bl_neg(bl_v("ah"))),
        @TypeGpu.Expr::Bin(@TypeGpu.BinOp::LtEq, bl_v("k"), bl_v("ah")),
        @TypeGpu.Stmt::Assign(bl_v("k"), "+=", bl_num("1")),
        @TypeGpu.Stmt::Block([
          bl_let(
            "off",
            bl_call("i32", [
              bl_call("round", [
                bl_mul(bl_call("f32", [bl_v("k")]), bl_v("r_scale")),
              ]),
            ]),
          ),
          bl_let(
            "texel",
            bl_call("textureLoad", [
              bl_v("src_tex"),
              sample_coord_expr,
              bl_num("0"),
            ]),
          ),
          bl_let(
            "w",
            bl_idx(bl_v("weights"), bl_add(bl_v("k"), bl_v("half_k"))),
          ),
          @TypeGpu.Stmt::Assign(
            bl_v("acc"),
            "+=",
            bl_mul(bl_v("texel"), bl_v("w")),
          ),
        ]),
      ),
      bl_let(
        "out_coord",
        bl_call("vec2i", [
          bl_call("i32", [bl_mem(gid, "x")]),
          bl_call("i32", [bl_mem(gid, "y")]),
        ]),
      ),
      @TypeGpu.Stmt::ExprStmt(
        bl_call("textureStore", [
          bl_v("out_tex"),
          bl_v("out_coord"),
          bl_v("acc"),
        ]),
      ),
    ]),
  )
}

///|
/// Horizontal separable Gaussian blur compute kernel (`blur_h`, `(8, 8, 1)`
/// workgroup): reads `src_tex` (`texture_2d<f32>` via 3-arg `textureLoad`),
/// convolves horizontally using `weights` and `blur_params` (`vec4f(active_half,
/// width, height, radius_scale)`), and writes `out_tex` (`rgba8unorm`, `write`).
pub fn blur_h_compute_fn() -> @TypeGpu.GpuFn {
  make_separable_blur_compute_fn("blur_h", false)
}

///|
/// Vertical separable Gaussian blur compute kernel (`blur_v`, `(8, 8, 1)`
/// workgroup): reads `src_tex` (`texture_2d<f32>` via 3-arg `textureLoad`),
/// convolves vertically using `weights` and `blur_params` (`vec4f(active_half,
/// width, height, radius_scale)`), and writes `out_tex` (`rgba8unorm`, `write`).
pub fn blur_v_compute_fn() -> @TypeGpu.GpuFn {
  make_separable_blur_compute_fn("blur_v", true)
}

///|
/// Self-contained two-pass separable Gaussian blur compute runner over
/// `RGBA8Unorm` intermediate and output `TypedTexture`s with cached H/V-pass
/// bind groups on an isolated sub-`Root`.
pub struct SeparableBlurRunner {
  width : Int32
  height : Int32
  half_kernel : Int32
  inter_tex : @TypeGpu.TypedTexture
  out_tex : @TypeGpu.TypedTexture
  weights_buf : @TypeGpu.TypedBuffer
  params_buf : @TypeGpu.TypedBuffer
  priv blur_root : @TypeGpu.Root
  priv mut h_bg_root : @TypeGpu.Root
  priv mut cached_h_src : @TypeGpu.TypedTexture?
  priv mut cached_h_bg : @gpu.GpuBindGroup?
  priv mut disposed : Bool
  priv inter_view : @gpu.GpuTextureView
  priv out_view : @gpu.GpuTextureView
  priv h_pipe : @TypeGpu.ComputePipelineHandle
  priv v_pipe : @TypeGpu.ComputePipelineHandle
  priv v_bg : @gpu.GpuBindGroup
}

///|
/// Allocate `inter_tex`, `out_tex` (`RGBA8Unorm`), `weights_buf`, `params_buf`,
/// compute pipelines (`blur_h`, `blur_v`), and the cached V-pass bind group on
/// a forked sub-`Root` for `width x height` pixels and `half_kernel.max(1)`
/// half-width.
pub fn SeparableBlurRunner::new(
  root : @TypeGpu.Root,
  width : Int32,
  height : Int32,
  half_kernel~ : Int32 = 24,
  label~ : String = "blur",
) -> SeparableBlurRunner raise @gpu.GpuError {
  let w = width.max(1)
  let h = height.max(1)
  let hk = half_kernel.max(1)
  let count = hk * 2 + 1
  let blur_root = root.fork()
  let h_bg_root = blur_root.fork()
  let tex_usages = @gpu.TEXTURE_USAGE_STORAGE_BINDING |
    @gpu.TEXTURE_USAGE_TEXTURE_BINDING |
    @gpu.TEXTURE_USAGE_COPY_SRC
  let inter_tex = blur_root.typed_texture(
    w,
    h,
    @gpu.TextureFormat::RGBA8Unorm,
    usages=tex_usages,
    label=label + "-inter",
  )
  let out_tex = blur_root.typed_texture(
    w,
    h,
    @gpu.TextureFormat::RGBA8Unorm,
    usages=tex_usages,
    label=label + "-out",
  )
  let inter_view = inter_tex.view(label=label + "-inter-view")
  let out_view = out_tex.view(label=label + "-out-view")
  let init_weights = build_truncated_weights(4.0, half_kernel=hk)
  let weights_vals = init_weights.map(fn(x : Double) -> @TypeGpu.Value {
    @TypeGpu.Value::ScalarF(x)
  })
  let weights_buf = blur_root.typed_storage(
    @TypeGpu.Layout::ArrayOf(@TypeGpu.Layout::F32, count),
    initial=Some(@TypeGpu.Value::ElemsOf(weights_vals)),
    label=label + "-weights",
  )
  let init_ah = blur_active_half(4.0, half_kernel=hk)
  let params_buf = blur_root.typed_uniform(
    @TypeGpu.Layout::Vec4f,
    initial=Some(
      @TypeGpu.Value::VecOf([
        init_ah.to_double(),
        w.to_double(),
        h.to_double(),
        1.0,
      ]),
    ),
    label=label + "-params",
  )
  let h_pipe = blur_root.compute_handle(blur_h_compute_fn(), label=label + "-h")
  let v_pipe = blur_root.compute_handle(blur_v_compute_fn(), label=label + "-v")
  let v_bg = blur_root.bind_group(
    v_pipe.layouts[0],
    [
      ("src_tex", inter_view.as_binding()),
      ("out_tex", out_view.as_binding()),
      ("weights", weights_buf.as_binding()),
      ("blur_params", params_buf.as_binding()),
    ],
    label=label + "-v-bg",
  )
  {
    width: w,
    height: h,
    half_kernel: hk,
    inter_tex,
    out_tex,
    weights_buf,
    params_buf,
    blur_root,
    h_bg_root,
    cached_h_src: None,
    cached_h_bg: None,
    disposed: false,
    inter_view,
    out_view,
    h_pipe,
    v_pipe,
    v_bg,
  }
}

///|
/// Dispose all GPU textures, buffers, views, pipelines, and bind groups owned
/// by this `SeparableBlurRunner` (idempotent).
pub fn SeparableBlurRunner::dispose(self : SeparableBlurRunner) -> Unit {
  if self.disposed {
    return
  }
  self.disposed = true
  self.cached_h_src = None
  self.cached_h_bg = None
  self.h_bg_root.dispose()
  self.blur_root.dispose()
}

///|
/// Execute horizontal then vertical separable Gaussian blur passes over `src_tex`
/// at `radius` pixels and return `self.out_tex`, submitting both dispatches as
/// one command buffer. Caches the H-pass bind group per `src_tex` identity and
/// aborts if already disposed or if `src_tex` dimensions differ from
/// `self.width x self.height`.
pub fn SeparableBlurRunner::run(
  self : SeparableBlurRunner,
  root : @TypeGpu.Root,
  src_tex : @TypeGpu.TypedTexture,
  radius~ : Double = 4.0,
) -> @TypeGpu.TypedTexture raise @gpu.GpuError {
  let dev = root.device
  let enc = dev.create_command_encoder(label="separable-blur")
  let out = self.run_into(enc, src_tex, radius~)
  let cmd = enc.finish()
  ignore(dev.submit([cmd]))
  out
}

///|
/// Encode horizontal then vertical separable Gaussian blur passes over
/// `src_tex` into a caller-owned command encoder and return `self.out_tex`.
/// The caller owns the encoder lifecycle (one `submit` per frame).
pub fn SeparableBlurRunner::run_into(
  self : SeparableBlurRunner,
  enc : @gpu.GpuCommandEncoder,
  src_tex : @TypeGpu.TypedTexture,
  radius~ : Double = 4.0,
) -> @TypeGpu.TypedTexture raise @gpu.GpuError {
  if self.disposed {
    abort(
      "Shaders/Kit SeparableBlurRunner::run_into: cannot run after dispose()",
    )
  }
  if src_tex.width != self.width || src_tex.height != self.height {
    abort(
      "Shaders/Kit SeparableBlurRunner::run_into: src_tex dimensions (\{src_tex.width}x\{src_tex.height}) != runner (\{self.width}x\{self.height})",
    )
  }
  let weights = build_truncated_weights(radius, half_kernel=self.half_kernel)
  let ah = blur_active_half(radius, half_kernel=self.half_kernel)
  let weights_vals = weights.map(fn(x : Double) -> @TypeGpu.Value {
    @TypeGpu.Value::ScalarF(x)
  })
  self.weights_buf.write(@TypeGpu.Value::ElemsOf(weights_vals))
  self.params_buf.write(
    @TypeGpu.Value::VecOf([
      ah.to_double(),
      self.width.to_double(),
      self.height.to_double(),
      1.0,
    ]),
  )
  let wg_x = ((self.width + 7) / 8).reinterpret_as_uint()
  let wg_y = ((self.height + 7) / 8).reinterpret_as_uint()
  let h_bg = match (self.cached_h_src, self.cached_h_bg) {
    (Some(prev_src), Some(bg)) if physical_equal(prev_src, src_tex) => bg
    _ => {
      self.h_bg_root.dispose()
      let next_h_root = self.blur_root.fork()
      let src_view = next_h_root.texture_view(src_tex.raw)
      let next_bg = next_h_root.bind_group(
        self.h_pipe.layouts[0],
        [
          ("src_tex", src_view.as_binding()),
          ("out_tex", self.inter_view.as_binding()),
          ("weights", self.weights_buf.as_binding()),
          ("blur_params", self.params_buf.as_binding()),
        ],
        label="blur-h-bg",
      )
      self.h_bg_root = next_h_root
      self.cached_h_src = Some(src_tex)
      self.cached_h_bg = Some(next_bg)
      next_bg
    }
  }
  self.h_pipe.with_bind_group(0U, h_bg).dispatch_into(enc, wg_x, y=wg_y)
  self.v_pipe.with_bind_group(0U, self.v_bg).dispatch_into(enc, wg_x, y=wg_y)
  let _ = self.out_view
  self.out_tex
}
