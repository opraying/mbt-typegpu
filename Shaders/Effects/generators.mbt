///|
/// Procedural generator `ShaderDef` constructors and `ShaderNode` helpers for
/// `opraying/typegpu/Shaders/Effects`: aurora curtains, warped mesh and
/// flowing/conic/diamond gradients, HSL color wheel, plasma and fBm fractal
/// noise, Voronoi cells, dot grid, checkerboard, and topographic contour lines.

///|
let gen_deg_to_rad : Double = 0.017453292519943295

///|
let gen_inv_tau : Double = 0.15915494309189535

///|
fn gen_f32_spec(name : String, default : Double) -> @Shaders.UniformFieldSpec {
  {
    name,
    ty: @Shaders.UniformFieldType::F32,
    default_value: @TypeGpu.Value::ScalarF(default),
  }
}

///|
fn gen_vec2_spec(
  name : String,
  x : Double,
  y : Double,
) -> @Shaders.UniformFieldSpec {
  {
    name,
    ty: @Shaders.UniformFieldType::Vec2f,
    default_value: @TypeGpu.Value::VecOf([x, y]),
  }
}

///|
fn gen_vec4_spec(
  name : String,
  r : Double,
  g : Double,
  b : Double,
  a : Double,
) -> @Shaders.UniformFieldSpec {
  {
    name,
    ty: @Shaders.UniformFieldType::Vec4f,
    default_value: @TypeGpu.Value::VecOf([r, g, b, a]),
  }
}

///|
fn gen_vec2_val(xy : ArrayView[Double]) -> @TypeGpu.Value {
  let x = if xy.length() > 0 { xy[0] } else { 0.0 }
  let y = if xy.length() > 1 { xy[1] } else { 0.0 }
  @TypeGpu.Value::VecOf([x, y])
}

///|
fn gen_vec4_val(rgba : ArrayView[Double]) -> @TypeGpu.Value {
  let r = if rgba.length() > 0 { rgba[0] } else { 0.0 }
  let g = if rgba.length() > 1 { rgba[1] } else { 0.0 }
  let b = if rgba.length() > 2 { rgba[2] } else { 0.0 }
  let a = if rgba.length() > 3 { rgba[3] } else { 1.0 }
  @TypeGpu.Value::VecOf([r, g, b, a])
}

///|
fn gen_clamp01(expr : @Shaders.ShaderExpr) -> @Shaders.ShaderExpr {
  @Shaders.call("saturate", [expr])
}

///|
fn gen_mix(
  a : @Shaders.ShaderExpr,
  b : @Shaders.ShaderExpr,
  t : @Shaders.ShaderExpr,
) -> @Shaders.ShaderExpr {
  @Shaders.call("mix", [a, b, t])
}

///|
fn gen_smoothstep_f(
  edge0 : Double,
  edge1 : Double,
  x : @Shaders.ShaderExpr,
) -> @Shaders.ShaderExpr {
  @Shaders.call("smoothstep", [@Shaders.lit_f(edge0), @Shaders.lit_f(edge1), x])
}

///|
fn gen_grad3(
  ca : @Shaders.ShaderExpr,
  cb : @Shaders.ShaderExpr,
  cc : @Shaders.ShaderExpr,
  t : @Shaders.ShaderExpr,
) -> @Shaders.ShaderExpr {
  let t_local = @Shaders.as_local("grad_t", gen_clamp01(t))
  let ab = gen_mix(ca, cb, gen_smoothstep_f(0.0, 0.5, t_local))
  gen_mix(ab, cc, gen_smoothstep_f(0.5, 1.0, t_local))
}

///|
fn gen_safe_aspect(ctx : @Shaders.NodeFragmentCtx) -> @Shaders.ShaderExpr {
  @Shaders.call("max", [ctx.aspect, @Shaders.lit_f(1.0e-5)])
}

///|
fn gen_centered_aspect_uv(
  ctx : @Shaders.NodeFragmentCtx,
  cx : @Shaders.ShaderExpr,
  cy : @Shaders.ShaderExpr,
) -> @Shaders.ShaderExpr {
  @Shaders.vec2(
    ctx.uv.prop("x").sub(cx).mul(gen_safe_aspect(ctx)),
    ctx.uv.prop("y").sub(cy),
  )
}

///|
fn gen_scaled_aspect_uv(
  ctx : @Shaders.NodeFragmentCtx,
  scale : @Shaders.ShaderExpr,
) -> @Shaders.ShaderExpr {
  @Shaders.vec2(
    ctx.uv.prop("x").mul(gen_safe_aspect(ctx)).mul(scale),
    ctx.uv.prop("y").mul(scale),
  )
}

///|
/// Flowing multi-layer aurora borealis curtains generator using `@kit.wave_stack_fn()`
/// and `@kit.fbm_2d_fn()` (`color_a`, `color_b`, `color_c`, `speed`, `intensity`,
/// `curtain_count`).
pub fn aurora_def() -> @Shaders.ShaderDef {
  @Shaders.ShaderDef::new(
    "Aurora",
    accepts_uv=true,
    uniform_fields=[
      gen_vec4_spec("color_a", 0.647, 0.2, 0.973, 1.0),
      gen_vec4_spec("color_b", 0.133, 0.933, 0.533, 1.0),
      gen_vec4_spec("color_c", 0.086, 0.58, 0.91, 1.0),
      gen_f32_spec("speed", 1.0),
      gen_f32_spec("intensity", 1.0),
      gen_f32_spec("curtain_count", 4.0),
    ],
    build_fragment=fn(ctx) {
      let id = ctx.node_id
      let p = @Shaders.as_local(
        "aurora_p",
        gen_centered_aspect_uv(ctx, @Shaders.lit_f(0.5), @Shaders.lit_f(0.5)),
      )
      let t = @Shaders.as_local(
        "aurora_t",
        @Shaders.sys("time").mul(@Shaders.uniform(id, "speed")),
      )
      let octaves = @Shaders.as_local(
        "aurora_oct",
        @Shaders.call("i32", [
          @Shaders.call("clamp", [
            @Shaders.uniform(id, "curtain_count"),
            @Shaders.lit_f(1.0),
            @Shaders.lit_f(8.0),
          ]),
        ]),
      )
      let wave = @Shaders.as_local(
        "aurora_wave",
        @Shaders.call_fn(@kit.wave_stack_fn(), [
          @Shaders.vec2(
            p.prop("x").mul(@Shaders.lit_f(2.2)),
            p.prop("y").mul(@Shaders.lit_f(0.6)),
          ),
          t.mul(@Shaders.lit_f(0.5)),
          octaves,
          @Shaders.lit_f(1.85),
          @Shaders.lit_f(0.55),
        ]),
      )
      let fbm = @Shaders.as_local(
        "aurora_fbm",
        @Shaders.call_fn(@kit.fbm_2d_fn(), [
          @Shaders.vec2(
            p
            .prop("x")
            .mul(@Shaders.lit_f(2.5))
            .add(t.mul(@Shaders.lit_f(0.18))),
            p
            .prop("y")
            .mul(@Shaders.lit_f(1.4))
            .sub(t.mul(@Shaders.lit_f(0.12))),
          ),
          octaves,
          @Shaders.lit_f(2.0),
          @Shaders.lit_f(0.5),
        ]),
      )
      let rays = @Shaders.as_local(
        "aurora_rays",
        @Shaders.call_fn(@kit.wave_stack_fn(), [
          @Shaders.vec2(
            p
            .prop("x")
            .mul(@Shaders.lit_f(6.0))
            .add(fbm.mul(@Shaders.lit_f(1.5))),
            @Shaders.lit_f(0.0),
          ),
          t.mul(@Shaders.lit_f(0.35)),
          octaves,
          @Shaders.lit_f(1.9),
          @Shaders.lit_f(0.5),
        ]),
      )
      let band_y = wave
        .mul(@Shaders.lit_f(0.22))
        .add(fbm.mul(@Shaders.lit_f(0.12)))
      let dist_y = @Shaders.as_local("aurora_dy", p.prop("y").sub(band_y))
      let env_low = gen_smoothstep_f(-0.18, 0.04, dist_y)
      let env_high = @Shaders.lit_f(1.0).sub(
        gen_smoothstep_f(0.06, 0.48, dist_y),
      )
      let ray_mod = @Shaders.lit_f(0.65).add(rays.mul(@Shaders.lit_f(0.35)))
      let envelope = @Shaders.as_local(
        "aurora_env",
        gen_clamp01(
          env_low
          .mul(env_high)
          .mul(ray_mod)
          .mul(@Shaders.uniform(id, "intensity")),
        ),
      )
      let height_t = dist_y.add(@Shaders.lit_f(0.18)).div(@Shaders.lit_f(0.66))
      let curtain_col = @Shaders.as_local(
        "aurora_col",
        gen_grad3(
          @Shaders.uniform(id, "color_a"),
          @Shaders.uniform(id, "color_b"),
          @Shaders.uniform(id, "color_c"),
          height_t,
        ),
      )
      let sky = @Shaders.vec3(
        @Shaders.lit_f(0.02),
        @Shaders.lit_f(0.03),
        @Shaders.lit_f(0.07),
      )
      let glow = curtain_col
        .prop("rgb")
        .mul(@Shaders.lit_f(0.55).add(envelope.mul(@Shaders.lit_f(0.75))))
      let rgb = gen_clamp01(gen_mix(sky, glow, envelope))
      @Shaders.vec4_rgb_a(rgb, gen_clamp01(curtain_col.prop("a")))
    },
  )
}

///|
/// Construct a `ShaderNode` for `aurora_def()` with optional uniform overrides.
pub fn aurora_node(
  id : String,
  color_a~ : ArrayView[Double] = [0.647, 0.2, 0.973, 1.0],
  color_b~ : ArrayView[Double] = [0.133, 0.933, 0.533, 1.0],
  color_c~ : ArrayView[Double] = [0.086, 0.58, 0.91, 1.0],
  speed~ : Double = 1.0,
  intensity~ : Double = 1.0,
  curtain_count~ : Double = 4.0,
  visible~ : Bool = true,
  opacity~ : Double = 1.0,
  blend_mode~ : @kit.BlendMode = @kit.BlendMode::Normal,
  mask_type~ : @kit.MaskType? = None,
  transform~ : @kit.TransformConfig = @kit.default_transform(),
  children~ : ArrayView[@Shaders.ShaderNode] = [],
) -> @Shaders.ShaderNode {
  @Shaders.ShaderNode::new(
    id,
    aurora_def(),
    visible~,
    opacity~,
    blend_mode~,
    mask_type~,
    transform~,
    uniform_values=Map([
      ("color_a", gen_vec4_val(color_a)),
      ("color_b", gen_vec4_val(color_b)),
      ("color_c", gen_vec4_val(color_c)),
      ("speed", @TypeGpu.Value::ScalarF(speed)),
      ("intensity", @TypeGpu.Value::ScalarF(intensity)),
      ("curtain_count", @TypeGpu.Value::ScalarF(curtain_count)),
    ]),
    children~,
  )
}

///|
/// 4-anchor smoothly warped color field generator (`color_a`, `color_b`,
/// `color_c`, `color_d`, `speed`, `warp`).
pub fn mesh_gradient_def() -> @Shaders.ShaderDef {
  @Shaders.ShaderDef::new(
    "MeshGradient",
    accepts_uv=true,
    uniform_fields=[
      gen_vec4_spec("color_a", 0.102, 0.02, 0.2, 1.0),
      gen_vec4_spec("color_b", 0.427, 0.184, 0.82, 1.0),
      gen_vec4_spec("color_c", 0.878, 0.294, 0.62, 1.0),
      gen_vec4_spec("color_d", 1.0, 0.549, 0.259, 1.0),
      gen_f32_spec("speed", 1.0),
      gen_f32_spec("warp", 0.35),
    ],
    build_fragment=fn(ctx) {
      let id = ctx.node_id
      let t = @Shaders.as_local(
        "mesh_t",
        @Shaders.sys("time").mul(@Shaders.uniform(id, "speed")),
      )
      let warp = @Shaders.uniform(id, "warp")
      let uv = @Shaders.as_local("mesh_uv", ctx.uv)
      let wx = @Shaders.call("sin", [
        uv.prop("y").mul(@Shaders.lit_f(4.2)).add(t.mul(@Shaders.lit_f(0.8))),
      ]).mul(
        @Shaders.call("cos", [
          uv.prop("x").mul(@Shaders.lit_f(3.1)).sub(t.mul(@Shaders.lit_f(0.5))),
        ]),
      )
      let wy = @Shaders.call("cos", [
        uv.prop("x").mul(@Shaders.lit_f(4.5)).sub(t.mul(@Shaders.lit_f(0.7))),
      ]).mul(
        @Shaders.call("sin", [
          uv.prop("y").mul(@Shaders.lit_f(3.4)).add(t.mul(@Shaders.lit_f(0.6))),
        ]),
      )
      let q = @Shaders.as_local(
        "mesh_q",
        @Shaders.vec2(
          uv.prop("x").add(wx.mul(warp)),
          uv.prop("y").add(wy.mul(warp)),
        ),
      )
      let anchor_weight = fn(
        ax : @Shaders.ShaderExpr,
        ay : @Shaders.ShaderExpr,
      ) -> @Shaders.ShaderExpr {
        let d = q.sub(@Shaders.vec2(ax, ay))
        @Shaders.call("exp", [
          @Shaders.call("dot", [d, d]).mul(@Shaders.lit_f(-3.2)),
        ])
      }
      let wa = @Shaders.as_local(
        "mesh_wa",
        anchor_weight(
          @Shaders.lit_f(0.25).add(
            @Shaders.call("cos", [t.mul(@Shaders.lit_f(0.6))]).mul(
              @Shaders.lit_f(0.12),
            ),
          ),
          @Shaders.lit_f(0.25).add(
            @Shaders.call("sin", [t.mul(@Shaders.lit_f(0.5))]).mul(
              @Shaders.lit_f(0.12),
            ),
          ),
        ),
      )
      let wb = @Shaders.as_local(
        "mesh_wb",
        anchor_weight(
          @Shaders.lit_f(0.75).add(
            @Shaders.call("sin", [
              t.mul(@Shaders.lit_f(0.55)).add(@Shaders.lit_f(1.1)),
            ]).mul(@Shaders.lit_f(0.12)),
          ),
          @Shaders.lit_f(0.25).add(
            @Shaders.call("cos", [
              t.mul(@Shaders.lit_f(0.65)).add(@Shaders.lit_f(0.7)),
            ]).mul(@Shaders.lit_f(0.12)),
          ),
        ),
      )
      let wc = @Shaders.as_local(
        "mesh_wc",
        anchor_weight(
          @Shaders.lit_f(0.25).add(
            @Shaders.call("sin", [
              t.mul(@Shaders.lit_f(0.5)).add(@Shaders.lit_f(2.3)),
            ]).mul(@Shaders.lit_f(0.12)),
          ),
          @Shaders.lit_f(0.75).add(
            @Shaders.call("cos", [
              t.mul(@Shaders.lit_f(0.45)).add(@Shaders.lit_f(1.9)),
            ]).mul(@Shaders.lit_f(0.12)),
          ),
        ),
      )
      let wd = @Shaders.as_local(
        "mesh_wd",
        anchor_weight(
          @Shaders.lit_f(0.75).add(
            @Shaders.call("cos", [
              t.mul(@Shaders.lit_f(0.62)).add(@Shaders.lit_f(3.1)),
            ]).mul(@Shaders.lit_f(0.12)),
          ),
          @Shaders.lit_f(0.75).add(
            @Shaders.call("sin", [
              t.mul(@Shaders.lit_f(0.58)).add(@Shaders.lit_f(2.5)),
            ]).mul(@Shaders.lit_f(0.12)),
          ),
        ),
      )
      let wsum = @Shaders.call("max", [
        wa.add(wb).add(wc).add(wd),
        @Shaders.lit_f(1.0e-5),
      ])
      let accum = @Shaders.uniform(id, "color_a")
        .mul(wa)
        .add(@Shaders.uniform(id, "color_b").mul(wb))
        .add(@Shaders.uniform(id, "color_c").mul(wc))
        .add(@Shaders.uniform(id, "color_d").mul(wd))
      gen_clamp01(accum.div(wsum))
    },
  )
}

///|
/// Construct a `ShaderNode` for `mesh_gradient_def()` with optional uniform overrides.
pub fn mesh_gradient_node(
  id : String,
  color_a~ : ArrayView[Double] = [0.102, 0.02, 0.2, 1.0],
  color_b~ : ArrayView[Double] = [0.427, 0.184, 0.82, 1.0],
  color_c~ : ArrayView[Double] = [0.878, 0.294, 0.62, 1.0],
  color_d~ : ArrayView[Double] = [1.0, 0.549, 0.259, 1.0],
  speed~ : Double = 1.0,
  warp~ : Double = 0.35,
  visible~ : Bool = true,
  opacity~ : Double = 1.0,
  blend_mode~ : @kit.BlendMode = @kit.BlendMode::Normal,
  mask_type~ : @kit.MaskType? = None,
  transform~ : @kit.TransformConfig = @kit.default_transform(),
  children~ : ArrayView[@Shaders.ShaderNode] = [],
) -> @Shaders.ShaderNode {
  @Shaders.ShaderNode::new(
    id,
    mesh_gradient_def(),
    visible~,
    opacity~,
    blend_mode~,
    mask_type~,
    transform~,
    uniform_values=Map([
      ("color_a", gen_vec4_val(color_a)),
      ("color_b", gen_vec4_val(color_b)),
      ("color_c", gen_vec4_val(color_c)),
      ("color_d", gen_vec4_val(color_d)),
      ("speed", @TypeGpu.Value::ScalarF(speed)),
      ("warp", @TypeGpu.Value::ScalarF(warp)),
    ]),
    children~,
  )
}

///|
/// Directional flowing silk gradient generator (`angle` in degrees, `speed`,
/// `scale`, `color_a`, `color_b`, `color_c`).
pub fn flowing_gradient_def() -> @Shaders.ShaderDef {
  @Shaders.ShaderDef::new(
    "FlowingGradient",
    accepts_uv=true,
    uniform_fields=[
      gen_f32_spec("angle", 45.0),
      gen_f32_spec("speed", 1.0),
      gen_f32_spec("scale", 1.5),
      gen_vec4_spec("color_a", 0.039, 0.0, 0.082, 1.0),
      gen_vec4_spec("color_b", 0.42, 0.09, 0.902, 1.0),
      gen_vec4_spec("color_c", 1.0, 0.302, 0.416, 1.0),
    ],
    build_fragment=fn(ctx) {
      let id = ctx.node_id
      let rad = @Shaders.as_local(
        "flow_rad",
        @Shaders.uniform(id, "angle").mul(@Shaders.lit_f(gen_deg_to_rad)),
      )
      let c = @Shaders.as_local("flow_c", @Shaders.call("cos", [rad]))
      let s = @Shaders.as_local("flow_s", @Shaders.call("sin", [rad]))
      let dir = @Shaders.as_local("flow_dir", @Shaders.vec2(c, s))
      let perp = @Shaders.vec2(@Shaders.neg(s), c)
      let scale = @Shaders.uniform(id, "scale")
      let p = @Shaders.as_local(
        "flow_p",
        gen_centered_aspect_uv(ctx, @Shaders.lit_f(0.5), @Shaders.lit_f(0.5)).mul(
          scale,
        ),
      )
      let t = @Shaders.as_local(
        "flow_t",
        @Shaders.sys("time").mul(@Shaders.uniform(id, "speed")),
      )
      let along = @Shaders.as_local(
        "flow_along",
        @Shaders.call("dot", [p, dir]),
      )
      let across = @Shaders.call("dot", [p, perp])
      let wave = @Shaders.call("sin", [
          across.mul(@Shaders.lit_f(3.0)).add(t.mul(@Shaders.lit_f(1.4))),
        ])
        .mul(@Shaders.lit_f(0.18))
        .add(
          @Shaders.call("cos", [
            along.mul(@Shaders.lit_f(2.1)).sub(t.mul(@Shaders.lit_f(0.9))),
          ]).mul(@Shaders.lit_f(0.12)),
        )
      let phase = along.add(wave).add(t.mul(@Shaders.lit_f(0.25)))
      let u = @Shaders.lit_f(0.5).add(
        @Shaders.call("sin", [phase.mul(@Shaders.lit_f(3.14159265))]).mul(
          @Shaders.lit_f(0.5),
        ),
      )
      gen_clamp01(
        gen_grad3(
          @Shaders.uniform(id, "color_a"),
          @Shaders.uniform(id, "color_b"),
          @Shaders.uniform(id, "color_c"),
          u,
        ),
      )
    },
  )
}

///|
/// Construct a `ShaderNode` for `flowing_gradient_def()` with optional uniform overrides.
pub fn flowing_gradient_node(
  id : String,
  angle~ : Double = 45.0,
  speed~ : Double = 1.0,
  scale~ : Double = 1.5,
  color_a~ : ArrayView[Double] = [0.039, 0.0, 0.082, 1.0],
  color_b~ : ArrayView[Double] = [0.42, 0.09, 0.902, 1.0],
  color_c~ : ArrayView[Double] = [1.0, 0.302, 0.416, 1.0],
  visible~ : Bool = true,
  opacity~ : Double = 1.0,
  blend_mode~ : @kit.BlendMode = @kit.BlendMode::Normal,
  mask_type~ : @kit.MaskType? = None,
  transform~ : @kit.TransformConfig = @kit.default_transform(),
  children~ : ArrayView[@Shaders.ShaderNode] = [],
) -> @Shaders.ShaderNode {
  @Shaders.ShaderNode::new(
    id,
    flowing_gradient_def(),
    visible~,
    opacity~,
    blend_mode~,
    mask_type~,
    transform~,
    uniform_values=Map([
      ("angle", @TypeGpu.Value::ScalarF(angle)),
      ("speed", @TypeGpu.Value::ScalarF(speed)),
      ("scale", @TypeGpu.Value::ScalarF(scale)),
      ("color_a", gen_vec4_val(color_a)),
      ("color_b", gen_vec4_val(color_b)),
      ("color_c", gen_vec4_val(color_c)),
    ]),
    children~,
  )
}

///|
/// Angular sweep gradient generator around `center` with `angle` (in degrees)
/// and three cyclic color stops (`color_a`, `color_b`, `color_c`).
pub fn conic_gradient_def() -> @Shaders.ShaderDef {
  @Shaders.ShaderDef::new(
    "ConicGradient",
    accepts_uv=true,
    uniform_fields=[
      gen_vec2_spec("center", 0.5, 0.5),
      gen_f32_spec("angle", 0.0),
      gen_vec4_spec("color_a", 1.0, 0.0, 0.502, 1.0),
      gen_vec4_spec("color_b", 0.0, 0.749, 1.0, 1.0),
      gen_vec4_spec("color_c", 0.45, 0.15, 0.95, 1.0),
    ],
    build_fragment=fn(ctx) {
      let id = ctx.node_id
      let center = @Shaders.as_local("conic_c", @Shaders.uniform(id, "center"))
      let d = @Shaders.as_local(
        "conic_d",
        gen_centered_aspect_uv(ctx, center.prop("x"), center.prop("y")),
      )
      let safe_d = @Shaders.as_local(
        "conic_sd",
        @Shaders.call("select", [
          @Shaders.vec2(@Shaders.lit_f(1.0), @Shaders.lit_f(0.0)),
          d,
          @Shaders.gt(@Shaders.call("dot", [d, d]), @Shaders.lit_f(1.0e-12)),
        ]),
      )
      let theta = @Shaders.call("atan2", [safe_d.prop("y"), safe_d.prop("x")]).sub(
        @Shaders.uniform(id, "angle").mul(@Shaders.lit_f(gen_deg_to_rad)),
      )
      let u = @Shaders.as_local(
        "conic_u",
        @Shaders.call("fract", [theta.mul(@Shaders.lit_f(gen_inv_tau))]),
      )
      let ca = @Shaders.uniform(id, "color_a")
      let cb = @Shaders.uniform(id, "color_b")
      let cc = @Shaders.uniform(id, "color_c")
      let t01 = gen_clamp01(u.mul(@Shaders.lit_f(3.0)))
      let t12 = gen_clamp01(
        u.sub(@Shaders.lit_f(1.0 / 3.0)).mul(@Shaders.lit_f(3.0)),
      )
      let t20 = gen_clamp01(
        u.sub(@Shaders.lit_f(2.0 / 3.0)).mul(@Shaders.lit_f(3.0)),
      )
      let c01 = gen_mix(ca, cb, t01)
      let c12 = gen_mix(c01, cc, t12)
      gen_clamp01(gen_mix(c12, ca, t20))
    },
  )
}

///|
/// Construct a `ShaderNode` for `conic_gradient_def()` with optional uniform overrides.
pub fn conic_gradient_node(
  id : String,
  center~ : ArrayView[Double] = [0.5, 0.5],
  angle~ : Double = 0.0,
  color_a~ : ArrayView[Double] = [1.0, 0.0, 0.502, 1.0],
  color_b~ : ArrayView[Double] = [0.0, 0.749, 1.0, 1.0],
  color_c~ : ArrayView[Double] = [0.45, 0.15, 0.95, 1.0],
  visible~ : Bool = true,
  opacity~ : Double = 1.0,
  blend_mode~ : @kit.BlendMode = @kit.BlendMode::Normal,
  mask_type~ : @kit.MaskType? = None,
  transform~ : @kit.TransformConfig = @kit.default_transform(),
  children~ : ArrayView[@Shaders.ShaderNode] = [],
) -> @Shaders.ShaderNode {
  @Shaders.ShaderNode::new(
    id,
    conic_gradient_def(),
    visible~,
    opacity~,
    blend_mode~,
    mask_type~,
    transform~,
    uniform_values=Map([
      ("center", gen_vec2_val(center)),
      ("angle", @TypeGpu.Value::ScalarF(angle)),
      ("color_a", gen_vec4_val(color_a)),
      ("color_b", gen_vec4_val(color_b)),
      ("color_c", gen_vec4_val(color_c)),
    ]),
    children~,
  )
}

///|
/// Manhattan-distance diamond gradient radiating from `center` with `scale`,
/// `color_a`, and `color_b`.
pub fn diamond_gradient_def() -> @Shaders.ShaderDef {
  @Shaders.ShaderDef::new(
    "DiamondGradient",
    accepts_uv=true,
    uniform_fields=[
      gen_vec2_spec("center", 0.5, 0.5),
      gen_f32_spec("scale", 0.7),
      gen_vec4_spec("color_a", 0.31, 0.984, 0.29, 1.0),
      gen_vec4_spec("color_b", 0.31, 0.071, 0.22, 1.0),
    ],
    build_fragment=fn(ctx) {
      let id = ctx.node_id
      let center = @Shaders.as_local("diam_c", @Shaders.uniform(id, "center"))
      let d = @Shaders.as_local(
        "diam_d",
        gen_centered_aspect_uv(ctx, center.prop("x"), center.prop("y")),
      )
      let manhattan = @Shaders.call("abs", [d.prop("x")]).add(
        @Shaders.call("abs", [d.prop("y")]),
      )
      let scale = @Shaders.call("max", [
        @Shaders.uniform(id, "scale"),
        @Shaders.lit_f(1.0e-5),
      ])
      let t = gen_clamp01(manhattan.div(scale))
      gen_clamp01(
        gen_mix(
          @Shaders.uniform(id, "color_a"),
          @Shaders.uniform(id, "color_b"),
          t,
        ),
      )
    },
  )
}

///|
/// Construct a `ShaderNode` for `diamond_gradient_def()` with optional uniform overrides.
pub fn diamond_gradient_node(
  id : String,
  center~ : ArrayView[Double] = [0.5, 0.5],
  scale~ : Double = 0.7,
  color_a~ : ArrayView[Double] = [0.31, 0.984, 0.29, 1.0],
  color_b~ : ArrayView[Double] = [0.31, 0.071, 0.22, 1.0],
  visible~ : Bool = true,
  opacity~ : Double = 1.0,
  blend_mode~ : @kit.BlendMode = @kit.BlendMode::Normal,
  mask_type~ : @kit.MaskType? = None,
  transform~ : @kit.TransformConfig = @kit.default_transform(),
  children~ : ArrayView[@Shaders.ShaderNode] = [],
) -> @Shaders.ShaderNode {
  @Shaders.ShaderNode::new(
    id,
    diamond_gradient_def(),
    visible~,
    opacity~,
    blend_mode~,
    mask_type~,
    transform~,
    uniform_values=Map([
      ("center", gen_vec2_val(center)),
      ("scale", @TypeGpu.Value::ScalarF(scale)),
      ("color_a", gen_vec4_val(color_a)),
      ("color_b", gen_vec4_val(color_b)),
    ]),
    children~,
  )
}

///|
/// Polar HSL color wheel generator using `@kit.hsl_to_rgb_fn()` (`center`,
/// `radius`, `rotation` in degrees).
pub fn color_wheel_def() -> @Shaders.ShaderDef {
  @Shaders.ShaderDef::new(
    "ColorWheel",
    accepts_uv=true,
    uniform_fields=[
      gen_vec2_spec("center", 0.5, 0.5),
      gen_f32_spec("radius", 0.45),
      gen_f32_spec("rotation", 0.0),
    ],
    build_fragment=fn(ctx) {
      let id = ctx.node_id
      let center = @Shaders.as_local("wheel_c", @Shaders.uniform(id, "center"))
      let d = @Shaders.as_local(
        "wheel_d",
        gen_centered_aspect_uv(ctx, center.prop("x"), center.prop("y")),
      )
      let dist = @Shaders.as_local("wheel_dist", @Shaders.call("length", [d]))
      let r = @Shaders.as_local(
        "wheel_r",
        @Shaders.call("max", [
          @Shaders.uniform(id, "radius"),
          @Shaders.lit_f(1.0e-5),
        ]),
      )
      let safe_d = @Shaders.as_local(
        "wheel_sd",
        @Shaders.call("select", [
          @Shaders.vec2(@Shaders.lit_f(1.0), @Shaders.lit_f(0.0)),
          d,
          @Shaders.gt(@Shaders.call("dot", [d, d]), @Shaders.lit_f(1.0e-12)),
        ]),
      )
      let hue = @Shaders.call("atan2", [safe_d.prop("y"), safe_d.prop("x")]).add(
        @Shaders.uniform(id, "rotation").mul(@Shaders.lit_f(gen_deg_to_rad)),
      )
      let sat = gen_clamp01(dist.div(r))
      let rgb = @Shaders.call_fn(@kit.hsl_to_rgb_fn(), [
        @Shaders.vec3(hue, sat, @Shaders.lit_f(0.5)),
      ])
      let inner = @Shaders.call("max", [
        r.sub(@Shaders.lit_f(0.01)),
        @Shaders.lit_f(0.0),
      ])
      let outer = r.add(@Shaders.lit_f(0.01))
      let alpha = @Shaders.lit_f(1.0).sub(
        @Shaders.call("smoothstep", [inner, outer, dist]),
      )
      @Shaders.vec4_rgb_a(gen_clamp01(rgb), gen_clamp01(alpha))
    },
  )
}

///|
/// Construct a `ShaderNode` for `color_wheel_def()` with optional uniform overrides.
pub fn color_wheel_node(
  id : String,
  center~ : ArrayView[Double] = [0.5, 0.5],
  radius~ : Double = 0.45,
  rotation~ : Double = 0.0,
  visible~ : Bool = true,
  opacity~ : Double = 1.0,
  blend_mode~ : @kit.BlendMode = @kit.BlendMode::Normal,
  mask_type~ : @kit.MaskType? = None,
  transform~ : @kit.TransformConfig = @kit.default_transform(),
  children~ : ArrayView[@Shaders.ShaderNode] = [],
) -> @Shaders.ShaderNode {
  @Shaders.ShaderNode::new(
    id,
    color_wheel_def(),
    visible~,
    opacity~,
    blend_mode~,
    mask_type~,
    transform~,
    uniform_values=Map([
      ("center", gen_vec2_val(center)),
      ("radius", @TypeGpu.Value::ScalarF(radius)),
      ("rotation", @TypeGpu.Value::ScalarF(rotation)),
    ]),
    children~,
  )
}

///|
/// Multi-wave sine interference plasma noise generator (`scale`, `speed`,
/// `intensity`, `color_a`, `color_b`).
pub fn plasma_noise_def() -> @Shaders.ShaderDef {
  @Shaders.ShaderDef::new(
    "PlasmaNoise",
    accepts_uv=true,
    uniform_fields=[
      gen_f32_spec("scale", 4.0),
      gen_f32_spec("speed", 1.0),
      gen_f32_spec("intensity", 1.0),
      gen_vec4_spec("color_a", 0.12, 0.05, 0.35, 1.0),
      gen_vec4_spec("color_b", 0.95, 0.28, 0.55, 1.0),
    ],
    build_fragment=fn(ctx) {
      let id = ctx.node_id
      let p = @Shaders.as_local(
        "plasma_p",
        gen_centered_aspect_uv(ctx, @Shaders.lit_f(0.5), @Shaders.lit_f(0.5)).mul(
          @Shaders.uniform(id, "scale"),
        ),
      )
      let t = @Shaders.as_local(
        "plasma_t",
        @Shaders.sys("time").mul(@Shaders.uniform(id, "speed")),
      )
      let v1 = @Shaders.call("sin", [p.prop("x").add(t)])
      let v2 = @Shaders.call("sin", [
        p.prop("y").mul(@Shaders.lit_f(1.15)).sub(t.mul(@Shaders.lit_f(0.8))),
      ])
      let v3 = @Shaders.call("sin", [
        p
        .prop("x")
        .add(p.prop("y"))
        .mul(@Shaders.lit_f(0.85))
        .add(t.mul(@Shaders.lit_f(0.6))),
      ])
      let ring_center = @Shaders.vec2(
        @Shaders.call("sin", [t.mul(@Shaders.lit_f(0.4))]).mul(
          @Shaders.lit_f(0.5),
        ),
        @Shaders.call("cos", [t.mul(@Shaders.lit_f(0.35))]).mul(
          @Shaders.lit_f(0.5),
        ),
      )
      let v4 = @Shaders.call("sin", [
        @Shaders.call("length", [p.add(ring_center)])
        .mul(@Shaders.lit_f(1.8))
        .sub(t.mul(@Shaders.lit_f(1.1))),
      ])
      let raw = v1.add(v2).add(v3).add(v4).mul(@Shaders.lit_f(0.25))
      let u = gen_clamp01(
        @Shaders.lit_f(0.5).add(
          raw.mul(@Shaders.lit_f(0.5)).mul(@Shaders.uniform(id, "intensity")),
        ),
      )
      gen_clamp01(
        gen_mix(
          @Shaders.uniform(id, "color_a"),
          @Shaders.uniform(id, "color_b"),
          u,
        ),
      )
    },
  )
}

///|
/// Construct a `ShaderNode` for `plasma_noise_def()` with optional uniform overrides.
pub fn plasma_noise_node(
  id : String,
  scale~ : Double = 4.0,
  speed~ : Double = 1.0,
  intensity~ : Double = 1.0,
  color_a~ : ArrayView[Double] = [0.12, 0.05, 0.35, 1.0],
  color_b~ : ArrayView[Double] = [0.95, 0.28, 0.55, 1.0],
  visible~ : Bool = true,
  opacity~ : Double = 1.0,
  blend_mode~ : @kit.BlendMode = @kit.BlendMode::Normal,
  mask_type~ : @kit.MaskType? = None,
  transform~ : @kit.TransformConfig = @kit.default_transform(),
  children~ : ArrayView[@Shaders.ShaderNode] = [],
) -> @Shaders.ShaderNode {
  @Shaders.ShaderNode::new(
    id,
    plasma_noise_def(),
    visible~,
    opacity~,
    blend_mode~,
    mask_type~,
    transform~,
    uniform_values=Map([
      ("scale", @TypeGpu.Value::ScalarF(scale)),
      ("speed", @TypeGpu.Value::ScalarF(speed)),
      ("intensity", @TypeGpu.Value::ScalarF(intensity)),
      ("color_a", gen_vec4_val(color_a)),
      ("color_b", gen_vec4_val(color_b)),
    ]),
    children~,
  )
}

///|
/// Multi-octave fBm Perlin noise generator using `@kit.fbm_2d_fn()` (`scale`,
/// `speed`, `contrast`, `color_a`, `color_b`).
pub fn fractal_noise_def() -> @Shaders.ShaderDef {
  @Shaders.ShaderDef::new(
    "FractalNoise",
    accepts_uv=true,
    uniform_fields=[
      gen_f32_spec("scale", 4.0),
      gen_f32_spec("speed", 0.25),
      gen_f32_spec("contrast", 1.2),
      gen_vec4_spec("color_a", 0.04, 0.06, 0.12, 1.0),
      gen_vec4_spec("color_b", 0.92, 0.96, 1.0, 1.0),
    ],
    build_fragment=fn(ctx) {
      let id = ctx.node_id
      let t = @Shaders.as_local(
        "fbm_t",
        @Shaders.sys("time").mul(@Shaders.uniform(id, "speed")),
      )
      let base_p = gen_scaled_aspect_uv(ctx, @Shaders.uniform(id, "scale"))
      let p = @Shaders.vec2(
        base_p.prop("x").add(t),
        base_p.prop("y").sub(t.mul(@Shaders.lit_f(0.6))),
      )
      let n = @Shaders.call_fn(@kit.fbm_2d_fn(), [
        p,
        @Shaders.lit_i(4),
        @Shaders.lit_f(2.0),
        @Shaders.lit_f(0.5),
      ])
      let u = gen_clamp01(
        @Shaders.lit_f(0.5).add(
          n.mul(@Shaders.lit_f(0.5)).mul(@Shaders.uniform(id, "contrast")),
        ),
      )
      gen_clamp01(
        gen_mix(
          @Shaders.uniform(id, "color_a"),
          @Shaders.uniform(id, "color_b"),
          u,
        ),
      )
    },
  )
}

///|
/// Construct a `ShaderNode` for `fractal_noise_def()` with optional uniform overrides.
pub fn fractal_noise_node(
  id : String,
  scale~ : Double = 4.0,
  speed~ : Double = 0.25,
  contrast~ : Double = 1.2,
  color_a~ : ArrayView[Double] = [0.04, 0.06, 0.12, 1.0],
  color_b~ : ArrayView[Double] = [0.92, 0.96, 1.0, 1.0],
  visible~ : Bool = true,
  opacity~ : Double = 1.0,
  blend_mode~ : @kit.BlendMode = @kit.BlendMode::Normal,
  mask_type~ : @kit.MaskType? = None,
  transform~ : @kit.TransformConfig = @kit.default_transform(),
  children~ : ArrayView[@Shaders.ShaderNode] = [],
) -> @Shaders.ShaderNode {
  @Shaders.ShaderNode::new(
    id,
    fractal_noise_def(),
    visible~,
    opacity~,
    blend_mode~,
    mask_type~,
    transform~,
    uniform_values=Map([
      ("scale", @TypeGpu.Value::ScalarF(scale)),
      ("speed", @TypeGpu.Value::ScalarF(speed)),
      ("contrast", @TypeGpu.Value::ScalarF(contrast)),
      ("color_a", gen_vec4_val(color_a)),
      ("color_b", gen_vec4_val(color_b)),
    ]),
    children~,
  )
}

///|
/// Cellular Voronoi distance field generator using `@kit.voronoi_2d_fn()`
/// (`scale`, `jitter`, `speed`, `color_a`, `color_b`).
pub fn voronoi_cells_def() -> @Shaders.ShaderDef {
  @Shaders.ShaderDef::new(
    "VoronoiCells",
    accepts_uv=true,
    uniform_fields=[
      gen_f32_spec("scale", 5.0),
      gen_f32_spec("jitter", 0.9),
      gen_f32_spec("speed", 0.4),
      gen_vec4_spec("color_a", 0.192, 0.525, 0.812, 1.0),
      gen_vec4_spec("color_b", 0.988, 0.008, 0.867, 1.0),
    ],
    build_fragment=fn(ctx) {
      let id = ctx.node_id
      let t = @Shaders.as_local(
        "vor_t",
        @Shaders.sys("time").mul(@Shaders.uniform(id, "speed")),
      )
      let base_p = gen_scaled_aspect_uv(ctx, @Shaders.uniform(id, "scale"))
      let p = @Shaders.vec2(
        base_p.prop("x").add(t.mul(@Shaders.lit_f(0.35))),
        base_p.prop("y").sub(t.mul(@Shaders.lit_f(0.25))),
      )
      let cells = @Shaders.as_local(
        "vor_cells",
        @Shaders.call_fn(@kit.voronoi_2d_fn(), [
          p,
          gen_clamp01(@Shaders.uniform(id, "jitter")),
        ]),
      )
      let ratio = gen_clamp01(
        cells
        .prop("x")
        .div(@Shaders.call("max", [cells.prop("y"), @Shaders.lit_f(1.0e-4)])),
      )
      gen_clamp01(
        gen_mix(
          @Shaders.uniform(id, "color_a"),
          @Shaders.uniform(id, "color_b"),
          ratio,
        ),
      )
    },
  )
}

///|
/// Construct a `ShaderNode` for `voronoi_cells_def()` with optional uniform overrides.
pub fn voronoi_cells_node(
  id : String,
  scale~ : Double = 5.0,
  jitter~ : Double = 0.9,
  speed~ : Double = 0.4,
  color_a~ : ArrayView[Double] = [0.192, 0.525, 0.812, 1.0],
  color_b~ : ArrayView[Double] = [0.988, 0.008, 0.867, 1.0],
  visible~ : Bool = true,
  opacity~ : Double = 1.0,
  blend_mode~ : @kit.BlendMode = @kit.BlendMode::Normal,
  mask_type~ : @kit.MaskType? = None,
  transform~ : @kit.TransformConfig = @kit.default_transform(),
  children~ : ArrayView[@Shaders.ShaderNode] = [],
) -> @Shaders.ShaderNode {
  @Shaders.ShaderNode::new(
    id,
    voronoi_cells_def(),
    visible~,
    opacity~,
    blend_mode~,
    mask_type~,
    transform~,
    uniform_values=Map([
      ("scale", @TypeGpu.Value::ScalarF(scale)),
      ("jitter", @TypeGpu.Value::ScalarF(jitter)),
      ("speed", @TypeGpu.Value::ScalarF(speed)),
      ("color_a", gen_vec4_val(color_a)),
      ("color_b", gen_vec4_val(color_b)),
    ]),
    children~,
  )
}

///|
/// Anti-aliased square dot lattice generator using `@kit.tile_grid_fn()` and
/// `@kit.aa_step_fn()` (`scale`, `dot_radius`, `fg_color`, `bg_color`).
pub fn dot_grid_def() -> @Shaders.ShaderDef {
  @Shaders.ShaderDef::new(
    "DotGrid",
    accepts_uv=true,
    uniform_fields=[
      gen_f32_spec("scale", 12.0),
      gen_f32_spec("dot_radius", 0.28),
      gen_vec4_spec("fg_color", 1.0, 1.0, 1.0, 1.0),
      gen_vec4_spec("bg_color", 0.08, 0.09, 0.14, 1.0),
    ],
    build_fragment=fn(ctx) {
      let id = ctx.node_id
      let grid = @Shaders.as_local(
        "dot_grid",
        @Shaders.call_fn(@kit.tile_grid_fn(), [
          gen_scaled_aspect_uv(ctx, @Shaders.uniform(id, "scale")),
        ]),
      )
      let local_c = @Shaders.vec2(
        grid.prop("x").sub(@Shaders.lit_f(0.5)),
        grid.prop("y").sub(@Shaders.lit_f(0.5)),
      )
      let dist = @Shaders.call("length", [local_c])
      let outside = @Shaders.call_fn(@kit.aa_step_fn(), [
        @Shaders.uniform(id, "dot_radius"),
        dist,
        @Shaders.lit_f(0.02),
      ])
      let mask = @Shaders.lit_f(1.0).sub(outside)
      gen_clamp01(
        gen_mix(
          @Shaders.uniform(id, "bg_color"),
          @Shaders.uniform(id, "fg_color"),
          mask,
        ),
      )
    },
  )
}

///|
/// Construct a `ShaderNode` for `dot_grid_def()` with optional uniform overrides.
pub fn dot_grid_node(
  id : String,
  scale~ : Double = 12.0,
  dot_radius~ : Double = 0.28,
  fg_color~ : ArrayView[Double] = [1.0, 1.0, 1.0, 1.0],
  bg_color~ : ArrayView[Double] = [0.08, 0.09, 0.14, 1.0],
  visible~ : Bool = true,
  opacity~ : Double = 1.0,
  blend_mode~ : @kit.BlendMode = @kit.BlendMode::Normal,
  mask_type~ : @kit.MaskType? = None,
  transform~ : @kit.TransformConfig = @kit.default_transform(),
  children~ : ArrayView[@Shaders.ShaderNode] = [],
) -> @Shaders.ShaderNode {
  @Shaders.ShaderNode::new(
    id,
    dot_grid_def(),
    visible~,
    opacity~,
    blend_mode~,
    mask_type~,
    transform~,
    uniform_values=Map([
      ("scale", @TypeGpu.Value::ScalarF(scale)),
      ("dot_radius", @TypeGpu.Value::ScalarF(dot_radius)),
      ("fg_color", gen_vec4_val(fg_color)),
      ("bg_color", gen_vec4_val(bg_color)),
    ]),
    children~,
  )
}

///|
/// Alternating square checkerboard generator using `@kit.tile_grid_fn()`
/// (`scale`, `color_a`, `color_b`).
pub fn checkerboard_def() -> @Shaders.ShaderDef {
  @Shaders.ShaderDef::new(
    "Checkerboard",
    accepts_uv=true,
    uniform_fields=[
      gen_f32_spec("scale", 8.0),
      gen_vec4_spec("color_a", 0.8, 0.8, 0.8, 1.0),
      gen_vec4_spec("color_b", 0.25, 0.25, 0.28, 1.0),
    ],
    build_fragment=fn(ctx) {
      let id = ctx.node_id
      let grid = @Shaders.as_local(
        "chk_grid",
        @Shaders.call_fn(@kit.tile_grid_fn(), [
          gen_scaled_aspect_uv(ctx, @Shaders.uniform(id, "scale")),
        ]),
      )
      let cell_sum = @Shaders.as_local(
        "chk_sum",
        grid.prop("z").add(grid.prop("w")),
      )
      let parity = gen_clamp01(
        cell_sum.sub(
          @Shaders.lit_f(2.0).mul(
            @Shaders.call("floor", [cell_sum.mul(@Shaders.lit_f(0.5))]),
          ),
        ),
      )
      gen_clamp01(
        gen_mix(
          @Shaders.uniform(id, "color_a"),
          @Shaders.uniform(id, "color_b"),
          parity,
        ),
      )
    },
  )
}

///|
/// Construct a `ShaderNode` for `checkerboard_def()` with optional uniform overrides.
pub fn checkerboard_node(
  id : String,
  scale~ : Double = 8.0,
  color_a~ : ArrayView[Double] = [0.8, 0.8, 0.8, 1.0],
  color_b~ : ArrayView[Double] = [0.25, 0.25, 0.28, 1.0],
  visible~ : Bool = true,
  opacity~ : Double = 1.0,
  blend_mode~ : @kit.BlendMode = @kit.BlendMode::Normal,
  mask_type~ : @kit.MaskType? = None,
  transform~ : @kit.TransformConfig = @kit.default_transform(),
  children~ : ArrayView[@Shaders.ShaderNode] = [],
) -> @Shaders.ShaderNode {
  @Shaders.ShaderNode::new(
    id,
    checkerboard_def(),
    visible~,
    opacity~,
    blend_mode~,
    mask_type~,
    transform~,
    uniform_values=Map([
      ("scale", @TypeGpu.Value::ScalarF(scale)),
      ("color_a", gen_vec4_val(color_a)),
      ("color_b", gen_vec4_val(color_b)),
    ]),
    children~,
  )
}

///|
/// Topographical isoline contour generator over `@kit.fbm_2d_fn()` using
/// `@kit.aa_step_fn()` (`scale`, `levels`, `line_width`, `fg_color`, `bg_color`).
pub fn contour_lines_def() -> @Shaders.ShaderDef {
  @Shaders.ShaderDef::new(
    "ContourLines",
    accepts_uv=true,
    uniform_fields=[
      gen_f32_spec("scale", 3.0),
      gen_f32_spec("levels", 6.0),
      gen_f32_spec("line_width", 0.08),
      gen_vec4_spec("fg_color", 0.95, 0.92, 0.82, 1.0),
      gen_vec4_spec("bg_color", 0.06, 0.09, 0.14, 1.0),
    ],
    build_fragment=fn(ctx) {
      let id = ctx.node_id
      let p = gen_scaled_aspect_uv(ctx, @Shaders.uniform(id, "scale"))
      let n = @Shaders.call_fn(@kit.fbm_2d_fn(), [
        p,
        @Shaders.lit_i(4),
        @Shaders.lit_f(2.0),
        @Shaders.lit_f(0.5),
      ])
      let field = gen_clamp01(
        @Shaders.lit_f(0.5).add(n.mul(@Shaders.lit_f(0.5))),
      )
      let levels = @Shaders.call("max", [
        @Shaders.uniform(id, "levels"),
        @Shaders.lit_f(1.0),
      ])
      let phase = @Shaders.as_local(
        "contour_phase",
        @Shaders.call("fract", [field.mul(levels)]),
      )
      let dist_to_edge = @Shaders.call("min", [
        phase,
        @Shaders.lit_f(1.0).sub(phase),
      ])
      let half_w = @Shaders.call("clamp", [
        @Shaders.uniform(id, "line_width").mul(@Shaders.lit_f(0.5)),
        @Shaders.lit_f(0.005),
        @Shaders.lit_f(0.45),
      ])
      let outside = @Shaders.call_fn(@kit.aa_step_fn(), [
        half_w,
        dist_to_edge,
        @Shaders.lit_f(0.015),
      ])
      let line_mask = @Shaders.lit_f(1.0).sub(outside)
      gen_clamp01(
        gen_mix(
          @Shaders.uniform(id, "bg_color"),
          @Shaders.uniform(id, "fg_color"),
          line_mask,
        ),
      )
    },
  )
}

///|
/// Construct a `ShaderNode` for `contour_lines_def()` with optional uniform overrides.
pub fn contour_lines_node(
  id : String,
  scale~ : Double = 3.0,
  levels~ : Double = 6.0,
  line_width~ : Double = 0.08,
  fg_color~ : ArrayView[Double] = [0.95, 0.92, 0.82, 1.0],
  bg_color~ : ArrayView[Double] = [0.06, 0.09, 0.14, 1.0],
  visible~ : Bool = true,
  opacity~ : Double = 1.0,
  blend_mode~ : @kit.BlendMode = @kit.BlendMode::Normal,
  mask_type~ : @kit.MaskType? = None,
  transform~ : @kit.TransformConfig = @kit.default_transform(),
  children~ : ArrayView[@Shaders.ShaderNode] = [],
) -> @Shaders.ShaderNode {
  @Shaders.ShaderNode::new(
    id,
    contour_lines_def(),
    visible~,
    opacity~,
    blend_mode~,
    mask_type~,
    transform~,
    uniform_values=Map([
      ("scale", @TypeGpu.Value::ScalarF(scale)),
      ("levels", @TypeGpu.Value::ScalarF(levels)),
      ("line_width", @TypeGpu.Value::ScalarF(line_width)),
      ("fg_color", gen_vec4_val(fg_color)),
      ("bg_color", gen_vec4_val(bg_color)),
    ]),
    children~,
  )
}

///|
/// Return all 12 procedural generator `ShaderDef` definitions in canonical order.
pub fn all_generator_defs() -> Array[@Shaders.ShaderDef] {
  [
    aurora_def(),
    mesh_gradient_def(),
    flowing_gradient_def(),
    conic_gradient_def(),
    diamond_gradient_def(),
    color_wheel_def(),
    plasma_noise_def(),
    fractal_noise_def(),
    voronoi_cells_def(),
    dot_grid_def(),
    checkerboard_def(),
    contour_lines_def(),
  ]
}
