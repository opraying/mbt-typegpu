///|
/// Declarative filter and transition `ShaderDef` constructors for
/// `opraying/typegpu/Shaders/Effects`.

///|
fn ft_transparent_black() -> @Shaders.ShaderExpr {
  @Shaders.vec4(
    @Shaders.lit_f(0.0),
    @Shaders.lit_f(0.0),
    @Shaders.lit_f(0.0),
    @Shaders.lit_f(0.0),
  )
}

///|
fn ft_f32_field(
  name : String,
  default_val : Double,
) -> @Shaders.UniformFieldSpec {
  {
    name,
    ty: @Shaders.UniformFieldType::F32,
    default_value: @TypeGpu.Value::ScalarF(default_val),
  }
}

///|
fn ft_vec4_field(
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
fn ft_child_expr(ctx : @Shaders.NodeFragmentCtx) -> @Shaders.ShaderExpr {
  match ctx.child {
    Some(expr) => expr
    None => ft_transparent_black()
  }
}

///|
fn ft_sample_child(
  ctx : @Shaders.NodeFragmentCtx,
  uv : @Shaders.ShaderExpr,
) -> @Shaders.ShaderExpr {
  match ctx.child_tex_key {
    Some(key) =>
      @Shaders.call_fn(@kit.unpremultiply_alpha_fn(), [
        @Shaders.tex_sample(key, @Shaders.LinearClamp, uv),
      ])
    None => ft_child_expr(ctx)
  }
}

///|
fn ft_clamp01(expr : @Shaders.ShaderExpr) -> @Shaders.ShaderExpr {
  @Shaders.call("saturate", [expr])
}

///|
/// 9-tap weighted blur filter over the child RTT texture controlled by `radius`
/// (in logical pixels, divided by viewport size).
pub fn blur_def() -> @Shaders.ShaderDef {
  @Shaders.ShaderDef::new(
    "Blur",
    requires_rtt=true,
    requires_child=true,
    accepts_uv=true,
    uniform_fields=[ft_f32_field("radius", 4.0)],
    build_fragment=fn(ctx : @Shaders.NodeFragmentCtx) -> @Shaders.ShaderExpr {
      match ctx.child_tex_key {
        None => ft_child_expr(ctx)
        Some(key) => {
          let uv = @Shaders.as_local("blur_uv", ctx.uv)
          let vp = @Shaders.call("max", [
            @Shaders.sys("viewport_size"),
            @Shaders.vec2(@Shaders.lit_f(1.0), @Shaders.lit_f(1.0)),
          ])
          let radius = @Shaders.call("max", [
            @Shaders.uniform(ctx.node_id, "radius"),
            @Shaders.lit_f(0.0),
          ])
          let step_uv = @Shaders.as_local(
            "blur_step",
            @Shaders.div(@Shaders.vec2(radius, radius), vp),
          )
          let dx = @Shaders.prop(step_uv, "x")
          let dy = @Shaders.prop(step_uv, "y")
          let neg_dx = @Shaders.neg(dx)
          let neg_dy = @Shaders.neg(dy)
          let zero = @Shaders.lit_f(0.0)
          let taps : Array[(Double, @Shaders.ShaderExpr, @Shaders.ShaderExpr)] = [
            (0.0625, neg_dx, neg_dy),
            (0.125, zero, neg_dy),
            (0.0625, dx, neg_dy),
            (0.125, neg_dx, zero),
            (0.25, zero, zero),
            (0.125, dx, zero),
            (0.0625, neg_dx, dy),
            (0.125, zero, dy),
            (0.0625, dx, dy),
          ]
          let mut acc : @Shaders.ShaderExpr? = None
          for tap in taps {
            let (weight, ox, oy) = tap
            let tap_uv = @Shaders.call("clamp", [
              @Shaders.add(uv, @Shaders.vec2(ox, oy)),
              @Shaders.vec2(@Shaders.lit_f(0.0), @Shaders.lit_f(0.0)),
              @Shaders.vec2(@Shaders.lit_f(1.0), @Shaders.lit_f(1.0)),
            ])
            let weighted = @Shaders.mul(
              @Shaders.tex_sample(key, @Shaders.LinearClamp, tap_uv),
              @Shaders.lit_f(weight),
            )
            acc = match acc {
              None => Some(weighted)
              Some(prev) => Some(@Shaders.add(prev, weighted))
            }
          }
          acc.unwrap()
        }
      }
    },
  )
}

///|
/// Directional chromatic aberration filter sampling R, G, and B channels from
/// `ctx.child_tex_key` at offset UVs computed via `@kit.chromatic_aberration_offset_fn`.
pub fn chromatic_aberration_def() -> @Shaders.ShaderDef {
  @Shaders.ShaderDef::new(
    "ChromaticAberration",
    requires_rtt=true,
    requires_child=true,
    accepts_uv=true,
    uniform_fields=[ft_f32_field("angle", 0.0), ft_f32_field("strength", 0.1)],
    build_fragment=fn(ctx : @Shaders.NodeFragmentCtx) -> @Shaders.ShaderExpr {
      match ctx.child_tex_key {
        None => ft_child_expr(ctx)
        Some(key) => {
          let uv = @Shaders.as_local("ca_uv", ctx.uv)
          let angle = @Shaders.as_local(
            "ca_angle",
            @Shaders.uniform(ctx.node_id, "angle"),
          )
          let strength = @Shaders.as_local(
            "ca_strength",
            @Shaders.uniform(ctx.node_id, "strength"),
          )
          let offset_fn = @kit.chromatic_aberration_offset_fn()
          let uv_r = @Shaders.call_fn(offset_fn, [
            uv,
            angle,
            strength,
            ctx.aspect,
            @Shaders.lit_f(1.0),
          ])
          let uv_g = @Shaders.call_fn(offset_fn, [
            uv,
            angle,
            strength,
            ctx.aspect,
            @Shaders.lit_f(0.0),
          ])
          let uv_b = @Shaders.call_fn(offset_fn, [
            uv,
            angle,
            strength,
            ctx.aspect,
            @Shaders.lit_f(-1.0),
          ])
          let sample_r = @Shaders.call_fn(@kit.unpremultiply_alpha_fn(), [
            @Shaders.tex_sample(key, @Shaders.LinearClamp, uv_r),
          ])
          let sample_g = @Shaders.as_local(
            "ca_green",
            @Shaders.call_fn(@kit.unpremultiply_alpha_fn(), [
              @Shaders.tex_sample(key, @Shaders.LinearClamp, uv_g),
            ]),
          )
          let sample_b = @Shaders.call_fn(@kit.unpremultiply_alpha_fn(), [
            @Shaders.tex_sample(key, @Shaders.LinearClamp, uv_b),
          ])
          @Shaders.vec4(
            @Shaders.prop(sample_r, "r"),
            @Shaders.prop(sample_g, "g"),
            @Shaders.prop(sample_b, "b"),
            @Shaders.prop(sample_g, "a"),
          )
        }
      }
    },
  )
}

///|
/// Ordered Bayer 4x4 (default) or 8x8 (`use_bayer8=true`) dithering and color
/// quantization filter over `ctx.child`.
pub fn dither_def(use_bayer8~ : Bool = false) -> @Shaders.ShaderDef {
  let name = if use_bayer8 { "DitherBayer8" } else { "DitherBayer4" }
  @Shaders.ShaderDef::new(
    name,
    requires_rtt=false,
    requires_child=true,
    accepts_uv=true,
    uniform_fields=[
      ft_f32_field("levels", 4.0),
      ft_f32_field("spread", 1.0),
      ft_f32_field("pixel_size", 1.0),
    ],
    build_fragment=fn(ctx : @Shaders.NodeFragmentCtx) -> @Shaders.ShaderExpr {
      let color = @Shaders.as_local("dither_in", ft_child_expr(ctx))
      let px = @Shaders.call_fn(@kit.viewport_coord_fn(), [
        ctx.uv,
        @Shaders.sys("viewport_size"),
      ])
      let pixel_size = @Shaders.call("max", [
        @Shaders.uniform(ctx.node_id, "pixel_size"),
        @Shaders.lit_f(1.0),
      ])
      let coord = @Shaders.call("floor", [@Shaders.div(px, pixel_size)])
      let bayer_fn = if use_bayer8 {
        @kit.dither_bayer8_fn()
      } else {
        @kit.dither_bayer4_fn()
      }
      let threshold = @Shaders.call_fn(bayer_fn, [coord])
      let levels = @Shaders.call("max", [
        @Shaders.uniform(ctx.node_id, "levels"),
        @Shaders.lit_f(2.0),
      ])
      let steps = @Shaders.as_local(
        "dither_steps",
        @Shaders.sub(levels, @Shaders.lit_f(1.0)),
      )
      let bias = @Shaders.as_local(
        "dither_bias",
        @Shaders.mul(
          @Shaders.sub(threshold, @Shaders.lit_f(0.5)),
          @Shaders.div(@Shaders.uniform(ctx.node_id, "spread"), steps),
        ),
      )
      let offset = @Shaders.vec3(bias, bias, bias)
      let half_vec = @Shaders.vec3(
        @Shaders.lit_f(0.5),
        @Shaders.lit_f(0.5),
        @Shaders.lit_f(0.5),
      )
      let shifted = @Shaders.add(@Shaders.prop(color, "rgb"), offset)
      let quantized = @Shaders.div(
        @Shaders.call("floor", [
          @Shaders.add(@Shaders.mul(shifted, steps), half_vec),
        ]),
        steps,
      )
      let clamped_rgb = @Shaders.call("clamp", [
        quantized,
        @Shaders.vec3(
          @Shaders.lit_f(0.0),
          @Shaders.lit_f(0.0),
          @Shaders.lit_f(0.0),
        ),
        @Shaders.vec3(
          @Shaders.lit_f(1.0),
          @Shaders.lit_f(1.0),
          @Shaders.lit_f(1.0),
        ),
      ])
      let alpha = @Shaders.prop(color, "a")
      let zero_rgb = @Shaders.vec3(
        @Shaders.lit_f(0.0),
        @Shaders.lit_f(0.0),
        @Shaders.lit_f(0.0),
      )
      let out_rgb = @Shaders.call("select", [
        zero_rgb,
        clamped_rgb,
        @Shaders.gt(alpha, @Shaders.lit_f(0.0)),
      ])
      @Shaders.vec4_rgb_a(out_rgb, alpha)
    },
  )
}

///|
/// CRT screen filter combining barrel distortion, horizontal scanline modulation
/// via `@kit.crt_scanline_fn`, and RGB phosphor subpixel triad tinting.
pub fn crt_screen_def() -> @Shaders.ShaderDef {
  @Shaders.ShaderDef::new(
    "CrtScreen",
    requires_rtt=true,
    requires_child=true,
    accepts_uv=true,
    uniform_fields=[
      ft_f32_field("curvature", 0.15),
      ft_f32_field("scanline_freq", 240.0),
      ft_f32_field("scanline_intensity", 0.35),
      ft_f32_field("phosphor_intensity", 0.25),
    ],
    build_fragment=fn(ctx : @Shaders.NodeFragmentCtx) -> @Shaders.ShaderExpr {
      let half_uv = @Shaders.vec2(@Shaders.lit_f(0.5), @Shaders.lit_f(0.5))
      let centered = @Shaders.as_local(
        "crt_centered",
        @Shaders.sub(ctx.uv, half_uv),
      )
      let r2 = @Shaders.call("dot", [centered, centered])
      let warp = @Shaders.add(
        @Shaders.lit_f(1.0),
        @Shaders.mul(
          @Shaders.uniform(ctx.node_id, "curvature"),
          @Shaders.sub(r2, @Shaders.lit_f(0.5)),
        ),
      )
      let distorted = @Shaders.as_local(
        "crt_uv",
        @Shaders.add(@Shaders.mul(centered, warp), half_uv),
      )
      let dx = @Shaders.prop(distorted, "x")
      let dy = @Shaders.prop(distorted, "y")
      let in_x = @Shaders.mul(
        @Shaders.call("step", [@Shaders.lit_f(0.0), dx]),
        @Shaders.call("step", [dx, @Shaders.lit_f(1.0)]),
      )
      let in_y = @Shaders.mul(
        @Shaders.call("step", [@Shaders.lit_f(0.0), dy]),
        @Shaders.call("step", [dy, @Shaders.lit_f(1.0)]),
      )
      let bounds = @Shaders.as_local("crt_bounds", @Shaders.mul(in_x, in_y))
      let clamped_uv = @Shaders.call("clamp", [
        distorted,
        @Shaders.vec2(@Shaders.lit_f(0.0), @Shaders.lit_f(0.0)),
        @Shaders.vec2(@Shaders.lit_f(1.0), @Shaders.lit_f(1.0)),
      ])
      let sampled = @Shaders.as_local(
        "crt_src",
        ft_sample_child(ctx, clamped_uv),
      )
      let scanline = @Shaders.call_fn(@kit.crt_scanline_fn(), [
        dy,
        @Shaders.uniform(ctx.node_id, "scanline_freq"),
        @Shaders.uniform(ctx.node_id, "scanline_intensity"),
      ])
      let px = @Shaders.prop(
        @Shaders.call_fn(@kit.viewport_coord_fn(), [
          distorted,
          @Shaders.sys("viewport_size"),
        ]),
        "x",
      )
      let triad_step = 2.0943951023931953
      let phase = @Shaders.as_local(
        "crt_phase",
        @Shaders.mul(px, @Shaders.lit_f(triad_step)),
      )
      let triad_r = @Shaders.add(
        @Shaders.lit_f(0.85),
        @Shaders.mul(@Shaders.lit_f(0.15), @Shaders.call("cos", [phase])),
      )
      let triad_g = @Shaders.add(
        @Shaders.lit_f(0.85),
        @Shaders.mul(
          @Shaders.lit_f(0.15),
          @Shaders.call("cos", [@Shaders.sub(phase, @Shaders.lit_f(triad_step))]),
        ),
      )
      let triad_b = @Shaders.add(
        @Shaders.lit_f(0.85),
        @Shaders.mul(
          @Shaders.lit_f(0.15),
          @Shaders.call("cos", [@Shaders.add(phase, @Shaders.lit_f(triad_step))]),
        ),
      )
      let phosphor = @Shaders.call("mix", [
        @Shaders.vec3(
          @Shaders.lit_f(1.0),
          @Shaders.lit_f(1.0),
          @Shaders.lit_f(1.0),
        ),
        @Shaders.vec3(triad_r, triad_g, triad_b),
        @Shaders.uniform(ctx.node_id, "phosphor_intensity"),
      ])
      let modulated_rgb = @Shaders.mul(
        @Shaders.mul(
          @Shaders.prop(sampled, "rgb"),
          @Shaders.mul(scanline, bounds),
        ),
        phosphor,
      )
      @Shaders.vec4_rgb_a(
        modulated_rgb,
        @Shaders.mul(@Shaders.prop(sampled, "a"), bounds),
      )
    },
  )
}

///|
/// Animated shadow-weighted film grain filter over `ctx.child` via `@kit.film_grain_fn`.
pub fn film_grain_def() -> @Shaders.ShaderDef {
  @Shaders.ShaderDef::new(
    "FilmGrain",
    requires_rtt=false,
    requires_child=true,
    accepts_uv=true,
    uniform_fields=[
      ft_f32_field("strength", 0.35),
      ft_f32_field("bias", 1.5),
      ft_f32_field("speed", 1.0),
    ],
    build_fragment=fn(ctx : @Shaders.NodeFragmentCtx) -> @Shaders.ShaderExpr {
      let anim_time = @Shaders.mul(
        @Shaders.sys("time"),
        @Shaders.uniform(ctx.node_id, "speed"),
      )
      @Shaders.call_fn(@kit.film_grain_fn(), [
        ft_child_expr(ctx),
        ctx.uv,
        @Shaders.sys("viewport_size"),
        @Shaders.uniform(ctx.node_id, "strength"),
        @Shaders.uniform(ctx.node_id, "bias"),
        anim_time,
      ])
    },
  )
}

///|
/// Pointwise brightness and contrast adjustment over `ctx.child` using
/// `@kit.adjust_brightness_contrast_fn`.
pub fn brightness_contrast_def() -> @Shaders.ShaderDef {
  @Shaders.ShaderDef::new(
    "BrightnessContrast",
    requires_rtt=false,
    requires_child=true,
    uniform_fields=[
      ft_f32_field("brightness", 0.0),
      ft_f32_field("contrast", 0.0),
    ],
    build_fragment=fn(ctx : @Shaders.NodeFragmentCtx) -> @Shaders.ShaderExpr {
      @Shaders.call_fn(@kit.adjust_brightness_contrast_fn(), [
        ft_child_expr(ctx),
        @Shaders.uniform(ctx.node_id, "brightness"),
        @Shaders.uniform(ctx.node_id, "contrast"),
      ])
    },
  )
}

///|
/// Pointwise shadow/highlight two-color duotone gradient remap over `ctx.child`
/// using `@kit.duotone_fn`.
pub fn duotone_def() -> @Shaders.ShaderDef {
  @Shaders.ShaderDef::new(
    "Duotone",
    requires_rtt=false,
    requires_child=true,
    uniform_fields=[
      ft_vec4_field("dark_color", 0.08, 0.06, 0.18, 1.0),
      ft_vec4_field("light_color", 0.95, 0.85, 0.55, 1.0),
      ft_f32_field("blend", 0.5),
    ],
    build_fragment=fn(ctx : @Shaders.NodeFragmentCtx) -> @Shaders.ShaderExpr {
      @Shaders.call_fn(@kit.duotone_fn(), [
        ft_child_expr(ctx),
        @Shaders.uniform(ctx.node_id, "dark_color"),
        @Shaders.uniform(ctx.node_id, "light_color"),
        @Shaders.uniform(ctx.node_id, "blend"),
      ])
    },
  )
}

///|
/// Pointwise aspect-corrected edge darkening filter over `ctx.child` using
/// `@kit.vignette_factor_fn`.
pub fn vignette_def() -> @Shaders.ShaderDef {
  @Shaders.ShaderDef::new(
    "Vignette",
    requires_rtt=false,
    requires_child=true,
    accepts_uv=true,
    uniform_fields=[ft_f32_field("radius", 0.5), ft_f32_field("intensity", 0.6)],
    build_fragment=fn(ctx : @Shaders.NodeFragmentCtx) -> @Shaders.ShaderExpr {
      let color = @Shaders.as_local("vig_in", ft_child_expr(ctx))
      let factor = @Shaders.call_fn(@kit.vignette_factor_fn(), [
        ctx.uv,
        ctx.aspect,
        @Shaders.uniform(ctx.node_id, "radius"),
        @Shaders.uniform(ctx.node_id, "intensity"),
      ])
      @Shaders.vec4_rgb_a(
        @Shaders.mul(@Shaders.prop(color, "rgb"), factor),
        @Shaders.prop(color, "a"),
      )
    },
  )
}

///|
/// Geometric wipe transition patterns supported by `wipe_transition_def`.
#derive(Eq, Debug)
pub(all) enum WipeKind {
  Linear
  Radial
  Diamond
  Checker
  BlockDissolve
}

///|
fn wipe_kind_name(kind : WipeKind) -> String {
  match kind {
    Linear => "WipeLinear"
    Radial => "WipeRadial"
    Diamond => "WipeDiamond"
    Checker => "WipeChecker"
    BlockDissolve => "WipeBlockDissolve"
  }
}

///|
fn wipe_field_expr(
  kind : WipeKind,
  ctx : @Shaders.NodeFragmentCtx,
) -> @Shaders.ShaderExpr {
  let uv = @Shaders.as_local("wipe_uv", ctx.uv)
  let half_uv = @Shaders.vec2(@Shaders.lit_f(0.5), @Shaders.lit_f(0.5))
  match kind {
    Linear => {
      let rad = @Shaders.call("radians", [
        @Shaders.uniform(ctx.node_id, "angle"),
      ])
      let dir = @Shaders.as_local(
        "wipe_dir",
        @Shaders.vec2(@Shaders.call("cos", [rad]), @Shaders.call("sin", [rad])),
      )
      let centered = @Shaders.sub(uv, half_uv)
      let proj = @Shaders.call("dot", [centered, dir])
      let span = @Shaders.call("max", [
        @Shaders.add(
          @Shaders.call("abs", [@Shaders.prop(dir, "x")]),
          @Shaders.call("abs", [@Shaders.prop(dir, "y")]),
        ),
        @Shaders.lit_f(1.0e-5),
      ])
      ft_clamp01(@Shaders.add(@Shaders.lit_f(0.5), @Shaders.div(proj, span)))
    }
    Radial => {
      let centered = @Shaders.as_local("wipe_c", @Shaders.sub(uv, half_uv))
      let aspect_c = @Shaders.vec2(
        @Shaders.mul(@Shaders.prop(centered, "x"), ctx.aspect),
        @Shaders.prop(centered, "y"),
      )
      let max_r = @Shaders.mul(
        @Shaders.lit_f(0.5),
        @Shaders.call("sqrt", [
          @Shaders.add(
            @Shaders.mul(ctx.aspect, ctx.aspect),
            @Shaders.lit_f(1.0),
          ),
        ]),
      )
      ft_clamp01(
        @Shaders.div(
          @Shaders.call("length", [aspect_c]),
          @Shaders.call("max", [max_r, @Shaders.lit_f(1.0e-5)]),
        ),
      )
    }
    Diamond => {
      let centered = @Shaders.as_local("wipe_c", @Shaders.sub(uv, half_uv))
      ft_clamp01(
        @Shaders.add(
          @Shaders.call("abs", [@Shaders.prop(centered, "x")]),
          @Shaders.call("abs", [@Shaders.prop(centered, "y")]),
        ),
      )
    }
    Checker => {
      let cells = @Shaders.call("max", [
        @Shaders.uniform(ctx.node_id, "scale"),
        @Shaders.lit_f(1.0),
      ])
      let grid = @Shaders.as_local(
        "wipe_grid",
        @Shaders.call_fn(@kit.tile_grid_fn(), [@Shaders.mul(uv, cells)]),
      )
      let cell_sum = @Shaders.as_local(
        "wipe_sum",
        @Shaders.add(@Shaders.prop(grid, "z"), @Shaders.prop(grid, "w")),
      )
      let parity = @Shaders.call("abs", [
        @Shaders.sub(
          cell_sum,
          @Shaders.mul(
            @Shaders.lit_f(2.0),
            @Shaders.call("floor", [@Shaders.mul(cell_sum, @Shaders.lit_f(0.5))]),
          ),
        ),
      ])
      let cell_d = ft_clamp01(
        @Shaders.mul(
          @Shaders.lit_f(2.0),
          @Shaders.call("max", [
            @Shaders.call("abs", [
              @Shaders.sub(@Shaders.prop(grid, "x"), @Shaders.lit_f(0.5)),
            ]),
            @Shaders.call("abs", [
              @Shaders.sub(@Shaders.prop(grid, "y"), @Shaders.lit_f(0.5)),
            ]),
          ]),
        ),
      )
      ft_clamp01(
        @Shaders.add(
          @Shaders.mul(parity, @Shaders.lit_f(0.5)),
          @Shaders.mul(cell_d, @Shaders.lit_f(0.5)),
        ),
      )
    }
    BlockDissolve => {
      let cells = @Shaders.call("max", [
        @Shaders.uniform(ctx.node_id, "scale"),
        @Shaders.lit_f(1.0),
      ])
      let grid = @Shaders.as_local(
        "dissolve_grid",
        @Shaders.call_fn(@kit.tile_grid_fn(), [@Shaders.mul(uv, cells)]),
      )
      let h = @Shaders.add(
        @Shaders.mul(@Shaders.prop(grid, "z"), @Shaders.lit_f(12.9898)),
        @Shaders.mul(@Shaders.prop(grid, "w"), @Shaders.lit_f(78.233)),
      )
      @Shaders.call("fract", [
        @Shaders.mul(@Shaders.call("sin", [h]), @Shaders.lit_f(43758.5453)),
      ])
    }
  }
}

///|
/// Pointwise transition `ShaderDef` modulating `ctx.child` visibility by
/// `progress` (`[0, 1]`) and `softness` across all five `WipeKind` shapes.
pub fn wipe_transition_def(kind~ : WipeKind = Linear) -> @Shaders.ShaderDef {
  @Shaders.ShaderDef::new(
    wipe_kind_name(kind),
    requires_rtt=false,
    requires_child=true,
    accepts_uv=true,
    uniform_fields=[
      ft_f32_field("progress", 0.5),
      ft_f32_field("softness", 0.05),
      ft_f32_field("angle", 0.0),
      ft_f32_field("scale", 8.0),
    ],
    build_fragment=fn(ctx : @Shaders.NodeFragmentCtx) -> @Shaders.ShaderExpr {
      let child = @Shaders.as_local("wipe_in", ft_child_expr(ctx))
      let field = wipe_field_expr(kind, ctx)
      let progress = ft_clamp01(@Shaders.uniform(ctx.node_id, "progress"))
      let width = @Shaders.as_local(
        "wipe_width",
        @Shaders.call("max", [
          @Shaders.uniform(ctx.node_id, "softness"),
          @Shaders.lit_f(1.0e-5),
        ]),
      )
      let threshold = @Shaders.call("mix", [
        @Shaders.neg(width),
        @Shaders.add(@Shaders.lit_f(1.0), width),
        progress,
      ])
      let mask = @Shaders.as_local(
        "wipe_mask",
        @Shaders.call_fn(@kit.aa_step_fn(), [field, threshold, width]),
      )
      @Shaders.vec4_rgb_a(
        @Shaders.prop(child, "rgb"),
        @Shaders.mul(@Shaders.prop(child, "a"), mask),
      )
    },
  )
}
