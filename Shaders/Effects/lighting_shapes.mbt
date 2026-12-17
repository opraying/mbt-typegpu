///|
/// Declarative `ShaderDef` constructors for lighting, glass/frost, shadow/glow,
/// volumetric rays, metaball goo, and anti-aliased SDF shape generators.

///|
fn ls_f(v : Double) -> @Shaders.ShaderExpr {
  @Shaders.lit_f(v)
}

///|
fn ls_v2(
  x : @Shaders.ShaderExpr,
  y : @Shaders.ShaderExpr,
) -> @Shaders.ShaderExpr {
  @Shaders.vec2(x, y)
}

///|
fn ls_v3(
  x : @Shaders.ShaderExpr,
  y : @Shaders.ShaderExpr,
  z : @Shaders.ShaderExpr,
) -> @Shaders.ShaderExpr {
  @Shaders.vec3(x, y, z)
}

///|
fn ls_v4_rgb_a(
  rgb : @Shaders.ShaderExpr,
  a : @Shaders.ShaderExpr,
) -> @Shaders.ShaderExpr {
  @Shaders.vec4_rgb_a(rgb, a)
}

///|
fn ls_u(ctx : @Shaders.NodeFragmentCtx, name : String) -> @Shaders.ShaderExpr {
  @Shaders.uniform(ctx.node_id, name)
}

///|
fn ls_loc(hint : String, e : @Shaders.ShaderExpr) -> @Shaders.ShaderExpr {
  @Shaders.as_local(hint, e)
}

///|
fn ls_zero_vec4() -> @Shaders.ShaderExpr {
  @Shaders.vec4(ls_f(0.0), ls_f(0.0), ls_f(0.0), ls_f(0.0))
}

///|
fn ls_mix(
  a : @Shaders.ShaderExpr,
  b : @Shaders.ShaderExpr,
  t : @Shaders.ShaderExpr,
) -> @Shaders.ShaderExpr {
  @Shaders.call("mix", [a, b, t])
}

///|
fn ls_clamp01(x : @Shaders.ShaderExpr) -> @Shaders.ShaderExpr {
  @Shaders.call("saturate", [x])
}

///|
fn ls_max(
  a : @Shaders.ShaderExpr,
  b : @Shaders.ShaderExpr,
) -> @Shaders.ShaderExpr {
  @Shaders.call("max", [a, b])
}

///|
fn ls_sin(x : @Shaders.ShaderExpr) -> @Shaders.ShaderExpr {
  @Shaders.call("sin", [x])
}

///|
fn ls_cos(x : @Shaders.ShaderExpr) -> @Shaders.ShaderExpr {
  @Shaders.call("cos", [x])
}

///|
fn ls_sqrt(x : @Shaders.ShaderExpr) -> @Shaders.ShaderExpr {
  @Shaders.call("sqrt", [x])
}

///|
fn ls_pow(
  a : @Shaders.ShaderExpr,
  b : @Shaders.ShaderExpr,
) -> @Shaders.ShaderExpr {
  @Shaders.call("pow", [a, b])
}

///|
fn ls_exp(x : @Shaders.ShaderExpr) -> @Shaders.ShaderExpr {
  @Shaders.call("exp", [x])
}

///|
fn ls_fract(x : @Shaders.ShaderExpr) -> @Shaders.ShaderExpr {
  @Shaders.call("fract", [x])
}

///|
fn ls_radians(deg : @Shaders.ShaderExpr) -> @Shaders.ShaderExpr {
  @Shaders.call("radians", [deg])
}

///|
fn ls_f_field(name : String, value : Double) -> @Shaders.UniformFieldSpec {
  {
    name,
    ty: @Shaders.UniformFieldType::F32,
    default_value: @TypeGpu.Value::ScalarF(value),
  }
}

///|
fn ls_v2_field(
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
fn ls_v3_field(
  name : String,
  r : Double,
  g : Double,
  b : Double,
) -> @Shaders.UniformFieldSpec {
  {
    name,
    ty: @Shaders.UniformFieldType::Vec3f,
    default_value: @TypeGpu.Value::VecOf([r, g, b]),
  }
}

///|
fn ls_v4_field(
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
/// Build a child-sampling closure for filter shaders: uses `tex_sample` at
/// arbitrary distorted UVs when `ctx.child_tex_key` is present, and otherwise
/// falls back cleanly to a memoized `ctx.child` expression or transparent black.
fn ls_make_child_sampler(
  ctx : @Shaders.NodeFragmentCtx,
) -> (@Shaders.ShaderExpr) -> @Shaders.ShaderExpr {
  match ctx.child_tex_key {
    Some(key) =>
      tap_uv => {
        @Shaders.call_fn(@kit.unpremultiply_alpha_fn(), [
          @Shaders.tex_sample(key, @Shaders.LinearClamp, tap_uv),
        ])
      }
    None => {
      let cached = ls_loc("child_src", ctx.child.unwrap_or(ls_zero_vec4()))
      _tap_uv => cached
    }
  }
}

///|
/// Golden-angle 5-tap Vogel disk offsets in normalized radius `[0, 1]`.
let ls_vogel_5_offsets : Array[(Double, Double)] = [
  (0.0, 0.0),
  (0.45 * @math.cos(2.399963229728653), 0.45 * @math.sin(2.399963229728653)),
  (0.67 * @math.cos(4.799926459457306), 0.67 * @math.sin(4.799926459457306)),
  (0.84 * @math.cos(7.199889689185959), 0.84 * @math.sin(7.199889689185959)),
  (0.98 * @math.cos(9.599852918914612), 0.98 * @math.sin(9.599852918914612)),
]

///|
/// Optically refracted glass lens filter over a child node using an SDF
/// rounded rectangle, multi-tap Vogel sampling, and `@kit.glass_composite_fn()`.
pub fn glass_def() -> @Shaders.ShaderDef {
  @Shaders.ShaderDef::new(
    "Glass",
    requires_rtt=true,
    requires_child=true,
    uniform_fields=[
      ls_f_field("scale", 1.0),
      ls_f_field("rotation", 0.0),
      ls_f_field("refraction", 0.6),
      ls_f_field("edge_softness", 0.1),
      ls_f_field("highlight", 0.25),
      ls_f_field("fresnel", 0.35),
      ls_v3_field("tint_color", 0.85, 0.93, 1.0),
    ],
    build_fragment=fn(ctx) {
      let sample_tap = ls_make_child_sampler(ctx)
      let safe_scale = ls_loc(
        "glass_scale",
        ls_max(ls_u(ctx, "scale"), ls_f(0.001)),
      )
      let sdf_uv = @Shaders.call_fn(@kit.sdf_space_uv_fn(), [
        ls_v2(ls_f(0.5), ls_f(0.5)),
        safe_scale,
        ls_u(ctx, "rotation"),
        ctx.uv,
        ctx.aspect,
      ])
      let p = ls_loc("glass_p", sdf_uv.sub(ls_v2(ls_f(0.5), ls_f(0.5))))
      let box_size = ls_v2(ls_f(0.32), ls_f(0.22))
      let corner_r = ls_f(0.08)
      let eps = ls_f(0.004)
      let sdf_c = ls_loc(
        "glass_sdf",
        @Shaders.call_fn(@Sdf.sd_rounded_box2d_fn(), [p, box_size, corner_r]).mul(
          safe_scale,
        ),
      )
      let sdf_x = @Shaders.call_fn(@Sdf.sd_rounded_box2d_fn(), [
        p.add(ls_v2(eps, ls_f(0.0))),
        box_size,
        corner_r,
      ]).mul(safe_scale)
      let sdf_y = @Shaders.call_fn(@Sdf.sd_rounded_box2d_fn(), [
        p.add(ls_v2(ls_f(0.0), eps)),
        box_size,
        corner_r,
      ]).mul(safe_scale)
      let grad_x = ls_loc("glass_gx", sdf_x.sub(sdf_c).div(eps))
      let grad_y = ls_loc("glass_gy", sdf_y.sub(sdf_c).div(eps))
      let safe_aspect = ls_loc("glass_aspect", ls_max(ctx.aspect, ls_f(1.0e-5)))
      let refr_uv = ls_loc(
        "glass_ruv",
        ctx.uv.sub(
          ls_v2(grad_x.div(safe_aspect), grad_y).mul(
            ls_u(ctx, "refraction").mul(ls_f(0.04)),
          ),
        ),
      )
      let base_color = ls_loc("glass_base", sample_tap(ctx.uv))
      let blur_radius = ls_loc(
        "glass_rad",
        ls_u(ctx, "refraction").mul(ls_f(0.008)).add(ls_f(0.002)),
      )
      let mut tap_sum = ls_zero_vec4()
      for offset in ls_vogel_5_offsets {
        let (ox, oy) = offset
        let tap_uv = refr_uv.add(ls_v2(ls_f(ox), ls_f(oy)).mul(blur_radius))
        tap_sum = tap_sum.add(sample_tap(tap_uv))
      }
      let blurred = ls_loc("glass_blur", tap_sum.mul(ls_f(0.2)))
      let vp_size = ls_max(
        @Shaders.sys("viewport_size"),
        ls_v2(ls_f(1.0), ls_f(1.0)),
      )
      @Shaders.call_fn(@kit.glass_composite_fn(), [
        base_color,
        blurred,
        sdf_c,
        safe_scale,
        grad_x,
        grad_y,
        vp_size,
        ls_u(ctx, "edge_softness"),
        ls_f(300.0),
        ls_u(ctx, "highlight"),
        ls_v3(ls_f(1.0), ls_f(1.0), ls_f(1.0)),
        ls_f(0.3),
        ls_u(ctx, "fresnel"),
        ls_v3(ls_f(1.0), ls_f(1.0), ls_f(1.0)),
        ls_f(0.35),
        ls_f(0.25),
        ls_u(ctx, "tint_color"),
        ls_f(0.25),
        ls_f(1.0),
        ls_f(0.0),
        ls_f(1.0),
      ])
    },
  )
}

///|
/// Fluted glass distortion filter sampling the child with periodic cylindrical
/// rib waves, chromatic RGB offset, and specular rib highlights.
pub fn fluted_glass_def() -> @Shaders.ShaderDef {
  @Shaders.ShaderDef::new(
    "FlutedGlass",
    requires_rtt=true,
    requires_child=true,
    uniform_fields=[
      ls_f_field("frequency", 12.0),
      ls_f_field("refraction", 0.35),
      ls_f_field("aberration", 0.2),
      ls_f_field("softness", 0.5),
      ls_f_field("highlight", 0.25),
      ls_f_field("angle", 0.0),
      ls_v3_field("highlight_color", 1.0, 1.0, 1.0),
    ],
    build_fragment=fn(ctx) {
      let sample_tap = ls_make_child_sampler(ctx)
      let ang = ls_u(ctx, "angle")
      let rad = ls_loc("flute_rad", ls_radians(ang))
      let ca = ls_loc("flute_ca", ls_cos(rad))
      let sa = ls_loc("flute_sa", ls_sin(rad))
      let centered = ls_loc(
        "flute_c",
        ls_v2(
          ctx.uv.prop("x").sub(ls_f(0.5)).mul(ctx.aspect),
          ctx.uv.prop("y").sub(ls_f(0.5)),
        ),
      )
      let rot_x = centered.prop("x").mul(ca).add(centered.prop("y").mul(sa))
      let rot_y = centered.prop("y").mul(ca).sub(centered.prop("x").mul(sa))
      let phase = ls_loc(
        "flute_phase",
        ls_fract(rot_x.mul(ls_u(ctx, "frequency"))).sub(ls_f(0.5)),
      )
      let softness = ls_clamp01(ls_u(ctx, "softness"))
      let slope = ls_loc(
        "flute_slope",
        ls_sin(phase.mul(ls_f(6.283185307179586))).mul(
          ls_mix(ls_f(1.0), ls_f(0.45), softness),
        ),
      )
      let wave = ls_sin(
        rot_y.mul(ls_f(9.42477796076938)).add(@Shaders.sys("time")),
      ).mul(ls_f(0.05))
      let disp = slope.add(wave).mul(ls_u(ctx, "refraction")).mul(ls_f(0.04))
      let refract_uv = ls_loc("flute_uv", ctx.uv.add(ls_v2(ca, sa).mul(disp)))
      let ab_strength = ls_loc(
        "flute_ab",
        ls_u(ctx, "aberration").mul(ls_f(0.15)),
      )
      let uv_r = @Shaders.call_fn(@kit.chromatic_aberration_offset_fn(), [
        refract_uv,
        ang,
        ab_strength,
        ctx.aspect,
        ls_f(1.0),
      ])
      let uv_b = @Shaders.call_fn(@kit.chromatic_aberration_offset_fn(), [
        refract_uv,
        ang,
        ab_strength,
        ctx.aspect,
        ls_f(-1.0),
      ])
      let s_r = sample_tap(uv_r)
      let s_g = ls_loc("flute_g", sample_tap(refract_uv))
      let s_b = sample_tap(uv_b)
      let spec = ls_loc(
        "flute_spec",
        ls_pow(ls_clamp01(slope.mul(ls_f(0.5)).add(ls_f(0.5))), ls_f(8.0)).mul(
          ls_u(ctx, "highlight"),
        ),
      )
      let rgb = ls_v3(s_r.prop("x"), s_g.prop("y"), s_b.prop("z")).add(
        ls_u(ctx, "highlight_color").mul(spec),
      )
      let alpha = ls_clamp01(s_g.prop("w").add(spec.mul(ls_f(0.25))))
      ls_v4_rgb_a(rgb, alpha)
    },
  )
}

///|
/// Frosted diffusion filter combining `@Noise.scramble_seed2_fn()` / `@Noise.u32_to_01_fn()`
/// pixel jitter with spiral multi-tap sampling, tint, and opacity control.
pub fn frost_def() -> @Shaders.ShaderDef {
  @Shaders.ShaderDef::new(
    "Frost",
    requires_rtt=true,
    requires_child=true,
    uniform_fields=[
      ls_f_field("blur_radius", 0.02),
      ls_f_field("grain", 0.6),
      ls_v3_field("tint_color", 0.88, 0.94, 1.0),
      ls_f_field("tint_intensity", 0.25),
      ls_f_field("opacity", 1.0),
    ],
    build_fragment=fn(ctx) {
      let sample_tap = ls_make_child_sampler(ctx)
      let seed2 = ls_loc(
        "frost_seed",
        @Shaders.call_fn(@Noise.scramble_seed2_fn(), [ctx.uv]),
      )
      let jx = ls_loc(
        "frost_jx",
        @Shaders.call_fn(@Noise.u32_to_01_fn(), [seed2.prop("x")]).sub(
          ls_f(0.5),
        ),
      )
      let jy = ls_loc(
        "frost_jy",
        @Shaders.call_fn(@Noise.u32_to_01_fn(), [seed2.prop("y")]).sub(
          ls_f(0.5),
        ),
      )
      let rad = ls_loc("frost_rad", ls_max(ls_u(ctx, "blur_radius"), ls_f(0.0)))
      let grain = ls_clamp01(ls_u(ctx, "grain"))
      let mut acc = ls_zero_vec4()
      for i, offset in ls_vogel_5_offsets {
        let (ox, oy) = offset
        let ang = i.to_double() * 1.2566370614359172
        let ca = @math.cos(ang)
        let sa = @math.sin(ang)
        let rx = jx.mul(ls_f(ca)).sub(jy.mul(ls_f(sa)))
        let ry = jx.mul(ls_f(sa)).add(jy.mul(ls_f(ca)))
        let tap_off = ls_v2(ls_f(ox), ls_f(oy))
          .add(ls_v2(rx, ry).mul(grain))
          .mul(rad)
        acc = acc.add(sample_tap(ctx.uv.add(tap_off)))
      }
      let avg = ls_loc("frost_avg", acc.mul(ls_f(0.2)))
      let rgb = ls_mix(
        avg.prop("xyz"),
        ls_u(ctx, "tint_color"),
        ls_clamp01(ls_u(ctx, "tint_intensity")),
      )
      let out_a = avg.prop("w").mul(ls_clamp01(ls_u(ctx, "opacity")))
      ls_v4_rgb_a(rgb, out_a)
    },
  )
}

///|
/// Drop-shadow filter that offsets UV by `shadow_offset`, blurs alpha from the
/// child silhouette, and composites the shadow behind the unpremultiplied child.
pub fn drop_shadow_def() -> @Shaders.ShaderDef {
  @Shaders.ShaderDef::new(
    "DropShadow",
    requires_rtt=true,
    requires_child=true,
    uniform_fields=[
      ls_v2_field("shadow_offset", 0.03, -0.03),
      ls_v4_field("shadow_color", 0.0, 0.0, 0.0, 0.65),
      ls_f_field("blur_radius", 0.015),
      ls_f_field("intensity", 1.0),
    ],
    build_fragment=fn(ctx) {
      let sample_tap = ls_make_child_sampler(ctx)
      let fg = ls_loc("ds_fg", sample_tap(ctx.uv))
      let sh_uv = ls_loc("ds_uv", ctx.uv.sub(ls_u(ctx, "shadow_offset")))
      let r = ls_loc("ds_rad", ls_max(ls_u(ctx, "blur_radius"), ls_f(0.0)))
      let tap_dirs : Array[(Double, Double)] = [
        (0.0, 0.0),
        (1.0, 0.0),
        (-1.0, 0.0),
        (0.0, 1.0),
        (0.0, -1.0),
      ]
      let mut a_sum = ls_f(0.0)
      for dir in tap_dirs {
        let (dx, dy) = dir
        let s = sample_tap(sh_uv.add(ls_v2(ls_f(dx), ls_f(dy)).mul(r)))
        a_sum = a_sum.add(s.prop("w"))
      }
      let sh_col = ls_u(ctx, "shadow_color")
      let sh_alpha = ls_loc(
        "ds_sh_a",
        ls_clamp01(
          a_sum.mul(ls_f(0.2)).mul(sh_col.prop("w")).mul(ls_u(ctx, "intensity")),
        ),
      )
      let fg_a = fg.prop("w")
      let inv_fg = ls_f(1.0).sub(fg_a)
      let out_a = ls_loc("ds_out_a", fg_a.add(sh_alpha.mul(inv_fg)))
      let premul_rgb = fg
        .prop("xyz")
        .mul(fg_a)
        .add(sh_col.prop("xyz").mul(sh_alpha.mul(inv_fg)))
      let out_rgb = premul_rgb.div(ls_max(out_a, ls_f(0.0001)))
      ls_v4_rgb_a(out_rgb, out_a)
    },
  )
}

///|
/// Radial additive bloom filter extracting bright child taps above `threshold`
/// across an 8-tap ring of `radius` and scaling by `intensity * glow_color`.
pub fn glow_def() -> @Shaders.ShaderDef {
  @Shaders.ShaderDef::new(
    "Glow",
    requires_rtt=true,
    requires_child=true,
    uniform_fields=[
      ls_f_field("threshold", 0.35),
      ls_f_field("intensity", 1.2),
      ls_f_field("radius", 0.025),
      ls_v3_field("glow_color", 1.0, 0.85, 0.55),
    ],
    build_fragment=fn(ctx) {
      let sample_tap = ls_make_child_sampler(ctx)
      let base = ls_loc("glow_base", sample_tap(ctx.uv))
      let r = ls_loc("glow_rad", ls_max(ls_u(ctx, "radius"), ls_f(0.0)))
      let thresh = ls_u(ctx, "threshold")
      let denom = ls_loc("glow_den", ls_max(ls_f(1.0).sub(thresh), ls_f(0.001)))
      let mut bloom_rgb = ls_v3(ls_f(0.0), ls_f(0.0), ls_f(0.0))
      let mut bloom_a = ls_f(0.0)
      for i in 0..<8 {
        let ang = i.to_double() * 0.7853981633974483
        let ring = if i % 2 == 0 { 1.0 } else { 0.55 }
        let dx = @math.cos(ang) * ring
        let dy = @math.sin(ang) * ring
        let s = ls_loc(
          "glow_s",
          sample_tap(ctx.uv.add(ls_v2(ls_f(dx), ls_f(dy)).mul(r))),
        )
        let lum = @Shaders.call_fn(@kit.luminance_fn(), [s.prop("xyz")]).mul(
          s.prop("w"),
        )
        let bright = ls_clamp01(ls_max(lum.sub(thresh), ls_f(0.0)).div(denom))
        bloom_rgb = bloom_rgb.add(s.prop("xyz").mul(bright))
        bloom_a = bloom_a.add(s.prop("w").mul(bright))
      }
      let scale_fac = ls_loc(
        "glow_fac",
        ls_u(ctx, "intensity").mul(ls_f(0.125)),
      )
      let added_rgb = bloom_rgb.mul(ls_u(ctx, "glow_color")).mul(scale_fac)
      let out_rgb = base.prop("xyz").add(added_rgb)
      let out_a = ls_clamp01(base.prop("w").add(bloom_a.mul(scale_fac)))
      ls_v4_rgb_a(out_rgb, out_a)
    },
  )
}

///|
/// Volumetric radial light-ray generator radiating from `light_pos`, modulating
/// directional `@kit.fbm_2d_fn()` noise by exponential radial falloff.
pub fn godrays_def() -> @Shaders.ShaderDef {
  @Shaders.ShaderDef::new(
    "Godrays",
    requires_rtt=false,
    requires_child=false,
    accepts_uv=true,
    uniform_fields=[
      ls_v2_field("light_pos", 0.5, 0.25),
      ls_f_field("density", 6.0),
      ls_f_field("intensity", 0.85),
      ls_f_field("falloff", 1.8),
      ls_f_field("speed", 0.4),
      ls_v3_field("ray_color", 0.95, 0.88, 0.65),
      ls_v4_field("bg_color", 0.02, 0.04, 0.09, 0.2),
    ],
    build_fragment=fn(ctx) {
      let lp = ls_u(ctx, "light_pos")
      let dx = ls_loc(
        "gr_dx",
        ctx.uv.prop("x").sub(lp.prop("x")).mul(ctx.aspect),
      )
      let dy = ls_loc("gr_dy", ctx.uv.prop("y").sub(lp.prop("y")))
      let dist = ls_loc(
        "gr_dist",
        ls_sqrt(dx.mul(dx).add(dy.mul(dy)).add(ls_f(0.0001))),
      )
      let dir_x = ls_loc("gr_ux", dx.div(dist))
      let dir_y = ls_loc("gr_uy", dy.div(dist))
      let t_shift = ls_loc(
        "gr_t",
        @Shaders.sys("time").mul(ls_u(ctx, "speed")).mul(ls_f(0.35)),
      )
      let dens = ls_u(ctx, "density")
      let n1 = @Shaders.call_fn(@kit.fbm_2d_fn(), [
        ls_v2(dir_x.mul(dens).add(t_shift), dir_y.mul(dens).sub(t_shift)),
        @Shaders.lit_i(3),
        ls_f(2.0),
        ls_f(0.5),
      ])
      let n2 = @Shaders.call_fn(@kit.fbm_2d_fn(), [
        ls_v2(
          dir_x.mul(dens).mul(ls_f(2.1)).sub(t_shift.mul(ls_f(0.7))),
          dir_y.mul(dens).mul(ls_f(2.1)).add(t_shift.mul(ls_f(0.5))),
        ),
        @Shaders.lit_i(2),
        ls_f(2.0),
        ls_f(0.5),
      ])
      let pattern = ls_clamp01(
        ls_f(0.5).add(ls_f(0.5).mul(n1.mul(ls_f(0.65)).add(n2.mul(ls_f(0.35))))),
      )
      let shaped = ls_pow(pattern, ls_f(1.6))
      let atten = ls_exp(
        dist.mul(ls_max(ls_u(ctx, "falloff"), ls_f(0.0))).mul(ls_f(-1.0)),
      )
      let beam = ls_loc(
        "gr_beam",
        ls_clamp01(shaped.mul(atten).mul(ls_u(ctx, "intensity"))),
      )
      let bg = ls_u(ctx, "bg_color")
      let out_rgb = ls_mix(bg.prop("xyz"), ls_u(ctx, "ray_color"), beam)
      let out_a = ls_clamp01(
        bg.prop("w").add(beam.mul(ls_f(1.0).sub(bg.prop("w")))),
      )
      ls_v4_rgb_a(out_rgb, out_a)
    },
  )
}

///|
fn ls_eval_goo_field(
  pt : @Shaders.ShaderExpr,
  t : @Shaders.ShaderExpr,
  k : @Shaders.ShaderExpr,
) -> @Shaders.ShaderExpr {
  let c0 = ls_v2(
    ls_sin(t.mul(ls_f(0.9))).mul(ls_f(0.08)),
    ls_cos(t.mul(ls_f(1.1))).mul(ls_f(0.06)),
  )
  let c1 = ls_v2(
    ls_cos(t.mul(ls_f(0.7)).add(ls_f(1.0))).mul(ls_f(0.13)),
    ls_sin(t.mul(ls_f(0.8)).add(ls_f(0.5))).mul(ls_f(0.11)),
  )
  let c2 = ls_v2(
    ls_cos(t.mul(ls_f(0.6)).add(ls_f(2.1))).mul(ls_f(-0.14)),
    ls_sin(t.mul(ls_f(1.0)).add(ls_f(1.7))).mul(ls_f(0.12)),
  )
  let c3 = ls_v2(
    ls_sin(t.mul(ls_f(1.2)).add(ls_f(3.4))).mul(ls_f(0.09)),
    ls_cos(t.mul(ls_f(0.9)).add(ls_f(2.6))).mul(ls_f(-0.13)),
  )
  let d0 = @Shaders.call_fn(@Sdf.sd_disk_fn(), [pt.sub(c0), ls_f(0.16)])
  let d1 = @Shaders.call_fn(@Sdf.sd_disk_fn(), [pt.sub(c1), ls_f(0.11)])
  let d2 = @Shaders.call_fn(@Sdf.sd_disk_fn(), [pt.sub(c2), ls_f(0.10)])
  let d3 = @Shaders.call_fn(@Sdf.sd_disk_fn(), [pt.sub(c3), ls_f(0.09)])
  let u01 = @Shaders.call_fn(@Sdf.op_smooth_union_fn(), [d0, d1, k])
  let u012 = @Shaders.call_fn(@Sdf.op_smooth_union_fn(), [u01, d2, k])
  @Shaders.call_fn(@Sdf.op_smooth_union_fn(), [u012, d3, k])
}

///|
/// Organic metaball liquid generator combining animated disks via
/// `@Sdf.op_smooth_union_fn()` with `@kit.bevel_lighting_fn()` gradient/specular shading.
pub fn goo_def() -> @Shaders.ShaderDef {
  @Shaders.ShaderDef::new(
    "Goo",
    requires_rtt=false,
    requires_child=false,
    accepts_uv=true,
    uniform_fields=[
      ls_f_field("scale", 1.0),
      ls_f_field("smoothness", 0.14),
      ls_f_field("edge_softness", 0.008),
      ls_f_field("speed", 0.5),
      ls_v3_field("goo_color", 0.22, 0.80, 0.36),
      ls_v3_field("spec_color", 1.0, 1.0, 1.0),
      ls_f_field("light_angle", 300.0),
    ],
    build_fragment=fn(ctx) {
      let safe_scale = ls_loc(
        "goo_scale",
        ls_max(ls_u(ctx, "scale"), ls_f(0.001)),
      )
      let p = ls_loc(
        "goo_p",
        ls_v2(
          ctx.uv.prop("x").sub(ls_f(0.5)).mul(ctx.aspect).div(safe_scale),
          ctx.uv.prop("y").sub(ls_f(0.5)).div(safe_scale),
        ),
      )
      let t = ls_loc("goo_t", @Shaders.sys("time").mul(ls_u(ctx, "speed")))
      let k = ls_loc("goo_k", ls_max(ls_u(ctx, "smoothness"), ls_f(0.001)))
      let eps = ls_f(0.004)
      let sdf_c = ls_loc("goo_sdf", ls_eval_goo_field(p, t, k))
      let sdf_x = ls_eval_goo_field(p.add(ls_v2(eps, ls_f(0.0))), t, k)
      let sdf_y = ls_eval_goo_field(p.add(ls_v2(ls_f(0.0), eps)), t, k)
      let gx = ls_loc("goo_gx", sdf_x.sub(sdf_c).div(eps))
      let gy = ls_loc("goo_gy", sdf_y.sub(sdf_c).div(eps))
      let lit = ls_loc(
        "goo_lit",
        @Shaders.call_fn(@kit.bevel_lighting_fn(), [
          sdf_c,
          ls_v2(gx, gy),
          ls_f(0.08),
          ls_f(0.0),
          ls_u(ctx, "light_angle"),
          ls_f(48.0),
        ]),
      )
      let diffuse = lit.prop("x")
      let specular = lit.prop("y")
      let rim = ls_pow(ls_clamp01(lit.prop("z")), ls_f(3.0)).mul(ls_f(0.45))
      let body = ls_u(ctx, "goo_color").mul(
        ls_f(0.28).add(diffuse.mul(ls_f(0.72))),
      )
      let rgb = body.add(ls_u(ctx, "spec_color").mul(specular.add(rim)))
      let alpha = @Shaders.call_fn(@kit.aa_mask_fn(), [
        sdf_c,
        ls_max(ls_u(ctx, "edge_softness"), ls_f(0.001)),
      ])
      ls_v4_rgb_a(rgb, alpha)
    },
  )
}

///|
/// Analytic 2D SDF shape variant for `sdf_shape_def`.
#derive(Eq, Debug)
pub(all) enum SdfShapeKind {
  Circle
  RoundedBox
  Arc
  Hexagon
}

///|
/// Anti-aliased analytic SDF shape generator (`Circle`, `RoundedBox`, `Arc`,
/// or `Hexagon`) using `@Sdf.sd_*` distance primitives and `@kit.aa_mask_fn()`.
pub fn sdf_shape_def(kind~ : SdfShapeKind = Circle) -> @Shaders.ShaderDef {
  let def_name = match kind {
    Circle => "SdfShapeCircle"
    RoundedBox => "SdfShapeRoundedBox"
    Arc => "SdfShapeArc"
    Hexagon => "SdfShapeHexagon"
  }
  @Shaders.ShaderDef::new(
    def_name,
    requires_rtt=false,
    requires_child=false,
    accepts_uv=true,
    uniform_fields=[
      ls_v2_field("center", 0.5, 0.5),
      ls_f_field("radius", 0.35),
      ls_v2_field("size", 0.32, 0.22),
      ls_f_field("corner_radius", 0.06),
      ls_f_field("arc_aperture", 2.0),
      ls_f_field("stroke_width", 0.06),
      ls_f_field("rotation", 0.0),
      ls_f_field("feather", 0.008),
      ls_v4_field("color", 1.0, 1.0, 1.0, 1.0),
    ],
    build_fragment=fn(ctx) {
      let sdf_uv = @Shaders.call_fn(@kit.sdf_space_uv_fn(), [
        ls_u(ctx, "center"),
        ls_f(1.0),
        ls_u(ctx, "rotation"),
        ctx.uv,
        ctx.aspect,
      ])
      let p = ls_loc("shape_p", sdf_uv.sub(ls_v2(ls_f(0.5), ls_f(0.5))))
      let sdf = match kind {
        Circle => @Shaders.call_fn(@Sdf.sd_disk_fn(), [p, ls_u(ctx, "radius")])
        RoundedBox =>
          @Shaders.call_fn(@Sdf.sd_rounded_box2d_fn(), [
            p,
            ls_u(ctx, "size"),
            ls_u(ctx, "corner_radius"),
          ])
        Arc => {
          let half_ap = ls_loc(
            "arc_half_ap",
            ls_u(ctx, "arc_aperture").mul(ls_f(0.5)),
          )
          let sc = ls_v2(ls_sin(half_ap), ls_cos(half_ap))
          @Shaders.call_fn(@Sdf.sd_arc_fn(), [p, sc, ls_u(ctx, "radius")]).sub(
            ls_u(ctx, "stroke_width"),
          )
        }
        Hexagon =>
          @Shaders.call_fn(@Sdf.sd_hexagon2d_fn(), [p, ls_u(ctx, "radius")])
      }
      let mask = ls_loc(
        "shape_mask",
        @Shaders.call_fn(@kit.aa_mask_fn(), [
          sdf,
          ls_max(ls_u(ctx, "feather"), ls_f(0.0001)),
        ]),
      )
      let col = ls_u(ctx, "color")
      ls_v4_rgb_a(col.prop("xyz"), col.prop("w").mul(mask))
    },
  )
}
