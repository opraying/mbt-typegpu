///|
/// Pure visual-effects kit functions (`opraying/typegpu/Shaders/Kit`):
/// SDF coordinate transform, glass lens composite, bevel lighting, emboss
/// relief, neon glow, thin-film iridescence, chromatic aberration UV offset,
/// ordered Bayer 4x4/8x8 dithering, vignette, CRT scanline, and film grain.

///|
fn fx_v(name : String) -> @TypeGpu.Expr {
  @TypeGpu.Expr::Var(name)
}

///|
fn fx_num(lit : String) -> @TypeGpu.Expr {
  @TypeGpu.Expr::Num(lit)
}

///|
fn fx_add(a : @TypeGpu.Expr, b : @TypeGpu.Expr) -> @TypeGpu.Expr {
  @TypeGpu.Expr::Bin(@TypeGpu.BinOp::Add, a, b)
}

///|
fn fx_sub(a : @TypeGpu.Expr, b : @TypeGpu.Expr) -> @TypeGpu.Expr {
  @TypeGpu.Expr::Bin(@TypeGpu.BinOp::Sub, a, b)
}

///|
fn fx_mul(a : @TypeGpu.Expr, b : @TypeGpu.Expr) -> @TypeGpu.Expr {
  @TypeGpu.Expr::Bin(@TypeGpu.BinOp::Mul, a, b)
}

///|
fn fx_div(a : @TypeGpu.Expr, b : @TypeGpu.Expr) -> @TypeGpu.Expr {
  @TypeGpu.Expr::Bin(@TypeGpu.BinOp::Div, a, b)
}

///|
fn fx_neg(e : @TypeGpu.Expr) -> @TypeGpu.Expr {
  @TypeGpu.Expr::Un(@TypeGpu.UnOp::Neg, e)
}

///|
fn fx_gt(a : @TypeGpu.Expr, b : @TypeGpu.Expr) -> @TypeGpu.Expr {
  @TypeGpu.Expr::Bin(@TypeGpu.BinOp::Gt, a, b)
}

///|
fn fx_call(name : String, args : Array[@TypeGpu.Expr]) -> @TypeGpu.Expr {
  @TypeGpu.Expr::Call(name, args)
}

///|
fn fx_mem(obj : @TypeGpu.Expr, prop : String) -> @TypeGpu.Expr {
  @TypeGpu.Expr::Member(obj, prop)
}

///|
fn fx_let(name : String, init : @TypeGpu.Expr) -> @TypeGpu.Stmt {
  @TypeGpu.Stmt::Let(name, false, init)
}

///|
fn fx_ret(e : @TypeGpu.Expr) -> @TypeGpu.Stmt {
  @TypeGpu.Stmt::Return(Some(e))
}

///|
fn fx_vec2f(x : @TypeGpu.Expr, y : @TypeGpu.Expr) -> @TypeGpu.Expr {
  fx_call("vec2f", [x, y])
}

///|
fn fx_vec3f(
  x : @TypeGpu.Expr,
  y : @TypeGpu.Expr,
  z : @TypeGpu.Expr,
) -> @TypeGpu.Expr {
  fx_call("vec3f", [x, y, z])
}

///|
fn fx_vec4f(
  x : @TypeGpu.Expr,
  y : @TypeGpu.Expr,
  z : @TypeGpu.Expr,
  w : @TypeGpu.Expr,
) -> @TypeGpu.Expr {
  fx_call("vec4f", [x, y, z, w])
}

///|
fn fx_select(
  if_false : @TypeGpu.Expr,
  if_true : @TypeGpu.Expr,
  cond : @TypeGpu.Expr,
) -> @TypeGpu.Expr {
  fx_call("select", [if_false, if_true, cond])
}

///|
fn fx_clamp(
  x : @TypeGpu.Expr,
  lo : @TypeGpu.Expr,
  hi : @TypeGpu.Expr,
) -> @TypeGpu.Expr {
  fx_call("clamp", [x, lo, hi])
}

///|
fn fx_clamp01(x : @TypeGpu.Expr) -> @TypeGpu.Expr {
  fx_clamp(x, fx_num("0.0"), fx_num("1.0"))
}

///|
fn fx_mix(
  a : @TypeGpu.Expr,
  b : @TypeGpu.Expr,
  t : @TypeGpu.Expr,
) -> @TypeGpu.Expr {
  fx_call("mix", [a, b, t])
}

///|
fn fx_smoothstep(
  e0 : @TypeGpu.Expr,
  e1 : @TypeGpu.Expr,
  x : @TypeGpu.Expr,
) -> @TypeGpu.Expr {
  fx_call("smoothstep", [e0, e1, x])
}

///|
fn fx_max(a : @TypeGpu.Expr, b : @TypeGpu.Expr) -> @TypeGpu.Expr {
  fx_call("max", [a, b])
}

///|
fn fx_min(a : @TypeGpu.Expr, b : @TypeGpu.Expr) -> @TypeGpu.Expr {
  fx_call("min", [a, b])
}

///|
fn fx_mod_const(x : @TypeGpu.Expr, m : String) -> @TypeGpu.Expr {
  fx_sub(x, fx_mul(fx_num(m), fx_call("floor", [fx_div(x, fx_num(m))])))
}

///|
fn fx_bayer_quad(a : @TypeGpu.Expr, b : @TypeGpu.Expr) -> @TypeGpu.Expr {
  fx_sub(
    fx_add(fx_mul(b, fx_num("3.0")), fx_mul(a, fx_num("2.0"))),
    fx_mul(fx_mul(a, b), fx_num("4.0")),
  )
}

///|
fn fx_emboss_height(
  s : @TypeGpu.Expr,
  depth : @TypeGpu.Expr,
  tw : @TypeGpu.Expr,
  volumetric : @TypeGpu.Expr,
) -> @TypeGpu.Expr {
  let vol = fx_mul(
    depth,
    fx_clamp01(fx_div(fx_mul(s, fx_num("-1.0")), fx_num("0.18"))),
  )
  let flat = fx_mul(depth, fx_smoothstep(tw, fx_neg(tw), s))
  fx_select(flat, vol, fx_gt(volumetric, fx_num("0.5")))
}

///|
/// Transform screen UV into aspect-corrected, rotated, scaled `[0, 1]` SDF sample
/// space (`sdf_space_uv(center : vec2f, scale : f32, rotation : f32, uv : vec2f, aspect : f32) -> vec2f`).
pub fn sdf_space_uv_fn() -> @TypeGpu.GpuFn {
  let center = fx_v("center")
  let uv = fx_v("uv")
  @TypeGpu.GpuFn::new(
    "sdf_space_uv",
    params=[
      { name: "center", ty: @TypeGpu.WgslType::Vec2f, },
      { name: "scale", ty: @TypeGpu.WgslType::F32, },
      { name: "rotation", ty: @TypeGpu.WgslType::F32, },
      { name: "uv", ty: @TypeGpu.WgslType::Vec2f, },
      { name: "aspect", ty: @TypeGpu.WgslType::F32, },
    ],
    ret=Some(@TypeGpu.WgslType::Vec2f),
    body=@TypeGpu.Stmt::Block([
      fx_let("center_x", fx_mem(center, "x")),
      fx_let("center_y", fx_sub(fx_num("1.0"), fx_mem(center, "y"))),
      fx_let(
        "dx_ac",
        fx_mul(fx_sub(fx_mem(uv, "x"), fx_v("center_x")), fx_v("aspect")),
      ),
      fx_let("dy", fx_sub(fx_mem(uv, "y"), fx_v("center_y"))),
      fx_let(
        "rot_rad",
        fx_mul(fx_v("rotation"), fx_num("0.017453292519943295")),
      ),
      fx_let("cos_r", fx_call("cos", [fx_v("rot_rad")])),
      fx_let("sin_r", fx_call("sin", [fx_v("rot_rad")])),
      fx_let(
        "rdx",
        fx_add(
          fx_mul(fx_v("dx_ac"), fx_v("cos_r")),
          fx_mul(fx_v("dy"), fx_v("sin_r")),
        ),
      ),
      fx_let(
        "rdy",
        fx_sub(
          fx_mul(fx_v("dy"), fx_v("cos_r")),
          fx_mul(fx_v("dx_ac"), fx_v("sin_r")),
        ),
      ),
      fx_ret(
        fx_vec2f(
          fx_add(fx_div(fx_v("rdx"), fx_v("scale")), fx_num("0.5")),
          fx_add(fx_div(fx_v("rdy"), fx_v("scale")), fx_num("0.5")),
        ),
      ),
    ]),
  )
}

///|
/// Composite a refracted glass lens over `base_color` using SDF depth, gradient,
/// tint (with optional luminosity preservation), directional border highlight,
/// Phong specular glint, Fresnel rim, and optional cutout (`glass_composite(...) -> vec4f`).
pub fn glass_composite_fn() -> @TypeGpu.GpuFn {
  let blurred = fx_v("blurred")
  let hl_col = fx_v("highlight_color")
  let fr_col = fx_v("fresnel_color")
  @TypeGpu.GpuFn::new(
    "glass_composite",
    params=[
      { name: "base_color", ty: @TypeGpu.WgslType::Vec4f, },
      { name: "blurred", ty: @TypeGpu.WgslType::Vec4f, },
      { name: "sdf_raw", ty: @TypeGpu.WgslType::F32, },
      { name: "scale", ty: @TypeGpu.WgslType::F32, },
      { name: "grad_x", ty: @TypeGpu.WgslType::F32, },
      { name: "grad_y", ty: @TypeGpu.WgslType::F32, },
      { name: "viewport_size", ty: @TypeGpu.WgslType::Vec2f, },
      { name: "edge_softness", ty: @TypeGpu.WgslType::F32, },
      { name: "light_angle", ty: @TypeGpu.WgslType::F32, },
      { name: "highlight", ty: @TypeGpu.WgslType::F32, },
      { name: "highlight_color", ty: @TypeGpu.WgslType::Vec3f, },
      { name: "highlight_softness", ty: @TypeGpu.WgslType::F32, },
      { name: "fresnel", ty: @TypeGpu.WgslType::F32, },
      { name: "fresnel_color", ty: @TypeGpu.WgslType::Vec3f, },
      { name: "fresnel_softness", ty: @TypeGpu.WgslType::F32, },
      { name: "thickness", ty: @TypeGpu.WgslType::F32, },
      { name: "tint_color", ty: @TypeGpu.WgslType::Vec3f, },
      { name: "tint_intensity", ty: @TypeGpu.WgslType::F32, },
      { name: "tint_preserve_luminosity", ty: @TypeGpu.WgslType::F32, },
      { name: "cutout", ty: @TypeGpu.WgslType::F32, },
      { name: "volumetric", ty: @TypeGpu.WgslType::F32, },
    ],
    ret=Some(@TypeGpu.WgslType::Vec4f),
    body=@TypeGpu.Stmt::Block([
      fx_let(
        "sharp",
        fx_max(fx_mul(fx_v("edge_softness"), fx_num("0.5")), fx_num("0.001")),
      ),
      fx_let("px_h", fx_div(fx_num("1.0"), fx_mem(fx_v("viewport_size"), "y"))),
      fx_let("sdf", fx_div(fx_v("sdf_raw"), fx_v("scale"))),
      fx_let(
        "w1",
        fx_max(
          fx_mul(fx_v("sharp"), fx_num("0.03125")),
          fx_mul(fx_v("px_h"), fx_num("1.5")),
        ),
      ),
      fx_let("rb1", fx_clamp01(fx_div(fx_neg(fx_v("sdf")), fx_v("w1")))),
      fx_let(
        "thickness_range",
        fx_max(fx_mul(fx_v("thickness"), fx_num("0.3")), fx_num("0.005")),
      ),
      fx_let(
        "depth_norm",
        fx_clamp01(fx_div(fx_neg(fx_v("sdf")), fx_v("thickness_range"))),
      ),
      fx_let(
        "refr_vol",
        fx_smoothstep(fx_num("0.0"), fx_num("1.0"), fx_v("depth_norm")),
      ),
      fx_let("one_minus_d", fx_sub(fx_num("1.0"), fx_v("depth_norm"))),
      fx_let("refr_flat", fx_mul(fx_v("one_minus_d"), fx_v("one_minus_d"))),
      fx_let(
        "refr_strength",
        fx_select(
          fx_v("refr_flat"),
          fx_v("refr_vol"),
          fx_gt(fx_v("volumetric"), fx_num("0.5")),
        ),
      ),
      // Directional border highlight ring
      fx_let(
        "w2",
        fx_max(
          fx_mul(fx_v("sharp"), fx_num("0.0625")),
          fx_mul(fx_v("px_h"), fx_num("1.5")),
        ),
      ),
      fx_let("sdf_outer", fx_sub(fx_v("sdf"), fx_v("px_h"))),
      fx_let(
        "rb2base",
        fx_sub(
          fx_clamp01(fx_div(fx_neg(fx_v("sdf_outer")), fx_v("w2"))),
          fx_clamp01(fx_div(fx_neg(fx_v("sdf")), fx_v("w2"))),
        ),
      ),
      fx_let(
        "light_rad",
        fx_mul(fx_v("light_angle"), fx_num("0.017453292519943295")),
      ),
      fx_let("lx", fx_call("cos", [fx_v("light_rad")])),
      fx_let("ly", fx_call("sin", [fx_v("light_rad")])),
      fx_let(
        "normal_dot_light",
        fx_add(
          fx_mul(fx_v("grad_x"), fx_v("lx")),
          fx_mul(fx_v("grad_y"), fx_v("ly")),
        ),
      ),
      fx_let(
        "light_facing",
        fx_clamp01(
          fx_add(fx_mul(fx_v("normal_dot_light"), fx_num("0.5")), fx_num("0.5")),
        ),
      ),
      fx_let(
        "rb2",
        fx_mul(fx_mul(fx_v("rb2base"), fx_v("light_facing")), fx_v("highlight")),
      ),
      // Color tint with optional luminosity preservation
      fx_let(
        "lum_weights",
        fx_vec3f(fx_num("0.299"), fx_num("0.587"), fx_num("0.114")),
      ),
      fx_let(
        "blurred_rgb",
        fx_vec3f(
          fx_mem(blurred, "x"),
          fx_mem(blurred, "y"),
          fx_mem(blurred, "z"),
        ),
      ),
      fx_let(
        "orig_lum",
        fx_call("dot", [fx_v("blurred_rgb"), fx_v("lum_weights")]),
      ),
      fx_let(
        "tinted",
        fx_mix(fx_v("blurred_rgb"), fx_v("tint_color"), fx_v("tint_intensity")),
      ),
      fx_let(
        "tinted_lum",
        fx_call("dot", [fx_v("tinted"), fx_v("lum_weights")]),
      ),
      fx_let(
        "lum_preserved",
        fx_mul(
          fx_v("tinted"),
          fx_div(fx_v("orig_lum"), fx_max(fx_v("tinted_lum"), fx_num("0.0001"))),
        ),
      ),
      fx_let(
        "preserve_factor",
        fx_select(
          fx_num("0.0"),
          fx_num("1.0"),
          fx_gt(fx_v("tint_preserve_luminosity"), fx_num("0.5")),
        ),
      ),
      fx_let(
        "tinted_rgb",
        fx_mix(fx_v("tinted"), fx_v("lum_preserved"), fx_v("preserve_factor")),
      ),
      // Specular glint
      fx_let("nz", fx_num("2.0")),
      fx_let(
        "n_len",
        fx_call("sqrt", [
          fx_add(
            fx_add(
              fx_mul(fx_v("grad_x"), fx_v("grad_x")),
              fx_mul(fx_v("grad_y"), fx_v("grad_y")),
            ),
            fx_mul(fx_v("nz"), fx_v("nz")),
          ),
        ]),
      ),
      fx_let("nx", fx_div(fx_v("grad_x"), fx_v("n_len"))),
      fx_let("ny", fx_div(fx_v("grad_y"), fx_v("n_len"))),
      fx_let("nnz", fx_div(fx_v("nz"), fx_v("n_len"))),
      fx_let("inv_hlen", fx_num("0.4472135954999579")),
      fx_let(
        "n_dot_h",
        fx_add(
          fx_add(
            fx_mul(fx_v("nx"), fx_mul(fx_v("lx"), fx_v("inv_hlen"))),
            fx_mul(fx_v("ny"), fx_mul(fx_v("ly"), fx_v("inv_hlen"))),
          ),
          fx_mul(fx_v("nnz"), fx_mul(fx_num("2.0"), fx_v("inv_hlen"))),
        ),
      ),
      fx_let(
        "shininess",
        fx_call("exp2", [
          fx_sub(
            fx_num("8.0"),
            fx_mul(fx_v("highlight_softness"), fx_num("7.0")),
          ),
        ]),
      ),
      fx_let(
        "spec_glint",
        fx_mul(
          fx_mul(
            fx_call("pow", [fx_clamp01(fx_v("n_dot_h")), fx_v("shininess")]),
            fx_v("highlight"),
          ),
          fx_v("refr_strength"),
        ),
      ),
      // Fresnel rim
      fx_let(
        "slope_sq",
        fx_add(
          fx_mul(fx_v("grad_x"), fx_v("grad_x")),
          fx_mul(fx_v("grad_y"), fx_v("grad_y")),
        ),
      ),
      fx_let(
        "cos_view",
        fx_div(
          fx_num("1.0"),
          fx_call("sqrt", [fx_add(fx_v("slope_sq"), fx_num("1.0"))]),
        ),
      ),
      fx_let(
        "exponent",
        fx_mix(
          fx_num("6.0"),
          fx_num("1.5"),
          fx_clamp01(fx_v("fresnel_softness")),
        ),
      ),
      fx_let(
        "vol_rim",
        fx_mul(
          fx_mul(
            fx_mul(
              fx_call("pow", [
                fx_sub(fx_num("1.0"), fx_v("cos_view")),
                fx_v("exponent"),
              ]),
              fx_v("fresnel"),
            ),
            fx_num("2.0"),
          ),
          fx_v("rb1"),
        ),
      ),
      fx_let(
        "fresnel_width",
        fx_max(
          fx_mul(fx_v("fresnel_softness"), fx_num("0.06")),
          fx_num("0.001"),
        ),
      ),
      fx_let(
        "fresnel_depth",
        fx_clamp01(fx_div(fx_neg(fx_v("sdf")), fx_v("fresnel_width"))),
      ),
      fx_let("fresnel_rem", fx_sub(fx_num("1.0"), fx_v("fresnel_depth"))),
      fx_let(
        "flat_rim",
        fx_mul(
          fx_mul(
            fx_mul(fx_v("fresnel_rem"), fx_v("fresnel_rem")),
            fx_v("fresnel"),
          ),
          fx_v("rb1"),
        ),
      ),
      fx_let(
        "fresnel_rim",
        fx_select(
          fx_v("flat_rim"),
          fx_v("vol_rim"),
          fx_gt(fx_v("volumetric"), fx_num("0.5")),
        ),
      ),
      // Final composite
      fx_let(
        "lit_r",
        fx_add(
          fx_add(
            fx_add(
              fx_mem(fx_v("tinted_rgb"), "x"),
              fx_mul(fx_mem(hl_col, "x"), fx_v("rb2")),
            ),
            fx_mul(fx_mem(hl_col, "x"), fx_v("spec_glint")),
          ),
          fx_mul(fx_mem(fr_col, "x"), fx_v("fresnel_rim")),
        ),
      ),
      fx_let(
        "lit_g",
        fx_add(
          fx_add(
            fx_add(
              fx_mem(fx_v("tinted_rgb"), "y"),
              fx_mul(fx_mem(hl_col, "y"), fx_v("rb2")),
            ),
            fx_mul(fx_mem(hl_col, "y"), fx_v("spec_glint")),
          ),
          fx_mul(fx_mem(fr_col, "y"), fx_v("fresnel_rim")),
        ),
      ),
      fx_let(
        "lit_b",
        fx_add(
          fx_add(
            fx_add(
              fx_mem(fx_v("tinted_rgb"), "z"),
              fx_mul(fx_mem(hl_col, "z"), fx_v("rb2")),
            ),
            fx_mul(fx_mem(hl_col, "z"), fx_v("spec_glint")),
          ),
          fx_mul(fx_mem(fr_col, "z"), fx_v("fresnel_rim")),
        ),
      ),
      fx_let("lit_a", fx_add(fx_mem(blurred, "w"), fx_v("rb2"))),
      fx_let(
        "lighting",
        fx_vec4f(fx_v("lit_r"), fx_v("lit_g"), fx_v("lit_b"), fx_v("lit_a")),
      ),
      fx_let(
        "transition",
        fx_smoothstep(fx_num("0.0"), fx_num("1.0"), fx_v("rb1")),
      ),
      fx_let(
        "composited",
        fx_mix(fx_v("base_color"), fx_v("lighting"), fx_v("transition")),
      ),
      fx_let(
        "cutout_alpha",
        fx_select(
          fx_num("1.0"),
          fx_v("transition"),
          fx_gt(fx_v("cutout"), fx_num("0.5")),
        ),
      ),
      fx_ret(
        fx_vec4f(
          fx_mem(fx_v("composited"), "x"),
          fx_mem(fx_v("composited"), "y"),
          fx_mem(fx_v("composited"), "z"),
          fx_mul(fx_mem(fx_v("composited"), "w"), fx_v("cutout_alpha")),
        ),
      ),
    ]),
  )
}

///|
/// Compute bevel profile tilt and Blinn-Phong lighting over an SDF rim
/// (`bevel_lighting(sdf : f32, grad : vec2f, bevel_width : f32, bevel_shape : f32, light_angle : f32, shininess : f32) -> vec4f`
/// returning `(diffuse, specular, sin_tilt, inside_mask)`). `bevel_shape = 0`
/// selects a quarter-round fillet and `1` selects a machined chamfer plateau.
pub fn bevel_lighting_fn() -> @TypeGpu.GpuFn {
  let grad = fx_v("grad")
  @TypeGpu.GpuFn::new(
    "bevel_lighting",
    params=[
      { name: "sdf", ty: @TypeGpu.WgslType::F32, },
      { name: "grad", ty: @TypeGpu.WgslType::Vec2f, },
      { name: "bevel_width", ty: @TypeGpu.WgslType::F32, },
      { name: "bevel_shape", ty: @TypeGpu.WgslType::F32, },
      { name: "light_angle", ty: @TypeGpu.WgslType::F32, },
      { name: "shininess", ty: @TypeGpu.WgslType::F32, },
    ],
    ret=Some(@TypeGpu.WgslType::Vec4f),
    body=@TypeGpu.Stmt::Block([
      fx_let("bw", fx_max(fx_v("bevel_width"), fx_num("0.0001"))),
      fx_let("t", fx_clamp01(fx_div(fx_neg(fx_v("sdf")), fx_v("bw")))),
      fx_let("s_round", fx_sub(fx_num("1.0"), fx_v("t"))),
      fx_let("k1", fx_smoothstep(fx_num("0.0"), fx_num("0.14"), fx_v("t"))),
      fx_let("k2", fx_smoothstep(fx_num("0.68"), fx_num("0.92"), fx_v("t"))),
      fx_let(
        "s_mach",
        fx_mix(
          fx_num("1.0"),
          fx_mul(fx_num("0.72"), fx_sub(fx_num("1.0"), fx_v("k2"))),
          fx_v("k1"),
        ),
      ),
      fx_let(
        "sin_tilt",
        fx_min(
          fx_mix(fx_v("s_round"), fx_v("s_mach"), fx_v("bevel_shape")),
          fx_num("0.9995"),
        ),
      ),
      fx_let("g_len", fx_max(fx_call("length", [grad]), fx_num("0.0001"))),
      fx_let(
        "nx",
        fx_mul(fx_div(fx_mem(grad, "x"), fx_v("g_len")), fx_v("sin_tilt")),
      ),
      fx_let(
        "ny",
        fx_mul(fx_div(fx_mem(grad, "y"), fx_v("g_len")), fx_v("sin_tilt")),
      ),
      fx_let(
        "nz",
        fx_call("sqrt", [
          fx_max(
            fx_sub(fx_num("1.0"), fx_mul(fx_v("sin_tilt"), fx_v("sin_tilt"))),
            fx_num("0.0"),
          ),
        ]),
      ),
      fx_let(
        "lrad",
        fx_mul(fx_v("light_angle"), fx_num("0.017453292519943295")),
      ),
      fx_let("inv_ll", fx_num("0.8192319205190405")),
      fx_let("lzn", fx_num("0.5734623443633283")),
      fx_let("lxn", fx_mul(fx_call("cos", [fx_v("lrad")]), fx_v("inv_ll"))),
      fx_let("lyn", fx_mul(fx_call("sin", [fx_v("lrad")]), fx_v("inv_ll"))),
      fx_let(
        "diffuse",
        fx_clamp01(
          fx_add(
            fx_add(
              fx_mul(fx_v("nx"), fx_v("lxn")),
              fx_mul(fx_v("ny"), fx_v("lyn")),
            ),
            fx_mul(fx_v("nz"), fx_v("lzn")),
          ),
        ),
      ),
      fx_let("hz", fx_add(fx_v("lzn"), fx_num("1.0"))),
      fx_let(
        "h_len",
        fx_call("sqrt", [
          fx_add(
            fx_add(
              fx_mul(fx_v("lxn"), fx_v("lxn")),
              fx_mul(fx_v("lyn"), fx_v("lyn")),
            ),
            fx_mul(fx_v("hz"), fx_v("hz")),
          ),
        ]),
      ),
      fx_let(
        "n_dot_h",
        fx_div(
          fx_add(
            fx_add(
              fx_mul(fx_v("nx"), fx_v("lxn")),
              fx_mul(fx_v("ny"), fx_v("lyn")),
            ),
            fx_mul(fx_v("nz"), fx_v("hz")),
          ),
          fx_v("h_len"),
        ),
      ),
      fx_let(
        "specular",
        fx_call("pow", [
          fx_clamp01(fx_v("n_dot_h")),
          fx_max(fx_v("shininess"), fx_num("1.0")),
        ]),
      ),
      fx_let(
        "mask",
        fx_smoothstep(fx_num("0.002"), fx_num("-0.002"), fx_v("sdf")),
      ),
      fx_ret(
        fx_vec4f(
          fx_v("diffuse"),
          fx_v("specular"),
          fx_v("sin_tilt"),
          fx_v("mask"),
        ),
      ),
    ]),
  )
}

///|
/// Apply emboss/deboss relief lighting and cast-shadow trace over `child_color`
/// from 5 SDF stencil taps (`sdf_c`, `sdf_r`, `sdf_l`, `sdf_u`, `sdf_d`) and
/// 2 shadow-trace taps (`h1_raw`, `h2_raw`) (`emboss(...) -> vec4f`).
pub fn emboss_fn() -> @TypeGpu.GpuFn {
  let child_color = fx_v("child_color")
  let depth = fx_v("depth")
  let vol = fx_v("volumetric")
  let tw = fx_num("0.003")
  @TypeGpu.GpuFn::new(
    "emboss",
    params=[
      { name: "child_color", ty: @TypeGpu.WgslType::Vec4f, },
      { name: "sdf_c", ty: @TypeGpu.WgslType::F32, },
      { name: "sdf_r", ty: @TypeGpu.WgslType::F32, },
      { name: "sdf_l", ty: @TypeGpu.WgslType::F32, },
      { name: "sdf_u", ty: @TypeGpu.WgslType::F32, },
      { name: "sdf_d", ty: @TypeGpu.WgslType::F32, },
      { name: "h1_raw", ty: @TypeGpu.WgslType::F32, },
      { name: "h2_raw", ty: @TypeGpu.WgslType::F32, },
      { name: "depth", ty: @TypeGpu.WgslType::F32, },
      { name: "light_angle", ty: @TypeGpu.WgslType::F32, },
      { name: "light_intensity", ty: @TypeGpu.WgslType::F32, },
      { name: "shadow_intensity", ty: @TypeGpu.WgslType::F32, },
      { name: "volumetric", ty: @TypeGpu.WgslType::F32, },
    ],
    ret=Some(@TypeGpu.WgslType::Vec4f),
    body=@TypeGpu.Stmt::Block([
      fx_let("h_r", fx_emboss_height(fx_v("sdf_r"), depth, tw, vol)),
      fx_let("h_l", fx_emboss_height(fx_v("sdf_l"), depth, tw, vol)),
      fx_let("h_u", fx_emboss_height(fx_v("sdf_u"), depth, tw, vol)),
      fx_let("h_d", fx_emboss_height(fx_v("sdf_d"), depth, tw, vol)),
      fx_let("dhx", fx_div(fx_sub(fx_v("h_r"), fx_v("h_l")), fx_num("0.006"))),
      fx_let("dhy", fx_div(fx_sub(fx_v("h_u"), fx_v("h_d")), fx_num("0.006"))),
      fx_let(
        "n_len",
        fx_call("sqrt", [
          fx_add(
            fx_add(
              fx_mul(fx_v("dhx"), fx_v("dhx")),
              fx_mul(fx_v("dhy"), fx_v("dhy")),
            ),
            fx_num("1.0"),
          ),
        ]),
      ),
      fx_let("nx", fx_div(fx_neg(fx_v("dhx")), fx_v("n_len"))),
      fx_let("ny", fx_div(fx_neg(fx_v("dhy")), fx_v("n_len"))),
      fx_let("nz", fx_div(fx_num("1.0"), fx_v("n_len"))),
      fx_let(
        "lrad",
        fx_mul(fx_v("light_angle"), fx_num("0.017453292519943295")),
      ),
      fx_let("inv_ll", fx_num("0.8192319205190405")),
      fx_let("lzn", fx_num("0.5734623443633283")),
      fx_let("lxn", fx_mul(fx_call("cos", [fx_v("lrad")]), fx_v("inv_ll"))),
      fx_let("lyn", fx_mul(fx_call("sin", [fx_v("lrad")]), fx_v("inv_ll"))),
      fx_let(
        "n_dot_l",
        fx_add(
          fx_add(
            fx_mul(fx_v("nx"), fx_v("lxn")),
            fx_mul(fx_v("ny"), fx_v("lyn")),
          ),
          fx_mul(fx_v("nz"), fx_v("lzn")),
        ),
      ),
      fx_let(
        "edge_lighting",
        fx_mul(fx_sub(fx_v("n_dot_l"), fx_v("lzn")), fx_v("light_intensity")),
      ),
      fx_let("highlight", fx_max(fx_v("edge_lighting"), fx_num("0.0"))),
      fx_let(
        "edge_shadow",
        fx_max(fx_neg(fx_v("edge_lighting")), fx_num("0.0")),
      ),
      fx_let("h_c", fx_emboss_height(fx_v("sdf_c"), depth, tw, vol)),
      fx_let("abs_depth", fx_max(fx_call("abs", [depth]), fx_num("0.0001"))),
      fx_let("shadow_tw", fx_mul(fx_v("abs_depth"), fx_num("0.06"))),
      fx_let(
        "h1",
        fx_emboss_height(fx_v("h1_raw"), depth, fx_v("shadow_tw"), vol),
      ),
      fx_let(
        "h2",
        fx_emboss_height(fx_v("h2_raw"), depth, fx_v("shadow_tw"), vol),
      ),
      fx_let(
        "diff1",
        fx_div(fx_sub(fx_v("h1"), fx_v("h_c")), fx_v("abs_depth")),
      ),
      fx_let(
        "diff2",
        fx_div(fx_sub(fx_v("h2"), fx_v("h_c")), fx_v("abs_depth")),
      ),
      fx_let(
        "cast_shadow",
        fx_add(
          fx_mul(
            fx_smoothstep(fx_num("0.0"), fx_num("0.5"), fx_v("diff1")),
            fx_num("0.55"),
          ),
          fx_mul(
            fx_smoothstep(fx_num("0.0"), fx_num("0.5"), fx_v("diff2")),
            fx_num("0.45"),
          ),
        ),
      ),
      fx_let(
        "total_shadow",
        fx_mul(
          fx_clamp01(fx_add(fx_v("edge_shadow"), fx_v("cast_shadow"))),
          fx_v("shadow_intensity"),
        ),
      ),
      fx_let(
        "child_rgb",
        fx_vec3f(
          fx_mem(child_color, "x"),
          fx_mem(child_color, "y"),
          fx_mem(child_color, "z"),
        ),
      ),
      fx_let(
        "hi_rgb",
        fx_vec3f(fx_v("highlight"), fx_v("highlight"), fx_v("highlight")),
      ),
      fx_let(
        "final_rgb",
        fx_clamp(
          fx_add(
            fx_mul(
              fx_v("child_rgb"),
              fx_sub(fx_num("1.0"), fx_v("total_shadow")),
            ),
            fx_v("hi_rgb"),
          ),
          fx_vec3f(fx_num("0.0"), fx_num("0.0"), fx_num("0.0")),
          fx_vec3f(fx_num("1.0"), fx_num("1.0"), fx_num("1.0")),
        ),
      ),
      fx_ret(
        fx_vec4f(
          fx_mem(fx_v("final_rgb"), "x"),
          fx_mem(fx_v("final_rgb"), "y"),
          fx_mem(fx_v("final_rgb"), "z"),
          fx_mem(child_color, "w"),
        ),
      ),
    ]),
  )
}

///|
/// Two-layer exterior neon bloom (`neon_glow(sdf : f32, glow_radius : f32, glow_intensity : f32) -> f32`),
/// combining a tight inner and wide outer exponential falloff masked to `sdf > 0`.
pub fn neon_glow_fn() -> @TypeGpu.GpuFn {
  @TypeGpu.GpuFn::new(
    "neon_glow",
    params=[
      { name: "sdf", ty: @TypeGpu.WgslType::F32, },
      { name: "glow_radius", ty: @TypeGpu.WgslType::F32, },
      { name: "glow_intensity", ty: @TypeGpu.WgslType::F32, },
    ],
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      fx_let("glow_r", fx_max(fx_v("glow_radius"), fx_num("0.001"))),
      fx_let("sdf_out", fx_max(fx_v("sdf"), fx_num("0.0"))),
      fx_let(
        "inner_glow",
        fx_mul(
          fx_call("exp", [
            fx_mul(
              fx_neg(fx_v("sdf_out")),
              fx_div(fx_num("12.0"), fx_v("glow_r")),
            ),
          ]),
          fx_num("0.7"),
        ),
      ),
      fx_let(
        "outer_glow",
        fx_mul(
          fx_call("exp", [
            fx_mul(
              fx_neg(fx_v("sdf_out")),
              fx_div(fx_num("4.0"), fx_v("glow_r")),
            ),
          ]),
          fx_num("0.35"),
        ),
      ),
      fx_let(
        "total_glow",
        fx_mul(
          fx_add(fx_v("inner_glow"), fx_v("outer_glow")),
          fx_v("glow_intensity"),
        ),
      ),
      fx_let(
        "outside_factor",
        fx_smoothstep(fx_num("-0.003"), fx_num("0.003"), fx_v("sdf")),
      ),
      fx_ret(fx_mul(fx_v("total_glow"), fx_v("outside_factor"))),
    ]),
  )
}

///|
/// Iridescent thin-film interference rim generator (`thin_film(...) -> vec4f`),
/// evaluating rim falloff, directional + optical-thickness interference phase,
/// cosine spectral palette, and saturation/intensity compose.
pub fn thin_film_fn() -> @TypeGpu.GpuFn {
  let two_pi = fx_num("6.283185307179586")
  @TypeGpu.GpuFn::new(
    "thin_film",
    params=[
      { name: "sdf_raw", ty: @TypeGpu.WgslType::F32, },
      { name: "scale", ty: @TypeGpu.WgslType::F32, },
      { name: "grad_x", ty: @TypeGpu.WgslType::F32, },
      { name: "grad_y", ty: @TypeGpu.WgslType::F32, },
      { name: "edge_softness", ty: @TypeGpu.WgslType::F32, },
      { name: "rim_width_uniform", ty: @TypeGpu.WgslType::F32, },
      { name: "thickness", ty: @TypeGpu.WgslType::F32, },
      { name: "dispersion", ty: @TypeGpu.WgslType::F32, },
      { name: "hue_shift", ty: @TypeGpu.WgslType::F32, },
      { name: "light_angle", ty: @TypeGpu.WgslType::F32, },
      { name: "anim_time", ty: @TypeGpu.WgslType::F32, },
      { name: "intensity", ty: @TypeGpu.WgslType::F32, },
      { name: "saturation", ty: @TypeGpu.WgslType::F32, },
      { name: "volumetric", ty: @TypeGpu.WgslType::F32, },
    ],
    ret=Some(@TypeGpu.WgslType::Vec4f),
    body=@TypeGpu.Stmt::Block([
      fx_let("sdf", fx_div(fx_v("sdf_raw"), fx_v("scale"))),
      fx_let(
        "sharp",
        fx_max(fx_mul(fx_v("edge_softness"), fx_num("0.5")), fx_num("0.001")),
      ),
      fx_let(
        "g_len",
        fx_max(
          fx_call("sqrt", [
            fx_add(
              fx_mul(fx_v("grad_x"), fx_v("grad_x")),
              fx_mul(fx_v("grad_y"), fx_v("grad_y")),
            ),
          ]),
          fx_num("0.0001"),
        ),
      ),
      fx_let("nx", fx_div(fx_v("grad_x"), fx_v("g_len"))),
      fx_let("ny", fx_div(fx_v("grad_y"), fx_v("g_len"))),
      fx_let(
        "rb1",
        fx_clamp01(
          fx_mul(fx_div(fx_neg(fx_v("sdf")), fx_v("sharp")), fx_num("32.0")),
        ),
      ),
      fx_let(
        "rim_w",
        fx_max(
          fx_mul(fx_v("rim_width_uniform"), fx_num("0.1")),
          fx_num("0.001"),
        ),
      ),
      fx_let("depth", fx_clamp01(fx_div(fx_neg(fx_v("sdf")), fx_v("rim_w")))),
      fx_let(
        "cos_view",
        fx_div(
          fx_num("1.0"),
          fx_call("sqrt", [
            fx_add(fx_mul(fx_v("g_len"), fx_v("g_len")), fx_num("1.0")),
          ]),
        ),
      ),
      fx_let(
        "exponent",
        fx_mix(
          fx_num("7.0"),
          fx_num("1.5"),
          fx_clamp01(fx_v("rim_width_uniform")),
        ),
      ),
      fx_let(
        "vol_rim",
        fx_mul(
          fx_call("pow", [
            fx_sub(fx_num("1.0"), fx_v("cos_view")),
            fx_v("exponent"),
          ]),
          fx_v("rb1"),
        ),
      ),
      fx_let("one_minus_depth", fx_sub(fx_num("1.0"), fx_v("depth"))),
      fx_let(
        "flat_rim",
        fx_mul(
          fx_mul(fx_v("one_minus_depth"), fx_v("one_minus_depth")),
          fx_v("rb1"),
        ),
      ),
      fx_let(
        "rim",
        fx_select(
          fx_v("flat_rim"),
          fx_v("vol_rim"),
          fx_gt(fx_v("volumetric"), fx_num("0.5")),
        ),
      ),
      fx_let(
        "lrad",
        fx_mul(fx_v("light_angle"), fx_num("0.017453292519943295")),
      ),
      fx_let("lx", fx_call("cos", [fx_v("lrad")])),
      fx_let("ly", fx_call("sin", [fx_v("lrad")])),
      fx_let(
        "base_cos",
        fx_add(fx_mul(fx_v("nx"), fx_v("lx")), fx_mul(fx_v("ny"), fx_v("ly"))),
      ),
      fx_let(
        "base_sin",
        fx_sub(fx_mul(fx_v("ny"), fx_v("lx")), fx_mul(fx_v("nx"), fx_v("ly"))),
      ),
      fx_let("theta", fx_mul(fx_v("anim_time"), two_pi)),
      fx_let(
        "rot_dot",
        fx_add(
          fx_mul(fx_v("base_cos"), fx_call("cos", [fx_v("theta")])),
          fx_mul(fx_v("base_sin"), fx_call("sin", [fx_v("theta")])),
        ),
      ),
      fx_let(
        "thick_vol",
        fx_mul(
          fx_mul(fx_v("thickness"), fx_max(fx_neg(fx_v("sdf")), fx_num("0.0"))),
          fx_num("10.0"),
        ),
      ),
      fx_let(
        "thick_flat",
        fx_mul(fx_mul(fx_v("thickness"), fx_v("depth")), fx_num("2.0")),
      ),
      fx_let(
        "thickness_term",
        fx_select(
          fx_v("thick_flat"),
          fx_v("thick_vol"),
          fx_gt(fx_v("volumetric"), fx_num("0.5")),
        ),
      ),
      fx_let(
        "phase",
        fx_add(
          fx_add(fx_v("hue_shift"), fx_mul(fx_v("dispersion"), fx_v("rot_dot"))),
          fx_v("thickness_term"),
        ),
      ),
      fx_let(
        "spectral",
        fx_vec3f(
          fx_add(
            fx_mul(
              fx_call("cos", [fx_mul(fx_v("phase"), two_pi)]),
              fx_num("0.5"),
            ),
            fx_num("0.5"),
          ),
          fx_add(
            fx_mul(
              fx_call("cos", [
                fx_mul(fx_add(fx_v("phase"), fx_num("0.3333")), two_pi),
              ]),
              fx_num("0.5"),
            ),
            fx_num("0.5"),
          ),
          fx_add(
            fx_mul(
              fx_call("cos", [
                fx_mul(fx_add(fx_v("phase"), fx_num("0.6667")), two_pi),
              ]),
              fx_num("0.5"),
            ),
            fx_num("0.5"),
          ),
        ),
      ),
      fx_let(
        "col",
        fx_mix(
          fx_vec3f(fx_num("1.0"), fx_num("1.0"), fx_num("1.0")),
          fx_v("spectral"),
          fx_v("saturation"),
        ),
      ),
      fx_let("rgb", fx_mul(fx_mul(fx_v("col"), fx_v("rim")), fx_v("intensity"))),
      fx_ret(
        fx_vec4f(
          fx_mem(fx_v("rgb"), "x"),
          fx_mem(fx_v("rgb"), "y"),
          fx_mem(fx_v("rgb"), "z"),
          fx_clamp01(fx_v("rim")),
        ),
      ),
    ]),
  )
}

///|
/// Compute per-channel UV coordinates for directional chromatic aberration
/// (`chromatic_aberration_offset(uv : vec2f, angle_deg : f32, strength : f32, aspect : f32, channel_offset : f32) -> vec2f`).
pub fn chromatic_aberration_offset_fn() -> @TypeGpu.GpuFn {
  @TypeGpu.GpuFn::new(
    "chromatic_aberration_offset",
    params=[
      { name: "uv", ty: @TypeGpu.WgslType::Vec2f, },
      { name: "angle_deg", ty: @TypeGpu.WgslType::F32, },
      { name: "strength", ty: @TypeGpu.WgslType::F32, },
      { name: "aspect", ty: @TypeGpu.WgslType::F32, },
      { name: "channel_offset", ty: @TypeGpu.WgslType::F32, },
    ],
    ret=Some(@TypeGpu.WgslType::Vec2f),
    body=@TypeGpu.Stmt::Block([
      fx_let("angle_rad", fx_call("radians", [fx_v("angle_deg")])),
      fx_let("safe_aspect", fx_max(fx_v("aspect"), fx_num("0.0001"))),
      fx_let(
        "dir",
        fx_vec2f(
          fx_div(fx_call("cos", [fx_v("angle_rad")]), fx_v("safe_aspect")),
          fx_call("sin", [fx_v("angle_rad")]),
        ),
      ),
      fx_let(
        "shift",
        fx_mul(
          fx_mul(fx_v("dir"), fx_mul(fx_v("strength"), fx_num("0.1"))),
          fx_v("channel_offset"),
        ),
      ),
      fx_ret(fx_add(fx_v("uv"), fx_v("shift"))),
    ]),
  )
}

///|
/// Ordered 4x4 Bayer threshold matrix evaluated analytically in `[0, 1)`
/// (`dither_bayer4(coord : vec2f) -> f32`).
pub fn dither_bayer4_fn() -> @TypeGpu.GpuFn {
  let coord = fx_v("coord")
  @TypeGpu.GpuFn::new(
    "dither_bayer4",
    params=[{ name: "coord", ty: @TypeGpu.WgslType::Vec2f, }],
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      fx_let("tx", fx_mod_const(fx_mem(coord, "x"), "4.0")),
      fx_let("ty", fx_mod_const(fx_mem(coord, "y"), "4.0")),
      fx_let("x2", fx_mod_const(fx_v("tx"), "2.0")),
      fx_let("y2", fx_mod_const(fx_v("ty"), "2.0")),
      fx_let("x4h", fx_call("floor", [fx_div(fx_v("tx"), fx_num("2.0"))])),
      fx_let("y4h", fx_call("floor", [fx_div(fx_v("ty"), fx_num("2.0"))])),
      fx_let("b00", fx_bayer_quad(fx_v("x2"), fx_v("y2"))),
      fx_let("b11", fx_bayer_quad(fx_v("x4h"), fx_v("y4h"))),
      fx_ret(
        fx_div(
          fx_add(fx_mul(fx_v("b00"), fx_num("4.0")), fx_v("b11")),
          fx_num("16.0"),
        ),
      ),
    ]),
  )
}

///|
/// Ordered 8x8 Bayer threshold matrix evaluated analytically in `[0, 1)`
/// (`dither_bayer8(coord : vec2f) -> f32`).
pub fn dither_bayer8_fn() -> @TypeGpu.GpuFn {
  let coord = fx_v("coord")
  @TypeGpu.GpuFn::new(
    "dither_bayer8",
    params=[{ name: "coord", ty: @TypeGpu.WgslType::Vec2f, }],
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      fx_let("tx", fx_mod_const(fx_mem(coord, "x"), "8.0")),
      fx_let("ty", fx_mod_const(fx_mem(coord, "y"), "8.0")),
      fx_let("x2", fx_mod_const(fx_v("tx"), "2.0")),
      fx_let("y2", fx_mod_const(fx_v("ty"), "2.0")),
      fx_let("x4", fx_mod_const(fx_v("tx"), "4.0")),
      fx_let("y4", fx_mod_const(fx_v("ty"), "4.0")),
      fx_let("x4h", fx_call("floor", [fx_div(fx_v("x4"), fx_num("2.0"))])),
      fx_let("y4h", fx_call("floor", [fx_div(fx_v("y4"), fx_num("2.0"))])),
      fx_let("x8h", fx_call("floor", [fx_div(fx_v("tx"), fx_num("4.0"))])),
      fx_let("y8h", fx_call("floor", [fx_div(fx_v("ty"), fx_num("4.0"))])),
      fx_let("b00", fx_bayer_quad(fx_v("x2"), fx_v("y2"))),
      fx_let("b11", fx_bayer_quad(fx_v("x4h"), fx_v("y4h"))),
      fx_let("b22", fx_bayer_quad(fx_v("x8h"), fx_v("y8h"))),
      fx_ret(
        fx_div(
          fx_add(
            fx_add(
              fx_mul(fx_v("b00"), fx_num("16.0")),
              fx_mul(fx_v("b11"), fx_num("4.0")),
            ),
            fx_v("b22"),
          ),
          fx_num("64.0"),
        ),
      ),
    ]),
  )
}

///|
/// Aspect-corrected circular vignette attenuation factor in `[0, 1]`
/// (`vignette_factor(uv : vec2f, aspect : f32, radius : f32, intensity : f32) -> f32`).
pub fn vignette_factor_fn() -> @TypeGpu.GpuFn {
  let uv = fx_v("uv")
  @TypeGpu.GpuFn::new(
    "vignette_factor",
    params=[
      { name: "uv", ty: @TypeGpu.WgslType::Vec2f, },
      { name: "aspect", ty: @TypeGpu.WgslType::F32, },
      { name: "radius", ty: @TypeGpu.WgslType::F32, },
      { name: "intensity", ty: @TypeGpu.WgslType::F32, },
    ],
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      fx_let(
        "cx",
        fx_mul(fx_sub(fx_mem(uv, "x"), fx_num("0.5")), fx_v("aspect")),
      ),
      fx_let("cy", fx_sub(fx_mem(uv, "y"), fx_num("0.5"))),
      fx_let("dist", fx_call("length", [fx_vec2f(fx_v("cx"), fx_v("cy"))])),
      fx_let(
        "inner_edge",
        fx_sub(fx_num("1.0"), fx_mul(fx_v("radius"), fx_num("0.9"))),
      ),
      fx_let("outer_edge", fx_add(fx_v("inner_edge"), fx_num("0.5"))),
      fx_let(
        "vignette_val",
        fx_sub(
          fx_num("1.0"),
          fx_smoothstep(fx_v("inner_edge"), fx_v("outer_edge"), fx_v("dist")),
        ),
      ),
      fx_ret(fx_mix(fx_num("1.0"), fx_v("vignette_val"), fx_v("intensity"))),
    ]),
  )
}

///|
/// Sinusoidal CRT horizontal scanline brightness multiplier in
/// `[1 - intensity, 1]` (`crt_scanline(uv_y : f32, frequency : f32, intensity : f32) -> f32`).
pub fn crt_scanline_fn() -> @TypeGpu.GpuFn {
  @TypeGpu.GpuFn::new(
    "crt_scanline",
    params=[
      { name: "uv_y", ty: @TypeGpu.WgslType::F32, },
      { name: "frequency", ty: @TypeGpu.WgslType::F32, },
      { name: "intensity", ty: @TypeGpu.WgslType::F32, },
    ],
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      fx_let(
        "wave",
        fx_call("sin", [
          fx_mul(
            fx_mul(fx_v("uv_y"), fx_v("frequency")),
            fx_num("6.283185307179586"),
          ),
        ]),
      ),
      fx_let(
        "modulated",
        fx_add(fx_mul(fx_v("wave"), fx_num("0.5")), fx_num("0.5")),
      ),
      fx_ret(
        fx_sub(fx_num("1.0"), fx_mul(fx_v("intensity"), fx_v("modulated"))),
      ),
    ]),
  )
}

///|
/// Shadow-weighted integer-hash film grain over `color`
/// (`film_grain(color : vec4f, uv : vec2f, viewport : vec2f, strength : f32, bias : f32, anim_time : f32) -> vec4f`).
pub fn film_grain_fn() -> @TypeGpu.GpuFn {
  let color = fx_v("color")
  let uv = fx_v("uv")
  let vp = fx_v("viewport")
  @TypeGpu.GpuFn::new(
    "film_grain",
    params=[
      { name: "color", ty: @TypeGpu.WgslType::Vec4f, },
      { name: "uv", ty: @TypeGpu.WgslType::Vec2f, },
      { name: "viewport", ty: @TypeGpu.WgslType::Vec2f, },
      { name: "strength", ty: @TypeGpu.WgslType::F32, },
      { name: "bias", ty: @TypeGpu.WgslType::F32, },
      { name: "anim_time", ty: @TypeGpu.WgslType::F32, },
    ],
    ret=Some(@TypeGpu.WgslType::Vec4f),
    body=@TypeGpu.Stmt::Block([
      fx_let(
        "px",
        fx_add(fx_mul(fx_mem(uv, "x"), fx_mem(vp, "x")), fx_v("anim_time")),
      ),
      fx_let(
        "py",
        fx_add(
          fx_mul(fx_mem(uv, "y"), fx_mem(vp, "y")),
          fx_mul(fx_v("anim_time"), fx_num("1.6180339")),
        ),
      ),
      fx_let(
        "ux",
        fx_call("bitcast_u32", [fx_mul(fx_v("px"), fx_num("141421356.0"))]),
      ),
      fx_let(
        "uy",
        fx_call("bitcast_u32", [fx_mul(fx_v("py"), fx_num("2718281828.0"))]),
      ),
      fx_let(
        "h",
        fx_mul(
          @TypeGpu.Expr::Bin(@TypeGpu.BinOp::BitXor, fx_v("ux"), fx_v("uy")),
          fx_num("3141592653u"),
        ),
      ),
      fx_let(
        "noise_val",
        fx_div(fx_call("f32", [fx_v("h")]), fx_num("4294967295.0")),
      ),
      fx_let(
        "grain",
        fx_sub(fx_mul(fx_v("noise_val"), fx_num("2.0")), fx_num("1.0")),
      ),
      fx_let(
        "rgb",
        fx_vec3f(fx_mem(color, "x"), fx_mem(color, "y"), fx_mem(color, "z")),
      ),
      fx_let(
        "brightness",
        fx_clamp01(
          fx_call("dot", [
            fx_v("rgb"),
            fx_vec3f(fx_num("0.2126"), fx_num("0.7152"), fx_num("0.0722")),
          ]),
        ),
      ),
      fx_let("darkness", fx_sub(fx_num("1.0"), fx_v("brightness"))),
      fx_let(
        "dark_factor",
        fx_call("pow", [
          fx_add(fx_v("darkness"), fx_num("0.000001")),
          fx_v("bias"),
        ]),
      ),
      fx_let(
        "delta",
        fx_mul(
          fx_mul(fx_v("grain"), fx_v("dark_factor")),
          fx_mul(fx_v("strength"), fx_num("0.1")),
        ),
      ),
      fx_ret(
        fx_vec4f(
          fx_add(fx_mem(color, "x"), fx_v("delta")),
          fx_add(fx_mem(color, "y"), fx_v("delta")),
          fx_add(fx_mem(color, "z"), fx_v("delta")),
          fx_mem(color, "w"),
        ),
      ),
    ]),
  )
}
