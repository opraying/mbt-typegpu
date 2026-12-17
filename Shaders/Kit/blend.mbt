///|
/// Core 20-mode straight-alpha compositing and OKLab/OKLCh blend kernels for
/// `opraying/typegpu/Shaders/Kit`.

///|
fn kc_v(name : String) -> @TypeGpu.Expr {
  @TypeGpu.Expr::Var(name)
}

///|
fn kc_num(lit : String) -> @TypeGpu.Expr {
  @TypeGpu.Expr::Num(lit)
}

///|
fn kc_add(a : @TypeGpu.Expr, b : @TypeGpu.Expr) -> @TypeGpu.Expr {
  @TypeGpu.Expr::Bin(@TypeGpu.BinOp::Add, a, b)
}

///|
fn kc_sub(a : @TypeGpu.Expr, b : @TypeGpu.Expr) -> @TypeGpu.Expr {
  @TypeGpu.Expr::Bin(@TypeGpu.BinOp::Sub, a, b)
}

///|
fn kc_mul(a : @TypeGpu.Expr, b : @TypeGpu.Expr) -> @TypeGpu.Expr {
  @TypeGpu.Expr::Bin(@TypeGpu.BinOp::Mul, a, b)
}

///|
fn kc_div(a : @TypeGpu.Expr, b : @TypeGpu.Expr) -> @TypeGpu.Expr {
  @TypeGpu.Expr::Bin(@TypeGpu.BinOp::Div, a, b)
}

///|
fn kc_eq(a : @TypeGpu.Expr, b : @TypeGpu.Expr) -> @TypeGpu.Expr {
  @TypeGpu.Expr::Bin(@TypeGpu.BinOp::Eq, a, b)
}

///|
fn kc_lt(a : @TypeGpu.Expr, b : @TypeGpu.Expr) -> @TypeGpu.Expr {
  @TypeGpu.Expr::Bin(@TypeGpu.BinOp::Lt, a, b)
}

///|
fn kc_le(a : @TypeGpu.Expr, b : @TypeGpu.Expr) -> @TypeGpu.Expr {
  @TypeGpu.Expr::Bin(@TypeGpu.BinOp::LtEq, a, b)
}

///|
fn kc_gt(a : @TypeGpu.Expr, b : @TypeGpu.Expr) -> @TypeGpu.Expr {
  @TypeGpu.Expr::Bin(@TypeGpu.BinOp::Gt, a, b)
}

///|
fn kc_ge(a : @TypeGpu.Expr, b : @TypeGpu.Expr) -> @TypeGpu.Expr {
  @TypeGpu.Expr::Bin(@TypeGpu.BinOp::GtEq, a, b)
}

///|
fn kc_neg(a : @TypeGpu.Expr) -> @TypeGpu.Expr {
  @TypeGpu.Expr::Un(@TypeGpu.UnOp::Neg, a)
}

///|
fn kc_call(name : String, args : Array[@TypeGpu.Expr]) -> @TypeGpu.Expr {
  @TypeGpu.Expr::Call(name, args)
}

///|
fn kc_mem(obj : @TypeGpu.Expr, prop : String) -> @TypeGpu.Expr {
  @TypeGpu.Expr::Member(obj, prop)
}

///|
fn kc_idx(arr : @TypeGpu.Expr, i : @TypeGpu.Expr) -> @TypeGpu.Expr {
  @TypeGpu.Expr::Index(arr, i)
}

///|
fn kc_let(name : String, init : @TypeGpu.Expr) -> @TypeGpu.Stmt {
  @TypeGpu.Stmt::Let(name, false, init)
}

///|
fn kc_mut(name : String, init : @TypeGpu.Expr) -> @TypeGpu.Stmt {
  @TypeGpu.Stmt::Let(name, true, init)
}

///|
fn kc_set(
  target : @TypeGpu.Expr,
  op : String,
  value : @TypeGpu.Expr,
) -> @TypeGpu.Stmt {
  @TypeGpu.Stmt::Assign(target, op, value)
}

///|
fn kc_ret(e : @TypeGpu.Expr) -> @TypeGpu.Stmt {
  @TypeGpu.Stmt::Return(Some(e))
}

///|
fn kc_vec2f(x : @TypeGpu.Expr, y : @TypeGpu.Expr) -> @TypeGpu.Expr {
  kc_call("vec2f", [x, y])
}

///|
fn kc_vec3f(
  x : @TypeGpu.Expr,
  y : @TypeGpu.Expr,
  z : @TypeGpu.Expr,
) -> @TypeGpu.Expr {
  kc_call("vec3f", [x, y, z])
}

///|
fn kc_vec3f_splat(s : @TypeGpu.Expr) -> @TypeGpu.Expr {
  kc_call("vec3f", [s])
}

///|
fn kc_vec4f_rgb_a(rgb : @TypeGpu.Expr, a : @TypeGpu.Expr) -> @TypeGpu.Expr {
  kc_call("vec4f", [rgb, a])
}

///|
/// Supported layer blend modes for straight-alpha compositing.
#derive(Eq, Debug)
pub(all) enum BlendMode {
  Normal
  NormalOklch
  NormalOklab
  Multiply
  Screen
  LinearDodge
  Overlay
  Difference
  ColorDodge
  Exclusion
  Color
  Luminosity
  Darken
  Lighten
  ColorBurn
  LinearBurn
  SoftLight
  HardLight
  Hue
  Saturation
}

///|
/// ITU-R BT.709 luminance (`blend_luminance(rgb : vec3f) -> f32`).
pub fn luminance_fn() -> @TypeGpu.GpuFn {
  let rgb = kc_v("rgb")
  @TypeGpu.GpuFn::new(
    "blend_luminance",
    params=[{ name: "rgb", ty: @TypeGpu.WgslType::Vec3f, }],
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      kc_ret(
        kc_add(
          kc_add(
            kc_mul(kc_mem(rgb, "x"), kc_num("0.2126")),
            kc_mul(kc_mem(rgb, "y"), kc_num("0.7152")),
          ),
          kc_mul(kc_mem(rgb, "z"), kc_num("0.0722")),
        ),
      ),
    ]),
  )
}

///|
fn blend_step3_fn() -> @TypeGpu.GpuFn {
  @TypeGpu.GpuFn::new(
    "blend_step3",
    params=[
      { name: "edge", ty: @TypeGpu.WgslType::Vec3f, },
      { name: "x", ty: @TypeGpu.WgslType::Vec3f, },
    ],
    ret=Some(@TypeGpu.WgslType::Vec3f),
    body=@TypeGpu.Stmt::Block([
      kc_ret(
        kc_call("select", [
          kc_vec3f_splat(kc_num("0.0")),
          kc_vec3f_splat(kc_num("1.0")),
          kc_ge(kc_v("x"), kc_v("edge")),
        ]),
      ),
    ]),
  )
}

///|
fn blend_over_composite_fn() -> @TypeGpu.GpuFn {
  let base = kc_v("base")
  @TypeGpu.GpuFn::new(
    "blend_over_composite",
    params=[
      { name: "base", ty: @TypeGpu.WgslType::Vec4f, },
      { name: "blended", ty: @TypeGpu.WgslType::Vec3f, },
      { name: "overlay_alpha", ty: @TypeGpu.WgslType::F32, },
    ],
    ret=Some(@TypeGpu.WgslType::Vec4f),
    body=@TypeGpu.Stmt::Block([
      kc_let(
        "base_weight",
        kc_mul(kc_mem(base, "w"), kc_sub(kc_num("1.0"), kc_v("overlay_alpha"))),
      ),
      kc_let("final_alpha", kc_add(kc_v("overlay_alpha"), kc_v("base_weight"))),
      kc_let(
        "rgb",
        kc_add(
          kc_mul(kc_v("blended"), kc_v("overlay_alpha")),
          kc_mul(kc_mem(base, "xyz"), kc_v("base_weight")),
        ),
      ),
      kc_ret(kc_vec4f_rgb_a(kc_v("rgb"), kc_v("final_alpha"))),
    ]),
  )
}

///|
/// Convert premultiplied-alpha RGBA to straight-alpha RGBA (`unpremultiply_alpha(color : vec4f) -> vec4f`).
pub fn unpremultiply_alpha_fn() -> @TypeGpu.GpuFn {
  let color = kc_v("color")
  @TypeGpu.GpuFn::new(
    "unpremultiply_alpha",
    params=[{ name: "color", ty: @TypeGpu.WgslType::Vec4f, }],
    ret=Some(@TypeGpu.WgslType::Vec4f),
    body=@TypeGpu.Stmt::Block([
      kc_let("alpha", kc_mem(color, "w")),
      kc_let(
        "straight_rgb",
        kc_call("select", [
          kc_vec3f(kc_num("0.0"), kc_num("0.0"), kc_num("0.0")),
          kc_div(kc_mem(color, "xyz"), kc_v("alpha")),
          kc_gt(kc_v("alpha"), kc_num("0.001")),
        ]),
      ),
      kc_ret(kc_vec4f_rgb_a(kc_v("straight_rgb"), kc_v("alpha"))),
    ]),
  )
}

///|
fn make_blend_fn(
  name : String,
  stmts : Array[@TypeGpu.Stmt],
  deps~ : Array[@TypeGpu.GpuFn] = [],
) -> @TypeGpu.GpuFn {
  let all_deps : Array[@TypeGpu.GpuFn] = [blend_over_composite_fn()]
  for d in deps {
    all_deps.push(d)
  }
  let body_stmts : Array[@TypeGpu.Stmt] = [
    kc_let(
      "overlay_alpha",
      kc_mul(kc_mem(kc_v("overlay"), "w"), kc_v("opacity")),
    ),
  ]
  for s in stmts {
    body_stmts.push(s)
  }
  @TypeGpu.GpuFn::new(
    name,
    params=[
      { name: "base", ty: @TypeGpu.WgslType::Vec4f, },
      { name: "overlay", ty: @TypeGpu.WgslType::Vec4f, },
      { name: "opacity", ty: @TypeGpu.WgslType::F32, },
    ],
    ret=Some(@TypeGpu.WgslType::Vec4f),
    deps=all_deps[:],
    body=@TypeGpu.Stmt::Block(body_stmts),
  )
}

///|
/// Normal blend mode (`blend_normal(base : vec4f, overlay : vec4f, opacity : f32) -> vec4f`).
pub fn blend_normal_fn() -> @TypeGpu.GpuFn {
  make_blend_fn("blend_normal", [
    kc_ret(
      kc_call("blend_over_composite", [
        kc_v("base"),
        kc_mem(kc_v("overlay"), "xyz"),
        kc_v("overlay_alpha"),
      ]),
    ),
  ])
}

///|
/// Normal blend in OKLCh space over P3-linear inputs (`blend_normal_oklch(base : vec4f, overlay : vec4f, opacity : f32) -> vec4f`).
pub fn blend_normal_oklch_fn() -> @TypeGpu.GpuFn {
  let base = kc_v("base")
  let overlay = kc_v("overlay")
  @TypeGpu.GpuFn::new(
    "blend_normal_oklch",
    params=[
      { name: "base", ty: @TypeGpu.WgslType::Vec4f, },
      { name: "overlay", ty: @TypeGpu.WgslType::Vec4f, },
      { name: "opacity", ty: @TypeGpu.WgslType::F32, },
    ],
    ret=Some(@TypeGpu.WgslType::Vec4f),
    deps=[
      p3_to_srgb_fn(),
      @Color.linear_rgb_to_oklab_fn(),
      oklab_to_oklch_fn(),
      oklch_to_oklab_fn(),
      @Color.oklab_to_linear_rgb_fn(),
      srgb_to_p3_fn(),
    ],
    body=@TypeGpu.Stmt::Block([
      kc_let("overlay_alpha", kc_mul(kc_mem(overlay, "w"), kc_v("opacity"))),
      kc_let(
        "base_weight",
        kc_mul(kc_mem(base, "w"), kc_sub(kc_num("1.0"), kc_v("overlay_alpha"))),
      ),
      kc_let("final_alpha", kc_add(kc_v("overlay_alpha"), kc_v("base_weight"))),
      kc_let(
        "base_oklch",
        kc_call("oklab_to_oklch", [
          kc_call("linear_rgb_to_oklab", [
            kc_call("p3_to_srgb", [kc_mem(base, "xyz")]),
          ]),
        ]),
      ),
      kc_let(
        "overlay_oklch",
        kc_call("oklab_to_oklch", [
          kc_call("linear_rgb_to_oklab", [
            kc_call("p3_to_srgb", [kc_mem(overlay, "xyz")]),
          ]),
        ]),
      ),
      kc_let(
        "blended_oklch",
        kc_add(
          kc_mul(kc_v("overlay_oklch"), kc_v("overlay_alpha")),
          kc_mul(kc_v("base_oklch"), kc_v("base_weight")),
        ),
      ),
      kc_let(
        "rgb",
        kc_call("srgb_to_p3", [
          kc_call("oklab_to_linear_rgb", [
            kc_call("oklch_to_oklab", [kc_v("blended_oklch")]),
          ]),
        ]),
      ),
      kc_ret(kc_vec4f_rgb_a(kc_v("rgb"), kc_v("final_alpha"))),
    ]),
  )
}

///|
/// Normal blend in OKLab space over P3-linear inputs (`blend_normal_oklab(base : vec4f, overlay : vec4f, opacity : f32) -> vec4f`).
pub fn blend_normal_oklab_fn() -> @TypeGpu.GpuFn {
  let base = kc_v("base")
  let overlay = kc_v("overlay")
  @TypeGpu.GpuFn::new(
    "blend_normal_oklab",
    params=[
      { name: "base", ty: @TypeGpu.WgslType::Vec4f, },
      { name: "overlay", ty: @TypeGpu.WgslType::Vec4f, },
      { name: "opacity", ty: @TypeGpu.WgslType::F32, },
    ],
    ret=Some(@TypeGpu.WgslType::Vec4f),
    deps=[
      p3_to_srgb_fn(),
      @Color.linear_rgb_to_oklab_fn(),
      @Color.oklab_to_linear_rgb_fn(),
      srgb_to_p3_fn(),
    ],
    body=@TypeGpu.Stmt::Block([
      kc_let("overlay_alpha", kc_mul(kc_mem(overlay, "w"), kc_v("opacity"))),
      kc_let(
        "base_weight",
        kc_mul(kc_mem(base, "w"), kc_sub(kc_num("1.0"), kc_v("overlay_alpha"))),
      ),
      kc_let("final_alpha", kc_add(kc_v("overlay_alpha"), kc_v("base_weight"))),
      kc_let(
        "base_oklab",
        kc_call("linear_rgb_to_oklab", [
          kc_call("p3_to_srgb", [kc_mem(base, "xyz")]),
        ]),
      ),
      kc_let(
        "overlay_oklab",
        kc_call("linear_rgb_to_oklab", [
          kc_call("p3_to_srgb", [kc_mem(overlay, "xyz")]),
        ]),
      ),
      kc_let(
        "blended_oklab",
        kc_add(
          kc_mul(kc_v("overlay_oklab"), kc_v("overlay_alpha")),
          kc_mul(kc_v("base_oklab"), kc_v("base_weight")),
        ),
      ),
      kc_let(
        "rgb",
        kc_call("srgb_to_p3", [
          kc_call("oklab_to_linear_rgb", [kc_v("blended_oklab")]),
        ]),
      ),
      kc_ret(kc_vec4f_rgb_a(kc_v("rgb"), kc_v("final_alpha"))),
    ]),
  )
}

///|
/// Multiply blend mode (`blend_multiply(base : vec4f, overlay : vec4f, opacity : f32) -> vec4f`).
pub fn blend_multiply_fn() -> @TypeGpu.GpuFn {
  make_blend_fn("blend_multiply", [
    kc_let(
      "blended",
      kc_mul(kc_mem(kc_v("base"), "xyz"), kc_mem(kc_v("overlay"), "xyz")),
    ),
    kc_ret(
      kc_call("blend_over_composite", [
        kc_v("base"),
        kc_v("blended"),
        kc_v("overlay_alpha"),
      ]),
    ),
  ])
}

///|
/// Screen blend mode (`blend_screen(base : vec4f, overlay : vec4f, opacity : f32) -> vec4f`).
pub fn blend_screen_fn() -> @TypeGpu.GpuFn {
  let one = kc_vec3f_splat(kc_num("1.0"))
  make_blend_fn("blend_screen", [
    kc_let(
      "blended",
      kc_sub(
        one,
        kc_mul(
          kc_sub(one, kc_mem(kc_v("base"), "xyz")),
          kc_sub(one, kc_mem(kc_v("overlay"), "xyz")),
        ),
      ),
    ),
    kc_ret(
      kc_call("blend_over_composite", [
        kc_v("base"),
        kc_v("blended"),
        kc_v("overlay_alpha"),
      ]),
    ),
  ])
}

///|
/// Linear Dodge (additive) blend mode (`blend_linear_dodge(base : vec4f, overlay : vec4f, opacity : f32) -> vec4f`).
pub fn blend_linear_dodge_fn() -> @TypeGpu.GpuFn {
  make_blend_fn("blend_linear_dodge", [
    kc_let(
      "blended",
      kc_add(kc_mem(kc_v("base"), "xyz"), kc_mem(kc_v("overlay"), "xyz")),
    ),
    kc_ret(
      kc_call("blend_over_composite", [
        kc_v("base"),
        kc_v("blended"),
        kc_v("overlay_alpha"),
      ]),
    ),
  ])
}

///|
/// Overlay blend mode (`blend_overlay(base : vec4f, overlay : vec4f, opacity : f32) -> vec4f`).
pub fn blend_overlay_fn() -> @TypeGpu.GpuFn {
  let one = kc_vec3f_splat(kc_num("1.0"))
  let base_rgb = kc_mem(kc_v("base"), "xyz")
  let over_rgb = kc_mem(kc_v("overlay"), "xyz")
  make_blend_fn(
    "blend_overlay",
    [
      kc_let("mult", kc_mul(kc_mul(base_rgb, over_rgb), kc_num("2.0"))),
      kc_let(
        "scr",
        kc_sub(
          one,
          kc_mul(
            kc_mul(kc_sub(one, base_rgb), kc_sub(one, over_rgb)),
            kc_num("2.0"),
          ),
        ),
      ),
      kc_let(
        "blended",
        kc_call("mix", [
          kc_v("mult"),
          kc_v("scr"),
          kc_call("blend_step3", [kc_vec3f_splat(kc_num("0.5")), base_rgb]),
        ]),
      ),
      kc_ret(
        kc_call("blend_over_composite", [
          kc_v("base"),
          kc_v("blended"),
          kc_v("overlay_alpha"),
        ]),
      ),
    ],
    deps=[blend_step3_fn()],
  )
}

///|
/// Difference blend mode (`blend_difference(base : vec4f, overlay : vec4f, opacity : f32) -> vec4f`).
pub fn blend_difference_fn() -> @TypeGpu.GpuFn {
  make_blend_fn("blend_difference", [
    kc_let(
      "blended",
      kc_call("abs", [
        kc_sub(kc_mem(kc_v("base"), "xyz"), kc_mem(kc_v("overlay"), "xyz")),
      ]),
    ),
    kc_ret(
      kc_call("blend_over_composite", [
        kc_v("base"),
        kc_v("blended"),
        kc_v("overlay_alpha"),
      ]),
    ),
  ])
}

///|
/// Color Dodge blend mode (`blend_color_dodge(base : vec4f, overlay : vec4f, opacity : f32) -> vec4f`).
pub fn blend_color_dodge_fn() -> @TypeGpu.GpuFn {
  let base_rgb = kc_mem(kc_v("base"), "xyz")
  let over_rgb = kc_mem(kc_v("overlay"), "xyz")
  let one = kc_vec3f_splat(kc_num("1.0"))
  make_blend_fn(
    "blend_color_dodge",
    [
      kc_let("one_minus_overlay", kc_sub(one, over_rgb)),
      kc_let(
        "safe_denom",
        kc_call("max", [
          kc_v("one_minus_overlay"),
          kc_vec3f_splat(kc_num("0.0001")),
        ]),
      ),
      kc_let(
        "dodged",
        kc_call("mix", [
          base_rgb,
          kc_call("min", [kc_div(base_rgb, kc_v("safe_denom")), one]),
          kc_call("blend_step3", [
            kc_vec3f_splat(kc_num("0.001")),
            kc_v("one_minus_overlay"),
          ]),
        ]),
      ),
      kc_ret(
        kc_call("blend_over_composite", [
          kc_v("base"),
          kc_v("dodged"),
          kc_v("overlay_alpha"),
        ]),
      ),
    ],
    deps=[blend_step3_fn()],
  )
}

///|
/// Exclusion blend mode (`blend_exclusion(base : vec4f, overlay : vec4f, opacity : f32) -> vec4f`).
pub fn blend_exclusion_fn() -> @TypeGpu.GpuFn {
  let base_rgb = kc_mem(kc_v("base"), "xyz")
  let over_rgb = kc_mem(kc_v("overlay"), "xyz")
  make_blend_fn("blend_exclusion", [
    kc_let(
      "blended",
      kc_sub(
        kc_add(base_rgb, over_rgb),
        kc_mul(kc_mul(base_rgb, over_rgb), kc_num("2.0")),
      ),
    ),
    kc_ret(
      kc_call("blend_over_composite", [
        kc_v("base"),
        kc_v("blended"),
        kc_v("overlay_alpha"),
      ]),
    ),
  ])
}

///|
/// Color blend mode preserving base luminance (`blend_color(base : vec4f, overlay : vec4f, opacity : f32) -> vec4f`).
pub fn blend_color_fn() -> @TypeGpu.GpuFn {
  let base_rgb = kc_mem(kc_v("base"), "xyz")
  let over_rgb = kc_mem(kc_v("overlay"), "xyz")
  make_blend_fn(
    "blend_color",
    [
      kc_let("base_lum", kc_call("blend_luminance", [base_rgb])),
      kc_let("overlay_lum", kc_call("blend_luminance", [over_rgb])),
      kc_let("lum_diff", kc_sub(kc_v("base_lum"), kc_v("overlay_lum"))),
      kc_let("blended", kc_add(over_rgb, kc_vec3f_splat(kc_v("lum_diff")))),
      kc_ret(
        kc_call("blend_over_composite", [
          kc_v("base"),
          kc_v("blended"),
          kc_v("overlay_alpha"),
        ]),
      ),
    ],
    deps=[luminance_fn()],
  )
}

///|
/// Luminosity blend mode taking overlay luminance (`blend_luminosity(base : vec4f, overlay : vec4f, opacity : f32) -> vec4f`).
pub fn blend_luminosity_fn() -> @TypeGpu.GpuFn {
  let base_rgb = kc_mem(kc_v("base"), "xyz")
  let over_rgb = kc_mem(kc_v("overlay"), "xyz")
  make_blend_fn(
    "blend_luminosity",
    [
      kc_let("base_lum", kc_call("blend_luminance", [base_rgb])),
      kc_let("overlay_lum", kc_call("blend_luminance", [over_rgb])),
      kc_let(
        "lum_ratio",
        kc_div(kc_v("overlay_lum"), kc_add(kc_v("base_lum"), kc_num("0.0001"))),
      ),
      kc_let("blended", kc_mul(base_rgb, kc_v("lum_ratio"))),
      kc_ret(
        kc_call("blend_over_composite", [
          kc_v("base"),
          kc_v("blended"),
          kc_v("overlay_alpha"),
        ]),
      ),
    ],
    deps=[luminance_fn()],
  )
}

///|
/// Darken blend mode (`blend_darken(base : vec4f, overlay : vec4f, opacity : f32) -> vec4f`).
pub fn blend_darken_fn() -> @TypeGpu.GpuFn {
  make_blend_fn("blend_darken", [
    kc_let(
      "blended",
      kc_call("min", [
        kc_mem(kc_v("base"), "xyz"),
        kc_mem(kc_v("overlay"), "xyz"),
      ]),
    ),
    kc_ret(
      kc_call("blend_over_composite", [
        kc_v("base"),
        kc_v("blended"),
        kc_v("overlay_alpha"),
      ]),
    ),
  ])
}

///|
/// Lighten blend mode (`blend_lighten(base : vec4f, overlay : vec4f, opacity : f32) -> vec4f`).
pub fn blend_lighten_fn() -> @TypeGpu.GpuFn {
  make_blend_fn("blend_lighten", [
    kc_let(
      "blended",
      kc_call("max", [
        kc_mem(kc_v("base"), "xyz"),
        kc_mem(kc_v("overlay"), "xyz"),
      ]),
    ),
    kc_ret(
      kc_call("blend_over_composite", [
        kc_v("base"),
        kc_v("blended"),
        kc_v("overlay_alpha"),
      ]),
    ),
  ])
}

///|
/// Color Burn blend mode (`blend_color_burn(base : vec4f, overlay : vec4f, opacity : f32) -> vec4f`).
pub fn blend_color_burn_fn() -> @TypeGpu.GpuFn {
  let one = kc_vec3f_splat(kc_num("1.0"))
  let zero = kc_vec3f_splat(kc_num("0.0"))
  let base_rgb = kc_mem(kc_v("base"), "xyz")
  let over_rgb = kc_mem(kc_v("overlay"), "xyz")
  make_blend_fn(
    "blend_color_burn",
    [
      kc_let(
        "burned",
        kc_call("max", [
          kc_sub(
            one,
            kc_div(
              kc_sub(one, base_rgb),
              kc_add(over_rgb, kc_vec3f_splat(kc_num("0.0001"))),
            ),
          ),
          zero,
        ]),
      ),
      kc_let(
        "blended",
        kc_call("mix", [
          zero,
          kc_v("burned"),
          kc_call("blend_step3", [kc_vec3f_splat(kc_num("0.0001")), over_rgb]),
        ]),
      ),
      kc_ret(
        kc_call("blend_over_composite", [
          kc_v("base"),
          kc_v("blended"),
          kc_v("overlay_alpha"),
        ]),
      ),
    ],
    deps=[blend_step3_fn()],
  )
}

///|
/// Linear Burn blend mode (`blend_linear_burn(base : vec4f, overlay : vec4f, opacity : f32) -> vec4f`).
pub fn blend_linear_burn_fn() -> @TypeGpu.GpuFn {
  let base_rgb = kc_mem(kc_v("base"), "xyz")
  let over_rgb = kc_mem(kc_v("overlay"), "xyz")
  make_blend_fn("blend_linear_burn", [
    kc_let(
      "blended",
      kc_call("max", [
        kc_add(kc_add(base_rgb, over_rgb), kc_vec3f_splat(kc_num("-1.0"))),
        kc_vec3f_splat(kc_num("0.0")),
      ]),
    ),
    kc_ret(
      kc_call("blend_over_composite", [
        kc_v("base"),
        kc_v("blended"),
        kc_v("overlay_alpha"),
      ]),
    ),
  ])
}

///|
/// Soft Light blend mode using Pegtop formula (`blend_soft_light(base : vec4f, overlay : vec4f, opacity : f32) -> vec4f`).
pub fn blend_soft_light_fn() -> @TypeGpu.GpuFn {
  let one = kc_vec3f_splat(kc_num("1.0"))
  let base_rgb = kc_mem(kc_v("base"), "xyz")
  let over_rgb = kc_mem(kc_v("overlay"), "xyz")
  make_blend_fn(
    "blend_soft_light",
    [
      kc_let("mult", kc_mul(kc_mul(base_rgb, over_rgb), kc_num("2.0"))),
      kc_let("base_sq", kc_mul(base_rgb, base_rgb)),
      kc_let(
        "soft_dark",
        kc_add(
          kc_v("mult"),
          kc_mul(kc_v("base_sq"), kc_sub(one, kc_mul(over_rgb, kc_num("2.0")))),
        ),
      ),
      kc_let(
        "base_sqrt",
        kc_call("sqrt", [
          kc_call("max", [base_rgb, kc_vec3f_splat(kc_num("0.0"))]),
        ]),
      ),
      kc_let(
        "soft_light_val",
        kc_add(
          kc_mul(kc_mul(base_rgb, kc_sub(one, over_rgb)), kc_num("2.0")),
          kc_mul(
            kc_v("base_sqrt"),
            kc_sub(kc_mul(over_rgb, kc_num("2.0")), one),
          ),
        ),
      ),
      kc_let(
        "blended",
        kc_call("mix", [
          kc_v("soft_dark"),
          kc_v("soft_light_val"),
          kc_call("blend_step3", [kc_vec3f_splat(kc_num("0.5")), over_rgb]),
        ]),
      ),
      kc_ret(
        kc_call("blend_over_composite", [
          kc_v("base"),
          kc_v("blended"),
          kc_v("overlay_alpha"),
        ]),
      ),
    ],
    deps=[blend_step3_fn()],
  )
}

///|
/// Hard Light blend mode (`blend_hard_light(base : vec4f, overlay : vec4f, opacity : f32) -> vec4f`).
pub fn blend_hard_light_fn() -> @TypeGpu.GpuFn {
  let one = kc_vec3f_splat(kc_num("1.0"))
  let base_rgb = kc_mem(kc_v("base"), "xyz")
  let over_rgb = kc_mem(kc_v("overlay"), "xyz")
  make_blend_fn(
    "blend_hard_light",
    [
      kc_let("mult", kc_mul(kc_mul(base_rgb, over_rgb), kc_num("2.0"))),
      kc_let(
        "scr",
        kc_sub(
          one,
          kc_mul(
            kc_mul(kc_sub(one, base_rgb), kc_sub(one, over_rgb)),
            kc_num("2.0"),
          ),
        ),
      ),
      kc_let(
        "blended",
        kc_call("mix", [
          kc_v("mult"),
          kc_v("scr"),
          kc_call("blend_step3", [kc_vec3f_splat(kc_num("0.5")), over_rgb]),
        ]),
      ),
      kc_ret(
        kc_call("blend_over_composite", [
          kc_v("base"),
          kc_v("blended"),
          kc_v("overlay_alpha"),
        ]),
      ),
    ],
    deps=[blend_step3_fn()],
  )
}

///|
/// Hue blend mode with NaN-safe chroma length guard (`blend_hue(base : vec4f, overlay : vec4f, opacity : f32) -> vec4f`).
pub fn blend_hue_fn() -> @TypeGpu.GpuFn {
  let base_rgb = kc_mem(kc_v("base"), "xyz")
  let over_rgb = kc_mem(kc_v("overlay"), "xyz")
  make_blend_fn(
    "blend_hue",
    [
      kc_let("base_lum", kc_call("blend_luminance", [base_rgb])),
      kc_let("overlay_lum", kc_call("blend_luminance", [over_rgb])),
      kc_let("base_chroma", kc_sub(base_rgb, kc_vec3f_splat(kc_v("base_lum")))),
      kc_let(
        "overlay_chroma",
        kc_sub(over_rgb, kc_vec3f_splat(kc_v("overlay_lum"))),
      ),
      kc_let("base_chroma_len", kc_call("length", [kc_v("base_chroma")])),
      kc_let("overlay_chroma_len", kc_call("length", [kc_v("overlay_chroma")])),
      kc_let(
        "safe_len",
        kc_call("max", [kc_v("overlay_chroma_len"), kc_num("0.0001")]),
      ),
      kc_let(
        "overlay_chroma_dir",
        kc_call("select", [
          kc_vec3f_splat(kc_num("0.0")),
          kc_div(kc_v("overlay_chroma"), kc_v("safe_len")),
          kc_gt(kc_v("overlay_chroma_len"), kc_num("0.0001")),
        ]),
      ),
      kc_let(
        "blended",
        kc_add(
          kc_mul(kc_v("overlay_chroma_dir"), kc_v("base_chroma_len")),
          kc_vec3f_splat(kc_v("base_lum")),
        ),
      ),
      kc_ret(
        kc_call("blend_over_composite", [
          kc_v("base"),
          kc_v("blended"),
          kc_v("overlay_alpha"),
        ]),
      ),
    ],
    deps=[luminance_fn()],
  )
}

///|
/// Saturation blend mode with NaN-safe chroma length guard (`blend_saturation(base : vec4f, overlay : vec4f, opacity : f32) -> vec4f`).
pub fn blend_saturation_fn() -> @TypeGpu.GpuFn {
  let base_rgb = kc_mem(kc_v("base"), "xyz")
  let over_rgb = kc_mem(kc_v("overlay"), "xyz")
  make_blend_fn(
    "blend_saturation",
    [
      kc_let("base_lum", kc_call("blend_luminance", [base_rgb])),
      kc_let("overlay_lum", kc_call("blend_luminance", [over_rgb])),
      kc_let("base_chroma", kc_sub(base_rgb, kc_vec3f_splat(kc_v("base_lum")))),
      kc_let(
        "overlay_chroma",
        kc_sub(over_rgb, kc_vec3f_splat(kc_v("overlay_lum"))),
      ),
      kc_let("base_chroma_len", kc_call("length", [kc_v("base_chroma")])),
      kc_let(
        "safe_len",
        kc_call("max", [kc_v("base_chroma_len"), kc_num("0.0001")]),
      ),
      kc_let(
        "base_chroma_dir",
        kc_call("select", [
          kc_vec3f_splat(kc_num("0.0")),
          kc_div(kc_v("base_chroma"), kc_v("safe_len")),
          kc_gt(kc_v("base_chroma_len"), kc_num("0.0001")),
        ]),
      ),
      kc_let("overlay_chroma_len", kc_call("length", [kc_v("overlay_chroma")])),
      kc_let(
        "blended",
        kc_add(
          kc_mul(kc_v("base_chroma_dir"), kc_v("overlay_chroma_len")),
          kc_vec3f_splat(kc_v("base_lum")),
        ),
      ),
      kc_ret(
        kc_call("blend_over_composite", [
          kc_v("base"),
          kc_v("blended"),
          kc_v("overlay_alpha"),
        ]),
      ),
    ],
    deps=[luminance_fn()],
  )
}

///|
/// Return the `GpuFn` implementing the given `BlendMode`.
pub fn blend_fn_for(mode : BlendMode) -> @TypeGpu.GpuFn {
  match mode {
    Normal => blend_normal_fn()
    NormalOklch => blend_normal_oklch_fn()
    NormalOklab => blend_normal_oklab_fn()
    Multiply => blend_multiply_fn()
    Screen => blend_screen_fn()
    LinearDodge => blend_linear_dodge_fn()
    Overlay => blend_overlay_fn()
    Difference => blend_difference_fn()
    ColorDodge => blend_color_dodge_fn()
    Exclusion => blend_exclusion_fn()
    Color => blend_color_fn()
    Luminosity => blend_luminosity_fn()
    Darken => blend_darken_fn()
    Lighten => blend_lighten_fn()
    ColorBurn => blend_color_burn_fn()
    LinearBurn => blend_linear_burn_fn()
    SoftLight => blend_soft_light_fn()
    HardLight => blend_hard_light_fn()
    Hue => blend_hue_fn()
    Saturation => blend_saturation_fn()
  }
}
