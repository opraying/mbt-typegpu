///|
/// Tone-mapping operators, color-space conversions, multi-stop gradient packing,
/// and pointwise color adjustments for `opraying/typegpu/Shaders/Kit`.

///|
/// Supported HDR-to-LDR tone mapping curves.
#derive(Eq, Debug)
pub(all) enum ToneMappingMode {
  Linear
  Reinhard
  Cineon
  Aces
  Agx
  Neutral
  Hable
  Unreal
}

///|
/// Linear passthrough tone mapping (`tonemap_linear(color : vec3f) -> vec3f`).
pub fn tonemap_linear_fn() -> @TypeGpu.GpuFn {
  let c = kc_v("color")
  @TypeGpu.GpuFn::new(
    "tonemap_linear",
    params=[{ name: "color", ty: @TypeGpu.WgslType::Vec3f, }],
    ret=Some(@TypeGpu.WgslType::Vec3f),
    body=@TypeGpu.Stmt::Block([
      kc_ret(kc_vec3f(kc_mem(c, "x"), kc_mem(c, "y"), kc_mem(c, "z"))),
    ]),
  )
}

///|
/// Cineon (Hejl-Burgess-Dawson) filmic tone mapping (`tonemap_cineon(color : vec3f) -> vec3f`).
pub fn tonemap_cineon_fn() -> @TypeGpu.GpuFn {
  let c = kc_v("c")
  @TypeGpu.GpuFn::new(
    "tonemap_cineon",
    params=[{ name: "color", ty: @TypeGpu.WgslType::Vec3f, }],
    ret=Some(@TypeGpu.WgslType::Vec3f),
    body=@TypeGpu.Stmt::Block([
      kc_let(
        "c",
        kc_call("max", [
          kc_sub(kc_v("color"), kc_vec3f_splat(kc_num("0.004"))),
          kc_vec3f_splat(kc_num("0.0")),
        ]),
      ),
      kc_let(
        "a",
        kc_mul(
          c,
          kc_add(kc_mul(c, kc_num("6.2")), kc_vec3f_splat(kc_num("0.5"))),
        ),
      ),
      kc_let(
        "b",
        kc_add(
          kc_mul(
            c,
            kc_add(kc_mul(c, kc_num("6.2")), kc_vec3f_splat(kc_num("1.7"))),
          ),
          kc_vec3f_splat(kc_num("0.06")),
        ),
      ),
      kc_ret(
        kc_call("pow", [
          kc_div(kc_v("a"), kc_v("b")),
          kc_vec3f_splat(kc_num("2.2")),
        ]),
      ),
    ]),
  )
}

///|
fn agx_contrast_approx_fn() -> @TypeGpu.GpuFn {
  let x = kc_v("x")
  let x2 = kc_v("x2")
  let x4 = kc_v("x4")
  @TypeGpu.GpuFn::new(
    "agx_contrast_approx",
    params=[{ name: "x", ty: @TypeGpu.WgslType::Vec3f, }],
    ret=Some(@TypeGpu.WgslType::Vec3f),
    body=@TypeGpu.Stmt::Block([
      kc_let("x2", kc_mul(x, x)),
      kc_let("x4", kc_mul(x2, x2)),
      kc_ret(
        kc_add(
          kc_sub(
            kc_mul(kc_mul(x4, x2), kc_num("15.5")),
            kc_mul(kc_mul(x4, x), kc_num("40.14")),
          ),
          kc_add(
            kc_sub(
              kc_mul(x4, kc_num("31.96")),
              kc_mul(kc_mul(x2, x), kc_num("6.868")),
            ),
            kc_add(
              kc_mul(x2, kc_num("0.4298")),
              kc_sub(
                kc_mul(x, kc_num("0.1191")),
                kc_vec3f_splat(kc_num("0.00232")),
              ),
            ),
          ),
        ),
      ),
    ]),
  )
}

///|
fn kc_mat3(vals : Array[String]) -> @TypeGpu.Expr {
  @TypeGpu.Expr::Call("mat3x3f", vals.map(kc_num))
}

///|
/// AgX tone mapping operator (`tonemap_agx(color : vec3f) -> vec3f`).
pub fn tonemap_agx_fn() -> @TypeGpu.GpuFn {
  let srgb_to_rec2020 = kc_mat3([
    "0.6274", "0.0691", "0.0164", "0.3293", "0.9195", "0.088", "0.0433", "0.0113",
    "0.8956",
  ])
  let rec2020_to_srgb = kc_mat3([
    "1.6605", "-0.1246", "-0.0182", "-0.5876", "1.1329", "-0.1006", "-0.0728", "-0.0083",
    "1.1187",
  ])
  let agx_inset = kc_mat3([
    "0.856627153315983", "0.137318972929847", "0.11189821299995", "0.0951212405381588",
    "0.761241990602591", "0.0767994186031903", "0.0482516061458583", "0.101439036467562",
    "0.811302368396859",
  ])
  let agx_outset = kc_mat3([
    "1.1271005818144368", "-0.1413297634984383", "-0.14132976349843826", "-0.11060664309660323",
    "1.157823702216272", "-0.11060664309660294", "-0.016493938717834573", "-0.016493938717834257",
    "1.2519364065950405",
  ])
  let zero = kc_vec3f_splat(kc_num("0.0"))
  let one = kc_vec3f_splat(kc_num("1.0"))
  @TypeGpu.GpuFn::new(
    "tonemap_agx",
    params=[{ name: "color", ty: @TypeGpu.WgslType::Vec3f, }],
    ret=Some(@TypeGpu.WgslType::Vec3f),
    deps=[agx_contrast_approx_fn()],
    body=@TypeGpu.Stmt::Block([
      kc_mut("c", kc_mul(srgb_to_rec2020, kc_v("color"))),
      kc_set(kc_v("c"), "=", kc_mul(agx_inset, kc_v("c"))),
      kc_set(
        kc_v("c"),
        "=",
        kc_call("max", [kc_v("c"), kc_vec3f_splat(kc_num("1.0e-10"))]),
      ),
      kc_set(kc_v("c"), "=", kc_call("log2", [kc_v("c")])),
      kc_set(
        kc_v("c"),
        "=",
        kc_div(
          kc_sub(kc_v("c"), kc_vec3f_splat(kc_num("-12.47393"))),
          kc_num("16.499999"),
        ),
      ),
      kc_set(kc_v("c"), "=", kc_call("clamp", [kc_v("c"), zero, one])),
      kc_set(kc_v("c"), "=", kc_call("agx_contrast_approx", [kc_v("c")])),
      kc_set(kc_v("c"), "=", kc_mul(agx_outset, kc_v("c"))),
      kc_set(
        kc_v("c"),
        "=",
        kc_call("pow", [
          kc_call("max", [kc_v("c"), zero]),
          kc_vec3f_splat(kc_num("2.2")),
        ]),
      ),
      kc_set(kc_v("c"), "=", kc_mul(rec2020_to_srgb, kc_v("c"))),
      kc_ret(kc_call("clamp", [kc_v("c"), zero, one])),
    ]),
  )
}

///|
/// Unreal Engine tone mapping curve (`tonemap_unreal(color : vec3f) -> vec3f`).
pub fn tonemap_unreal_fn() -> @TypeGpu.GpuFn {
  let c = kc_v("color")
  @TypeGpu.GpuFn::new(
    "tonemap_unreal",
    params=[{ name: "color", ty: @TypeGpu.WgslType::Vec3f, }],
    ret=Some(@TypeGpu.WgslType::Vec3f),
    body=@TypeGpu.Stmt::Block([
      kc_ret(
        kc_mul(
          kc_div(c, kc_add(c, kc_vec3f_splat(kc_num("0.155")))),
          kc_num("1.019"),
        ),
      ),
    ]),
  )
}

///|
/// Return the `GpuFn` implementing the given `ToneMappingMode`.
pub fn tonemap_fn_for(mode : ToneMappingMode) -> @TypeGpu.GpuFn {
  match mode {
    Linear => tonemap_linear_fn()
    Reinhard => @Color.reinhard_fn()
    Cineon => tonemap_cineon_fn()
    Aces => @Color.aces_fn()
    Agx => tonemap_agx_fn()
    Neutral => @Color.neutral_fn()
    Hable => @Color.hable_fn()
    Unreal => tonemap_unreal_fn()
  }
}

///|
/// Linear Display-P3 to linear sRGB conversion (`p3_to_srgb(p3 : vec3f) -> vec3f`).
pub fn p3_to_srgb_fn() -> @TypeGpu.GpuFn {
  let p3 = kc_v("p3")
  let px = kc_mem(p3, "x")
  let py = kc_mem(p3, "y")
  let pz = kc_mem(p3, "z")
  @TypeGpu.GpuFn::new(
    "p3_to_srgb",
    params=[{ name: "p3", ty: @TypeGpu.WgslType::Vec3f, }],
    ret=Some(@TypeGpu.WgslType::Vec3f),
    body=@TypeGpu.Stmt::Block([
      kc_let(
        "r",
        kc_sub(kc_mul(px, kc_num("1.2249401")), kc_mul(py, kc_num("0.2249404"))),
      ),
      kc_let(
        "g",
        kc_add(
          kc_mul(px, kc_num("-0.0420569")),
          kc_mul(py, kc_num("1.0420571")),
        ),
      ),
      kc_let(
        "b",
        kc_add(
          kc_sub(
            kc_mul(px, kc_num("-0.0196376")),
            kc_mul(py, kc_num("0.0786361")),
          ),
          kc_mul(pz, kc_num("1.0982735")),
        ),
      ),
      kc_ret(kc_vec3f(kc_v("r"), kc_v("g"), kc_v("b"))),
    ]),
  )
}

///|
/// Linear sRGB to linear Display-P3 conversion (`srgb_to_p3(srgb : vec3f) -> vec3f`).
pub fn srgb_to_p3_fn() -> @TypeGpu.GpuFn {
  let srgb = kc_v("srgb")
  let sx = kc_mem(srgb, "x")
  let sy = kc_mem(srgb, "y")
  let sz = kc_mem(srgb, "z")
  @TypeGpu.GpuFn::new(
    "srgb_to_p3",
    params=[{ name: "srgb", ty: @TypeGpu.WgslType::Vec3f, }],
    ret=Some(@TypeGpu.WgslType::Vec3f),
    body=@TypeGpu.Stmt::Block([
      kc_let(
        "r",
        kc_add(kc_mul(sx, kc_num("0.8224621")), kc_mul(sy, kc_num("0.177538"))),
      ),
      kc_let(
        "g",
        kc_add(kc_mul(sx, kc_num("0.0331941")), kc_mul(sy, kc_num("0.9668058"))),
      ),
      kc_let(
        "b",
        kc_add(
          kc_add(
            kc_mul(sx, kc_num("0.0170826")),
            kc_mul(sy, kc_num("0.0723974")),
          ),
          kc_mul(sz, kc_num("0.9105199")),
        ),
      ),
      kc_ret(kc_vec3f(kc_v("r"), kc_v("g"), kc_v("b"))),
    ]),
  )
}

///|
/// OKLab `(L, a, b)` to cylindrical OKLCh `(L, C, h)` (`oklab_to_oklch(lab : vec3f) -> vec3f`).
pub fn oklab_to_oklch_fn() -> @TypeGpu.GpuFn {
  let lab = kc_v("lab")
  @TypeGpu.GpuFn::new(
    "oklab_to_oklch",
    params=[{ name: "lab", ty: @TypeGpu.WgslType::Vec3f, }],
    ret=Some(@TypeGpu.WgslType::Vec3f),
    body=@TypeGpu.Stmt::Block([
      kc_let("L", kc_mem(lab, "x")),
      kc_let("a", kc_mem(lab, "y")),
      kc_let("b", kc_mem(lab, "z")),
      kc_let(
        "C",
        kc_call("sqrt", [
          kc_add(kc_mul(kc_v("a"), kc_v("a")), kc_mul(kc_v("b"), kc_v("b"))),
        ]),
      ),
      kc_let("h", kc_call("atan2", [kc_v("b"), kc_v("a")])),
      kc_ret(kc_vec3f(kc_v("L"), kc_v("C"), kc_v("h"))),
    ]),
  )
}

///|
/// Cylindrical OKLCh `(L, C, h)` to OKLab `(L, a, b)` (`oklch_to_oklab(lch : vec3f) -> vec3f`).
pub fn oklch_to_oklab_fn() -> @TypeGpu.GpuFn {
  let lch = kc_v("lch")
  @TypeGpu.GpuFn::new(
    "oklch_to_oklab",
    params=[{ name: "lch", ty: @TypeGpu.WgslType::Vec3f, }],
    ret=Some(@TypeGpu.WgslType::Vec3f),
    body=@TypeGpu.Stmt::Block([
      kc_let("L", kc_mem(lch, "x")),
      kc_let("C", kc_mem(lch, "y")),
      kc_let("h", kc_mem(lch, "z")),
      kc_ret(
        kc_vec3f(
          kc_v("L"),
          kc_mul(kc_v("C"), kc_call("cos", [kc_v("h")])),
          kc_mul(kc_v("C"), kc_call("sin", [kc_v("h")])),
        ),
      ),
    ]),
  )
}

///|
fn kit_select_rgb_by_sector_fn() -> @TypeGpu.GpuFn {
  let c = kc_v("c")
  let x = kc_v("x")
  let sec = kc_v("sector")
  @TypeGpu.GpuFn::new(
    "kit_select_rgb_by_sector",
    params=[
      { name: "c", ty: @TypeGpu.WgslType::F32, },
      { name: "x", ty: @TypeGpu.WgslType::F32, },
      { name: "sector", ty: @TypeGpu.WgslType::F32, },
    ],
    ret=Some(@TypeGpu.WgslType::Vec3f),
    body=@TypeGpu.Stmt::Block([
      kc_mut("r", kc_num("0.0")),
      kc_mut("g", kc_num("0.0")),
      kc_mut("b", kc_num("0.0")),
      @TypeGpu.Stmt::If(
        kc_lt(sec, kc_num("1.0")),
        @TypeGpu.Stmt::Block([
          kc_set(kc_v("r"), "=", c),
          kc_set(kc_v("g"), "=", x),
        ]),
        Some(
          @TypeGpu.Stmt::If(
            kc_lt(sec, kc_num("2.0")),
            @TypeGpu.Stmt::Block([
              kc_set(kc_v("r"), "=", x),
              kc_set(kc_v("g"), "=", c),
            ]),
            Some(
              @TypeGpu.Stmt::If(
                kc_lt(sec, kc_num("3.0")),
                @TypeGpu.Stmt::Block([
                  kc_set(kc_v("g"), "=", c),
                  kc_set(kc_v("b"), "=", x),
                ]),
                Some(
                  @TypeGpu.Stmt::If(
                    kc_lt(sec, kc_num("4.0")),
                    @TypeGpu.Stmt::Block([
                      kc_set(kc_v("g"), "=", x),
                      kc_set(kc_v("b"), "=", c),
                    ]),
                    Some(
                      @TypeGpu.Stmt::If(
                        kc_lt(sec, kc_num("5.0")),
                        @TypeGpu.Stmt::Block([
                          kc_set(kc_v("r"), "=", x),
                          kc_set(kc_v("b"), "=", c),
                        ]),
                        Some(
                          @TypeGpu.Stmt::Block([
                            kc_set(kc_v("r"), "=", c),
                            kc_set(kc_v("b"), "=", x),
                          ]),
                        ),
                      ),
                    ),
                  ),
                ),
              ),
            ),
          ),
        ),
      ),
      kc_ret(kc_vec3f(kc_v("r"), kc_v("g"), kc_v("b"))),
    ]),
  )
}

///|
/// RGB to HSL conversion with hue in radians `[0, 2*pi)` (`rgb_to_hsl(rgb : vec3f) -> vec3f`).
pub fn rgb_to_hsl_fn() -> @TypeGpu.GpuFn {
  let rgb = kc_v("rgb")
  let r = kc_v("r")
  let g = kc_v("g")
  let b = kc_v("b")
  let eps = kc_num("0.0001")
  @TypeGpu.GpuFn::new(
    "rgb_to_hsl",
    params=[{ name: "rgb", ty: @TypeGpu.WgslType::Vec3f, }],
    ret=Some(@TypeGpu.WgslType::Vec3f),
    body=@TypeGpu.Stmt::Block([
      kc_let("r", kc_mem(rgb, "x")),
      kc_let("g", kc_mem(rgb, "y")),
      kc_let("b", kc_mem(rgb, "z")),
      kc_let("max_val", kc_call("max", [kc_call("max", [r, g]), b])),
      kc_let("min_val", kc_call("min", [kc_call("min", [r, g]), b])),
      kc_let("delta", kc_sub(kc_v("max_val"), kc_v("min_val"))),
      kc_let(
        "l",
        kc_mul(kc_add(kc_v("max_val"), kc_v("min_val")), kc_num("0.5")),
      ),
      kc_let(
        "sat_denom",
        kc_call("max", [
          kc_sub(
            kc_num("1.0"),
            kc_call("abs", [
              kc_sub(kc_mul(kc_v("l"), kc_num("2.0")), kc_num("1.0")),
            ]),
          ),
          eps,
        ]),
      ),
      kc_let("s", kc_div(kc_v("delta"), kc_v("sat_denom"))),
      kc_let("safe_delta", kc_call("max", [kc_v("delta"), eps])),
      kc_let("is_r_max", kc_eq(kc_v("max_val"), r)),
      kc_let("is_g_max", kc_eq(kc_v("max_val"), g)),
      kc_let("hue_r", kc_div(kc_sub(g, b), kc_v("safe_delta"))),
      kc_let(
        "hue_g",
        kc_add(kc_num("2.0"), kc_div(kc_sub(b, r), kc_v("safe_delta"))),
      ),
      kc_let(
        "hue_b",
        kc_add(kc_num("4.0"), kc_div(kc_sub(r, g), kc_v("safe_delta"))),
      ),
      kc_let(
        "hue_raw",
        kc_call("select", [
          kc_call("select", [kc_v("hue_b"), kc_v("hue_g"), kc_v("is_g_max")]),
          kc_v("hue_r"),
          kc_v("is_r_max"),
        ]),
      ),
      kc_let(
        "hue",
        kc_call("select", [
          kc_v("hue_raw"),
          kc_add(kc_v("hue_raw"), kc_num("6.0")),
          kc_lt(kc_v("hue_raw"), kc_num("0.0")),
        ]),
      ),
      kc_let("h", kc_mul(kc_v("hue"), kc_num("1.0471975512"))),
      kc_ret(kc_vec3f(kc_v("h"), kc_v("s"), kc_v("l"))),
    ]),
  )
}

///|
/// HSL (hue in radians) to RGB conversion (`hsl_to_rgb(hsl : vec3f) -> vec3f`).
pub fn hsl_to_rgb_fn() -> @TypeGpu.GpuFn {
  let hsl = kc_v("hsl")
  @TypeGpu.GpuFn::new(
    "hsl_to_rgb",
    params=[{ name: "hsl", ty: @TypeGpu.WgslType::Vec3f, }],
    ret=Some(@TypeGpu.WgslType::Vec3f),
    deps=[kit_select_rgb_by_sector_fn()],
    body=@TypeGpu.Stmt::Block([
      kc_let("h", kc_mem(hsl, "x")),
      kc_let("s", kc_mem(hsl, "y")),
      kc_let("l", kc_mem(hsl, "z")),
      kc_let(
        "c",
        kc_mul(
          kc_v("s"),
          kc_sub(
            kc_num("1.0"),
            kc_call("abs", [
              kc_sub(kc_mul(kc_v("l"), kc_num("2.0")), kc_num("1.0")),
            ]),
          ),
        ),
      ),
      kc_let("h_raw", kc_div(kc_v("h"), kc_num("1.0471975512"))),
      kc_let(
        "h_prime",
        kc_sub(
          kc_v("h_raw"),
          kc_mul(
            kc_num("6.0"),
            kc_call("floor", [kc_div(kc_v("h_raw"), kc_num("6.0"))]),
          ),
        ),
      ),
      kc_let(
        "x",
        kc_mul(
          kc_v("c"),
          kc_sub(
            kc_num("1.0"),
            kc_call("abs", [
              kc_sub(
                @TypeGpu.Expr::Bin(
                  @TypeGpu.BinOp::Mod,
                  kc_v("h_prime"),
                  kc_num("2.0"),
                ),
                kc_num("1.0"),
              ),
            ]),
          ),
        ),
      ),
      kc_let("m", kc_sub(kc_v("l"), kc_mul(kc_v("c"), kc_num("0.5")))),
      kc_let("sector", kc_call("floor", [kc_v("h_prime")])),
      kc_ret(
        kc_add(
          kc_call("kit_select_rgb_by_sector", [
            kc_v("c"),
            kc_v("x"),
            kc_v("sector"),
          ]),
          kc_vec3f_splat(kc_v("m")),
        ),
      ),
    ]),
  )
}

///|
/// A single color gradient stop with normalized position and RGBA components.
#derive(Eq, Debug)
pub(all) struct ColorStop {
  position : Double
  r : Double
  g : Double
  b : Double
  a : Double
}

///|
fn gpu_color_stop_ty() -> @TypeGpu.WgslType {
  @TypeGpu.WgslType::Struct("ColorStopGpu", [
    ("color", @TypeGpu.WgslType::Vec4f),
    ("position", @TypeGpu.WgslType::F32),
  ])
}

///|
/// Return the `@TypeGpu.Layout` (`StructOf("ColorStopGpu", [color: Vec4f, position: F32])`)
/// matching `pack_stops` and `sample_color_stops_fn` storage buffers.
pub fn color_stop_layout() -> @TypeGpu.Layout {
  @TypeGpu.Layout::StructOf("ColorStopGpu", [
    ("color", @TypeGpu.Layout::Vec4f),
    ("position", @TypeGpu.Layout::F32),
  ])
}

///|
/// Sort `stops` stably by `position` and pack each stop into `@TypeGpu.Value`
/// struct elements (`{ color: vec4f, position: f32 }`) for GPU buffer upload.
pub fn pack_stops(stops : ArrayView[ColorStop]) -> Array[@TypeGpu.Value] {
  let indexed : Array[(Int32, ColorStop)] = []
  for i in 0..<stops.length() {
    indexed.push((i, stops[i]))
  }
  indexed.sort_by(fn(a : (Int32, ColorStop), b : (Int32, ColorStop)) -> Int32 {
    if a.1.position < b.1.position {
      -1
    } else if a.1.position > b.1.position {
      1
    } else {
      a.0 - b.0
    }
  })
  let out : Array[@TypeGpu.Value] = Array(capacity=indexed.length())
  for pair in indexed {
    let s = pair.1
    out.push(
      @TypeGpu.Value::FieldsOf([
        @TypeGpu.Value::VecOf([s.r, s.g, s.b, s.a]),
        @TypeGpu.Value::ScalarF(s.position),
      ]),
    )
  }
  out
}

///|
/// Sample a sorted `color_stops` storage buffer with alpha-weighted linear
/// interpolation (`sample_color_stops(t : f32, stop_count : u32) -> vec4f`).
pub fn sample_color_stops_fn() -> @TypeGpu.GpuFn {
  let stop_ty = gpu_color_stop_ty()
  let stops = kc_v("color_stops")
  let i = kc_v("i")
  @TypeGpu.GpuFn::new(
    "sample_color_stops",
    params=[
      { name: "t", ty: @TypeGpu.WgslType::F32, },
      { name: "stop_count", ty: @TypeGpu.WgslType::U32, },
    ],
    ret=Some(@TypeGpu.WgslType::Vec4f),
    bindings=[
      {
        group: 0U,
        binding: 0U,
        name: "color_stops",
        kind: @TypeGpu.BindingKind::StorageRead(stop_ty),
      },
    ],
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::If(
        kc_eq(kc_v("stop_count"), kc_num("0u")),
        @TypeGpu.Stmt::Block([
          kc_ret(
            kc_call("vec4f", [
              kc_num("0.0"),
              kc_num("0.0"),
              kc_num("0.0"),
              kc_num("0.0"),
            ]),
          ),
        ]),
        None,
      ),
      kc_let(
        "clamped_t",
        kc_call("clamp", [kc_v("t"), kc_num("0.0"), kc_num("1.0")]),
      ),
      kc_let("first_color", kc_mem(kc_idx(stops, kc_num("0u")), "color")),
      kc_mut("rgb", kc_mem(kc_v("first_color"), "xyz")),
      kc_mut("alpha", kc_mem(kc_v("first_color"), "w")),
      @TypeGpu.Stmt::For(
        kc_mut("i", kc_num("1u")),
        kc_lt(i, kc_v("stop_count")),
        kc_set(i, "+=", kc_num("1u")),
        @TypeGpu.Stmt::Block([
          kc_let("prev_stop", kc_idx(stops, kc_sub(i, kc_num("1u")))),
          kc_let("curr_stop", kc_idx(stops, i)),
          kc_let("pos_a", kc_mem(kc_v("prev_stop"), "position")),
          kc_let("pos_b", kc_mem(kc_v("curr_stop"), "position")),
          kc_let("curr_color", kc_mem(kc_v("curr_stop"), "color")),
          kc_let(
            "seg",
            kc_call("clamp", [
              kc_div(
                kc_sub(kc_v("clamped_t"), kc_v("pos_a")),
                kc_call("max", [
                  kc_sub(kc_v("pos_b"), kc_v("pos_a")),
                  kc_num("1.0e-6"),
                ]),
              ),
              kc_num("0.0"),
              kc_num("1.0"),
            ]),
          ),
          kc_let(
            "weight_a",
            kc_mul(kc_v("alpha"), kc_sub(kc_num("1.0"), kc_v("seg"))),
          ),
          kc_let(
            "weight_b",
            kc_mul(kc_mem(kc_v("curr_color"), "w"), kc_v("seg")),
          ),
          kc_let("total_weight", kc_add(kc_v("weight_a"), kc_v("weight_b"))),
          kc_let(
            "safe_weight",
            kc_call("max", [kc_v("total_weight"), kc_num("0.001")]),
          ),
          kc_set(
            kc_v("rgb"),
            "=",
            kc_div(
              kc_add(
                kc_mul(kc_v("rgb"), kc_v("weight_a")),
                kc_mul(kc_mem(kc_v("curr_color"), "xyz"), kc_v("weight_b")),
              ),
              kc_v("safe_weight"),
            ),
          ),
          kc_set(kc_v("alpha"), "=", kc_v("total_weight")),
        ]),
      ),
      kc_ret(kc_vec4f_rgb_a(kc_v("rgb"), kc_v("alpha"))),
    ]),
  )
}

///|
/// Adjust brightness and contrast around midpoint 0.5 (`adjust_brightness_contrast(color : vec4f, brightness : f32, contrast_raw : f32) -> vec4f`).
pub fn adjust_brightness_contrast_fn() -> @TypeGpu.GpuFn {
  let color = kc_v("color")
  let half = kc_vec3f(kc_num("0.5"), kc_num("0.5"), kc_num("0.5"))
  @TypeGpu.GpuFn::new(
    "adjust_brightness_contrast",
    params=[
      { name: "color", ty: @TypeGpu.WgslType::Vec4f, },
      { name: "brightness", ty: @TypeGpu.WgslType::F32, },
      { name: "contrast_raw", ty: @TypeGpu.WgslType::F32, },
    ],
    ret=Some(@TypeGpu.WgslType::Vec4f),
    body=@TypeGpu.Stmt::Block([
      kc_let("contrast", kc_add(kc_v("contrast_raw"), kc_num("1.0"))),
      kc_let(
        "contrasted",
        kc_add(
          kc_mul(kc_sub(kc_mem(color, "xyz"), half), kc_v("contrast")),
          half,
        ),
      ),
      kc_let(
        "result",
        kc_add(kc_v("contrasted"), kc_vec3f_splat(kc_v("brightness"))),
      ),
      kc_ret(kc_vec4f_rgb_a(kc_v("result"), kc_mem(color, "w"))),
    ]),
  )
}

///|
/// Pure scalar gain exposure adjustment (`adjust_exposure(color : vec4f, gain : f32) -> vec4f`).
pub fn adjust_exposure_fn() -> @TypeGpu.GpuFn {
  let color = kc_v("color")
  @TypeGpu.GpuFn::new(
    "adjust_exposure",
    params=[
      { name: "color", ty: @TypeGpu.WgslType::Vec4f, },
      { name: "gain", ty: @TypeGpu.WgslType::F32, },
    ],
    ret=Some(@TypeGpu.WgslType::Vec4f),
    body=@TypeGpu.Stmt::Block([
      kc_let("rgb", kc_mul(kc_mem(color, "xyz"), kc_v("gain"))),
      kc_ret(kc_vec4f_rgb_a(kc_v("rgb"), kc_mem(color, "w"))),
    ]),
  )
}

///|
/// Rec.601 luminance-mapped two-color duotone tint (`duotone(color : vec4f, dark_color : vec4f, light_color : vec4f, blend : f32) -> vec4f`).
pub fn duotone_fn() -> @TypeGpu.GpuFn {
  let color = kc_v("color")
  let dark = kc_v("dark_color")
  let light = kc_v("light_color")
  let weights = kc_vec3f(kc_num("0.299"), kc_num("0.587"), kc_num("0.114"))
  @TypeGpu.GpuFn::new(
    "duotone",
    params=[
      { name: "color", ty: @TypeGpu.WgslType::Vec4f, },
      { name: "dark_color", ty: @TypeGpu.WgslType::Vec4f, },
      { name: "light_color", ty: @TypeGpu.WgslType::Vec4f, },
      { name: "blend", ty: @TypeGpu.WgslType::F32, },
    ],
    ret=Some(@TypeGpu.WgslType::Vec4f),
    body=@TypeGpu.Stmt::Block([
      kc_let("lum", kc_call("dot", [kc_mem(color, "xyz"), weights])),
      kc_let(
        "t",
        kc_call("smoothstep", [
          kc_sub(kc_v("blend"), kc_num("0.5")),
          kc_add(kc_v("blend"), kc_num("0.5")),
          kc_v("lum"),
        ]),
      ),
      kc_let(
        "weight_a",
        kc_mul(kc_mem(dark, "w"), kc_sub(kc_num("1.0"), kc_v("t"))),
      ),
      kc_let("weight_b", kc_mul(kc_mem(light, "w"), kc_v("t"))),
      kc_let("total_weight", kc_add(kc_v("weight_a"), kc_v("weight_b"))),
      kc_let(
        "safe_weight",
        kc_call("max", [kc_v("total_weight"), kc_num("0.001")]),
      ),
      kc_let(
        "mixed",
        kc_div(
          kc_add(
            kc_mul(kc_mem(dark, "xyz"), kc_v("weight_a")),
            kc_mul(kc_mem(light, "xyz"), kc_v("weight_b")),
          ),
          kc_v("safe_weight"),
        ),
      ),
      kc_ret(kc_vec4f_rgb_a(kc_v("mixed"), kc_mem(color, "w"))),
    ]),
  )
}

///|
/// ITU-R BT.709 luminance grayscale preserving alpha (`grayscale(color : vec4f) -> vec4f`).
pub fn grayscale_fn() -> @TypeGpu.GpuFn {
  let color = kc_v("color")
  let weights = kc_vec3f(kc_num("0.2126"), kc_num("0.7152"), kc_num("0.0722"))
  @TypeGpu.GpuFn::new(
    "grayscale",
    params=[{ name: "color", ty: @TypeGpu.WgslType::Vec4f, }],
    ret=Some(@TypeGpu.WgslType::Vec4f),
    body=@TypeGpu.Stmt::Block([
      kc_let("lum", kc_call("dot", [kc_mem(color, "xyz"), weights])),
      kc_ret(kc_vec4f_rgb_a(kc_vec3f_splat(kc_v("lum")), kc_mem(color, "w"))),
    ]),
  )
}
