///|
/// Official TypeGPU color-space, hex, tonemapping, and Oklab gamut-mapping
/// package (`opraying/typegpu/Color`), mirroring upstream `@typegpu/color`.

///|
fn v(name : String) -> @TypeGpu.Expr {
  @TypeGpu.Expr::Var(name)
}

///|
fn num(lit : String) -> @TypeGpu.Expr {
  @TypeGpu.Expr::Num(lit)
}

///|
fn add(a : @TypeGpu.Expr, b : @TypeGpu.Expr) -> @TypeGpu.Expr {
  @TypeGpu.Expr::Bin(@TypeGpu.BinOp::Add, a, b)
}

///|
fn sub(a : @TypeGpu.Expr, b : @TypeGpu.Expr) -> @TypeGpu.Expr {
  @TypeGpu.Expr::Bin(@TypeGpu.BinOp::Sub, a, b)
}

///|
fn mul(a : @TypeGpu.Expr, b : @TypeGpu.Expr) -> @TypeGpu.Expr {
  @TypeGpu.Expr::Bin(@TypeGpu.BinOp::Mul, a, b)
}

///|
fn div(a : @TypeGpu.Expr, b : @TypeGpu.Expr) -> @TypeGpu.Expr {
  @TypeGpu.Expr::Bin(@TypeGpu.BinOp::Div, a, b)
}

///|
fn call(name : String, args : Array[@TypeGpu.Expr]) -> @TypeGpu.Expr {
  @TypeGpu.Expr::Call(name, args)
}

///|
fn mem(obj : @TypeGpu.Expr, prop : String) -> @TypeGpu.Expr {
  @TypeGpu.Expr::Member(obj, prop)
}

///|
fn let_(name : String, init : @TypeGpu.Expr) -> @TypeGpu.Stmt {
  @TypeGpu.Stmt::Let(name, false, init)
}

///|
fn mut_(name : String, init : @TypeGpu.Expr) -> @TypeGpu.Stmt {
  @TypeGpu.Stmt::Let(name, true, init)
}

///|
fn ret(e : @TypeGpu.Expr) -> @TypeGpu.Stmt {
  @TypeGpu.Stmt::Return(Some(e))
}

///|
fn lc_struct_ty() -> @TypeGpu.WgslType {
  @TypeGpu.WgslType::Struct("OkLabLC", [
    ("L", @TypeGpu.WgslType::F32),
    ("C", @TypeGpu.WgslType::F32),
  ])
}

///|
fn hex_nibble(c : Char) -> Int32? {
  match c {
    '0'..<='9' => Some(c.to_int() - '0'.to_int())
    'a'..<='f' => Some(c.to_int() - 'a'.to_int() + 10)
    'A'..<='F' => Some(c.to_int() - 'A'.to_int() + 10)
    _ => None
  }
}

///|
fn hex_byte(cs : Array[Char], i : Int32) -> Double? {
  match (hex_nibble(cs[i]), hex_nibble(cs[i + 1])) {
    (Some(hi), Some(lo)) => Some((hi * 16 + lo).to_double() / 255.0)
    _ => None
  }
}

///|
/// Parse `#RGB`, `#RGBA` (alpha dropped), `#RRGGBB`, or `#RRGGBBAA` (alpha
/// dropped) hex color string on the host into normalized linear/sRGB `[0, 1]`
/// `(r, g, b)` components; returns `None` on malformed input.
pub fn parse_hex_rgb(hex : String) -> (Double, Double, Double)? {
  let trimmed = hex.trim()
  let body = if trimmed.has_prefix("#") {
    trimmed.clamped_view(start=1).to_owned()
  } else {
    trimmed.to_owned()
  }
  let cs : Array[Char] = body.iter().collect()
  match cs.length() {
    3 | 4 =>
      match (hex_nibble(cs[0]), hex_nibble(cs[1]), hex_nibble(cs[2])) {
        (Some(r), Some(g), Some(b)) =>
          Some(
            (
              (r * 17).to_double() / 255.0,
              (g * 17).to_double() / 255.0,
              (b * 17).to_double() / 255.0,
            ),
          )
        _ => None
      }
    6 | 8 =>
      match (hex_byte(cs, 0), hex_byte(cs, 2), hex_byte(cs, 4)) {
        (Some(r), Some(g), Some(b)) => Some((r, g, b))
        _ => None
      }
    _ => None
  }
}

///|
/// Parse `#RGB`, `#RGBA`, `#RRGGBB`, or `#RRGGBBAA` hex color string on the
/// host into normalized `(r, g, b, a)` components (`#RGB`/`#RRGGBB` default to
/// opaque alpha `1.0`); returns `None` on malformed input.
pub fn parse_hex_rgba(hex : String) -> (Double, Double, Double, Double)? {
  let trimmed = hex.trim()
  let body = if trimmed.has_prefix("#") {
    trimmed.clamped_view(start=1).to_owned()
  } else {
    trimmed.to_owned()
  }
  let cs : Array[Char] = body.iter().collect()
  match cs.length() {
    3 =>
      match (hex_nibble(cs[0]), hex_nibble(cs[1]), hex_nibble(cs[2])) {
        (Some(r), Some(g), Some(b)) =>
          Some(
            (
              (r * 17).to_double() / 255.0,
              (g * 17).to_double() / 255.0,
              (b * 17).to_double() / 255.0,
              1.0,
            ),
          )
        _ => None
      }
    4 =>
      match
        (
          hex_nibble(cs[0]),
          hex_nibble(cs[1]),
          hex_nibble(cs[2]),
          hex_nibble(cs[3]),
        ) {
        (Some(r), Some(g), Some(b), Some(a)) =>
          Some(
            (
              (r * 17).to_double() / 255.0,
              (g * 17).to_double() / 255.0,
              (b * 17).to_double() / 255.0,
              (a * 17).to_double() / 255.0,
            ),
          )
        _ => None
      }
    6 =>
      match (hex_byte(cs, 0), hex_byte(cs, 2), hex_byte(cs, 4)) {
        (Some(r), Some(g), Some(b)) => Some((r, g, b, 1.0))
        _ => None
      }
    8 =>
      match
        (hex_byte(cs, 0), hex_byte(cs, 2), hex_byte(cs, 4), hex_byte(cs, 6)) {
        (Some(r), Some(g), Some(b), Some(a)) => Some((r, g, b, a))
        _ => None
      }
    _ => None
  }
}

///|
/// Sign-preserving cube root `cbrt(x : f32) -> f32`.
pub fn cbrt_fn() -> @TypeGpu.GpuFn {
  @TypeGpu.GpuFn::new(
    "cbrt",
    params=[{ name: "x", ty: @TypeGpu.WgslType::F32, }],
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      ret(
        mul(
          call("sign", [v("x")]),
          call("pow", [call("abs", [v("x")]), div(num("1.0"), num("3.0"))]),
        ),
      ),
    ]),
  )
}

///|
/// Linear RGB to sRGB transfer curve (`linear_to_srgb(linear : vec3f) -> vec3f`).
pub fn linear_to_srgb_fn() -> @TypeGpu.GpuFn {
  let comp = fn(ch : String) -> @TypeGpu.Expr {
    let c = mem(v("linear"), ch)
    call("select", [
      mul(num("12.92"), c),
      sub(
        mul(num("1.055"), call("pow", [c, div(num("1.0"), num("2.4"))])),
        num("0.055"),
      ),
      @TypeGpu.Expr::Bin(@TypeGpu.BinOp::Gt, c, num("0.0031308")),
    ])
  }
  @TypeGpu.GpuFn::new(
    "linear_to_srgb",
    params=[{ name: "linear", ty: @TypeGpu.WgslType::Vec3f, }],
    ret=Some(@TypeGpu.WgslType::Vec3f),
    body=@TypeGpu.Stmt::Block([
      ret(call("vec3f", [comp("x"), comp("y"), comp("z")])),
    ]),
  )
}

///|
/// sRGB to linear RGB transfer curve (`srgb_to_linear(rgb : vec3f) -> vec3f`).
pub fn srgb_to_linear_fn() -> @TypeGpu.GpuFn {
  let comp = fn(ch : String) -> @TypeGpu.Expr {
    let c = mem(v("rgb"), ch)
    call("select", [
      div(c, num("12.92")),
      call("pow", [div(add(c, num("0.055")), num("1.055")), num("2.4")]),
      @TypeGpu.Expr::Bin(@TypeGpu.BinOp::Gt, c, num("0.04045")),
    ])
  }
  @TypeGpu.GpuFn::new(
    "srgb_to_linear",
    params=[{ name: "rgb", ty: @TypeGpu.WgslType::Vec3f, }],
    ret=Some(@TypeGpu.WgslType::Vec3f),
    body=@TypeGpu.Stmt::Block([
      ret(call("vec3f", [comp("x"), comp("y"), comp("z")])),
    ]),
  )
}

///|
/// Linear RGB to Oklab conversion (`linear_rgb_to_oklab(rgb : vec3f) -> vec3f`).
pub fn linear_rgb_to_oklab_fn() -> @TypeGpu.GpuFn {
  let rx = mem(v("rgb"), "x")
  let ry = mem(v("rgb"), "y")
  let rz = mem(v("rgb"), "z")
  let lin = fn(a : String, b : String, c : String) -> @TypeGpu.Expr {
    add(add(mul(num(a), rx), mul(num(b), ry)), mul(num(c), rz))
  }
  @TypeGpu.GpuFn::new(
    "linear_rgb_to_oklab",
    params=[{ name: "rgb", ty: @TypeGpu.WgslType::Vec3f, }],
    ret=Some(@TypeGpu.WgslType::Vec3f),
    deps=[cbrt_fn()],
    body=@TypeGpu.Stmt::Block([
      let_("l", lin("0.4122214708", "0.5363325363", "0.0514459929")),
      let_("m", lin("0.2119034982", "0.6806995451", "0.1073969566")),
      let_("s", lin("0.0883024619", "0.2817188376", "0.6299787005")),
      let_("l_", call("cbrt", [v("l")])),
      let_("m_", call("cbrt", [v("m")])),
      let_("s_", call("cbrt", [v("s")])),
      ret(
        call("vec3f", [
          sub(
            add(
              mul(num("0.2104542553"), v("l_")),
              mul(num("0.793617785"), v("m_")),
            ),
            mul(num("0.0040720468"), v("s_")),
          ),
          add(
            sub(
              mul(num("1.9779984951"), v("l_")),
              mul(num("2.428592205"), v("m_")),
            ),
            mul(num("0.4505937099"), v("s_")),
          ),
          sub(
            add(
              mul(num("0.0259040371"), v("l_")),
              mul(num("0.7827717662"), v("m_")),
            ),
            mul(num("0.808675766"), v("s_")),
          ),
        ]),
      ),
    ]),
  )
}

///|
/// sRGB to Oklab conversion (`rgb_to_oklab(rgb : vec3f) -> vec3f`).
pub fn rgb_to_oklab_fn() -> @TypeGpu.GpuFn {
  @TypeGpu.GpuFn::new(
    "rgb_to_oklab",
    params=[{ name: "rgb", ty: @TypeGpu.WgslType::Vec3f, }],
    ret=Some(@TypeGpu.WgslType::Vec3f),
    deps=[srgb_to_linear_fn(), linear_rgb_to_oklab_fn()],
    body=@TypeGpu.Stmt::Block([
      ret(call("linear_rgb_to_oklab", [call("srgb_to_linear", [v("rgb")])])),
    ]),
  )
}

///|
/// Oklab to linear RGB conversion (`oklab_to_linear_rgb(lab : vec3f) -> vec3f`).
pub fn oklab_to_linear_rgb_fn() -> @TypeGpu.GpuFn {
  let lx = mem(v("lab"), "x")
  let ly = mem(v("lab"), "y")
  let lz = mem(v("lab"), "z")
  @TypeGpu.GpuFn::new(
    "oklab_to_linear_rgb",
    params=[{ name: "lab", ty: @TypeGpu.WgslType::Vec3f, }],
    ret=Some(@TypeGpu.WgslType::Vec3f),
    body=@TypeGpu.Stmt::Block([
      let_(
        "l_",
        add(add(lx, mul(num("0.3963377774"), ly)), mul(num("0.2158037573"), lz)),
      ),
      let_(
        "m_",
        sub(sub(lx, mul(num("0.1055613458"), ly)), mul(num("0.0638541728"), lz)),
      ),
      let_(
        "s_",
        sub(sub(lx, mul(num("0.0894841775"), ly)), mul(num("1.291485548"), lz)),
      ),
      let_("l", mul(mul(v("l_"), v("l_")), v("l_"))),
      let_("m", mul(mul(v("m_"), v("m_")), v("m_"))),
      let_("s", mul(mul(v("s_"), v("s_")), v("s_"))),
      ret(
        call("vec3f", [
          add(
            sub(
              mul(num("4.0767416621"), v("l")),
              mul(num("3.3077115913"), v("m")),
            ),
            mul(num("0.2309699292"), v("s")),
          ),
          sub(
            add(
              mul(num("-1.2684380046"), v("l")),
              mul(num("2.6097574011"), v("m")),
            ),
            mul(num("0.3413193965"), v("s")),
          ),
          add(
            sub(
              mul(num("-0.0041960863"), v("l")),
              mul(num("0.7034186147"), v("m")),
            ),
            mul(num("1.707614701"), v("s")),
          ),
        ]),
      ),
    ]),
  )
}

///|
/// Oklab to sRGB conversion (`oklab_to_rgb(lab : vec3f) -> vec3f`).
pub fn oklab_to_rgb_fn() -> @TypeGpu.GpuFn {
  @TypeGpu.GpuFn::new(
    "oklab_to_rgb",
    params=[{ name: "lab", ty: @TypeGpu.WgslType::Vec3f, }],
    ret=Some(@TypeGpu.WgslType::Vec3f),
    externals={ "oklab_clip": @TypeGpu.External::FnRef("oklab_gamut_clip") },
    deps=[oklab_gamut_clip_fn(), oklab_to_linear_rgb_fn(), linear_to_srgb_fn()],
    body=@TypeGpu.Stmt::Block([
      ret(
        call("linear_to_srgb", [
          call("oklab_to_linear_rgb", [call("oklab_clip", [v("lab")])]),
        ]),
      ),
    ]),
  )
}

///|
/// ITU-R BT.601 RGB to YCbCr conversion (`rgb_to_ycbcr(rgb : vec3f) -> vec3f`).
pub fn rgb_to_ycbcr_fn() -> @TypeGpu.GpuFn {
  @TypeGpu.GpuFn::new(
    "rgb_to_ycbcr",
    params=[{ name: "rgb", ty: @TypeGpu.WgslType::Vec3f, }],
    ret=Some(@TypeGpu.WgslType::Vec3f),
    body=@TypeGpu.Stmt::Block([
      let_(
        "m",
        call("mat3x3f", [
          call("vec3f", [num("0.299"), num("0.587"), num("0.114")]),
          call("vec3f", [num("-0.168736"), num("-0.331264"), num("0.5")]),
          call("vec3f", [num("0.5"), num("-0.418688"), num("-0.081312")]),
        ]),
      ),
      ret(mul(v("rgb"), v("m"))),
    ]),
  )
}

///|
/// HSV to RGB conversion (`hsv_to_rgb(hsv : vec3f) -> vec3f`).
pub fn hsv_to_rgb_fn() -> @TypeGpu.GpuFn {
  let assign = (n : String, e : @TypeGpu.Expr) => {
    @TypeGpu.Stmt::Assign(v(n), "=", e)
  }
  @TypeGpu.GpuFn::new(
    "hsv_to_rgb",
    params=[{ name: "hsv", ty: @TypeGpu.WgslType::Vec3f, }],
    ret=Some(@TypeGpu.WgslType::Vec3f),
    body=@TypeGpu.Stmt::Block([
      let_("h", mem(v("hsv"), "x")),
      let_("s", mem(v("hsv"), "y")),
      let_("v", mem(v("hsv"), "z")),
      let_("i", call("floor", [mul(v("h"), num("6.0"))])),
      let_("f", sub(mul(v("h"), num("6.0")), v("i"))),
      let_("p", mul(v("v"), sub(num("1.0"), v("s")))),
      let_("q", mul(v("v"), sub(num("1.0"), mul(v("f"), v("s"))))),
      let_(
        "t",
        mul(v("v"), sub(num("1.0"), mul(sub(num("1.0"), v("f")), v("s")))),
      ),
      mut_("r", num("0.0")),
      mut_("g", num("0.0")),
      mut_("b", num("0.0")),
      @TypeGpu.Stmt::Switch(
        @TypeGpu.Expr::Bin(@TypeGpu.BinOp::Mod, call("i32", [v("i")]), num("6")),
        [
          (
            Some(num("0")),
            @TypeGpu.Stmt::Block([
              assign("r", v("v")),
              assign("g", v("t")),
              assign("b", v("p")),
            ]),
          ),
          (
            Some(num("1")),
            @TypeGpu.Stmt::Block([
              assign("r", v("q")),
              assign("g", v("v")),
              assign("b", v("p")),
            ]),
          ),
          (
            Some(num("2")),
            @TypeGpu.Stmt::Block([
              assign("r", v("p")),
              assign("g", v("v")),
              assign("b", v("t")),
            ]),
          ),
          (
            Some(num("3")),
            @TypeGpu.Stmt::Block([
              assign("r", v("p")),
              assign("g", v("q")),
              assign("b", v("v")),
            ]),
          ),
          (
            Some(num("4")),
            @TypeGpu.Stmt::Block([
              assign("r", v("t")),
              assign("g", v("p")),
              assign("b", v("v")),
            ]),
          ),
          (
            None,
            @TypeGpu.Stmt::Block([
              assign("r", v("v")),
              assign("g", v("p")),
              assign("b", v("q")),
            ]),
          ),
        ],
      ),
      ret(call("vec3f", [v("r"), v("g"), v("b")])),
    ]),
  )
}

///|
/// RGB to HSV conversion (`rgb_to_hsv(rgb : vec3f) -> vec3f`).
pub fn rgb_to_hsv_fn() -> @TypeGpu.GpuFn {
  let r = v("r")
  let g = v("g")
  let b = v("b")
  let six_delta = mul(num("6.0"), v("delta"))
  @TypeGpu.GpuFn::new(
    "rgb_to_hsv",
    params=[{ name: "rgb", ty: @TypeGpu.WgslType::Vec3f, }],
    ret=Some(@TypeGpu.WgslType::Vec3f),
    body=@TypeGpu.Stmt::Block([
      let_("r", mem(v("rgb"), "x")),
      let_("g", mem(v("rgb"), "y")),
      let_("b", mem(v("rgb"), "z")),
      let_("max_c", call("max", [r, call("max", [g, b])])),
      let_("min_c", call("min", [r, call("min", [g, b])])),
      let_("delta", sub(v("max_c"), v("min_c"))),
      mut_("s", num("0.0")),
      @TypeGpu.Stmt::If(
        @TypeGpu.Expr::Bin(@TypeGpu.BinOp::NotEq, v("max_c"), num("0.0")),
        @TypeGpu.Stmt::Block([
          @TypeGpu.Stmt::Assign(v("s"), "=", div(v("delta"), v("max_c"))),
        ]),
        None,
      ),
      mut_("h", num("0.0")),
      @TypeGpu.Stmt::If(
        @TypeGpu.Expr::Bin(@TypeGpu.BinOp::NotEq, v("max_c"), v("min_c")),
        @TypeGpu.Stmt::Block([
          @TypeGpu.Stmt::If(
            @TypeGpu.Expr::Bin(@TypeGpu.BinOp::Eq, v("max_c"), r),
            @TypeGpu.Stmt::Block([
              mut_("cond", num("0.0")),
              @TypeGpu.Stmt::If(
                @TypeGpu.Expr::Bin(@TypeGpu.BinOp::Lt, g, b),
                @TypeGpu.Stmt::Block([
                  @TypeGpu.Stmt::Assign(v("cond"), "=", num("6.0")),
                ]),
                None,
              ),
              @TypeGpu.Stmt::Assign(
                v("h"),
                "=",
                div(add(sub(g, b), mul(v("delta"), v("cond"))), six_delta),
              ),
            ]),
            Some(
              @TypeGpu.Stmt::If(
                @TypeGpu.Expr::Bin(@TypeGpu.BinOp::Eq, v("max_c"), g),
                @TypeGpu.Stmt::Block([
                  @TypeGpu.Stmt::Assign(
                    v("h"),
                    "=",
                    div(add(sub(b, r), mul(v("delta"), num("2.0"))), six_delta),
                  ),
                ]),
                Some(
                  @TypeGpu.Stmt::Block([
                    @TypeGpu.Stmt::Assign(
                      v("h"),
                      "=",
                      div(
                        add(sub(r, g), mul(v("delta"), num("4.0"))),
                        six_delta,
                      ),
                    ),
                  ]),
                ),
              ),
            ),
          ),
        ]),
        None,
      ),
      ret(call("vec3f", [v("h"), v("s"), v("max_c")])),
    ]),
  )
}

///|
/// ACES Filmic tonemapping operator (`aces(rgb : vec3f) -> vec3f`).
pub fn aces_fn() -> @TypeGpu.GpuFn {
  let rgb = v("rgb")
  let numer = mul(rgb, add(mul(num("2.51"), rgb), call("vec3f", [num("0.03")])))
  let denom = add(
    mul(rgb, add(mul(num("2.43"), rgb), call("vec3f", [num("0.59")]))),
    call("vec3f", [num("0.14")]),
  )
  @TypeGpu.GpuFn::new(
    "aces",
    params=[{ name: "rgb", ty: @TypeGpu.WgslType::Vec3f, }],
    ret=Some(@TypeGpu.WgslType::Vec3f),
    body=@TypeGpu.Stmt::Block([ret(call("saturate", [div(numer, denom)]))]),
  )
}

///|
/// Uncharted 2 / Hable partial curve (`hable_curve(x : vec3f) -> vec3f`).
pub fn hable_curve_fn() -> @TypeGpu.GpuFn {
  let x = v("x")
  let a = num("0.15")
  let b = num("0.5")
  let c = num("0.1")
  let d = num("0.2")
  let e = num("0.02")
  let f = num("0.3")
  let cb = call("vec3f", [mul(c, b)])
  let de = call("vec3f", [mul(d, e)])
  let df = call("vec3f", [mul(d, f)])
  let bv = call("vec3f", [b])
  let num_e = add(mul(x, add(mul(a, x), cb)), de)
  let den_e = add(mul(x, add(mul(a, x), bv)), df)
  let ef = call("vec3f", [div(e, f)])
  @TypeGpu.GpuFn::new(
    "hable_curve",
    params=[{ name: "x", ty: @TypeGpu.WgslType::Vec3f, }],
    ret=Some(@TypeGpu.WgslType::Vec3f),
    body=@TypeGpu.Stmt::Block([ret(sub(div(num_e, den_e), ef))]),
  )
}

///|
/// Uncharted 2 / Hable white-normalized tonemapping (`hable(rgb : vec3f) -> vec3f`).
pub fn hable_fn() -> @TypeGpu.GpuFn {
  @TypeGpu.GpuFn::new(
    "hable",
    params=[{ name: "rgb", ty: @TypeGpu.WgslType::Vec3f, }],
    ret=Some(@TypeGpu.WgslType::Vec3f),
    deps=[hable_curve_fn()],
    body=@TypeGpu.Stmt::Block([
      let_("white_pt", call("vec3f", [num("11.2")])),
      ret(
        call("saturate", [
          div(
            call("hable_curve", [v("rgb")]),
            call("hable_curve", [v("white_pt")]),
          ),
        ]),
      ),
    ]),
  )
}

///|
/// Simple Reinhard tonemapping operator (`reinhard(rgb : vec3f) -> vec3f`).
pub fn reinhard_fn() -> @TypeGpu.GpuFn {
  @TypeGpu.GpuFn::new(
    "reinhard",
    params=[{ name: "rgb", ty: @TypeGpu.WgslType::Vec3f, }],
    ret=Some(@TypeGpu.WgslType::Vec3f),
    body=@TypeGpu.Stmt::Block([
      ret(
        call("saturate", [
          div(v("rgb"), add(call("vec3f", [num("1.0")]), v("rgb"))),
        ]),
      ),
    ]),
  )
}

///|
/// Khronos PBR Neutral tonemapping operator (`neutral(rgb : vec3f) -> vec3f`).
pub fn neutral_fn() -> @TypeGpu.GpuFn {
  let color = v("color")
  let peak = v("peak")
  let start_comp = num("0.76")
  let dd = num("0.24")
  let desat = num("0.15")
  @TypeGpu.GpuFn::new(
    "neutral",
    params=[{ name: "rgb", ty: @TypeGpu.WgslType::Vec3f, }],
    ret=Some(@TypeGpu.WgslType::Vec3f),
    body=@TypeGpu.Stmt::Block([
      let_(
        "x",
        call("min", [
          mem(v("rgb"), "x"),
          call("min", [mem(v("rgb"), "y"), mem(v("rgb"), "z")]),
        ]),
      ),
      let_(
        "offset",
        @TypeGpu.Expr::Ternary(
          @TypeGpu.Expr::Bin(@TypeGpu.BinOp::Lt, v("x"), num("0.08")),
          sub(v("x"), mul(mul(num("6.25"), v("x")), v("x"))),
          num("0.04"),
        ),
      ),
      mut_("color", sub(v("rgb"), call("vec3f", [v("offset")]))),
      let_(
        "peak",
        call("max", [
          mem(color, "x"),
          call("max", [mem(color, "y"), mem(color, "z")]),
        ]),
      ),
      @TypeGpu.Stmt::If(
        @TypeGpu.Expr::Bin(@TypeGpu.BinOp::Lt, peak, start_comp),
        @TypeGpu.Stmt::Block([ret(call("saturate", [color]))]),
        None,
      ),
      let_(
        "new_peak",
        sub(num("1.0"), div(mul(dd, dd), add(sub(peak, start_comp), dd))),
      ),
      @TypeGpu.Stmt::Assign(color, "*=", div(v("new_peak"), peak)),
      let_(
        "g",
        sub(
          num("1.0"),
          div(num("1.0"), add(mul(desat, sub(peak, v("new_peak"))), num("1.0"))),
        ),
      ),
      ret(
        call("saturate", [
          call("mix", [color, call("vec3f", [v("new_peak")]), v("g")]),
        ]),
      ),
    ]),
  )
}

///|
/// Maximum sRGB saturation `S = C / L` for normalized Oklab hue `(a, b)`.
pub fn compute_max_saturation_fn() -> @TypeGpu.GpuFn {
  let a = v("a")
  let b = v("b")
  let set = (k : String, n : String) => @TypeGpu.Stmt::Assign(v(k), "=", num(n))
  @TypeGpu.GpuFn::new(
    "compute_max_saturation",
    params=[
      { name: "a", ty: @TypeGpu.WgslType::F32, },
      { name: "b", ty: @TypeGpu.WgslType::F32, },
    ],
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      mut_("k0", num("0.0")),
      mut_("k1", num("0.0")),
      mut_("k2", num("0.0")),
      mut_("k3", num("0.0")),
      mut_("k4", num("0.0")),
      mut_("wl", num("0.0")),
      mut_("wm", num("0.0")),
      mut_("ws", num("0.0")),
      @TypeGpu.Stmt::If(
        @TypeGpu.Expr::Bin(
          @TypeGpu.BinOp::Gt,
          sub(mul(num("-1.88170328"), a), mul(num("0.80936493"), b)),
          num("1.0"),
        ),
        @TypeGpu.Stmt::Block([
          set("k0", "1.19086277"),
          set("k1", "1.76576728"),
          set("k2", "0.59662641"),
          set("k3", "0.75515197"),
          set("k4", "0.56771245"),
          set("wl", "4.0767416621"),
          set("wm", "-3.3077115913"),
          set("ws", "0.2309699292"),
        ]),
        Some(
          @TypeGpu.Stmt::If(
            @TypeGpu.Expr::Bin(
              @TypeGpu.BinOp::Gt,
              sub(mul(num("1.81444104"), a), mul(num("1.19445276"), b)),
              num("1.0"),
            ),
            @TypeGpu.Stmt::Block([
              set("k0", "0.73956515"),
              set("k1", "-0.45954404"),
              set("k2", "0.08285427"),
              set("k3", "0.1254107"),
              set("k4", "0.14503204"),
              set("wl", "-1.2684380046"),
              set("wm", "2.6097574011"),
              set("ws", "-0.3413193965"),
            ]),
            Some(
              @TypeGpu.Stmt::Block([
                set("k0", "1.35733652"),
                set("k1", "-0.00915799"),
                set("k2", "-1.1513021"),
                set("k3", "-0.50559606"),
                set("k4", "0.00692167"),
                set("wl", "-0.0041960863"),
                set("wm", "-0.7034186147"),
                set("ws", "1.707614701"),
              ]),
            ),
          ),
        ),
      ),
      let_("k_l", add(mul(num("0.3963377774"), a), mul(num("0.2158037573"), b))),
      let_(
        "k_m",
        sub(mul(num("-0.1055613458"), a), mul(num("0.0638541728"), b)),
      ),
      let_("k_s", sub(mul(num("-0.0894841775"), a), mul(num("1.291485548"), b))),
      mut_(
        "sat",
        add(
          add(add(v("k0"), mul(v("k1"), a)), mul(v("k2"), b)),
          add(mul(mul(v("k3"), a), a), mul(mul(v("k4"), a), b)),
        ),
      ),
      let_("l_", add(num("1.0"), mul(v("sat"), v("k_l")))),
      let_("m_", add(num("1.0"), mul(v("sat"), v("k_m")))),
      let_("s_", add(num("1.0"), mul(v("sat"), v("k_s")))),
      let_("l", mul(mul(v("l_"), v("l_")), v("l_"))),
      let_("m", mul(mul(v("m_"), v("m_")), v("m_"))),
      let_("s", mul(mul(v("s_"), v("s_")), v("s_"))),
      let_("l_ds", mul(mul(num("3.0"), v("k_l")), mul(v("l_"), v("l_")))),
      let_("m_ds", mul(mul(num("3.0"), v("k_m")), mul(v("m_"), v("m_")))),
      let_("s_ds", mul(mul(num("3.0"), v("k_s")), mul(v("s_"), v("s_")))),
      let_("l_ds2", mul(mul(mul(num("6.0"), v("k_l")), v("k_l")), v("l_"))),
      let_("m_ds2", mul(mul(mul(num("6.0"), v("k_m")), v("k_m")), v("m_"))),
      let_("s_ds2", mul(mul(mul(num("6.0"), v("k_s")), v("k_s")), v("s_"))),
      let_(
        "f",
        add(
          add(mul(v("wl"), v("l")), mul(v("wm"), v("m"))),
          mul(v("ws"), v("s")),
        ),
      ),
      let_(
        "f1",
        add(
          add(mul(v("wl"), v("l_ds")), mul(v("wm"), v("m_ds"))),
          mul(v("ws"), v("s_ds")),
        ),
      ),
      let_(
        "f2",
        add(
          add(mul(v("wl"), v("l_ds2")), mul(v("wm"), v("m_ds2"))),
          mul(v("ws"), v("s_ds2")),
        ),
      ),
      @TypeGpu.Stmt::Assign(
        v("sat"),
        "-=",
        div(
          mul(v("f"), v("f1")),
          sub(mul(v("f1"), v("f1")), mul(mul(num("0.5"), v("f")), v("f2"))),
        ),
      ),
      ret(v("sat")),
    ]),
  )
}

///|
/// Find `(L, C)` cusp of the sRGB gamut for normalized Oklab hue `(a, b)`.
pub fn find_cusp_fn() -> @TypeGpu.GpuFn {
  @TypeGpu.GpuFn::new(
    "find_cusp",
    params=[
      { name: "a", ty: @TypeGpu.WgslType::F32, },
      { name: "b", ty: @TypeGpu.WgslType::F32, },
    ],
    ret=Some(lc_struct_ty()),
    deps=[compute_max_saturation_fn(), oklab_to_linear_rgb_fn(), cbrt_fn()],
    body=@TypeGpu.Stmt::Block([
      let_("s_cusp", call("compute_max_saturation", [v("a"), v("b")])),
      let_(
        "rgb_at_max",
        call("oklab_to_linear_rgb", [
          call("vec3f", [
            num("1.0"),
            mul(v("s_cusp"), v("a")),
            mul(v("s_cusp"), v("b")),
          ]),
        ]),
      ),
      let_(
        "l_cusp",
        call("cbrt", [
          div(
            num("1.0"),
            call("max", [
              call("max", [mem(v("rgb_at_max"), "x"), mem(v("rgb_at_max"), "y")]),
              mem(v("rgb_at_max"), "z"),
            ]),
          ),
        ]),
      ),
      let_("c_cusp", mul(v("l_cusp"), v("s_cusp"))),
      ret(call("OkLabLC", [v("l_cusp"), v("c_cusp")])),
    ]),
  )
}

///|
/// Intersection parameter `t` along `(L0, 0) -> (L1, C1)` inside sRGB gamut.
pub fn find_gamut_intersection_fn() -> @TypeGpu.GpuFn {
  let a = v("a")
  let b = v("b")
  let l1 = v("l1")
  let c1 = v("c1")
  let l0 = v("l0")
  let cusp_l = mem(v("cusp"), "L")
  let cusp_c = mem(v("cusp"), "C")
  let flt_max = num("3.40282346e38")
  let halley_channel = (pfx : String, wl : String, wm : String, ws : String) => {
    let dt_var = pfx + "_dt"
    let r = sub(
      add(add(mul(num(wl), v("l")), mul(num(wm), v("m"))), mul(num(ws), v("s"))),
      num("1.0"),
    )
    let r1 = add(
      add(mul(num(wl), v("ldt")), mul(num(wm), v("mdt"))),
      mul(num(ws), v("sdt")),
    )
    let r2 = add(
      add(mul(num(wl), v("ldt2")), mul(num(wm), v("mdt2"))),
      mul(num(ws), v("sdt2")),
    )
    [
      let_(pfx + "_c", r),
      let_(pfx + "_1", r1),
      let_(pfx + "_2", r2),
      let_(
        "u_" + pfx,
        div(
          v(pfx + "_1"),
          sub(
            mul(v(pfx + "_1"), v(pfx + "_1")),
            mul(mul(num("0.5"), v(pfx + "_c")), v(pfx + "_2")),
          ),
        ),
      ),
      let_("raw_" + pfx, mul(num("-1.0"), mul(v(pfx + "_c"), v("u_" + pfx)))),
      let_(
        dt_var,
        call("select", [
          flt_max,
          v("raw_" + pfx),
          @TypeGpu.Expr::Bin(@TypeGpu.BinOp::GtEq, v("u_" + pfx), num("0.0")),
        ]),
      ),
    ]
  }
  let upper_stmts : Array[@TypeGpu.Stmt] = [
    @TypeGpu.Stmt::Assign(
      v("t"),
      "=",
      div(
        mul(cusp_c, sub(l0, num("1.0"))),
        add(mul(c1, sub(cusp_l, num("1.0"))), mul(cusp_c, sub(l0, l1))),
      ),
    ),
    let_("dl", sub(l1, l0)),
    let_("dc", c1),
    let_("k_l", add(mul(num("0.3963377774"), a), mul(num("0.2158037573"), b))),
    let_("k_m", sub(mul(num("-0.1055613458"), a), mul(num("0.0638541728"), b))),
    let_("k_s", sub(mul(num("-0.0894841775"), a), mul(num("1.291485548"), b))),
    let_("l_dt", add(v("dl"), mul(v("dc"), v("k_l")))),
    let_("m_dt", add(v("dl"), mul(v("dc"), v("k_m")))),
    let_("s_dt", add(v("dl"), mul(v("dc"), v("k_s")))),
    let_("L", add(mul(l0, sub(num("1.0"), v("t"))), mul(v("t"), l1))),
    let_("C", mul(v("t"), c1)),
    let_("l_", add(v("L"), mul(v("C"), v("k_l")))),
    let_("m_", add(v("L"), mul(v("C"), v("k_m")))),
    let_("s_", add(v("L"), mul(v("C"), v("k_s")))),
    let_("l", mul(mul(v("l_"), v("l_")), v("l_"))),
    let_("m", mul(mul(v("m_"), v("m_")), v("m_"))),
    let_("s", mul(mul(v("s_"), v("s_")), v("s_"))),
    let_("ldt", mul(mul(num("3.0"), v("l_dt")), mul(v("l_"), v("l_")))),
    let_("mdt", mul(mul(num("3.0"), v("m_dt")), mul(v("m_"), v("m_")))),
    let_("sdt", mul(mul(num("3.0"), v("s_dt")), mul(v("s_"), v("s_")))),
    let_("ldt2", mul(mul(mul(num("6.0"), v("l_dt")), v("l_dt")), v("l_"))),
    let_("mdt2", mul(mul(mul(num("6.0"), v("m_dt")), v("m_dt")), v("m_"))),
    let_("sdt2", mul(mul(mul(num("6.0"), v("s_dt")), v("s_dt")), v("s_"))),
  ]
  for st in halley_channel("r", "4.0767416621", "-3.3077115913", "0.2309699292") {
    upper_stmts.push(st)
  }
  for
    st in halley_channel("g", "-1.2684380046", "2.6097574011", "-0.3413193965") {
    upper_stmts.push(st)
  }
  for st in halley_channel("b", "-0.0041960863", "-0.7034186147", "1.707614701") {
    upper_stmts.push(st)
  }
  upper_stmts.push(
    @TypeGpu.Stmt::Assign(
      v("t"),
      "+=",
      call("min", [v("r_dt"), call("min", [v("g_dt"), v("b_dt")])]),
    ),
  )

  @TypeGpu.GpuFn::new(
    "find_gamut_intersection",
    params=[
      { name: "a", ty: @TypeGpu.WgslType::F32, },
      { name: "b", ty: @TypeGpu.WgslType::F32, },
      { name: "l1", ty: @TypeGpu.WgslType::F32, },
      { name: "c1", ty: @TypeGpu.WgslType::F32, },
      { name: "l0", ty: @TypeGpu.WgslType::F32, },
      { name: "cusp", ty: lc_struct_ty(), },
    ],
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      mut_("t", num("0.0")),
      @TypeGpu.Stmt::If(
        @TypeGpu.Expr::Bin(
          @TypeGpu.BinOp::LtEq,
          sub(mul(sub(l1, l0), cusp_c), mul(sub(cusp_l, l0), c1)),
          num("0.0"),
        ),
        @TypeGpu.Stmt::Block([
          @TypeGpu.Stmt::Assign(
            v("t"),
            "=",
            div(mul(cusp_c, l0), add(mul(c1, cusp_l), mul(cusp_c, sub(l0, l1)))),
          ),
        ]),
        Some(@TypeGpu.Stmt::Block(upper_stmts)),
      ),
      ret(v("t")),
    ]),
  )
}

///|
/// Oklab adaptive L=0.5 gamut clipping (`oklab_gamut_clip(lab : vec3f) -> vec3f`)
/// projecting out-of-gamut colors toward mid-lightness while preserving hue.
pub fn oklab_gamut_clip_fn(alpha~ : Double = 0.2) -> @TypeGpu.GpuFn {
  let lab = v("lab")
  @TypeGpu.GpuFn::new(
    "oklab_gamut_clip",
    params=[{ name: "lab", ty: @TypeGpu.WgslType::Vec3f, }],
    ret=Some(@TypeGpu.WgslType::Vec3f),
    deps=[find_cusp_fn(), find_gamut_intersection_fn()],
    body=@TypeGpu.Stmt::Block([
      let_("L", mem(lab, "x")),
      let_("C", call("max", [num("0.00001"), call("length", [mem(lab, "yz")])])),
      let_("a_", div(mem(lab, "y"), v("C"))),
      let_("b_", div(mem(lab, "z"), v("C"))),
      let_("ld", sub(v("L"), num("0.5"))),
      let_(
        "e1",
        add(
          add(num("0.5"), call("abs", [v("ld")])),
          mul(num(alpha.to_string()), v("C")),
        ),
      ),
      let_(
        "L0",
        mul(
          num("0.5"),
          add(
            num("1.0"),
            mul(
              call("sign", [v("ld")]),
              sub(
                v("e1"),
                call("sqrt", [
                  call("max", [
                    num("0.0"),
                    sub(
                      mul(v("e1"), v("e1")),
                      mul(num("2.0"), call("abs", [v("ld")])),
                    ),
                  ]),
                ]),
              ),
            ),
          ),
        ),
      ),
      let_("cusp", call("find_cusp", [v("a_"), v("b_")])),
      let_(
        "t",
        call("clamp", [
          call("find_gamut_intersection", [
            v("a_"),
            v("b_"),
            v("L"),
            v("C"),
            v("L0"),
            v("cusp"),
          ]),
          num("0.0"),
          num("1.0"),
        ]),
      ),
      let_("L_clipped", call("mix", [v("L0"), v("L"), v("t")])),
      let_("C_clipped", mul(v("t"), v("C"))),
      ret(
        call("vec3f", [
          v("L_clipped"),
          mul(v("C_clipped"), v("a_")),
          mul(v("C_clipped"), v("b_")),
        ]),
      ),
    ]),
  )
}

///|
/// Return all `@Color` GPU helper functions in dependency order for module lowering.
pub fn all_fns() -> Array[@TypeGpu.GpuFn] {
  [
    cbrt_fn(),
    linear_to_srgb_fn(),
    srgb_to_linear_fn(),
    linear_rgb_to_oklab_fn(),
    rgb_to_oklab_fn(),
    oklab_to_linear_rgb_fn(),
    oklab_to_rgb_fn(),
    rgb_to_ycbcr_fn(),
    hsv_to_rgb_fn(),
    rgb_to_hsv_fn(),
    aces_fn(),
    hable_curve_fn(),
    hable_fn(),
    reinhard_fn(),
    neutral_fn(),
    compute_max_saturation_fn(),
    find_cusp_fn(),
    find_gamut_intersection_fn(),
    oklab_gamut_clip_fn(),
  ]
}
