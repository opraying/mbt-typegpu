///|
/// Official TypeGPU procedural noise, PRNG, random distributions, and Perlin
/// noise package (`opraying/typegpu/Noise`), mirroring upstream `@typegpu/noise`.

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
fn mod_(a : @TypeGpu.Expr, b : @TypeGpu.Expr) -> @TypeGpu.Expr {
  @TypeGpu.Expr::Bin(@TypeGpu.BinOp::Mod, a, b)
}

///|
fn band(a : @TypeGpu.Expr, b : @TypeGpu.Expr) -> @TypeGpu.Expr {
  @TypeGpu.Expr::Bin(@TypeGpu.BinOp::BitAnd, a, b)
}

///|
fn bor(a : @TypeGpu.Expr, b : @TypeGpu.Expr) -> @TypeGpu.Expr {
  @TypeGpu.Expr::Bin(@TypeGpu.BinOp::BitOr, a, b)
}

///|
fn bxor(a : @TypeGpu.Expr, b : @TypeGpu.Expr) -> @TypeGpu.Expr {
  @TypeGpu.Expr::Bin(@TypeGpu.BinOp::BitXor, a, b)
}

///|
fn shl(a : @TypeGpu.Expr, b : @TypeGpu.Expr) -> @TypeGpu.Expr {
  @TypeGpu.Expr::Bin(@TypeGpu.BinOp::Shl, a, b)
}

///|
fn shr(a : @TypeGpu.Expr, b : @TypeGpu.Expr) -> @TypeGpu.Expr {
  @TypeGpu.Expr::Bin(@TypeGpu.BinOp::Shr, a, b)
}

///|
fn lt(a : @TypeGpu.Expr, b : @TypeGpu.Expr) -> @TypeGpu.Expr {
  @TypeGpu.Expr::Bin(@TypeGpu.BinOp::Lt, a, b)
}

///|
fn gt(a : @TypeGpu.Expr, b : @TypeGpu.Expr) -> @TypeGpu.Expr {
  @TypeGpu.Expr::Bin(@TypeGpu.BinOp::Gt, a, b)
}

///|
fn ge(a : @TypeGpu.Expr, b : @TypeGpu.Expr) -> @TypeGpu.Expr {
  @TypeGpu.Expr::Bin(@TypeGpu.BinOp::GtEq, a, b)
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
fn xoro_seed_var() -> @TypeGpu.ShaderVar {
  @TypeGpu.ShaderVar::Private("xoro_seed", @TypeGpu.WgslType::Vec2u, None)
}

///|
/// Left circular shift of `x : u32` by `k : u32` positions.
pub fn rotl_fn() -> @TypeGpu.GpuFn {
  @TypeGpu.GpuFn::new(
    "rotl",
    params=[
      { name: "x", ty: @TypeGpu.WgslType::U32, },
      { name: "k", ty: @TypeGpu.WgslType::U32, },
    ],
    ret=Some(@TypeGpu.WgslType::U32),
    body=@TypeGpu.Stmt::Block([
      ret(bor(shl(v("x"), v("k")), shr(v("x"), sub(num("32u"), v("k"))))),
    ]),
  )
}

///|
/// Convert a `u32` sample to a uniformly distributed `f32` in `[0.0, 1.0)`.
pub fn u32_to_01_fn() -> @TypeGpu.GpuFn {
  let mantissa = band(v("value"), num("0x007fffffu"))
  let bits = bor(num("0x3f800000u"), mantissa)
  @TypeGpu.GpuFn::new(
    "u32_to_01",
    params=[{ name: "value", ty: @TypeGpu.WgslType::U32, }],
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      let_("f", call("bitcast_f32", [bits])),
      ret(sub(v("f"), num("1.0"))),
    ]),
  )
}

///|
/// Hash a `u32` seed via Murmur-style avalanche mixing (`hash(0u) -> 0u`).
pub fn hash_fn() -> @TypeGpu.GpuFn {
  @TypeGpu.GpuFn::new(
    "hash",
    params=[{ name: "value", ty: @TypeGpu.WgslType::U32, }],
    ret=Some(@TypeGpu.WgslType::U32),
    body=@TypeGpu.Stmt::Block([
      mut_("x", bxor(v("value"), shr(v("value"), num("17u")))),
      @TypeGpu.Stmt::Assign(v("x"), "*=", num("0xED5AD4BBu")),
      @TypeGpu.Stmt::Assign(v("x"), "^=", shr(v("x"), num("11u"))),
      @TypeGpu.Stmt::Assign(v("x"), "*=", num("0xAC4C1B51u")),
      @TypeGpu.Stmt::Assign(v("x"), "^=", shr(v("x"), num("15u"))),
      @TypeGpu.Stmt::Assign(v("x"), "*=", num("0x31848BABu")),
      @TypeGpu.Stmt::Assign(v("x"), "^=", shr(v("x"), num("14u"))),
      ret(v("x")),
    ]),
  )
}

///|
/// Scramble a `f32` seed into an unsigned 32-bit hash.
pub fn scramble_seed_fn() -> @TypeGpu.GpuFn {
  @TypeGpu.GpuFn::new(
    "scramble_seed",
    params=[{ name: "value", ty: @TypeGpu.WgslType::F32, }],
    ret=Some(@TypeGpu.WgslType::U32),
    body=@TypeGpu.Stmt::Block([
      ret(
        call("hash", [
          bxor(call("bitcast_u32", [v("value")]), num("0x4AB57DFBu")),
        ]),
      ),
    ]),
    deps=[hash_fn()],
  )
}

///|
/// Scramble a `vec2f` seed into a `vec2u` pair of hashes.
pub fn scramble_seed2_fn() -> @TypeGpu.GpuFn {
  @TypeGpu.GpuFn::new(
    "scramble_seed2",
    params=[{ name: "value", ty: @TypeGpu.WgslType::Vec2f, }],
    ret=Some(@TypeGpu.WgslType::Vec2u),
    body=@TypeGpu.Stmt::Block([
      ret(
        call("vec2u", [
          call("hash", [
            bxor(
              call("bitcast_u32", [mem(v("value"), "x")]),
              num("0x4AB57DFBu"),
            ),
          ]),
          call("hash", [
            bxor(
              call("bitcast_u32", [mem(v("value"), "y")]),
              num("0xACDEDA47u"),
            ),
          ]),
        ]),
      ),
    ]),
    deps=[hash_fn()],
  )
}

///|
/// Scramble a `vec3f` seed into a `vec3u` triple of hashes.
pub fn scramble_seed3_fn() -> @TypeGpu.GpuFn {
  @TypeGpu.GpuFn::new(
    "scramble_seed3",
    params=[{ name: "value", ty: @TypeGpu.WgslType::Vec3f, }],
    ret=Some(@TypeGpu.WgslType::Vec3u),
    body=@TypeGpu.Stmt::Block([
      ret(
        call("vec3u", [
          call("hash", [
            bxor(
              call("bitcast_u32", [mem(v("value"), "x")]),
              num("0x4AB57DFBu"),
            ),
          ]),
          call("hash", [
            bxor(
              call("bitcast_u32", [mem(v("value"), "y")]),
              num("0xACDEDA47u"),
            ),
          ]),
          call("hash", [
            bxor(
              call("bitcast_u32", [mem(v("value"), "z")]),
              num("0xBCA0294Bu"),
            ),
          ]),
        ]),
      ),
    ]),
    deps=[hash_fn()],
  )
}

///|
/// Scramble a `vec4f` seed into a `vec4u` quadruple of hashes.
pub fn scramble_seed4_fn() -> @TypeGpu.GpuFn {
  @TypeGpu.GpuFn::new(
    "scramble_seed4",
    params=[{ name: "value", ty: @TypeGpu.WgslType::Vec4f, }],
    ret=Some(@TypeGpu.WgslType::Vec4u),
    body=@TypeGpu.Stmt::Block([
      ret(
        call("vec4u", [
          call("hash", [
            bxor(
              call("bitcast_u32", [mem(v("value"), "x")]),
              num("0x4AB57DFBu"),
            ),
          ]),
          call("hash", [
            bxor(
              call("bitcast_u32", [mem(v("value"), "y")]),
              num("0xACDEDA47u"),
            ),
          ]),
          call("hash", [
            bxor(
              call("bitcast_u32", [mem(v("value"), "z")]),
              num("0xBCA0294Bu"),
            ),
          ]),
          call("hash", [
            bxor(
              call("bitcast_u32", [mem(v("value"), "w")]),
              num("0xD94A5F35u"),
            ),
          ]),
        ]),
      ),
    ]),
    deps=[hash_fn()],
  )
}

///|
/// C2-continuous quintic interpolation curve for `vec2f`.
pub fn quintic_interp2_fn() -> @TypeGpu.GpuFn {
  let t = v("t")
  @TypeGpu.GpuFn::new(
    "quintic_interp2",
    params=[{ name: "t", ty: @TypeGpu.WgslType::Vec2f, }],
    ret=Some(@TypeGpu.WgslType::Vec2f),
    body=@TypeGpu.Stmt::Block([
      ret(
        mul(
          mul(mul(t, t), t),
          add(mul(t, sub(mul(t, num("6.0")), num("15.0"))), num("10.0")),
        ),
      ),
    ]),
  )
}

///|
/// First derivative of `quintic_interp2` for `vec2f`.
pub fn quintic_deriv2_fn() -> @TypeGpu.GpuFn {
  let t = v("t")
  @TypeGpu.GpuFn::new(
    "quintic_deriv2",
    params=[{ name: "t", ty: @TypeGpu.WgslType::Vec2f, }],
    ret=Some(@TypeGpu.WgslType::Vec2f),
    body=@TypeGpu.Stmt::Block([
      ret(
        mul(
          mul(mul(num("30.0"), t), t),
          add(mul(t, sub(t, num("2.0"))), num("1.0")),
        ),
      ),
    ]),
  )
}

///|
/// C2-continuous quintic interpolation curve for `vec3f`.
pub fn quintic_interp3_fn() -> @TypeGpu.GpuFn {
  let t = v("t")
  @TypeGpu.GpuFn::new(
    "quintic_interp3",
    params=[{ name: "t", ty: @TypeGpu.WgslType::Vec3f, }],
    ret=Some(@TypeGpu.WgslType::Vec3f),
    body=@TypeGpu.Stmt::Block([
      ret(
        mul(
          mul(mul(t, t), t),
          add(mul(t, sub(mul(t, num("6.0")), num("15.0"))), num("10.0")),
        ),
      ),
    ]),
  )
}

///|
/// Initialize a pure functional BPETER PRNG `vec2f` state from `value`.
pub fn bpeter_seed_fn() -> @TypeGpu.GpuFn {
  let scrambled = v("scrambled")
  @TypeGpu.GpuFn::new(
    "bpeter_seed",
    params=[{ name: "value", ty: @TypeGpu.WgslType::F32, }],
    ret=Some(@TypeGpu.WgslType::Vec2f),
    body=@TypeGpu.Stmt::Block([
      let_("scrambled", call("scramble_seed", [v("value")])),
      ret(
        call("vec2f", [
          sub(
            mul(call("u32_to_01", [call("hash", [scrambled])]), num("2.0")),
            num("1.0"),
          ),
          sub(
            mul(
              call("u32_to_01", [
                call("hash", [call("rotl", [scrambled, num("16u")])]),
              ]),
              num("2.0"),
            ),
            num("1.0"),
          ),
        ]),
      ),
    ]),
    deps=[scramble_seed_fn(), u32_to_01_fn(), hash_fn(), rotl_fn()],
  )
}

///|
/// Advance a BPETER PRNG `vec2f` state by one step.
pub fn bpeter_next_fn() -> @TypeGpu.GpuFn {
  @TypeGpu.GpuFn::new(
    "bpeter_next",
    params=[{ name: "seed", ty: @TypeGpu.WgslType::Vec2f, }],
    ret=Some(@TypeGpu.WgslType::Vec2f),
    body=@TypeGpu.Stmt::Block([
      let_(
        "a",
        call("dot", [
          v("seed"),
          call("vec2f", [num("23.14077926"), num("232.61690225")]),
        ]),
      ),
      let_(
        "b",
        call("dot", [
          v("seed"),
          call("vec2f", [num("54.47856553"), num("345.84153136")]),
        ]),
      ),
      ret(
        call("vec2f", [
          call("fract", [mul(call("cos", [v("a")]), num("136.8168"))]),
          call("fract", [mul(call("cos", [v("b")]), num("534.7645"))]),
        ]),
      ),
    ]),
  )
}

///|
/// Produce a `[0, 1)` BPETER sample from `seed` without mutating state.
pub fn bpeter_sample_fn() -> @TypeGpu.GpuFn {
  @TypeGpu.GpuFn::new(
    "bpeter_sample",
    params=[{ name: "seed", ty: @TypeGpu.WgslType::Vec2f, }],
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([ret(mem(call("bpeter_next", [v("seed")]), "y"))]),
    deps=[bpeter_next_fn()],
  )
}

///|
/// Advance a 32-bit Linear Congruential Generator (`seed * 0x19660D + 0x3C6EF35F`).
pub fn lcg32_next_fn() -> @TypeGpu.GpuFn {
  @TypeGpu.GpuFn::new(
    "lcg32_next",
    params=[{ name: "seed", ty: @TypeGpu.WgslType::U32, }],
    ret=Some(@TypeGpu.WgslType::U32),
    body=@TypeGpu.Stmt::Block([
      ret(add(mul(v("seed"), num("0x19660Du")), num("0x3C6EF35Fu"))),
    ]),
  )
}

///|
/// Advance an LCG32 seed and normalize the new state into `[0.0, 1.0)`.
pub fn lcg32_sample_fn() -> @TypeGpu.GpuFn {
  @TypeGpu.GpuFn::new(
    "lcg32_sample",
    params=[{ name: "seed", ty: @TypeGpu.WgslType::U32, }],
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      ret(call("u32_to_01", [call("lcg32_next", [v("seed")])])),
    ]),
    deps=[u32_to_01_fn(), lcg32_next_fn()],
  )
}

///|
/// Seed the stateful `XOROSHIRO64STARSTAR` PRNG from a `f32` scalar.
pub fn xoroshiro64ss_seed_fn() -> @TypeGpu.GpuFn {
  let scrambled = v("scrambled")
  @TypeGpu.GpuFn::new(
    "xoroshiro64ss_seed",
    params=[{ name: "value", ty: @TypeGpu.WgslType::F32, }],
    body=@TypeGpu.Stmt::Block([
      let_("scrambled", call("scramble_seed", [v("value")])),
      @TypeGpu.Stmt::Assign(
        v("xoro_seed"),
        "=",
        call("vec2u", [
          call("hash", [scrambled]),
          call("hash", [call("rotl", [scrambled, num("16u")])]),
        ]),
      ),
    ]),
    module_vars=[xoro_seed_var()],
    deps=[scramble_seed_fn(), hash_fn(), rotl_fn()],
  )
}

///|
/// Seed the stateful `XOROSHIRO64STARSTAR` PRNG from a `vec2f`.
pub fn xoroshiro64ss_seed2_fn() -> @TypeGpu.GpuFn {
  let sc = v("scrambled")
  @TypeGpu.GpuFn::new(
    "xoroshiro64ss_seed2",
    params=[{ name: "value", ty: @TypeGpu.WgslType::Vec2f, }],
    body=@TypeGpu.Stmt::Block([
      let_("scrambled", call("scramble_seed2", [v("value")])),
      @TypeGpu.Stmt::Assign(
        v("xoro_seed"),
        "=",
        call("vec2u", [
          call("hash", [bxor(mem(sc, "x"), mem(sc, "y"))]),
          call("hash", [
            bxor(call("rotl", [mem(sc, "x"), num("16u")]), mem(sc, "y")),
          ]),
        ]),
      ),
    ]),
    module_vars=[xoro_seed_var()],
    deps=[scramble_seed2_fn(), hash_fn(), rotl_fn()],
  )
}

///|
/// Seed the stateful `XOROSHIRO64STARSTAR` PRNG from a `vec3f`.
pub fn xoroshiro64ss_seed3_fn() -> @TypeGpu.GpuFn {
  let sc = v("scrambled")
  @TypeGpu.GpuFn::new(
    "xoroshiro64ss_seed3",
    params=[{ name: "value", ty: @TypeGpu.WgslType::Vec3f, }],
    body=@TypeGpu.Stmt::Block([
      let_("scrambled", call("scramble_seed3", [v("value")])),
      @TypeGpu.Stmt::Assign(
        v("xoro_seed"),
        "=",
        call("vec2u", [
          call("hash", [
            bxor(mem(sc, "x"), call("rotl", [mem(sc, "z"), num("16u")])),
          ]),
          call("hash", [
            bxor(call("rotl", [mem(sc, "y"), num("16u")]), mem(sc, "z")),
          ]),
        ]),
      ),
    ]),
    module_vars=[xoro_seed_var()],
    deps=[scramble_seed3_fn(), hash_fn(), rotl_fn()],
  )
}

///|
/// Seed the stateful `XOROSHIRO64STARSTAR` PRNG from a `vec4f`.
pub fn xoroshiro64ss_seed4_fn() -> @TypeGpu.GpuFn {
  let sc = v("scrambled")
  @TypeGpu.GpuFn::new(
    "xoroshiro64ss_seed4",
    params=[{ name: "value", ty: @TypeGpu.WgslType::Vec4f, }],
    body=@TypeGpu.Stmt::Block([
      let_("scrambled", call("scramble_seed4", [v("value")])),
      @TypeGpu.Stmt::Assign(
        v("xoro_seed"),
        "=",
        call("vec2u", [
          call("hash", [
            bxor(
              bxor(mem(sc, "x"), call("rotl", [mem(sc, "z"), num("16u")])),
              call("rotl", [mem(sc, "w"), num("8u")]),
            ),
          ]),
          call("hash", [
            bxor(
              bxor(call("rotl", [mem(sc, "y"), num("16u")]), mem(sc, "z")),
              mem(sc, "w"),
            ),
          ]),
        ]),
      ),
    ]),
    module_vars=[xoro_seed_var()],
    deps=[scramble_seed4_fn(), hash_fn(), rotl_fn()],
  )
}

///|
/// Advance `XOROSHIRO64STARSTAR` private state `xoro_seed` and return next `u32`.
pub fn xoroshiro64ss_next_fn() -> @TypeGpu.GpuFn {
  let s0 = v("s0")
  let s1 = v("s1")
  let n0 = v("n0")
  let n1 = v("n1")
  @TypeGpu.GpuFn::new(
    "xoroshiro64ss_next",
    ret=Some(@TypeGpu.WgslType::U32),
    body=@TypeGpu.Stmt::Block([
      let_("s0", mem(v("xoro_seed"), "x")),
      mut_("s1", mem(v("xoro_seed"), "y")),
      @TypeGpu.Stmt::Assign(s1, "^=", s0),
      let_(
        "n0",
        bxor(bxor(call("rotl", [s0, num("26u")]), s1), shl(s1, num("9u"))),
      ),
      let_("n1", call("rotl", [s1, num("13u")])),
      @TypeGpu.Stmt::Assign(v("xoro_seed"), "=", call("vec2u", [n0, n1])),
      ret(
        mul(call("rotl", [mul(n0, num("0x9E3779BBu")), num("5u")]), num("5u")),
      ),
    ]),
    module_vars=[xoro_seed_var()],
    deps=[rotl_fn()],
  )
}

///|
/// Draw a uniform `f32` in `[0.0, 1.0)` from `XOROSHIRO64STARSTAR`.
pub fn xoroshiro64ss_sample_fn() -> @TypeGpu.GpuFn {
  @TypeGpu.GpuFn::new(
    "xoroshiro64ss_sample",
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      ret(call("u32_to_01", [call("xoroshiro64ss_next", [])])),
    ]),
    deps=[u32_to_01_fn(), xoroshiro64ss_next_fn()],
  )
}

///|
/// Sample a uniform `f32` in `[0.0, 1.0)` using the active PRNG.
pub fn rand_float01_fn() -> @TypeGpu.GpuFn {
  @TypeGpu.GpuFn::new(
    "rand_float01",
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([ret(call("xoroshiro64ss_sample", []))]),
    deps=[xoroshiro64ss_sample_fn()],
  )
}

///|
/// Sample a uniform `f32` strictly inside `(0.0, 1.0)` safe for `log()`.
pub fn rand_uniform_exclusive_fn() -> @TypeGpu.GpuFn {
  let eps = num("1.0e-7")
  @TypeGpu.GpuFn::new(
    "rand_uniform_exclusive",
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      ret(
        add(
          mul(
            call("xoroshiro64ss_sample", []),
            sub(num("1.0"), mul(num("2.0"), eps)),
          ),
          eps,
        ),
      ),
    ]),
    deps=[xoroshiro64ss_sample_fn()],
  )
}

///|
/// Sample a Gaussian random variable `N(mu, sigma^2)` via Box-Muller transform.
pub fn rand_normal_fn() -> @TypeGpu.GpuFn {
  let two_pi = num("6.283185307179586")
  @TypeGpu.GpuFn::new(
    "rand_normal",
    params=[
      { name: "mu", ty: @TypeGpu.WgslType::F32, },
      { name: "sigma", ty: @TypeGpu.WgslType::F32, },
    ],
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      let_("theta", mul(two_pi, call("rand_uniform_exclusive", []))),
      let_(
        "r",
        call("sqrt", [
          mul(num("-2.0"), call("log", [call("rand_uniform_exclusive", [])])),
        ]),
      ),
      ret(add(mul(mul(v("r"), call("sin", [v("theta")])), v("sigma")), v("mu"))),
    ]),
    deps=[rand_uniform_exclusive_fn()],
  )
}

///|
/// Sample an exponential distribution `Exp(rate)`.
pub fn rand_exponential_fn() -> @TypeGpu.GpuFn {
  @TypeGpu.GpuFn::new(
    "rand_exponential",
    params=[{ name: "rate", ty: @TypeGpu.WgslType::F32, }],
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      let_("u", call("rand_uniform_exclusive", [])),
      ret(mul(div(num("-1.0"), v("rate")), call("log", [v("u")]))),
    ]),
    deps=[rand_uniform_exclusive_fn()],
  )
}

///|
/// Sample a Cauchy distribution `Cauchy(x0, gamma)`.
pub fn rand_cauchy_fn() -> @TypeGpu.GpuFn {
  let pi = num("3.141592653589793")
  @TypeGpu.GpuFn::new(
    "rand_cauchy",
    params=[
      { name: "x0", ty: @TypeGpu.WgslType::F32, },
      { name: "gamma", ty: @TypeGpu.WgslType::F32, },
    ],
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      let_("u", call("rand_uniform_exclusive", [])),
      ret(
        add(
          v("x0"),
          mul(v("gamma"), call("tan", [mul(pi, sub(v("u"), num("0.5")))])),
        ),
      ),
    ]),
    deps=[rand_uniform_exclusive_fn()],
  )
}

///|
/// Sample a Bernoulli trial returning `1.0` with probability `p` else `0.0`.
pub fn rand_bernoulli_fn() -> @TypeGpu.GpuFn {
  @TypeGpu.GpuFn::new(
    "rand_bernoulli",
    params=[{ name: "p", ty: @TypeGpu.WgslType::F32, }],
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      let_("u", call("xoroshiro64ss_sample", [])),
      ret(call("select", [num("0.0"), num("1.0"), lt(v("u"), v("p"))])),
    ]),
    deps=[xoroshiro64ss_sample_fn()],
  )
}

///|
/// Sample a point uniformly in `[0, 1)^3`.
pub fn rand_in_unit_cube_fn() -> @TypeGpu.GpuFn {
  @TypeGpu.GpuFn::new(
    "rand_in_unit_cube",
    ret=Some(@TypeGpu.WgslType::Vec3f),
    body=@TypeGpu.Stmt::Block([
      ret(
        call("vec3f", [
          call("xoroshiro64ss_sample", []),
          call("xoroshiro64ss_sample", []),
          call("xoroshiro64ss_sample", []),
        ]),
      ),
    ]),
    deps=[xoroshiro64ss_sample_fn()],
  )
}

///|
/// Sample a point uniformly on the faces of the unit cube `[0, 1]^3`.
pub fn rand_on_unit_cube_fn() -> @TypeGpu.GpuFn {
  let face = v("face")
  let axis = v("axis")
  let res = v("result")
  @TypeGpu.GpuFn::new(
    "rand_on_unit_cube",
    ret=Some(@TypeGpu.WgslType::Vec3f),
    body=@TypeGpu.Stmt::Block([
      let_(
        "face",
        call("u32", [mul(call("xoroshiro64ss_sample", []), num("6.0"))]),
      ),
      let_("axis", mod_(face, num("3u"))),
      mut_("result", call("vec3f", [num("0.0")])),
      @TypeGpu.Stmt::Assign(
        @TypeGpu.Expr::Index(res, axis),
        "=",
        call("select", [num("0.0"), num("1.0"), gt(face, num("2u"))]),
      ),
      @TypeGpu.Stmt::Assign(
        @TypeGpu.Expr::Index(res, mod_(add(axis, num("1u")), num("3u"))),
        "=",
        call("xoroshiro64ss_sample", []),
      ),
      @TypeGpu.Stmt::Assign(
        @TypeGpu.Expr::Index(res, mod_(add(axis, num("2u")), num("3u"))),
        "=",
        call("xoroshiro64ss_sample", []),
      ),
      ret(res),
    ]),
    deps=[xoroshiro64ss_sample_fn()],
  )
}

///|
/// Sample a point uniformly inside the unit 2D disk.
pub fn rand_in_unit_circle_fn() -> @TypeGpu.GpuFn {
  let two_pi = num("6.283185307179586")
  @TypeGpu.GpuFn::new(
    "rand_in_unit_circle",
    ret=Some(@TypeGpu.WgslType::Vec2f),
    body=@TypeGpu.Stmt::Block([
      let_("radius", call("sqrt", [call("xoroshiro64ss_sample", [])])),
      let_("angle", mul(call("xoroshiro64ss_sample", []), two_pi)),
      ret(
        call("vec2f", [
          mul(call("cos", [v("angle")]), v("radius")),
          mul(call("sin", [v("angle")]), v("radius")),
        ]),
      ),
    ]),
    deps=[xoroshiro64ss_sample_fn()],
  )
}

///|
/// Sample a point uniformly on the unit 2D circle boundary.
pub fn rand_on_unit_circle_fn() -> @TypeGpu.GpuFn {
  let two_pi = num("6.283185307179586")
  @TypeGpu.GpuFn::new(
    "rand_on_unit_circle",
    ret=Some(@TypeGpu.WgslType::Vec2f),
    body=@TypeGpu.Stmt::Block([
      let_("angle", mul(call("xoroshiro64ss_sample", []), two_pi)),
      ret(call("vec2f", [call("cos", [v("angle")]), call("sin", [v("angle")])])),
    ]),
    deps=[xoroshiro64ss_sample_fn()],
  )
}

///|
/// Sample a point uniformly inside the unit 3D sphere.
pub fn rand_in_unit_sphere_fn() -> @TypeGpu.GpuFn {
  @TypeGpu.GpuFn::new(
    "rand_in_unit_sphere",
    ret=Some(@TypeGpu.WgslType::Vec3f),
    body=@TypeGpu.Stmt::Block([
      let_("u", call("xoroshiro64ss_sample", [])),
      let_(
        "v",
        call("vec3f", [
          call("rand_normal", [num("0.0"), num("1.0")]),
          call("rand_normal", [num("0.0"), num("1.0")]),
          call("rand_normal", [num("0.0"), num("1.0")]),
        ]),
      ),
      let_("v_norm", call("normalize", [v("v")])),
      ret(
        mul(
          v("v_norm"),
          call("pow", [
            call("max", [v("u"), num("1.0e-20")]),
            div(num("1.0"), num("3.0")),
          ]),
        ),
      ),
    ]),
    deps=[xoroshiro64ss_sample_fn(), rand_normal_fn()],
  )
}

///|
/// Sample a point uniformly on the unit 3D sphere surface.
pub fn rand_on_unit_sphere_fn() -> @TypeGpu.GpuFn {
  let two_pi = num("6.283185307179586")
  let z = v("z")
  let omz2 = v("one_minus_z_sq")
  let theta = v("theta")
  @TypeGpu.GpuFn::new(
    "rand_on_unit_sphere",
    ret=Some(@TypeGpu.WgslType::Vec3f),
    body=@TypeGpu.Stmt::Block([
      let_(
        "z",
        sub(mul(num("2.0"), call("xoroshiro64ss_sample", [])), num("1.0")),
      ),
      let_("one_minus_z_sq", call("sqrt", [sub(num("1.0"), mul(z, z))])),
      let_("theta", mul(two_pi, call("xoroshiro64ss_sample", []))),
      let_("x", mul(call("cos", [theta]), omz2)),
      let_("y", mul(call("sin", [theta]), omz2)),
      ret(call("vec3f", [v("x"), v("y"), z])),
    ]),
    deps=[xoroshiro64ss_sample_fn()],
  )
}

///|
/// Sample a point uniformly inside the unit hemisphere oriented along `normal`.
pub fn rand_in_unit_hemisphere_fn() -> @TypeGpu.GpuFn {
  let val = v("val")
  let align = v("alignment")
  @TypeGpu.GpuFn::new(
    "rand_in_unit_hemisphere",
    params=[{ name: "normal", ty: @TypeGpu.WgslType::Vec3f, }],
    ret=Some(@TypeGpu.WgslType::Vec3f),
    body=@TypeGpu.Stmt::Block([
      let_("val", call("rand_in_unit_sphere", [])),
      let_("alignment", call("dot", [v("normal"), val])),
      ret(
        mul(
          call("select", [num("-1.0"), num("1.0"), ge(align, num("0.0"))]),
          val,
        ),
      ),
    ]),
    deps=[rand_in_unit_sphere_fn()],
  )
}

///|
/// Sample a point uniformly on the unit hemisphere surface oriented along `normal`.
pub fn rand_on_unit_hemisphere_fn() -> @TypeGpu.GpuFn {
  let val = v("val")
  let align = v("alignment")
  @TypeGpu.GpuFn::new(
    "rand_on_unit_hemisphere",
    params=[{ name: "normal", ty: @TypeGpu.WgslType::Vec3f, }],
    ret=Some(@TypeGpu.WgslType::Vec3f),
    body=@TypeGpu.Stmt::Block([
      let_("val", call("rand_on_unit_sphere", [])),
      let_("alignment", call("dot", [v("normal"), val])),
      ret(
        mul(
          call("select", [num("-1.0"), num("1.0"), ge(align, num("0.0"))]),
          val,
        ),
      ),
    ]),
    deps=[rand_on_unit_sphere_fn()],
  )
}

///|
/// Compute a deterministic unit-circle gradient vector at 2D lattice junction `pos`.
pub fn perlin_2d_gradient_fn() -> @TypeGpu.GpuFn {
  @TypeGpu.GpuFn::new(
    "perlin_2d_gradient",
    params=[{ name: "pos", ty: @TypeGpu.WgslType::Vec2i, }],
    ret=Some(@TypeGpu.WgslType::Vec2f),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::ExprStmt(
        call("xoroshiro64ss_seed2", [
          mul(num("0.001"), call("vec2f", [v("pos")])),
        ]),
      ),
      ret(call("rand_on_unit_circle", [])),
    ]),
    deps=[xoroshiro64ss_seed2_fn(), rand_on_unit_circle_fn()],
  )
}

///|
/// Sample 2D Perlin gradient noise at `pos`.
/// Calls `perlin_2d_grad` (default `"perlin_2d_gradient"`), overridable via
/// `StaticPerlinCache::inject_slot()` or `StaticPerlinCache::bind_fn(...)`.
pub fn perlin_2d_sample_fn() -> @TypeGpu.GpuFn {
  let i = v("i")
  let f = v("f")
  let u = v("u")
  let ga = v("ga")
  let gb = v("gb")
  let gc = v("gc")
  let gd = v("gd")
  let va = v("va")
  let vb = v("vb")
  let vc = v("vc")
  let vd = v("vd")
  @TypeGpu.GpuFn::new(
    "perlin_2d_sample",
    params=[{ name: "pos", ty: @TypeGpu.WgslType::Vec2f, }],
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      let_("i", call("vec2i", [call("floor", [v("pos")])])),
      let_("f", call("fract", [v("pos")])),
      let_("u", call("quintic_interp2", [f])),
      let_("ga", call("perlin_2d_grad", [i])),
      let_(
        "gb",
        call("perlin_2d_grad", [add(i, call("vec2i", [num("1"), num("0")]))]),
      ),
      let_(
        "gc",
        call("perlin_2d_grad", [add(i, call("vec2i", [num("0"), num("1")]))]),
      ),
      let_(
        "gd",
        call("perlin_2d_grad", [add(i, call("vec2i", [num("1"), num("1")]))]),
      ),
      let_(
        "va",
        call("dot", [ga, sub(f, call("vec2f", [num("0.0"), num("0.0")]))]),
      ),
      let_(
        "vb",
        call("dot", [gb, sub(f, call("vec2f", [num("1.0"), num("0.0")]))]),
      ),
      let_(
        "vc",
        call("dot", [gc, sub(f, call("vec2f", [num("0.0"), num("1.0")]))]),
      ),
      let_(
        "vd",
        call("dot", [gd, sub(f, call("vec2f", [num("1.0"), num("1.0")]))]),
      ),
      ret(
        add(
          add(
            add(va, mul(mem(u, "x"), sub(vb, va))),
            mul(mem(u, "y"), sub(vc, va)),
          ),
          mul(mul(mem(u, "x"), mem(u, "y")), add(sub(sub(va, vb), vc), vd)),
        ),
      ),
    ]),
    externals={
      "perlin_2d_grad": @TypeGpu.External::FnRef("perlin_2d_gradient"),
    },
    deps=[quintic_interp2_fn(), perlin_2d_gradient_fn()],
  )
}

///|
/// Sample 2D Perlin noise and its analytical gradient: `vec3f(value, dx, dy)`.
pub fn perlin_2d_sample_with_gradient_fn() -> @TypeGpu.GpuFn {
  let i = v("i")
  let f = v("f")
  let u = v("u")
  let du = v("du")
  let ga = v("ga")
  let gb = v("gb")
  let gc = v("gc")
  let gd = v("gd")
  let va = v("va")
  let vb = v("vb")
  let vc = v("vc")
  let vd = v("vd")
  let u_yx = call("vec2f", [mem(u, "y"), mem(u, "x")])
  let k0 = add(sub(sub(va, vb), vc), vd)
  let g0 = add(sub(sub(ga, gb), gc), gd)
  @TypeGpu.GpuFn::new(
    "perlin_2d_sample_with_gradient",
    params=[{ name: "pos", ty: @TypeGpu.WgslType::Vec2f, }],
    ret=Some(@TypeGpu.WgslType::Vec3f),
    body=@TypeGpu.Stmt::Block([
      let_("i", call("vec2i", [call("floor", [v("pos")])])),
      let_("f", call("fract", [v("pos")])),
      let_("u", call("quintic_interp2", [f])),
      let_("du", call("quintic_deriv2", [f])),
      let_("ga", call("perlin_2d_grad", [i])),
      let_(
        "gb",
        call("perlin_2d_grad", [add(i, call("vec2i", [num("1"), num("0")]))]),
      ),
      let_(
        "gc",
        call("perlin_2d_grad", [add(i, call("vec2i", [num("0"), num("1")]))]),
      ),
      let_(
        "gd",
        call("perlin_2d_grad", [add(i, call("vec2i", [num("1"), num("1")]))]),
      ),
      let_(
        "va",
        call("dot", [ga, sub(f, call("vec2f", [num("0.0"), num("0.0")]))]),
      ),
      let_(
        "vb",
        call("dot", [gb, sub(f, call("vec2f", [num("1.0"), num("0.0")]))]),
      ),
      let_(
        "vc",
        call("dot", [gc, sub(f, call("vec2f", [num("0.0"), num("1.0")]))]),
      ),
      let_(
        "vd",
        call("dot", [gd, sub(f, call("vec2f", [num("1.0"), num("1.0")]))]),
      ),
      let_(
        "noise",
        add(
          add(
            add(va, mul(mem(u, "x"), sub(vb, va))),
            mul(mem(u, "y"), sub(vc, va)),
          ),
          mul(mul(mem(u, "x"), mem(u, "y")), k0),
        ),
      ),
      let_(
        "grad",
        add(
          add(
            add(
              add(ga, mul(mem(u, "x"), sub(gb, ga))),
              mul(mem(u, "y"), sub(gc, ga)),
            ),
            mul(mul(mem(u, "x"), mem(u, "y")), g0),
          ),
          mul(
            du,
            sub(
              add(mul(u_yx, k0), call("vec2f", [vb, vc])),
              call("vec2f", [va, va]),
            ),
          ),
        ),
      ),
      ret(call("vec3f", [v("noise"), mem(v("grad"), "x"), mem(v("grad"), "y")])),
    ]),
    externals={
      "perlin_2d_grad": @TypeGpu.External::FnRef("perlin_2d_gradient"),
    },
    deps=[quintic_interp2_fn(), quintic_deriv2_fn(), perlin_2d_gradient_fn()],
  )
}

///|
/// Compute a deterministic unit-sphere gradient vector at 3D lattice junction `pos`.
pub fn perlin_3d_gradient_fn() -> @TypeGpu.GpuFn {
  @TypeGpu.GpuFn::new(
    "perlin_3d_gradient",
    params=[{ name: "pos", ty: @TypeGpu.WgslType::Vec3i, }],
    ret=Some(@TypeGpu.WgslType::Vec3f),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::ExprStmt(
        call("xoroshiro64ss_seed3", [
          mul(num("0.001"), call("vec3f", [v("pos")])),
        ]),
      ),
      ret(call("rand_on_unit_sphere", [])),
    ]),
    deps=[xoroshiro64ss_seed3_fn(), rand_on_unit_sphere_fn()],
  )
}

///|
/// Sample 3D Perlin gradient noise at `pos`.
pub fn perlin_3d_sample_fn() -> @TypeGpu.GpuFn {
  let mj = v("min_junction")
  let dot_grid = fn(ox : String, oy : String, oz : String) -> @TypeGpu.Expr {
    let junc = add(mj, call("vec3f", [num(ox), num(oy), num(oz)]))
    let rel = sub(v("pos"), junc)
    let grad = call("perlin_3d_gradient", [call("vec3i", [junc])])
    call("dot", [rel, grad])
  }
  let sp = v("smooth_partial")
  let sz = mem(sp, "z")
  let sy = mem(sp, "y")
  let sx = mem(sp, "x")
  @TypeGpu.GpuFn::new(
    "perlin_3d_sample",
    params=[{ name: "pos", ty: @TypeGpu.WgslType::Vec3f, }],
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      let_("min_junction", call("floor", [v("pos")])),
      let_("xyz", dot_grid("0.0", "0.0", "0.0")),
      let_("xy_z1", dot_grid("0.0", "0.0", "1.0")),
      let_("x_y1_z", dot_grid("0.0", "1.0", "0.0")),
      let_("x_y1_z1", dot_grid("0.0", "1.0", "1.0")),
      let_("x1_yz", dot_grid("1.0", "0.0", "0.0")),
      let_("x1_y_z1", dot_grid("1.0", "0.0", "1.0")),
      let_("x1_y1_z", dot_grid("1.0", "1.0", "0.0")),
      let_("x1_y1_z1", dot_grid("1.0", "1.0", "1.0")),
      let_("partial", sub(v("pos"), mj)),
      let_("smooth_partial", call("quintic_interp3", [v("partial")])),
      let_("xy", call("mix", [v("xyz"), v("xy_z1"), sz])),
      let_("x_y1", call("mix", [v("x_y1_z"), v("x_y1_z1"), sz])),
      let_("x1_y", call("mix", [v("x1_yz"), v("x1_y_z1"), sz])),
      let_("x1_y1", call("mix", [v("x1_y1_z"), v("x1_y1_z1"), sz])),
      let_("x0", call("mix", [v("xy"), v("x_y1"), sy])),
      let_("x1", call("mix", [v("x1_y"), v("x1_y1"), sy])),
      ret(call("mix", [v("x0"), v("x1"), sx])),
    ]),
    deps=[quintic_interp3_fn(), perlin_3d_gradient_fn()],
  )
}

///|
/// Generate a deterministic 512-entry doubled Perlin permutation table from `seed`.
pub fn create_perlin_table(seed~ : UInt32 = 0U) -> Array[UInt32] {
  let perm : Array[UInt32] = Array::makei(256, i => i.reinterpret_as_uint())
  let mut state = seed ^ 0x4AB57DFBU
  if state == 0U {
    state = 0x12345678U
  }
  let mut i = 255
  while i > 0 {
    state = state * 0x19660DU + 0x3C6EF35FU
    let j = (state % (i + 1).reinterpret_as_uint()).reinterpret_as_int()
    let tmp = perm[i]
    perm[i] = perm[j]
    perm[j] = tmp
    i -= 1
  }
  let out : Array[UInt32] = Array::make(512, 0U)
  for k in 0..<256 {
    out[k] = perm[k]
    out[k + 256] = perm[k]
  }
  out
}

///|
/// Precomputed 2D wrapped Perlin gradient table allocated on a `@TypeGpu.Root`.
pub struct StaticPerlinCache {
  width : Int32
  height : Int32
  buffer : @TypeGpu.TypedBuffer
  get_gradient_fn : @TypeGpu.GpuFn
}

///|
/// Allocate and populate a `width x height` wrapped 2D Perlin gradient cache.
pub fn StaticPerlinCache::new(
  root : @TypeGpu.Root,
  width : Int32,
  height : Int32,
  group~ : UInt32 = 0U,
  binding~ : UInt32 = 0U,
  label~ : String = "perlin-2d-static-cache",
) -> StaticPerlinCache raise @gpu.GpuError {
  let w = if width > 0 { width } else { 1 }
  let h = if height > 0 { height } else { 1 }
  let count = w * h
  let buffer = root.typed_storage(
    @TypeGpu.Layout::ArrayOf(@TypeGpu.Layout::Vec2f, count),
    label~,
  )
  let grad_fn = perlin_2d_gradient_fn()
  let grads : Array[@TypeGpu.Value] = Array::make(
    count,
    @TypeGpu.Value::VecOf([1.0, 0.0]),
  )
  for y in 0..<h {
    for x in 0..<w {
      let gv = @TypeGpu.simulate(grad_fn, [@TypeGpu.SimValue::VecI([x, y])])
      match gv {
        @TypeGpu.SimValue::VecF(cs) =>
          if cs.length() >= 2 {
            grads[x + y * w] = @TypeGpu.Value::VecOf([cs[0], cs[1]])
          }
        _ => ()
      }
    }
  }
  buffer.write(@TypeGpu.Value::ElemsOf(grads))
  let w_lit = w.to_string()
  let h_lit = h.to_string()
  let px = mem(v("pos"), "x")
  let py = mem(v("pos"), "y")
  let wrapped_x = mod_(add(mod_(px, num(w_lit)), num(w_lit)), num(w_lit))
  let wrapped_y = mod_(add(mod_(py, num(h_lit)), num(h_lit)), num(h_lit))
  let get_gradient_fn = @TypeGpu.GpuFn::new(
    "perlin_2d_cached_gradient",
    params=[{ name: "pos", ty: @TypeGpu.WgslType::Vec2i, }],
    ret=Some(@TypeGpu.WgslType::Vec2f),
    bindings=[
      {
        group,
        binding,
        name: "perlin_cache",
        kind: @TypeGpu.BindingKind::StorageRead(@TypeGpu.WgslType::Vec2f),
      },
    ],
    body=@TypeGpu.Stmt::Block([
      let_("wx", wrapped_x),
      let_("wy", wrapped_y),
      ret(
        @TypeGpu.Expr::Index(
          v("perlin_cache"),
          add(v("wx"), mul(v("wy"), num(w_lit))),
        ),
      ),
    ]),
  )
  { width: w, height: h, buffer, get_gradient_fn, }
}

///|
/// Return the `@TypeGpu.ExternalSlot` binding `"perlin_2d_grad"` to this cache.
pub fn StaticPerlinCache::inject_slot(
  self : StaticPerlinCache,
) -> @TypeGpu.ExternalSlot {
  @TypeGpu.ExternalSlot::Fixed(
    "perlin_2d_grad",
    @TypeGpu.External::FnRef(self.get_gradient_fn.name),
  )
}

///|
fn rewrite_perlin_deps(
  f : @TypeGpu.GpuFn,
  injected : (String, @TypeGpu.External),
  cache_fn : @TypeGpu.GpuFn,
) -> @TypeGpu.GpuFn {
  if f.name == cache_fn.name {
    return f
  }
  let next_deps : Array[@TypeGpu.GpuFn] = []
  let mut added_cache = false
  for d in f.deps {
    if d.name == "perlin_2d_gradient" || d.name == cache_fn.name {
      if !added_cache {
        next_deps.push(cache_fn)
        added_cache = true
      }
    } else {
      next_deps.push(rewrite_perlin_deps(d, injected, cache_fn))
    }
  }
  let merged : Map[String, @TypeGpu.External] = Map(
    [],
    capacity=f.externals.length() + 1,
  )
  for k, v in f.externals {
    merged[k] = v
  }
  if merged.contains("perlin_2d_grad") || f.name.has_prefix("perlin_2d_sample") {
    merged[injected.0] = injected.1
  }
  @TypeGpu.GpuFn::new(
    f.name,
    params=f.params,
    ret=f.ret,
    entry=f.entry,
    body=f.body,
    externals=merged,
    storage=f.storage,
    param_attrs=f.param_attrs,
    ret_attr=f.ret_attr,
    ret_fields=f.ret_fields,
    as_entry=f.as_entry,
    bindings=f.bindings[:],
    module_vars=f.module_vars[:],
    deps=next_deps[:],
  )
}

///|
/// Return a copy of `f` (or an outer shader calling `perlin_2d_sample*`)
/// specialized recursively to use this cache instead of `perlin_2d_gradient`.
pub fn StaticPerlinCache::bind_fn(
  self : StaticPerlinCache,
  f : @TypeGpu.GpuFn,
) -> @TypeGpu.GpuFn {
  rewrite_perlin_deps(f, self.inject_slot().resolve(), self.get_gradient_fn)
}

///|
/// Destroy the GPU storage buffer backing this cache.
pub fn StaticPerlinCache::destroy(self : StaticPerlinCache) -> Unit {
  self.buffer.raw.destroy()
}

///|
/// Return every pure function in `opraying/typegpu/Noise` (binding-free, ready
/// for `@TypeGpu.resolve_module(...)`).
pub fn all_fns() -> Array[@TypeGpu.GpuFn] {
  [
    rotl_fn(),
    u32_to_01_fn(),
    hash_fn(),
    scramble_seed_fn(),
    scramble_seed2_fn(),
    scramble_seed3_fn(),
    scramble_seed4_fn(),
    quintic_interp2_fn(),
    quintic_deriv2_fn(),
    quintic_interp3_fn(),
    bpeter_seed_fn(),
    bpeter_next_fn(),
    bpeter_sample_fn(),
    lcg32_next_fn(),
    lcg32_sample_fn(),
    xoroshiro64ss_seed_fn(),
    xoroshiro64ss_seed2_fn(),
    xoroshiro64ss_seed3_fn(),
    xoroshiro64ss_seed4_fn(),
    xoroshiro64ss_next_fn(),
    xoroshiro64ss_sample_fn(),
    rand_float01_fn(),
    rand_uniform_exclusive_fn(),
    rand_normal_fn(),
    rand_exponential_fn(),
    rand_cauchy_fn(),
    rand_bernoulli_fn(),
    rand_in_unit_cube_fn(),
    rand_on_unit_cube_fn(),
    rand_in_unit_circle_fn(),
    rand_on_unit_circle_fn(),
    rand_in_unit_sphere_fn(),
    rand_on_unit_sphere_fn(),
    rand_in_unit_hemisphere_fn(),
    rand_on_unit_hemisphere_fn(),
    perlin_2d_gradient_fn(),
    perlin_2d_sample_fn(),
    perlin_2d_sample_with_gradient_fn(),
    perlin_3d_gradient_fn(),
    perlin_3d_sample_fn(),
  ]
}
