///|
/// Core-types wave tests (hand-built `GpuFn`s): the appended
/// `WgslType` variants and their WGSL names, bool-vector
/// comparison typing + `select` emission, `frexp`/`modf`
/// struct-member lowering, method-style calls, `bitcast_<target>`
/// emission, atomic result typing, and texture call typing.
/// All goldens are exact WGSL text from the public
/// `GpuFn::to_wgsl` surface.

///|
test "core types: new WgslType variants emit their WGSL names" {
  let f = @TypeGpu.GpuFn::new(
    "alltypes",
    params=[
      { name: "h", ty: @TypeGpu.WgslType::F16, },
      { name: "v2h", ty: @TypeGpu.WgslType::Vec2h, },
      { name: "v3h", ty: @TypeGpu.WgslType::Vec3h, },
      { name: "v4h", ty: @TypeGpu.WgslType::Vec4h, },
      { name: "v2b", ty: @TypeGpu.WgslType::Vec2b, },
      { name: "v3b", ty: @TypeGpu.WgslType::Vec3b, },
      { name: "v4b", ty: @TypeGpu.WgslType::Vec4b, },
      { name: "m22", ty: @TypeGpu.WgslType::Mat2x2f, },
      { name: "m33", ty: @TypeGpu.WgslType::Mat3x3f, },
      { name: "au", ty: @TypeGpu.WgslType::AtomicU32, },
      { name: "ai", ty: @TypeGpu.WgslType::AtomicI32, },
      { name: "t2", ty: @TypeGpu.WgslType::Texture2d, },
      { name: "t2a", ty: @TypeGpu.WgslType::Texture2dArray, },
      { name: "t3", ty: @TypeGpu.WgslType::Texture3d, },
      { name: "tc", ty: @TypeGpu.WgslType::TextureCube, },
      { name: "td", ty: @TypeGpu.WgslType::TextureDepth2d, },
      { name: "tm", ty: @TypeGpu.WgslType::TextureMultisampled2d, },
      {
        name: "st",
        ty: @TypeGpu.WgslType::StorageTexture2d("rgba8unorm", "write"),
      },
      { name: "s", ty: @TypeGpu.WgslType::SamplerT, },
      { name: "cs", ty: @TypeGpu.WgslType::ComparisonSamplerT, },
    ],
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::ExprStmt(@TypeGpu.Expr::Num("0.0")),
    ]),
  )
  assert_eq(
    f.to_wgsl(),
    "enable f16;\nfn alltypes(h: f16, v2h: vec2h, v3h: vec3h, v4h: vec4h, v2b: vec2b, v3b: vec3b, v4b: vec4b, m22: mat2x2f, m33: mat3x3f, au: atomic<u32>, ai: atomic<i32>, t2: texture_2d<f32>, t2a: texture_2d_array<f32>, t3: texture_3d<f32>, tc: texture_cube<f32>, td: texture_depth_2d, tm: texture_multisampled_2d<f32>, st: texture_storage_2d<rgba8unorm, write>, s: sampler, cs: sampler_comparison) {\n  0.0;\n}\n",
  )
}

///|
test "core types: vec comparison types as vecNb and feeds select directly" {
  let f = @TypeGpu.GpuFn::new(
    "pick3",
    params=[
      { name: "a", ty: @TypeGpu.WgslType::Vec3f, },
      { name: "b", ty: @TypeGpu.WgslType::Vec3f, },
    ],
    ret=Some(@TypeGpu.WgslType::Vec3f),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Let(
        "m",
        false,
        @TypeGpu.Expr::Bin(
          @TypeGpu.BinOp::GtEq,
          @TypeGpu.Expr::Var("a"),
          @TypeGpu.Expr::Var("b"),
        ),
      ),
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Ternary(
            @TypeGpu.Expr::Var("m"),
            @TypeGpu.Expr::Var("a"),
            @TypeGpu.Expr::Var("b"),
          ),
        ),
      ),
    ]),
  )
  assert_eq(
    f.to_wgsl(),
    "fn pick3(a: vec3f, b: vec3f) -> vec3f {\n  let m = (a >= b);\n  return select(b, a, m);\n}\n",
  )
}

///|
test "core types: scalar comparison still types as bool" {
  let f = @TypeGpu.GpuFn::new(
    "spick",
    params=[
      { name: "x", ty: @TypeGpu.WgslType::F32, },
      { name: "y", ty: @TypeGpu.WgslType::F32, },
    ],
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Let(
        "c",
        false,
        @TypeGpu.Expr::Bin(
          @TypeGpu.BinOp::Lt,
          @TypeGpu.Expr::Var("x"),
          @TypeGpu.Expr::Var("y"),
        ),
      ),
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Ternary(
            @TypeGpu.Expr::Var("c"),
            @TypeGpu.Expr::Num("1.0"),
            @TypeGpu.Expr::Num("0.0"),
          ),
        ),
      ),
    ]),
  )
  assert_eq(
    f.to_wgsl(),
    "fn spick(x: f32, y: f32) -> f32 {\n  let c = (x < y);\n  return select(0.0, 1.0, c);\n}\n",
  )
}

///|
test "core types: frexp mantissa keeps operand type, exp is i32" {
  let f = @TypeGpu.GpuFn::new(
    "fx",
    params=[{ name: "x", ty: @TypeGpu.WgslType::F32, }],
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Let(
        "m",
        false,
        @TypeGpu.Expr::Member(
          @TypeGpu.Expr::Call("frexp", [@TypeGpu.Expr::Var("x")]),
          "mantissa",
        ),
      ),
      @TypeGpu.Stmt::Let(
        "e",
        false,
        @TypeGpu.Expr::Member(
          @TypeGpu.Expr::Call("frexp", [@TypeGpu.Expr::Var("x")]),
          "exp",
        ),
      ),
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Bin(
            @TypeGpu.BinOp::Add,
            @TypeGpu.Expr::Var("m"),
            @TypeGpu.Expr::Var("e"),
          ),
        ),
      ),
    ]),
    externals={ "frexp": @TypeGpu.External::FnRef("frexp") },
  )
  // `f32(e)` in the sum proves `e` was typed `i32`, not `f32`.
  assert_eq(
    f.to_wgsl(),
    "fn fx(x: f32) -> f32 {\n  let m = frexp(x).fract;\n  let e = frexp(x).exp;\n  return (m + f32(e));\n}\n",
  )
}

///|
test "core types: modf fract/whole lower to fract/trunc" {
  let f = @TypeGpu.GpuFn::new(
    "mf",
    params=[{ name: "v", ty: @TypeGpu.WgslType::Vec2f, }],
    ret=Some(@TypeGpu.WgslType::Vec2f),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Let(
        "fr",
        false,
        @TypeGpu.Expr::Member(
          @TypeGpu.Expr::Call("modf", [@TypeGpu.Expr::Var("v")]),
          "fract",
        ),
      ),
      @TypeGpu.Stmt::Let(
        "wh",
        false,
        @TypeGpu.Expr::Member(
          @TypeGpu.Expr::Call("modf", [@TypeGpu.Expr::Var("v")]),
          "whole",
        ),
      ),
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Bin(
            @TypeGpu.BinOp::Add,
            @TypeGpu.Expr::Var("fr"),
            @TypeGpu.Expr::Var("wh"),
          ),
        ),
      ),
    ]),
    externals={ "modf": @TypeGpu.External::FnRef("modf") },
  )
  assert_eq(
    f.to_wgsl(),
    "fn mf(v: vec2f) -> vec2f {\n  let fr = modf(v).fract;\n  let wh = modf(v).whole;\n  return (fr + wh);\n}\n",
  )
}

///|
test "core types: method calls lower receiver-first; std/legacy paths intact" {
  let abs_f = @TypeGpu.GpuFn::new(
    "ma",
    params=[{ name: "x", ty: @TypeGpu.WgslType::F32, }],
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(Some(@TypeGpu.Expr::Call("x.abs", []))),
    ]),
  )
  assert_eq(abs_f.to_wgsl(), "fn ma(x: f32) -> f32 {\n  return abs(x);\n}\n")
  let nested = @TypeGpu.GpuFn::new(
    "ma2",
    params=[{ name: "o", ty: @TypeGpu.WgslType::Vec4f, }],
    ret=Some(@TypeGpu.WgslType::Vec2f),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(Some(@TypeGpu.Expr::Call("o.xy.abs", []))),
    ]),
  )
  assert_eq(
    nested.to_wgsl(),
    "fn ma2(o: vec4f) -> vec2f {\n  return abs(o.xy);\n}\n",
  )
  let clamp_f = @TypeGpu.GpuFn::new(
    "mc",
    params=[{ name: "x", ty: @TypeGpu.WgslType::F32, }],
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Call("x.clamp", [
            @TypeGpu.Expr::Num("0.0"),
            @TypeGpu.Expr::Num("1.0"),
          ]),
        ),
      ),
    ]),
  )
  assert_eq(
    clamp_f.to_wgsl(),
    "fn mc(x: f32) -> f32 {\n  return clamp(x, 0.0, 1.0);\n}\n",
  )
  let std_f = @TypeGpu.GpuFn::new(
    "ms",
    params=[{ name: "x", ty: @TypeGpu.WgslType::F32, }],
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Let(
        "s",
        false,
        @TypeGpu.Expr::Call("std.sin", [@TypeGpu.Expr::Var("x")]),
      ),
      @TypeGpu.Stmt::Return(Some(@TypeGpu.Expr::Var("s"))),
    ]),
  )
  assert_eq(
    std_f.to_wgsl(),
    "fn ms(x: f32) -> f32 {\n  let s = sin(x);\n  return s;\n}\n",
  )
  let legacy = @TypeGpu.GpuFn::new(
    "md",
    params=[
      { name: "a", ty: @TypeGpu.WgslType::F32, },
      { name: "b", ty: @TypeGpu.WgslType::F32, },
    ],
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Call("obj.mod", [
            @TypeGpu.Expr::Var("a"),
            @TypeGpu.Expr::Var("b"),
          ]),
        ),
      ),
    ]),
  )
  assert_eq(
    legacy.to_wgsl(),
    "fn md(a: f32, b: f32) -> f32 {\n  return obj_mod(a, b);\n}\n",
  )
}

///|
test "core types: bitcast_<target> and camel aliases emit bitcast<target>" {
  let f32_f = @TypeGpu.GpuFn::new(
    "bc1",
    params=[{ name: "u", ty: @TypeGpu.WgslType::U32, }],
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(@TypeGpu.Expr::Call("bitcast_f32", [@TypeGpu.Expr::Var("u")])),
      ),
    ]),
    externals={ "bitcast_f32": @TypeGpu.External::FnRef("bitcast_f32") },
  )
  assert_eq(
    f32_f.to_wgsl(),
    "fn bc1(u: u32) -> f32 {\n  return bitcast<f32>(u);\n}\n",
  )
  let vec_f = @TypeGpu.GpuFn::new(
    "bc2",
    params=[{ name: "v", ty: @TypeGpu.WgslType::Vec2f, }],
    ret=Some(@TypeGpu.WgslType::Vec2u),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(@TypeGpu.Expr::Call("bitcast_vec2u", [@TypeGpu.Expr::Var("v")])),
      ),
    ]),
  )
  assert_eq(
    vec_f.to_wgsl(),
    "fn bc2(v: vec2f) -> vec2u {\n  return bitcast<vec2u>(v);\n}\n",
  )
  let camel = @TypeGpu.GpuFn::new(
    "bc3",
    params=[{ name: "u", ty: @TypeGpu.WgslType::U32, }],
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(@TypeGpu.Expr::Call("bitcastU32toF32", [@TypeGpu.Expr::Var("u")])),
      ),
    ]),
  )
  assert_eq(
    camel.to_wgsl(),
    "fn bc3(u: u32) -> f32 {\n  return bitcast<f32>(u);\n}\n",
  )
}

///|
test "core types: atomicAdd result takes the pointee element type" {
  let f = @TypeGpu.GpuFn::new(
    "aa",
    params=[
      { name: "c", ty: @TypeGpu.WgslType::AtomicI32, },
      { name: "d", ty: @TypeGpu.WgslType::I32, },
      { name: "x", ty: @TypeGpu.WgslType::F32, },
    ],
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Let(
        "old",
        false,
        @TypeGpu.Expr::Call("atomicAdd", [
          @TypeGpu.Expr::Var("c"),
          @TypeGpu.Expr::Var("d"),
        ]),
      ),
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Bin(
            @TypeGpu.BinOp::Add,
            @TypeGpu.Expr::Var("old"),
            @TypeGpu.Expr::Var("x"),
          ),
        ),
      ),
    ]),
  )
  // `f32(old)` in the sum proves `old` was typed `i32` (the
  // `AtomicI32` element type), not the `f32` fallback.
  assert_eq(
    f.to_wgsl(),
    "fn aa(c: atomic<i32>, d: i32, x: f32) -> f32 {\n  let old = atomicAdd(&(c), d);\n  return (f32(old) + x);\n}\n",
  )
  let store_f = @TypeGpu.GpuFn::new(
    "ast",
    params=[
      { name: "c", ty: @TypeGpu.WgslType::AtomicU32, },
      { name: "v", ty: @TypeGpu.WgslType::U32, },
    ],
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::ExprStmt(
        @TypeGpu.Expr::Call("atomicStore", [
          @TypeGpu.Expr::Var("c"),
          @TypeGpu.Expr::Var("v"),
        ]),
      ),
    ]),
  )
  assert_eq(
    store_f.to_wgsl(),
    "fn ast(c: atomic<u32>, v: u32) {\n  atomicStore(&(c), v);\n}\n",
  )
}

///|
test "core types: textureDimensions on Texture3d types as vec3u (u32 components)" {
  let f = @TypeGpu.GpuFn::new(
    "td",
    params=[{ name: "tex", ty: @TypeGpu.WgslType::Texture3d, }],
    ret=Some(@TypeGpu.WgslType::U32),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Let(
        "d",
        false,
        @TypeGpu.Expr::Call("textureDimensions", [@TypeGpu.Expr::Var("tex")]),
      ),
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Bin(
            @TypeGpu.BinOp::Add,
            @TypeGpu.Expr::Member(@TypeGpu.Expr::Var("d"), "x"),
            @TypeGpu.Expr::Num("1"),
          ),
        ),
      ),
    ]),
  )
  // `u32(1)` in the sum proves `d.x` was typed `u32` (vec3u
  // component), not the `f32` fallback.
  assert_eq(
    f.to_wgsl(),
    "fn td(tex: texture_3d<f32>) -> u32 {\n  let d = textureDimensions(tex);\n  return (d.x + u32(1));\n}\n",
  )
}

///|
test "core types: textureSampleCompare on a depth texture types as f32" {
  let f = @TypeGpu.GpuFn::new(
    "tsc",
    params=[
      { name: "dt", ty: @TypeGpu.WgslType::TextureDepth2d, },
      { name: "samp", ty: @TypeGpu.WgslType::ComparisonSamplerT, },
      { name: "uv", ty: @TypeGpu.WgslType::Vec2f, },
      { name: "cmp", ty: @TypeGpu.WgslType::F32, },
    ],
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Let(
        "c",
        false,
        @TypeGpu.Expr::Call("textureSampleCompare", [
          @TypeGpu.Expr::Var("dt"),
          @TypeGpu.Expr::Var("samp"),
          @TypeGpu.Expr::Var("uv"),
          @TypeGpu.Expr::Var("cmp"),
        ]),
      ),
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Bin(
            @TypeGpu.BinOp::Add,
            @TypeGpu.Expr::Var("c"),
            @TypeGpu.Expr::Num("0.5"),
          ),
        ),
      ),
    ]),
  )
  assert_eq(
    f.to_wgsl(),
    "fn tsc(dt: texture_depth_2d, samp: sampler_comparison, uv: vec2f, cmp: f32) -> f32 {\n  let c = textureSampleCompare(dt, samp, uv, cmp);\n  return (c + 0.5);\n}\n",
  )
}

///|
test "core types: swizzles on vecNh/vecNb/vecNu keep the component family" {
  let f = @TypeGpu.GpuFn::new(
    "sw",
    params=[
      { name: "v", ty: @TypeGpu.WgslType::Vec3h, },
      { name: "w", ty: @TypeGpu.WgslType::Vec4b, },
    ],
    ret=Some(@TypeGpu.WgslType::Vec2h),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Let(
        "a",
        false,
        @TypeGpu.Expr::Member(@TypeGpu.Expr::Var("v"), "xy"),
      ),
      @TypeGpu.Stmt::Let(
        "b",
        false,
        @TypeGpu.Expr::Member(@TypeGpu.Expr::Var("w"), "xz"),
      ),
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Ternary(
            @TypeGpu.Expr::Var("b"),
            @TypeGpu.Expr::Var("a"),
            @TypeGpu.Expr::Var("a"),
          ),
        ),
      ),
    ]),
  )
  // `select(a, a, b)` with no splat-compare proves `b` typed vec2b.
  assert_eq(
    f.to_wgsl(),
    "enable f16;\nfn sw(v: vec3h, w: vec4b) -> vec2h {\n  let a = v.xy;\n  let b = w.xz;\n  return select(a, a, b);\n}\n",
  )
  let u_f = @TypeGpu.GpuFn::new(
    "swu",
    params=[{ name: "u", ty: @TypeGpu.WgslType::Vec3u, }],
    ret=Some(@TypeGpu.WgslType::U32),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Let(
        "x",
        false,
        @TypeGpu.Expr::Member(@TypeGpu.Expr::Var("u"), "y"),
      ),
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Bin(
            @TypeGpu.BinOp::Add,
            @TypeGpu.Expr::Var("x"),
            @TypeGpu.Expr::Num("1"),
          ),
        ),
      ),
    ]),
  )
  // `u32(1)` proves the vec3u single-component swizzle typed `u32`.
  assert_eq(
    u_f.to_wgsl(),
    "fn swu(u: vec3u) -> u32 {\n  let x = u.y;\n  return (x + u32(1));\n}\n",
  )
  let h_f = @TypeGpu.GpuFn::new(
    "hf",
    params=[
      { name: "v", ty: @TypeGpu.WgslType::Vec2h, },
      { name: "f", ty: @TypeGpu.WgslType::F32, },
    ],
    ret=Some(@TypeGpu.WgslType::F16),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Let(
        "x",
        true,
        @TypeGpu.Expr::Member(@TypeGpu.Expr::Var("v"), "x"),
      ),
      @TypeGpu.Stmt::Assign(
        @TypeGpu.Expr::Var("x"),
        "=",
        @TypeGpu.Expr::Var("f"),
      ),
      @TypeGpu.Stmt::Return(Some(@TypeGpu.Expr::Var("x"))),
    ]),
  )
  // `f16(f)` on assignment proves the vec2h component typed `f16`.
  assert_eq(
    h_f.to_wgsl(),
    "enable f16;\nfn hf(v: vec2h, f: f32) -> f16 {\n  var x = v.x;\n  x = f16(f);\n  return x;\n}\n",
  )
}
