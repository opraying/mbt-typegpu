///|
/// Wave 9B regression tests covering B1–B4 correctness, WGSL/WebGPU spec
/// parity, resource lifecycle, and simulator fixes.

///|
fn w9b_contains(haystack : String, needle : String) -> Unit {
  if !haystack.contains(needle) {
    abort("expected substring '" + needle + "' in:\n" + haystack)
  }
}

///|
test "w9b schema f16 align, disarray aligned size, and uniform nested @size" {
  let f16_pair = @TypeGpu.StructOf("H", [
    ("a", @TypeGpu.Layout::F16),
    ("b", @TypeGpu.Layout::F16),
  ])
  assert_eq(@TypeGpu.align_of(f16_pair, @TypeGpu.AddressSpace::Storage), 2)
  assert_eq(@TypeGpu.size_of(f16_pair, @TypeGpu.AddressSpace::Storage), 4)

  let dis_aligned = @TypeGpu.Layout::DisarrayOf(
    @TypeGpu.Layout::Aligned(16, @TypeGpu.Layout::F32),
    2,
  )
  assert_eq(
    @TypeGpu.pack(
      dis_aligned,
      @TypeGpu.Value::ElemsOf([
        @TypeGpu.Value::ScalarF(1.0),
        @TypeGpu.Value::ScalarF(2.0),
      ]),
      space=@TypeGpu.AddressSpace::Storage,
    ).length(),
    8,
  )
  let dis_unstruct = @TypeGpu.Layout::DisarrayOf(
    @TypeGpu.Layout::UnstructOf([("x", @TypeGpu.Layout::F32)]),
    2,
  )
  assert_eq(@TypeGpu.vertex_layout_for(dis_unstruct).stride, 4U)
  assert_eq(
    @TypeGpu.buffer_size(
      @TypeGpu.Layout::F16,
      space=@TypeGpu.AddressSpace::Storage,
    ),
    4,
  )

  let inner = @TypeGpu.StructOf("Inner", [("x", @TypeGpu.Layout::F32)])
  let outer = @TypeGpu.StructOf("Outer", [
    ("inner", inner),
    ("tail", @TypeGpu.Layout::F32),
  ])
  let wgsl = @TypeGpu.uniform_struct_wgsl("Outer", outer)
  w9b_contains(wgsl, "@align(16) @size(16) inner: Inner,")
}

///|
test "w9b f16 subnormal packing and runtime array unpack on padded empty bytes" {
  // Smallest positive f16 normal is 2^-14 = 1/16384 -> 0x0400.
  let min_norm = @TypeGpu.pack(
    @TypeGpu.Layout::F16,
    @TypeGpu.Value::ScalarF(1.0 / 16384.0),
  )
  assert_eq(min_norm[0].to_int() | (min_norm[1].to_int() << 8), 0x0400)
  // Smallest positive f16 subnormal is 2^-24 -> 0x0001.
  let min_sub = @TypeGpu.pack(
    @TypeGpu.Layout::F16,
    @TypeGpu.Value::ScalarF(1.0 / 16777216.0),
  )
  assert_eq(min_sub[0].to_int() | (min_sub[1].to_int() << 8), 0x0001)
  // Max finite f16 is 65504.0 -> 0x7BFF.
  let max_fin = @TypeGpu.pack(
    @TypeGpu.Layout::F16,
    @TypeGpu.Value::ScalarF(65504.0),
  )
  assert_eq(max_fin[0].to_int() | (max_fin[1].to_int() << 8), 0x7BFF)

  // 4-byte padded empty runtime buffer unpacks safely without OOB abort.
  let rt = @TypeGpu.Layout::RuntimeArrayOf(@TypeGpu.Layout::Vec4f)
  let unpacked = @TypeGpu.unpack(
    rt,
    @TypeGpu.AddressSpace::Storage,
    Bytes::make(4, b'\x00'),
  )
  assert_eq(unpacked, @TypeGpu.Value::ElemsOf([]))
}

///|
test "w9b serial json escape and tinyest literals" {
  assert_eq(@TypeGpu.normalize_number("0b1010"), "10")
  assert_eq(@TypeGpu.normalize_number("0o755"), "493")
  assert_eq(@TypeGpu.normalize_number("42u"), "42")
  assert_eq(@TypeGpu.normalize_number("1.5h"), "1.5")

  // Escapes \b, \f, and control char in JSON, and decodes \uXXXX.
  let lay = @TypeGpu.StructOf("", [
    ("f\u{0008}\u{000c}\u{0001}", @TypeGpu.Layout::F32),
  ])
  let s = @TypeGpu.serialize_schema(lay)
  w9b_contains(s, "\\b")
  w9b_contains(s, "\\f")
  w9b_contains(s, "\\u0001")
  let round = @TypeGpu.deserialize_schema(s)
  assert_eq(round, lay)

  let u_parsed = @TypeGpu.deserialize_schema(
    "{\"\\u0074ype\":\"d\",\"key\":\"\\u006632\"}",
  )
  assert_eq(u_parsed, @TypeGpu.Layout::F32)
}

///|
test "w9b builtins signatures, f16 bitcasts, and constructors" {
  assert_eq(
    @TypeGpu.builtin_sig("identity2").unwrap().ret,
    @TypeGpu.WgslType::Mat2x2f,
  )
  assert_eq(
    @TypeGpu.builtin_sig("identity3").unwrap().ret,
    @TypeGpu.WgslType::Mat3x3f,
  )
  assert_eq(@TypeGpu.builtin_sig("textureStore").unwrap().params.length(), 3)
  assert_eq(
    @TypeGpu.builtin_sig("textureSampleCompareLevel").unwrap().params.length(),
    4,
  )
  assert_eq(@TypeGpu.builtin_sig("textureNumLayers").unwrap().params, [
    @TypeGpu.WgslType::Texture2dArray,
  ])
  assert_eq(@TypeGpu.builtin_sig("textureNumSamples").unwrap().params, [
    @TypeGpu.WgslType::TextureMultisampled2d,
  ])
  assert_eq(
    @TypeGpu.bitcast_wgsl(@TypeGpu.WgslType::Vec2h, @TypeGpu.WgslType::U32),
    Some("bitcast"),
  )
  assert_eq(
    @TypeGpu.bitcast_wgsl(@TypeGpu.WgslType::F16, @TypeGpu.WgslType::F16),
    Some("bitcast"),
  )
  assert_eq(
    @TypeGpu.bitcast_wgsl(@TypeGpu.WgslType::Vec2h, @TypeGpu.WgslType::F16),
    None,
  )
  assert_true(@TypeGpu.is_constructor_name("vec2h"))
  assert_true(@TypeGpu.is_constructor_name("vec3h"))
  assert_true(@TypeGpu.is_constructor_name("vec4h"))
}

///|
test "w9b pipeline depth-only targets, varyings, and vertex formats" {
  let vs_only = @TypeGpu.GpuFn::new(
    "vs_depth",
    params=[{ name: "pos", ty: @TypeGpu.WgslType::Vec4i, }],
    param_attrs=[{ location: Some(0), builtin: None, interpolate: None, }],
    ret=Some(@TypeGpu.WgslType::Vec4f),
    ret_attr=Some("builtin(position)"),
    entry=@TypeGpu.EntryKind::Vertex,
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(@TypeGpu.Expr::Call("vec4f", [@TypeGpu.Expr::Var("pos")])),
      ),
    ]),
  )
  let sf : @gpu.StencilFaceState = {
    compare: @gpu.CompareFunction::Always,
    fail_op: @gpu.StencilOperation::Keep,
    depth_fail_op: @gpu.StencilOperation::Keep,
    pass_op: @gpu.StencilOperation::Keep,
  }
  let depth_desc = @TypeGpu.PipelineDesc::new(vs_only, depth_stencil={
    format: @gpu.TextureFormat::Depth24Plus,
    depth_write_enabled: true,
    depth_compare: @gpu.CompareFunction::Less,
    stencil_front: sf,
    stencil_back: sf,
    stencil_read_mask: 0xFFFFFFFFU,
    stencil_write_mask: 0xFFFFFFFFU,
    depth_bias: 0,
    depth_bias_slope_scale: 0.0,
    depth_bias_clamp: 0.0,
  })
  assert_eq(@TypeGpu.resolve_color_targets(depth_desc).length(), 0)

  // Vertex check runs even when fragment is None.
  let vs_nopos = @TypeGpu.GpuFn::new(
    "vs_nopos",
    ret=Some(@TypeGpu.WgslType::Vec4f),
    ret_attr=Some("location(0)"),
    entry=@TypeGpu.EntryKind::Vertex,
    body=@TypeGpu.Stmt::Block([]),
  )
  match @TypeGpu.check_varyings(vs_nopos, None) {
    Some(msg) => w9b_contains(msg, "@builtin(position)")
    None => abort("expected missing position when fragment=None")
  }

  // Duplicate vertex @location(0) rejected.
  let vs_dup = @TypeGpu.GpuFn::new(
    "vs_dup",
    ret_fields=[
      {
        name: "pos",
        ty: @TypeGpu.WgslType::Vec4f,
        attr: { location: None, builtin: Some("position"), interpolate: None, },
      },
      {
        name: "a",
        ty: @TypeGpu.WgslType::Vec4f,
        attr: { location: Some(0), builtin: None, interpolate: None, },
      },
      {
        name: "b",
        ty: @TypeGpu.WgslType::Vec4f,
        attr: { location: Some(0), builtin: None, interpolate: None, },
      },
    ],
    entry=@TypeGpu.EntryKind::Vertex,
    body=@TypeGpu.Stmt::Block([]),
  )
  match @TypeGpu.check_varyings(vs_dup, None) {
    Some(msg) => w9b_contains(msg, "duplicate")
    None => abort("expected duplicate location rejection")
  }

  // 8/16-bit signed integer vertex format allowed for Vec4i.
  let sint16_layout : @TypeGpu.VertexLayoutInfo = {
    stride: 8U,
    step_mode: @gpu.VertexStepMode::Vertex,
    attribs: [
      {
        buffer_slot: 0U,
        format: @gpu.VertexFormat::Sint16x4,
        offset: 0U,
        shader_location: 0U,
      },
    ],
  }
  assert_eq(@TypeGpu.check_vertex_attribs(vs_only, [sint16_layout]), None)
}

///|
test "w9b wgsl lowering scoping, u suffix, atomicLoad, reserved bitcast, switch default" {
  // u suffix, uppercase E scientific notation, return type from local Let, block scoping
  let f = @TypeGpu.GpuFn::new(
    "f_scope",
    params=[{ name: "flag", ty: @TypeGpu.WgslType::F32, }],
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Let("a", false, @TypeGpu.Expr::Num("1u")),
      @TypeGpu.Stmt::If(
        @TypeGpu.Expr::Var("flag"),
        @TypeGpu.Stmt::Block([
          @TypeGpu.Stmt::Let("a", false, @TypeGpu.Expr::Num("1E-5")),
        ]),
        None,
      ),
      @TypeGpu.Stmt::Return(Some(@TypeGpu.Expr::Var("a"))),
    ]),
  )
  let wgsl = f.to_wgsl()
  w9b_contains(wgsl, "-> u32 {")
  w9b_contains(wgsl, "let a = 1u;")
  w9b_contains(wgsl, "if ((flag != 0.0))")
  w9b_contains(wgsl, "let a = 0.00001;")

  // Switch without None auto-emits default: {}
  let sw = @TypeGpu.GpuFn::new(
    "sw_fn",
    params=[{ name: "k", ty: @TypeGpu.WgslType::I32, }],
    ret=Some(@TypeGpu.WgslType::I32),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Switch(@TypeGpu.Expr::Var("k"), [
        (
          Some(@TypeGpu.Expr::Num("0")),
          @TypeGpu.Stmt::Block([
            @TypeGpu.Stmt::Return(Some(@TypeGpu.Expr::Num("1"))),
          ]),
        ),
      ]),
      @TypeGpu.Stmt::Return(Some(@TypeGpu.Expr::Num("0"))),
    ]),
  )
  w9b_contains(sw.to_wgsl(), "default: {}")

  // Compute uniform self-shadowing, type-changing Let self-shadowing, mixed vec ternary, isCloseTo int
  let shadow_compute = @TypeGpu.GpuFn::new(
    "shadow_c",
    params=[{ name: "x", ty: @TypeGpu.WgslType::F32, }],
    entry=@TypeGpu.EntryKind::Compute(1, 1, 1),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Let(
        "x",
        false,
        @TypeGpu.Expr::Bin(
          @TypeGpu.BinOp::Mul,
          @TypeGpu.Expr::Var("x"),
          @TypeGpu.Expr::Num("2.0"),
        ),
      ),
      @TypeGpu.Stmt::Let("a", false, @TypeGpu.Expr::Num("1")),
      @TypeGpu.Stmt::If(
        @TypeGpu.Expr::Bool(true),
        @TypeGpu.Stmt::Block([
          @TypeGpu.Stmt::Let(
            "a",
            false,
            @TypeGpu.Expr::Bin(
              @TypeGpu.BinOp::Add,
              @TypeGpu.Expr::Var("a"),
              @TypeGpu.Expr::Num("1.0"),
            ),
          ),
        ]),
        None,
      ),
      @TypeGpu.Stmt::Let(
        "mv",
        false,
        @TypeGpu.Expr::Ternary(
          @TypeGpu.Expr::Bool(true),
          @TypeGpu.Expr::Call("vec2i", [@TypeGpu.Expr::Num("1")]),
          @TypeGpu.Expr::Call("vec2u", [@TypeGpu.Expr::Num("2u")]),
        ),
      ),
      @TypeGpu.Stmt::Let(
        "mv2",
        false,
        @TypeGpu.Expr::Bin(
          @TypeGpu.BinOp::Add,
          @TypeGpu.Expr::Var("mv"),
          @TypeGpu.Expr::Num("1u"),
        ),
      ),
      @TypeGpu.Stmt::Let(
        "ic",
        false,
        @TypeGpu.Expr::Call("isCloseTo", [
          @TypeGpu.Expr::Num("1"),
          @TypeGpu.Expr::Num("2"),
        ]),
      ),
    ]),
  )
  let swgsl = shadow_compute.to_wgsl()
  w9b_contains(swgsl, "let x = (shadow_c_u_params.x * 2.0);")
  w9b_contains(swgsl, "let a = (f32(a) + 1.0);")
  w9b_contains(swgsl, "(mv + vec2u(1u, 1u))")
  w9b_contains(swgsl, "(abs(f32(1) - f32(2)) <= 0.01)")

  // Reserved keyword `bitcast`, atomicLoad, and module-wide helper storage write
  // (entry ONLY reads `buf`; only `helper` writes to `buf`)
  let helper = @TypeGpu.GpuFn::new(
    "filter",
    params=[{ name: "bitcast", ty: @TypeGpu.WgslType::U32, }],
    ret=Some(@TypeGpu.WgslType::U32),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Assign(
        @TypeGpu.Expr::Index(@TypeGpu.Expr::Var("buf"), @TypeGpu.Expr::Num("0")),
        "=",
        @TypeGpu.Expr::Var("bitcast"),
      ),
      @TypeGpu.Stmt::Return(Some(@TypeGpu.Expr::Var("bitcast"))),
    ]),
  )
  let entry = @TypeGpu.GpuFn::new(
    "main_entry",
    params=[],
    storage=[("buf", @TypeGpu.WgslType::U32)],
    entry=@TypeGpu.EntryKind::Compute(1, 1, 1),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Let(
        "r",
        false,
        @TypeGpu.Expr::Call("filter", [@TypeGpu.Expr::Num("7u")]),
      ),
      @TypeGpu.Stmt::Let(
        "cur",
        false,
        @TypeGpu.Expr::Index(@TypeGpu.Expr::Var("buf"), @TypeGpu.Expr::Num("0")),
      ),
    ]),
  )
  let mwgsl = @TypeGpu.lower_module([entry, helper])
  w9b_contains(mwgsl, "var<storage, read_write> buf: array<u32>;")
  w9b_contains(mwgsl, "fn filter_(bitcast_: u32) -> u32")
  w9b_contains(mwgsl, "filter_(7u)")

  // atomicLoad forces var<storage, read_write>
  let at_load_fn = @TypeGpu.GpuFn::new(
    "at_load",
    params=[],
    storage=[("abuf", @TypeGpu.WgslType::AtomicU32)],
    entry=@TypeGpu.EntryKind::Compute(1, 1, 1),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Let(
        "v",
        false,
        @TypeGpu.Expr::Call("atomicLoad", [
          @TypeGpu.Expr::Index(
            @TypeGpu.Expr::Var("abuf"),
            @TypeGpu.Expr::Num("0"),
          ),
        ]),
      ),
    ]),
  )
  w9b_contains(
    at_load_fn.to_wgsl(),
    "var<storage, read_write> abuf: array<atomic<u32>>;",
  )
}

///|
test "w9b simulate non-square matrices, O(1) frexp, snorm clamp, scoping, and bitcast" {
  // 2x3 * 3x2 matrix multiply (col-major: MatF(cols, rows, elems))
  let a = @TypeGpu.SimValue::MatF(3, 2, [1.0, 4.0, 2.0, 5.0, 3.0, 6.0])
  let b = @TypeGpu.SimValue::MatF(2, 3, [7.0, 9.0, 11.0, 8.0, 10.0, 12.0])
  let mm = @TypeGpu.GpuFn::new(
    "mm",
    params=[
      { name: "a", ty: @TypeGpu.WgslType::Mat4f, },
      { name: "b", ty: @TypeGpu.WgslType::Mat4f, },
    ],
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Call("std.mul", [
            @TypeGpu.Expr::Var("a"),
            @TypeGpu.Expr::Var("b"),
          ]),
        ),
      ),
    ]),
  )
  // Pass directly through BinOp since Matrix params coerce to 4x4 if typed Mat4f;
  // use std.mul with externals instead to keep 3x2 / 2x3 dimensions intact.
  ignore(mm)
  let mm_ext = @TypeGpu.GpuFn::new(
    "mm_ext",
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Call("std.mul", [
            @TypeGpu.Expr::Var("ma"),
            @TypeGpu.Expr::Var("mb"),
          ]),
        ),
      ),
    ]),
  )
  let mm_res = @TypeGpu.simulate(mm_ext, [], externals={ "ma": a, "mb": b })
  assert_eq(mm_res, @TypeGpu.SimValue::MatF(2, 2, [58.0, 139.0, 64.0, 154.0]))

  // snorm clamping & insertBits edge cases & bitcast_u32
  let pack_fn = @TypeGpu.GpuFn::new(
    "pack_checks",
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Let(
        "s8",
        false,
        @TypeGpu.Expr::Call("unpack4x8snorm", [@TypeGpu.Expr::Num("0x80u")]),
      ),
      @TypeGpu.Stmt::Let(
        "s16",
        false,
        @TypeGpu.Expr::Call("unpack2x16snorm", [@TypeGpu.Expr::Num("0x8000u")]),
      ),
      @TypeGpu.Stmt::Let(
        "ib",
        false,
        @TypeGpu.Expr::Call("insertBits", [
          @TypeGpu.Expr::Num("0x1234u"),
          @TypeGpu.Expr::Num("0xFFFFu"),
          @TypeGpu.Expr::Num("32u"),
          @TypeGpu.Expr::Num("8u"),
        ]),
      ),
      @TypeGpu.Stmt::Let(
        "ok8",
        false,
        @TypeGpu.Expr::Call("isCloseTo", [
          @TypeGpu.Expr::Member(@TypeGpu.Expr::Var("s8"), "x"),
          @TypeGpu.Expr::Num("-1.0"),
        ]),
      ),
      @TypeGpu.Stmt::Let(
        "ok16",
        false,
        @TypeGpu.Expr::Call("isCloseTo", [
          @TypeGpu.Expr::Member(@TypeGpu.Expr::Var("s16"), "x"),
          @TypeGpu.Expr::Num("-1.0"),
        ]),
      ),
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Ternary(
            @TypeGpu.Expr::Log(
              @TypeGpu.LogOp::And,
              @TypeGpu.Expr::Var("ok8"),
              @TypeGpu.Expr::Var("ok16"),
            ),
            @TypeGpu.Expr::Var("ib"),
            @TypeGpu.Expr::Num("0u"),
          ),
        ),
      ),
    ]),
  )
  assert_eq(@TypeGpu.simulate(pack_fn, []), @TypeGpu.SimValue::UInt(0x1234U))

  // Block scoping preserves outer mutation and restores shadowed locals
  let scope_fn = @TypeGpu.GpuFn::new(
    "scope_sim",
    ret=Some(@TypeGpu.WgslType::U32),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Let("x", true, @TypeGpu.Expr::Num("10u")),
      @TypeGpu.Stmt::If(
        @TypeGpu.Expr::Bool(true),
        @TypeGpu.Stmt::Block([
          @TypeGpu.Stmt::Assign(
            @TypeGpu.Expr::Var("x"),
            "+=",
            @TypeGpu.Expr::Num("5"),
          ),
          @TypeGpu.Stmt::Let("x", false, @TypeGpu.Expr::Num("999u")),
        ]),
        None,
      ),
      @TypeGpu.Stmt::Return(Some(@TypeGpu.Expr::Var("x"))),
    ]),
  )
  assert_eq(@TypeGpu.simulate(scope_fn, []), @TypeGpu.SimValue::UInt(15U))

  // frexp O(1) including subnormal and bitcast_f32/bitcast_u32
  let fx_fn = @TypeGpu.GpuFn::new(
    "fx",
    params=[{ name: "x", ty: @TypeGpu.WgslType::F32, }],
    ret=Some(@TypeGpu.WgslType::Vec2f),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Let(
        "f",
        false,
        @TypeGpu.Expr::Call("frexp", [@TypeGpu.Expr::Var("x")]),
      ),
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Call("vec2f", [
            @TypeGpu.Expr::Member(
              @TypeGpu.Expr::Call("frexp", [@TypeGpu.Expr::Var("x")]),
              "mantissa",
            ),
            @TypeGpu.Expr::Member(
              @TypeGpu.Expr::Call("frexp", [@TypeGpu.Expr::Var("x")]),
              "exp",
            ),
          ]),
        ),
      ),
    ]),
  )
  // Pass Scalar directly without Fn param clamping? Wait: params coerce to F32! Use Double subnormal via Var external.
  ignore(fx_fn)
  let fx_ext = @TypeGpu.GpuFn::new(
    "fx_ext",
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Call("vec2f", [
            @TypeGpu.Expr::Member(
              @TypeGpu.Expr::Call("frexp", [@TypeGpu.Expr::Var("xv")]),
              "mantissa",
            ),
            @TypeGpu.Expr::Member(
              @TypeGpu.Expr::Call("frexp", [@TypeGpu.Expr::Var("xv")]),
              "exp",
            ),
          ]),
        ),
      ),
    ]),
  )
  assert_eq(
    @TypeGpu.simulate(fx_ext, [], externals={
      "xv": @TypeGpu.SimValue::Scalar(-8.0),
    }),
    @TypeGpu.SimValue::VecF([-0.5, 4.0]),
  )
  // Smallest positive Double subnormal 2^-1074: mantissa=0.5, exp=-1073
  let min_subnormal = 1UL.reinterpret_as_double()
  assert_eq(
    @TypeGpu.simulate(fx_ext, [], externals={
      "xv": @TypeGpu.SimValue::Scalar(min_subnormal),
    }),
    @TypeGpu.SimValue::VecF([0.5, -1073.0]),
  )

  // isCloseTo with NaN returns false (matching WGSL `abs(a - b) <= prec`)
  let nan_close = @TypeGpu.GpuFn::new(
    "nan_close",
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Call("isCloseTo", [
            @TypeGpu.Expr::Var("nv"),
            @TypeGpu.Expr::Num("0.0"),
          ]),
        ),
      ),
    ]),
  )
  assert_eq(
    @TypeGpu.simulate(nan_close, [], externals={
      "nv": @TypeGpu.SimValue::Scalar(0.0 / 0.0),
    }),
    @TypeGpu.SimValue::Bool(false),
  )

  let bc_fn = @TypeGpu.GpuFn::new(
    "bc",
    params=[{ name: "u", ty: @TypeGpu.WgslType::U32, }],
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(@TypeGpu.Expr::Call("bitcast_f32", [@TypeGpu.Expr::Var("u")])),
      ),
    ]),
  )
  assert_eq(
    @TypeGpu.simulate(bc_fn, [@TypeGpu.SimValue::UInt(0x3F800000U)]),
    @TypeGpu.SimValue::Scalar(1.0),
  )
}

///|
test "wave9c1: Member frexp/modf preserves vector type before $ and fallback" {
  let f = @TypeGpu.GpuFn::new(
    "frexp_modf_member_ty",
    params=[{ name: "v", ty: @TypeGpu.WgslType::Vec3f, }],
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Let(
        "s",
        false,
        @TypeGpu.Expr::Bin(
          @TypeGpu.BinOp::Add,
          @TypeGpu.Expr::Member(
            @TypeGpu.Expr::Call("frexp", [@TypeGpu.Expr::Var("v")]),
            "$",
          ),
          @TypeGpu.Expr::Var("v"),
        ),
      ),
      @TypeGpu.Stmt::Let(
        "a",
        false,
        @TypeGpu.Expr::Member(
          @TypeGpu.Expr::Call("modf", [@TypeGpu.Expr::Var("v")]),
          "other",
        ),
      ),
      @TypeGpu.Stmt::Let(
        "b",
        false,
        @TypeGpu.Expr::Bin(
          @TypeGpu.BinOp::Add,
          @TypeGpu.Expr::Var("a"),
          @TypeGpu.Expr::Var("v"),
        ),
      ),
    ]),
  )
  let wgsl = f.to_wgsl()
  w9b_contains(wgsl, "let s = (frexp(v) + v);")
  w9b_contains(wgsl, "let b = (a + v);")
}
