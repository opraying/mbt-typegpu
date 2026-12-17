///|
/// Milestone 4 Step 1 tests: Simulator v2 (`VecB`, relational vec ops, `select`,
/// `all`/`any`, `MatF` column indexing, all atomic ops + `atomicStoreMax`/`Min`,
/// `TextureData` load/store/dimensions, `discard()` control flow) and
/// `TypeGpu/common.mbt` SoA/AoS helpers.

///|
test "m4 sim v2: VecB relational ops, constructors, all/any, componentwise select, MatF index" {
  let f = @TypeGpu.GpuFn::new(
    "vecb_ops",
    params=[
      { name: "a", ty: @TypeGpu.WgslType::Vec4f, },
      { name: "b", ty: @TypeGpu.WgslType::Vec4f, },
    ],
    ret=Some(@TypeGpu.WgslType::Vec4f),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Let(
        "mask",
        false,
        @TypeGpu.Expr::Bin(
          @TypeGpu.BinOp::Lt,
          @TypeGpu.Expr::Var("a"),
          @TypeGpu.Expr::Var("b"),
        ),
      ),
      @TypeGpu.Stmt::Let(
        "has_any",
        false,
        @TypeGpu.Expr::Call("any", [@TypeGpu.Expr::Var("mask")]),
      ),
      @TypeGpu.Stmt::Let(
        "has_all",
        false,
        @TypeGpu.Expr::Call("all", [@TypeGpu.Expr::Var("mask")]),
      ),
      @TypeGpu.Stmt::If(
        @TypeGpu.Expr::Log(
          @TypeGpu.LogOp::Or,
          @TypeGpu.Expr::Un(@TypeGpu.UnOp::Not, @TypeGpu.Expr::Var("has_any")),
          @TypeGpu.Expr::Var("has_all"),
        ),
        @TypeGpu.Stmt::Block([
          @TypeGpu.Stmt::Return(
            Some(@TypeGpu.Expr::Call("vec4f", [@TypeGpu.Expr::Num("-1.0")])),
          ),
        ]),
        None,
      ),
      @TypeGpu.Stmt::Let(
        "explicit_mask",
        false,
        @TypeGpu.Expr::Call("vec4b", [
          @TypeGpu.Expr::Member(@TypeGpu.Expr::Var("mask"), "x"),
          @TypeGpu.Expr::Bool(false),
          @TypeGpu.Expr::Member(@TypeGpu.Expr::Var("mask"), "z"),
          @TypeGpu.Expr::Bool(true),
        ]),
      ),
      @TypeGpu.Stmt::Let(
        "comb",
        false,
        @TypeGpu.Expr::Bin(
          @TypeGpu.BinOp::BitAnd,
          @TypeGpu.Expr::Var("mask"),
          @TypeGpu.Expr::Var("explicit_mask"),
        ),
      ),
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Call("select", [
            @TypeGpu.Expr::Var("a"),
            @TypeGpu.Expr::Var("b"),
            @TypeGpu.Expr::Var("comb"),
          ]),
        ),
      ),
    ]),
  )
  // a = [1, 5, 2, 10], b = [2, 3, 4, 20]
  // mask = [true, false, true, true] -> any=true, all=false
  // explicit_mask = [true, false, true, true]
  // comb = [true, false, true, true] -> picked = [2, 5, 4, 20]
  let out = @TypeGpu.simulate(f, [
    @TypeGpu.SimValue::VecF([1.0, 5.0, 2.0, 10.0]),
    @TypeGpu.SimValue::VecF([2.0, 3.0, 4.0, 20.0]),
  ])
  assert_eq(out, @TypeGpu.SimValue::VecF([2.0, 5.0, 4.0, 20.0]))

  // MatF column indexing (including non-square 2x3 matrix)
  let mf = @TypeGpu.GpuFn::new(
    "mat_col",
    params=[{ name: "idx", ty: @TypeGpu.WgslType::I32, }],
    ret=Some(@TypeGpu.WgslType::Vec3f),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Let(
        "m",
        false,
        @TypeGpu.Expr::Call("mat2x3f", [
          @TypeGpu.Expr::Num("1.0"),
          @TypeGpu.Expr::Num("2.0"),
          @TypeGpu.Expr::Num("3.0"),
          @TypeGpu.Expr::Num("4.0"),
          @TypeGpu.Expr::Num("5.0"),
          @TypeGpu.Expr::Num("6.0"),
        ]),
      ),
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Index(
            @TypeGpu.Expr::Var("m"),
            @TypeGpu.Expr::Var("idx"),
          ),
        ),
      ),
    ]),
  )
  assert_eq(
    @TypeGpu.simulate(mf, [@TypeGpu.SimValue::Int(1)]),
    @TypeGpu.SimValue::VecF([4.0, 5.0, 6.0]),
  )
}

///|
test "m4 sim v2 & builtins: atomics incl atomicStoreMax/Min, TextureData, and discard" {
  // Verify atomicStoreMax & atomicStoreMin registered & lowered cleanly
  assert_eq(
    @TypeGpu.builtin_sig("atomicStoreMax").map(fn(s) { s.wgsl }),
    Some("atomicStoreMax"),
  )
  assert_eq(
    @TypeGpu.builtin_sig("atomicStoreMin").map(fn(s) { s.wgsl }),
    Some("atomicStoreMin"),
  )

  let atomic_fn = @TypeGpu.GpuFn::new(
    "atomics",
    ret=Some(@TypeGpu.WgslType::U32),
    storage=[
      ("slots", @TypeGpu.WgslType::AtomicU32),
      ("pair64", @TypeGpu.WgslType::AtomicVec2u),
    ],
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::ExprStmt(
        @TypeGpu.Expr::Call("atomicStore", [
          @TypeGpu.Expr::Index(
            @TypeGpu.Expr::Var("slots"),
            @TypeGpu.Expr::Num("0u"),
          ),
          @TypeGpu.Expr::Num("10u"),
        ]),
      ),
      @TypeGpu.Stmt::Let(
        "old_add",
        false,
        @TypeGpu.Expr::Call("atomicAdd", [
          @TypeGpu.Expr::Index(
            @TypeGpu.Expr::Var("slots"),
            @TypeGpu.Expr::Num("0u"),
          ),
          @TypeGpu.Expr::Num("5u"),
        ]),
      ),
      @TypeGpu.Stmt::Let(
        "old_sub",
        false,
        @TypeGpu.Expr::Call("atomicSub", [
          @TypeGpu.Expr::Index(
            @TypeGpu.Expr::Var("slots"),
            @TypeGpu.Expr::Num("0u"),
          ),
          @TypeGpu.Expr::Num("3u"),
        ]),
      ),
      @TypeGpu.Stmt::ExprStmt(
        @TypeGpu.Expr::Call("atomicMax", [
          @TypeGpu.Expr::Index(
            @TypeGpu.Expr::Var("slots"),
            @TypeGpu.Expr::Num("0u"),
          ),
          @TypeGpu.Expr::Num("20u"),
        ]),
      ),
      @TypeGpu.Stmt::ExprStmt(
        @TypeGpu.Expr::Call("atomicMin", [
          @TypeGpu.Expr::Index(
            @TypeGpu.Expr::Var("slots"),
            @TypeGpu.Expr::Num("0u"),
          ),
          @TypeGpu.Expr::Num("14u"),
        ]),
      ),
      @TypeGpu.Stmt::ExprStmt(
        @TypeGpu.Expr::Call("atomicAnd", [
          @TypeGpu.Expr::Index(
            @TypeGpu.Expr::Var("slots"),
            @TypeGpu.Expr::Num("0u"),
          ),
          @TypeGpu.Expr::Num("15u"),
        ]),
      ),
      @TypeGpu.Stmt::ExprStmt(
        @TypeGpu.Expr::Call("atomicOr", [
          @TypeGpu.Expr::Index(
            @TypeGpu.Expr::Var("slots"),
            @TypeGpu.Expr::Num("0u"),
          ),
          @TypeGpu.Expr::Num("1u"),
        ]),
      ),
      @TypeGpu.Stmt::ExprStmt(
        @TypeGpu.Expr::Call("atomicXor", [
          @TypeGpu.Expr::Index(
            @TypeGpu.Expr::Var("slots"),
            @TypeGpu.Expr::Num("0u"),
          ),
          @TypeGpu.Expr::Num("2u"),
        ]),
      ),
      @TypeGpu.Stmt::Let(
        "cas",
        false,
        @TypeGpu.Expr::Call("atomicCompareExchangeWeak", [
          @TypeGpu.Expr::Index(
            @TypeGpu.Expr::Var("slots"),
            @TypeGpu.Expr::Num("0u"),
          ),
          @TypeGpu.Expr::Num("13u"),
          @TypeGpu.Expr::Num("77u"),
        ]),
      ),
      @TypeGpu.Stmt::ExprStmt(
        @TypeGpu.Expr::Call("atomicStoreMax", [
          @TypeGpu.Expr::Index(
            @TypeGpu.Expr::Var("pair64"),
            @TypeGpu.Expr::Num("0u"),
          ),
          @TypeGpu.Expr::Call("vec2u", [
            @TypeGpu.Expr::Num("10u"),
            @TypeGpu.Expr::Num("2u"),
          ]),
        ]),
      ),
      @TypeGpu.Stmt::ExprStmt(
        @TypeGpu.Expr::Call("atomicStoreMin", [
          @TypeGpu.Expr::Index(
            @TypeGpu.Expr::Var("pair64"),
            @TypeGpu.Expr::Num("0u"),
          ),
          @TypeGpu.Expr::Call("vec2u", [
            @TypeGpu.Expr::Num("99u"),
            @TypeGpu.Expr::Num("1u"),
          ]),
        ]),
      ),
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Bin(
            @TypeGpu.BinOp::Add,
            @TypeGpu.Expr::Call("atomicLoad", [
              @TypeGpu.Expr::Index(
                @TypeGpu.Expr::Var("slots"),
                @TypeGpu.Expr::Num("0u"),
              ),
            ]),
            @TypeGpu.Expr::Bin(
              @TypeGpu.BinOp::Add,
              @TypeGpu.Expr::Var("old_add"),
              @TypeGpu.Expr::Bin(
                @TypeGpu.BinOp::Add,
                @TypeGpu.Expr::Var("old_sub"),
                @TypeGpu.Expr::Member(@TypeGpu.Expr::Var("cas"), "old_value"),
              ),
            ),
          ),
        ),
      ),
    ]),
  )
  let wgsl = @TypeGpu.resolve_module([atomic_fn])
  assert_true(wgsl.contains("array<atomic<vec2u>>"))
  assert_true(wgsl.contains("atomicStoreMax(&("))
  assert_true(wgsl.contains("atomicStoreMin(&("))

  // Trace: 10 -> +5 (=15, old=10) -> -3 (=12, old=15) -> max 20 (=20) -> min 14 (=14)
  // -> &15 (=14) -> |1 (=15) -> ^2 (=13) -> CAS(13, 77) (old=13, new=77)
  // atomicLoad=77, total = 77 + 10 + 15 + 13 = 115
  let ext : Map[String, @TypeGpu.SimValue] = {
    "slots": @TypeGpu.SimValue::VecU([0U]),
    "pair64": @TypeGpu.SimValue::Elems([@TypeGpu.SimValue::VecU([5U, 1U])]),
  }
  assert_eq(
    @TypeGpu.simulate(atomic_fn, [], externals=ext),
    @TypeGpu.SimValue::UInt(115U),
  )
  assert_eq(
    ext.get("pair64"),
    Some(@TypeGpu.SimValue::Elems([@TypeGpu.SimValue::VecU([99U, 1U])])),
  )

  // High-word dominates low-word in 64-bit atomicStoreMax/Min: [1U, 2U] > [999U, 1U].
  let ext_hw : Map[String, @TypeGpu.SimValue] = {
    "slots": @TypeGpu.SimValue::VecU([0U]),
    "pair64": @TypeGpu.SimValue::Elems([@TypeGpu.SimValue::VecU([999U, 1U])]),
  }
  let cmp_hw = @TypeGpu.GpuFn::new(
    "atomic_hw",
    storage=[("pair64", @TypeGpu.WgslType::AtomicVec2u)],
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::ExprStmt(
        @TypeGpu.Expr::Call("atomicStoreMax", [
          @TypeGpu.Expr::Index(
            @TypeGpu.Expr::Var("pair64"),
            @TypeGpu.Expr::Num("0u"),
          ),
          @TypeGpu.Expr::Call("vec2u", [
            @TypeGpu.Expr::Num("1u"),
            @TypeGpu.Expr::Num("2u"),
          ]),
        ]),
      ),
    ]),
  )
  ignore(@TypeGpu.simulate(cmp_hw, [], externals=ext_hw))
  assert_eq(
    ext_hw.get("pair64"),
    Some(@TypeGpu.SimValue::Elems([@TypeGpu.SimValue::VecU([1U, 2U])])),
  )
  // Layout::AtomicVec2u alignment, size, WGSL spelling, and pack/unpack roundtrip.
  assert_eq(@TypeGpu.align_of(@TypeGpu.Layout::AtomicVec2u, Storage), 8)
  assert_eq(@TypeGpu.size_of(@TypeGpu.Layout::AtomicVec2u, Storage), 8)
  assert_eq(@TypeGpu.wgsl_type(@TypeGpu.Layout::AtomicVec2u), "atomic<vec2u>")
  let packed64 = @TypeGpu.pack(
    @TypeGpu.Layout::AtomicVec2u,
    @TypeGpu.Value::VecOf([11.0, 22.0]),
    space=Storage,
  )
  assert_eq(
    @TypeGpu.unpack(@TypeGpu.Layout::AtomicVec2u, Storage, packed64),
    @TypeGpu.Value::VecOf([11.0, 22.0]),
  )

  // TextureData: textureDimensions, textureLoad, textureStore
  let tex_fn = @TypeGpu.GpuFn::new(
    "tex_rw",
    ret=Some(@TypeGpu.WgslType::Vec4f),
    bindings=[
      {
        group: 0U,
        binding: 0U,
        name: "img",
        kind: @TypeGpu.BindingKind::StorageTexture("rgba8unorm", "read_write"),
      },
    ],
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Let(
        "dims",
        false,
        @TypeGpu.Expr::Call("textureDimensions", [@TypeGpu.Expr::Var("img")]),
      ),
      @TypeGpu.Stmt::Let(
        "cur",
        false,
        @TypeGpu.Expr::Call("textureLoad", [
          @TypeGpu.Expr::Var("img"),
          @TypeGpu.Expr::Call("vec2i", [
            @TypeGpu.Expr::Num("1"),
            @TypeGpu.Expr::Num("0"),
          ]),
        ]),
      ),
      @TypeGpu.Stmt::ExprStmt(
        @TypeGpu.Expr::Call("textureStore", [
          @TypeGpu.Expr::Var("img"),
          @TypeGpu.Expr::Call("vec2i", [
            @TypeGpu.Expr::Num("0"),
            @TypeGpu.Expr::Num("1"),
          ]),
          @TypeGpu.Expr::Call("vec4f", [
            @TypeGpu.Expr::Call("f32", [
              @TypeGpu.Expr::Member(@TypeGpu.Expr::Var("dims"), "x"),
            ]),
            @TypeGpu.Expr::Member(@TypeGpu.Expr::Var("cur"), "g"),
            @TypeGpu.Expr::Num("0.5"),
            @TypeGpu.Expr::Num("1.0"),
          ]),
        ]),
      ),
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Call("textureLoad", [
            @TypeGpu.Expr::Var("img"),
            @TypeGpu.Expr::Call("vec2i", [
              @TypeGpu.Expr::Num("0"),
              @TypeGpu.Expr::Num("1"),
            ]),
          ]),
        ),
      ),
    ]),
  )
  let tex_data = Array::make(2 * 2 * 4, 0.0)
  tex_data[4 + 1] = 0.75
  let tex_ext : Map[String, @TypeGpu.SimValue] = {
    "img": @TypeGpu.SimValue::TextureData(2, 2, tex_data),
  }
  assert_eq(
    @TypeGpu.simulate(tex_fn, [], externals=tex_ext),
    @TypeGpu.SimValue::VecF([2.0, 0.75, 0.5, 1.0]),
  )

  // discard() stops execution cleanly and skips post-discard writes
  let disc_fn = @TypeGpu.GpuFn::new(
    "frag_disc",
    params=[{ name: "cut", ty: @TypeGpu.WgslType::Bool, }],
    ret=Some(@TypeGpu.WgslType::F32),
    storage=[("hit", @TypeGpu.WgslType::U32)],
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::If(
        @TypeGpu.Expr::Var("cut"),
        @TypeGpu.Stmt::Block([
          @TypeGpu.Stmt::ExprStmt(@TypeGpu.Expr::Call("discard", [])),
        ]),
        None,
      ),
      @TypeGpu.Stmt::Assign(
        @TypeGpu.Expr::Index(@TypeGpu.Expr::Var("hit"), @TypeGpu.Expr::Num("0")),
        "=",
        @TypeGpu.Expr::Num("1u"),
      ),
      @TypeGpu.Stmt::Return(Some(@TypeGpu.Expr::Num("9.0"))),
    ]),
  )
  let disc_ext : Map[String, @TypeGpu.SimValue] = {
    "hit": @TypeGpu.SimValue::VecU([0U]),
  }
  assert_eq(
    @TypeGpu.simulate(
      disc_fn,
      [@TypeGpu.SimValue::Bool(true)],
      externals=disc_ext,
    ),
    @TypeGpu.SimValue::Bool(false),
  )
  assert_eq(disc_ext.get("hit"), Some(@TypeGpu.SimValue::VecU([0U])))
  assert_eq(
    @TypeGpu.simulate(
      disc_fn,
      [@TypeGpu.SimValue::Bool(false)],
      externals=disc_ext,
    ),
    @TypeGpu.SimValue::Scalar(9.0),
  )
  assert_eq(disc_ext.get("hit"), Some(@TypeGpu.SimValue::VecU([1U])))
}

///|
test "m4 common: pack_soa_f32 and write_channels SoA-to-AoS helpers" {
  let raw = @TypeGpu.pack_soa_f32([[1.0, 2.0][:], [10.0, 20.0][:]])
  let unpacked = @TypeGpu.unpack(
    @TypeGpu.Layout::ArrayOf(@TypeGpu.Layout::Vec2f, 2),
    Storage,
    raw,
  )
  assert_eq(
    unpacked,
    @TypeGpu.Value::ElemsOf([
      @TypeGpu.Value::VecOf([1.0, 10.0]),
      @TypeGpu.Value::VecOf([2.0, 20.0]),
    ]),
  )

  let vert = @TypeGpu.Layout::UnstructOf([
    ("pos", @TypeGpu.Layout::Vec2f),
    ("uv", @TypeGpu.Layout::F32),
  ])
  let packed_v = @TypeGpu.write_channels(vert, [
    ("uv", [@TypeGpu.Value::ScalarF(0.25), @TypeGpu.Value::ScalarF(0.75)][:]),
    (
      "pos",
      [@TypeGpu.Value::VecOf([1.0, 2.0]), @TypeGpu.Value::VecOf([3.0, 4.0])][:],
    ),
  ])
  let unpacked_v = @TypeGpu.unpack(
    @TypeGpu.Layout::DisarrayOf(vert, 2),
    Storage,
    packed_v,
  )
  assert_eq(
    unpacked_v,
    @TypeGpu.Value::ElemsOf([
      @TypeGpu.Value::FieldsOf([
        @TypeGpu.Value::VecOf([1.0, 2.0]),
        @TypeGpu.Value::ScalarF(0.25),
      ]),
      @TypeGpu.Value::FieldsOf([
        @TypeGpu.Value::VecOf([3.0, 4.0]),
        @TypeGpu.Value::ScalarF(0.75),
      ]),
    ]),
  )
}

///|
test "m4 regression: helper discard short-circuit, TextureData bounds/shift, VecB ops, AtomicI32" {
  // discard() inside a helper called from arithmetic expression short-circuits cleanly without aborting.
  let gate_fn = @TypeGpu.GpuFn::new(
    "gate",
    params=[{ name: "x", ty: @TypeGpu.WgslType::F32, }],
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::If(
        @TypeGpu.Expr::Bin(
          @TypeGpu.BinOp::Lt,
          @TypeGpu.Expr::Var("x"),
          @TypeGpu.Expr::Num("0.0"),
        ),
        @TypeGpu.Stmt::Block([
          @TypeGpu.Stmt::ExprStmt(@TypeGpu.Expr::Call("discard", [])),
        ]),
        None,
      ),
      @TypeGpu.Stmt::Return(Some(@TypeGpu.Expr::Var("x"))),
    ]),
  )
  let outer_fn = @TypeGpu.GpuFn::new(
    "outer_gate",
    params=[{ name: "x", ty: @TypeGpu.WgslType::F32, }],
    ret=Some(@TypeGpu.WgslType::F32),
    storage=[("hit", @TypeGpu.WgslType::U32)],
    deps=[gate_fn],
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Let(
        "y",
        false,
        @TypeGpu.Expr::Bin(
          @TypeGpu.BinOp::Add,
          @TypeGpu.Expr::Call("gate", [@TypeGpu.Expr::Var("x")]),
          @TypeGpu.Expr::Num("1.0"),
        ),
      ),
      @TypeGpu.Stmt::Assign(
        @TypeGpu.Expr::Index(@TypeGpu.Expr::Var("hit"), @TypeGpu.Expr::Num("0")),
        "=",
        @TypeGpu.Expr::Num("99u"),
      ),
      @TypeGpu.Stmt::Return(Some(@TypeGpu.Expr::Var("y"))),
    ]),
  )
  let hit_ext : Map[String, @TypeGpu.SimValue] = {
    "hit": @TypeGpu.SimValue::VecU([0U]),
  }
  assert_eq(
    @TypeGpu.simulate(
      outer_fn,
      [@TypeGpu.SimValue::Scalar(-1.0)],
      externals=hit_ext,
    ),
    @TypeGpu.SimValue::Bool(false),
  )
  assert_eq(hit_ext.get("hit"), Some(@TypeGpu.SimValue::VecU([0U])))

  // TextureData mip level >= 31 clamps cleanly to (1, 1) and OOB load returns zero.
  let tex_edge_fn = @TypeGpu.GpuFn::new(
    "tex_edge",
    ret=Some(@TypeGpu.WgslType::Vec4f),
    bindings=[
      {
        group: 0U,
        binding: 0U,
        name: "img",
        kind: @TypeGpu.BindingKind::StorageTexture("rgba8unorm", "read_write"),
      },
    ],
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Let(
        "d32",
        false,
        @TypeGpu.Expr::Call("textureDimensions", [
          @TypeGpu.Expr::Var("img"),
          @TypeGpu.Expr::Num("32"),
        ]),
      ),
      @TypeGpu.Stmt::ExprStmt(
        @TypeGpu.Expr::Call("textureStore", [
          @TypeGpu.Expr::Var("img"),
          @TypeGpu.Expr::Call("vec2i", [
            @TypeGpu.Expr::Num("99"),
            @TypeGpu.Expr::Num("0"),
          ]),
          @TypeGpu.Expr::Call("vec4f", [@TypeGpu.Expr::Num("1.0")]),
        ]),
      ),
      @TypeGpu.Stmt::Let(
        "oob",
        false,
        @TypeGpu.Expr::Call("textureLoad", [
          @TypeGpu.Expr::Var("img"),
          @TypeGpu.Expr::Call("vec2i", [
            @TypeGpu.Expr::Num("-1"),
            @TypeGpu.Expr::Num("0"),
          ]),
        ]),
      ),
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Call("vec4f", [
            @TypeGpu.Expr::Call("f32", [
              @TypeGpu.Expr::Member(@TypeGpu.Expr::Var("d32"), "x"),
            ]),
            @TypeGpu.Expr::Call("f32", [
              @TypeGpu.Expr::Member(@TypeGpu.Expr::Var("d32"), "y"),
            ]),
            @TypeGpu.Expr::Member(@TypeGpu.Expr::Var("oob"), "x"),
            @TypeGpu.Expr::Member(@TypeGpu.Expr::Var("oob"), "w"),
          ]),
        ),
      ),
    ]),
  )
  let edge_ext : Map[String, @TypeGpu.SimValue] = {
    "img": @TypeGpu.SimValue::TextureData(4, 4, Array::make(4 * 4 * 4, 0.0)),
  }
  assert_eq(
    @TypeGpu.simulate(tex_edge_fn, [], externals=edge_ext),
    @TypeGpu.SimValue::VecF([1.0, 1.0, 0.0, 0.0]),
  )

  // AtomicI32 signed ops + VecB ! / == / !=
  let ai_fn = @TypeGpu.GpuFn::new(
    "atomic_i32_and_vecb",
    ret=Some(@TypeGpu.WgslType::I32),
    storage=[("ai", @TypeGpu.WgslType::AtomicI32)],
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::ExprStmt(
        @TypeGpu.Expr::Call("atomicStore", [
          @TypeGpu.Expr::Index(
            @TypeGpu.Expr::Var("ai"),
            @TypeGpu.Expr::Num("0"),
          ),
          @TypeGpu.Expr::Num("-5"),
        ]),
      ),
      @TypeGpu.Stmt::ExprStmt(
        @TypeGpu.Expr::Call("atomicMin", [
          @TypeGpu.Expr::Index(
            @TypeGpu.Expr::Var("ai"),
            @TypeGpu.Expr::Num("0"),
          ),
          @TypeGpu.Expr::Num("-12"),
        ]),
      ),
      @TypeGpu.Stmt::Let(
        "v",
        false,
        @TypeGpu.Expr::Un(
          @TypeGpu.UnOp::Not,
          @TypeGpu.Expr::Call("vec2b", [
            @TypeGpu.Expr::Bool(true),
            @TypeGpu.Expr::Bool(false),
          ]),
        ),
      ),
      @TypeGpu.Stmt::Let(
        "eqv",
        false,
        @TypeGpu.Expr::Bin(
          @TypeGpu.BinOp::Eq,
          @TypeGpu.Expr::Var("v"),
          @TypeGpu.Expr::Call("vec2b", [
            @TypeGpu.Expr::Bool(false),
            @TypeGpu.Expr::Bool(true),
          ]),
        ),
      ),
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Call("select", [
            @TypeGpu.Expr::Num("0"),
            @TypeGpu.Expr::Call("atomicLoad", [
              @TypeGpu.Expr::Index(
                @TypeGpu.Expr::Var("ai"),
                @TypeGpu.Expr::Num("0"),
              ),
            ]),
            @TypeGpu.Expr::Call("all", [@TypeGpu.Expr::Var("eqv")]),
          ]),
        ),
      ),
    ]),
  )
  // Using I32 ret cleanly:
  let ai_fn2 = @TypeGpu.GpuFn::new(
    ai_fn.name,
    ret=Some(@TypeGpu.WgslType::I32),
    storage=ai_fn.storage,
    body=ai_fn.body,
  )
  let ai_ext : Map[String, @TypeGpu.SimValue] = {
    "ai": @TypeGpu.SimValue::VecI([0]),
  }
  assert_eq(
    @TypeGpu.simulate(ai_fn2, [], externals=ai_ext),
    @TypeGpu.SimValue::Int(-12),
  )
}

///|
test "panic m4 regression: write_channels rejects duplicate or unknown channels" {
  let vert = @TypeGpu.Layout::UnstructOf([
    ("pos", @TypeGpu.Layout::Vec2f),
    ("uv", @TypeGpu.Layout::F32),
  ])
  ignore(
    @TypeGpu.write_channels(vert, [
      ("pos", [@TypeGpu.Value::VecOf([1.0, 2.0])][:]),
      ("pos", [@TypeGpu.Value::VecOf([3.0, 4.0])][:]),
    ]),
  )
}

///|
test "panic m4 regression: write_channels rejects empty channels for non-empty struct" {
  let vert = @TypeGpu.Layout::UnstructOf([("pos", @TypeGpu.Layout::Vec2f)])
  ignore(@TypeGpu.write_channels(vert, []))
}
