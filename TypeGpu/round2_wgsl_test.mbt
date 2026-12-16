///|
/// Round-2 WGSL lowering regressions (R2-M2 shift/bitwise promotion,
/// R2-M5 FnRef shadowing + `ret_fields` tail returns, R2-m3 builtin
/// typing / `std.and` on bool vectors / `translate4` order).

///|
fn r2w_assert_not_contains(haystack : String, needle : String) -> Unit {
  assert_eq(haystack.contains(needle), false) catch {
    err => abort(err.to_string())
  }
}

///|
test "round2 wgsl: shift by i32 param converts count to u32" {
  let f = @TypeGpu.GpuFn::new(
    "shift_i32_count",
    params=[
      { name: "a", ty: @TypeGpu.WgslType::U32, },
      { name: "k", ty: @TypeGpu.WgslType::I32, },
    ],
    ret=Some(@TypeGpu.WgslType::U32),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Bin(
            @TypeGpu.BinOp::Shl,
            @TypeGpu.Expr::Var("a"),
            @TypeGpu.Expr::Var("k"),
          ),
        ),
      ),
    ]),
  )
  let wgsl = f.to_wgsl()
  assert_contains(wgsl, "(a << u32(k))")
  r2w_assert_not_contains(wgsl, "i32(k)")
}

///|
test "round2 wgsl: vec2u shift by scalar literal splats vec2u count" {
  let f = @TypeGpu.GpuFn::new(
    "shift_vec_lit",
    params=[{ name: "v", ty: @TypeGpu.WgslType::Vec2u, }],
    ret=Some(@TypeGpu.WgslType::Vec2u),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Bin(
            @TypeGpu.BinOp::Shl,
            @TypeGpu.Expr::Var("v"),
            @TypeGpu.Expr::Num("2"),
          ),
        ),
      ),
    ]),
  )
  assert_contains(f.to_wgsl(), "(v << vec2u(u32(2), u32(2)))")
}

///|
test "round2 wgsl: vec3i shift by i32 param splats vec3u count" {
  let f = @TypeGpu.GpuFn::new(
    "shift_vec3i",
    params=[
      { name: "v", ty: @TypeGpu.WgslType::Vec3i, },
      { name: "k", ty: @TypeGpu.WgslType::I32, },
    ],
    ret=Some(@TypeGpu.WgslType::Vec3i),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Bin(
            @TypeGpu.BinOp::Shl,
            @TypeGpu.Expr::Var("v"),
            @TypeGpu.Expr::Var("k"),
          ),
        ),
      ),
    ]),
  )
  let wgsl = f.to_wgsl()
  assert_contains(wgsl, "(v << vec3u(u32(k), u32(k), u32(k)))")
  r2w_assert_not_contains(wgsl, "vec3i(u32(k)")
}

///|
test "round2 wgsl: 1 & u32 var promotes to u32 without i32 cast" {
  let f = @TypeGpu.GpuFn::new(
    "one_and_u32",
    params=[{ name: "a", ty: @TypeGpu.WgslType::U32, }],
    ret=Some(@TypeGpu.WgslType::U32),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Bin(
            @TypeGpu.BinOp::BitAnd,
            @TypeGpu.Expr::Num("1"),
            @TypeGpu.Expr::Var("a"),
          ),
        ),
      ),
    ]),
  )
  let wgsl = f.to_wgsl()
  assert_contains(wgsl, "(u32(1) & a)")
  r2w_assert_not_contains(wgsl, "i32(a)")
}

///|
test "round2 wgsl: u32 mask & vec2u splats the mask" {
  let f = @TypeGpu.GpuFn::new(
    "mask_and_vec",
    params=[
      { name: "mask", ty: @TypeGpu.WgslType::U32, },
      { name: "v", ty: @TypeGpu.WgslType::Vec2u, },
    ],
    ret=Some(@TypeGpu.WgslType::Vec2u),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Bin(
            @TypeGpu.BinOp::BitAnd,
            @TypeGpu.Expr::Var("mask"),
            @TypeGpu.Expr::Var("v"),
          ),
        ),
      ),
    ]),
  )
  assert_contains(f.to_wgsl(), "(vec2u(mask, mask) & v)")
}

///|
test "round2 wgsl: acc <<= i32 k emits u32(k), not i32(k)" {
  let f = @TypeGpu.GpuFn::new(
    "shift_accum_i32",
    params=[
      { name: "a", ty: @TypeGpu.WgslType::U32, },
      { name: "k", ty: @TypeGpu.WgslType::I32, },
    ],
    ret=Some(@TypeGpu.WgslType::U32),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Let("acc", true, @TypeGpu.Expr::Var("a")),
      @TypeGpu.Stmt::Assign(
        @TypeGpu.Expr::Var("acc"),
        "<<=",
        @TypeGpu.Expr::Var("k"),
      ),
      @TypeGpu.Stmt::Return(Some(@TypeGpu.Expr::Var("acc"))),
    ]),
  )
  let wgsl = f.to_wgsl()
  assert_contains(wgsl, "acc <<= u32(k);")
  r2w_assert_not_contains(wgsl, "i32(k)")
}

///|
test "round2 wgsl: std.and on vec2b emits & not &&" {
  let f = @TypeGpu.GpuFn::new(
    "and_vecb",
    params=[
      { name: "a", ty: @TypeGpu.WgslType::Vec2b, },
      { name: "b", ty: @TypeGpu.WgslType::Vec2b, },
    ],
    ret=Some(@TypeGpu.WgslType::Vec2b),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Call("std.and", [
            @TypeGpu.Expr::Var("a"),
            @TypeGpu.Expr::Var("b"),
          ]),
        ),
      ),
    ]),
  )
  let wgsl = f.to_wgsl()
  assert_contains(wgsl, "(a & b)")
  r2w_assert_not_contains(wgsl, "&&")
}

///|
test "round2 wgsl: FnRef externals do not shadow mat4f/inverseSqrt/faceForward" {
  let f = @TypeGpu.GpuFn::new(
    "normalized_names",
    params=[
      { name: "x", ty: @TypeGpu.WgslType::F32, },
      { name: "v", ty: @TypeGpu.WgslType::Vec3f, },
    ],
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::ExprStmt(@TypeGpu.Expr::Call("mat4f", [])),
      @TypeGpu.Stmt::ExprStmt(
        @TypeGpu.Expr::Call("inverseSqrt", [@TypeGpu.Expr::Var("x")]),
      ),
      @TypeGpu.Stmt::ExprStmt(
        @TypeGpu.Expr::Call("faceForward", [
          @TypeGpu.Expr::Var("v"),
          @TypeGpu.Expr::Var("v"),
          @TypeGpu.Expr::Var("v"),
        ]),
      ),
      @TypeGpu.Stmt::Return(Some(@TypeGpu.Expr::Var("x"))),
    ]),
    externals={
      "mat4f": @TypeGpu.External::FnRef("mat4f"),
      "inverseSqrt": @TypeGpu.External::FnRef("inverseSqrt"),
      "faceForward": @TypeGpu.External::FnRef("faceForward"),
    },
  )
  let wgsl = f.to_wgsl()
  assert_contains(wgsl, "mat4x4f(")
  assert_contains(wgsl, "inversesqrt(")
  assert_contains(wgsl, "faceforward(")
  r2w_assert_not_contains(wgsl, "mat4f(")
  r2w_assert_not_contains(wgsl, "inverseSqrt(")
}

///|
test "round2 wgsl: ret_fields tail object literal returns <fn>_out" {
  let f = @TypeGpu.GpuFn::new(
    "vs_tail",
    params=[{ name: "uv", ty: @TypeGpu.WgslType::Vec2f, }],
    ret_fields=[
      {
        name: "pos",
        ty: @TypeGpu.WgslType::Vec4f,
        attr: { location: None, builtin: Some("position"), interpolate: None, },
      },
      {
        name: "uv",
        ty: @TypeGpu.WgslType::Vec2f,
        attr: { location: Some(0), builtin: None, interpolate: None, },
      },
    ],
    entry=@TypeGpu.EntryKind::Vertex,
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::ExprStmt(
        @TypeGpu.Expr::ObjectLit([
          (
            "pos",
            @TypeGpu.Expr::Call("vec4f", [
              @TypeGpu.Expr::Num("0.0"),
              @TypeGpu.Expr::Num("0.0"),
              @TypeGpu.Expr::Num("0.0"),
              @TypeGpu.Expr::Num("1.0"),
            ]),
          ),
          ("uv", @TypeGpu.Expr::Var("uv")),
        ]),
      ),
    ]),
  )
  let wgsl = f.to_wgsl()
  assert_contains(wgsl, "-> vs_tail_out")
  assert_contains(wgsl, "return vs_tail_out(")
}

///|
test "round2 wgsl: all(vec3b) returns scalar bool" {
  let f = @TypeGpu.GpuFn::new(
    "all_vec3b",
    params=[{ name: "v", ty: @TypeGpu.WgslType::Vec3b, }],
    ret=Some(@TypeGpu.WgslType::Bool),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(@TypeGpu.Expr::Call("all", [@TypeGpu.Expr::Var("v")])),
      ),
    ]),
  )
  let wgsl = f.to_wgsl()
  assert_contains(wgsl, "-> bool")
  assert_contains(wgsl, "all(v)")
  r2w_assert_not_contains(wgsl, "-> vec3b")
}

///|
test "round2 wgsl: sibling GpuFn return type flows through lower_module" {
  let helper = @TypeGpu.GpuFn::new(
    "helper_r2",
    ret=Some(@TypeGpu.WgslType::U32),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(Some(@TypeGpu.Expr::Num("1"))),
    ]),
  )
  let caller = @TypeGpu.GpuFn::new(
    "caller_r2",
    ret=Some(@TypeGpu.WgslType::U32),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Let(
        "y",
        false,
        @TypeGpu.Expr::Bin(
          @TypeGpu.BinOp::Add,
          @TypeGpu.Expr::Call("helper_r2", []),
          @TypeGpu.Expr::Num("1"),
        ),
      ),
      @TypeGpu.Stmt::Return(Some(@TypeGpu.Expr::Var("y"))),
    ]),
  )
  let wgsl = @TypeGpu.lower_module([helper, caller])
  assert_contains(wgsl, "(helper_r2() + u32(1))")
}

///|
test "round2 wgsl: translate4 premultiplies translation * m" {
  let f = @TypeGpu.GpuFn::new(
    "translate_order",
    params=[
      { name: "m", ty: @TypeGpu.WgslType::Mat4f, },
      { name: "v", ty: @TypeGpu.WgslType::Vec3f, },
    ],
    ret=Some(@TypeGpu.WgslType::Mat4f),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Call("translate4", [
            @TypeGpu.Expr::Var("m"),
            @TypeGpu.Expr::Var("v"),
          ]),
        ),
      ),
    ]),
  )
  let wgsl = f.to_wgsl()
  assert_contains(wgsl, "* m)")
  r2w_assert_not_contains(wgsl, "(m * ")
}

///|
test "round2 wgsl: identity2 * vec2f infers vec2f return (mat2x2f)" {
  let f = @TypeGpu.GpuFn::new(
    "id2_mul_vec",
    params=[{ name: "v", ty: @TypeGpu.WgslType::Vec2f, }],
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Bin(
            @TypeGpu.BinOp::Mul,
            @TypeGpu.Expr::Call("identity2", []),
            @TypeGpu.Expr::Var("v"),
          ),
        ),
      ),
    ]),
  )
  let wgsl = f.to_wgsl()
  assert_contains(wgsl, "-> vec2f")
  r2w_assert_not_contains(wgsl, "-> vec4f")
}

///|
test "round2 wgsl: std.mul scalar * mat4 infers mat4 return" {
  let f = @TypeGpu.GpuFn::new(
    "std_mul_scalar_mat",
    params=[{ name: "m", ty: @TypeGpu.WgslType::Mat4f, }],
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Call("std.mul", [
            @TypeGpu.Expr::Num("2.0"),
            @TypeGpu.Expr::Var("m"),
          ]),
        ),
      ),
    ]),
  )
  let wgsl = f.to_wgsl()
  assert_contains(wgsl, "-> mat4x4f")
  r2w_assert_not_contains(wgsl, "-> f32")
}
