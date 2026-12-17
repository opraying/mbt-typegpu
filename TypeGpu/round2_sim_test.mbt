///|
/// Round-2 regression tests for Gemini findings R2-M3 / R2-m2 /
/// R2-m3 (simulate parts) and R2-N3: `ush` logical shift,
/// `firstTrailingBit`/`extractBits` i32 semantics, `neg`/`abs` of
/// INT_MIN, `intdiv` unsigned family, signed `count*` family,
/// `std.frexp` member access, `ret=None` tail evaluation,
/// `translate4` multiply order, and `isCloseTo` default tolerance.
/// Helpers `sfp`/`sip`/`sup` are reused from `simulate_test.mbt`.

///|
test "round2 countOneBits terminates on bit31-set inputs" {
  let f = @TypeGpu.GpuFn::new(
    "cob",
    params=[sup("a")],
    ret=Some(@TypeGpu.WgslType::U32),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(@TypeGpu.Expr::Call("countOneBits", [@TypeGpu.Expr::Var("a")])),
      ),
    ]),
  )
  assert_eq(
    @TypeGpu.simulate(f, [@TypeGpu.SimValue::UInt(0x80000000U)]),
    @TypeGpu.SimValue::UInt(1U),
  )
  let g = @TypeGpu.GpuFn::new(
    "cob signed",
    params=[sip("a")],
    ret=Some(@TypeGpu.WgslType::I32),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(@TypeGpu.Expr::Call("countOneBits", [@TypeGpu.Expr::Var("a")])),
      ),
    ]),
  )
  // Signed family: result is Int, and -1 has 32 bits set.
  assert_eq(
    @TypeGpu.simulate(g, [@TypeGpu.SimValue::Int(-1)]),
    @TypeGpu.SimValue::Int(32),
  )
}

///|
test "round2 firstTrailingBit i32 has no sign-mask flip" {
  let f = @TypeGpu.GpuFn::new(
    "ftb",
    params=[sip("a")],
    ret=Some(@TypeGpu.WgslType::I32),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(@TypeGpu.Expr::Call("firstTrailingBit", [@TypeGpu.Expr::Var("a")])),
      ),
    ]),
  )
  assert_eq(
    @TypeGpu.simulate(f, [@TypeGpu.SimValue::Int(-1)]),
    @TypeGpu.SimValue::Int(0),
  )
  assert_eq(
    @TypeGpu.simulate(f, [@TypeGpu.SimValue::Int(-2)]),
    @TypeGpu.SimValue::Int(1),
  )
  let int_min = -2147483647 - 1
  assert_eq(
    @TypeGpu.simulate(f, [@TypeGpu.SimValue::Int(int_min)]),
    @TypeGpu.SimValue::Int(31),
  )
  let fu = @TypeGpu.GpuFn::new(
    "ftb u",
    params=[sup("a")],
    ret=Some(@TypeGpu.WgslType::U32),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(@TypeGpu.Expr::Call("firstTrailingBit", [@TypeGpu.Expr::Var("a")])),
      ),
    ]),
  )
  assert_eq(
    @TypeGpu.simulate(fu, [@TypeGpu.SimValue::UInt(0U)]),
    @TypeGpu.SimValue::UInt(0xFFFFFFFFU),
  )
}

///|
test "round2 extractBits count==32 does not corrupt negatives" {
  let mk = fn(count : String) {
    @TypeGpu.GpuFn::new(
      "eb",
      params=[sip("a")],
      ret=Some(@TypeGpu.WgslType::I32),
      body=@TypeGpu.Stmt::Block([
        @TypeGpu.Stmt::Return(
          Some(
            @TypeGpu.Expr::Call("extractBits", [
              @TypeGpu.Expr::Var("a"),
              @TypeGpu.Expr::Num("0"),
              @TypeGpu.Expr::Num(count),
            ]),
          ),
        ),
      ]),
    )
  }
  assert_eq(
    @TypeGpu.simulate(mk("32"), [@TypeGpu.SimValue::Int(-5)]),
    @TypeGpu.SimValue::Int(-5),
  )
  // Small-count sign extension still works: low 2 bits of -5 are
  // 0b11, sign-extended from bit 1 gives -1.
  assert_eq(
    @TypeGpu.simulate(mk("2"), [@TypeGpu.SimValue::Int(-5)]),
    @TypeGpu.SimValue::Int(-1),
  )
}

///|
test "round2 unpack2x16unorm hi component masks bit31 sign-fill" {
  let f = @TypeGpu.GpuFn::new(
    "up",
    params=[sup("a")],
    ret=Some(@TypeGpu.WgslType::Vec2f),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(@TypeGpu.Expr::Call("unpack2x16unorm", [@TypeGpu.Expr::Var("a")])),
      ),
    ]),
  )
  assert_eq(
    @TypeGpu.simulate(f, [@TypeGpu.SimValue::UInt(0x80000000U)]),
    @TypeGpu.SimValue::VecF([0.0, 32768.0 / 65535.0]),
  )
}

///|
test "round2 neg/abs of INT_MIN wrap (stay INT_MIN)" {
  let int_min = -2147483647 - 1
  let mk = fn(name : String) {
    @TypeGpu.GpuFn::new(
      name,
      params=[sip("a")],
      ret=Some(@TypeGpu.WgslType::I32),
      body=@TypeGpu.Stmt::Block([
        @TypeGpu.Stmt::Return(
          Some(@TypeGpu.Expr::Call(name, [@TypeGpu.Expr::Var("a")])),
        ),
      ]),
    )
  }
  assert_eq(
    @TypeGpu.simulate(mk("neg"), [@TypeGpu.SimValue::Int(int_min)]),
    @TypeGpu.SimValue::Int(int_min),
  )
  assert_eq(
    @TypeGpu.simulate(mk("abs"), [@TypeGpu.SimValue::Int(int_min)]),
    @TypeGpu.SimValue::Int(int_min),
  )
}

///|
test "round2 intdiv keeps unsigned family" {
  let f = @TypeGpu.GpuFn::new(
    "idiv",
    params=[sup("a"), sup("b")],
    ret=Some(@TypeGpu.WgslType::U32),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Call("intdiv", [
            @TypeGpu.Expr::Var("a"),
            @TypeGpu.Expr::Var("b"),
          ]),
        ),
      ),
    ]),
  )
  assert_eq(
    @TypeGpu.simulate(f, [
      @TypeGpu.SimValue::UInt(0xFFFFFFFFU),
      @TypeGpu.SimValue::UInt(2U),
    ]),
    @TypeGpu.SimValue::UInt(2147483647U),
  )
}

///|
test "round2 countLeadingZeros keeps signed family" {
  let f = @TypeGpu.GpuFn::new(
    "clz",
    params=[sip("a")],
    ret=Some(@TypeGpu.WgslType::I32),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Call("countLeadingZeros", [@TypeGpu.Expr::Var("a")]),
        ),
      ),
    ]),
  )
  assert_eq(
    @TypeGpu.simulate(f, [@TypeGpu.SimValue::Int(-1)]),
    @TypeGpu.SimValue::Int(0),
  )
}

///|
test "round2 std.frexp/std.modf member access" {
  let f = @TypeGpu.GpuFn::new(
    "fx",
    params=[sfp("x")],
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Bin(
            @TypeGpu.BinOp::Add,
            @TypeGpu.Expr::Member(
              @TypeGpu.Expr::Call("std.frexp", [@TypeGpu.Expr::Var("x")]),
              "mantissa",
            ),
            @TypeGpu.Expr::Call("f32", [
              @TypeGpu.Expr::Member(
                @TypeGpu.Expr::Call("std.frexp", [@TypeGpu.Expr::Var("x")]),
                "exp",
              ),
            ]),
          ),
        ),
      ),
    ]),
  )
  // frexp(8.0) = (0.5, 4) -> 0.5 + 4.0
  assert_eq(
    @TypeGpu.simulate(f, [@TypeGpu.SimValue::Scalar(8.0)]),
    @TypeGpu.SimValue::Scalar(4.5),
  )
  let g = @TypeGpu.GpuFn::new(
    "mf",
    params=[sfp("x")],
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Bin(
            @TypeGpu.BinOp::Add,
            @TypeGpu.Expr::Member(
              @TypeGpu.Expr::Call("std.modf", [@TypeGpu.Expr::Var("x")]),
              "whole",
            ),
            @TypeGpu.Expr::Member(
              @TypeGpu.Expr::Call("std.modf", [@TypeGpu.Expr::Var("x")]),
              "fract",
            ),
          ),
        ),
      ),
    ]),
  )
  assert_eq(
    @TypeGpu.simulate(g, [@TypeGpu.SimValue::Scalar(-1.75)]),
    @TypeGpu.SimValue::Scalar(-1.75),
  )
}

///|
test "round2 ret=None tail evaluation when body returns a value" {
  let f = @TypeGpu.GpuFn::new(
    "tailnone",
    params=[sfp("x")],
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::If(
        @TypeGpu.Expr::Bin(
          @TypeGpu.BinOp::Gt,
          @TypeGpu.Expr::Var("x"),
          @TypeGpu.Expr::Num("100.0"),
        ),
        @TypeGpu.Stmt::Block([
          @TypeGpu.Stmt::Return(Some(@TypeGpu.Expr::Num("999.0"))),
        ]),
        None,
      ),
      @TypeGpu.Stmt::ExprStmt(
        @TypeGpu.Expr::Bin(
          @TypeGpu.BinOp::Add,
          @TypeGpu.Expr::Var("x"),
          @TypeGpu.Expr::Num("1.5"),
        ),
      ),
    ]),
  )
  assert_eq(
    @TypeGpu.simulate(f, [@TypeGpu.SimValue::Scalar(2.5)]),
    @TypeGpu.SimValue::Scalar(4.0),
  )
}

///|
test "round2 translate4 order is transform * m" {
  let f = @TypeGpu.GpuFn::new(
    "tr",
    ret=Some(@TypeGpu.WgslType::Vec4f),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Bin(
            @TypeGpu.BinOp::Mul,
            @TypeGpu.Expr::Call("translate4", [
              @TypeGpu.Expr::Call("scaling4", [
                @TypeGpu.Expr::Call("vec3f", [
                  @TypeGpu.Expr::Num("2.0"),
                  @TypeGpu.Expr::Num("3.0"),
                  @TypeGpu.Expr::Num("4.0"),
                ]),
              ]),
              @TypeGpu.Expr::Call("vec3f", [
                @TypeGpu.Expr::Num("10.0"),
                @TypeGpu.Expr::Num("20.0"),
                @TypeGpu.Expr::Num("30.0"),
              ]),
            ]),
            @TypeGpu.Expr::Call("vec4f", [
              @TypeGpu.Expr::Num("1.0"),
              @TypeGpu.Expr::Num("1.0"),
              @TypeGpu.Expr::Num("1.0"),
              @TypeGpu.Expr::Num("1.0"),
            ]),
          ),
        ),
      ),
    ]),
  )
  // (translation(10,20,30) * scaling(2,3,4)) * (1,1,1,1)
  //   = translation * (2,3,4,1) = (12, 23, 34, 1); the old
  // m * transform order gave (22, 63, 124, 1).
  assert_eq(
    @TypeGpu.simulate(f, []),
    @TypeGpu.SimValue::VecF([12.0, 23.0, 34.0, 1.0]),
  )
}

///|
test "round2 isCloseTo default tolerance is 0.01" {
  let f = @TypeGpu.GpuFn::new(
    "close",
    ret=Some(@TypeGpu.WgslType::Bool),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Call("isCloseTo", [
            @TypeGpu.Expr::Num("1.0"),
            @TypeGpu.Expr::Num("1.005"),
          ]),
        ),
      ),
    ]),
  )
  assert_eq(@TypeGpu.simulate(f, []), @TypeGpu.SimValue::Bool(true))
}

///|
test "round2 simulate dollar-deref member read/write" {
  let f = @TypeGpu.GpuFn::new(
    "deref",
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Let(
        "a",
        false,
        @TypeGpu.Expr::Member(
          @TypeGpu.Expr::Member(@TypeGpu.Expr::Var("counter"), "$"),
          "x",
        ),
      ),
      @TypeGpu.Stmt::Assign(
        @TypeGpu.Expr::Member(
          @TypeGpu.Expr::Member(@TypeGpu.Expr::Var("counter"), "$"),
          "y",
        ),
        "+=",
        @TypeGpu.Expr::Var("a"),
      ),
      @TypeGpu.Stmt::Return(Some(@TypeGpu.Expr::Var("a"))),
    ]),
  )
  let externals : Map[String, @TypeGpu.SimValue] = {
    "counter": @TypeGpu.SimValue::VecF([1.0, 2.0]),
  }
  assert_eq(
    @TypeGpu.simulate(f, [], externals~),
    @TypeGpu.SimValue::Scalar(1.0),
  )
  assert_eq(externals["counter"], @TypeGpu.SimValue::VecF([1.0, 3.0]))
}

///|
test "round2 shifts at/above width follow WGSL semantics" {
  let shl = @TypeGpu.GpuFn::new(
    "shl",
    params=[sup("a"), sup("b")],
    ret=Some(@TypeGpu.WgslType::U32),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Bin(
            @TypeGpu.BinOp::Shl,
            @TypeGpu.Expr::Var("a"),
            @TypeGpu.Expr::Var("b"),
          ),
        ),
      ),
    ]),
  )
  assert_eq(
    @TypeGpu.simulate(shl, [
      @TypeGpu.SimValue::UInt(1U),
      @TypeGpu.SimValue::UInt(32U),
    ]),
    @TypeGpu.SimValue::UInt(1U),
  )
  assert_eq(
    @TypeGpu.simulate(shl, [
      @TypeGpu.SimValue::UInt(1U),
      @TypeGpu.SimValue::UInt(31U),
    ]),
    @TypeGpu.SimValue::UInt(0x80000000U),
  )
  let shr = @TypeGpu.GpuFn::new(
    "shr",
    params=[sip("a"), sup("b")],
    ret=Some(@TypeGpu.WgslType::I32),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Bin(
            @TypeGpu.BinOp::Shr,
            @TypeGpu.Expr::Var("a"),
            @TypeGpu.Expr::Var("b"),
          ),
        ),
      ),
    ]),
  )
  // Arithmetic shift wraps shift count modulo 32 per WGSL spec (§8.13).
  assert_eq(
    @TypeGpu.simulate(shr, [
      @TypeGpu.SimValue::Int(-8),
      @TypeGpu.SimValue::UInt(40U),
    ]),
    @TypeGpu.SimValue::Int(-1),
  )
  assert_eq(
    @TypeGpu.simulate(shr, [
      @TypeGpu.SimValue::Int(-8),
      @TypeGpu.SimValue::UInt(32U),
    ]),
    @TypeGpu.SimValue::Int(-8),
  )
  assert_eq(
    @TypeGpu.simulate(shr, [
      @TypeGpu.SimValue::Int(-8),
      @TypeGpu.SimValue::UInt(2U),
    ]),
    @TypeGpu.SimValue::Int(-2),
  )
}

///|
test "round2 simulate_module resolves sibling calls" {
  let helper = @TypeGpu.GpuFn::new(
    "helper",
    params=[sfp("a")],
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(@TypeGpu.Expr::Call("cbrt", [@TypeGpu.Expr::Var("a")])),
      ),
    ]),
  )
  // cbrt helper via a plain fn named cbrt in the same module.
  let cbrt_fn = @TypeGpu.GpuFn::new(
    "cbrt",
    params=[sfp("x")],
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Bin(
            @TypeGpu.BinOp::Mul,
            @TypeGpu.Expr::Call("sign", [@TypeGpu.Expr::Var("x")]),
            @TypeGpu.Expr::Call("pow", [
              @TypeGpu.Expr::Call("abs", [@TypeGpu.Expr::Var("x")]),
              @TypeGpu.Expr::Num("0.3333333333333333"),
            ]),
          ),
        ),
      ),
    ]),
  )
  let v = @TypeGpu.simulate_module([cbrt_fn, helper], "helper", [
    @TypeGpu.SimValue::Scalar(27.0),
  ])
  match v {
    @TypeGpu.SimValue::Scalar(x) => assert_true((x - 3.0).abs() < 0.001)
    _ => abort("expected Scalar")
  }
}
