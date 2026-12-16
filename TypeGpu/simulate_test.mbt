///|
/// CPU `simulate` tests: hand-built `GpuFn`s (same construction
/// style as `typegpu_test.mbt`) executed on the host interpreter
/// and asserted on exact `SimValue`s (or a tolerance for the
/// series-computed transcendentals).

///|
fn sfp(name : String) -> @TypeGpu.Param {
  { name, ty: @TypeGpu.WgslType::F32, }
}

///|
fn sip(name : String) -> @TypeGpu.Param {
  { name, ty: @TypeGpu.WgslType::I32, }
}

///|
fn sup(name : String) -> @TypeGpu.Param {
  { name, ty: @TypeGpu.WgslType::U32, }
}

///|
fn sim_assert_near(v : @TypeGpu.SimValue, expected : Double) -> Unit {
  match v {
    @TypeGpu.SimValue::Scalar(x) =>
      assert_eq((x - expected).abs() < 0.000000001, true) catch {
        err => abort(err.to_string())
      }
    _ => abort("simulate test: expected Scalar result")
  }
}

///|
test "simulate arithmetic (f32 mul/add)" {
  let f = @TypeGpu.GpuFn::new(
    "f",
    params=[sfp("a"), sfp("b")],
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Bin(
            @TypeGpu.BinOp::Add,
            @TypeGpu.Expr::Bin(
              @TypeGpu.BinOp::Mul,
              @TypeGpu.Expr::Var("a"),
              @TypeGpu.Expr::Var("b"),
            ),
            @TypeGpu.Expr::Num("2.0"),
          ),
        ),
      ),
    ]),
  )
  assert_eq(
    @TypeGpu.simulate(f, [
      @TypeGpu.SimValue::Scalar(3.0),
      @TypeGpu.SimValue::Scalar(4.0),
    ]),
    @TypeGpu.SimValue::Scalar(14.0),
  )
}

///|
test "simulate for loop with break/continue (sum)" {
  let f = @TypeGpu.GpuFn::new(
    "f",
    params=[sip("a")],
    ret=Some(@TypeGpu.WgslType::I32),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Let("s", true, @TypeGpu.Expr::Num("0")),
      @TypeGpu.Stmt::For(
        @TypeGpu.Stmt::Let("i", true, @TypeGpu.Expr::Num("0")),
        @TypeGpu.Expr::Bin(
          @TypeGpu.BinOp::Lt,
          @TypeGpu.Expr::Var("i"),
          @TypeGpu.Expr::Var("a"),
        ),
        @TypeGpu.Stmt::Postfix("++", @TypeGpu.Expr::Var("i")),
        @TypeGpu.Stmt::Block([
          @TypeGpu.Stmt::If(
            @TypeGpu.Expr::Bin(
              @TypeGpu.BinOp::Eq,
              @TypeGpu.Expr::Var("i"),
              @TypeGpu.Expr::Num("2"),
            ),
            @TypeGpu.Stmt::Block([@TypeGpu.Stmt::Continue]),
            None,
          ),
          @TypeGpu.Stmt::If(
            @TypeGpu.Expr::Bin(
              @TypeGpu.BinOp::Eq,
              @TypeGpu.Expr::Var("i"),
              @TypeGpu.Expr::Num("5"),
            ),
            @TypeGpu.Stmt::Block([@TypeGpu.Stmt::Break]),
            None,
          ),
          @TypeGpu.Stmt::Assign(
            @TypeGpu.Expr::Var("s"),
            "+=",
            @TypeGpu.Expr::Var("i"),
          ),
        ]),
      ),
      @TypeGpu.Stmt::Return(Some(@TypeGpu.Expr::Var("s"))),
    ]),
  )
  // i = 0,1,(skip 2),3,4 -> 0+1+3+4 = 8 (loop stops at i=5 via
  // the i<a bound with a=6, or at i=5 break with a=10).
  assert_eq(
    @TypeGpu.simulate(f, [@TypeGpu.SimValue::Int(10)]),
    @TypeGpu.SimValue::Int(8),
  )
}

///|
test "simulate vec swizzle + constructor splat" {
  let f = @TypeGpu.GpuFn::new(
    "f",
    params=[{ name: "p", ty: @TypeGpu.WgslType::Vec3f, }],
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Let(
        "q",
        false,
        @TypeGpu.Expr::Call("vec3f", [
          @TypeGpu.Expr::Member(@TypeGpu.Expr::Var("p"), "y"),
        ]),
      ),
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Bin(
            @TypeGpu.BinOp::Add,
            @TypeGpu.Expr::Member(@TypeGpu.Expr::Var("q"), "x"),
            @TypeGpu.Expr::Member(@TypeGpu.Expr::Var("p"), "z"),
          ),
        ),
      ),
    ]),
  )
  assert_eq(
    @TypeGpu.simulate(f, [@TypeGpu.SimValue::VecF([1.0, 2.0, 3.0])]),
    @TypeGpu.SimValue::Scalar(5.0),
  )
  // Multi-component swizzle then re-pick: p.yx.y == p.x == 1.
  let g = @TypeGpu.GpuFn::new(
    "g",
    params=[{ name: "p", ty: @TypeGpu.WgslType::Vec3f, }],
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Member(
            @TypeGpu.Expr::Member(@TypeGpu.Expr::Var("p"), "yx"),
            "y",
          ),
        ),
      ),
    ]),
  )
  assert_eq(
    @TypeGpu.simulate(g, [@TypeGpu.SimValue::VecF([1.0, 2.0, 3.0])]),
    @TypeGpu.SimValue::Scalar(1.0),
  )
}

///|
test "simulate if/else + ternary" {
  let f = @TypeGpu.GpuFn::new(
    "pick",
    params=[sfp("x")],
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::If(
        @TypeGpu.Expr::Bin(
          @TypeGpu.BinOp::Lt,
          @TypeGpu.Expr::Var("x"),
          @TypeGpu.Expr::Num("0.5"),
        ),
        @TypeGpu.Stmt::Block([
          @TypeGpu.Stmt::Return(Some(@TypeGpu.Expr::Num("1.0"))),
        ]),
        Some(
          @TypeGpu.Stmt::Block([
            @TypeGpu.Stmt::Return(
              Some(
                @TypeGpu.Expr::Ternary(
                  @TypeGpu.Expr::Bin(
                    @TypeGpu.BinOp::Gt,
                    @TypeGpu.Expr::Var("x"),
                    @TypeGpu.Expr::Num("2.0"),
                  ),
                  @TypeGpu.Expr::Num("3.0"),
                  @TypeGpu.Expr::Num("2.0"),
                ),
              ),
            ),
          ]),
        ),
      ),
    ]),
  )
  assert_eq(
    @TypeGpu.simulate(f, [@TypeGpu.SimValue::Scalar(3.0)]),
    @TypeGpu.SimValue::Scalar(3.0),
  )
  assert_eq(
    @TypeGpu.simulate(f, [@TypeGpu.SimValue::Scalar(0.25)]),
    @TypeGpu.SimValue::Scalar(1.0),
  )
  assert_eq(
    @TypeGpu.simulate(f, [@TypeGpu.SimValue::Scalar(1.0)]),
    @TypeGpu.SimValue::Scalar(2.0),
  )
}

///|
test "simulate switch" {
  let f = @TypeGpu.GpuFn::new(
    "f",
    params=[sip("a")],
    ret=Some(@TypeGpu.WgslType::I32),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Switch(@TypeGpu.Expr::Var("a"), [
        (
          Some(@TypeGpu.Expr::Num("1")),
          @TypeGpu.Stmt::Block([
            @TypeGpu.Stmt::Return(Some(@TypeGpu.Expr::Num("10"))),
          ]),
        ),
        (
          Some(@TypeGpu.Expr::Num("2")),
          @TypeGpu.Stmt::Block([
            @TypeGpu.Stmt::Return(Some(@TypeGpu.Expr::Num("20"))),
          ]),
        ),
        (
          None,
          @TypeGpu.Stmt::Block([
            @TypeGpu.Stmt::Return(Some(@TypeGpu.Expr::Num("0"))),
          ]),
        ),
      ]),
    ]),
  )
  assert_eq(
    @TypeGpu.simulate(f, [@TypeGpu.SimValue::Int(2)]),
    @TypeGpu.SimValue::Int(20),
  )
  assert_eq(
    @TypeGpu.simulate(f, [@TypeGpu.SimValue::Int(9)]),
    @TypeGpu.SimValue::Int(0),
  )
}

///|
test "simulate for-of over array literal" {
  let f = @TypeGpu.GpuFn::new(
    "sum",
    ret=Some(@TypeGpu.WgslType::I32),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Let("s", true, @TypeGpu.Expr::Num("0")),
      @TypeGpu.Stmt::ForOf(
        "v",
        false,
        @TypeGpu.Expr::ArrayLit([
          @TypeGpu.Expr::Num("1"),
          @TypeGpu.Expr::Num("2"),
          @TypeGpu.Expr::Num("3"),
        ]),
        @TypeGpu.Stmt::Block([
          @TypeGpu.Stmt::Assign(
            @TypeGpu.Expr::Var("s"),
            "+=",
            @TypeGpu.Expr::Var("v"),
          ),
        ]),
      ),
      @TypeGpu.Stmt::Return(Some(@TypeGpu.Expr::Var("s"))),
    ]),
  )
  assert_eq(@TypeGpu.simulate(f, []), @TypeGpu.SimValue::Int(6))
}

///|
test "simulate externals map reads" {
  let f = @TypeGpu.GpuFn::new(
    "f",
    ret=Some(@TypeGpu.WgslType::I32),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Bin(
            @TypeGpu.BinOp::Add,
            @TypeGpu.Expr::Var("count"),
            @TypeGpu.Expr::Num("1"),
          ),
        ),
      ),
    ]),
  )
  assert_eq(
    @TypeGpu.simulate(f, [], externals={ "count": @TypeGpu.SimValue::Int(41) }),
    @TypeGpu.SimValue::Int(42),
  )
  let g = @TypeGpu.GpuFn::new(
    "g",
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Bin(
            @TypeGpu.BinOp::Add,
            @TypeGpu.Expr::Member(@TypeGpu.Expr::Var("cfg"), "x"),
            @TypeGpu.Expr::Member(@TypeGpu.Expr::Var("cfg"), "y"),
          ),
        ),
      ),
    ]),
  )
  assert_eq(
    @TypeGpu.simulate(g, [], externals={
      "cfg": @TypeGpu.SimValue::VecF([7.0, 8.0]),
    }),
    @TypeGpu.SimValue::Scalar(15.0),
  )
}

///|
test "simulate fract/floor/ceil/clamp semantics" {
  let mk = fn(body : @TypeGpu.Stmt) {
    @TypeGpu.GpuFn::new(
      "g",
      params=[sfp("x")],
      ret=Some(@TypeGpu.WgslType::F32),
      body~,
    )
  }
  let clamp_f = mk(
    @TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Call("clamp", [
            @TypeGpu.Expr::Call("fract", [@TypeGpu.Expr::Var("x")]),
            @TypeGpu.Expr::Num("0.25"),
            @TypeGpu.Expr::Num("0.75"),
          ]),
        ),
      ),
    ]),
  )
  assert_eq(
    @TypeGpu.simulate(clamp_f, [@TypeGpu.SimValue::Scalar(2.9)]),
    @TypeGpu.SimValue::Scalar(0.75),
  )
  let fl = mk(
    @TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Bin(
            @TypeGpu.BinOp::Add,
            @TypeGpu.Expr::Call("floor", [@TypeGpu.Expr::Var("x")]),
            @TypeGpu.Expr::Call("ceil", [@TypeGpu.Expr::Var("x")]),
          ),
        ),
      ),
    ]),
  )
  assert_eq(
    @TypeGpu.simulate(fl, [@TypeGpu.SimValue::Scalar(1.25)]),
    @TypeGpu.SimValue::Scalar(3.0),
  )
  let fr = mk(
    @TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(@TypeGpu.Expr::Call("fract", [@TypeGpu.Expr::Var("x")])),
      ),
    ]),
  )
  assert_eq(
    @TypeGpu.simulate(fr, [@TypeGpu.SimValue::Scalar(-1.25)]),
    @TypeGpu.SimValue::Scalar(0.75),
  )
}

///|
test "simulate trig builtins (series accuracy)" {
  let fs = @TypeGpu.GpuFn::new(
    "s",
    params=[sfp("x")],
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(@TypeGpu.Expr::Call("std.sin", [@TypeGpu.Expr::Var("x")])),
      ),
    ]),
  )
  sim_assert_near(
    @TypeGpu.simulate(fs, [@TypeGpu.SimValue::Scalar(0.5)]),
    0.479425538604203,
  )
  sim_assert_near(
    @TypeGpu.simulate(fs, [@TypeGpu.SimValue::Scalar(1.0)]),
    0.8414709848078965,
  )
  sim_assert_near(
    @TypeGpu.simulate(fs, [@TypeGpu.SimValue::Scalar(3.0)]),
    0.1411200080598672,
  )
  let fc = @TypeGpu.GpuFn::new(
    "c",
    params=[sfp("x")],
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(@TypeGpu.Expr::Call("cos", [@TypeGpu.Expr::Var("x")])),
      ),
    ]),
  )
  sim_assert_near(
    @TypeGpu.simulate(fc, [@TypeGpu.SimValue::Scalar(1.0)]),
    0.5403023058681398,
  )
  let fa = @TypeGpu.GpuFn::new(
    "a",
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Call("atan2", [
            @TypeGpu.Expr::Num("1.0"),
            @TypeGpu.Expr::Num("1.0"),
          ]),
        ),
      ),
    ]),
  )
  sim_assert_near(@TypeGpu.simulate(fa, []), 0.7853981633974483)
}

///|
test "simulate ripple-like math fn" {
  let f = @TypeGpu.GpuFn::new(
    "ripple",
    params=[sfp("t"), sfp("x")],
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Bin(
            @TypeGpu.BinOp::Add,
            @TypeGpu.Expr::Bin(
              @TypeGpu.BinOp::Mul,
              @TypeGpu.Expr::Call("sin", [
                @TypeGpu.Expr::Bin(
                  @TypeGpu.BinOp::Sub,
                  @TypeGpu.Expr::Bin(
                    @TypeGpu.BinOp::Mul,
                    @TypeGpu.Expr::Var("x"),
                    @TypeGpu.Expr::Num("10.0"),
                  ),
                  @TypeGpu.Expr::Bin(
                    @TypeGpu.BinOp::Mul,
                    @TypeGpu.Expr::Var("t"),
                    @TypeGpu.Expr::Num("4.0"),
                  ),
                ),
              ]),
              @TypeGpu.Expr::Num("0.5"),
            ),
            @TypeGpu.Expr::Num("0.5"),
          ),
        ),
      ),
    ]),
  )
  // sin(2.5) * 0.5 + 0.5 with t=0, x=0.25.
  sim_assert_near(
    @TypeGpu.simulate(f, [
      @TypeGpu.SimValue::Scalar(0.0),
      @TypeGpu.SimValue::Scalar(0.25),
    ]),
    0.7992360720519782,
  )
}

///|
test "simulate vec ctor composition + splat + dot/normalize/method length" {
  let f = @TypeGpu.GpuFn::new(
    "f",
    ret=Some(@TypeGpu.WgslType::Vec4f),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Call("vec4f", [
            @TypeGpu.Expr::Call("vec3f", [
              @TypeGpu.Expr::Num("1.0"),
              @TypeGpu.Expr::Num("2.0"),
              @TypeGpu.Expr::Num("3.0"),
            ]),
            @TypeGpu.Expr::Num("4.0"),
          ]),
        ),
      ),
    ]),
  )
  assert_eq(
    @TypeGpu.simulate(f, []),
    @TypeGpu.SimValue::VecF([1.0, 2.0, 3.0, 4.0]),
  )
  let g = @TypeGpu.GpuFn::new(
    "g",
    ret=Some(@TypeGpu.WgslType::Vec2f),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(@TypeGpu.Expr::Call("vec2f", [@TypeGpu.Expr::Num("5.0")])),
      ),
    ]),
  )
  assert_eq(@TypeGpu.simulate(g, []), @TypeGpu.SimValue::VecF([5.0, 5.0]))
  let d = @TypeGpu.GpuFn::new(
    "d",
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Call("dot", [
            @TypeGpu.Expr::Call("vec3f", [
              @TypeGpu.Expr::Num("1.0"),
              @TypeGpu.Expr::Num("2.0"),
              @TypeGpu.Expr::Num("3.0"),
            ]),
            @TypeGpu.Expr::Call("vec3f", [
              @TypeGpu.Expr::Num("4.0"),
              @TypeGpu.Expr::Num("5.0"),
              @TypeGpu.Expr::Num("6.0"),
            ]),
          ]),
        ),
      ),
    ]),
  )
  assert_eq(@TypeGpu.simulate(d, []), @TypeGpu.SimValue::Scalar(32.0))
  let n = @TypeGpu.GpuFn::new(
    "n",
    params=[{ name: "v", ty: @TypeGpu.WgslType::Vec3f, }],
    ret=Some(@TypeGpu.WgslType::Vec3f),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(@TypeGpu.Expr::Call("normalize", [@TypeGpu.Expr::Var("v")])),
      ),
    ]),
  )
  assert_eq(
    @TypeGpu.simulate(n, [@TypeGpu.SimValue::VecF([3.0, 0.0, 0.0])]),
    @TypeGpu.SimValue::VecF([1.0, 0.0, 0.0]),
  )
  // Method-style callee "v.length": receiver is prepended.
  let m = @TypeGpu.GpuFn::new(
    "m",
    params=[{ name: "v", ty: @TypeGpu.WgslType::Vec3f, }],
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(Some(@TypeGpu.Expr::Call("v.length", []))),
    ]),
  )
  assert_eq(
    @TypeGpu.simulate(m, [@TypeGpu.SimValue::VecF([3.0, 4.0, 0.0])]),
    @TypeGpu.SimValue::Scalar(5.0),
  )
}

///|
test "simulate short-circuit logic + coalesce" {
  let mk = fn(body : @TypeGpu.Stmt, ret : @TypeGpu.WgslType) {
    @TypeGpu.GpuFn::new("f", ret=Some(ret), body~)
  }
  // Right operand names an unbound variable; short-circuit must
  // not evaluate it.
  let f_and = mk(
    @TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Log(
            @TypeGpu.LogOp::And,
            @TypeGpu.Expr::Bool(false),
            @TypeGpu.Expr::Var("missing"),
          ),
        ),
      ),
    ]),
    @TypeGpu.WgslType::Bool,
  )
  assert_eq(@TypeGpu.simulate(f_and, []), @TypeGpu.SimValue::Bool(false))
  let f_or = mk(
    @TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Log(
            @TypeGpu.LogOp::Or,
            @TypeGpu.Expr::Bool(true),
            @TypeGpu.Expr::Var("missing"),
          ),
        ),
      ),
    ]),
    @TypeGpu.WgslType::Bool,
  )
  assert_eq(@TypeGpu.simulate(f_or, []), @TypeGpu.SimValue::Bool(true))
  let f_co = @TypeGpu.GpuFn::new(
    "c",
    params=[sfp("a")],
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Log(
            @TypeGpu.LogOp::Coalesce,
            @TypeGpu.Expr::Var("a"),
            @TypeGpu.Expr::Var("missing"),
          ),
        ),
      ),
    ]),
  )
  assert_eq(
    @TypeGpu.simulate(f_co, [@TypeGpu.SimValue::Scalar(9.0)]),
    @TypeGpu.SimValue::Scalar(9.0),
  )
}

///|
test "simulate float bitnot + compound shift assign" {
  let f = @TypeGpu.GpuFn::new(
    "b",
    params=[sfp("x")],
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(@TypeGpu.Expr::Un(@TypeGpu.UnOp::BitNot, @TypeGpu.Expr::Var("x"))),
      ),
    ]),
  )
  assert_eq(
    @TypeGpu.simulate(f, [@TypeGpu.SimValue::Scalar(1.0)]),
    @TypeGpu.SimValue::Scalar(-2.0),
  )
  let g = @TypeGpu.GpuFn::new(
    "g",
    ret=Some(@TypeGpu.WgslType::I32),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Let("x", true, @TypeGpu.Expr::Num("1")),
      @TypeGpu.Stmt::Assign(
        @TypeGpu.Expr::Var("x"),
        "<<=",
        @TypeGpu.Expr::Num("3"),
      ),
      @TypeGpu.Stmt::Return(Some(@TypeGpu.Expr::Var("x"))),
    ]),
  )
  assert_eq(@TypeGpu.simulate(g, []), @TypeGpu.SimValue::Int(8))
}

///|
test "simulate object literal member + index into array param" {
  let f = @TypeGpu.GpuFn::new(
    "o",
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Member(
            @TypeGpu.Expr::ObjectLit([
              ("x", @TypeGpu.Expr::Num("1.5")),
              ("y", @TypeGpu.Expr::Num("2.5")),
            ]),
            "y",
          ),
        ),
      ),
    ]),
  )
  assert_eq(@TypeGpu.simulate(f, []), @TypeGpu.SimValue::Scalar(2.5))
  let g = @TypeGpu.GpuFn::new(
    "idx",
    params=[
      { name: "a", ty: @TypeGpu.WgslType::ArrayOf(@TypeGpu.WgslType::F32), },
    ],
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Index(@TypeGpu.Expr::Var("a"), @TypeGpu.Expr::Num("1")),
        ),
      ),
    ]),
  )
  assert_eq(
    @TypeGpu.simulate(g, [@TypeGpu.SimValue::VecF([10.0, 20.0, 30.0])]),
    @TypeGpu.SimValue::Scalar(20.0),
  )
}

///|
test "simulate uint promotion, select, pow/sqrt/exp/log" {
  let f = @TypeGpu.GpuFn::new(
    "u",
    params=[sup("a")],
    ret=Some(@TypeGpu.WgslType::U32),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Bin(
            @TypeGpu.BinOp::Add,
            @TypeGpu.Expr::Var("a"),
            @TypeGpu.Expr::Num("1"),
          ),
        ),
      ),
    ]),
  )
  assert_eq(
    @TypeGpu.simulate(f, [@TypeGpu.SimValue::UInt(41U)]),
    @TypeGpu.SimValue::UInt(42U),
  )
  let mk0 = fn(call : @TypeGpu.Expr) {
    @TypeGpu.GpuFn::new(
      "z",
      ret=Some(@TypeGpu.WgslType::F32),
      body=@TypeGpu.Stmt::Block([@TypeGpu.Stmt::Return(Some(call))]),
    )
  }
  assert_eq(
    @TypeGpu.simulate(
      mk0(
        @TypeGpu.Expr::Call("select", [
          @TypeGpu.Expr::Num("1.0"),
          @TypeGpu.Expr::Num("2.0"),
          @TypeGpu.Expr::Bool(true),
        ]),
      ),
      [],
    ),
    @TypeGpu.SimValue::Scalar(2.0),
  )
  assert_eq(
    @TypeGpu.simulate(
      mk0(
        @TypeGpu.Expr::Call("pow", [
          @TypeGpu.Expr::Num("2.0"),
          @TypeGpu.Expr::Num("10.0"),
        ]),
      ),
      [],
    ),
    @TypeGpu.SimValue::Scalar(1024.0),
  )
  assert_eq(
    @TypeGpu.simulate(
      mk0(@TypeGpu.Expr::Call("sqrt", [@TypeGpu.Expr::Num("2.25")])),
      [],
    ),
    @TypeGpu.SimValue::Scalar(1.5),
  )
  assert_eq(
    @TypeGpu.simulate(
      mk0(@TypeGpu.Expr::Call("exp", [@TypeGpu.Expr::Num("0.0")])),
      [],
    ),
    @TypeGpu.SimValue::Scalar(1.0),
  )
  sim_assert_near(
    @TypeGpu.simulate(
      mk0(@TypeGpu.Expr::Call("log", [@TypeGpu.Expr::Num("2.718281828459045")])),
      [],
    ),
    1.0,
  )
}

///|
test "simulate matrix: identity4 * vec4 and translation4 * vec4" {
  let f = @TypeGpu.GpuFn::new(
    "f",
    ret=Some(@TypeGpu.WgslType::Vec4f),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Bin(
            @TypeGpu.BinOp::Mul,
            @TypeGpu.Expr::Call("identity4", []),
            @TypeGpu.Expr::Call("vec4f", [
              @TypeGpu.Expr::Num("1.0"),
              @TypeGpu.Expr::Num("2.0"),
              @TypeGpu.Expr::Num("3.0"),
              @TypeGpu.Expr::Num("1.0"),
            ]),
          ),
        ),
      ),
    ]),
  )
  assert_eq(
    @TypeGpu.simulate(f, []),
    @TypeGpu.SimValue::VecF([1.0, 2.0, 3.0, 1.0]),
  ) catch {
    err => abort(err.to_string())
  }
  let g = @TypeGpu.GpuFn::new(
    "g",
    ret=Some(@TypeGpu.WgslType::Vec4f),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Bin(
            @TypeGpu.BinOp::Mul,
            @TypeGpu.Expr::Call("translation4", [
              @TypeGpu.Expr::Call("vec3f", [
                @TypeGpu.Expr::Num("10.0"),
                @TypeGpu.Expr::Num("20.0"),
                @TypeGpu.Expr::Num("30.0"),
              ]),
            ]),
            @TypeGpu.Expr::Call("vec4f", [
              @TypeGpu.Expr::Num("1.0"),
              @TypeGpu.Expr::Num("2.0"),
              @TypeGpu.Expr::Num("3.0"),
              @TypeGpu.Expr::Num("1.0"),
            ]),
          ),
        ),
      ),
    ]),
  )
  assert_eq(
    @TypeGpu.simulate(g, []),
    @TypeGpu.SimValue::VecF([11.0, 22.0, 33.0, 1.0]),
  ) catch {
    err => abort(err.to_string())
  }
}

///|
test "simulate matrix: mat2x2f product and scalar-splat diagonal" {
  let f = @TypeGpu.GpuFn::new(
    "f",
    ret=Some(@TypeGpu.WgslType::Mat2x2f),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Bin(
            @TypeGpu.BinOp::Mul,
            @TypeGpu.Expr::Call("mat2x2f", [
              @TypeGpu.Expr::Num("1.0"),
              @TypeGpu.Expr::Num("2.0"),
              @TypeGpu.Expr::Num("3.0"),
              @TypeGpu.Expr::Num("4.0"),
            ]),
            @TypeGpu.Expr::Call("mat2x2f", [
              @TypeGpu.Expr::Num("5.0"),
              @TypeGpu.Expr::Num("6.0"),
              @TypeGpu.Expr::Num("7.0"),
              @TypeGpu.Expr::Num("8.0"),
            ]),
          ),
        ),
      ),
    ]),
  )
  assert_eq(
    @TypeGpu.simulate(f, []),
    @TypeGpu.SimValue::MatF(2, 2, [23.0, 34.0, 31.0, 46.0]),
  ) catch {
    err => abort(err.to_string())
  }
  let g = @TypeGpu.GpuFn::new(
    "g",
    ret=Some(@TypeGpu.WgslType::Vec4f),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Bin(
            @TypeGpu.BinOp::Mul,
            @TypeGpu.Expr::Call("mat4x4f", [@TypeGpu.Expr::Num("2.0")]),
            @TypeGpu.Expr::Call("vec4f", [
              @TypeGpu.Expr::Num("1.0"),
              @TypeGpu.Expr::Num("2.0"),
              @TypeGpu.Expr::Num("3.0"),
              @TypeGpu.Expr::Num("1.0"),
            ]),
          ),
        ),
      ),
    ]),
  )
  assert_eq(
    @TypeGpu.simulate(g, []),
    @TypeGpu.SimValue::VecF([2.0, 4.0, 6.0, 2.0]),
  ) catch {
    err => abort(err.to_string())
  }
}

///|
test "simulate frexp/modf parts" {
  let f = @TypeGpu.GpuFn::new(
    "f",
    params=[sfp("x")],
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Bin(
            @TypeGpu.BinOp::Add,
            @TypeGpu.Expr::Member(
              @TypeGpu.Expr::Call("frexp", [@TypeGpu.Expr::Var("x")]),
              "mantissa",
            ),
            @TypeGpu.Expr::Call("f32", [
              @TypeGpu.Expr::Member(
                @TypeGpu.Expr::Call("frexp", [@TypeGpu.Expr::Var("x")]),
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
  ) catch {
    err => abort(err.to_string())
  }
  let g = @TypeGpu.GpuFn::new(
    "g",
    params=[sfp("x")],
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Bin(
            @TypeGpu.BinOp::Add,
            @TypeGpu.Expr::Member(
              @TypeGpu.Expr::Call("modf", [@TypeGpu.Expr::Var("x")]),
              "whole",
            ),
            @TypeGpu.Expr::Member(
              @TypeGpu.Expr::Call("modf", [@TypeGpu.Expr::Var("x")]),
              "fract",
            ),
          ),
        ),
      ),
    ]),
  )
  // modf(-1.75): whole = trunc = -1, fract = x - whole = -0.75 -> -1.75
  // (WGSL native modf; parts always sum back to the input)
  assert_eq(
    @TypeGpu.simulate(g, [@TypeGpu.SimValue::Scalar(-1.75)]),
    @TypeGpu.SimValue::Scalar(-1.75),
  ) catch {
    err => abort(err.to_string())
  }
}


///|
test "simulate tail expr + u32 wrap + first bits + ties-even" {
  // tail expression statement becomes the return value (value-returning fn)
  let g = @TypeGpu.GpuFn::new(
    "tailf",
    params=[sfp("x")],
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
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
    @TypeGpu.simulate(g, [@TypeGpu.SimValue::Scalar(2.5)]),
    @TypeGpu.SimValue::Scalar(4.0),
  )
  // u32 product stays exact (no Double funnel): 0xFFFFFFFF^2 mod 2^32 = 1
  let m = @TypeGpu.GpuFn::new(
    "mul",
    params=[sup("a"), sup("b")],
    ret=Some(@TypeGpu.WgslType::U32),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Bin(
            @TypeGpu.BinOp::Mul,
            @TypeGpu.Expr::Var("a"),
            @TypeGpu.Expr::Var("b"),
          ),
        ),
      ),
    ]),
  )
  assert_eq(
    @TypeGpu.simulate(
      m,
      [
        @TypeGpu.SimValue::UInt(0xFFFFFFFFU),
        @TypeGpu.SimValue::UInt(0xFFFFFFFFU),
      ],
    ),
    @TypeGpu.SimValue::UInt(1U),
  )
  // firstLeadingBit(0) = 0xFFFFFFFF (index semantics, WGSL)
  let flb = @TypeGpu.GpuFn::new(
    "flb",
    params=[sup("a")],
    ret=Some(@TypeGpu.WgslType::U32),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(@TypeGpu.Expr::Call("firstLeadingBit", [@TypeGpu.Expr::Var("a")])),
      ),
    ]),
  )
  assert_eq(
    @TypeGpu.simulate(flb, [@TypeGpu.SimValue::UInt(0U)]),
    @TypeGpu.SimValue::UInt(0xFFFFFFFFU),
  )
  // round ties-to-even: round(2.5) = 2, round(3.5) = 4
  let r = @TypeGpu.GpuFn::new(
    "rnd",
    params=[sfp("x")],
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(@TypeGpu.Expr::Call("round", [@TypeGpu.Expr::Var("x")])),
      ),
    ]),
  )
  assert_eq(
    @TypeGpu.simulate(r, [@TypeGpu.SimValue::Scalar(2.5)]),
    @TypeGpu.SimValue::Scalar(2.0),
  )
  assert_eq(
    @TypeGpu.simulate(r, [@TypeGpu.SimValue::Scalar(3.5)]),
    @TypeGpu.SimValue::Scalar(4.0),
  )
}
