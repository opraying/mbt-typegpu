///|
/// Snapshot tests mirroring TSRS `ts_ext_typegpu` cases
/// (upstream TypeGPU plugin tests, pinned at `fc85681e`).
/// `to_tinyest` output is compared whitespace-insensitively against
/// the `theirs.ts` AST serializations; WGSL goldens are authored from
/// the same inputs' semantics.

///|
fn strip_ws(s : String) -> String {
  let b = StringBuilder()
  let mut in_str = false
  let mut esc = false
  for c in s {
    if esc {
      b.write_char(c)
      esc = false
    } else if in_str && c == '\\' {
      b.write_char(c)
      esc = true
    } else if c == '"' {
      in_str = !in_str
      b.write_char(c)
    } else if in_str || !c.is_whitespace() {
      b.write_char(c)
    }
  }
  b.to_string()
}

///|
fn assert_tinyest(f : @TypeGpu.GpuFn, expected : String) -> Unit {
  assert_eq(strip_ws(f.to_tinyest()), strip_ws(expected)) catch {
    err => abort(err.to_string())
  }
}

///|
fn fp(name : String) -> @TypeGpu.Param {
  { name, ty: @TypeGpu.WgslType::F32, }
}

///|
test "tinyest logical operators (TSRS tinyest-ast-logical)" {
  let f = @TypeGpu.GpuFn::new(
    "f",
    params=[fp("a"), fp("b"), fp("c")],
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Log(
            @TypeGpu.LogOp::Or,
            @TypeGpu.Expr::Log(
              @TypeGpu.LogOp::And,
              @TypeGpu.Expr::Var("a"),
              @TypeGpu.Expr::Var("b"),
            ),
            @TypeGpu.Expr::Log(
              @TypeGpu.LogOp::Coalesce,
              @TypeGpu.Expr::Var("c"),
              @TypeGpu.Expr::Var("a"),
            ),
          ),
        ),
      ),
    ]),
  )
  assert_tinyest(
    f, "{v:2,name:\"f\",ast:{params:[{type:\"i\",name:\"a\"},{type:\"i\",name:\"b\"},{type:\"i\",name:\"c\"}],body:[0,[[10,[3,[3,\"a\",\"&&\",\"b\"],\"||\",[3,\"c\",\"??\",\"a\"]]]]]},externals:{}}",
  )
}

///|
test "tinyest unary + ternary (TSRS tinyest-ast-unary)" {
  let f = @TypeGpu.GpuFn::new(
    "f",
    params=[fp("a"), { name: "b", ty: @TypeGpu.WgslType::Bool, }],
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Let(
        "x",
        false,
        @TypeGpu.Expr::Un(@TypeGpu.UnOp::Neg, @TypeGpu.Expr::Var("a")),
      ),
      @TypeGpu.Stmt::Let(
        "y",
        false,
        @TypeGpu.Expr::Un(@TypeGpu.UnOp::Not, @TypeGpu.Expr::Var("b")),
      ),
      @TypeGpu.Stmt::Let(
        "z",
        false,
        @TypeGpu.Expr::Un(@TypeGpu.UnOp::BitNot, @TypeGpu.Expr::Var("a")),
      ),
      @TypeGpu.Stmt::Let(
        "w",
        false,
        @TypeGpu.Expr::Un(@TypeGpu.UnOp::Plus, @TypeGpu.Expr::Var("a")),
      ),
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Bin(
            @TypeGpu.BinOp::Add,
            @TypeGpu.Expr::Bin(
              @TypeGpu.BinOp::Add,
              @TypeGpu.Expr::Bin(
                @TypeGpu.BinOp::Add,
                @TypeGpu.Expr::Var("x"),
                @TypeGpu.Expr::Ternary(
                  @TypeGpu.Expr::Var("y"),
                  @TypeGpu.Expr::Num("1"),
                  @TypeGpu.Expr::Num("0"),
                ),
              ),
              @TypeGpu.Expr::Var("z"),
            ),
            @TypeGpu.Expr::Var("w"),
          ),
        ),
      ),
    ]),
  )
  assert_tinyest(
    f, "{v:2,name:\"f\",ast:{params:[{type:\"i\",name:\"a\"},{type:\"i\",name:\"b\"}],body:[0,[[13,\"x\",[4,\"-\",\"a\"]],[13,\"y\",[4,\"!\",\"b\"]],[13,\"z\",[4,\"~\",\"a\"]],[13,\"w\",[4,\"+\",\"a\"]],[10,[1,[1,[1,\"x\",\"+\",[105,\"y\",[5,\"1\"],[5,\"0\"]]],\"+\",\"z\"],\"+\",\"w\"]]]]},externals:{}}",
  )
}

///|
test "tinyest literals (TSRS tinyest-ast-literals)" {
  let f = @TypeGpu.GpuFn::new(
    "f",
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Let("a", false, @TypeGpu.Expr::Num("1")),
      @TypeGpu.Stmt::Let("b", false, @TypeGpu.Expr::Num("1.5")),
      @TypeGpu.Stmt::Let("c", false, @TypeGpu.Expr::Num("0x10")),
      @TypeGpu.Stmt::Let("d", false, @TypeGpu.Expr::Num("1e3")),
      @TypeGpu.Stmt::Let("e", false, @TypeGpu.Expr::Bool(true)),
      @TypeGpu.Stmt::Let("g", false, @TypeGpu.Expr::Bool(false)),
      @TypeGpu.Stmt::Let("h", false, @TypeGpu.Expr::Null),
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Bin(
            @TypeGpu.BinOp::Add,
            @TypeGpu.Expr::Bin(
              @TypeGpu.BinOp::Add,
              @TypeGpu.Expr::Bin(
                @TypeGpu.BinOp::Add,
                @TypeGpu.Expr::Var("a"),
                @TypeGpu.Expr::Var("b"),
              ),
              @TypeGpu.Expr::Var("c"),
            ),
            @TypeGpu.Expr::Var("d"),
          ),
        ),
      ),
    ]),
  )
  assert_tinyest(
    f, "{v:2,name:\"f\",ast:{params:[],body:[0,[[13,\"a\",[5,\"1\"]],[13,\"b\",[5,\"1.5\"]],[13,\"c\",[5,\"16\"]],[13,\"d\",[5,\"1000\"]],[13,\"e\",true],[13,\"g\",false],[13,\"h\",[106]],[10,[1,[1,[1,\"a\",\"+\",\"b\"],\"+\",\"c\"],\"+\",\"d\"]]]]},externals:{}}",
  )
}

///|
test "tinyest index access (TSRS tinyest-ast-index-access)" {
  let f = @TypeGpu.GpuFn::new(
    "f",
    params=[
      { name: "a", ty: @TypeGpu.WgslType::ArrayOf(@TypeGpu.WgslType::F32), },
      { name: "i", ty: @TypeGpu.WgslType::I32, },
      fp("o"),
    ],
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Let(
        "x",
        false,
        @TypeGpu.Expr::Index(@TypeGpu.Expr::Var("a"), @TypeGpu.Expr::Var("i")),
      ),
      @TypeGpu.Stmt::Let(
        "y",
        false,
        @TypeGpu.Expr::Index(@TypeGpu.Expr::Var("o"), @TypeGpu.Expr::Str("k")),
      ),
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Bin(
            @TypeGpu.BinOp::Add,
            @TypeGpu.Expr::Var("x"),
            @TypeGpu.Expr::Var("y"),
          ),
        ),
      ),
    ]),
  )
  assert_tinyest(
    f, "{v:2,name:\"f\",ast:{params:[{type:\"i\",name:\"a\"},{type:\"i\",name:\"i\"},{type:\"i\",name:\"o\"}],body:[0,[[13,\"x\",[8,\"a\",\"i\"]],[13,\"y\",[8,\"o\",[103,\"k\"]]],[10,[1,\"x\",\"+\",\"y\"]]]]},externals:{}}",
  )
}

///|
test "tinyest numeric ops + external assign (TSRS use-gpu-directive-transforms-numeric-operations)" {
  let f = @TypeGpu.GpuFn::new(
    "main",
    params=[fp("a"), fp("b")],
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Let(
        "c",
        true,
        @TypeGpu.Expr::Bin(
          @TypeGpu.BinOp::Add,
          @TypeGpu.Expr::Bin(
            @TypeGpu.BinOp::Add,
            @TypeGpu.Expr::Var("a"),
            @TypeGpu.Expr::Var("b"),
          ),
          @TypeGpu.Expr::Num("2"),
        ),
      ),
      @TypeGpu.Stmt::Assign(
        @TypeGpu.Expr::Var("c"),
        "+=",
        @TypeGpu.Expr::Bin(
          @TypeGpu.BinOp::Mul,
          @TypeGpu.Expr::Num("2"),
          @TypeGpu.Expr::Var("b"),
        ),
      ),
      @TypeGpu.Stmt::Assign(
        @TypeGpu.Expr::Member(@TypeGpu.Expr::Var("countMutable"), "$"),
        "+=",
        @TypeGpu.Expr::Num("3"),
      ),
    ]),
    externals={ "countMutable": @TypeGpu.External::FnRef("countMutable") },
  )
  assert_tinyest(
    f, "{v:2,name:\"main\",ast:{params:[{type:\"i\",name:\"a\"},{type:\"i\",name:\"b\"}],body:[0,[[12,\"c\",[1,[1,\"a\",\"+\",\"b\"],\"+\",[5,\"2\"]]],[2,\"c\",\"+=\",[1,[5,\"2\"],\"*\",\"b\"]],[2,[7,\"countMutable\",\"$\"],\"+=\",[5,\"3\"]]]]},externals:{\"countMutable\":() => countMutable}}",
  )
}

///|
test "wgsl logical + ternary" {
  let f = @TypeGpu.GpuFn::new(
    "f",
    params=[
      { name: "a", ty: @TypeGpu.WgslType::F32, },
      { name: "b", ty: @TypeGpu.WgslType::Bool, },
    ],
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Let(
        "x",
        false,
        @TypeGpu.Expr::Un(@TypeGpu.UnOp::Neg, @TypeGpu.Expr::Var("a")),
      ),
      @TypeGpu.Stmt::Let(
        "y",
        false,
        @TypeGpu.Expr::Un(@TypeGpu.UnOp::Not, @TypeGpu.Expr::Var("b")),
      ),
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Bin(
            @TypeGpu.BinOp::Add,
            @TypeGpu.Expr::Var("x"),
            @TypeGpu.Expr::Ternary(
              @TypeGpu.Expr::Var("y"),
              @TypeGpu.Expr::Num("1"),
              @TypeGpu.Expr::Num("0"),
            ),
          ),
        ),
      ),
    ]),
  )
  assert_eq(
    f.to_wgsl(),
    "fn f(a: f32, b: bool) -> f32 {\n  let x = -(a);\n  let y = !(b);\n  return (x + f32(select(0, 1, y)));\n}\n",
  )
}

///|
test "wgsl break/continue loop (TSRS tinyest-ast-break-continue)" {
  let f = @TypeGpu.GpuFn::new(
    "f",
    params=[{ name: "a", ty: @TypeGpu.WgslType::I32, }],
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
  assert_eq(
    f.to_wgsl(),
    "fn f(a: i32) -> i32 {\n  var s = 0;\n  for (var i = 0; (i < a); i++) {\n    if ((i == 2)) {\n      continue;\n    }\n    if ((i == 5)) {\n      break;\n    }\n    s += i;\n  }\n  return s;\n}\n",
  )
}

///|
test "wgsl switch (TSRS tinyest-ast-switch)" {
  let f = @TypeGpu.GpuFn::new(
    "f",
    params=[{ name: "a", ty: @TypeGpu.WgslType::I32, }],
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
    f.to_wgsl(),
    "fn f(a: i32) -> i32 {\n  switch (a) {\n    case 1: {\n      return 10;\n    }\n    case 2: {\n      return 20;\n    }\n    default: {\n      return 0;\n    }\n  }\n}\n",
  )
}

///|
test "schema layout: uniform struct offsets and sizes" {
  let pfields : Array[(String, @TypeGpu.Layout)] = [
    ("a", @TypeGpu.Layout::F32),
    ("v", @TypeGpu.Layout::Vec3f),
    ("b", @TypeGpu.Layout::F32),
  ]
  let params = @TypeGpu.StructOf("Params", pfields)
  assert_eq(@TypeGpu.size_of(params, Uniform), 32)
  assert_eq(@TypeGpu.field_offsets(pfields, Uniform), [0, 16, 28])
  assert_eq(
    @TypeGpu.wgsl_struct(params),
    "struct Params {\n  a: f32,\n  v: vec3f,\n  b: f32,\n}",
  )
  let ffields : Array[(String, @TypeGpu.Layout)] = [
    ("x", @TypeGpu.Layout::F32),
    ("y", @TypeGpu.Layout::F32),
    ("z", @TypeGpu.Layout::F32),
  ]
  let floats = @TypeGpu.StructOf("Floats", ffields)
  assert_eq(@TypeGpu.size_of(floats, Uniform), 12)
  assert_eq(@TypeGpu.field_offsets(ffields, Uniform), [0, 4, 8])
}

///|
test "schema pack: f32 struct bytes little-endian" {
  let layout = @TypeGpu.StructOf("P", [
    ("a", @TypeGpu.Layout::F32),
    ("b", @TypeGpu.Layout::F32),
  ])
  let bytes = @TypeGpu.pack(
    layout,
    @TypeGpu.Value::FieldsOf([
      @TypeGpu.Value::ScalarF(1.0),
      @TypeGpu.Value::ScalarF(2.0),
    ]),
  )
  assert_eq(bytes.length(), 8)
  // 1.0f32 LE = 00 00 80 3F, 2.0f32 LE = 00 00 00 40
  assert_eq(bytes[2], b'\x80')
  assert_eq(bytes[3], b'\x3f')
  assert_eq(bytes[7], b'\x40')
}

///|
test "wgsl tail if-expression lowers to branch returns" {
  let f = @TypeGpu.GpuFn::new(
    "pick",
    params=[fp("n"), fp("phase")],
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::If(
        @TypeGpu.Expr::Bin(
          @TypeGpu.BinOp::Lt,
          @TypeGpu.Expr::Var("n"),
          @TypeGpu.Expr::Var("phase"),
        ),
        @TypeGpu.Stmt::Block([
          @TypeGpu.Stmt::ExprStmt(@TypeGpu.Expr::Num("0.0")),
        ]),
        Some(
          @TypeGpu.Stmt::Block([
            @TypeGpu.Stmt::ExprStmt(@TypeGpu.Expr::Num("1.0")),
          ]),
        ),
      ),
    ]),
  )
  let wgsl = f.to_wgsl()
  assert_eq(wgsl.contains("return 0.0;"), true) catch {
    err => abort(err.to_string())
  }
  assert_eq(wgsl.contains("return 1.0;"), true) catch {
    err => abort(err.to_string())
  }
}

///|
test "wgsl tail if-expression with multi-statement branch returns" {
  let f = @TypeGpu.GpuFn::new(
    "pick2",
    params=[fp("x")],
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::If(
        @TypeGpu.Expr::Bin(
          @TypeGpu.BinOp::Lt,
          @TypeGpu.Expr::Var("x"),
          @TypeGpu.Expr::Num("0.5"),
        ),
        @TypeGpu.Stmt::Block([
          @TypeGpu.Stmt::ExprStmt(@TypeGpu.Expr::Num("0.0")),
        ]),
        Some(
          @TypeGpu.Stmt::Block([
            @TypeGpu.Stmt::Let("w", false, @TypeGpu.Expr::Num("1.0")),
            @TypeGpu.Stmt::ExprStmt(@TypeGpu.Expr::Var("w")),
          ]),
        ),
      ),
    ]),
  )
  let wgsl = f.to_wgsl()
  assert_eq(wgsl.contains("return 0.0;"), true) catch {
    err => abort(err.to_string())
  }
  assert_eq(wgsl.contains("return w;"), true) catch {
    err => abort(err.to_string())
  }
}

///|
test "reserved WGSL names are renamed on emit (smooth keyword, _ loop var)" {
  let f = @TypeGpu.GpuFn::new(
    "k",
    params=[fp("a")],
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Let("smooth", false, @TypeGpu.Expr::Var("a")),
      @TypeGpu.Stmt::For(
        @TypeGpu.Stmt::Let("_", true, @TypeGpu.Expr::Num("0")),
        @TypeGpu.Expr::Bin(
          @TypeGpu.BinOp::Lt,
          @TypeGpu.Expr::Var("_"),
          @TypeGpu.Expr::Num("5"),
        ),
        @TypeGpu.Stmt::Postfix("++", @TypeGpu.Expr::Var("_")),
        @TypeGpu.Stmt::Block([
          @TypeGpu.Stmt::Assign(
            @TypeGpu.Expr::Var("smooth"),
            "=",
            @TypeGpu.Expr::Var("smooth"),
          ),
        ]),
      ),
      @TypeGpu.Stmt::Return(Some(@TypeGpu.Expr::Var("smooth"))),
    ]),
  )
  let wgsl = f.to_wgsl()
  assert_eq(wgsl.contains("let smooth_ ="), true) catch {
    err => abort(err.to_string())
  }
  assert_eq(wgsl.contains("for (var _i = 0; (_i < 5); _i++)"), true) catch {
    err => abort(err.to_string())
  }
  assert_eq(wgsl.contains("return smooth_;"), true) catch {
    err => abort(err.to_string())
  }
}
