///|
/// Common shader-entry helpers mirroring upstream TypeGPU's
/// `d.fullScreenTriangle` free function, built directly from the
/// typed AST (`GpuFn`/`Stmt`/`Expr` constructors).

///|
/// Vertex entry that rasterizes one fullscreen triangle from the
/// builtin vertex index alone (no vertex buffers): clip positions
/// `(-1,-1)`, `(3,-1)`, `(-1,3)` are selected by `vertex_index % 3`
/// from a constant `vec2f` array literal, and `z = 0, w = 1` are
/// appended. Lowers to:
///
/// ```wgsl
/// @vertex
/// fn full_screen_triangle(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4f {
///   let positions = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
///   return vec4f(positions[(vi % u32(3))], 0.0, 1.0);
/// }
/// ```
pub fn full_screen_triangle() -> GpuFn {
  GpuFn::new(
    "full_screen_triangle",
    params=[{ name: "vi", ty: U32, }],
    param_attrs=[
      { location: None, builtin: Some("vertex_index"), interpolate: None, },
    ],
    ret=Some(Vec4f),
    ret_attr=Some("builtin(position)"),
    entry=Vertex,
    body=Stmt::Block([
      Stmt::Let(
        "positions",
        false,
        Expr::ArrayLit([
          Expr::Call("vec2f", [Expr::Num("-1.0"), Expr::Num("-1.0")]),
          Expr::Call("vec2f", [Expr::Num("3.0"), Expr::Num("-1.0")]),
          Expr::Call("vec2f", [Expr::Num("-1.0"), Expr::Num("3.0")]),
        ]),
      ),
      Stmt::Return(
        Some(
          Expr::Call("vec4f", [
            Expr::Index(
              Expr::Var("positions"),
              Expr::Bin(BinOp::Mod, Expr::Var("vi"), Expr::Num("3")),
            ),
            Expr::Num("0.0"),
            Expr::Num("1.0"),
          ]),
        ),
      ),
    ]),
  )
}

///|
/// Fullscreen triangle with a `uv` varying: struct return IO with
/// `@builtin(position)` clip position (from `vertex_index % 3`
/// over the same constant triangle) and `@location(0)` uv remapped
/// from clip space (`uv = pos * 0.5 + 0.5`, z/w preserved in pos).
/// Lowers to:
///
/// ```wgsl
/// struct full_screen_triangle_uv_out {
///   @builtin(position) pos: vec4f,
///   @location(0) uv: vec2f,
/// };
/// @vertex
/// fn full_screen_triangle_uv(@builtin(vertex_index) vi: u32) -> full_screen_triangle_uv_out {
///   let positions = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
///   let p = positions[(vi % u32(3))];
///   return full_screen_triangle_uv_out(vec4f(p, 0.0, 1.0), vec2f((p.x * 0.5) + 0.5, (p.y * 0.5) + 0.5));
/// }
/// ```
pub fn full_screen_triangle_uv() -> GpuFn {
  GpuFn::new(
    "full_screen_triangle_uv",
    params=[{ name: "vi", ty: U32, }],
    param_attrs=[
      { location: None, builtin: Some("vertex_index"), interpolate: None, },
    ],
    ret_fields=[
      {
        name: "pos",
        ty: Vec4f,
        attr: { location: None, builtin: Some("position"), interpolate: None, },
      },
      {
        name: "uv",
        ty: Vec2f,
        attr: { location: Some(0), builtin: None, interpolate: None, },
      },
    ],
    entry=Vertex,
    body=Stmt::Block([
      Stmt::Let(
        "p",
        false,
        Expr::Index(
          Expr::ArrayLit([
            Expr::Call("vec2f", [Expr::Num("-1.0"), Expr::Num("-1.0")]),
            Expr::Call("vec2f", [Expr::Num("3.0"), Expr::Num("-1.0")]),
            Expr::Call("vec2f", [Expr::Num("-1.0"), Expr::Num("3.0")]),
          ]),
          Expr::Bin(BinOp::Mod, Expr::Var("vi"), Expr::Num("3")),
        ),
      ),
      Stmt::Return(
        Some(
          Expr::ObjectLit([
            (
              "pos",
              Expr::Call("vec4f", [
                Expr::Var("p"),
                Expr::Num("0.0"),
                Expr::Num("1.0"),
              ]),
            ),
            (
              "uv",
              Expr::Call("vec2f", [
                Expr::Bin(
                  BinOp::Add,
                  Expr::Bin(
                    BinOp::Mul,
                    Expr::Member(Expr::Var("p"), "x"),
                    Expr::Num("0.5"),
                  ),
                  Expr::Num("0.5"),
                ),
                Expr::Bin(
                  BinOp::Add,
                  Expr::Bin(
                    BinOp::Mul,
                    Expr::Member(Expr::Var("p"), "y"),
                    Expr::Num("0.5"),
                  ),
                  Expr::Num("0.5"),
                ),
              ]),
            ),
          ]),
        ),
      ),
    ]),
  )
}
