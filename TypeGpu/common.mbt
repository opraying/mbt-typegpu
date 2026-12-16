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
