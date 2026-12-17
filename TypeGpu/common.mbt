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

///|
/// Interleave homogeneous SoA `Double` channels (`[ch0, ch1, ...]`, all of equal
/// length `N`) into tight IEEE-754 little-endian `f32` AoS vertex/buffer bytes.
pub fn pack_soa_f32(channels : ArrayView[ArrayView[Double]]) -> Bytes {
  if channels.is_empty() {
    return Bytes::make(0, b'\x00')
  }
  let n = channels[0].length()
  for c in 1..<channels.length() {
    if channels[c].length() != n {
      abort(
        "TypeGpu common pack_soa_f32: channel \{c} length \{channels[c].length()} != \{n}",
      )
    }
  }
  let w = @gpu.ByteWriter::new(capacity=(n * channels.length() * 4).max(16))
  for i in 0..<n {
    for c in 0..<channels.length() {
      w.put_f32_double(channels[c][i])
    }
  }
  w.bytes_view().to_owned()
}

///|
/// Interleave named SoA field channels into AoS bytes laid out as `elem_layout`
/// in `space` (`StructOf` or `UnstructOf` — `ArrayOf`/`DisarrayOf` count derives
/// directly from channel length `N`).
pub fn write_channels(
  elem_layout : Layout,
  channels : ArrayView[(String, ArrayView[Value])],
  space~ : AddressSpace = Storage,
) -> Bytes {
  let unwrapped = unwrap_layout_decorators(elem_layout)
  let field_names = match unwrapped {
    StructOf(_, fs) | UnstructOf(fs) => fs.map(p => p.0)
    _ =>
      abort(
        "TypeGpu common write_channels: expected StructOf or UnstructOf element layout",
      )
  }
  if channels.is_empty() {
    if field_names.is_empty() {
      return Bytes::make(0, b'\x00')
    }
    abort("TypeGpu common write_channels: missing channel '\{field_names[0]}'")
  }
  let ch_map : Map[String, ArrayView[Value]] = Map([])
  let mut count = -1
  for pair in channels {
    let (fname, vals) = pair
    if !field_names.contains(fname) {
      abort("TypeGpu common write_channels: unknown channel '\{fname}'")
    }
    if ch_map.contains(fname) {
      abort("TypeGpu common write_channels: duplicate channel '\{fname}'")
    }
    if count < 0 {
      count = vals.length()
    } else if vals.length() != count {
      abort(
        "TypeGpu common write_channels: channel '\{fname}' length \{vals.length()} != \{count}",
      )
    }
    ch_map[fname] = vals
  }
  for fname in field_names {
    if !ch_map.contains(fname) {
      abort("TypeGpu common write_channels: missing channel '\{fname}'")
    }
  }
  let elems : Array[Value] = Array(capacity=count.max(0))
  for i in 0..<count.max(0) {
    let fields : Array[Value] = Array(capacity=field_names.length())
    for fname in field_names {
      fields.push(ch_map.get(fname).unwrap()[i])
    }
    elems.push(FieldsOf(fields))
  }
  let seq_layout = match unwrapped {
    UnstructOf(_) => DisarrayOf(elem_layout, count.max(0))
    _ => ArrayOf(elem_layout, count.max(0))
  }
  pack(seq_layout, ElemsOf(elems), space~)
}
