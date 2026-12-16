///|
/// Typed shader AST mirroring the `tinyest` serialized form used by
/// the TypeScript TypeGPU build plugin (see `tinyest.mbt` for the
/// wire encoding and numeric kind codes). The MoonBit generator
/// (`scripts/gen_typegpu.mbtx`) produces these nodes from marked
/// MoonBit functions; hand-written code may also build them directly.

///|
#derive(Eq, Debug)
pub(all) enum BinOp {
  Add
  Sub
  Mul
  Div
  Mod
  Eq
  NotEq
  Lt
  LtEq
  Gt
  GtEq
}

///|
#derive(Eq, Debug)
pub(all) enum LogOp {
  And
  Or
  Coalesce
}

///|
#derive(Eq, Debug)
pub(all) enum UnOp {
  Neg
  Not
  BitNot
  Plus
}

///|
#derive(Eq, Debug)
pub(all) enum Expr {
  /// Numeric literal kept as source text (normalized at serialization).
  Num(String)
  Bool(Bool)
  Null
  Str(String)
  Var(String)
  Bin(BinOp, Expr, Expr)
  Log(LogOp, Expr, Expr)
  Un(UnOp, Expr)
  Ternary(Expr, Expr, Expr)
  Index(Expr, Expr)
  Member(Expr, String)
  /// Callee is a dotted name (`"d.vec2f"`, `"std.cos"`, `"obj.mod"`)
  /// when it is a plain/member chain, matching the tinyest encoding.
  Call(String, Array[Expr])
  ArrayLit(Array[Expr])
  ObjectLit(Array[(String, Expr)])
}

///|
#derive(Eq, Debug)
pub(all) enum Stmt {
  Block(Array[Stmt])
  Let(String, Bool, Expr) // name, mutable, init
  Assign(Expr, String, Expr) // target, op ("=", "+=", …), value
  ExprStmt(Expr)
  Return(Expr?)
  If(Expr, Stmt, Stmt?)
  For(Stmt, Expr, Stmt, Stmt) // init, cond, update, body
  ForOf(String, Bool, Expr, Stmt) // name, mutable, iterable, body
  Break
  Continue
  Switch(Expr, Array[(Expr?, Stmt)])
  Postfix(String, Expr) // "++" / "--"
}

///|
#derive(Eq, Debug)
pub(all) enum WgslType {
  F32
  I32
  U32
  Bool
  Vec2f
  Vec3f
  Vec4f
  Mat4f
  ArrayOf(WgslType)
  Vec2u
  Vec3u
  Vec4u
  Vec2i
  Vec3i
  Vec4i
}

///|
#derive(Eq, Debug)
pub(all) struct Param {
  name : String
  ty : WgslType
}

///|
/// An external value captured by a `GpuFn` (comptime constants are
/// inlined at lowering; `FnRef` names a WGSL function provided by the
/// host).
#derive(Eq, Debug)
pub(all) enum External {
  F64(Double)
  I64(Int64)
  Bool(Bool)
  Vec2F(Double, Double)
  Vec3F(Double, Double, Double)
  Vec4F(Double, Double, Double, Double)
  FnRef(String)
}

///|
/// Shader entry point kind. `Compute(x, y, z)` carries the WGSL
/// `@workgroup_size(x, y, z)` dimensions. Vertex/Fragment entries
/// keep the historical bare-`fn` WGSL lowering (hosts select the
/// pipeline stage outside the function text), so existing goldens
/// are unchanged; only compute entries gain an attribute line.
#derive(Eq, Debug)
pub(all) enum EntryKind {
  Vertex
  Fragment
  Compute(Int, Int, Int)
}

///|
/// A registered shader function: name, typed params, tinyest body,
/// and captured externals by dotted path (`"ext.comptime"`,
/// `"countMutable"`, …).
///
/// `storage` lists runtime-sized storage buffers by name and element
/// type, in declaration order: `("cells", WgslType::U32)` lowers to
/// `@group(0) @binding(0) var<storage, read_write> cells: array<u32>;`
/// (binding = index in this array, 0-based; for compute modules the
/// whole bind-group layout is app-defined, so the sprite bindings
/// GpuCore reserves at 0-3 do not apply). Storage is a dedicated
/// ordered field rather than an `External` variant because binding
/// order must be deterministic (an externals `Map` has none) and
/// because adding an `External` variant would require touching
/// `tinyest.mbt`'s exhaustive `ser_external` match, which is outside
/// this change's file ownership.
///
/// Entry kind is WGSL-lowering metadata: `GpuFn::to_tinyest`
/// (in `tinyest.mbt`) deliberately omits it — the `{v:2, ...}`
/// tinyest format has no entry-kind field and no compute precedent
/// was found in the TSRS `theirs.ts` snapshots, so omitting it keeps
/// every existing vertex/fragment tinyest golden byte-identical.
pub struct GpuFn {
  name : String
  params : Array[Param]
  ret : WgslType?
  entry : EntryKind
  body : Stmt
  externals : Map[String, External]
  storage : Array[(String, WgslType)]
}

///|
pub fn GpuFn::new(
  name : String,
  params~ : Array[Param] = [],
  ret~ : WgslType? = None,
  entry~ : EntryKind = Fragment,
  body~ : Stmt,
  externals~ : Map[String, External] = {},
  storage~ : Array[(String, WgslType)] = [],
) -> GpuFn {
  { name, params, ret, entry, body, externals, storage, }
}
