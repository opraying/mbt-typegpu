///|
/// Typed shader AST mirroring the `tinyest` serialized form used by
/// the TypeScript TypeGPU build plugin (see `tinyest.mbt` for the
/// wire encoding and numeric kind codes). The MoonBit generator
/// (`scripts/prebuild.mbtx`) produces these nodes from marked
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
  BitAnd
  BitOr
  BitXor
  Shl
  Shr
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
  While(Expr, Stmt) // cond, body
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
  // f16 family (`enable f16` in WGSL): appended after the original
  // variants so existing variant order (and any order-sensitive
  // serialization) is undisturbed.
  F16
  Vec2h
  Vec3h
  Vec4h
  Vec2b
  Vec3b
  Vec4b
  Mat2x2f
  Mat3x3f
  AtomicU32
  AtomicI32
  AtomicVec2u
  Texture2d
  Texture2dArray
  Texture3d
  TextureCube
  TextureDepth2d
  TextureMultisampled2d
  /// `(format, access)` spelled as WGSL template arguments, e.g.
  /// `("rgba8unorm", "write")` -> `texture_storage_2d<rgba8unorm, write>`.
  StorageTexture2d(String, String)
  SamplerT
  ComparisonSamplerT
  /// Named WGSL struct type (`name`, ordered `fields`).
  Struct(String, Array[(String, WgslType)])
  /// WGSL pointer type (`addr_space` e.g. `"function"` or `"storage, read_write"`, `inner`).
  Ptr(String, WgslType)
}

///|
/// Resource binding kind for a `@group(g) @binding(b)` WGSL declaration.
#derive(Eq, Debug)
pub(all) enum BindingKind {
  Uniform(WgslType)
  StorageRead(WgslType)
  StorageReadWrite(WgslType)
  StorageStruct(WgslType)
  Texture(WgslType)
  Sampler
  ComparisonSampler
  StorageTexture(String, String)
}

///|
/// A `@group(g) @binding(b)` shader resource binding declaration.
#derive(Eq, Debug)
pub(all) struct ShaderBinding {
  group : UInt32
  binding : UInt32
  name : String
  kind : BindingKind
}

///|
/// Module-scope shader variable declaration (`const`, `var<private>`, or
/// `var<workgroup>`).
#derive(Eq, Debug)
pub(all) enum ShaderVar {
  Const(String, WgslType, Expr)
  Private(String, WgslType, Expr?)
  Workgroup(String, WgslType)
}

///|
#derive(Eq, Debug)
pub(all) struct Param {
  name : String
  ty : WgslType
}

///|
/// Per-parameter entry-point decoration (TypeGPU's `d.location /
/// d.builtin / d.interpolate` parameter attributes): all fields
/// optional, an all-`None` value decorates nothing. `location` is
/// the `@location(n)` slot, `builtin` the bare `@builtin(name)`
/// name (e.g. `"vertex_index"`, `"position"`), and `interpolate`
/// the RAW parenthesized content of `@interpolate(...)` — e.g.
/// `"flat"` or `"perspective, center"` — emitted verbatim. WGSL
/// attribute order at emission is `@location @builtin
/// @interpolate`, skipping absent parts.
#derive(Eq, Debug)
pub(all) struct ParamAttr {
  location : Int32?
  builtin : String?
  interpolate : String?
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
/// emit their `@vertex`/`@fragment` stage line ONLY when the
/// function carries entry decorations (any present `ParamAttr`
/// field or a `ret_attr`); undecorated vertex/fragment functions
/// keep the historical bare-`fn` lowering (hosts select the
/// pipeline stage outside the function text), so every existing
/// golden stays byte-identical. This presence rule is a deliberate
/// compat deviation from upstream TypeGPU, which always emits the
/// stage line for `vertexFn`/`fragmentFn` results. Compute entries
/// always emit `@compute @workgroup_size(...)`.
#derive(Eq, Debug)
pub(all) enum EntryKind {
  Vertex
  Fragment
  Compute(Int32, Int32, Int32)
}

///|
/// One field of a struct-valued entry return (vertex outputs /
/// fragment inputs): a name, a type, and its attributes (reusing
/// `ParamAttr` for `@location`/`@builtin`/`@interpolate`).
#derive(Eq, Debug)
pub(all) struct RetField {
  name : String
  ty : WgslType
  attr : ParamAttr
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
/// `param_attrs` runs parallel to `params`: entry `i` decorates
/// parameter `i` (an empty array, a shorter array, or an all-`None`
/// entry all mean "no decoration" for the affected parameters).
/// `ret_attr` decorates the return value with its full inner text
/// (no `@`), e.g. `"location(0)"` or `"builtin(position)"`, emitted
/// as `-> @<ret_attr> <type>`.
///
/// Entry kind is WGSL-lowering metadata: `GpuFn::to_tinyest`
/// (in `tinyest.mbt`) deliberately omits it — the `{v:2, ...}`
/// tinyest format has no entry-kind field and no compute precedent
/// was found in the TSRS `theirs.ts` snapshots, so omitting it keeps
/// every existing vertex/fragment tinyest golden byte-identical.
/// `param_attrs`/`ret_attr` are likewise not serialized (the
/// format has nowhere to put WGSL entry decorations).
pub struct GpuFn {
  name : String
  params : Array[Param]
  ret : WgslType?
  entry : EntryKind
  body : Stmt
  externals : Map[String, External]
  storage : Array[(String, WgslType)]
  param_attrs : Array[ParamAttr]
  ret_attr : String?
  /// Struct-valued return fields (vertex outputs). When non-empty,
  /// the entry returns `struct <fn>_out { ... }` instead of the
  /// scalar `ret`/`ret_attr` form.
  ret_fields : Array[RetField]
  /// Emit the `@vertex`/`@fragment` stage line even without
  /// attributes (pipeline entry points set this; bare helper fns
  /// keep the historical bare-`fn` lowering).
  as_entry : Bool
  /// Generalized `@group(g) @binding(b)` resource declarations.
  bindings : Array[ShaderBinding]
  /// Module-scope `const`, `var<private>`, and `var<workgroup>` declarations.
  module_vars : Array[ShaderVar]
  /// Helper `GpuFn`s called by this function (emitted transitively by `resolve_module`).
  deps : Array[GpuFn]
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
  param_attrs~ : Array[ParamAttr] = [],
  ret_attr~ : String? = None,
  ret_fields~ : Array[RetField] = [],
  as_entry~ : Bool = false,
  bindings~ : ArrayView[ShaderBinding] = [],
  module_vars~ : ArrayView[ShaderVar] = [],
  deps~ : ArrayView[GpuFn] = [],
) -> GpuFn {
  {
    name,
    params,
    ret,
    entry,
    body,
    externals,
    storage,
    param_attrs,
    ret_attr,
    ret_fields,
    as_entry,
    bindings: bindings.to_owned(),
    module_vars: module_vars.to_owned(),
    deps: deps.to_owned(),
  }
}
