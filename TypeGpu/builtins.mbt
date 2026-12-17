///|
/// Explicit WGSL builtin-function registry.
///
/// WGSL lowering today emits bare builtin names: a `std.`/`d.`
/// prefixed callee loses its prefix (`std.sin` -> `sin(...)`, see
/// `lower_expr` in `wgsl.mbt`), and a host-provided external callee
/// (`External::FnRef`) is emitted verbatim. This table is the
/// explicit registry that lowering and host helpers should consult
/// to recognize those bare names: it pins each canonical WGSL name
/// to its scalar-form signature over the `WgslType` variants that
/// exist in `ast.mbt` (`F32`, `I32`, `U32`, `Bool`, `Vec2f`,
/// `Vec3f`, `Vec4f`, `Mat4f`, `ArrayOf`, `Vec2u`, `Vec3u`, `Vec4u`,
/// `Vec2i`, `Vec3i`, `Vec4i`).
///
/// Vector overloads share the same WGSL name as the scalar form
/// recorded here (e.g. `sin(vec3f)` is component-wise). Where a
/// builtin only takes vectors (`length`, `dot`, `cross`, ...), the
/// `Vec3f` entry is the representative form and the comment on the
/// entry names the other WGSL overloads. Matrix entries use `Mat4f`
/// as the representative for the `mat2x2f`..`mat4x4f` overloads
/// (there are no `Mat2f`/`Mat3f` variants yet).
///
/// Coverage: TypeGPU 0.12.7 `std` has 189 exports. All 189 are
/// represented here: 178 rows in `all_builtins()` plus the names
/// covered by the `struct_returning_builtin` (2: `frexp`, `modf`),
/// `barrier_builtin` (3), `comptime_only_builtin` (5), and generic
/// `bitcast` (1, via `bitcast_wgsl`) helpers below. 178 + 2 + 3 +
/// 5 + 1 = 189.
///
/// Row classes (the `wgsl` field):
/// - Direct WGSL builtins: `name == wgsl` (the vast majority).
/// - Operator-form std fns (`add`/`sub`/`mul`/`div`/`mod`/`neg`/
///   `bitShiftLeft`/`bitShiftRight`/`intdiv`, and the boolean
///   comparisons/logical ops `eq`/`ne`/`lt`/`le`/`gt`/`ge`/`not`/
///   `or`/`and`): `name` is the TypeGPU std name and `wgsl` is the
///   WGSL operator symbol (`"+"`, `"-"`, `"*"`, `"/"`, `"%"`,
///   `"<<"`, `">>"`, `"=="`, `"!="`, `"<"`, `"<="`, `">"`, `">="`,
///   `"!"`, `"|"`, `"&"`). Emitting `add(a, b)` would be invalid
///   WGSL; WGSL emission for these rows is infix lowering, which
///   is a `wgsl.mbt` concern outside this registry. The rows exist
///   for name resolution/host-dual purposes.
/// - TypeGPU-only helper fns with no WGSL builtin (the matrix
///   constructors/transforms `translate4`..., `allEq`, `isCloseTo`,
///   `copy`): `name == wgsl` is the registry key, NOT a literal
///   WGSL call. Lowering expands them (e.g. `allEq(a, b)` ->
///   `all(a == b)`; the matrix transforms left-multiply the
///   transform onto `m` — verified against upstream TypeGPU
///   0.12.7 `std/matrix` (`mul(transform, matrix)` /
///   `(transform * matrix)` codegen): `translate4(m, v)` ->
///   `(translation4(v) * m)`, `scale4(m, v)` ->
///   `(scaling4(v) * m)`, `rotateX4(m, a)` ->
///   `(rotationX4(a) * m)`, and likewise `rotateY4`/`rotateZ4`.
///   So a point is transformed by `m` first, then by the
///   translation/scaling/rotation); again a lowering concern,
///   recorded here so the names resolve.
///
/// Placeholder signatures (honest approximations, to revisit when
/// the missing `WgslType` variants land):
/// - Texture ops take texture/sampler values, which have no
///   `WgslType` variant yet: those parameters are recorded as
///   `F32` placeholders (see the texture section). Texture-kind
///   overloads pending `WgslType` texture variants.
/// - Atomic ops take `atomic<T>` pointers, also no variant yet:
///   the pointer parameter is recorded as `U32` (the `u32`
///   representative; `i32` atomics share the row shape). Pending
///   `WgslType` atomic variants.
/// - `WgslType` has no `Void` variant, so void-returning WGSL
///   builtins recorded in `all_builtins()` (`atomicStore`,
///   `textureStore`, `discard`) use `F32` as the return
///   placeholder. The three barriers instead live only in
///   `barrier_builtin` and have no row at all.
///
/// Deliberately absent from `all_builtins()` (see the helpers):
/// - `frexp` / `modf`: WGSL/TypeGPU `frexp` returns a struct
///   (`{ fract, exp }`) and `modf` returns a struct
///   (`{ fract, int }`-shaped), which no `WgslType` variant can
///   represent, so modelling either return as `F32` would lie.
///   `struct_returning_builtin` names them; lowering a struct
///   return is the caller's problem/future work. `ldexp`
///   (whose result is a plain `f32`) is included as a normal row.
///   (Exception, documented on its row: `atomicCompareExchangeWeak`
///   also returns a struct in WGSL (`{ old_value, exchanged }`);
///   its row approximates the return with the `old_value` type.)
/// - `bitcast` (generic): the WGSL form is templated
///   (`bitcast<to>(x)`) and schema-typed, which one fixed
///   signature cannot express. `bitcast_wgsl` validates
///   (from, to) pairs; the three deprecated fixed-width aliases
///   (`bitcastU32toF32` etc.) are normal rows with `wgsl="bitcast"`.
/// - The barriers `workgroupBarrier`/`storageBarrier`/
///   `textureBarrier`: void return (no `Void` variant);
///   `barrier_builtin` names them.
/// - `extensionEnabled`, `isBeingTranspiled`,
///   `getTargetShaderLanguage`, `getShaderStage`, `range`:
///   comptime-only in TypeGPU (evaluated at resolution time, not
///   WGSL-callable; some return TS strings/stage enums that
///   `WgslType` cannot express). `comptime_only_builtin` names
///   them and they have no `all_builtins()` rows.
/// - `inverseSqrt` / `faceForward` camelCase spellings: the WGSL
///   names are all-lowercase `inversesqrt` / `faceforward`, and
///   those lowercase keys are the registry rows (so the camelCase
///   TypeGPU spellings intentionally miss lookup, as before).

///|
/// Signature of one WGSL builtin function (scalar-form representative;
/// see the file header for the vector/matrix overload convention).
#derive(Eq, Debug)
pub(all) struct BuiltinSig {
  /// Canonical registry key (e.g. `"sin"`; for operator-form std
  /// fns, the TypeGPU std name, e.g. `"add"` / `"bitShiftLeft"`).
  name : String
  /// WGSL text lowering should emit for a call to this builtin.
  /// Identical to `name` for direct WGSL builtins; the operator
  /// symbol for operator-form rows; `"bitcast"` for the bitcast
  /// aliases; and the registry key itself for TypeGPU-only helper
  /// rows, whose WGSL expansion is lowering's job (see header).
  wgsl : String
  /// Return type of the recorded (scalar-form) signature.
  ret : WgslType
  /// Parameter types of the recorded signature, in call order.
  /// The receiver of a method-style call is the first parameter.
  params : Array[WgslType]
}

///|
fn sig1(name : String, ret : WgslType, params : Array[WgslType]) -> BuiltinSig {
  { name, wgsl: name, ret, params, }
}

///|
fn sigw(
  name : String,
  wgsl : String,
  ret : WgslType,
  params : Array[WgslType],
) -> BuiltinSig {
  { name, wgsl, ret, params, }
}

///|
/// The full builtin registry, in WGSL-spec grouping order (no
/// duplicate `name`s). 178 rows representing 178 of TypeGPU
/// 0.12.7 `std`'s 189 exports; the other 11 are covered by the
/// `struct_returning_builtin`, `barrier_builtin`,
/// `comptime_only_builtin`, and generic-`bitcast` helpers (see
/// the file header for the accounting).
fn build_builtins() -> Array[BuiltinSig] {
  [
    // ---- Numeric: trigonometric (f32) -> f32. ----
    sig1("sin", F32, [F32]),
    sig1("cos", F32, [F32]),
    sig1("tan", F32, [F32]),
    sig1("asin", F32, [F32]),
    sig1("acos", F32, [F32]),
    sig1("atan", F32, [F32]),
    sig1("atan2", F32, [F32, F32]),
    sig1("sinh", F32, [F32]),
    sig1("cosh", F32, [F32]),
    sig1("tanh", F32, [F32]),
    sig1("asinh", F32, [F32]),
    sig1("acosh", F32, [F32]),
    sig1("atanh", F32, [F32]),
    // ---- Numeric: exponentials, roots, misc float. ----
    sig1("sqrt", F32, [F32]),
    sig1("inversesqrt", F32, [F32]),
    sig1("pow", F32, [F32, F32]),
    sig1("exp", F32, [F32]),
    sig1("exp2", F32, [F32]),
    sig1("log", F32, [F32]),
    sig1("log2", F32, [F32]),
    // frexp/modf are omitted (struct returns, see file header
    // and `struct_returning_builtin`); ldexp(x, exp) -> x * 2^exp.
    sig1("ldexp", F32, [F32, I32]),
    sig1("fma", F32, [F32, F32, F32]),
    // WGSL quantizeToF16(f32|vecNf) -> same type.
    sig1("quantizeToF16", F32, [F32]),
    // WGSL saturate(x) == clamp(x, 0, 1).
    sig1("saturate", F32, [F32]),
    // Common component-wise functions (scalar form shown; WGSL also
    // has i32/u32 and vector overloads of abs/min/max/clamp).
    sig1("abs", F32, [F32]),
    sig1("ceil", F32, [F32]),
    sig1("floor", F32, [F32]),
    sig1("fract", F32, [F32]),
    sig1("round", F32, [F32]),
    sig1("trunc", F32, [F32]),
    sig1("sign", F32, [F32]),
    sig1("min", F32, [F32, F32]),
    sig1("max", F32, [F32, F32]),
    sig1("clamp", F32, [F32, F32, F32]),
    // Interpolation: mix's third argument is a scalar in this form
    // (WGSL also allows the same-shaped vector).
    sig1("mix", F32, [F32, F32, F32]),
    sig1("step", F32, [F32, F32]),
    sig1("smoothstep", F32, [F32, F32, F32]),
    // Angle conversion: (f32) -> f32.
    sig1("radians", F32, [F32]),
    sig1("degrees", F32, [F32]),
    // Integer bit functions. WGSL overloads over i32/u32 scalars
    // and vecNi/vecNu; the u32 scalar form is the representative
    // (firstLeadingBit/firstTrailingBit additionally have i32
    // overloads returning i32). count* return u32 in WGSL.
    sig1("countLeadingZeros", U32, [U32]),
    sig1("countTrailingZeros", U32, [U32]),
    sig1("countOneBits", U32, [U32]),
    sig1("firstLeadingBit", U32, [U32]),
    sig1("firstTrailingBit", U32, [U32]),
    sig1("reverseBits", U32, [U32]),
    sig1("extractBits", U32, [U32, U32, U32]),
    sig1("insertBits", U32, [U32, U32, U32, U32]),
    // Packed 4x8-bit dot products: two packed u32s in, scalar out.
    sig1("dot4U8Packed", U32, [U32, U32]),
    sig1("dot4I8Packed", I32, [U32, U32]),
    // intdiv is an operator-form row (see header): WGSL spells it
    // `/` on integers (u32 overload shares the shape).
    sigw("intdiv", "/", I32, [I32, I32]),
    // Geometric functions. WGSL overloads these over vec2f/vec3f/
    // vec4f (cross is vec3f-only); Vec3f is the representative.
    // length/distance/dot return the scalar component type.
    sig1("length", F32, [Vec3f]),
    sig1("distance", F32, [Vec3f, Vec3f]),
    sig1("normalize", Vec3f, [Vec3f]),
    sig1("dot", F32, [Vec3f, Vec3f]),
    sig1("cross", Vec3f, [Vec3f, Vec3f]),
    sig1("reflect", Vec3f, [Vec3f, Vec3f]),
    sig1("refract", Vec3f, [Vec3f, Vec3f, F32]),
    sig1("faceforward", Vec3f, [Vec3f, Vec3f, Vec3f]),
    // Matrix functions; Mat4f represents the mat2x2f..mat4x4f
    // overloads (transpose takes and returns the same matrix type,
    // determinant returns its scalar element type).
    sig1("transpose", Mat4f, [Mat4f]),
    sig1("determinant", F32, [Mat4f]),
    // ---- Operators (std fns; WGSL emission is infix, see header).
    // Scalar f32 representative; WGSL also has i32/u32, vector, and
    // (for mul) matrix overloads of the same operators.
    sigw("add", "+", F32, [F32, F32]),
    sigw("sub", "-", F32, [F32, F32]),
    sigw("mul", "*", F32, [F32, F32]),
    sigw("div", "/", F32, [F32, F32]),
    sigw("mod", "%", F32, [F32, F32]),
    sigw("neg", "-", F32, [F32]),
    // Shift counts are u32 in WGSL; i32 is the lhs representative
    // (u32 lhs overload shares the shape).
    sigw("bitShiftLeft", "<<", I32, [I32, U32]),
    sigw("bitShiftRight", ">>", I32, [I32, U32]),
    // ---- Matrix constructors/transforms (TypeGPU-only helpers;
    // no WGSL builtin: lowering expands them, see header). ----
    // translate4/scale4/rotateXN4 pre-multiply (transform on the
    // left): translate4(M, v) = translation4(v) * M,
    // scale4(M, v) = scaling4(v) * M,
    // rotateXN4(M, a) = rotationXN4(a) * M (upstream TypeGPU 0.12.7
    // std/matrix; see the file header).
    sig1("translate4", Mat4f, [Mat4f, Vec3f]),
    sig1("scale4", Mat4f, [Mat4f, Vec3f]),
    sig1("rotateX4", Mat4f, [Mat4f, F32]),
    sig1("rotateY4", Mat4f, [Mat4f, F32]),
    sig1("rotateZ4", Mat4f, [Mat4f, F32]),
    // identityN returns matNxNf; Mat4f is the only matrix variant.
    sig1("identity2", Mat2x2f, []),
    sig1("identity3", Mat3x3f, []),
    sig1("identity4", Mat4f, []),
    sig1("translation4", Mat4f, [Vec3f]),
    sig1("scaling4", Mat4f, [Vec3f]),
    sig1("rotationX4", Mat4f, [F32]),
    sig1("rotationY4", Mat4f, [F32]),
    sig1("rotationZ4", Mat4f, [F32]),
    // ---- Boolean. Comparisons/logical ops are operator-form rows
    // (see header); the recorded scalar form returns Bool (WGSL
    // vector overloads return the corresponding vecNb, which has
    // no WgslType variant). Params record the f32 scalar form. ----
    sigw("eq", "==", Bool, [F32, F32]),
    sigw("ne", "!=", Bool, [F32, F32]),
    sigw("lt", "<", Bool, [F32, F32]),
    sigw("le", "<=", Bool, [F32, F32]),
    sigw("gt", ">", Bool, [F32, F32]),
    sigw("ge", ">=", Bool, [F32, F32]),
    sigw("not", "!", Bool, [Bool]),
    // Upstream TypeGPU emits `|`/`&` on bool vectors; recorded as-is.
    // WGSL `&&`/`||` are scalar-bool only: `vecNb` operands must
    // lower with `&`/`|` (never `&&`/`||`).
    sigw("or", "|", Bool, [Bool, Bool]),
    sigw("and", "&", Bool, [Bool, Bool]),
    // WGSL all/any take vecN<bool> and return bool; the scalar Bool
    // form is the representative (no vecNb variant exists).
    sig1("all", Bool, [Bool]),
    sig1("any", Bool, [Bool]),
    // TypeGPU-only: allEq(a, b) expands to `all(a == b)`.
    sig1("allEq", Bool, [F32, F32]),
    // TypeGPU-only: isCloseTo(a, b[, precision]) -> bool; the TS
    // precision parameter defaults to 0.01 (upstream TypeGPU 0.12.7
    // std/boolean: `precision = 0.01`), and the explicit 3-arg form
    // is recorded here.
    sig1("isCloseTo", Bool, [F32, F32, F32]),
    // Selection (scalar form; WGSL also has vector overloads).
    // Argument order is select(false_value, true_value, condition),
    // matching the `select` call lowering already emits for ternaries.
    sig1("select", F32, [F32, F32, Bool]),
    // ---- Atomic. The atomic<T> pointer parameter is recorded as
    // AtomicU32 (i32 atomics share the shape with AtomicI32).
    // atomicStore returns void in WGSL: F32 is the void placeholder
    // (see header). ----
    sig1("atomicLoad", U32, [AtomicU32]),
    sig1("atomicStore", F32, [AtomicU32, U32]),
    sig1("atomicAdd", U32, [AtomicU32, U32]),
    sig1("atomicSub", U32, [AtomicU32, U32]),
    sig1("atomicMax", U32, [AtomicU32, U32]),
    sig1("atomicMin", U32, [AtomicU32, U32]),
    sig1("atomicAnd", U32, [AtomicU32, U32]),
    sig1("atomicOr", U32, [AtomicU32, U32]),
    sig1("atomicXor", U32, [AtomicU32, U32]),
    sig1("atomicExchange", U32, [AtomicU32, U32]),
    // WGSL returns a struct { old_value, exchanged }; approximated
    // here by the old_value type (U32) -- see the header note.
    sig1("atomicCompareExchangeWeak", U32, [AtomicU32, U32, U32]),
    sig1("atomicStoreMax", F32, [AtomicVec2u, Vec2u]),
    sig1("atomicStoreMin", F32, [AtomicVec2u, Vec2u]),
    // workgroupUniformLoad(&ptr) -> T; U32 is the value placeholder.
    // (The three barriers have no rows: see `barrier_builtin`.)
    sig1("workgroupUniformLoad", U32, [U32]),
    // ---- Derivatives: (f32) -> f32 scalar representative; WGSL
    // also has vecNf overloads returning the same-shaped vector. ----
    sig1("dpdx", F32, [F32]),
    sig1("dpdxCoarse", F32, [F32]),
    sig1("dpdxFine", F32, [F32]),
    sig1("dpdy", F32, [F32]),
    sig1("dpdyCoarse", F32, [F32]),
    sig1("dpdyFine", F32, [F32]),
    sig1("fwidth", F32, [F32]),
    sig1("fwidthCoarse", F32, [F32]),
    sig1("fwidthFine", F32, [F32]),
    // ---- Array / copy / discard. ----
    // arrayLength(runtime-sized array) -> u32; ArrayOf(F32) is the
    // representative array type (fixed-size arrays return a
    // comptime count in TypeGPU and never reach WGSL).
    sig1("arrayLength", U32, [ArrayOf(F32)]),
    // TypeGPU-only identity: upstream codegen emits the argument
    // verbatim; F32 is the scalar representative of "same type".
    sig1("copy", F32, [F32]),
    // WGSL discard() -> void; F32 is the void placeholder.
    sig1("discard", F32, []),
    // ---- Packing (exact WGSL signatures). ----
    sig1("pack2x16float", U32, [Vec2f]),
    sig1("pack2x16snorm", U32, [Vec2f]),
    sig1("pack2x16unorm", U32, [Vec2f]),
    sig1("pack4x8snorm", U32, [Vec4f]),
    sig1("pack4x8unorm", U32, [Vec4f]),
    sig1("pack4xI8", U32, [Vec4i]),
    sig1("pack4xI8Clamp", U32, [Vec4i]),
    sig1("pack4xU8", U32, [Vec4u]),
    sig1("pack4xU8Clamp", U32, [Vec4u]),
    sig1("unpack2x16float", Vec2f, [U32]),
    sig1("unpack2x16snorm", Vec2f, [U32]),
    sig1("unpack2x16unorm", Vec2f, [U32]),
    sig1("unpack4x8snorm", Vec4f, [U32]),
    sig1("unpack4x8unorm", Vec4f, [U32]),
    sig1("unpack4xI8", Vec4i, [U32]),
    sig1("unpack4xU8", Vec4u, [U32]),
    // ---- Texture. 2d forms are the representatives (WGSL also
    // has 1d/3d/cube/array/multisampled/depth overloads; the
    // Texture2d/TextureDepth2d/StorageTexture2d WgslType variants
    // record sampled, depth, and storage texture kinds).
    // textureStore returns void in WGSL: F32 is the placeholder.
    sig1("textureStore", F32, [
      StorageTexture2d("rgba8unorm", "write"),
      Vec2i,
      Vec4f,
    ]),
    sig1("textureLoad", Vec4f, [Texture2d, Vec2i, U32]),
    sig1("textureSample", Vec4f, [Texture2d, SamplerT, Vec2f]),
    sig1("textureSampleBias", Vec4f, [Texture2d, SamplerT, Vec2f, F32]),
    sig1("textureSampleLevel", Vec4f, [Texture2d, SamplerT, Vec2f, F32]),
    sig1("textureSampleGrad", Vec4f, [Texture2d, SamplerT, Vec2f, Vec2f, Vec2f]),
    sig1("textureSampleCompare", F32, [
      TextureDepth2d,
      ComparisonSamplerT,
      Vec2f,
      F32,
    ]),
    sig1("textureSampleCompareLevel", F32, [
      TextureDepth2d,
      ComparisonSamplerT,
      Vec2f,
      F32,
    ]),
    sig1("textureSampleBaseClampToEdge", Vec4f, [Texture2d, SamplerT, Vec2f]),
    // First parameter is the gather component index (i32 in WGSL).
    sig1("textureGather", Vec4f, [I32, Texture2d, SamplerT, Vec2f]),
    sig1("textureGatherCompare", Vec4f, [
      TextureDepth2d,
      ComparisonSamplerT,
      Vec2f,
      F32,
    ]),
    // textureDimensions returns u32 (1d), vec2u (2d, recorded), or
    // vec3u (3d) depending on the texture dimension.
    sig1("textureDimensions", Vec2u, [Texture2d]),
    sig1("textureNumLayers", U32, [Texture2dArray]),
    sig1("textureNumLevels", U32, [Texture2d]),
    sig1("textureNumSamples", U32, [TextureMultisampled2d]),
    // ---- Subgroup. Arithmetic/bitwise ops recorded with their
    // WGSL scalar representatives (i32 for arithmetic/broadcast/
    // shuffle/quad, u32 for And/Or/Xor); WGSL also has u32/f32
    // overloads for most. Shuffle index/delta/mask params are u32.
    // ----
    sig1("subgroupAdd", I32, [I32]),
    sig1("subgroupExclusiveAdd", I32, [I32]),
    sig1("subgroupInclusiveAdd", I32, [I32]),
    sig1("subgroupMul", I32, [I32]),
    sig1("subgroupExclusiveMul", I32, [I32]),
    sig1("subgroupInclusiveMul", I32, [I32]),
    sig1("subgroupMax", I32, [I32]),
    sig1("subgroupMin", I32, [I32]),
    sig1("subgroupAnd", U32, [U32]),
    sig1("subgroupOr", U32, [U32]),
    sig1("subgroupXor", U32, [U32]),
    sig1("subgroupAll", Bool, [Bool]),
    sig1("subgroupAny", Bool, [Bool]),
    sig1("subgroupBallot", Vec4u, [Bool]),
    sig1("subgroupElect", Bool, []),
    sig1("subgroupBroadcast", I32, [I32, U32]),
    sig1("subgroupBroadcastFirst", I32, [I32]),
    sig1("subgroupShuffle", I32, [I32, U32]),
    sig1("subgroupShuffleUp", I32, [I32, U32]),
    sig1("subgroupShuffleDown", I32, [I32, U32]),
    sig1("subgroupShuffleXor", I32, [I32, U32]),
    sig1("quadBroadcast", I32, [I32, U32]),
    sig1("quadSwapX", I32, [I32]),
    sig1("quadSwapY", I32, [I32]),
    sig1("quadSwapDiagonal", I32, [I32]),
    // ---- Bitcast aliases (deprecated fixed-width forms). The
    // generic `bitcast` has no row: see `bitcast_wgsl`. ----
    sigw("bitcastU32toF32", "bitcast", F32, [U32]),
    sigw("bitcastU32toI32", "bitcast", I32, [U32]),
    sigw("bitcastF32toU32", "bitcast", U32, [F32]),
  ]
}

///|
let builtin_table : Array[BuiltinSig] = build_builtins()

///|
let builtin_map : Map[String, BuiltinSig] = {
  let m : Map[String, BuiltinSig] = Map([], capacity=builtin_table.length() * 2)
  for b in builtin_table {
    if !m.contains(b.name) {
      m[b.name] = b
    }
  }
  m
}

///|
/// The full builtin registry, in WGSL-spec grouping order (no
/// duplicate `name`s). 180 rows representing TypeGPU 0.12.12
/// `std` exports (including `atomicStoreMax`/`atomicStoreMin`);
/// the remaining special forms are covered by the
/// `struct_returning_builtin`, `barrier_builtin`,
/// `comptime_only_builtin`, and generic-`bitcast` helpers (see
/// the file header for the accounting).
pub fn all_builtins() -> Array[BuiltinSig] {
  builtin_table.copy()
}

///|
/// Whether `name` is a WGSL/TypeGPU builtin whose return value is a
/// struct that no `WgslType` variant can represent: `frexp`
/// (`{ fract, exp }`) and `modf` (`{ fract, int }`-shaped). These
/// names deliberately have no `all_builtins()` row (a fabricated
/// signature would lie); callers lowering them must handle the
/// struct return themselves. This is a name-only check, not a
/// signature.
pub fn struct_returning_builtin(name : String) -> Bool {
  match name {
    "frexp" => true
    "modf" => true
    _ => false
  }
}

///|
/// Whether `name` is a WGSL execution-barrier builtin
/// (`workgroupBarrier`, `storageBarrier`, `textureBarrier`). All
/// three return void and `WgslType` has no `Void` variant, so they
/// deliberately have no `all_builtins()` row (unlike `discard` /
/// `atomicStore` / `textureStore`, whose placeholder rows are
/// documented in the file header); `workgroupUniformLoad` is NOT
/// a barrier here because it returns the loaded value and has a
/// normal row. This is a name-only check, not a signature.
pub fn barrier_builtin(name : String) -> Bool {
  match name {
    "workgroupBarrier" => true
    "storageBarrier" => true
    "textureBarrier" => true
    _ => false
  }
}

///|
/// Whether `name` is a TypeGPU comptime-only std export:
/// `extensionEnabled` (bool, string-literal argument),
/// `isBeingTranspiled` (bool), `getTargetShaderLanguage`
/// (string-or-undefined in TS), `getShaderStage` (stage enum or
/// undefined in TS), and `range` (comptime number array). These
/// are evaluated during TypeGPU resolution, are not WGSL-callable,
/// and several cannot be expressed over `WgslType` at all, so they
/// deliberately have no `all_builtins()` rows. This is a name-only
/// check, not a signature.
pub fn comptime_only_builtin(name : String) -> Bool {
  match name {
    "extensionEnabled" => true
    "isBeingTranspiled" => true
    "getTargetShaderLanguage" => true
    "getShaderStage" => true
    "range" => true
    _ => false
  }
}

///|
/// Validate a generic `bitcast` application and return the WGSL
/// builtin name to emit (`Some("bitcast")`, to be templated by the
/// caller as `bitcast<to>(x)`), or `None` when the (from, to) pair
/// is not a supported WGSL `bitcast` combination.
///
/// Supported: same-width reinterpretations among the 32-bit
/// scalar/vector types -- any pair drawn from {`F32`, `I32`, `U32`},
/// any pair drawn from {`Vec2f`, `Vec2i`, `Vec2u`}, and likewise
/// for the `Vec3*`/`Vec4*` families (including identity pairs).
/// Unsupported (`None`): `Bool` (scalar or via any future bool
/// vector), `Mat4f`, `ArrayOf(_)`, cross-width pairs
/// (`F32` <-> `Vec2f`, `Vec2f` <-> `Vec3f`).
pub fn bitcast_wgsl(from : WgslType, to : WgslType) -> String? {
  let from_width = bitcast_width(from)
  let to_width = bitcast_width(to)
  if from_width == 0 || from_width != to_width {
    return None
  }
  Some("bitcast")
}

///|
/// Width class for `bitcast_wgsl`: 1 = 32-bit scalar, 2/3/4 =
/// matching `vecN*` family, 0 = not bitcastable here.
fn bitcast_width(ty : WgslType) -> Int32 {
  match ty {
    F16 => 16
    F32 | I32 | U32 | Vec2h => 32
    Vec3h => 48
    Vec2f | Vec2i | Vec2u | Vec4h => 64
    Vec3f | Vec3i | Vec3u => 96
    Vec4f | Vec4i | Vec4u => 128
    _ => 0
  }
}

///|
/// Look up a builtin by its registry key (e.g. `"sin"`,
/// `"inversesqrt"`, or the std name `"add"` for operator-form
/// rows). Returns `None` for unknown names, for non-canonical
/// spellings (`"inverseSqrt"`, `"faceForward"`), for prefixed
/// source-dialect names (`"std.sin"` — use `wgsl_builtin_name` to
/// normalize those first), and for names covered only by the
/// helpers (`"frexp"`, barrier names, comptime-only names, and
/// the generic `"bitcast"`). Vector overloads share the scalar
/// entry's name, so they look up the same signature.
pub fn builtin_sig(name : String) -> BuiltinSig? {
  builtin_map.get(name)
}

///|
/// Normalize a source-dialect builtin callee name to its canonical
/// WGSL name: bare `"sin"`, `"std.sin"` and `"d.sin"` all yield
/// `"sin"`. The result is only `Some` when the stripped name is a
/// registered builtin (unknown names yield `None`, never a
/// pass-through). For operator-form rows the result is the WGSL
/// operator symbol (e.g. `"std.add"` yields `"+"`, `"intdiv"`
/// yields `"/"`); for TypeGPU-only helper rows it is the registry
/// key itself (see the file header). Dotted names with any other
/// prefix — including method-style callees such as `"x.abs"` —
/// yield `None`; use `wgsl_method_name` for those. Pure string
/// logic (the same `std`/`d` prefix stripping `wgsl.mbt` lowering
/// performs today).
pub fn wgsl_builtin_name(source_name : String) -> String? {
  let len = source_name.length()
  let mut dot = -1
  for i = 0; i < len; i = i + 1 {
    if source_name.code_unit_at(i) == 0x2E {
      if dot >= 0 {
        return None
      }
      dot = i
    }
  }
  let bare = if dot < 0 {
    source_name
  } else if dot + 1 < len &&
    (
      (dot == 3 && source_name.has_prefix("std.")) ||
      (dot == 1 && source_name.has_prefix("d."))
    ) {
    source_name.clamped_view(start=dot + 1).to_owned()
  } else {
    return None
  }
  match builtin_sig(bare) {
    Some(b) => Some(b.wgsl)
    None => None
  }
}

///|
/// Map a fluent/method-style callee to the bare WGSL builtin name
/// lowering should emit. Accepts either the bare method name
/// (`"abs"`) or a dotted callee string as produced by the generator
/// (`"x.abs"` — the last dotted segment is the method). Only a
/// conservative set of method forms with a direct WGSL counterpart
/// maps: the component-wise scalar/vector functions `abs`, `ceil`,
/// `floor`, `fract`, `round`, `trunc`, `sqrt`, `inversesqrt`,
/// `sign`, the combinators `min`, `max`, `clamp`, `mix`, and the
/// geometric `length`, `normalize`, `dot`, `cross` (where the
/// receiver is the first parameter). Anything else (including
/// TypeGPU-only vector extensions such as `add`/`mul`/`sub`, which
/// WGSL spells with operators, and `pow`, kept out deliberately)
/// yields `None`.
pub fn wgsl_method_name(method_name : String) -> String? {
  let len = method_name.length()
  if len == 0 {
    return None
  }
  let mut last_dot = -1
  for i = len - 1; i >= 0; i = i - 1 {
    if method_name.code_unit_at(i) == 0x2E {
      last_dot = i
      break
    }
  }
  let start = last_dot + 1
  if start >= len {
    return None
  }
  match method_name.clamped_view(start~) {
    "abs" => Some("abs")
    "ceil" => Some("ceil")
    "floor" => Some("floor")
    "fract" => Some("fract")
    "round" => Some("round")
    "trunc" => Some("trunc")
    "sqrt" => Some("sqrt")
    "inversesqrt" => Some("inversesqrt")
    "sign" => Some("sign")
    "min" => Some("min")
    "max" => Some("max")
    "clamp" => Some("clamp")
    "mix" => Some("mix")
    "length" => Some("length")
    "normalize" => Some("normalize")
    "dot" => Some("dot")
    "cross" => Some("cross")
    "transpose" => Some("transpose")
    _ => None
  }
}

///|
/// Whether `name` is a bare WGSL constructor name: the `vecNf` /
/// `vecNi` / `vecNu` / `vecNb` vector spellings, the `matCxRf`
/// matrix spellings, and `array`. Only bare names are recognized:
/// prefixed forms (`"d.vec3f"`) and templated forms
/// (`"mat4x4<f32>"`, `"array<f32, 4>"`) are not, and neither are
/// TypeGPU-dialect spellings that WGSL rejects (`"mat4f"`, `"vec2"`)
/// or the scalar conversions (`"f32"`, `"i32"`, `"u32"`, `"bool"`).
pub fn is_constructor_name(name : String) -> Bool {
  match name {
    "vec2f"
    | "vec3f"
    | "vec4f"
    | "vec2i"
    | "vec3i"
    | "vec4i"
    | "vec2u"
    | "vec3u"
    | "vec4u"
    | "vec2h"
    | "vec3h"
    | "vec4h"
    | "vec2b"
    | "vec3b"
    | "vec4b"
    | "mat2x2f"
    | "mat2x3f"
    | "mat2x4f"
    | "mat3x2f"
    | "mat3x3f"
    | "mat3x4f"
    | "mat4x2f"
    | "mat4x3f"
    | "mat4x4f"
    | "array" => true
    _ => false
  }
}
