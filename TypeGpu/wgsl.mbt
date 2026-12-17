///|
/// WGSL lowering for the tinyest AST. This is a deliberately small,
/// snapshot-oriented subset: scalar/vector arithmetic, logic, calls,
/// indexing, arrays, `if`/`for`/for-of/`switch`, and comptime-external
/// inlining. Type inference is local (params from `GpuFn`, locals from
/// initializers); integer/float promotion inserts `f32(...)`/`i32(...)`
/// conversions where WGSL requires matching operand types.

///|
fn type_name(ty : WgslType) -> String {
  match ty {
    F32 => "f32"
    I32 => "i32"
    U32 => "u32"
    Bool => "bool"
    Vec2f => "vec2f"
    Vec3f => "vec3f"
    Vec4f => "vec4f"
    Mat4f => "mat4x4f"
    ArrayOf(elem) => "array<\{type_name(elem)}>"
    Vec2u => "vec2u"
    Vec3u => "vec3u"
    Vec4u => "vec4u"
    Vec2i => "vec2i"
    Vec3i => "vec3i"
    Vec4i => "vec4i"
    F16 => "f16"
    Vec2h => "vec2h"
    Vec3h => "vec3h"
    Vec4h => "vec4h"
    Vec2b => "vec2b"
    Vec3b => "vec3b"
    Vec4b => "vec4b"
    Mat2x2f => "mat2x2f"
    Mat3x3f => "mat3x3f"
    AtomicU32 => "atomic<u32>"
    AtomicI32 => "atomic<i32>"
    Texture2d => "texture_2d<f32>"
    Texture2dArray => "texture_2d_array<f32>"
    Texture3d => "texture_3d<f32>"
    TextureCube => "texture_cube<f32>"
    TextureDepth2d => "texture_depth_2d"
    TextureMultisampled2d => "texture_multisampled_2d<f32>"
    StorageTexture2d(format, access) =>
      "texture_storage_2d<\{format}, \{access}>"
    SamplerT => "sampler"
    ComparisonSamplerT => "sampler_comparison"
  }
}

///|

///|
/// Whether `name` is a WGSL reserved keyword and therefore cannot be
/// emitted as aplain identifier (e.g. `smooth` is reserved for
/// interpolation qualifiers — naga rejects `let smooth = ...`).
/// The word list is empirically pinned against naga: only words
/// it actually rejects are included (spec-future-reserved words
/// it accepts, like `data`, are deliberately NOT listed).
fn is_wgsl_reserved(name : String) -> Bool {
  match name {
    "abstract"
    | "active"
    | "alias"
    | "alignas"
    | "alignof"
    | "as"
    | "async"
    | "auto"
    | "await"
    | "bitcast"
    | "break"
    | "case"
    | "cast"
    | "class"
    | "coherent"
    | "common"
    | "concept"
    | "const"
    | "const_assert"
    | "continue"
    | "continuing"
    | "default"
    | "delete"
    | "demote"
    | "diagnostic"
    | "discard"
    | "do"
    | "else"
    | "enable"
    | "enum"
    | "export"
    | "extends"
    | "extern"
    | "fallthrough"
    | "false"
    | "filter"
    | "final"
    | "fn"
    | "for"
    | "friend"
    | "from"
    | "get"
    | "goto"
    | "if"
    | "import"
    | "inline"
    | "instanceof"
    | "interface"
    | "layout"
    | "let"
    | "loop"
    | "match"
    | "meta"
    | "mod"
    | "module"
    | "move"
    | "mut"
    | "namespace"
    | "new"
    | "nil"
    | "noinline"
    | "null"
    | "of"
    | "operator"
    | "override"
    | "package"
    | "pass"
    | "patch"
    | "precise"
    | "precision"
    | "protected"
    | "public"
    | "readonly"
    | "ref"
    | "regardless"
    | "require"
    | "requires"
    | "resource"
    | "restrict"
    | "return"
    | "self"
    | "set"
    | "shared"
    | "sizeof"
    | "smooth"
    | "snorm"
    | "static"
    | "std"
    | "struct"
    | "subroutine"
    | "super"
    | "switch"
    | "target"
    | "template"
    | "this"
    | "trait"
    | "true"
    | "type"
    | "typedef"
    | "typeof"
    | "union"
    | "unorm"
    | "unsafe"
    | "use"
    | "using"
    | "var"
    | "varying"
    | "virtual"
    | "volatile"
    | "wgsl"
    | "where"
    | "while"
    | "writeonly"
    | "yield" => true
    _ => false
  }
} ///|
/// The identifier to emit for a source name: reserved WGSL keywords
/// and the lone `_` (not a valid WGSL identifier) gain a trailing
/// underscore. Callers record the rename in `Env.aliases` so later
/// reads/writes emit the same spelling.

///|
fn wgsl_emit_name(name : String) -> String {
  if name == "_" {
    // A lone `_` is not a valid WGSL identifier (and neither is the
    // `__` prefix), so loop variables named `_` become `_i`.
    "_i"
  } else if name.has_prefix("__") {
    // WGSL reserves identifiers starting with `__`.
    "_u" + name
  } else if is_wgsl_reserved(name) {
    name + "_"
  } else {
    name
  }
}

///|
fn is_vec(ty : WgslType) -> Bool {
  match ty {
    Vec2f
    | Vec3f
    | Vec4f
    | Vec2u
    | Vec3u
    | Vec4u
    | Vec2i
    | Vec3i
    | Vec4i
    | Vec2h
    | Vec3h
    | Vec4h
    | Vec2b
    | Vec3b
    | Vec4b => true
    _ => false
  }
}

///|
fn is_float_ty(ty : WgslType) -> Bool {
  match ty {
    F32
    | F16
    | Vec2f
    | Vec3f
    | Vec4f
    | Vec2h
    | Vec3h
    | Vec4h
    | Mat2x2f
    | Mat3x3f
    | Mat4f => true
    _ => false
  }
}

///|
fn vec_of_f(n : Int32) -> WgslType {
  match n {
    1 => F32
    2 => Vec2f
    3 => Vec3f
    _ => Vec4f
  }
}

///|
fn vec_of_u(n : Int32) -> WgslType {
  match n {
    1 => U32
    2 => Vec2u
    3 => Vec3u
    _ => Vec4u
  }
}

///|
fn vec_of_i(n : Int32) -> WgslType {
  match n {
    1 => I32
    2 => Vec2i
    3 => Vec3i
    _ => Vec4i
  }
}

///|

///|
fn vec_of_h(n : Int32) -> WgslType {
  match n {
    1 => F16
    2 => Vec2h
    3 => Vec3h
    _ => Vec4h
  }
}

///|
fn vec_of_b(n : Int32) -> WgslType {
  match n {
    1 => Bool
    2 => Vec2b
    3 => Vec3b
    _ => Vec4b
  }
}

///|
/// The `vecNb` counterpart of a vector type (same width), or the
/// scalar `Bool` when `ty` is not a vector.
fn bool_vec_of(ty : WgslType) -> WgslType? {
  match ty {
    Vec2f | Vec2u | Vec2i | Vec2h | Vec2b => Some(Vec2b)
    Vec3f | Vec3u | Vec3i | Vec3h | Vec3b => Some(Vec3b)
    Vec4f | Vec4u | Vec4i | Vec4h | Vec4b => Some(Vec4b)
    _ => None
  }
}

///|
fn is_bool_vec(ty : WgslType) -> Bool {
  match ty {
    Vec2b | Vec3b | Vec4b => true
    _ => false
  }
}

///|
/// Scalar component type of a vector type.
fn component_ty(ty : WgslType) -> WgslType {
  match ty {
    Vec2f | Vec3f | Vec4f => F32
    Vec2u | Vec3u | Vec4u => U32
    Vec2i | Vec3i | Vec4i => I32
    Vec2h | Vec3h | Vec4h => F16
    Vec2b | Vec3b | Vec4b => Bool
    _ => F32
  }
}

///|
fn swizzle_type(ty : WgslType, swizzle : String) -> WgslType {
  let n = swizzle.length()
  match ty {
    Vec2f | Vec3f | Vec4f => vec_of_f(n)
    Vec2u | Vec3u | Vec4u => vec_of_u(n)
    Vec2i | Vec3i | Vec4i => vec_of_i(n)
    Vec2h | Vec3h | Vec4h => vec_of_h(n)
    Vec2b | Vec3b | Vec4b => vec_of_b(n)
    _ => F32
  }
}

///|
fn external_literal(ext : External) -> String {
  match ext {
    F64(v) => format_float(v)
    I64(v) => v.to_string()
    Bool(b) => if b { "true" } else { "false" }
    Vec2F(x, y) => "vec2f(\{format_float(x)}, \{format_float(y)})"
    Vec3F(x, y, z) =>
      "vec3f(\{format_float(x)}, \{format_float(y)}, \{format_float(z)})"
    Vec4F(x, y, z, w) =>
      "vec4f(\{format_float(x)}, \{format_float(y)}, \{format_float(z)}, \{format_float(w)})"
    FnRef(name) => name
  }
}

///|
fn external_type(ext : External) -> WgslType {
  match ext {
    F64(_) => F32
    I64(_) => I32
    Bool(_) => Bool
    Vec2F(_, _) => Vec2f
    Vec3F(_, _, _) => Vec3f
    Vec4F(_, _, _, _) => Vec4f
    FnRef(_) => F32
  }
}

///|
fn format_float(v : Double) -> String {
  if v != v || v == 1.0 / 0.0 || v == -1.0 / 0.0 {
    abort("lowering: non-finite float literal has no WGSL spelling")
  }
  let s = v.to_string()
  if s.contains(".") || s.contains("e") {
    s
  } else {
    s + ".0"
  }
}

///|
fn has_u_suffix(text : String) -> Bool {
  let chars : Array[Char] = text.iter().collect()
  let mut i = chars.length() - 1
  while i >= 0 && chars[i] == '_' {
    i -= 1
  }
  i > 0 && (chars[i] == 'u' || chars[i] == 'U')
}

///|
fn num_literal(text : String, want_float : Bool) -> String {
  let n = normalize_number(text)
  if has_u_suffix(text) {
    if want_float {
      "f32(\{n}u)"
    } else {
      n + "u"
    }
  } else if want_float {
    if n.contains(".") || n.contains("e") || n.contains("E") {
      n
    } else if n.has_prefix("0x") || n.has_prefix("-0x") {
      // Hex integers have no WGSL float spelling; convert.
      "f32(\{n})"
    } else {
      n + ".0"
    }
  } else {
    // integral text only for i32 contexts; float text passes through
    // (WGSL will surface the mismatch at validation time).
    n
  }
}

///|
priv struct Env {
  vars : Map[String, WgslType]
  externals : Map[String, External]
  /// Name rewrites applied at emission (compute uniform params read
  /// as `u_params.<name>`); types still come from `vars`.
  aliases : Map[String, String]
  /// Struct return type name when `GpuFn.ret_fields` is non-empty.
  ret_struct : String?
  ret_fields : Array[RetField]
  /// Names of this fn's storage globals (for `arrayLength(&x)`).
  storage_names : Array[String]
  /// Return types of sibling `GpuFn`s in the same module (populated
  /// by `lower_module` from each fn's `ret`; `ret_fields` struct
  /// returns are skipped — they have no single `WgslType`). Consulted
  /// by `type_of` for cross-`GpuFn` calls before the `F32` fallback.
  sibling_rets : Map[String, WgslType]
}

///|
fn Env::lookup(self : Env, name : String) -> WgslType {
  match self.vars.get(name) {
    Some(ty) => ty
    None =>
      match self.externals.get(name) {
        Some(ext) => external_type(ext)
        None => F32
      }
  }
}

///|
fn save_scope(
  env : Env,
) -> (Array[(String, WgslType)], Array[(String, String)]) {
  let vars_snap : Array[(String, WgslType)] = []
  for k, v in env.vars {
    vars_snap.push((k, v))
  }
  let alias_snap : Array[(String, String)] = []
  for k, v in env.aliases {
    alias_snap.push((k, v))
  }
  (vars_snap, alias_snap)
}

///|
fn restore_scope(
  env : Env,
  saved : (Array[(String, WgslType)], Array[(String, String)]),
) -> Unit {
  env.vars.clear()
  for pair in saved.0 {
    env.vars[pair.0] = pair.1
  }
  env.aliases.clear()
  for pair in saved.1 {
    env.aliases[pair.0] = pair.1
  }
}

///|
fn convert(expr : String, from : WgslType, want : WgslType) -> String {
  if from == want {
    expr
  } else if want == F16 {
    "f16(\{expr})"
  } else if want == F32 && from == F16 {
    "f32(\{expr})"
  } else if is_vec(want) && is_vec(from) && vec_len_of(want) == vec_len_of(from) {
    "\{type_name(want)}(\{expr})"
  } else if is_float_ty(want) && !is_float_ty(from) && !is_vec(from) {
    "f32(\{expr})"
  } else if want == I32 &&
    (from == F32 || from == F16 || from == U32 || from == Bool) {
    // Storage buffers are commonly `array<u32>` while indices and
    // counters are authored as i32 (and vice versa below).
    "i32(\{expr})"
  } else if want == U32 &&
    (from == I32 || from == F32 || from == F16 || from == Bool) {
    "u32(\{expr})"
  } else {
    expr
  }
}

///|
fn splat(scalar : String, scalar_ty : WgslType, vec_ty : WgslType) -> String {
  let ctor = type_name(vec_ty)
  let cexpr = convert(scalar, scalar_ty, component_ty(vec_ty))
  match vec_ty {
    Vec2f | Vec2u | Vec2i | Vec2h | Vec2b => "\{ctor}(\{cexpr}, \{cexpr})"
    Vec3f | Vec3u | Vec3i | Vec3h | Vec3b =>
      "\{ctor}(\{cexpr}, \{cexpr}, \{cexpr})"
    Vec4f | Vec4u | Vec4i | Vec4h | Vec4b =>
      "\{ctor}(\{cexpr}, \{cexpr}, \{cexpr}, \{cexpr})"
    _ => scalar
  }
}

///|
fn vec_len_of(ty : WgslType) -> Int32 {
  match ty {
    Vec2f | Vec2u | Vec2i | Vec2h | Vec2b => 2
    Vec3f | Vec3u | Vec3i | Vec3h | Vec3b => 3
    Vec4f | Vec4u | Vec4i | Vec4h | Vec4b => 4
    _ => 1
  }
}

///|
fn promote_pair(
  l : String,
  lt : WgslType,
  r : String,
  rt : WgslType,
) -> (String, String, WgslType) {
  if is_vec(lt) && !is_vec(rt) {
    (l, splat(r, rt, lt), lt)
  } else if is_vec(rt) && !is_vec(lt) {
    (splat(l, lt, rt), r, rt)
  } else if is_float_ty(lt) && !is_float_ty(rt) {
    (l, convert(r, rt, lt), lt)
  } else if is_float_ty(rt) && !is_float_ty(lt) {
    (convert(l, lt, rt), r, rt)
  } else if lt != rt && is_float_ty(lt) && is_float_ty(rt) {
    if is_vec(lt) && vec_len_of(lt) == vec_len_of(rt) {
      let target = vec_of_f(vec_len_of(lt))
      (convert(l, lt, target), convert(r, rt, target), target)
    } else if lt == F32 {
      (l, convert(r, rt, F32), F32)
    } else if rt == F32 {
      (convert(l, lt, F32), r, F32)
    } else {
      (l, r, lt)
    }
  } else if is_unsigned_int_ty(lt) && int_ty_of(rt) is Some(_) && lt != rt {
    if is_vec(lt) && is_vec(rt) && vec_len_of(lt) == vec_len_of(rt) {
      (l, convert(r, rt, lt), lt)
    } else if !is_vec(lt) && !is_vec(rt) {
      (l, convert(r, rt, lt), lt)
    } else {
      (l, r, lt)
    }
  } else if is_unsigned_int_ty(rt) && int_ty_of(lt) is Some(_) && lt != rt {
    if is_vec(lt) && is_vec(rt) && vec_len_of(lt) == vec_len_of(rt) {
      (convert(l, lt, rt), r, rt)
    } else if !is_vec(lt) && !is_vec(rt) {
      (convert(l, lt, rt), r, rt)
    } else {
      (l, r, lt)
    }
  } else {
    (l, r, lt)
  }
}

///|

///|
/// The integer (signed/unsigned scalar or vector) WGSL type itself,
/// or `None` for float/bool/matrix/texture types.
fn int_ty_of(ty : WgslType) -> WgslType? {
  match ty {
    I32 | U32 | Vec2i | Vec3i | Vec4i | Vec2u | Vec3u | Vec4u => Some(ty)
    _ => None
  }
}

///|
/// Fit an operand expression to an integer target type: identity
/// when already there, splat-with-conversion for scalar -> vec,
/// plain conversion otherwise.
fn fit_to(s : String, from : WgslType, to : WgslType) -> String {
  if from == to {
    s
  } else if is_vec(to) && !is_vec(from) {
    splat(convert(s, from, component_ty(to)), component_ty(to), to)
  } else {
    convert(s, from, to)
  }
}

///|
/// WGSL shift-count type for a shift with LHS type `lt`: `u32` for a
/// scalar LHS, `vecN<u32>` (same width as the LHS) for a vector LHS.
/// The shift count must always fit to this type — an `i32` count
/// becomes `u32(k)` and a scalar count for a vector LHS splats.
fn shift_rhs_ty(lt : WgslType) -> WgslType {
  if is_vec(lt) {
    vec_of_u(vec_len_of(lt))
  } else {
    U32
  }
}

///|
/// Whether `ty` is in the unsigned-integer family (`u32`/`vecN<u32>`).
fn is_unsigned_int_ty(ty : WgslType) -> Bool {
  match ty {
    U32 | Vec2u | Vec3u | Vec4u => true
    _ => false
  }
}

///|
/// Symmetric target type for `&`/`|`/`^`: if either side is a vector,
/// an unsigned vector of that width when either side's family is
/// unsigned, else a signed vector; scalar `U32` when either scalar
/// is `U32`, else `I32` when either is an integer. When neither side
/// is an integer this returns `arith_result_type(lt, rt)` as a
/// sentinel — callers must then use `promote_pair` (see
/// `promote_bitwise_pair`).
fn bitwise_target_type(lt : WgslType, rt : WgslType) -> WgslType {
  if int_ty_of(lt) is None && int_ty_of(rt) is None {
    arith_result_type(lt, rt)
  } else {
    let width = if is_vec(lt) {
      vec_len_of(lt)
    } else if is_vec(rt) {
      vec_len_of(rt)
    } else {
      1
    }
    if is_unsigned_int_ty(lt) || is_unsigned_int_ty(rt) {
      vec_of_u(width)
    } else {
      vec_of_i(width)
    }
  }
}

///|
/// Operand promotion for bitwise/shift operators. Integer ops must
/// never float-promote (a `u32 & 1` literal would otherwise become
/// `f32`): when either side is integer-typed both sides fit to the
/// symmetric `bitwise_target_type` (literals convert, scalars
/// splat). Shifts keep the LHS type and always fit the RHS to
/// `shift_rhs_ty(lt)`. Float/bool-only operands (invalid in host
/// MoonBit) fall back to `promote_pair`.
fn promote_bitwise_pair(
  l : String,
  lt : WgslType,
  r : String,
  rt : WgslType,
  is_shift : Bool,
) -> (String, String, WgslType) {
  if is_shift {
    (l, fit_to(r, rt, shift_rhs_ty(lt)), lt)
  } else if int_ty_of(lt) is None && int_ty_of(rt) is None {
    promote_pair(l, lt, r, rt)
  } else {
    let t = bitwise_target_type(lt, rt)
    (fit_to(l, lt, t), fit_to(r, rt, t), t)
  }
}

///|
/// Dotted path for a pure Var/Member chain (`cfg.multiplier`), else
/// `None` (chains rooted at calls/index keep recursive lowering).
fn dotted_path_of(expr : Expr) -> String? {
  match expr {
    Var(name) => Some(name)
    Member(obj, prop) =>
      if prop == "$" {
        // `counter.$.x` derefs transparently to `counter.x`
        // (TypeGPU global-variable slot access).
        dotted_path_of(obj)
      } else {
        match dotted_path_of(obj) {
          Some(base) => Some(base + "." + prop)
          None => None
        }
      }
    _ => None
  }
}

///|
fn dotted_suffix(path : String, prefix : String) -> String {
  if path == prefix {
    return ""
  }
  let parts = path.split(".").map(v => v.to_owned()).collect()
  let nprefix = prefix.split(".").map(v => v.to_owned()).collect()
  let rest : Array[String] = []
  let mut i = nprefix.length()
  while i < parts.length() {
    rest.push(parts[i])
    i += 1
  }
  if rest.is_empty() {
    ""
  } else {
    "." + rest.join(".")
  }
}

///|
/// Longest dotted prefix of `path` present in `externals`. With
/// `proper_only` the full path itself is skipped; with
/// `comptime_only`, `FnRef` entries are skipped.
fn prefix_external(
  env : Env,
  path : String,
  proper_only : Bool,
  comptime_only : Bool,
) -> (String, External)? {
  let parts = path.split(".").map(v => v.to_owned()).collect()
  let mut i = parts.length() - 1
  if proper_only {
    i -= 1
  }
  while i >= 0 {
    let b = StringBuilder()
    let mut j = 0
    while j <= i {
      if j > 0 {
        b.write_string(".")
      }
      b.write_string(parts[j])
      j += 1
    }
    let prefix = b.to_string()
    match env.externals.get(prefix) {
      Some(ext) => {
        let is_fnref = match ext {
          FnRef(_) => true
          _ => false
        }
        if !(comptime_only && is_fnref) {
          return Some((prefix, ext))
        }
      }
      None => ()
    }
    i -= 1
  }
  None
}

///|

///|
/// Bare callee name with a `std.`/`d.` prefix stripped (the whole
/// callee otherwise, so method-style callees keep their dots).
fn bare_builtin_callee(callee : String) -> String {
  let parts : Array[String] = callee.split(".").map(v => v.to_owned()).collect()
  if parts.length() == 2 && (parts[0] == "std" || parts[0] == "d") {
    parts[1]
  } else {
    callee
  }
}

///|
/// Normalized WGSL spelling for callees whose MoonBit/TypeGPU
/// spelling differs from WGSL (`"inverseSqrt"` -> `"inversesqrt"`,
/// `"faceForward"` -> `"faceforward"`, `"mat4f"` -> `"mat4x4f"`),
/// after stripping any `std.`/`d.` prefix; `None` otherwise. Checked
/// before `FnRef` externals in `lower_expr`, because the generator
/// registers these bare names as `FnRef` externals, which would
/// otherwise shadow the normalization and emit invalid WGSL.
fn normalized_call_name(callee : String) -> String? {
  match bare_builtin_callee(callee) {
    "inverseSqrt" => Some("inversesqrt")
    "faceForward" => Some("faceforward")
    "mat4f" => Some("mat4x4f")
    _ => None
  }
}

///|
/// Receiver expression for a method-style callee (`"x.abs"` ->
/// `Var("x")`, `"a.b.clamp"` -> `Member(Var("a"), "b")`), or `None`
/// when the callee is not a plain var/member chain rooted at a
/// non-`std`/`d` name.
fn receiver_expr_of(callee : String) -> Expr? {
  let parts : Array[String] = callee.split(".").map(v => v.to_owned()).collect()
  if parts.length() < 2 {
    return None
  }
  if parts[0] == "" || parts[0] == "std" || parts[0] == "d" {
    return None
  }
  for seg in parts {
    if seg == "" {
      return None
    }
  }
  let mut e = Var(parts[0])
  let mut i = 1
  while i < parts.length() - 1 {
    e = Member(e, parts[i])
    i += 1
  }
  Some(e)
}

///|
/// The WGSL target type named by a `bitcast_*` callee
/// (`"bitcast_f32"`, `"bitcast_vec2u"`, …), a `d.`-prefixed form of
/// either, or one of the deprecated camelCase aliases
/// (`"bitcastU32toF32"`, …); `None` for anything else (including
/// the generic `"bitcast"`, whose target cannot be inferred).
fn bitcast_target_type(callee : String) -> WgslType? {
  let bare = bare_builtin_callee(callee)
  match bare {
    "bitcastU32toF32" | "bitcastI32toF32" => return Some(F32)
    "bitcastU32toI32" | "bitcastF32toI32" => return Some(I32)
    "bitcastF32toU32" | "bitcastI32toU32" => return Some(U32)
    _ => ()
  }
  let parts : Array[String] = bare.split("_").map(v => v.to_owned()).collect()
  if parts.length() != 2 || parts[0] != "bitcast" {
    return None
  }
  match parts[1] {
    "f32" => Some(F32)
    "i32" => Some(I32)
    "u32" => Some(U32)
    "f16" => Some(F16)
    "vec2f" => Some(Vec2f)
    "vec3f" => Some(Vec3f)
    "vec4f" => Some(Vec4f)
    "vec2u" => Some(Vec2u)
    "vec3u" => Some(Vec3u)
    "vec4u" => Some(Vec4u)
    "vec2i" => Some(Vec2i)
    "vec3i" => Some(Vec3i)
    "vec4i" => Some(Vec4i)
    "vec2h" => Some(Vec2h)
    "vec3h" => Some(Vec3h)
    "vec4h" => Some(Vec4h)
    "vec2b" => Some(Vec2b)
    "vec3b" => Some(Vec3b)
    "vec4b" => Some(Vec4b)
    _ => None
  }
}

///|
/// Element type produced by an `atomic*` call: the pointee type of
/// the first argument (`AtomicU32`/`AtomicI32`, or a bare `U32`/
/// `I32` pointer placeholder). `atomicStore` returns the `F32`
/// void placeholder. `None` when `callee` is not an atomic builtin.
fn atomic_ret_type(env : Env, callee : String, args : Array[Expr]) -> WgslType? {
  let bare = bare_builtin_callee(callee)
  let is_atomic = match bare {
    "atomicLoad"
    | "atomicStore"
    | "atomicAdd"
    | "atomicSub"
    | "atomicMax"
    | "atomicMin"
    | "atomicAnd"
    | "atomicOr"
    | "atomicXor"
    | "atomicExchange"
    | "atomicCompareExchangeWeak" => true
    _ => false
  }
  if !is_atomic {
    return None
  }
  if bare == "atomicStore" {
    return Some(F32)
  }
  match args {
    [first, ..] =>
      match type_of(env, first) {
        AtomicU32 | U32 => Some(U32)
        AtomicI32 | I32 => Some(I32)
        _ =>
          match builtin_sig(bare) {
            Some(sig) => Some(sig.ret)
            None => Some(U32)
          }
      }
    [] =>
      match builtin_sig(bare) {
        Some(sig) => Some(sig.ret)
        None => Some(U32)
      }
  }
}

///|
/// Approximate result type of a `texture*` call (documented
/// approximations: sampled textures return `Vec4f`, depth compares
/// and depth loads return `F32`, dimensions return `Vec2u` except
/// for 3d textures, and `textureStore` returns the `F32` void
/// placeholder). `None` when `callee` is not a texture builtin.
fn texture_ret_type(
  env : Env,
  callee : String,
  args : Array[Expr],
) -> WgslType? {
  let bare = bare_builtin_callee(callee)
  let first_ty = match args {
    [first, ..] => type_of(env, first)
    [] => F32
  }
  let depth_first = match first_ty {
    TextureDepth2d => true
    _ => false
  }
  match bare {
    "textureSample"
    | "textureSampleBias"
    | "textureSampleLevel"
    | "textureSampleGrad"
    | "textureSampleBaseClampToEdge"
    | "textureGather"
    | "textureGatherCompare"
    | "textureLoad" => if depth_first { Some(F32) } else { Some(Vec4f) }
    "textureSampleCompare" | "textureSampleCompareLevel" => Some(F32)
    "textureDimensions" =>
      match first_ty {
        Texture3d => Some(Vec3u)
        _ => Some(Vec2u)
      }
    "textureNumLayers" | "textureNumLevels" | "textureNumSamples" => Some(U32)
    "textureStore" => Some(F32)
    _ => None
  }
}

///|
/// Result type of a method-style call (`"x.abs"`, `"v.clamp(..)"`):
/// the registry signature's return for scalar receivers, the
/// receiver type for shape-preserving component-wise/geometric
/// methods on vector receivers, and the scalar component type for
/// `length`/`dot`. `None` when `callee` is not a method call.
fn method_ret_type(env : Env, callee : String) -> WgslType? {
  let mname = match wgsl_method_name(callee) {
    Some(m) => m
    None => return None
  }
  let recv = match receiver_expr_of(callee) {
    Some(e) => e
    None => return None
  }
  let rt = type_of(env, recv)
  let scalar_ret = match builtin_sig(mname) {
    Some(sig) => sig.ret
    None => F32
  }
  if mname == "length" || mname == "dot" {
    if is_vec(rt) {
      Some(component_ty(rt))
    } else {
      Some(scalar_ret)
    }
  } else if is_vec(rt) {
    Some(rt)
  } else {
    Some(scalar_ret)
  }
}

///|

///|
fn is_mat_ty(ty : WgslType) -> Bool {
  match ty {
    Mat2x2f | Mat3x3f | Mat4f => true
    _ => false
  }
}

///|
fn mat_rows_of(ty : WgslType) -> Int32 {
  match ty {
    Mat2x2f => 2
    Mat3x3f => 3
    _ => 4
  }
}

///|
fn vec_of_rows(rows : Int32) -> WgslType {
  match rows {
    2 => Vec2f
    3 => Vec3f
    _ => Vec4f
  }
}

///|
fn arith_result_type(lt : WgslType, rt : WgslType) -> WgslType {
  if is_vec(lt) && is_vec(rt) {
    if is_float_ty(lt) && !is_float_ty(rt) {
      lt
    } else if is_float_ty(rt) && !is_float_ty(lt) {
      rt
    } else if is_float_ty(lt) && is_float_ty(rt) {
      if component_ty(lt) == F32 || component_ty(rt) == F32 {
        vec_of_f(vec_len_of(lt))
      } else {
        lt
      }
    } else if is_unsigned_int_ty(lt) || is_unsigned_int_ty(rt) {
      vec_of_u(vec_len_of(lt))
    } else {
      lt
    }
  } else if is_vec(lt) {
    lt
  } else if is_vec(rt) {
    rt
  } else if is_float_ty(lt) && is_float_ty(rt) {
    if lt == F16 && rt == F16 {
      F16
    } else {
      F32
    }
  } else if is_float_ty(lt) || is_float_ty(rt) {
    F32
  } else if lt == U32 || rt == U32 {
    U32
  } else {
    I32
  }
}

///|
/// Result type of a binary operation with operand types `lt`/`rt`:
/// the single source of truth shared by `type_of`'s `Bin` arm and
/// the `std.add`/`sub`/`mul`/`div` operator-function typing in
/// `builtin_result_type` (including matrix multiply/add rules).
fn binop_result_type(op : BinOp, lt : WgslType, rt : WgslType) -> WgslType {
  match op {
    Eq | NotEq | Lt | LtEq | Gt | GtEq =>
      match bool_vec_of(lt) {
        Some(b) => b
        None =>
          match bool_vec_of(rt) {
            Some(b) => b
            None => Bool
          }
      }
    Mul =>
      if is_mat_ty(lt) && is_mat_ty(rt) {
        lt
      } else if is_mat_ty(lt) && is_vec(rt) {
        vec_of_rows(mat_rows_of(lt))
      } else if is_vec(lt) && is_mat_ty(rt) {
        vec_of_rows(mat_rows_of(rt))
      } else if is_mat_ty(lt) {
        lt
      } else if is_mat_ty(rt) {
        rt
      } else {
        arith_result_type(lt, rt)
      }
    Add | Sub =>
      if is_mat_ty(lt) {
        lt
      } else if is_mat_ty(rt) {
        rt
      } else {
        arith_result_type(lt, rt)
      }
    Shl | Shr => lt
    BitAnd | BitOr | BitXor => bitwise_target_type(lt, rt)
    _ => arith_result_type(lt, rt)
  }
}

///|

///|
/// Result type for a call to a registered builtin, when the
/// registry knows the name: polymorphic component-wise/geometric
/// builtins propagate the first argument's type (select: first
/// arg, step: second), length/distance/dot yield the component
/// type, and everything else uses the registered scalar form.
fn builtin_result_type(
  env : Env,
  callee : String,
  args : Array[Expr],
) -> WgslType? {
  let bare0 = bare_builtin_callee(callee)
  let bare = match bare0 {
    "inverseSqrt" => "inversesqrt"
    "faceForward" => "faceforward"
    _ => bare0
  }
  match builtin_sig(bare) {
    None => None
    Some(sig) =>
      if bare == "identity2" {
        Some(Mat2x2f)
      } else if bare == "identity3" {
        Some(Mat3x3f)
      } else if args.is_empty() {
        Some(sig.ret)
      } else {
        match bare {
          "add" =>
            if args.length() > 1 {
              Some(
                binop_result_type(
                  BinOp::Add,
                  type_of(env, args[0]),
                  type_of(env, args[1]),
                ),
              )
            } else {
              Some(type_of(env, args[0]))
            }
          "sub" =>
            if args.length() > 1 {
              Some(
                binop_result_type(
                  BinOp::Sub,
                  type_of(env, args[0]),
                  type_of(env, args[1]),
                ),
              )
            } else {
              Some(type_of(env, args[0]))
            }
          "mul" =>
            if args.length() > 1 {
              Some(
                binop_result_type(
                  BinOp::Mul,
                  type_of(env, args[0]),
                  type_of(env, args[1]),
                ),
              )
            } else {
              Some(type_of(env, args[0]))
            }
          "div" =>
            if args.length() > 1 {
              Some(
                binop_result_type(
                  BinOp::Div,
                  type_of(env, args[0]),
                  type_of(env, args[1]),
                ),
              )
            } else {
              Some(type_of(env, args[0]))
            }
          "step" =>
            if args.length() > 1 {
              Some(type_of(env, args[1]))
            } else {
              Some(sig.ret)
            }
          "select" => Some(type_of(env, args[0]))
          "eq" | "ne" | "lt" | "le" | "gt" | "ge" =>
            match bool_vec_of(type_of(env, args[0])) {
              Some(b) => Some(b)
              None => Some(Bool)
            }
          "length" | "distance" | "dot" =>
            Some(component_ty(type_of(env, args[0])))
          "countLeadingZeros"
          | "countTrailingZeros"
          | "countOneBits"
          | "firstLeadingBit"
          | "firstTrailingBit"
          | "reverseBits"
          | "extractBits"
          | "insertBits" => Some(type_of(env, args[0]))
          "sin"
          | "cos"
          | "tan"
          | "asin"
          | "acos"
          | "atan"
          | "atan2"
          | "sinh"
          | "cosh"
          | "tanh"
          | "asinh"
          | "acosh"
          | "atanh"
          | "exp"
          | "exp2"
          | "log"
          | "log2"
          | "sqrt"
          | "inversesqrt"
          | "pow"
          | "ceil"
          | "floor"
          | "round"
          | "trunc"
          | "fract"
          | "abs"
          | "sign"
          | "min"
          | "max"
          | "clamp"
          | "mix"
          | "smoothstep"
          | "saturate"
          | "quantizeToF16"
          | "ldexp"
          | "fma"
          | "normalize"
          | "reflect"
          | "refract"
          | "faceforward"
          | "cross"
          | "transpose"
          | "copy"
          | "radians"
          | "degrees"
          | "dpdx"
          | "dpdxCoarse"
          | "dpdxFine"
          | "dpdy"
          | "dpdyCoarse"
          | "dpdyFine"
          | "fwidth"
          | "fwidthCoarse"
          | "fwidthFine"
          | "mod"
          | "neg"
          | "bitShiftLeft"
          | "bitShiftRight"
          | "intdiv"
          | "and"
          | "or"
          | "not" => Some(type_of(env, args[0]))
          _ => Some(sig.ret)
        }
      }
  }
}

///|
fn ty_uses_f16(ty : WgslType) -> Bool {
  match ty {
    F16 | Vec2h | Vec3h | Vec4h => true
    ArrayOf(elem) => ty_uses_f16(elem)
    _ => false
  }
}

///|
fn expr_uses_f16(expr : Expr) -> Bool {
  match expr {
    Call(callee, args) => {
      let bitcast_f16 = match bitcast_target_type(callee) {
        Some(t) => ty_uses_f16(t)
        None => false
      }
      bitcast_f16 ||
      callee == "f16" ||
      callee == "vec2h" ||
      callee == "vec3h" ||
      callee == "vec4h" ||
      bare_builtin_callee(callee) == "f16" ||
      bare_builtin_callee(callee) == "vec2h" ||
      bare_builtin_callee(callee) == "vec3h" ||
      bare_builtin_callee(callee) == "vec4h" ||
      args.any(a => expr_uses_f16(a))
    }
    Bin(_, l, r) => expr_uses_f16(l) || expr_uses_f16(r)
    Log(_, l, r) => expr_uses_f16(l) || expr_uses_f16(r)
    Un(_, e) => expr_uses_f16(e)
    Ternary(c, a, b) => expr_uses_f16(c) || expr_uses_f16(a) || expr_uses_f16(b)
    Member(obj, _) => expr_uses_f16(obj)
    Index(obj, idx) => expr_uses_f16(obj) || expr_uses_f16(idx)
    ArrayLit(elems) => elems.any(e => expr_uses_f16(e))
    ObjectLit(fields) => fields.any(f => expr_uses_f16(f.1))
    _ => false
  }
}

///|
fn stmt_uses_f16(stmt : Stmt) -> Bool {
  match stmt {
    Block(ss) => ss.any(s => stmt_uses_f16(s))
    Let(_, _, e) => expr_uses_f16(e)
    Assign(_, _, e) => expr_uses_f16(e)
    ExprStmt(e) => expr_uses_f16(e)
    Return(Some(e)) => expr_uses_f16(e)
    Return(None) => false
    If(c, a, b) =>
      expr_uses_f16(c) ||
      stmt_uses_f16(a) ||
      (match b {
        Some(bb) => stmt_uses_f16(bb)
        None => false
      })
    For(init, cond, update, body) =>
      stmt_uses_f16(init) ||
      expr_uses_f16(cond) ||
      stmt_uses_f16(update) ||
      stmt_uses_f16(body)
    ForOf(_, _, iter, body) => expr_uses_f16(iter) || stmt_uses_f16(body)
    Switch(disc, cases) =>
      expr_uses_f16(disc) || cases.any(c => stmt_uses_f16(c.1))
    Postfix(_, e) => expr_uses_f16(e)
    _ => false
  }
}

///|
fn fn_uses_f16(f : GpuFn) -> Bool {
  f.params.any(p => ty_uses_f16(p.ty)) ||
  (match f.ret {
    Some(t) => ty_uses_f16(t)
    None => false
  }) ||
  f.storage.any(s => ty_uses_f16(s.1)) ||
  f.ret_fields.any(rf => ty_uses_f16(rf.ty)) ||
  stmt_uses_f16(f.body)
}

///|
fn is_hex_literal(text : String) -> Bool {
  let cs : Array[Char] = text.iter().collect()
  let start = if cs.length() > 0 && (cs[0] == '-' || cs[0] == '+') {
    1
  } else {
    0
  }
  cs.length() > start + 1 &&
  cs[start] == '0' &&
  (cs[start + 1] == 'x' || cs[start + 1] == 'X')
}

///|
fn type_of(env : Env, expr : Expr) -> WgslType {
  match expr {
    Num(text) =>
      if has_u_suffix(text) {
        U32
      } else if is_hex_literal(text) {
        // Hex integers are integers even when they contain the
        // letters e/E (e.g. 0xED5AD4BB hash multipliers must stay
        // exact u32 values, never float-rounded).
        I32
      } else if text.contains(".") || text.contains("e") || text.contains("E") {
        F32
      } else {
        I32
      }
    Bool(_) => Bool
    Null => F32
    Str(_) => F32
    Var(name) => env.lookup(name)
    Bin(op, l, r) => {
      let lt = type_of(env, l)
      let rt = type_of(env, r)
      // Shifts yield the LHS type (WGSL shift result type is the
      // type of the left operand); the RHS is a u32 count. All other
      // rules live in `binop_result_type`.
      binop_result_type(op, lt, rt)
    }
    Log(_, l, _) => type_of(env, l)
    Un(op, e) =>
      match op {
        Not => {
          let ot = type_of(env, e)
          if is_bool_vec(ot) {
            ot
          } else {
            Bool
          }
        }
        _ => type_of(env, e)
      }
    Ternary(_, a, b) => {
      let at = type_of(env, a)
      let bt = type_of(env, b)
      if at == bt {
        at
      } else {
        arith_result_type(at, bt)
      }
    }
    Index(obj, _) => {
      let ot = type_of(env, obj)
      match ot {
        ArrayOf(elem) => elem
        _ => if is_vec(ot) { component_ty(ot) } else { F32 }
      }
    }
    Member(obj, prop) => {
      // Struct-returning calls: WGSL `frexp` yields
      // `{ mantissa: T, exp: i32 }`; TypeGPU's composite `modf`
      // yields `{ fract: T, whole: T }` (both fields keep the
      // operand type, lowered separately in `lower_expr`).
      let special : WgslType? = match obj {
        Call(callee0, cargs) =>
          match bare_builtin_callee(callee0) {
            "frexp" =>
              match cargs {
                [first, ..] => {
                  let ft = type_of(env, first)
                  if prop == "exp" || prop == "exponent" {
                    Some(
                      if is_vec(ft) {
                        vec_of_i(vec_len_of(ft))
                      } else {
                        I32
                      },
                    )
                  } else {
                    Some(ft)
                  }
                }
                [] => Some(F32)
              }
            "modf" =>
              match cargs {
                [first, ..] => Some(type_of(env, first))
                [] => Some(F32)
              }
            _ => None
          }
        _ => None
      }
      let full = match dotted_path_of(obj) {
        Some(base) => Some(base + "." + prop)
        None => None
      }
      let projected : WgslType? = match full {
        Some(p) =>
          match prefix_external(env, p, false, false) {
            Some((prefix, ext)) =>
              if prefix == p {
                Some(external_type(ext))
              } else {
                None
              }
            None => None
          }
        None => None
      }
      match projected {
        Some(t) => t
        None =>
          match special {
            Some(t) => t
            None => {
              let ot = type_of(env, obj)
              if prop == "$" {
                ot
              } else if is_vec(ot) {
                swizzle_type(ot, prop)
              } else {
                F32
              }
            }
          }
      }
    }
    Call(callee, args) =>
      match callee {
        "d.vec2f" | "vec2f" => Vec2f
        "d.vec3f" | "vec3f" => Vec3f
        "d.vec4f" | "vec4f" => Vec4f
        "d.vec2u" | "vec2u" => Vec2u
        "d.vec3u" | "vec3u" => Vec3u
        "d.vec4u" | "vec4u" => Vec4u
        "d.vec2i" | "vec2i" => Vec2i
        "d.vec3i" | "vec3i" => Vec3i
        "d.vec4i" | "vec4i" => Vec4i
        "d.vec2h" | "vec2h" => Vec2h
        "d.vec3h" | "vec3h" => Vec3h
        "d.vec4h" | "vec4h" => Vec4h
        "d.vec2b" | "vec2b" => Vec2b
        "d.vec3b" | "vec3b" => Vec3b
        "d.vec4b" | "vec4b" => Vec4b
        "d.mat2x2f" | "mat2x2f" => Mat2x2f
        "d.mat3x3f" | "mat3x3f" => Mat3x3f
        "d.mat4f" | "mat4f" => Mat4f
        "d.u32" | "u32" => U32
        "d.i32" | "i32" => I32
        "d.f32" | "f32" => F32
        "d.f16" | "f16" => F16
        name =>
          match bitcast_target_type(name) {
            Some(t) => t
            None =>
              match atomic_ret_type(env, name, args) {
                Some(t) => t
                None =>
                  match texture_ret_type(env, name, args) {
                    Some(t) => t
                    None =>
                      match method_ret_type(env, name) {
                        Some(t) => t
                        None =>
                          match builtin_result_type(env, name, args) {
                            Some(t) => t
                            None =>
                              match env.sibling_rets.get(name) {
                                Some(t) => t
                                None =>
                                  match env.externals.get(name) {
                                    Some(ext) => external_type(ext)
                                    None => F32
                                  }
                              }
                          }
                      }
                  }
              }
          }
      }
    ArrayLit(elems) =>
      match elems {
        [first, ..] => ArrayOf(type_of(env, first))
        [] => ArrayOf(F32)
      }
    ObjectLit(fields) =>
      match fields {
        [(_, e)] => type_of(env, e)
        [_, _] => Vec2f
        [_, _, _] => Vec3f
        _ => Vec4f
      }
  }
}

///|
fn lower_expr(env : Env, expr : Expr) -> String {
  match expr {
    Num(text) => num_literal(text, type_of(env, expr) == F32)
    Bool(b) => if b { "true" } else { "false" }
    Null => "0.0"
    Str(s) => "\"\{s}\""
    Var(name) =>
      match env.aliases.get(name) {
        Some(a) => a
        None =>
          match env.externals.get(name) {
            Some(F64(v)) => format_float(v)
            Some(I64(v)) => v.to_string()
            Some(Bool(b)) => if b { "true" } else { "false" }
            Some(Vec2F(x, y)) => "vec2f(\{format_float(x)}, \{format_float(y)})"
            Some(Vec3F(x, y, z)) =>
              "vec3f(\{format_float(x)}, \{format_float(y)}, \{format_float(z)})"
            Some(Vec4F(x, y, z, w)) =>
              "vec4f(\{format_float(x)}, \{format_float(y)}, \{format_float(z)}, \{format_float(w)})"
            Some(FnRef(name)) => name
            None => name
          }
      }
    Bin(op, l, r) => {
      let lt = type_of(env, l)
      let rt = type_of(env, r)
      let (ls, rs, result_ty) = if op == Mul && (is_mat_ty(lt) || is_mat_ty(rt)) {
        (lower_expr(env, l), lower_expr(env, r), type_of(env, expr))
      } else if op == BitAnd ||
        op == BitOr ||
        op == BitXor ||
        op == Shl ||
        op == Shr {
        promote_bitwise_pair(
          lower_expr(env, l),
          lt,
          lower_expr(env, r),
          rt,
          op == Shl || op == Shr,
        )
      } else {
        promote_pair(lower_expr(env, l), lt, lower_expr(env, r), rt)
      }
      ignore(result_ty)
      let op_text = match op {
        Add => "+"
        Sub => "-"
        Mul => "*"
        Div => "/"
        Mod => "%"
        Eq => "=="
        NotEq => "!="
        Lt => "<"
        LtEq => "<="
        Gt => ">"
        GtEq => ">="
        BitAnd => "&"
        BitOr => "|"
        BitXor => "^"
        Shl => "<<"
        Shr => ">>"
      }
      "(\{ls} \{op_text} \{rs})"
    }
    Log(op, l, r) => {
      let op_text = match op {
        And => "&&"
        Or => "||"
        Coalesce => "??"
      }
      if op == Coalesce {
        // Numbers are never null in the typed WGSL world; coalesce
        // degrades to the left operand (documented simplification).
        lower_expr(env, l)
      } else {
        "(\{lower_expr(env, l)} \{op_text} \{lower_expr(env, r)})"
      }
    }
    Un(op, e) =>
      match op {
        // WGSL has no unary-plus operator; `+e` lowers to just `e`.
        Plus => "(\{lower_expr(env, e)})"
        Neg => "-(\{lower_expr(env, e)})"
        Not => "!(\{lower_expr(env, e)})"
        BitNot => {
          let ot = type_of(env, e)
          let inner = lower_expr(env, e)
          if ot == F32 || ot == F16 {
            // WGSL `~` is integer-only; float operands convert
            // numerically to i32, negate bits, and convert back
            // (mirrors the TS semantics of `~` on numbers).
            "\{type_name(ot)}(~(i32(\{inner})))"
          } else if is_float_ty(ot) && is_vec(ot) {
            let iv = type_name(vec_of_i(vec_len_of(ot)))
            "\{type_name(ot)}(~(\{iv}(\{inner})))"
          } else {
            "~(\{inner})"
          }
        }
      }
    Ternary(c, a, b) => {
      let cond = lower_cond(env, c)
      let at = type_of(env, a)
      let bt = type_of(env, b)
      let (pa, pb, _) = promote_pair(
        lower_expr(env, a),
        at,
        lower_expr(env, b),
        bt,
      )
      "select(\{pb}, \{pa}, \{cond})"
    }
    Index(obj, idx) =>
      match idx {
        Str(prop) => "\{lower_expr(env, obj)}.\{prop}"
        _ => "\{lower_expr(env, obj)}[\{lower_expr(env, idx)}]"
      }
    Member(obj, prop) => {
      // Struct-returning calls first: WGSL `frexp(x)` returns a
      // struct usable bare as `frexp(x).mantissa` / `frexp(x).exp`;
      // TypeGPU's composite `modf` has no WGSL builtin, so its
      // fields lower to `fract(x)` / `trunc(x)`.
      let special_text : String? = match obj {
        Call(callee0, cargs) =>
          match bare_builtin_callee(callee0) {
            "frexp" => {
              let field = match prop {
                "exp" | "exponent" => "exp"
                _ => "fract"
              }
              Some("\{lower_expr(env, obj)}.\{field}")
            }
            "modf" =>
              match cargs {
                [_single] =>
                  if prop == "mantissa" || prop == "fract" {
                    Some("\{lower_expr(env, obj)}.fract")
                  } else if prop == "whole" || prop == "int" || prop == "trunc" {
                    Some("\{lower_expr(env, obj)}.whole")
                  } else {
                    None
                  }
                _ => None
              }
            _ => None
          }
        _ => None
      }
      if prop == "$" {
        return lower_expr(env, obj)
      }
      match special_text {
        Some(t) => t
        None => {
          let full = match dotted_path_of(obj) {
            Some(base) => Some(base + "." + prop)
            None => None
          }
          match full {
            Some(p) => {
              // A shorter comptime prefix (e.g. a head vec external)
              // keeps the historical `vec3f(...).z` WGSL; otherwise the
              // longest dotted prefix in externals wins, inlining a
              // projected comptime scalar or emitting the FnRef name.
              let proper_source : String? = match
                prefix_external(env, p, true, true) {
                Some((prefix, ext)) =>
                  Some(external_literal(ext) + dotted_suffix(p, prefix))
                None => None
              }
              match proper_source {
                Some(text) => text
                None =>
                  match prefix_external(env, p, false, false) {
                    Some((prefix, ext)) => {
                      let suffix = dotted_suffix(p, prefix)
                      match ext {
                        FnRef(name) => name + suffix
                        _ => external_literal(ext) + suffix
                      }
                    }
                    None => "\{lower_expr(env, obj)}.\{prop}"
                  }
              }
            }
            None => "\{lower_expr(env, obj)}.\{prop}"
          }
        }
      }
    }
    Call(callee, args) => {
      // Atomic calls take a pointer to the atomic location: emit
      // the receiver as `&(<expr>)` (storage/workgroup variables).
      let atomic_text : String? = match atomic_ret_type(env, callee, args) {
        Some(_) =>
          if args.length() > 0 {
            let parts : Array[String] = callee
              .split(".")
              .map(v => v.to_owned())
              .collect()
            let bare = if parts.length() > 1 &&
              (parts[0] == "std" || parts[0] == "d") {
              parts[1].to_string()
            } else {
              callee
            }
            let first = lower_expr(env, args[0])
            let rest_parts : Array[String] = []
            for i in 1..<args.length() {
              rest_parts.push(lower_expr(env, args[i]))
            }
            let rest = if rest_parts.is_empty() {
              ""
            } else {
              ", " + rest_parts.join(", ")
            }
            Some("\{bare}(&(\{first})\{rest})")
          } else {
            None
          }
        None => None
      }
      let arg_strs = args.map(a => lower_expr(env, a)).join(", ")
      // `bitcast_<target>(x)` (and the camelCase aliases) lower to
      // the templated WGSL form; checked before externals because
      // the generator registers such callees as `FnRef` externals.
      // The generic `bitcast(x)` has no inferable target and keeps
      // its historical pass-through emission.
      match atomic_text {
        Some(t) => t
        None =>
          match bitcast_target_type(callee) {
            Some(target) => "bitcast<\{type_name(target)}>(\{arg_strs})"
            None =>
              match operator_fn_text(env, callee, args) {
                Some(t) => t
                None =>
                  match normalized_call_name(callee) {
                    Some(nname) => "\{nname}(\{arg_strs})"
                    None =>
                      match env.externals.get(callee) {
                        Some(FnRef(wgsl_name)) => "\{wgsl_name}(\{arg_strs})"
                        Some(ext) => external_literal(ext)
                        None => {
                          // Method-style calls (`x.abs()`, `v.clamp(a, b)`): the
                          // receiver is the dotted prefix rebuilt as a
                          // var/member chain and becomes the first argument.
                          // `std.`/`d.`-prefixed callees keep the historical
                          // prefix-stripping path below, byte-identically.
                          let method_text : String? = match
                            wgsl_method_name(callee) {
                            Some(mname) =>
                              match receiver_expr_of(callee) {
                                Some(recv) => {
                                  let recv_text = lower_expr(env, recv)
                                  if arg_strs.is_empty() {
                                    Some("\{mname}(\{recv_text})")
                                  } else {
                                    Some("\{mname}(\{recv_text}, \{arg_strs})")
                                  }
                                }
                                None => None
                              }
                            None => None
                          }
                          match method_text {
                            Some(t) => t
                            None => {
                              let parts : Array[String] = callee
                                .split(".")
                                .map(v => v.to_owned())
                                .collect()
                              let bare = if parts.length() > 1 &&
                                (parts[0] == "std" || parts[0] == "d") {
                                parts[1].to_string()
                              } else {
                                callee.replace_all(old=".", new="_")
                              }
                              let bare2 = match bare {
                                "inverseSqrt" => "inversesqrt"
                                "faceForward" => "faceforward"
                                "mat4f" => "mat4x4f"
                                other =>
                                  if env.sibling_rets.contains(other) {
                                    wgsl_emit_name(other)
                                  } else {
                                    other
                                  }
                              }
                              "\{bare2}(\{arg_strs})"
                            }
                          }
                        }
                      }
                  }
              }
          }
      }
    }
    ArrayLit(elems) => {
      let elem_ty = match elems {
        [first, ..] => type_of(env, first)
        [] => F32
      }
      let items = elems
        .map(e => {
          let t = type_of(env, e)
          convert(lower_expr(env, e), t, elem_ty)
        })
        .join(", ")
      "array<\{type_name(elem_ty)}, \{elems.length()}>(\{items})"
    }
    ObjectLit(fields) =>
      match fields {
        [(_, e)] => lower_expr(env, e)
        [_, _, _, _, ..] => {
          let items = fields.map(fn(f) { lower_expr(env, f.1) }).join(", ")
          "vec4f(\{items})"
        }
        [_, _, _] => {
          let items = fields.map(fn(f) { lower_expr(env, f.1) }).join(", ")
          "vec3f(\{items})"
        }
        _ => {
          let items = fields.map(fn(f) { lower_expr(env, f.1) }).join(", ")
          "vec2f(\{items})"
        }
      }
  }
}

///|
fn indent_str(n : Int32) -> String {
  let b = StringBuilder()
  for _ in 0..<n {
    b.write_string("  ")
  }
  b.to_string()
}

///|

///|
fn lower_cond(env : Env, cond : Expr) -> String {
  let ct = type_of(env, cond)
  let cs = lower_expr(env, cond)
  if ct == Bool || is_bool_vec(ct) {
    cs
  } else if is_vec(ct) {
    "(\{cs} != \{splat("0", I32, ct)})"
  } else if ct == F32 {
    "(\{cs} != 0.0)"
  } else if ct == F16 {
    "(\{cs} != f16(0.0))"
  } else if ct == U32 {
    "(\{cs} != 0u)"
  } else {
    "(\{cs} != 0)"
  }
}

///|
/// Emit a block directly after a header (`if (...)`, `for (...)`):
/// the opening brace stays on the header line.
fn lower_block(
  env : Env,
  block : Stmt,
  indent : Int32,
  out : StringBuilder,
) -> Unit {
  let pad = indent_str(indent)
  let saved = save_scope(env)
  out.write_string("{\n")
  match block {
    Block(stmts) =>
      for s in stmts {
        lower_stmt(env, s, indent + 1, out)
      }
    other => lower_stmt(env, other, indent + 1, out)
  }
  restore_scope(env, saved)
  out.write_string("\{pad}}\n")
}

///|

///|
/// Assignment targets are l-values: external names are never inlined.
fn lower_target(env : Env, target : Expr) -> String {
  match target {
    Var(name) =>
      match env.aliases.get(name) {
        Some(a) => a
        None => name
      }
    Member(obj, prop) =>
      if prop == "$" {
        lower_target(env, obj)
      } else {
        "\{lower_target(env, obj)}.\{prop}"
      }
    Index(obj, idx) => "\{lower_target(env, obj)}[\{lower_expr(env, idx)}]"
    other => lower_expr(env, other)
  }
}

///|
/// Lower a returned expression: when the fn returns a `ret_fields`
/// struct (`env.ret_struct`), an object literal is rewritten to a
/// `<fn>_out(...)` positional constructor (fields in `ret_fields`
/// order, aborting on a missing field); any other expression lowers
/// plainly. Shared by explicit `Return` and implicit tail-expression
/// returns (`lower_tail_stmt`).
fn lower_return_value(env : Env, expr : Expr) -> String {
  match env.ret_struct {
    Some(sn) =>
      match expr {
        ObjectLit(fields) => {
          let vals : Array[String] = []
          for rf in env.ret_fields {
            let mut found : String? = None
            for (fname, fexpr) in fields {
              if fname == rf.name {
                found = Some(lower_expr(env, fexpr))
              }
            }
            match found {
              Some(t) => vals.push(t)
              None =>
                abort(
                  "lowering: return object missing field '" +
                  rf.name +
                  "' for struct " +
                  sn,
                )
            }
          }
          "\{sn}(\{vals.join(", ")})"
        }
        _ => lower_expr(env, expr)
      }
    None => lower_expr(env, expr)
  }
}

///|
fn lower_stmt(
  env : Env,
  stmt : Stmt,
  indent : Int32,
  out : StringBuilder,
) -> Unit {
  let pad = indent_str(indent)
  match stmt {
    Block(stmts) => {
      let saved = save_scope(env)
      out.write_string(pad + "{\n")
      for s in stmts {
        lower_stmt(env, s, indent + 1, out)
      }
      restore_scope(env, saved)
      out.write_string(pad + "}\n")
    }
    Let(name, mutable, init) => {
      let ty = type_of(env, init)
      let init_text = lower_expr(env, init)
      env.vars[name] = ty
      let ename = wgsl_emit_name(name)
      if ename != name {
        env.aliases[name] = ename
      } else {
        env.aliases.remove(name)
      }
      let kw = if mutable { "var" } else { "let" }
      out.write_string("\{pad}\{kw} \{ename} = \{init_text};\n")
    }
    Assign(target, op, value) => {
      let tt = type_of(env, target)
      let vt = type_of(env, value)
      let value_text = lower_expr(env, value)
      // Plain `=` keeps `convert` to the target type. Compound ops
      // fit the value to the target (splat for a vector target);
      // shift-assign fits to the u32 shift-count type instead, so
      // `acc <<= k` (k: i32) emits `u32(k)`, never `i32(k)`.
      let v = if op == "=" {
        convert(value_text, vt, tt)
      } else if op == "<<=" || op == ">>=" {
        fit_to(value_text, vt, shift_rhs_ty(tt))
      } else {
        fit_to(value_text, vt, tt)
      }
      out.write_string("\{pad}\{lower_target(env, target)} \{op} \{v};\n")
    }
    ExprStmt(e) => out.write_string("\{pad}\{lower_expr(env, e)};\n")
    Return(Some(e)) =>
      out.write_string("\{pad}return \{lower_return_value(env, e)};\n")
    Return(None) => out.write_string("\{pad}return;\n")
    If(cond, then_block, else_block) => {
      out.write_string("\{pad}if (\{lower_cond(env, cond)}) ")
      lower_block(env, then_block, indent, out)
      match else_block {
        Some(b) => {
          out.write_string("\{pad}else ")
          lower_block(env, b, indent, out)
        }
        None => ()
      }
    }
    For(init, cond, update, body) => {
      let saved = save_scope(env)
      out.write_string("\{pad}for (")
      // init is emitted inline without trailing newline handling:
      let init_str = stmt_inline(env, init)
      out.write_string("\{init_str}; \{lower_cond(env, cond)}; ")
      out.write_string("\{stmt_inline(env, update)}) ")
      lower_block(env, body, indent, out)
      restore_scope(env, saved)
    }
    ForOf(name, mutable, iter, body) => {
      let saved = save_scope(env)
      let iter_ty = type_of(env, iter)
      let elem_ty = match iter_ty {
        ArrayOf(elem) => elem
        _ => F32
      }
      env.vars[name] = elem_ty
      let ename = wgsl_emit_name(name)
      if ename != name {
        env.aliases[name] = ename
      } else {
        env.aliases.remove(name)
      }
      let kw = if mutable { "var" } else { "let" }
      let idx_name = "_idx" + indent.to_string()
      let len_text = match iter {
        ArrayLit(elems) => elems.length().to_string() + "u"
        Var(vname) =>
          if env.storage_names.any(n => n == vname) {
            "arrayLength(&" + lower_expr(env, iter) + ")"
          } else {
            "arrayLength(" + lower_expr(env, iter) + ")"
          }
        _ => "arrayLength(" + lower_expr(env, iter) + ")"
      }
      out.write_string(
        "\{pad}for (var \{idx_name} = 0u; \{idx_name} < \{len_text}; \{idx_name}++) {\n",
      )
      out.write_string(
        "\{indent_str(indent + 1)}\{kw} \{ename} = \{lower_expr(env, iter)}[\{idx_name}];\n",
      )
      // Re-emit body statements at the deeper indent.
      match body {
        Block(stmts) =>
          for s in stmts {
            lower_stmt(env, s, indent + 1, out)
          }
        other => lower_stmt(env, other, indent + 1, out)
      }
      restore_scope(env, saved)
      out.write_string("\{pad}}\n")
    }
    Break => out.write_string("\{pad}break;\n")
    Continue => out.write_string("\{pad}continue;\n")
    Switch(disc, cases) => {
      out.write_string("\{pad}switch (\{lower_expr(env, disc)}) {\n")
      let mut has_default = false
      for (case_expr, case_body) in cases {
        match case_expr {
          Some(e) =>
            out.write_string(
              "\{indent_str(indent + 1)}case \{lower_expr(env, e)}: {\n",
            )
          None => {
            has_default = true
            out.write_string("\{indent_str(indent + 1)}default: {\n")
          }
        }
        let saved = save_scope(env)
        let stmts = match case_body {
          Block(ss) => ss
          other => [other]
        }
        for s in stmts {
          lower_stmt(env, s, indent + 2, out)
        }
        restore_scope(env, saved)
        out.write_string("\{indent_str(indent + 1)}}\n")
      }
      if !has_default {
        out.write_string("\{indent_str(indent + 1)}default: {}\n")
      }
      out.write_string("\{pad}}\n")
    }
    Postfix(op, target) =>
      out.write_string("\{pad}\{lower_target(env, target)}\{op};\n")
  }
}

///|
fn stmt_inline(env : Env, stmt : Stmt) -> String {
  let b = StringBuilder()
  lower_stmt(env, stmt, 0, b)
  let text = b.to_string().trim()
  let chars : Array[Char] = text.iter().collect()
  let out = StringBuilder()
  for i in 0..<chars.length() {
    if !(i == chars.length() - 1 && chars[i] == ';') {
      out.write_char(chars[i])
    }
  }
  out.to_string()
}

///|
fn first_return_type(env : Env, stmt : Stmt) -> WgslType? {
  match stmt {
    Return(Some(e)) => Some(type_of(env, e))
    Let(name, _, init) => {
      env.vars[name] = type_of(env, init)
      None
    }
    Block(stmts) => {
      let saved = save_scope(env)
      for s in stmts {
        match first_return_type(env, s) {
          Some(t) => {
            restore_scope(env, saved)
            return Some(t)
          }
          None => ()
        }
      }
      restore_scope(env, saved)
      None
    }
    If(_, a, b) => {
      let saved_a = save_scope(env)
      let ra = first_return_type(env, a)
      restore_scope(env, saved_a)
      match ra {
        Some(t) => Some(t)
        None =>
          match b {
            Some(bb) => {
              let saved_b = save_scope(env)
              let rb = first_return_type(env, bb)
              restore_scope(env, saved_b)
              rb
            }
            None => None
          }
      }
    }
    For(init, _, _, body) => {
      let saved = save_scope(env)
      ignore(first_return_type(env, init))
      let res = first_return_type(env, body)
      restore_scope(env, saved)
      res
    }
    ForOf(name, _, iter, body) => {
      let saved = save_scope(env)
      let elem_ty = match type_of(env, iter) {
        ArrayOf(elem) => elem
        _ => F32
      }
      env.vars[name] = elem_ty
      let res = first_return_type(env, body)
      restore_scope(env, saved)
      res
    }
    Switch(_, cases) => {
      for (_, body) in cases {
        let saved = save_scope(env)
        let rc = first_return_type(env, body)
        restore_scope(env, saved)
        match rc {
          Some(t) => return Some(t)
          None => ()
        }
      }
      None
    }
    _ => None
  }
}

///|
/// Module-level storage-buffer declarations for `storage`, in given
/// order. Binding numbers are 0-based indices into this list under
/// `@group(0)`: for compute modules the whole bind-group layout is
/// app-defined (GpuCore's sprite bindings 0-3 are a vertex/fragment
/// pipeline concern and do not reserve numbers here).
fn storage_decl_block(storage : Array[(String, WgslType, String)]) -> String {
  let lines : Array[String] = []
  for i in 0..<storage.length() {
    let (name, elem, access) = storage[i]
    lines.push(
      "@group(0) @binding(\{i}) var<storage, \{access}> \{wgsl_emit_name(name)}: array<\{type_name(elem)}>",
    )
  }
  let suffix = if lines.is_empty() { "" } else { ";" }
  lines.join(";\n") + suffix
}

///|
/// Root variable name of an l-value expression chain, if any.
fn root_of(expr : Expr) -> String? {
  match expr {
    Var(name) => Some(name)
    Member(obj, _) => root_of(obj)
    Index(obj, _) => root_of(obj)
    _ => None
  }
}

///|
/// Collect storage roots written (assigned, postfix-updated, or
/// passed as the atomic location) anywhere in an expression.
fn expr_write_roots(expr : Expr, acc : Map[String, Bool]) -> Unit {
  match expr {
    Call(callee, args) => {
      match bare_builtin_callee(callee) {
        "atomicLoad"
        | "atomicStore"
        | "atomicAdd"
        | "atomicSub"
        | "atomicMax"
        | "atomicMin"
        | "atomicAnd"
        | "atomicOr"
        | "atomicXor"
        | "atomicExchange"
        | "atomicCompareExchangeWeak" =>
          match args {
            [first, ..] =>
              match root_of(first) {
                Some(r) => acc[r] = true
                None => ()
              }
            [] => ()
          }
        _ => ()
      }
      for a in args {
        expr_write_roots(a, acc)
      }
    }
    Bin(_, l, r) => {
      expr_write_roots(l, acc)
      expr_write_roots(r, acc)
    }
    Log(_, l, r) => {
      expr_write_roots(l, acc)
      expr_write_roots(r, acc)
    }
    Un(_, e) => expr_write_roots(e, acc)
    Ternary(c, a, b) => {
      expr_write_roots(c, acc)
      expr_write_roots(a, acc)
      expr_write_roots(b, acc)
    }
    Member(obj, _) => expr_write_roots(obj, acc)
    Index(obj, idx) => {
      expr_write_roots(obj, acc)
      expr_write_roots(idx, acc)
    }
    ArrayLit(elems) =>
      for e in elems {
        expr_write_roots(e, acc)
      }
    ObjectLit(fields) =>
      for (_, e) in fields {
        expr_write_roots(e, acc)
      }
    _ => ()
  }
}

///|
/// Collect storage roots written anywhere in a statement tree.
fn stmt_write_roots(stmt : Stmt, acc : Map[String, Bool]) -> Unit {
  match stmt {
    Block(ss) =>
      for s in ss {
        stmt_write_roots(s, acc)
      }
    Let(_, _, e) => expr_write_roots(e, acc)
    Assign(target, _, e) => {
      match root_of(target) {
        Some(r) => acc[r] = true
        None => ()
      }
      expr_write_roots(target, acc)
      expr_write_roots(e, acc)
    }
    ExprStmt(e) => expr_write_roots(e, acc)
    Return(Some(e)) => expr_write_roots(e, acc)
    Return(None) => ()
    If(c, a, b) => {
      expr_write_roots(c, acc)
      stmt_write_roots(a, acc)
      match b {
        Some(bb) => stmt_write_roots(bb, acc)
        None => ()
      }
    }
    For(init, cond, update, body) => {
      stmt_write_roots(init, acc)
      expr_write_roots(cond, acc)
      stmt_write_roots(update, acc)
      stmt_write_roots(body, acc)
    }
    ForOf(_, _, iter, body) => {
      expr_write_roots(iter, acc)
      stmt_write_roots(body, acc)
    }
    Switch(disc, cases) => {
      expr_write_roots(disc, acc)
      for (_, body) in cases {
        stmt_write_roots(body, acc)
      }
    }
    Postfix(_, target) => {
      match root_of(target) {
        Some(r) => acc[r] = true
        None => ()
      }
      expr_write_roots(target, acc)
    }
    Break | Continue => ()
  }
}

///|
/// Storage declarations with inferred access modes: a buffer is
/// `read_write` iff the body writes it (assignment, postfix, or
/// atomic RMW location), otherwise `read`.
fn storage_with_access(
  storage : Array[(String, WgslType)],
  body : Stmt,
) -> Array[(String, WgslType, String)] {
  let writes : Map[String, Bool] = Map([])
  stmt_write_roots(body, writes)
  storage.map(entry => {
    let (name, elem) = entry
    let access = match writes.get(name) {
      Some(true) => "read_write"
      _ => "read"
    }
    (name, elem, access)
  })
}

///|
/// Number of bundled uniform params a compute fn's lowering
/// allocates a `@binding` for (non-builtin params).
fn compute_uniform_param_count(f : GpuFn) -> Int32 {
  match f.entry {
    Compute(_, _, _) => {
      let mut n = 0
      for i in 0..<f.params.length() {
        match compute_builtin_for_index(f, i) {
          Some(_) => ()
          None => n += 1
        }
      }
      n
    }
    _ => 0
  }
}

///|
/// Lower one `GpuFn` to WGSL: storage globals first (when
/// `include_storage`), then the entry line (`@compute ...`, or
/// `@vertex`/`@fragment` when entry decorations are present — see
/// the `EntryKind` compat rule in `ast.mbt`), then the function
/// itself. Per-parameter decorations from `param_attrs` prefix
/// each vertex/fragment parameter; a compute parameter's explicit
/// `ParamAttr.builtin` wins over the `gid`/`wgid`/`lid` convention
/// (and keeps it out of the packed `u_params` uniform). `ret_attr`
/// decorates a vertex/fragment return value (`-> @<attr> <type>`);
/// it is ignored for compute entries. Struct IO is supported via
/// `ret_fields`: when non-empty, the entry returns a WGSL
/// `struct <fn>_out { ... }` whose fields carry their
/// `param_attr_prefix` decorations, and returned object literals
/// lower to `<fn>_out(...)` (see `lower_return_value`). Vertex/
/// fragment inputs stay flat `param_attrs`-decorated `Param`
/// lists, and multiple vertex outputs are expressed as
/// `ret_fields` entries on the one struct return. Storage names are seeded as
/// `ArrayOf(elem)` variables so `cells[i]` types as the element type
/// through the existing `Index` path (reads and assignment targets).

///|
/// WGSL `@builtin` attribute for a compute-entry param name, if it is
/// one of the conventional invocation-id params.
fn compute_builtin_attr(name : String) -> String? {
  match name {
    "gid" | "global_invocation_id" => Some("global_invocation_id")
    "wgid" | "workgroup_id" => Some("workgroup_id")
    "lid" | "local_invocation_id" => Some("local_invocation_id")
    _ => None
  }
}

///|
/// The `ParamAttr` decorating parameter `idx`, if `param_attrs`
/// reaches it (a shorter array means trailing params undecorated).
fn param_attr_for(attrs : Array[ParamAttr], idx : Int32) -> ParamAttr? {
  if idx < attrs.length() {
    Some(attrs[idx])
  } else {
    None
  }
}

///|
/// Whether a `ParamAttr` decorates its parameter at all.
fn param_attr_present(attr : ParamAttr) -> Bool {
  attr.location is Some(_) ||
  attr.builtin is Some(_) ||
  attr.interpolate is Some(_)
}

///|
/// WGSL attribute prefix for a parameter: `@location(n)
/// @builtin(name) @interpolate(content) ` — present parts only, in
/// that order, each followed by a space — or `""` when
/// undecorated. `interpolate` content is emitted verbatim.
fn param_attr_prefix(attr : ParamAttr?) -> String {
  match attr {
    None => ""
    Some(a) => {
      let b = StringBuilder()
      match a.location {
        Some(n) => b.write_string("@location(\{n}) ")
        None => ()
      }
      match a.builtin {
        Some(name) => b.write_string("@builtin(\{name}) ")
        None => ()
      }
      match a.interpolate {
        Some(content) => b.write_string("@interpolate(\{content}) ")
        None => ()
      }
      b.to_string()
    }
  }
}

///|
/// The `@builtin` name for compute parameter `idx`: an explicit
/// `ParamAttr.builtin` wins over the `gid`/`wgid`/`lid` name
/// convention (`compute_builtin_attr`).
fn compute_builtin_for_index(f : GpuFn, idx : Int32) -> String? {
  match param_attr_for(f.param_attrs, idx) {
    Some(attr) =>
      match attr.builtin {
        Some(name) => Some(name)
        None => compute_builtin_attr(f.params[idx].name)
      }
    None => compute_builtin_attr(f.params[idx].name)
  }
}

///|
fn GpuFn::to_wgsl_inner(
  self : GpuFn,
  include_storage : Bool,
  uniform_binding : Int32,
  sibling_rets : Map[String, WgslType],
) -> String {
  let ret_struct_name : String? = if self.ret_fields.length() > 0 {
    Some(wgsl_emit_name(self.name) + "_out")
  } else {
    None
  }
  let env : Env = {
    vars: {},
    externals: self.externals,
    aliases: {},
    ret_struct: ret_struct_name,
    ret_fields: self.ret_fields,
    storage_names: self.storage.map(s => s.0),
    sibling_rets,
  }
  for p in self.params {
    env.vars[p.name] = p.ty
    let ename = wgsl_emit_name(p.name)
    if ename != p.name {
      env.aliases[p.name] = ename
    }
  }
  for (name, elem) in self.storage {
    env.vars[name] = ArrayOf(elem)
    let ename = wgsl_emit_name(name)
    if ename != name {
      env.aliases[name] = ename
    }
  }
  let is_compute = match self.entry {
    Compute(_, _, _) => true
    _ => false
  }
  let is_stage_entry = match self.entry {
    Vertex | Fragment => true
    _ => false
  }
  let uname = wgsl_emit_name(self.name) + "_u_params"
  let builtin_params : Array[(Int32, Param)] = []
  let uniform_params : Array[Param] = []
  if is_compute {
    for i in 0..<self.params.length() {
      let p = self.params[i]
      match compute_builtin_for_index(self, i) {
        Some(_) => builtin_params.push((i, p))
        None => uniform_params.push(p)
      }
    }
    for p in uniform_params {
      env.aliases[p.name] = uname + "." + wgsl_emit_name(p.name)
    }
  }
  let param_strs = if is_compute {
    builtin_params
    .map(pair => {
      let (idx, p) = pair
      let attr = compute_builtin_for_index(self, idx).unwrap_or("")
      "@builtin(\{attr}) \{wgsl_emit_name(p.name)}: \{type_name(p.ty)}"
    })
    .join(", ")
  } else {
    let strs : Array[String] = []
    for i in 0..<self.params.length() {
      let p = self.params[i]
      strs.push(
        param_attr_prefix(param_attr_for(self.param_attrs, i)) +
        "\{wgsl_emit_name(p.name)}: \{type_name(p.ty)}",
      )
    }
    strs.join(", ")
  }
  let effective_ret = match self.ret {
    Some(ty) => Some(ty)
    None => first_return_type(env, self.body)
  }
  let ret_str = match ret_struct_name {
    Some(sn) => " -> \{sn}"
    None =>
      match effective_ret {
        Some(ty) =>
          match self.ret_attr {
            Some(a) if !is_compute => " -> @\{a} \{type_name(ty)}"
            _ =>
              // Designated vertex/fragment entry outputs must
              // carry a location (or builtin) decoration;
              // default to `@location(0)` when the author gave
              // no `@ret`. Standalone (non-entry) lowerings keep
              // the bare return type for golden compatibility.
              if is_stage_entry && self.as_entry {
                " -> @location(0) \{type_name(ty)}"
              } else {
                " -> \{type_name(ty)}"
              }
          }
        None => ""
      }
  }
  // Tail evaluation runs when the fn returns a scalar type
  // (`effective_ret`) or a `ret_fields` struct: the latter has
  // `ret = None`, so an implicit tail object literal would
  // otherwise miss the `return <fn>_out(...)` rewrite.
  let use_tail = match effective_ret {
    Some(_) => true
    None => self.ret_fields.length() > 0
  }
  let body = StringBuilder()
  match self.body {
    Block(stmts) => {
      let n = stmts.length()
      for i in 0..<n {
        if i == n - 1 && use_tail {
          lower_tail_stmt(env, stmts[i], 1, body)
        } else {
          lower_stmt(env, stmts[i], 1, body)
        }
      }
    }
    other =>
      if use_tail {
        lower_tail_stmt(env, other, 1, body)
      } else {
        lower_stmt(env, other, 1, body)
      }
  }
  let fn_text = "fn \{wgsl_emit_name(self.name)}(\{param_strs})\{ret_str} {\n\{body.to_string()}}\n"
  // Stage line only when entry decorations are present (compat
  // rule: see `EntryKind` docs). An all-`None` `ParamAttr`
  // decorates nothing and does not trigger the line.
  let mut has_entry_attrs = self.ret_attr is Some(_) ||
    self.as_entry ||
    self.ret_fields.length() > 0
  for i in 0..<self.params.length() {
    match param_attr_for(self.param_attrs, i) {
      Some(attr) => if param_attr_present(attr) { has_entry_attrs = true }
      None => ()
    }
  }
  let entry_line = match self.entry {
    Compute(x, y, z) => "@compute @workgroup_size(\{x}, \{y}, \{z})\n"
    Vertex => if has_entry_attrs { "@vertex\n" } else { "" }
    Fragment => if has_entry_attrs { "@fragment\n" } else { "" }
  }
  let params_decl = if is_compute && uniform_params.length() > 0 {
    let fields = uniform_params
      .map(p => "\{wgsl_emit_name(p.name)}: \{type_name(p.ty)}")
      .join(", ")
    "struct \{wgsl_emit_name(self.name)}_params { \{fields}, };\n@group(0) @binding(\{uniform_binding}) var<uniform> \{uname}: \{wgsl_emit_name(self.name)}_params;\n"
  } else {
    ""
  }
  let ret_decl = match ret_struct_name {
    Some(sn) => {
      let fields = self.ret_fields
        .map(f => {
          "  " +
          param_attr_prefix(Some(f.attr)) +
          wgsl_emit_name(f.name) +
          ": " +
          type_name(f.ty) +
          ",\n"
        })
        .join("")
      "struct \{sn} {\n\{fields}};\n"
    }
    None => ""
  }
  let enable_line = if include_storage && fn_uses_f16(self) {
    "enable f16;\n"
  } else {
    ""
  }
  if include_storage {
    let decl = storage_decl_block(storage_with_access(self.storage, self.body))
    let head = if decl.is_empty() { "" } else { decl + "\n\n" }
    enable_line + head + params_decl + ret_decl + entry_line + fn_text
  } else {
    params_decl + ret_decl + entry_line + fn_text
  }
}

///|
pub fn GpuFn::to_wgsl(self : GpuFn) -> String {
  self.to_wgsl_inner(true, self.storage.length(), Map([]))
}

///|
/// Emit a statement in tail position of a value-returning function:
/// a trailing expression becomes `return`, and an if whose branches
/// are single expressions becomes `if { return ..; } else { return ..; }`
/// (WGSL has no if-expression, so the branches must return).
fn lower_tail_stmt(
  env : Env,
  stmt : Stmt,
  indent : Int32,
  out : StringBuilder,
) -> Unit {
  let pad = indent_str(indent)
  match stmt {
    ExprStmt(e) =>
      out.write_string("\{pad}return \{lower_return_value(env, e)};\n")
    If(cond, then_block, else_block) => {
      out.write_string("\{pad}if (\{lower_cond(env, cond)}) ")
      lower_tail_block(env, then_block, indent, out)
      match else_block {
        Some(b) => {
          out.write_string("\{pad}else ")
          lower_tail_block(env, b, indent, out)
        }
        None => ()
      }
    }
    Switch(disc, cases) => {
      out.write_string("\{pad}switch (\{lower_expr(env, disc)}) {\n")
      let mut has_default = false
      for (case_expr, case_body) in cases {
        match case_expr {
          Some(e) =>
            out.write_string(
              "\{indent_str(indent + 1)}case \{lower_expr(env, e)}: {\n",
            )
          None => {
            has_default = true
            out.write_string("\{indent_str(indent + 1)}default: {\n")
          }
        }
        let saved = save_scope(env)
        match case_body {
          Block(stmts) => {
            let n = stmts.length()
            for i in 0..<n {
              if i == n - 1 {
                lower_tail_stmt(env, stmts[i], indent + 2, out)
              } else {
                lower_stmt(env, stmts[i], indent + 2, out)
              }
            }
          }
          other => lower_tail_stmt(env, other, indent + 2, out)
        }
        restore_scope(env, saved)
        out.write_string("\{indent_str(indent + 1)}}\n")
      }
      if !has_default {
        out.write_string("\{indent_str(indent + 1)}default: {}\n")
      }
      out.write_string("\{pad}}\n")
    }
    other => lower_stmt(env, other, indent, out)
  }
}

///|
fn lower_tail_block(
  env : Env,
  stmt : Stmt,
  indent : Int32,
  out : StringBuilder,
) -> Unit {
  let pad = indent_str(indent)
  let saved = save_scope(env)
  out.write_string("{\n")
  match stmt {
    Block(stmts) => {
      let n = stmts.length()
      for i in 0..<n {
        if i == n - 1 {
          lower_tail_stmt(env, stmts[i], indent + 1, out)
        } else {
          lower_stmt(env, stmts[i], indent + 1, out)
        }
      }
    }
    other => lower_tail_stmt(env, other, indent + 1, out)
  }
  restore_scope(env, saved)
  out.write_string("\{pad}}\n")
}

///|
/// Merged module-level storage list for `fns`: `(name, elem_ty,
/// access)` entries deduplicated by name in first-appearance order
/// (binding numbers follow that order). A buffer is `read_write`
/// when any fn writes it (see `storage_with_access`), otherwise
/// `read`; the same name declared with conflicting element types
/// aborts. Shared by `lower_module` and pipeline coverage checks.
fn merged_module_storage(
  fns : Array[GpuFn],
) -> Array[(String, WgslType, String)] {
  let all_writes : Map[String, Bool] = Map([])
  for f in fns {
    stmt_write_roots(f.body, all_writes)
  }
  let all_storage : Array[(String, WgslType, String)] = []
  for f in fns {
    for (name, elem) in f.storage {
      let access = match all_writes.get(name) {
        Some(true) => "read_write"
        _ => "read"
      }
      let mut seen_idx = -1
      for i in 0..<all_storage.length() {
        if all_storage[i].0 == name {
          seen_idx = i
        }
      }
      if seen_idx >= 0 {
        let (_, eelem, _) = all_storage[seen_idx]
        if eelem != elem {
          abort(
            "lower_module: storage '" +
            name +
            "' declared with conflicting element types",
          )
        }
      } else {
        all_storage.push((name, elem, access))
      }
    }
  }
  all_storage
}

///|
/// Lower several functions into one WGSL module (in given order).
/// Storage buffers shared by several functions are declared once,
/// at the top, in first-appearance order (binding numbers follow
/// that order); for a single function the output is identical to
/// `GpuFn::to_wgsl`.
pub fn lower_module(fns : Array[GpuFn]) -> String {
  let all_storage = merged_module_storage(fns)
  // Sibling return types for cross-`GpuFn` calls in `type_of`:
  // every fn's scalar `ret`, skipping `ret_fields` struct returns
  // (they have no single `WgslType` representation).
  let sibling_rets : Map[String, WgslType] = Map([])
  for f in fns {
    if f.ret_fields.length() == 0 {
      match f.ret {
        Some(ty) => sibling_rets[f.name] = ty
        None => ()
      }
    }
  }
  let decl = storage_decl_block(all_storage)
  let head = if decl.is_empty() { "" } else { decl + "\n\n" }
  let enable = if fns.any(f => fn_uses_f16(f)) { "enable f16;\n" } else { "" }
  let mut next_binding = all_storage.length()
  let parts : Array[String] = []
  for f in fns {
    let b = next_binding
    if compute_uniform_param_count(f) > 0 {
      next_binding += 1
    }
    parts.push(f.to_wgsl_inner(false, b, sibling_rets))
  }
  enable + head + parts.join("\n")
}

///|
/// Infix expansion for operator-form std functions and TypeGPU-only
/// helpers with no WGSL builtin: emission text only (typing stays
/// with `builtin_result_type` / the registry signatures).
fn operator_fn_text(env : Env, callee : String, args : Array[Expr]) -> String? {
  let bare = bare_builtin_callee(callee)
  let parts = args.map(a => lower_expr(env, a))
  let bin = (op : String) => {
    if parts.length() == 2 {
      let lt = type_of(env, args[0])
      let rt = type_of(env, args[1])
      let (ls, rs, _) = if (op == "*" || op == "+" || op == "-") &&
        (is_mat_ty(lt) || is_mat_ty(rt)) {
        (parts[0], parts[1], lt)
      } else {
        promote_pair(parts[0], lt, parts[1], rt)
      }
      Some("(" + ls + " " + op + " " + rs + ")")
    } else {
      None
    }
  }
  match bare {
    "add" => bin("+")
    "sub" => bin("-")
    "mul" => bin("*")
    "div" | "intdiv" => bin("/")
    "mod" => bin("%")
    "neg" =>
      if parts.length() == 1 {
        Some("-(" + parts[0] + ")")
      } else {
        None
      }
    "bitShiftLeft" =>
      if parts.length() == 2 {
        Some(
          "(" +
          parts[0] +
          " << " +
          fit_to(
            parts[1],
            type_of(env, args[1]),
            shift_rhs_ty(type_of(env, args[0])),
          ) +
          ")",
        )
      } else {
        None
      }
    "bitShiftRight" =>
      if parts.length() == 2 {
        Some(
          "(" +
          parts[0] +
          " >> " +
          fit_to(
            parts[1],
            type_of(env, args[1]),
            shift_rhs_ty(type_of(env, args[0])),
          ) +
          ")",
        )
      } else {
        None
      }
    "eq" => bin("==")
    "ne" => bin("!=")
    "lt" => bin("<")
    "le" => bin("<=")
    "gt" => bin(">")
    "ge" => bin(">=")
    // WGSL `&&`/`||` are scalar-bool only; bool-vector operands
    // take the component-wise `&`/`|` forms instead.
    "and" =>
      if parts.length() == 2 && is_bool_vec(type_of(env, args[0])) {
        Some("(" + parts[0] + " & " + parts[1] + ")")
      } else {
        bin("&&")
      }
    "or" =>
      if parts.length() == 2 && is_bool_vec(type_of(env, args[0])) {
        Some("(" + parts[0] + " | " + parts[1] + ")")
      } else {
        bin("||")
      }
    "not" =>
      if parts.length() == 1 {
        Some("!(" + parts[0] + ")")
      } else {
        None
      }
    "allEq" =>
      if parts.length() == 2 {
        if is_vec(type_of(env, args[0])) {
          Some("all((" + parts[0] + " == " + parts[1] + "))")
        } else {
          Some("(" + parts[0] + " == " + parts[1] + ")")
        }
      } else {
        None
      }
    "isCloseTo" =>
      if parts.length() >= 2 {
        let t0 = type_of(env, args[0])
        let t1 = type_of(env, args[1])
        let (l0_raw, r0_raw, dt0) = promote_pair(parts[0], t0, parts[1], t1)
        let (l0, r0, dt) = if int_ty_of(dt0) is Some(_) {
          let fdt = if is_vec(dt0) { vec_of_f(vec_len_of(dt0)) } else { F32 }
          (convert(l0_raw, dt0, fdt), convert(r0_raw, dt0, fdt), fdt)
        } else {
          (l0_raw, r0_raw, dt0)
        }
        let prec_raw = if parts.length() > 2 { parts[2] } else { "0.01" }
        let prec_ty = if parts.length() > 2 {
          type_of(env, args[2])
        } else {
          F32
        }
        let prec = if is_vec(dt) {
          fit_to(prec_raw, prec_ty, dt)
        } else {
          convert(prec_raw, prec_ty, dt)
        }
        if is_vec(dt) {
          Some("all((abs(" + l0 + " - " + r0 + ") <= " + prec + "))")
        } else {
          Some("(abs(" + l0 + " - " + r0 + ") <= " + prec + ")")
        }
      } else {
        None
      }
    "copy" =>
      if parts.length() == 1 {
        Some("(" + parts[0] + ")")
      } else {
        None
      }
    "identity2" => Some("mat2x2f(1.0, 0.0, 0.0, 1.0)")
    "identity3" => Some("mat3x3f(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)")
    "identity4" =>
      Some(
        "mat4x4f(1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0)",
      )
    "translation4" =>
      if parts.length() == 1 {
        Some(translation4_text(env, args[0]))
      } else {
        None
      }
    "scaling4" =>
      if parts.length() == 1 {
        Some(scaling4_text(env, args[0]))
      } else {
        None
      }
    "rotationX4" =>
      if parts.length() == 1 {
        Some(rotation4_text(0, parts[0]))
      } else {
        None
      }
    "rotationY4" =>
      if parts.length() == 1 {
        Some(rotation4_text(1, parts[0]))
      } else {
        None
      }
    "rotationZ4" =>
      if parts.length() == 1 {
        Some(rotation4_text(2, parts[0]))
      } else {
        None
      }
    // `translate4(m, v)` is `translation4(v) * m` (likewise
    // scale/rotate): the transform premultiplies `m`, matching
    // `builtins.mbt`'s documented column-major convention.
    "translate4" =>
      if parts.length() == 2 {
        Some("(" + translation4_text(env, args[1]) + " * " + parts[0] + ")")
      } else {
        None
      }
    "scale4" =>
      if parts.length() == 2 {
        Some("(" + scaling4_text(env, args[1]) + " * " + parts[0] + ")")
      } else {
        None
      }
    "rotateX4" =>
      if parts.length() == 2 {
        Some("(" + rotation4_text(0, parts[1]) + " * " + parts[0] + ")")
      } else {
        None
      }
    "rotateY4" =>
      if parts.length() == 2 {
        Some("(" + rotation4_text(1, parts[1]) + " * " + parts[0] + ")")
      } else {
        None
      }
    "rotateZ4" =>
      if parts.length() == 2 {
        Some("(" + rotation4_text(2, parts[1]) + " * " + parts[0] + ")")
      } else {
        None
      }
    _ => None
  }
}

///|
fn translation4_text(env : Env, vexpr : Expr) -> String {
  let vx = lower_expr(env, Expr::Member(vexpr, "x"))
  let vy = lower_expr(env, Expr::Member(vexpr, "y"))
  let vz = lower_expr(env, Expr::Member(vexpr, "z"))
  "mat4x4f(1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, " +
  vx +
  ", " +
  vy +
  ", " +
  vz +
  ", 1.0)"
}

///|
fn scaling4_text(env : Env, vexpr : Expr) -> String {
  let vx = lower_expr(env, Expr::Member(vexpr, "x"))
  let vy = lower_expr(env, Expr::Member(vexpr, "y"))
  let vz = lower_expr(env, Expr::Member(vexpr, "z"))
  "mat4x4f(" +
  vx +
  ", 0.0, 0.0, 0.0, 0.0, " +
  vy +
  ", 0.0, 0.0, 0.0, 0.0, " +
  vz +
  ", 0.0, 0.0, 0.0, 0.0, 1.0)"
}

///|
fn rotation4_text(axis : Int32, atext : String) -> String {
  let c = "cos(" + atext + ")"
  let s = "sin(" + atext + ")"
  match axis {
    0 =>
      "mat4x4f(1.0, 0.0, 0.0, 0.0, 0.0, " +
      c +
      ", " +
      s +
      ", 0.0, 0.0, -" +
      s +
      ", " +
      c +
      ", 0.0, 0.0, 0.0, 0.0, 1.0)"
    1 =>
      "mat4x4f(" +
      c +
      ", 0.0, -" +
      s +
      ", 0.0, 0.0, 1.0, 0.0, 0.0, " +
      s +
      ", 0.0, " +
      c +
      ", 0.0, 0.0, 0.0, 0.0, 1.0)"
    _ =>
      "mat4x4f(" +
      c +
      ", " +
      s +
      ", 0.0, 0.0, -" +
      s +
      ", " +
      c +
      ", 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0)"
  }
}
