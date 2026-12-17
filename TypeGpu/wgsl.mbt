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
    AtomicVec2u => "atomic<vec2u>"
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
    Struct(name, _) => wgsl_emit_name(name)
    Ptr(space, inner) => {
      let mut comma = -1
      for i = 0; i < space.length(); i = i + 1 {
        if space.code_unit_at(i) == 0x2C {
          comma = i
          break
        }
      }
      if comma >= 0 {
        let addr = space.clamped_view(start=0, end=comma).trim()
        let acc = space.clamped_view(start=comma + 1).trim()
        "ptr<\{addr}, \{type_name(inner)}, \{acc}>"
      } else {
        "ptr<\{space}, \{type_name(inner)}>"
      }
    }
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
  let mut i = text.length() - 1
  while i >= 0 && text.code_unit_at(i) == 0x5F {
    i -= 1
  }
  if i <= 0 {
    return false
  }
  let c = text.code_unit_at(i)
  c == 0x75 || c == 0x55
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
  /// Struct definitions in the current module (name -> ordered fields).
  struct_defs : Map[String, Array[(String, WgslType)]]
  /// Function's declared `ret` type (for `ObjectLit` return lowering to `Struct`).
  ret_ty : WgslType?
  var_undo_names : Array[String]
  var_undo_prev : Array[WgslType?]
  alias_undo_names : Array[String]
  alias_undo_prev : Array[String?]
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
fn scope_mark(env : Env) -> (Int32, Int32) {
  (env.var_undo_names.length(), env.alias_undo_names.length())
}

///|
fn bind_var(env : Env, name : String, ty : WgslType) -> Unit {
  env.var_undo_names.push(name)
  env.var_undo_prev.push(env.vars.get(name))
  env.vars[name] = ty
}

///|
fn set_alias(env : Env, name : String, alias_opt : String?) -> Unit {
  env.alias_undo_names.push(name)
  env.alias_undo_prev.push(env.aliases.get(name))
  match alias_opt {
    Some(a) => env.aliases[name] = a
    None => env.aliases.remove(name)
  }
}

///|
fn restore_scope(env : Env, mark : (Int32, Int32)) -> Unit {
  while env.var_undo_names.length() > mark.0 {
    match (env.var_undo_names.pop(), env.var_undo_prev.pop()) {
      (Some(name), Some(prev)) =>
        match prev {
          Some(v) => env.vars[name] = v
          None => env.vars.remove(name)
        }
      _ => break
    }
  }
  while env.alias_undo_names.length() > mark.1 {
    match (env.alias_undo_names.pop(), env.alias_undo_prev.pop()) {
      (Some(name), Some(prev)) =>
        match prev {
          Some(v) => env.aliases[name] = v
          None => env.aliases.remove(name)
        }
      _ => break
    }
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
  let mut prefix_dots = 0
  for i = 0; i < prefix.length(); i = i + 1 {
    if prefix.code_unit_at(i) == 0x2E {
      prefix_dots += 1
    }
  }
  let target_dot = prefix_dots + 1
  let mut seen = 0
  for i = 0; i < path.length(); i = i + 1 {
    if path.code_unit_at(i) == 0x2E {
      seen += 1
      if seen == target_dot {
        return path.clamped_view(start=i).to_owned()
      }
    }
  }
  ""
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
  if env.externals.is_empty() {
    return None
  }
  if !proper_only {
    match env.externals.get(path) {
      Some(ext) => {
        let is_fnref = match ext {
          FnRef(_) => true
          _ => false
        }
        if !(comptime_only && is_fnref) {
          return Some((path, ext))
        }
      }
      None => ()
    }
  }
  let mut i = path.length() - 1
  while i >= 0 {
    if path.code_unit_at(i) == 0x2E {
      let prefix = path.clamped_view(start=0, end=i).to_owned()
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
  let len = callee.length()
  let mut dot = -1
  for i = 0; i < len; i = i + 1 {
    if callee.code_unit_at(i) == 0x2E {
      if dot >= 0 {
        return callee
      }
      dot = i
    }
  }
  if (dot == 3 && callee.has_prefix("std.")) ||
    (dot == 1 && callee.has_prefix("d.")) {
    callee.clamped_view(start=dot + 1).to_owned()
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
    "mat2f" | "mat2x2f" => Some("mat2x2f")
    "mat3f" | "mat3x3f" => Some("mat3x3f")
    "mat4f" | "mat4x4f" => Some("mat4x4f")
    _ => None
  }
}

///|
/// Receiver expression for a method-style callee (`"x.abs"` ->
/// `Var("x")`, `"a.b.clamp"` -> `Member(Var("a"), "b")`), or `None`
/// when the callee is not a plain var/member chain rooted at a
/// non-`std`/`d` name.
fn receiver_expr_of(callee : String) -> Expr? {
  let len = callee.length()
  if len == 0 {
    return None
  }
  let mut first_dot = -1
  let mut last_dot = -1
  let mut prev_dot = -1
  for i = 0; i < len; i = i + 1 {
    if callee.code_unit_at(i) == 0x2E {
      if i == 0 || i == len - 1 || i == prev_dot + 1 {
        return None
      }
      if first_dot < 0 {
        first_dot = i
      }
      last_dot = i
      prev_dot = i
    }
  }
  if first_dot < 0 {
    return None
  }
  if (first_dot == 3 && callee.has_prefix("std.")) ||
    (first_dot == 1 && callee.has_prefix("d.")) {
    return None
  }
  let mut e = Var(callee.clamped_view(start=0, end=first_dot).to_owned())
  if first_dot < last_dot {
    let mut seg_start = first_dot + 1
    for i = first_dot + 1; i <= last_dot; i = i + 1 {
      if callee.code_unit_at(i) == 0x2E {
        e = Member(e, callee.clamped_view(start=seg_start, end=i).to_owned())
        seg_start = i + 1
      }
    }
  }
  Some(e)
}

///|
fn strip_callee_prefix(callee : String) -> String {
  let start = if callee.has_prefix("std.") {
    4
  } else if callee.has_prefix("d.") {
    2
  } else {
    return callee
  }
  let len = callee.length()
  for i = start; i < len; i = i + 1 {
    if callee.code_unit_at(i) == 0x2E {
      return callee.clamped_view(start~, end=i).to_owned()
    }
  }
  callee.clamped_view(start~).to_owned()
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
  if !bare.has_prefix("bitcast_") {
    return None
  }
  let rest = bare.clamped_view(start=8)
  if rest.contains("_") {
    return None
  }
  match rest {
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
fn atomic_ret_type_from_first(
  callee : String,
  first_ty : WgslType?,
) -> WgslType? {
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
    | "atomicCompareExchangeWeak"
    | "atomicStoreMax"
    | "atomicStoreMin" => true
    _ => false
  }
  if !is_atomic {
    return None
  }
  if bare == "atomicStore" ||
    bare == "atomicStoreMax" ||
    bare == "atomicStoreMin" {
    return Some(F32)
  }
  match first_ty {
    Some(AtomicU32) | Some(U32) => Some(U32)
    Some(AtomicI32) | Some(I32) => Some(I32)
    _ =>
      match builtin_sig(bare) {
        Some(sig) => Some(sig.ret)
        None => Some(U32)
      }
  }
}

///|
/// Element type produced by an `atomic*` call: the pointee type of
/// the first argument (`AtomicU32`/`AtomicI32`, or a bare `U32`/
/// `I32` pointer placeholder). `atomicStore` returns the `F32`
/// void placeholder. `None` when `callee` is not an atomic builtin.
fn atomic_ret_type(env : Env, callee : String, args : Array[Expr]) -> WgslType? {
  let first_ty = if args.length() > 0 {
    Some(type_of(env, args[0]))
  } else {
    None
  }
  atomic_ret_type_from_first(callee, first_ty)
}

///|
fn texture_ret_type_from_first(
  callee : String,
  first_ty : WgslType,
) -> WgslType? {
  let bare = bare_builtin_callee(callee)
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
  let first_ty = match args {
    [first, ..] => type_of(env, first)
    [] => F32
  }
  texture_ret_type_from_first(callee, first_ty)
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
fn builtin_result_type_from_arg_tys(
  callee : String,
  arg_tys : Array[WgslType],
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
      } else if arg_tys.is_empty() {
        Some(sig.ret)
      } else {
        match bare {
          "add" =>
            if arg_tys.length() > 1 {
              Some(binop_result_type(BinOp::Add, arg_tys[0], arg_tys[1]))
            } else {
              Some(arg_tys[0])
            }
          "sub" =>
            if arg_tys.length() > 1 {
              Some(binop_result_type(BinOp::Sub, arg_tys[0], arg_tys[1]))
            } else {
              Some(arg_tys[0])
            }
          "mul" =>
            if arg_tys.length() > 1 {
              Some(binop_result_type(BinOp::Mul, arg_tys[0], arg_tys[1]))
            } else {
              Some(arg_tys[0])
            }
          "div" =>
            if arg_tys.length() > 1 {
              Some(binop_result_type(BinOp::Div, arg_tys[0], arg_tys[1]))
            } else {
              Some(arg_tys[0])
            }
          "step" =>
            if arg_tys.length() > 1 {
              Some(arg_tys[1])
            } else {
              Some(sig.ret)
            }
          "select" => Some(arg_tys[0])
          "eq" | "ne" | "lt" | "le" | "gt" | "ge" =>
            match bool_vec_of(arg_tys[0]) {
              Some(b) => Some(b)
              None => Some(Bool)
            }
          "length" | "distance" | "dot" => Some(component_ty(arg_tys[0]))
          "countLeadingZeros"
          | "countTrailingZeros"
          | "countOneBits"
          | "firstLeadingBit"
          | "firstTrailingBit"
          | "reverseBits"
          | "extractBits"
          | "insertBits" => Some(arg_tys[0])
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
          | "not" => Some(arg_tys[0])
          _ => Some(sig.ret)
        }
      }
  }
}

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
  let arg_tys : Array[WgslType] = Array(capacity=args.length())
  for a in args {
    arg_tys.push(type_of(env, a))
  }
  builtin_result_type_from_arg_tys(callee, arg_tys)
}

///|
fn ty_uses_f16(ty : WgslType) -> Bool {
  match ty {
    F16 | Vec2h | Vec3h | Vec4h => true
    ArrayOf(elem) => ty_uses_f16(elem)
    Struct(_, fields) => fields.any(f => ty_uses_f16(f.1))
    Ptr(_, inner) => ty_uses_f16(inner)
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
    While(c, b) => expr_uses_f16(c) || stmt_uses_f16(b)
    _ => false
  }
}

///|
fn binding_uses_f16(kind : BindingKind) -> Bool {
  match kind {
    Uniform(ty)
    | StorageRead(ty)
    | StorageReadWrite(ty)
    | StorageStruct(ty)
    | Texture(ty) => ty_uses_f16(ty)
    Sampler | ComparisonSampler | StorageTexture(_, _) => false
  }
}

///|
fn var_uses_f16(sv : ShaderVar) -> Bool {
  match sv {
    Const(_, ty, init) => ty_uses_f16(ty) || expr_uses_f16(init)
    Private(_, ty, init_opt) =>
      ty_uses_f16(ty) ||
      (match init_opt {
        Some(e) => expr_uses_f16(e)
        None => false
      })
    Workgroup(_, ty) => ty_uses_f16(ty)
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
  f.bindings.any(b => binding_uses_f16(b.kind)) ||
  f.module_vars.any(v => var_uses_f16(v)) ||
  stmt_uses_f16(f.body)
}

///|
fn is_hex_literal(text : String) -> Bool {
  let len = text.length()
  let start = if len > 0 &&
    (text.code_unit_at(0) == 0x2D || text.code_unit_at(0) == 0x2B) {
    1
  } else {
    0
  }
  len > start + 1 &&
  text.code_unit_at(start) == 0x30 &&
  (text.code_unit_at(start + 1) == 0x78 || text.code_unit_at(start + 1) == 0x58)
}

///|
fn emit_member_prop(ot : WgslType, prop : String) -> String {
  let unwrapped = match ot {
    Ptr(_, inner) => inner
    _ => ot
  }
  match unwrapped {
    Struct(_, _) => wgsl_emit_name(prop)
    _ => prop
  }
}

///|
fn resolve_member_type(ot : WgslType, prop : String) -> WgslType {
  let unwrapped = match ot {
    Ptr(_, inner) => inner
    _ => ot
  }
  match unwrapped {
    Struct(_, fields) => {
      for pair in fields {
        if pair.0 == prop {
          return pair.1
        }
      }
      F32
    }
    _ => if is_vec(unwrapped) { swizzle_type(unwrapped, prop) } else { F32 }
  }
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
    Index(obj, idx) => {
      let ot0 = type_of(env, obj)
      let ot = match ot0 {
        Ptr(_, inner) => inner
        _ => ot0
      }
      match (idx, ot) {
        (Str(prop), Struct(_, _)) => resolve_member_type(ot, prop)
        _ =>
          match ot {
            ArrayOf(elem) => elem
            Mat2x2f => Vec2f
            Mat3x3f => Vec3f
            Mat4f => Vec4f
            _ => if is_vec(ot) { component_ty(ot) } else { F32 }
          }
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
              } else {
                resolve_member_type(ot, prop)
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
        "d.mat2x2f"
        | "mat2x2f"
        | "std.mat2x2f"
        | "d.mat2f"
        | "mat2f"
        | "std.mat2f" => Mat2x2f
        "d.mat3x3f"
        | "mat3x3f"
        | "std.mat3x3f"
        | "d.mat3f"
        | "mat3f"
        | "std.mat3f" => Mat3x3f
        "d.mat4f"
        | "mat4f"
        | "std.mat4f"
        | "d.mat4x4f"
        | "mat4x4f"
        | "std.mat4x4f" => Mat4f
        "d.u32" | "u32" => U32
        "d.i32" | "i32" => I32
        "d.f32" | "f32" => F32
        "d.f16" | "f16" => F16
        name =>
          match env.struct_defs.get(name) {
            Some(fields) => Struct(name, fields)
            None =>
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
fn call_result_type(
  env : Env,
  callee : String,
  arg_tys : Array[WgslType],
) -> WgslType {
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
    "d.mat2x2f"
    | "mat2x2f"
    | "std.mat2x2f"
    | "d.mat2f"
    | "mat2f"
    | "std.mat2f" => Mat2x2f
    "d.mat3x3f"
    | "mat3x3f"
    | "std.mat3x3f"
    | "d.mat3f"
    | "mat3f"
    | "std.mat3f" => Mat3x3f
    "d.mat4f"
    | "mat4f"
    | "std.mat4f"
    | "d.mat4x4f"
    | "mat4x4f"
    | "std.mat4x4f" => Mat4f
    "d.u32" | "u32" => U32
    "d.i32" | "i32" => I32
    "d.f32" | "f32" => F32
    "d.f16" | "f16" => F16
    name =>
      match env.struct_defs.get(name) {
        Some(fields) => Struct(name, fields)
        None =>
          match bitcast_target_type(name) {
            Some(t) => t
            None => {
              let first_ty : WgslType? = if arg_tys.length() > 0 {
                Some(arg_tys[0])
              } else {
                None
              }
              match atomic_ret_type_from_first(name, first_ty) {
                Some(t) => t
                None =>
                  match
                    texture_ret_type_from_first(name, first_ty.unwrap_or(F32)) {
                    Some(t) => t
                    None =>
                      match method_ret_type(env, name) {
                        Some(t) => t
                        None =>
                          match
                            builtin_result_type_from_arg_tys(name, arg_tys) {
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
      }
  }
}

///|
fn lower_expr_typed(env : Env, expr : Expr) -> (String, WgslType) {
  match expr {
    Num(text) => {
      let ty : WgslType = if has_u_suffix(text) {
        U32
      } else if is_hex_literal(text) {
        I32
      } else if text.contains(".") || text.contains("e") || text.contains("E") {
        F32
      } else {
        I32
      }
      (num_literal(text, ty == F32), ty)
    }
    Bool(b) => (if b { "true" } else { "false" }, Bool)
    Null => ("0.0", F32)
    Str(s) => ("\"\{s}\"", F32)
    Var(name) => {
      let text = match env.aliases.get(name) {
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
            Some(FnRef(n)) => n
            None => name
          }
      }
      (text, env.lookup(name))
    }
    Bin(op, l, r) => {
      let (ls0, lt) = lower_expr_typed(env, l)
      let (rs0, rt) = lower_expr_typed(env, r)
      let result_ty = binop_result_type(op, lt, rt)
      let (ls, rs) = if op == Mul && (is_mat_ty(lt) || is_mat_ty(rt)) {
        (ls0, rs0)
      } else if op == BitAnd ||
        op == BitOr ||
        op == BitXor ||
        op == Shl ||
        op == Shr {
        let (p_ls, p_rs, _) = promote_bitwise_pair(
          ls0,
          lt,
          rs0,
          rt,
          op == Shl || op == Shr,
        )
        (p_ls, p_rs)
      } else {
        let (p_ls, p_rs, _) = promote_pair(ls0, lt, rs0, rt)
        (p_ls, p_rs)
      }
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
      ("(\{ls} \{op_text} \{rs})", result_ty)
    }
    Log(op, l, r) => {
      let (ls, lt) = lower_expr_typed(env, l)
      if op == Coalesce {
        // Numbers are never null in the typed WGSL world; coalesce
        // degrades to the left operand (documented simplification).
        (ls, lt)
      } else {
        let op_text = match op {
          And => "&&"
          Or => "||"
          Coalesce => "??"
        }
        let rs = lower_expr_typed(env, r).0
        ("(\{ls} \{op_text} \{rs})", lt)
      }
    }
    Un(op, e) => {
      let (inner, ot) = lower_expr_typed(env, e)
      match op {
        // WGSL has no unary-plus operator; `+e` lowers to just `e`.
        Plus => ("(\{inner})", ot)
        Neg => ("-(\{inner})", ot)
        Not => {
          let ty = if is_bool_vec(ot) { ot } else { Bool }
          ("!(\{inner})", ty)
        }
        BitNot =>
          if ot == F32 || ot == F16 {
            // WGSL `~` is integer-only; float operands convert
            // numerically to i32, negate bits, and convert back
            // (mirrors the TS semantics of `~` on numbers).
            ("\{type_name(ot)}(~(i32(\{inner})))", ot)
          } else if is_float_ty(ot) && is_vec(ot) {
            let iv = type_name(vec_of_i(vec_len_of(ot)))
            ("\{type_name(ot)}(~(\{iv}(\{inner})))", ot)
          } else {
            ("~(\{inner})", ot)
          }
      }
    }
    Ternary(c, a, b) => {
      let cond = lower_cond(env, c)
      let (sa, at) = lower_expr_typed(env, a)
      let (sb, bt) = lower_expr_typed(env, b)
      let (pa, pb, _) = promote_pair(sa, at, sb, bt)
      let ty = if at == bt { at } else { arith_result_type(at, bt) }
      ("select(\{pb}, \{pa}, \{cond})", ty)
    }
    Index(obj, idx) => {
      let (obj_s, ot0) = lower_expr_typed(env, obj)
      let ot = match ot0 {
        Ptr(_, inner) => inner
        _ => ot0
      }
      let ty = match (idx, ot) {
        (Str(prop), Struct(_, _)) => resolve_member_type(ot, prop)
        _ =>
          match ot {
            ArrayOf(elem) => elem
            Mat2x2f => Vec2f
            Mat3x3f => Vec3f
            Mat4f => Vec4f
            _ => if is_vec(ot) { component_ty(ot) } else { F32 }
          }
      }
      let s = match idx {
        Str(prop) => "\{obj_s}.\{emit_member_prop(ot, prop)}"
        _ => "\{obj_s}[\{lower_expr_typed(env, idx).0}]"
      }
      (s, ty)
    }
    Member(obj, prop) => {
      let (special_field, special_ty) : (String?, WgslType?) = match obj {
        Call(callee0, cargs) =>
          match bare_builtin_callee(callee0) {
            "frexp" => {
              let field = match prop {
                "exp" | "exponent" => "exp"
                _ => "fract"
              }
              let ty = match cargs {
                [first, ..] => {
                  let ft = type_of(env, first)
                  if prop == "exp" || prop == "exponent" {
                    if is_vec(ft) {
                      vec_of_i(vec_len_of(ft))
                    } else {
                      I32
                    }
                  } else {
                    ft
                  }
                }
                [] => F32
              }
              (Some(field), Some(ty))
            }
            "modf" => {
              let field = match cargs {
                [_single] =>
                  if prop == "mantissa" || prop == "fract" {
                    Some("fract")
                  } else if prop == "whole" || prop == "int" || prop == "trunc" {
                    Some("whole")
                  } else {
                    None
                  }
                _ => None
              }
              let ty = match cargs {
                [first, ..] => type_of(env, first)
                [] => F32
              }
              (field, Some(ty))
            }
            _ => (None, None)
          }
        _ => (None, None)
      }
      let full = match dotted_path_of(obj) {
        Some(base) => Some(base + "." + prop)
        None => None
      }
      let projected_ty : WgslType? = match full {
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
      if prop == "$" {
        let (obj_s, ot) = lower_expr_typed(env, obj)
        let ty = match projected_ty {
          Some(t) => t
          None =>
            match special_ty {
              Some(st) => st
              None => ot
            }
        }
        return (obj_s, ty)
      }
      match special_field {
        Some(field) => {
          let obj_s = lower_expr_typed(env, obj).0
          let ty = match projected_ty {
            Some(pt) => pt
            None =>
              match special_ty {
                Some(st) => st
                None => F32
              }
          }
          ("\{obj_s}.\{field}", ty)
        }
        None =>
          match full {
            Some(p) => {
              let proper_source : String? = match
                prefix_external(env, p, true, true) {
                Some((prefix, ext)) =>
                  Some(external_literal(ext) + dotted_suffix(p, prefix))
                None => None
              }
              match proper_source {
                Some(text) => {
                  let ty = match projected_ty {
                    Some(pt) => pt
                    None =>
                      match special_ty {
                        Some(st) => st
                        None => {
                          let ot = type_of(env, obj)
                          resolve_member_type(ot, prop)
                        }
                      }
                  }
                  (text, ty)
                }
                None =>
                  match prefix_external(env, p, false, false) {
                    Some((prefix, ext)) => {
                      let suffix = dotted_suffix(p, prefix)
                      let text = match ext {
                        FnRef(name) => name + suffix
                        _ => external_literal(ext) + suffix
                      }
                      let ty = match projected_ty {
                        Some(pt) => pt
                        None =>
                          match special_ty {
                            Some(st) => st
                            None => {
                              let ot = type_of(env, obj)
                              resolve_member_type(ot, prop)
                            }
                          }
                      }
                      (text, ty)
                    }
                    None => {
                      let (obj_s, ot) = lower_expr_typed(env, obj)
                      let ty = match projected_ty {
                        Some(pt) => pt
                        None =>
                          match special_ty {
                            Some(st) => st
                            None => resolve_member_type(ot, prop)
                          }
                      }
                      ("\{obj_s}.\{emit_member_prop(ot, prop)}", ty)
                    }
                  }
              }
            }
            None => {
              let (obj_s, ot) = lower_expr_typed(env, obj)
              let ty = match projected_ty {
                Some(pt) => pt
                None =>
                  match special_ty {
                    Some(st) => st
                    None => resolve_member_type(ot, prop)
                  }
              }
              ("\{obj_s}.\{emit_member_prop(ot, prop)}", ty)
            }
          }
      }
    }
    Call(callee, args) => {
      let arg_typed : Array[(String, WgslType)] = Array(capacity=args.length())
      let arg_tys : Array[WgslType] = Array(capacity=args.length())
      for a in args {
        let pair = lower_expr_typed(env, a)
        arg_typed.push(pair)
        arg_tys.push(pair.1)
      }
      let ty = call_result_type(env, callee, arg_tys)
      let first_ty : WgslType? = if arg_tys.length() > 0 {
        Some(arg_tys[0])
      } else {
        None
      }
      let atomic_text : String? = match
        atomic_ret_type_from_first(callee, first_ty) {
        Some(_) =>
          if arg_typed.length() > 0 {
            let bare = strip_callee_prefix(callee)
            let first = arg_typed[0].0
            let rest = if arg_typed.length() == 1 {
              ""
            } else {
              let b = StringBuilder()
              for i in 1..<arg_typed.length() {
                b.write_string(", ")
                b.write_string(arg_typed[i].0)
              }
              b.to_string()
            }
            Some("\{bare}(&(\{first})\{rest})")
          } else {
            None
          }
        None => None
      }
      let text = match atomic_text {
        Some(t) => t
        None =>
          match operator_fn_text_from_parts(env, callee, args, arg_typed) {
            Some(t) => t
            None => {
              let arg_strs = if arg_typed.length() == 0 {
                ""
              } else if arg_typed.length() == 1 {
                arg_typed[0].0
              } else {
                let b = StringBuilder()
                for i in 0..<arg_typed.length() {
                  if i > 0 {
                    b.write_string(", ")
                  }
                  b.write_string(arg_typed[i].0)
                }
                b.to_string()
              }
              if bare_builtin_callee(callee) == "arrayLength" &&
                args.length() == 1 &&
                arg_typed.length() == 1 {
                let use_amp = match root_of(args[0]) {
                  Some(vname) => env.storage_names.any(n => n == vname)
                  None => false
                }
                if use_amp {
                  "arrayLength(&\{arg_typed[0].0})"
                } else {
                  "arrayLength(\{arg_typed[0].0})"
                }
              } else if env.struct_defs.contains(callee) {
                "\{wgsl_emit_name(callee)}(\{arg_strs})"
              } else {
                match bitcast_target_type(callee) {
                  Some(target) => "bitcast<\{type_name(target)}>(\{arg_strs})"
                  None =>
                    match normalized_call_name(callee) {
                      Some(nname) => "\{nname}(\{arg_strs})"
                      None =>
                        match env.externals.get(callee) {
                          Some(FnRef(wgsl_name)) => "\{wgsl_name}(\{arg_strs})"
                          Some(ext) => external_literal(ext)
                          None => {
                            let method_text : String? = match
                              wgsl_method_name(callee) {
                              Some(mname) =>
                                match receiver_expr_of(callee) {
                                  Some(recv) => {
                                    let recv_text = lower_expr_typed(env, recv).0
                                    if arg_strs.is_empty() {
                                      Some("\{mname}(\{recv_text})")
                                    } else {
                                      Some(
                                        "\{mname}(\{recv_text}, \{arg_strs})",
                                      )
                                    }
                                  }
                                  None => None
                                }
                              None => None
                            }
                            match method_text {
                              Some(t) => t
                              None => {
                                let bare = if callee.has_prefix("std.") ||
                                  callee.has_prefix("d.") {
                                  strip_callee_prefix(callee)
                                } else if callee.contains(".") {
                                  callee.replace_all(old=".", new="_")
                                } else {
                                  callee
                                }
                                let bare2 = match bare {
                                  "inverseSqrt" => "inversesqrt"
                                  "faceForward" => "faceforward"
                                  "mat2f" => "mat2x2f"
                                  "mat3f" => "mat3x3f"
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
      }
      (text, ty)
    }
    ArrayLit(elems) =>
      if elems.is_empty() {
        ("array<f32, 0>()", ArrayOf(F32))
      } else {
        let typed : Array[(String, WgslType)] = Array(capacity=elems.length())
        for e in elems {
          typed.push(lower_expr_typed(env, e))
        }
        let elem_ty = typed[0].1
        let b = StringBuilder()
        for i in 0..<typed.length() {
          if i > 0 {
            b.write_string(", ")
          }
          b.write_string(convert(typed[i].0, typed[i].1, elem_ty))
        }
        (
          "array<\{type_name(elem_ty)}, \{elems.length()}>(\{b.to_string()})",
          ArrayOf(elem_ty),
        )
      }
    ObjectLit(fields) => {
      if env.ret_struct is Some(sn) &&
        env.ret_fields.length() > 0 &&
        fields.length() == env.ret_fields.length() {
        let vals : Array[String] = []
        let st_fields : Array[(String, WgslType)] = []
        let mut all_found = true
        for rf in env.ret_fields {
          let mut found : String? = None
          for (fname, fexpr) in fields {
            if fname == rf.name {
              found = Some(lower_expr(env, fexpr))
            }
          }
          match found {
            Some(t) => {
              vals.push(t)
              st_fields.push((rf.name, rf.ty))
            }
            None => {
              all_found = false
              break
            }
          }
        }
        if all_found {
          return ("\{sn}(\{vals.join(", ")})", Struct(sn, st_fields))
        }
      }
      match fields {
        [(_, e)] => lower_expr_typed(env, e)
        [_, _, _, _, ..] => {
          let b = StringBuilder()
          for i in 0..<fields.length() {
            if i > 0 {
              b.write_string(", ")
            }
            b.write_string(lower_expr_typed(env, fields[i].1).0)
          }
          ("vec4f(\{b.to_string()})", Vec4f)
        }
        [_, _, _] => {
          let b = StringBuilder()
          for i in 0..<fields.length() {
            if i > 0 {
              b.write_string(", ")
            }
            b.write_string(lower_expr_typed(env, fields[i].1).0)
          }
          ("vec3f(\{b.to_string()})", Vec3f)
        }
        [_, _] => {
          let b = StringBuilder()
          for i in 0..<fields.length() {
            if i > 0 {
              b.write_string(", ")
            }
            b.write_string(lower_expr_typed(env, fields[i].1).0)
          }
          ("vec2f(\{b.to_string()})", Vec2f)
        }
        _ => ("vec2f()", Vec4f)
      }
    }
  }
}

///|
fn lower_expr(env : Env, expr : Expr) -> String {
  lower_expr_typed(env, expr).0
}

///|
fn indent_str(n : Int32) -> String {
  match n {
    0 => ""
    1 => "  "
    2 => "    "
    3 => "      "
    4 => "        "
    5 => "          "
    6 => "            "
    7 => "              "
    8 => "                "
    _ => {
      let b = StringBuilder()
      for _ in 0..<n {
        b.write_string("  ")
      }
      b.to_string()
    }
  }
}

///|

///|
fn lower_cond(env : Env, cond : Expr) -> String {
  let (cs, ct) = lower_expr_typed(env, cond)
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
  let saved = scope_mark(env)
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
        let eprop = if is_wgsl_reserved(prop) {
          emit_member_prop(type_of(env, obj), prop)
        } else {
          prop
        }
        "\{lower_target(env, obj)}.\{eprop}"
      }
    Index(obj, idx) =>
      match idx {
        Str(prop) => {
          let eprop = if is_wgsl_reserved(prop) {
            emit_member_prop(type_of(env, obj), prop)
          } else {
            prop
          }
          "\{lower_target(env, obj)}.\{eprop}"
        }
        _ => "\{lower_target(env, obj)}[\{lower_expr(env, idx)}]"
      }
    other => lower_expr(env, other)
  }
}

///|
fn lower_struct_object_lit(
  env : Env,
  sname : String,
  sfields : Array[(String, WgslType)],
  fields : Array[(String, Expr)],
) -> String {
  let vals : Array[String] = Array(capacity=sfields.length())
  for sf in sfields {
    let (sfname, sfty) = sf
    let mut found : (String, WgslType)? = None
    for (fname, fexpr) in fields {
      if fname == sfname {
        match (sfty, fexpr) {
          (Struct(sub_name, sub_fields), ObjectLit(sub_lit)) =>
            found = Some(
              (
                lower_struct_object_lit(env, sub_name, sub_fields, sub_lit),
                sfty,
              ),
            )
          _ => found = Some(lower_expr_typed(env, fexpr))
        }
      }
    }
    match found {
      Some((ftext, fty)) => vals.push(convert(ftext, fty, sfty))
      None =>
        abort(
          "lowering: object missing field '" + sfname + "' for struct " + sname,
        )
    }
  }
  let s = vals.join(", ")
  "\{wgsl_emit_name(sname)}(\{s})"
}

///|
/// Lower a returned expression: when the fn returns a `ret_fields`
/// struct (`env.ret_struct`), an object literal is rewritten to a
/// `<fn>_out(...)` positional constructor (fields in `ret_fields`
/// order, aborting on a missing field); when the fn's `ret` is a
/// `Struct`, an object literal is rewritten to `<StructName>(...)`;
/// any other expression lowers plainly. Shared by explicit `Return`
/// and implicit tail-expression returns (`lower_tail_stmt`).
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
    None =>
      match (env.ret_ty, expr) {
        (Some(Struct(sname, sfields)), ObjectLit(fields)) =>
          lower_struct_object_lit(env, sname, sfields, fields)
        _ => lower_expr(env, expr)
      }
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
      let saved = scope_mark(env)
      out.write_string(pad + "{\n")
      for s in stmts {
        lower_stmt(env, s, indent + 1, out)
      }
      restore_scope(env, saved)
      out.write_string(pad + "}\n")
    }
    Let(name, mutable, init) => {
      let (init_text, ty) = lower_expr_typed(env, init)
      bind_var(env, name, ty)
      let ename = wgsl_emit_name(name)
      set_alias(env, name, if ename != name { Some(ename) } else { None })
      let kw = if mutable { "var" } else { "let" }
      out.write_string("\{pad}\{kw} \{ename} = \{init_text};\n")
    }
    Assign(target, op, value) => {
      let tt = type_of(env, target)
      let v = match (op, tt, value) {
        ("=", Struct(sname, sfields), ObjectLit(fields)) =>
          lower_struct_object_lit(env, sname, sfields, fields)
        _ => {
          let (value_text, vt) = lower_expr_typed(env, value)
          // Plain `=` keeps `convert` to the target type. Compound ops
          // fit the value to the target (splat for a vector target);
          // shift-assign fits to the u32 shift-count type instead, so
          // `acc <<= k` (k: i32) emits `u32(k)`, never `i32(k)`.
          if op == "=" {
            convert(value_text, vt, tt)
          } else if op == "<<=" || op == ">>=" {
            fit_to(value_text, vt, shift_rhs_ty(tt))
          } else {
            fit_to(value_text, vt, tt)
          }
        }
      }
      out.write_string("\{pad}\{lower_target(env, target)} \{op} \{v};\n")
    }
    ExprStmt(Call(callee, [])) if bare_builtin_callee(callee) == "discard" =>
      out.write_string("\{pad}discard;\n")
    ExprStmt(e) => out.write_string("\{pad}\{lower_expr(env, e)};\n")
    Return(Some(Call(callee, []))) if bare_builtin_callee(callee) == "discard" =>
      out.write_string("\{pad}discard;\n")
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
      let saved = scope_mark(env)
      out.write_string("\{pad}for (")
      // init is emitted inline without trailing newline handling:
      let init_str = stmt_inline(env, init)
      out.write_string("\{init_str}; \{lower_cond(env, cond)}; ")
      out.write_string("\{stmt_inline(env, update)}) ")
      lower_block(env, body, indent, out)
      restore_scope(env, saved)
    }
    ForOf(name, mutable, iter, body) => {
      let saved = scope_mark(env)
      let iter_ty = type_of(env, iter)
      let elem_ty = match iter_ty {
        ArrayOf(elem) => elem
        _ => F32
      }
      bind_var(env, name, elem_ty)
      let ename = wgsl_emit_name(name)
      set_alias(env, name, if ename != name { Some(ename) } else { None })
      let kw = if mutable { "var" } else { "let" }
      let idx_name = "_idx" + indent.to_string()
      let len_text = match iter {
        ArrayLit(elems) => elems.length().to_string() + "u"
        _ =>
          match root_of(iter) {
            Some(vname) =>
              if env.storage_names.any(n => n == vname) {
                "arrayLength(&" + lower_expr(env, iter) + ")"
              } else {
                "arrayLength(" + lower_expr(env, iter) + ")"
              }
            None => "arrayLength(" + lower_expr(env, iter) + ")"
          }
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
        let saved = scope_mark(env)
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
    While(cond, body) => {
      out.write_string("\{pad}while (\{lower_cond(env, cond)}) ")
      lower_block(env, body, indent, out)
    }
  }
}

///|
fn stmt_inline(env : Env, stmt : Stmt) -> String {
  let b = StringBuilder()
  lower_stmt(env, stmt, 0, b)
  let text = b.to_string().trim()
  let len = text.length()
  if len > 0 && text.code_unit_at(len - 1) == 0x3B {
    text.clamped_view(start=0, end=len - 1).to_owned()
  } else {
    text.to_owned()
  }
}

///|
fn first_return_type(env : Env, stmt : Stmt) -> WgslType? {
  match stmt {
    Return(Some(e)) => Some(type_of(env, e))
    Let(name, _, init) => {
      bind_var(env, name, type_of(env, init))
      None
    }
    Block(stmts) => {
      let saved = scope_mark(env)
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
      let saved_a = scope_mark(env)
      let ra = first_return_type(env, a)
      restore_scope(env, saved_a)
      match ra {
        Some(t) => Some(t)
        None =>
          match b {
            Some(bb) => {
              let saved_b = scope_mark(env)
              let rb = first_return_type(env, bb)
              restore_scope(env, saved_b)
              rb
            }
            None => None
          }
      }
    }
    For(init, _, _, body) => {
      let saved = scope_mark(env)
      ignore(first_return_type(env, init))
      let res = first_return_type(env, body)
      restore_scope(env, saved)
      res
    }
    ForOf(name, _, iter, body) => {
      let saved = scope_mark(env)
      let elem_ty = match type_of(env, iter) {
        ArrayOf(elem) => elem
        _ => F32
      }
      bind_var(env, name, elem_ty)
      let res = first_return_type(env, body)
      restore_scope(env, saved)
      res
    }
    Switch(_, cases) => {
      for (_, body) in cases {
        let saved = scope_mark(env)
        let rc = first_return_type(env, body)
        restore_scope(env, saved)
        match rc {
          Some(t) => return Some(t)
          None => ()
        }
      }
      None
    }
    While(_, body) => {
      let saved = scope_mark(env)
      let res = first_return_type(env, body)
      restore_scope(env, saved)
      res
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
        | "atomicCompareExchangeWeak"
        | "atomicStoreMax"
        | "atomicStoreMin" =>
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
    While(cond, body) => {
      expr_write_roots(cond, acc)
      stmt_write_roots(body, acc)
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

///|
priv struct ModuleGlobals {
  struct_defs : Array[(String, Array[(String, WgslType)])]
  bindings : Array[ShaderBinding]
  module_vars : Array[ShaderVar]
  all_writes : Map[String, Bool]
}

///|
fn collect_structs_from_ty(
  ty : WgslType,
  seen : Map[String, Array[(String, WgslType)]],
  visiting : Map[String, Bool],
  ordered : Array[(String, Array[(String, WgslType)])],
) -> Unit {
  match ty {
    ArrayOf(elem) | Ptr(_, elem) =>
      collect_structs_from_ty(elem, seen, visiting, ordered)
    Struct(name, fields) => {
      match seen.get(name) {
        Some(prev) => {
          if prev != fields {
            abort(
              "lower_module: struct '" +
              name +
              "' declared with conflicting fields",
            )
          }
          return
        }
        None => ()
      }
      if visiting.contains(name) {
        abort("lower_module: recursive struct '" + name + "'")
      }
      visiting[name] = true
      for pair in fields {
        collect_structs_from_ty(pair.1, seen, visiting, ordered)
      }
      visiting.remove(name)
      seen[name] = fields
      ordered.push((name, fields))
    }
    _ => ()
  }
}

///|
fn binding_var_type(kind : BindingKind) -> WgslType {
  match kind {
    Uniform(t) | StorageStruct(t) | Texture(t) => t
    StorageRead(t) | StorageReadWrite(t) => ArrayOf(t)
    Sampler => SamplerT
    ComparisonSampler => ComparisonSamplerT
    StorageTexture(fmt, acc) => StorageTexture2d(fmt, acc)
  }
}

///|
fn binding_is_storage(kind : BindingKind) -> Bool {
  match kind {
    StorageRead(_) | StorageReadWrite(_) | StorageStruct(_) => true
    _ => false
  }
}

///|
fn shader_var_name(sv : ShaderVar) -> String {
  match sv {
    Const(n, _, _) | Private(n, _, _) | Workgroup(n, _) => n
  }
}

///|
fn shader_var_ty(sv : ShaderVar) -> WgslType {
  match sv {
    Const(_, t, _) | Private(_, t, _) | Workgroup(_, t) => t
  }
}

///|
fn expr_propagate_calls(
  expr : Expr,
  fn_written_params : Map[String, Array[Bool]],
  caller_writes : Map[String, Bool],
) -> Bool {
  let mut changed = false
  match expr {
    Call(callee, args) => {
      let bare = strip_callee_prefix(callee)
      match fn_written_params.get(bare) {
        Some(wp) =>
          for i in 0..<args.length() {
            if i < wp.length() && wp[i] {
              match root_of(args[i]) {
                Some(r) =>
                  if !caller_writes.contains(r) {
                    caller_writes[r] = true
                    changed = true
                  }
                None => ()
              }
            }
          }
        None => ()
      }
      for a in args {
        if expr_propagate_calls(a, fn_written_params, caller_writes) {
          changed = true
        }
      }
    }
    Bin(_, l, r) | Log(_, l, r) => {
      if expr_propagate_calls(l, fn_written_params, caller_writes) {
        changed = true
      }
      if expr_propagate_calls(r, fn_written_params, caller_writes) {
        changed = true
      }
    }
    Un(_, e) | Member(e, _) =>
      if expr_propagate_calls(e, fn_written_params, caller_writes) {
        changed = true
      }
    Index(obj, idx) => {
      if expr_propagate_calls(obj, fn_written_params, caller_writes) {
        changed = true
      }
      if expr_propagate_calls(idx, fn_written_params, caller_writes) {
        changed = true
      }
    }
    Ternary(c, a, b) => {
      if expr_propagate_calls(c, fn_written_params, caller_writes) {
        changed = true
      }
      if expr_propagate_calls(a, fn_written_params, caller_writes) {
        changed = true
      }
      if expr_propagate_calls(b, fn_written_params, caller_writes) {
        changed = true
      }
    }
    ArrayLit(elems) =>
      for e in elems {
        if expr_propagate_calls(e, fn_written_params, caller_writes) {
          changed = true
        }
      }
    ObjectLit(fields) =>
      for (_, e) in fields {
        if expr_propagate_calls(e, fn_written_params, caller_writes) {
          changed = true
        }
      }
    _ => ()
  }
  changed
}

///|
fn stmt_propagate_calls(
  stmt : Stmt,
  fn_written_params : Map[String, Array[Bool]],
  caller_writes : Map[String, Bool],
) -> Bool {
  let mut changed = false
  match stmt {
    Block(ss) =>
      for s in ss {
        if stmt_propagate_calls(s, fn_written_params, caller_writes) {
          changed = true
        }
      }
    Let(_, _, e) | ExprStmt(e) | Return(Some(e)) =>
      if expr_propagate_calls(e, fn_written_params, caller_writes) {
        changed = true
      }
    Assign(t, _, e) => {
      if expr_propagate_calls(t, fn_written_params, caller_writes) {
        changed = true
      }
      if expr_propagate_calls(e, fn_written_params, caller_writes) {
        changed = true
      }
    }
    If(c, a, b) => {
      if expr_propagate_calls(c, fn_written_params, caller_writes) {
        changed = true
      }
      if stmt_propagate_calls(a, fn_written_params, caller_writes) {
        changed = true
      }
      match b {
        Some(bb) =>
          if stmt_propagate_calls(bb, fn_written_params, caller_writes) {
            changed = true
          }
        None => ()
      }
    }
    For(init, cond, update, body) => {
      if stmt_propagate_calls(init, fn_written_params, caller_writes) {
        changed = true
      }
      if expr_propagate_calls(cond, fn_written_params, caller_writes) {
        changed = true
      }
      if stmt_propagate_calls(update, fn_written_params, caller_writes) {
        changed = true
      }
      if stmt_propagate_calls(body, fn_written_params, caller_writes) {
        changed = true
      }
    }
    ForOf(_, _, iter, body) => {
      if expr_propagate_calls(iter, fn_written_params, caller_writes) {
        changed = true
      }
      if stmt_propagate_calls(body, fn_written_params, caller_writes) {
        changed = true
      }
    }
    Switch(disc, cases) => {
      if expr_propagate_calls(disc, fn_written_params, caller_writes) {
        changed = true
      }
      for (_, body) in cases {
        if stmt_propagate_calls(body, fn_written_params, caller_writes) {
          changed = true
        }
      }
    }
    While(cond, body) => {
      if expr_propagate_calls(cond, fn_written_params, caller_writes) {
        changed = true
      }
      if stmt_propagate_calls(body, fn_written_params, caller_writes) {
        changed = true
      }
    }
    Postfix(_, t) =>
      if expr_propagate_calls(t, fn_written_params, caller_writes) {
        changed = true
      }
    Return(None) | Break | Continue => ()
  }
  changed
}

///|
fn collect_module_writes(fns : Array[GpuFn]) -> Map[String, Bool] {
  let fn_writes : Map[String, Map[String, Bool]] = Map([])
  let fn_written_params : Map[String, Array[Bool]] = Map([])
  for f in fns {
    let w : Map[String, Bool] = Map([])
    stmt_write_roots(f.body, w)
    fn_writes[f.name] = w
    let wp : Array[Bool] = Array::makei(f.params.length(), i => {
      let p = f.params[i]
      let rw_ptr = match p.ty {
        Ptr(space, _) => space.contains("read_write")
        _ => false
      }
      w.contains(p.name) || rw_ptr
    })
    fn_written_params[f.name] = wp
  }
  let mut progress = true
  while progress {
    progress = false
    for f in fns {
      let w = fn_writes.get(f.name).unwrap()
      if stmt_propagate_calls(f.body, fn_written_params, w) {
        progress = true
      }
      let wp = fn_written_params.get(f.name).unwrap()
      for i in 0..<f.params.length() {
        if !wp[i] && w.contains(f.params[i].name) {
          wp[i] = true
          progress = true
        }
      }
    }
  }
  let all_writes : Map[String, Bool] = Map([])
  for f in fns {
    match fn_writes.get(f.name) {
      Some(w) =>
        for k, v in w {
          if v {
            all_writes[k] = true
          }
        }
      None => ()
    }
  }
  all_writes
}

///|
fn collect_module_globals(
  fns : Array[GpuFn],
  legacy_reserved_group0 : Int32,
) -> ModuleGlobals {
  let all_writes = collect_module_writes(fns)
  let seen_structs : Map[String, Array[(String, WgslType)]] = Map([])
  let visiting_structs : Map[String, Bool] = Map([])
  let struct_defs : Array[(String, Array[(String, WgslType)])] = []
  let merged_bindings : Array[ShaderBinding] = []
  let merged_vars : Array[ShaderVar] = []
  let seen_vars : Map[String, ShaderVar] = Map([])
  let seen_global_kinds : Map[String, String] = Map([])
  for f in fns {
    for s in f.storage {
      match seen_global_kinds.get(s.0) {
        Some("storage") | None => seen_global_kinds[s.0] = "storage"
        Some(other) =>
          abort(
            "lower_module: global name '" +
            s.0 +
            "' conflicts between storage and " +
            other,
          )
      }
    }
    if compute_uniform_param_count(f) > 0 {
      let uname = wgsl_emit_name(f.name) + "_u_params"
      match seen_global_kinds.get(uname) {
        Some("u_params") | None => seen_global_kinds[uname] = "u_params"
        Some(other) =>
          abort(
            "lower_module: global name '" +
            uname +
            "' conflicts between u_params and " +
            other,
          )
      }
    }
  }
  for f in fns {
    for p in f.params {
      collect_structs_from_ty(p.ty, seen_structs, visiting_structs, struct_defs)
    }
    match f.ret {
      Some(rty) =>
        collect_structs_from_ty(
          rty, seen_structs, visiting_structs, struct_defs,
        )
      None => ()
    }
    for rf in f.ret_fields {
      collect_structs_from_ty(
        rf.ty,
        seen_structs,
        visiting_structs,
        struct_defs,
      )
    }
    for s in f.storage {
      collect_structs_from_ty(s.1, seen_structs, visiting_structs, struct_defs)
    }
    for b in f.bindings {
      collect_structs_from_ty(
        binding_var_type(b.kind),
        seen_structs,
        visiting_structs,
        struct_defs,
      )
      if b.group == 0U &&
        b.binding < legacy_reserved_group0.reinterpret_as_uint() {
        abort(
          "lower_module: @group(0) @binding(\{b.binding}) collides with storage/u_params binding",
        )
      }
      let mut dup = false
      for prev in merged_bindings {
        if prev.group == b.group && prev.binding == b.binding {
          if prev == b {
            dup = true
          } else {
            abort(
              "lower_module: conflicting binding at @group(\{b.group}) @binding(\{b.binding})",
            )
          }
        } else if prev.name == b.name {
          abort(
            "lower_module: binding '" +
            b.name +
            "' declared at multiple @group/@binding slots",
          )
        }
      }
      if !dup {
        match seen_global_kinds.get(b.name) {
          Some(other) =>
            abort(
              "lower_module: global name '" +
              b.name +
              "' conflicts between binding and " +
              other,
            )
          None => seen_global_kinds[b.name] = "binding"
        }
        merged_bindings.push(b)
      }
    }
    for sv in f.module_vars {
      collect_structs_from_ty(
        shader_var_ty(sv),
        seen_structs,
        visiting_structs,
        struct_defs,
      )
      let vname = shader_var_name(sv)
      match seen_vars.get(vname) {
        Some(prev) =>
          if prev != sv {
            abort("lower_module: conflicting module_var '" + vname + "'")
          }
        None => {
          match seen_global_kinds.get(vname) {
            Some(other) =>
              abort(
                "lower_module: global name '" +
                vname +
                "' conflicts between module_var and " +
                other,
              )
            None => seen_global_kinds[vname] = "module_var"
          }
          seen_vars[vname] = sv
          merged_vars.push(sv)
        }
      }
    }
  }
  {
    struct_defs,
    bindings: merged_bindings,
    module_vars: merged_vars,
    all_writes,
  }
}

///|
fn struct_decl_block(
  defs : Array[(String, Array[(String, WgslType)])],
) -> String {
  if defs.is_empty() {
    return ""
  }
  let out = StringBuilder()
  for pair in defs {
    let (sname, fields) = pair
    out.write_string("struct \{wgsl_emit_name(sname)} {\n")
    for fpair in fields {
      out.write_string("  \{wgsl_emit_name(fpair.0)}: \{type_name(fpair.1)},\n")
    }
    out.write_string("};\n")
  }
  out.to_string()
}

///|
fn bindings_decl_block(globals : ModuleGlobals) -> String {
  if globals.bindings.is_empty() {
    return ""
  }
  let out = StringBuilder()
  for b in globals.bindings {
    let ename = wgsl_emit_name(b.name)
    out.write_string("@group(\{b.group}) @binding(\{b.binding}) ")
    match b.kind {
      Uniform(t) =>
        out.write_string("var<uniform> \{ename}: \{type_name(t)};\n")
      StorageRead(t) =>
        out.write_string(
          "var<storage, read> \{ename}: array<\{type_name(t)}>;\n",
        )
      StorageReadWrite(t) =>
        out.write_string(
          "var<storage, read_write> \{ename}: array<\{type_name(t)}>;\n",
        )
      StorageStruct(t) => {
        let access = match globals.all_writes.get(b.name) {
          Some(true) => "read_write"
          _ => "read"
        }
        out.write_string("var<storage, \{access}> \{ename}: \{type_name(t)};\n")
      }
      Texture(t) => out.write_string("var \{ename}: \{type_name(t)};\n")
      Sampler => out.write_string("var \{ename}: sampler;\n")
      ComparisonSampler =>
        out.write_string("var \{ename}: sampler_comparison;\n")
      StorageTexture(fmt, acc) =>
        out.write_string("var \{ename}: texture_storage_2d<\{fmt}, \{acc}>;\n")
    }
  }
  out.to_string()
}

///|
fn vars_decl_block(globals : ModuleGlobals) -> String {
  if globals.module_vars.is_empty() {
    return ""
  }
  let sdefs : Map[String, Array[(String, WgslType)]] = Map([])
  for pair in globals.struct_defs {
    sdefs[pair.0] = pair.1
  }
  let env : Env = {
    vars: {},
    externals: {},
    aliases: {},
    ret_struct: None,
    ret_fields: [],
    storage_names: [],
    sibling_rets: {},
    struct_defs: sdefs,
    ret_ty: None,
    var_undo_names: [],
    var_undo_prev: [],
    alias_undo_names: [],
    alias_undo_prev: [],
  }
  for b in globals.bindings {
    env.vars[b.name] = binding_var_type(b.kind)
    let ename = wgsl_emit_name(b.name)
    if ename != b.name {
      env.aliases[b.name] = ename
    }
    if binding_is_storage(b.kind) {
      env.storage_names.push(b.name)
    }
  }
  let out = StringBuilder()
  for sv in globals.module_vars {
    match sv {
      Const(vname, vty, init) => {
        let ename = wgsl_emit_name(vname)
        let init_s = match (vty, init) {
          (Struct(sname, sfields), ObjectLit(fields)) =>
            lower_struct_object_lit(env, sname, sfields, fields)
          _ => {
            let (ls, lt) = lower_expr_typed(env, init)
            convert(ls, lt, vty)
          }
        }
        out.write_string("const \{ename}: \{type_name(vty)} = \{init_s};\n")
        env.vars[vname] = vty
        if ename != vname {
          env.aliases[vname] = ename
        }
      }
      Private(vname, vty, init_opt) => {
        let ename = wgsl_emit_name(vname)
        match init_opt {
          Some(init) => {
            let init_s = match (vty, init) {
              (Struct(sname, sfields), ObjectLit(fields)) =>
                lower_struct_object_lit(env, sname, sfields, fields)
              _ => {
                let (ls, lt) = lower_expr_typed(env, init)
                convert(ls, lt, vty)
              }
            }
            out.write_string(
              "var<private> \{ename}: \{type_name(vty)} = \{init_s};\n",
            )
          }
          None =>
            out.write_string("var<private> \{ename}: \{type_name(vty)};\n")
        }
        env.vars[vname] = vty
        if ename != vname {
          env.aliases[vname] = ename
        }
      }
      Workgroup(vname, vty) => {
        let ename = wgsl_emit_name(vname)
        out.write_string("var<workgroup> \{ename}: \{type_name(vty)};\n")
        env.vars[vname] = vty
        if ename != vname {
          env.aliases[vname] = ename
        }
      }
    }
  }
  out.to_string()
}

///|
fn GpuFn::to_wgsl_inner(
  self : GpuFn,
  include_storage : Bool,
  uniform_binding : Int32,
  sibling_rets : Map[String, WgslType],
  globals : ModuleGlobals,
) -> String {
  let ret_struct_name : String? = if self.ret_fields.length() > 0 {
    Some(wgsl_emit_name(self.name) + "_out")
  } else {
    None
  }
  let sdefs : Map[String, Array[(String, WgslType)]] = Map([])
  for pair in globals.struct_defs {
    sdefs[pair.0] = pair.1
  }
  let env : Env = {
    vars: {},
    externals: self.externals,
    aliases: {},
    ret_struct: ret_struct_name,
    ret_fields: self.ret_fields,
    storage_names: self.storage.map(s => s.0),
    sibling_rets,
    struct_defs: sdefs,
    ret_ty: self.ret,
    var_undo_names: [],
    var_undo_prev: [],
    alias_undo_names: [],
    alias_undo_prev: [],
  }
  for b in globals.bindings {
    env.vars[b.name] = binding_var_type(b.kind)
    let ename = wgsl_emit_name(b.name)
    if ename != b.name {
      env.aliases[b.name] = ename
    }
    if binding_is_storage(b.kind) {
      env.storage_names.push(b.name)
    }
  }
  for sv in globals.module_vars {
    let vname = shader_var_name(sv)
    env.vars[vname] = shader_var_ty(sv)
    let ename = wgsl_emit_name(vname)
    if ename != vname {
      env.aliases[vname] = ename
    }
  }
  for p in self.params {
    env.vars[p.name] = p.ty
    let ename = wgsl_emit_name(p.name)
    if ename != p.name {
      env.aliases[p.name] = ename
    } else {
      env.aliases.remove(p.name)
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
    let struct_str = struct_decl_block(globals.struct_defs)
    let struct_head = if struct_str.is_empty() { "" } else { struct_str + "\n" }
    let decl = storage_decl_block(storage_with_access(self.storage, self.body))
    let head = if decl.is_empty() { "" } else { decl + "\n\n" }
    let bind_str = bindings_decl_block(globals)
    let bind_head = if bind_str.is_empty() { "" } else { bind_str + "\n" }
    let var_str = vars_decl_block(globals)
    let var_head = if var_str.is_empty() { "" } else { var_str + "\n" }
    enable_line +
    struct_head +
    head +
    bind_head +
    var_head +
    params_decl +
    ret_decl +
    entry_line +
    fn_text
  } else {
    params_decl + ret_decl + entry_line + fn_text
  }
}

///|
pub fn GpuFn::to_wgsl(self : GpuFn) -> String {
  let reserved = self.storage.length() +
    (if compute_uniform_param_count(self) > 0 { 1 } else { 0 })
  let globals = collect_module_globals([self], reserved)
  self.to_wgsl_inner(true, self.storage.length(), Map([]), globals)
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
    ExprStmt(Call(callee, [])) if bare_builtin_callee(callee) == "discard" =>
      out.write_string("\{pad}discard;\n")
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
        let saved = scope_mark(env)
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
  let saved = scope_mark(env)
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
  let all_writes = collect_module_writes(fns)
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
  let mut reserved = all_storage.length()
  for f in fns {
    if compute_uniform_param_count(f) > 0 {
      reserved += 1
    }
  }
  let globals = collect_module_globals(fns, reserved)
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
  let struct_str = struct_decl_block(globals.struct_defs)
  let struct_head = if struct_str.is_empty() { "" } else { struct_str + "\n" }
  let decl = storage_decl_block(all_storage)
  let head = if decl.is_empty() { "" } else { decl + "\n\n" }
  let bind_str = bindings_decl_block(globals)
  let bind_head = if bind_str.is_empty() { "" } else { bind_str + "\n" }
  let var_str = vars_decl_block(globals)
  let var_head = if var_str.is_empty() { "" } else { var_str + "\n" }
  let enable = if fns.any(f => fn_uses_f16(f)) { "enable f16;\n" } else { "" }
  let mut next_binding = all_storage.length()
  let parts : Array[String] = []
  for f in fns {
    let b = next_binding
    if compute_uniform_param_count(f) > 0 {
      next_binding += 1
    }
    parts.push(f.to_wgsl_inner(false, b, sibling_rets, globals))
  }
  enable + struct_head + head + bind_head + var_head + parts.join("\n")
}

///|
fn gpu_fn_same_def(a : GpuFn, b : GpuFn) -> Bool {
  if physical_equal(a, b) {
    return true
  }
  if a.name != b.name ||
    a.params != b.params ||
    a.ret != b.ret ||
    a.entry != b.entry ||
    a.body != b.body ||
    a.externals != b.externals ||
    a.storage != b.storage ||
    a.param_attrs != b.param_attrs ||
    a.ret_attr != b.ret_attr ||
    a.ret_fields != b.ret_fields ||
    a.as_entry != b.as_entry ||
    a.bindings != b.bindings ||
    a.module_vars != b.module_vars ||
    a.deps.length() != b.deps.length() {
    return false
  }
  for i in 0..<a.deps.length() {
    if a.deps[i].name != b.deps[i].name {
      return false
    }
  }
  true
}

///|
fn resolve_dfs(
  f : GpuFn,
  visiting : Map[String, Bool],
  seen : Map[String, GpuFn],
  collected : Array[GpuFn],
) -> Unit {
  if visiting.contains(f.name) {
    abort("resolve_module: cyclic dependency involving '" + f.name + "'")
  }
  match seen.get(f.name) {
    Some(prev) => {
      if !gpu_fn_same_def(prev, f) {
        abort("resolve_module: conflicting definitions for '" + f.name + "'")
      }
      return
    }
    None => ()
  }
  visiting[f.name] = true
  for dep in f.deps {
    resolve_dfs(dep, visiting, seen, collected)
  }
  visiting.remove(f.name)
  seen[f.name] = f
  collected.push(f)
}

///|
/// Resolve a graph of entry `GpuFn`s and their transitive `deps` in
/// DFS post-order (dependencies emitted before callers, deduplicated
/// across diamonds) and lower the full module to WGSL.
pub fn resolve_module(entries : ArrayView[GpuFn]) -> String {
  let visiting : Map[String, Bool] = Map([])
  let seen : Map[String, GpuFn] = Map([])
  let collected : Array[GpuFn] = []
  for entry in entries {
    resolve_dfs(entry, visiting, seen, collected)
  }
  lower_module(collected)
}

///|
/// Infix expansion for operator-form std functions and TypeGPU-only
/// helpers with no WGSL builtin: emission text only (typing stays
/// with `builtin_result_type` / the registry signatures).
fn operator_fn_text_from_parts(
  env : Env,
  callee : String,
  args : Array[Expr],
  arg_typed : Array[(String, WgslType)],
) -> String? {
  let bare = bare_builtin_callee(callee)
  let bin = (op : String) => {
    if arg_typed.length() == 2 {
      let (ls0, lt) = arg_typed[0]
      let (rs0, rt) = arg_typed[1]
      let (ls, rs, _) = if (op == "*" || op == "+" || op == "-") &&
        (is_mat_ty(lt) || is_mat_ty(rt)) {
        (ls0, rs0, lt)
      } else {
        promote_pair(ls0, lt, rs0, rt)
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
      if arg_typed.length() == 1 {
        Some("-(" + arg_typed[0].0 + ")")
      } else {
        None
      }
    "bitShiftLeft" =>
      if arg_typed.length() == 2 {
        Some(
          "(" +
          arg_typed[0].0 +
          " << " +
          fit_to(arg_typed[1].0, arg_typed[1].1, shift_rhs_ty(arg_typed[0].1)) +
          ")",
        )
      } else {
        None
      }
    "bitShiftRight" =>
      if arg_typed.length() == 2 {
        Some(
          "(" +
          arg_typed[0].0 +
          " >> " +
          fit_to(arg_typed[1].0, arg_typed[1].1, shift_rhs_ty(arg_typed[0].1)) +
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
      if arg_typed.length() == 2 && is_bool_vec(arg_typed[0].1) {
        Some("(" + arg_typed[0].0 + " & " + arg_typed[1].0 + ")")
      } else {
        bin("&&")
      }
    "or" =>
      if arg_typed.length() == 2 && is_bool_vec(arg_typed[0].1) {
        Some("(" + arg_typed[0].0 + " | " + arg_typed[1].0 + ")")
      } else {
        bin("||")
      }
    "not" =>
      if arg_typed.length() == 1 {
        Some("!(" + arg_typed[0].0 + ")")
      } else {
        None
      }
    "allEq" =>
      if arg_typed.length() == 2 {
        if is_vec(arg_typed[0].1) {
          Some("all((" + arg_typed[0].0 + " == " + arg_typed[1].0 + "))")
        } else {
          Some("(" + arg_typed[0].0 + " == " + arg_typed[1].0 + ")")
        }
      } else {
        None
      }
    "isCloseTo" =>
      if arg_typed.length() >= 2 {
        let (ls0, t0) = arg_typed[0]
        let (rs0, t1) = arg_typed[1]
        let (l0_raw, r0_raw, dt0) = promote_pair(ls0, t0, rs0, t1)
        let (l0, r0, dt) = if int_ty_of(dt0) is Some(_) {
          let fdt = if is_vec(dt0) { vec_of_f(vec_len_of(dt0)) } else { F32 }
          (convert(l0_raw, dt0, fdt), convert(r0_raw, dt0, fdt), fdt)
        } else {
          (l0_raw, r0_raw, dt0)
        }
        let prec_raw = if arg_typed.length() > 2 {
          arg_typed[2].0
        } else {
          "0.01"
        }
        let prec_ty = if arg_typed.length() > 2 { arg_typed[2].1 } else { F32 }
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
      if arg_typed.length() == 1 {
        Some("(" + arg_typed[0].0 + ")")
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
      if arg_typed.length() == 1 {
        Some(translation4_text(env, args[0]))
      } else {
        None
      }
    "scaling4" =>
      if arg_typed.length() == 1 {
        Some(scaling4_text(env, args[0]))
      } else {
        None
      }
    "rotationX4" =>
      if arg_typed.length() == 1 {
        Some(rotation4_text(0, arg_typed[0].0))
      } else {
        None
      }
    "rotationY4" =>
      if arg_typed.length() == 1 {
        Some(rotation4_text(1, arg_typed[0].0))
      } else {
        None
      }
    "rotationZ4" =>
      if arg_typed.length() == 1 {
        Some(rotation4_text(2, arg_typed[0].0))
      } else {
        None
      }
    // `translate4(m, v)` is `translation4(v) * m` (likewise
    // scale/rotate): the transform premultiplies `m`, matching
    // `builtins.mbt`'s documented column-major convention.
    "translate4" =>
      if arg_typed.length() == 2 {
        Some(
          "(" + translation4_text(env, args[1]) + " * " + arg_typed[0].0 + ")",
        )
      } else {
        None
      }
    "scale4" =>
      if arg_typed.length() == 2 {
        Some("(" + scaling4_text(env, args[1]) + " * " + arg_typed[0].0 + ")")
      } else {
        None
      }
    "rotateX4" =>
      if arg_typed.length() == 2 {
        Some(
          "(" + rotation4_text(0, arg_typed[1].0) + " * " + arg_typed[0].0 + ")",
        )
      } else {
        None
      }
    "rotateY4" =>
      if arg_typed.length() == 2 {
        Some(
          "(" + rotation4_text(1, arg_typed[1].0) + " * " + arg_typed[0].0 + ")",
        )
      } else {
        None
      }
    "rotateZ4" =>
      if arg_typed.length() == 2 {
        Some(
          "(" + rotation4_text(2, arg_typed[1].0) + " * " + arg_typed[0].0 + ")",
        )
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
