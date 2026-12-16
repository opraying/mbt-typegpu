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
fn is_wgsl_reserved(name : String) -> Bool {
  match name {
    "and"
    | "or"
    | "xor"
    | "do"
    | "override"
    | "namespace"
    | "using"
    | "opaque"
    | "require"
    | "typedef"
    | "inline"
    | "noinline"
    | "smooth"
    | "flat"
    | "centroid"
    | "module"
    | "alias"
    | "alignas"
    | "self"
    | "super"
    | "this"
    | "extends"
    | "trait"
    | "unsafe"
    | "async"
    | "await"
    | "cast"
    | "comp"
    | "concept"
    | "const_assert"
    | "enum"
    | "export"
    | "extern"
    | "fallthrough"
    | "filter"
    | "func"
    | "global"
    | "goto"
    | "group"
    | "import"
    | "instance"
    | "interface"
    | "internal"
    | "is"
    | "layout"
    | "local"
    | "match"
    | "mut"
    | "new"
    | "nil"
    | "not"
    | "null"
    | "of"
    | "operator"
    | "out"
    | "package"
    | "patch"
    | "private"
    | "protected"
    | "public"
    | "ref"
    | "requires"
    | "restrict"
    | "signed"
    | "some"
    | "static"
    | "template"
    | "throws"
    | "typeof"
    | "union"
    | "unsigned"
    | "use"
    | "virtual"
    | "volatile"
    | "where"
    | "yield"
    | "be32"
    | "binding_array"
    | "block"
    | "case"
    | "class"
    | "data"
    | "default"
    | "derive"
    | "final"
    | "forall"
    | "friend"
    | "packed"
    | "packing"
    | "property"
    | "shared"
    | "type"
    | "var"
    | "let"
    | "fn"
    | "struct"
    | "if"
    | "else"
    | "for"
    | "while"
    | "loop"
    | "switch"
    | "return"
    | "break"
    | "continue"
    | "discard"
    | "true"
    | "false"
    | "as" | "active" | "resource" | "coherent" | "delete" | "instanceof"
    | "abstract" => true
    _ => false
  }
}

///|
/// The identifier to emit for a source name: reserved WGSL keywords
/// and the lone `_` (not a valid WGSL identifier) gain a trailing
/// underscore. Callers record the rename in `Env.aliases` so later
/// reads/writes emit the same spelling.
fn wgsl_emit_name(name : String) -> String {
  if name == "_" {
    // A lone `_` is not a valid WGSL identifier (and neither is the
    // `__` prefix), so loop variables named `_` become `_i`.
    "_i"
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
fn vec_of(_ty : WgslType, n : Int32) -> WgslType {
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
    Vec2f | Vec3f | Vec4f => vec_of(ty, n)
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
  let s = v.to_string()
  if s.contains(".") || s.contains("e") || s.contains("n") {
    s
  } else {
    s + ".0"
  }
}

///|
fn num_literal(text : String, want_float : Bool) -> String {
  let n = normalize_number(text)
  if want_float {
    if n.contains(".") || n.contains("e") {
      n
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
fn convert(expr : String, from : WgslType, want : WgslType) -> String {
  if from == want {
    expr
  } else if want == F16 && from == F32 {
    "f16(\{expr})"
  } else if is_float_ty(want) && !is_float_ty(from) && !is_vec(from) {
    "f32(\{expr})"
  } else if want == I32 && from == F32 {
    "i32(\{expr})"
  } else if want == I32 && from == U32 {
    // Storage buffers are commonly `array<u32>` while indices and
    // counters are authored as i32 (and vice versa below).
    "i32(\{expr})"
  } else if want == U32 && (from == I32 || from == F32) {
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
  } else if lt == U32 && rt == I32 {
    (l, convert(r, rt, lt), lt)
  } else if lt == I32 && rt == U32 {
    (convert(l, lt, rt), r, rt)
  } else {
    (l, r, lt)
  }
}

///|

///|
/// Dotted path for a pure Var/Member chain (`cfg.multiplier`), else
/// `None` (chains rooted at calls/index keep recursive lowering).
fn dotted_path_of(expr : Expr) -> String? {
  match expr {
    Var(name) => Some(name)
    Member(obj, prop) =>
      match dotted_path_of(obj) {
        Some(base) => Some(base + "." + prop)
        None => None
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
fn type_of(env : Env, expr : Expr) -> WgslType {
  match expr {
    Num(text) =>
      if text.contains(".") || text.contains("e") || text.contains("E") {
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
      match op {
        // Vector comparisons are component-wise in WGSL and yield
        // a bool vector of the operand width; scalar comparisons
        // yield plain `bool`.
        Eq | NotEq | Lt | LtEq | Gt | GtEq =>
          match bool_vec_of(lt) {
            Some(b) => b
            None =>
              match bool_vec_of(rt) {
                Some(b) => b
                None => Bool
              }
          }
        _ =>
          if is_vec(lt) {
            lt
          } else if is_vec(rt) {
            rt
          } else if is_float_ty(lt) || is_float_ty(rt) {
            F32
          } else {
            lt
          }
      }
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
    Ternary(_, a, _) => type_of(env, a)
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
        Call("frexp", fargs) =>
          match fargs {
            [first, ..] =>
              if prop == "exp" || prop == "exponent" {
                Some(I32)
              } else {
                Some(type_of(env, first))
              }
            [] => Some(F32)
          }
        Call("modf", margs) =>
          match margs {
            [first, ..] => Some(type_of(env, first))
            [] => Some(F32)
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
              if is_vec(ot) {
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
                          match env.externals.get(name) {
                            Some(ext) => external_type(ext)
                            None => F32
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
      match fields.length() {
        2 => Vec2f
        3 => Vec3f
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
      let (ls, rs, result_ty) = promote_pair(
        lower_expr(env, l),
        lt,
        lower_expr(env, r),
        rt,
      )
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
        BitNot =>
          if is_float_ty(type_of(env, e)) {
            // WGSL `~` is integer-only; float operands convert
            // numerically to i32, negate bits, and convert back
            // (mirrors the TS semantics of `~` on numbers).
            let inner = lower_expr(env, e)
            "f32(~(i32(\{inner})))"
          } else {
            "~(\{lower_expr(env, e)})"
          }
      }
    Ternary(c, a, b) => {
      let ct = type_of(env, c)
      // `select` accepts a `vecNb` condition directly (the
      // component-wise comparison result); other vector conditions
      // keep the historical splat-compare against zero.
      let cond = if is_bool_vec(ct) {
        lower_expr(env, c)
      } else if is_vec(ct) {
        "(\{lower_expr(env, c)} != \{splat("0", I32, ct)})"
      } else if ct == Bool {
        lower_expr(env, c)
      } else {
        "(\{lower_expr(env, c)} != 0)"
      }
      "select(\{lower_expr(env, b)}, \{lower_expr(env, a)}, \{cond})"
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
        Call("frexp", _) => {
          let field = match prop {
            "exp" | "exponent" => "exp"
            _ => "fract"
          }
          Some("\{lower_expr(env, obj)}.\{field}")
        }
        Call("modf", margs) =>
          match margs {
            [single] =>
              if prop == "fract" {
                Some("fract(\{lower_expr(env, single)})")
              } else if prop == "whole" || prop == "int" || prop == "trunc" {
                Some("trunc(\{lower_expr(env, single)})")
              } else {
                None
              }
            _ => None
          }
        _ => None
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
          match env.externals.get(callee) {
            Some(FnRef(wgsl_name)) => "\{wgsl_name}(\{arg_strs})"
            Some(ext) => external_literal(ext)
            None => {
              // Method-style calls (`x.abs()`, `v.clamp(a, b)`): the
              // receiver is the dotted prefix rebuilt as a
              // var/member chain and becomes the first argument.
              // `std.`/`d.`-prefixed callees keep the historical
              // prefix-stripping path below, byte-identically.
              let method_text : String? = match wgsl_method_name(callee) {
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
                  "\{bare}(\{arg_strs})"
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
    ObjectLit(fields) => {
      let ctor = match fields {
        [_, _, _, _, ..] => "vec4f"
        [_, _, _] => "vec3f"
        _ => "vec2f"
      }
      let items = fields.map(fn(f) { lower_expr(env, f.1) }).join(", ")
      "\{ctor}(\{items})"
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
/// Emit a block directly after a header (`if (...)`, `for (...)`):
/// the opening brace stays on the header line.
fn lower_block(
  env : Env,
  block : Stmt,
  indent : Int32,
  out : StringBuilder,
) -> Unit {
  let pad = indent_str(indent)
  out.write_string("{\n")
  match block {
    Block(stmts) =>
      for s in stmts {
        lower_stmt(env, s, indent + 1, out)
      }
    other => lower_stmt(env, other, indent + 1, out)
  }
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
    Member(obj, prop) => "\{lower_target(env, obj)}.\{prop}"
    Index(obj, idx) => "\{lower_target(env, obj)}[\{lower_expr(env, idx)}]"
    other => lower_expr(env, other)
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
      out.write_string(pad + "{\n")
      for s in stmts {
        lower_stmt(env, s, indent + 1, out)
      }
      out.write_string(pad + "}\n")
    }
    Let(name, mutable, init) => {
      let ty = type_of(env, init)
      env.vars[name] = ty
      let ename = wgsl_emit_name(name)
      if ename != name {
        env.aliases[name] = ename
      }
      let kw = if mutable { "var" } else { "let" }
      out.write_string("\{pad}\{kw} \{ename} = \{lower_expr(env, init)};\n")
    }
    Assign(target, op, value) => {
      let tt = type_of(env, target)
      let vt = type_of(env, value)
      let v = convert(lower_expr(env, value), vt, tt)
      out.write_string("\{pad}\{lower_target(env, target)} \{op} \{v};\n")
    }
    ExprStmt(e) => out.write_string("\{pad}\{lower_expr(env, e)};\n")
    Return(Some(e)) => out.write_string("\{pad}return \{lower_expr(env, e)};\n")
    Return(None) => out.write_string("\{pad}return;\n")
    If(cond, then_block, else_block) => {
      out.write_string("\{pad}if (\{lower_expr(env, cond)}) ")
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
      out.write_string("\{pad}for (")
      // init is emitted inline without trailing newline handling:
      let init_str = stmt_inline(env, init)
      out.write_string("\{init_str}; \{lower_expr(env, cond)}; ")
      out.write_string("\{stmt_inline(env, update)}) ")
      lower_block(env, body, indent, out)
    }
    ForOf(name, mutable, iter, body) => {
      let iter_ty = type_of(env, iter)
      let elem_ty = match iter_ty {
        ArrayOf(elem) => elem
        _ => F32
      }
      env.vars[name] = elem_ty
      let ename = wgsl_emit_name(name)
      if ename != name {
        env.aliases[name] = ename
      }
      let kw = if mutable { "var" } else { "let" }
      out.write_string(
        "\{pad}for (var _idx = 0u; _idx < arrayLength(\{lower_expr(env, iter)}); _idx++) {\n",
      )
      out.write_string(
        "\{indent_str(indent + 1)}\{kw} \{ename} = \{lower_expr(env, iter)}[_idx];\n",
      )
      // Re-emit body statements at the deeper indent.
      match body {
        Block(stmts) =>
          for s in stmts {
            lower_stmt(env, s, indent + 1, out)
          }
        other => lower_stmt(env, other, indent + 1, out)
      }
      out.write_string("\{pad}}\n")
    }
    Break => out.write_string("\{pad}break;\n")
    Continue => out.write_string("\{pad}continue;\n")
    Switch(disc, cases) => {
      out.write_string("\{pad}switch (\{lower_expr(env, disc)}) {\n")
      for (case_expr, case_body) in cases {
        match case_expr {
          Some(e) =>
            out.write_string(
              "\{indent_str(indent + 1)}case \{lower_expr(env, e)}: {\n",
            )
          None => out.write_string("\{indent_str(indent + 1)}default: {\n")
        }
        let stmts = match case_body {
          Block(ss) => ss
          other => [other]
        }
        for s in stmts {
          lower_stmt(env, s, indent + 2, out)
        }
        out.write_string("\{indent_str(indent + 1)}}\n")
      }
      out.write_string("\{pad}}\n")
    }
    Postfix(op, target) =>
      out.write_string("\{pad}\{lower_expr(env, target)}\{op};\n")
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
    Block(stmts) => {
      for s in stmts {
        match first_return_type(env, s) {
          Some(t) => return Some(t)
          None => ()
        }
      }
      None
    }
    If(_, a, b) =>
      match first_return_type(env, a) {
        Some(t) => Some(t)
        None =>
          match b {
            Some(bb) => first_return_type(env, bb)
            None => None
          }
      }
    For(_, _, _, body) => first_return_type(env, body)
    ForOf(_, _, _, body) => first_return_type(env, body)
    Switch(_, cases) => {
      for (_, body) in cases {
        match first_return_type(env, body) {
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
fn storage_decl_block(storage : Array[(String, WgslType)]) -> String {
  let lines : Array[String] = []
  for i in 0..<storage.length() {
    let (name, elem) = storage[i]
    lines.push(
      "@group(0) @binding(\{i}) var<storage, read_write> \{wgsl_emit_name(name)}: array<\{type_name(elem)}>",
    )
  }
  let suffix = if lines.is_empty() { "" } else { ";" }
  lines.join(";\n") + suffix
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
/// it is ignored for compute entries. Struct IO — upstream's
/// `vertexFn({in, out})` schema records lowering to a WGSL
/// struct — is NOT supported yet: vertex/fragment IO stays flat
/// `param_attrs`-decorated `Param` lists, and multiple vertex
/// outputs are expressed as decorated parameters of successive
/// pipeline stages by the host, not one struct return. Storage names are seeded as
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
) -> String {
  let env : Env = { vars: {}, externals: self.externals, aliases: {}, }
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
      env.aliases[p.name] = "u_params." + wgsl_emit_name(p.name)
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
  let ret_str = match effective_ret {
    Some(ty) =>
      match self.ret_attr {
        Some(a) if !is_compute => " -> @\{a} \{type_name(ty)}"
        _ => " -> \{type_name(ty)}"
      }
    None => ""
  }
  let body = StringBuilder()
  match self.body {
    Block(stmts) => {
      let n = stmts.length()
      for i in 0..<n {
        if i == n - 1 && effective_ret is Some(_) {
          lower_tail_stmt(env, stmts[i], 1, body)
        } else {
          lower_stmt(env, stmts[i], 1, body)
        }
      }
    }
    other =>
      if effective_ret is Some(_) {
        lower_tail_stmt(env, other, 1, body)
      } else {
        lower_stmt(env, other, 1, body)
      }
  }
  let fn_text = "fn \{self.name}(\{param_strs})\{ret_str} {\n\{body.to_string()}}\n"
  // Stage line only when entry decorations are present (compat
  // rule: see `EntryKind` docs). An all-`None` `ParamAttr`
  // decorates nothing and does not trigger the line.
  let mut has_entry_attrs = self.ret_attr is Some(_)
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
    "struct \{self.name}_params { \{fields}, };\n@group(0) @binding(\{uniform_binding}) var<uniform> u_params: \{self.name}_params;\n"
  } else {
    ""
  }
  if include_storage {
    let decl = storage_decl_block(self.storage)
    let head = if decl.is_empty() { "" } else { decl + "\n\n" }
    head + params_decl + entry_line + fn_text
  } else {
    params_decl + entry_line + fn_text
  }
}

///|
pub fn GpuFn::to_wgsl(self : GpuFn) -> String {
  self.to_wgsl_inner(true, self.storage.length())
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
    ExprStmt(e) => out.write_string("\{pad}return \{lower_expr(env, e)};\n")
    If(cond, then_block, else_block) => {
      out.write_string("\{pad}if (\{lower_expr(env, cond)}) ")
      lower_tail_block(env, then_block, indent, out)
      match else_block {
        Some(b) => {
          out.write_string("\{pad}else ")
          lower_tail_block(env, b, indent, out)
        }
        None => ()
      }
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
  match stmt {
    Block(stmts) => {
      out.write_string("\{pad}{\n")
      let n = stmts.length()
      for i in 0..<n {
        if i == n - 1 {
          lower_tail_stmt(env, stmts[i], indent + 1, out)
        } else {
          lower_stmt(env, stmts[i], indent + 1, out)
        }
      }
      out.write_string("\{pad}}\n")
    }
    other => lower_stmt(env, other, indent, out)
  }
}

///|
/// Lower several functions into one WGSL module (in given order).
/// Storage buffers shared by several functions are declared once,
/// at the top, in first-appearance order (binding numbers follow
/// that order); for a single function the output is identical to
/// `GpuFn::to_wgsl`.
pub fn lower_module(fns : Array[GpuFn]) -> String {
  let all_storage : Array[(String, WgslType)] = []
  for f in fns {
    for (name, elem) in f.storage {
      let mut seen = false
      for (existing, _) in all_storage {
        if existing == name {
          seen = true
        }
      }
      if !seen {
        all_storage.push((name, elem))
      }
    }
  }
  let decl = storage_decl_block(all_storage)
  let head = if decl.is_empty() { "" } else { decl + "\n\n" }
  head + fns.map(f => f.to_wgsl_inner(false, all_storage.length())).join("\n")
}
