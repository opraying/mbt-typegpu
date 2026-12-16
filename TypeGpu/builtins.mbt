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
/// `Vec3f`, `Vec4f`, `Mat4f`, `ArrayOf`).
///
/// Vector overloads share the same WGSL name as the scalar form
/// recorded here (e.g. `sin(vec3f)` is component-wise). Where a
/// builtin only takes vectors (`length`, `dot`, `cross`, ...), the
/// `Vec3f` entry is the representative form and the comment on the
/// entry names the other WGSL overloads. Matrix entries use `Mat4f`
/// as the representative for the `mat2x2f`..`mat4x4f` overloads.
///
/// Deliberately absent:
/// - `frexp`: WGSL `frexp` returns a struct
///   (`{ mantissa, exponent }`), which no `WgslType` variant can
///   represent, so modelling its return as `F32` would lie.
///   `ldexp` (whose result is a plain `f32`) is included.
/// - `modf`: WGSL has no `modf` builtin at all.
/// - `inverseSqrt` / `faceForward` camelCase spellings: the WGSL
///   names are all-lowercase `inversesqrt` / `faceforward`.

///|
/// Signature of one WGSL builtin function (scalar-form representative;
/// see the file header for the vector/matrix overload convention).
#derive(Eq, Debug)
pub(all) struct BuiltinSig {
  /// Canonical WGSL builtin name (the registry key, e.g. `"sin"`).
  name : String
  /// WGSL text lowering should emit for a call to this builtin.
  /// Identical to `name` for every entry today; kept separate so
  /// lowering can diverge without changing registry keys.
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
/// The full builtin registry, in WGSL-spec grouping order (no
/// duplicates; `name == wgsl` on every entry).
pub fn all_builtins() -> Array[BuiltinSig] {
  [
    // Trigonometric / hyperbolic-free fragment: (f32) -> f32.
    sig1("sin", F32, [F32]),
    sig1("cos", F32, [F32]),
    sig1("tan", F32, [F32]),
    sig1("asin", F32, [F32]),
    sig1("acos", F32, [F32]),
    sig1("atan", F32, [F32]),
    sig1("atan2", F32, [F32, F32]),
    // Exponentials and roots: (f32) -> f32, except pow/ldexp.
    sig1("sqrt", F32, [F32]),
    sig1("inversesqrt", F32, [F32]),
    sig1("pow", F32, [F32, F32]),
    sig1("exp", F32, [F32]),
    sig1("exp2", F32, [F32]),
    sig1("log", F32, [F32]),
    sig1("log2", F32, [F32]),
    // frexp is omitted (struct return, see file header);
    // ldexp(x, exp) -> x * 2^exp.
    sig1("ldexp", F32, [F32, I32]),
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
    // Selection (scalar form; WGSL also has vector overloads).
    // Argument order is select(false_value, true_value, condition),
    // matching the `select` call lowering already emits for ternaries.
    sig1("select", F32, [F32, F32, Bool]),
  ]
}

///|
/// Look up a builtin by its canonical WGSL name (e.g. `"sin"`,
/// `"inversesqrt"`). Returns `None` for unknown names, for
/// non-canonical spellings (`"inverseSqrt"`, `"faceForward"`), and
/// for prefixed source-dialect names (`"std.sin"` — use
/// `wgsl_builtin_name` to normalize those first). Vector overloads
/// share the scalar entry's name, so they look up the same signature.
pub fn builtin_sig(name : String) -> BuiltinSig? {
  for b in all_builtins() {
    if b.name == name {
      return Some(b)
    }
  }
  None
}

///|
/// Normalize a source-dialect builtin callee name to its canonical
/// WGSL name: bare `"sin"`, `"std.sin"` and `"d.sin"` all yield
/// `"sin"`. The result is only `Some` when the stripped name is a
/// registered builtin (unknown names yield `None`, never a
/// pass-through). Dotted names with any other prefix — including
/// method-style callees such as `"x.abs"` — yield `None`; use
/// `wgsl_method_name` for those. Pure string logic (the same
/// `std`/`d` prefix stripping `wgsl.mbt` lowering performs today).
pub fn wgsl_builtin_name(source_name : String) -> String? {
  let parts : Array[String] = source_name
    .split(".")
    .map(v => v.to_owned())
    .collect()
  let bare = match parts.length() {
    1 => parts[0]
    2 =>
      if parts[0] == "std" || parts[0] == "d" {
        parts[1]
      } else {
        return None
      }
    _ => return None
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
/// (`"x.abs"` — the last dotted segment is the method). Only the
/// method forms with a direct WGSL counterpart map:
/// `abs`, `floor`, `fract`, `min`, `max`, `clamp`, `mix`, `sqrt`,
/// `length`, `normalize`, `dot`, `cross`. Anything else (including
/// TypeGPU-only vector extensions such as `add`/`mul`/`sub`, which
/// WGSL spells with operators) yields `None`.
pub fn wgsl_method_name(method_name : String) -> String? {
  let parts : Array[String] = method_name
    .split(".")
    .map(v => v.to_owned())
    .collect()
  let bare = match parts.length() {
    0 => return None
    _ => parts[parts.length() - 1]
  }
  match bare {
    "abs" => Some("abs")
    "floor" => Some("floor")
    "fract" => Some("fract")
    "min" => Some("min")
    "max" => Some("max")
    "clamp" => Some("clamp")
    "mix" => Some("mix")
    "sqrt" => Some("sqrt")
    "length" => Some("length")
    "normalize" => Some("normalize")
    "dot" => Some("dot")
    "cross" => Some("cross")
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
  [
    "vec2f",
    "vec3f",
    "vec4f",
    "vec2i",
    "vec3i",
    "vec4i",
    "vec2u",
    "vec3u",
    "vec4u",
    "vec2b",
    "vec3b",
    "vec4b",
    "mat2x2f",
    "mat2x3f",
    "mat2x4f",
    "mat3x2f",
    "mat3x3f",
    "mat3x4f",
    "mat4x2f",
    "mat4x3f",
    "mat4x4f",
    "array",
  ].contains(name)
}
