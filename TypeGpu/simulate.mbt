///|
/// CPU `simulate`: a tree-walking interpreter for `GpuFn` bodies,
/// the MoonBit analogue of upstream TypeGPU's
/// `tgpu['~unstable'].simulate`. It executes a shader function on
/// the host with plain values so authored shader logic (loops,
/// branches, vector math) can be unit-tested without a GPU.
///
/// ## Values
/// `SimValue` has one variant per numeric family:
/// - `Scalar(Double)` — an `f32`, held (and computed) in `Double`.
/// - `Int(Int32)` / `UInt(UInt32)` — `i32` / `u32` scalars.
/// - `Bool(Bool)`.
/// - `VecF(VecI/VecU)` — fixed-length vectors of the three numeric
///   families. Local arrays and `ObjectLit`s are represented as
///   these vectors (see below).
///
/// Conversions follow simplified WGSL rules: in binary operations
/// float dominates (`f32` wins); otherwise unsigned wins over
/// signed. Exact values are never silently rounded through
/// `Double` when both operands are integers (integer arithmetic
/// runs in `Int64` and truncates to 32 bits on rebuild).
///
/// ## Errors
/// `simulate` has no `Result` channel: unsupported constructs,
/// type/shape mismatches, unbound variables, arity mismatches and
/// fuel exhaustion `abort` with a `"simulate: ..."` message (the
/// same programmer-error style as `schema.mbt`'s `pack`). Tests
/// therefore cover happy paths only.
///
/// ## Supported subset (v1)
/// - Statements: blocks, `let`/`var` (scope is one flat mutable
///   environment; `let` mutability is not enforced), assignment
///   (`=` and compound `+= -= *= /= %= &= |= ^= <<= >>=`),
///   expression statements, `return` (bare `return` and falling
///   off the end yield the return-type zero, or `Scalar(0.0)` for
///   void functions), `if`, `for`, `for-of` over vectors,
///   `break`/`continue`, `switch` (first matching case, `None`
///   case is the default; no fallthrough, matching WGSL), and
///   postfix `++`/`--`.
/// - Expressions: numeric/bool literals, variables (locals, then
///   the `externals~` map, then comptime `GpuFn` externals),
///   arithmetic/bitwise/comparison/logical operators, ternary,
///   swizzle members (`.x/.y/.z/.w`, `.r/.g/.b/.a`, `.s/.t/.p/.q`,
///   single- and multi-component), indexing into vectors (a
///   `Str` index is treated as a swizzle name), array literals,
///   and object literals (2/3/4 fields become `VecF` of length
///   2/3/4, mirroring WGSL lowering; named non-swizzle field
///   access aborts).
/// - Calls: scalar conversions (`f32`/`i32`/`u32`/`bool`), vector
///   constructors (`vecNf`/`vecNi`/`vecNu`, with splat for a
///   single scalar argument and flattening composition such as
///   `vec4f(vec3f, w)`), `array(...)`, and the CPU builtin table
///   in `dispatch_builtin` (gated on `builtin_sig`/`wgsl_method_name`
///   from `builtins.mbt`; `std.`/`d.` prefixes and method-style
///   callees like `"x.abs"` are normalized the same way `wgsl.mbt`
///   lowering normalizes them).
/// - Comparisons are scalar-only in v1, except whole-vector
///   `==`/`!=` (same length and components). Vector `<` etc.
///   abort. `??` evaluates only its left operand (mirroring
///   lowering, where coalesce degrades to the left operand).
///   `&&`/`||` short-circuit and return `Bool`.
/// - Assignments to a whole variable, a single-component swizzle
///   (`.x = ...`), an index, or a `"$"` member of an external in
///   the `externals~` map (which is updated in place).
///
/// ## CPU builtin coverage
/// Implemented whenever the registry (`all_builtins`) lists them:
/// the transcendental set (`sin cos tan asin acos atan atan2 sinh
/// cosh tanh asinh acosh atanh exp exp2 log log2`), roots and
/// misc float (`sqrt inversesqrt pow ldexp fma quantizeToF16
/// saturate`), component-wise (`abs ceil floor fract round trunc
/// sign min max clamp mix step smoothstep radians degrees`),
/// geometric (`length distance normalize dot cross reflect
/// refract faceforward`), selection/logic (`select all any eq ne
/// lt le gt ge not or and`), operator rows (`add sub mul div mod
/// neg intdiv bitShiftLeft bitShiftRight`), integer bit functions
/// (`countLeadingZeros countTrailingZeros countOneBits
/// firstLeadingBit firstTrailingBit reverseBits extractBits
/// insertBits dot4U8Packed dot4I8Packed`), packing
/// (`pack4xU8* pack4xI8* pack4x8snorm/unorm pack2x16snorm/unorm`
/// and the `unpack*` inverses; the `f16` pair aborts),
/// `arrayLength`, `copy`, and the three fixed `bitcast*` aliases.
/// Matrix constructors/helpers (`matN*`, `identityN`, `translation4`,
/// `scaling4`, `rotation*4`, `translate4`/`scale4`/`rotate*4`) and
/// matrix arithmetic are also implemented on flat column-major
/// `MatF` values. `round` is round-to-nearest, ties-to-even
/// (WGSL `round`) and float `~x` is `f32(~(i32(x)))`, both
/// mirroring WGSL/TS semantics. Transcendentals delegate to
/// `moonbitlang/core/math` (`@libm`, imported in
/// `TypeGpu/moon.pkg`).
///
/// ## Out of scope (v1) — all abort with a clear message
/// Texture ops, atomics, subgroup/quad ops,
/// derivatives (`dpdx`…), barriers, `discard`, storage buffers,
/// `frexp`/`modf` on vector operands (their struct returns have
/// no `SimValue` representation for vectors; scalar member access
/// `frexp(x).mantissa/.exp` and `modf(x).fract/.whole` is
/// supported), calls to host `FnRef`
/// externals that are not also in the `externals~` map, string
/// literals as values, and vector conditions.
///
/// `fuel~` is a step budget: every statement and every loop
/// iteration consumes one step; exhaustion aborts.

///|
#derive(Eq, Debug)
pub(all) enum SimValue {
  Scalar(Double)
  Int(Int32)
  UInt(UInt32)
  Bool(Bool)
  VecF(Array[Double])
  VecI(Array[Int32])
  VecU(Array[UInt32])
  /// Boolean vector produced by vector comparisons and `vec2b`/`vec3b`/`vec4b`.
  VecB(Array[Bool])
  /// f32 matrix, column-major flat components: (cols, rows, comps).
  MatF(Int32, Int32, Array[Double])
  /// Struct value mapping field names to field values.
  Struct(Map[String, SimValue])
  /// Homogeneous element sequence for struct/vector/bool arrays.
  Elems(Array[SimValue])
  /// 2D RGBA f32 texture buffer for `textureDimensions`/`textureLoad`/`textureStore`.
  TextureData(Int32, Int32, Array[Double])
}

///|
#derive(Eq)
priv enum SimKind {
  F32K
  I32K
  U32K
}

///|
priv enum SimFlow {
  Normal
  Break
  Continue
  Return(SimValue)
  Discarded
}

///|
priv struct Sim {
  func : GpuFn
  env : Map[String, SimValue]
  undo_names : Array[String]
  undo_prev : Array[SimValue?]
  externals : Map[String, SimValue]
  siblings : Map[String, GpuFn]
  struct_defs : Map[String, Array[(String, WgslType)]]
  module_env : Map[String, SimValue]
  fuel : Ref[Int32]
  discarded : Ref[Bool]
}

///|
fn sim_deep_copy(v : SimValue) -> SimValue {
  match v {
    Scalar(_) | Int(_) | UInt(_) | Bool(_) => v
    VecF(a) => VecF(a.copy())
    VecI(a) => VecI(a.copy())
    VecU(a) => VecU(a.copy())
    VecB(a) => VecB(a.copy())
    MatF(c, r, a) => MatF(c, r, a.copy())
    Struct(fields) => {
      let copy_fields : Map[String, SimValue] = Map(
        [],
        capacity=fields.length(),
      )
      for k, fv in fields {
        copy_fields[k] = sim_deep_copy(fv)
      }
      Struct(copy_fields)
    }
    Elems(arr) => {
      let copy_arr : Array[SimValue] = Array(capacity=arr.length())
      for item in arr {
        copy_arr.push(sim_deep_copy(item))
      }
      Elems(copy_arr)
    }
    TextureData(w, h, data) => TextureData(w, h, data.copy())
  }
}

///|
fn collect_struct_defs_ty(
  ty : WgslType,
  out : Map[String, Array[(String, WgslType)]],
) -> Unit {
  match ty {
    Struct(name, fields) => {
      match out.get(name) {
        Some(prev) =>
          if prev != fields {
            abort("simulate: conflicting definitions for struct '" + name + "'")
          }
        None => out[name] = fields.copy()
      }
      for fl in fields {
        collect_struct_defs_ty(fl.1, out)
      }
    }
    ArrayOf(inner) | Ptr(_, inner) => collect_struct_defs_ty(inner, out)
    _ => ()
  }
}

///|
fn collect_struct_defs_fn(
  f : GpuFn,
  out : Map[String, Array[(String, WgslType)]],
  visited : Map[String, Bool],
) -> Unit {
  if visited.contains(f.name) {
    return
  }
  visited[f.name] = true
  for p in f.params {
    collect_struct_defs_ty(p.ty, out)
  }
  match f.ret {
    Some(r) => collect_struct_defs_ty(r, out)
    None => ()
  }
  for rf in f.ret_fields {
    collect_struct_defs_ty(rf.ty, out)
  }
  for s in f.storage {
    collect_struct_defs_ty(s.1, out)
  }
  for b in f.bindings {
    match b.kind {
      Uniform(ty)
      | StorageRead(ty)
      | StorageReadWrite(ty)
      | StorageStruct(ty) => collect_struct_defs_ty(ty, out)
      _ => ()
    }
  }
  for mv in f.module_vars {
    match mv {
      Const(_, ty, _) | Private(_, ty, _) | Workgroup(_, ty) =>
        collect_struct_defs_ty(ty, out)
    }
  }
  for dep in f.deps {
    collect_struct_defs_fn(dep, out, visited)
  }
}

///|
fn register_fn_deps(
  f : GpuFn,
  siblings : Map[String, GpuFn],
  visited : Map[String, Bool],
  order : Array[GpuFn],
) -> Unit {
  for dep in f.deps {
    if !visited.contains(dep.name) {
      visited[dep.name] = true
      if !siblings.contains(dep.name) {
        siblings[dep.name] = dep
      }
      register_fn_deps(dep, siblings, visited, order)
      order.push(dep)
    }
  }
}

///|
fn init_module_env(
  all_fns : Array[GpuFn],
  externals : Map[String, SimValue],
  siblings : Map[String, GpuFn],
  struct_defs : Map[String, Array[(String, WgslType)]],
  fuel : Ref[Int32],
) -> Map[String, SimValue] {
  let module_env : Map[String, SimValue] = Map([])
  let seen_vars : Map[String, ShaderVar] = Map([])
  for sf in all_fns {
    if !sf.module_vars.is_empty() {
      let init_sim : Sim = {
        func: sf,
        env: Map([]),
        undo_names: [],
        undo_prev: [],
        externals,
        siblings,
        struct_defs,
        module_env,
        fuel,
        discarded: { val: false, },
      }
      for mv in sf.module_vars {
        let name = match mv {
          Const(n, _, _) | Private(n, _, _) | Workgroup(n, _) => n
        }
        match seen_vars.get(name) {
          Some(prev) =>
            if prev != mv {
              abort("simulate: conflicting module_var '" + name + "'")
            }
          None => {
            seen_vars[name] = mv
            match mv {
              Const(n, ty, init) => {
                let v = eval_expr(init_sim, init)
                module_env[n] = sim_deep_copy(
                  coerce_to_type(v, ty, "const '" + n + "'"),
                )
              }
              Private(n, ty, init_opt) =>
                match init_opt {
                  Some(init) => {
                    let v = eval_expr(init_sim, init)
                    module_env[n] = sim_deep_copy(
                      coerce_to_type(v, ty, "private '" + n + "'"),
                    )
                  }
                  None => module_env[n] = zero_of(ty)
                }
              Workgroup(n, ty) => module_env[n] = zero_of(ty)
            }
          }
        }
      }
    }
  }
  module_env
}

///|
/// Execute `f` on the CPU with `args` bound to its parameters
/// (coerced to each parameter's declared `WgslType`). `externals~`
/// supplies host values readable (and `"$"`-writable) by name;
/// it wins over the function's comptime externals. `fuel~` caps
/// executed statements plus loop iterations.
pub fn simulate(
  f : GpuFn,
  args : Array[SimValue],
  externals~ : Map[String, SimValue] = Map([]),
  fuel~ : Int32 = 100000,
) -> SimValue {
  let siblings : Map[String, GpuFn] = Map([])
  let all_fns : Array[GpuFn] = []
  if !f.deps.is_empty() {
    let dep_vis : Map[String, Bool] = Map([])
    dep_vis[f.name] = true
    register_fn_deps(f, siblings, dep_vis, all_fns)
  }
  all_fns.push(f)
  let struct_defs : Map[String, Array[(String, WgslType)]] = Map([])
  let st_vis : Map[String, Bool] = Map([])
  collect_struct_defs_fn(f, struct_defs, st_vis)
  let fuel_ref = Ref(fuel)
  let module_env = init_module_env(
    all_fns, externals, siblings, struct_defs, fuel_ref,
  )
  run_simulate(f, args, externals, siblings, struct_defs, module_env, fuel_ref)
}

///|
/// Execute one entry fn of a multi-fn module on the CPU: calls
/// to sibling fns (by bare name) resolve to those fns (sharing
/// the host `externals~` map and the `fuel~` budget), mirroring
/// `lower_module`'s sibling visibility. `entry` selects the fn
/// by its declared name.
pub fn simulate_module(
  fns : Array[GpuFn],
  entry : String,
  args : Array[SimValue],
  externals~ : Map[String, SimValue] = Map([]),
  fuel~ : Int32 = 100000,
) -> SimValue {
  let siblings : Map[String, GpuFn] = Map([])
  let dep_vis : Map[String, Bool] = Map([])
  let all_fns : Array[GpuFn] = []
  for sib in fns {
    siblings[sib.name] = sib
    dep_vis[sib.name] = true
  }
  for sib in fns {
    if !sib.deps.is_empty() {
      register_fn_deps(sib, siblings, dep_vis, all_fns)
    }
    all_fns.push(sib)
  }
  let struct_defs : Map[String, Array[(String, WgslType)]] = Map([])
  let st_vis : Map[String, Bool] = Map([])
  for _, sib in siblings {
    collect_struct_defs_fn(sib, struct_defs, st_vis)
  }
  let fuel_ref = Ref(fuel)
  let module_env = init_module_env(
    all_fns, externals, siblings, struct_defs, fuel_ref,
  )
  match siblings.get(entry) {
    Some(f) =>
      run_simulate(
        f, args, externals, siblings, struct_defs, module_env, fuel_ref,
      )
    None => abort("simulate_module: no fn named '" + entry + "' in module")
  }
}

///|
fn run_simulate(
  f : GpuFn,
  args : Array[SimValue],
  externals : Map[String, SimValue],
  siblings : Map[String, GpuFn],
  struct_defs : Map[String, Array[(String, WgslType)]],
  module_env : Map[String, SimValue],
  fuel : Ref[Int32],
  discarded~ : Ref[Bool] = { val: false, },
) -> SimValue {
  if args.length() != f.params.length() {
    abort(
      "simulate: '\{f.name}' expects \{f.params.length()} args, got \{args.length()}",
    )
  }
  let env : Map[String, SimValue] = Map([])
  let sim : Sim = {
    func: f,
    env,
    undo_names: [],
    undo_prev: [],
    externals,
    siblings,
    struct_defs,
    module_env,
    fuel,
    discarded,
  }
  for i in 0..<f.params.length() {
    let p = f.params[i]
    env[p.name] = sim_deep_copy(
      coerce_to_type(args[i], p.ty, "param '" + p.name + "'"),
    )
  }
  // Mirror wgsl.mbt's effective-return logic: tail-evaluate when
  // `ret` is annotated, or when `ret` is `None` but the body
  // effectively returns a value (contains a `return <expr>`).
  let flow = if f.ret is Some(_) || stmt_returns_value(f.body) {
    eval_tail_block(sim, f.body)
  } else {
    exec_stmt(sim, f.body)
  }
  match flow {
    Discarded => Bool(false)
    Return(v) =>
      if sim.discarded.val {
        Bool(false)
      } else {
        match f.ret {
          Some(ty) => coerce_to_type(v, ty, "return value")
          None => v
        }
      }
    _ =>
      if sim.discarded.val {
        Bool(false)
      } else {
        match f.ret {
          Some(ty) => zero_of(ty)
          None => Scalar(0.0)
        }
      }
  }
}

///|
/// Minimal analogue of wgsl.mbt's `first_return_type`: whether a
/// statement contains a `return <value>` (following block/if/for/
/// for-of/switch nesting). Used to tail-evaluate arrow-style
/// `GpuFn`s whose `ret` is `None`.
fn stmt_returns_value(stmt : Stmt) -> Bool {
  match stmt {
    Return(Some(_)) => true
    Block(stmts) => {
      let mut found = false
      for s in stmts {
        if stmt_returns_value(s) {
          found = true
        }
      }
      found
    }
    If(_, a, b) =>
      stmt_returns_value(a) ||
      (match b {
        Some(bb) => stmt_returns_value(bb)
        None => false
      })
    For(_, _, _, body) => stmt_returns_value(body)
    ForOf(_, _, _, body) => stmt_returns_value(body)
    While(_, body) => stmt_returns_value(body)
    Switch(_, cases) => {
      let mut found = false
      for (_, body) in cases {
        if stmt_returns_value(body) {
          found = true
        }
      }
      found
    }
    _ => false
  }
}

// ---------------------------------------------------------------------------
// Fuel, truthiness, conversions
// ---------------------------------------------------------------------------

///|
fn burn(sim : Sim) -> Unit {
  if sim.fuel.val <= 0 {
    abort("simulate: fuel exhausted (step budget exceeded)")
  }
  sim.fuel.val = sim.fuel.val - 1
}

///|
fn truthy(v : SimValue) -> Bool {
  match v {
    Bool(b) => b
    Scalar(x) => x != 0.0
    Int(x) => x != 0
    UInt(x) => x != 0U
    _ => abort("simulate: vector condition unsupported in simulate v1")
  }
}

///|
fn kind_of(v : SimValue, ctx : String) -> SimKind {
  match v {
    MatF(_, _, _) => F32K
    Scalar(_) | VecF(_) => F32K
    Int(_) | VecI(_) => I32K
    UInt(_) | VecU(_) => U32K
    Bool(_) | VecB(_) =>
      abort("simulate: Bool/VecB used as number (" + ctx + ")")
    Struct(_) | Elems(_) | TextureData(_, _, _) =>
      abort("simulate: non-numeric value used as number (" + ctx + ")")
  }
}

///|
fn sim_is_vec(v : SimValue) -> Bool {
  // Named distinctly from wgsl.mbt's `is_vec(WgslType)` (same package).
  match v {
    VecF(_) | VecI(_) | VecU(_) => true
    _ => false
  }
}

///|
fn shape_of(v : SimValue) -> Int32 {
  match v {
    Scalar(_) | Int(_) | UInt(_) | Bool(_) => 1
    MatF(cols, rows, _) => cols * rows
    VecF(a) => a.length()
    VecI(a) => a.length()
    VecU(a) => a.length()
    VecB(a) => a.length()
    Struct(fields) => fields.length()
    Elems(arr) => arr.length()
    TextureData(_, _, data) => data.length()
  }
}

///|
fn to_double(v : SimValue, ctx : String) -> Double {
  match v {
    Scalar(x) => x
    Int(x) => x.to_int64().to_double()
    UInt(x) => x.to_int64().to_double()
    _ => abort("simulate: expected scalar number (" + ctx + ")")
  }
}

///|
fn double_to_i32_sat(x : Double) -> Int32 {
  if x != x {
    0
  } else if x >= 2147483647.0 {
    2147483647
  } else if x <= -2147483648.0 {
    -2147483648
  } else {
    x.to_int()
  }
}

///|
fn double_to_u32_sat(x : Double) -> UInt32 {
  if x != x || x <= 0.0 {
    0U
  } else if x >= 4294967295.0 {
    0xFFFF_FFFFU
  } else {
    x.to_int64().to_uint()
  }
}

///|
fn to_int32(v : SimValue, ctx : String) -> Int32 {
  match v {
    Int(x) => x
    UInt(x) => x.reinterpret_as_int()
    Scalar(x) => double_to_i32_sat(x)
    _ => abort("simulate: expected scalar integer (" + ctx + ")")
  }
}

///|
fn to_uint32(v : SimValue, ctx : String) -> UInt32 {
  match v {
    UInt(x) => x
    Int(x) => x.reinterpret_as_uint()
    Scalar(x) => double_to_u32_sat(x)
    _ => abort("simulate: expected scalar unsigned (" + ctx + ")")
  }
}

///|
fn comps_of(v : SimValue, ctx : String) -> Array[Double] {
  match v {
    Scalar(x) => [x]
    Int(x) => [x.to_int64().to_double()]
    UInt(x) => [x.to_int64().to_double()]
    VecF(a) => a.copy()
    VecI(a) => a.map(x => x.to_int64().to_double())
    VecU(a) => a.map(x => x.to_int64().to_double())
    MatF(_, _, a) => a.copy()
    Bool(_) | VecB(_) =>
      abort("simulate: Bool/VecB used as number (" + ctx + ")")
    Struct(_) | Elems(_) | TextureData(_, _, _) =>
      abort("simulate: non-numeric value used as components (" + ctx + ")")
  }
}

///|
fn comps_i64(v : SimValue, ctx : String) -> Array[Int64] {
  match v {
    MatF(_, _, _) =>
      abort("simulate: matrix used as integer components (" + ctx + ")")
    Scalar(x) => [x.to_int64()]
    Int(x) => [x.to_int64()]
    UInt(x) => [x.to_int64()]
    VecF(a) => a.map(x => x.to_int64())
    VecI(a) => a.map(x => x.to_int64())
    VecU(a) => a.map(x => x.to_int64())
    Bool(_) | VecB(_) =>
      abort("simulate: Bool/VecB used as number (" + ctx + ")")
    Struct(_) | Elems(_) | TextureData(_, _, _) =>
      abort(
        "simulate: non-numeric value used as integer components (" + ctx + ")",
      )
  }
}

///|
fn rebuild(kind : SimKind, vec : Bool, comps : Array[Double]) -> SimValue {
  match kind {
    F32K => if vec { VecF(comps) } else { Scalar(comps[0]) }
    I32K =>
      if vec {
        VecI(comps.map(c => double_to_i32_sat(c)))
      } else {
        Int(double_to_i32_sat(comps[0]))
      }
    U32K =>
      if vec {
        VecU(comps.map(c => double_to_u32_sat(c)))
      } else {
        UInt(double_to_u32_sat(comps[0]))
      }
  }
}

///|
fn promote_kind(a : SimKind, b : SimKind) -> SimKind {
  match (a, b) {
    (F32K, _) | (_, F32K) => F32K
    (U32K, _) | (_, U32K) => U32K
    _ => I32K
  }
}

///|
fn broadcast_len(la : Int32, lb : Int32, ctx : String) -> Int32 {
  if la == lb {
    la
  } else if la == 1 {
    lb
  } else if lb == 1 {
    la
  } else {
    abort("simulate: shape mismatch (" + ctx + ")")
  }
}

///|
fn map1(v : SimValue, f : (Double) -> Double, ctx : String) -> SimValue {
  match v {
    Scalar(x) => Scalar(f(x))
    VecF(a) => {
      let n = a.length()
      let out : Array[Double] = Array(capacity=n)
      for i in 0..<n {
        out.push(f(a[i]))
      }
      VecF(out)
    }
    _ => {
      let kind = kind_of(v, ctx)
      rebuild(kind, sim_is_vec(v), comps_of(v, ctx).map(f))
    }
  }
}

///|
fn map2(
  a : SimValue,
  b : SimValue,
  f : (Double, Double) -> Double,
  ctx : String,
) -> SimValue {
  match (a, b) {
    (Scalar(x), Scalar(y)) => return Scalar(f(x, y))
    (Scalar(x), Int(y)) => return Scalar(f(x, y.to_int64().to_double()))
    (Int(x), Scalar(y)) => return Scalar(f(x.to_int64().to_double(), y))
    (Scalar(x), UInt(y)) => return Scalar(f(x, y.to_int64().to_double()))
    (UInt(x), Scalar(y)) => return Scalar(f(x.to_int64().to_double(), y))
    (VecF(va), VecF(vb)) =>
      if va.length() == vb.length() {
        let n = va.length()
        let out : Array[Double] = Array(capacity=n)
        for i in 0..<n {
          out.push(f(va[i], vb[i]))
        }
        return VecF(out)
      }
    (VecF(va), Scalar(y)) => {
      let n = va.length()
      let out : Array[Double] = Array(capacity=n)
      for i in 0..<n {
        out.push(f(va[i], y))
      }
      return VecF(out)
    }
    (Scalar(x), VecF(vb)) => {
      let n = vb.length()
      let out : Array[Double] = Array(capacity=n)
      for i in 0..<n {
        out.push(f(x, vb[i]))
      }
      return VecF(out)
    }
    _ => ()
  }
  let kind = promote_kind(kind_of(a, ctx), kind_of(b, ctx))
  let ca = comps_of(a, ctx)
  let cb = comps_of(b, ctx)
  let n = broadcast_len(ca.length(), cb.length(), ctx)
  let out : Array[Double] = Array(capacity=n)
  for i in 0..<n {
    out.push(f(ca[i % ca.length()], cb[i % cb.length()]))
  }
  rebuild(kind, sim_is_vec(a) || sim_is_vec(b), out)
}

///|
fn map3(
  a : SimValue,
  b : SimValue,
  c : SimValue,
  f : (Double, Double, Double) -> Double,
  ctx : String,
) -> SimValue {
  match (a, b, c) {
    (Scalar(x), Scalar(y), Scalar(z)) => return Scalar(f(x, y, z))
    (VecF(va), VecF(vb), VecF(vc)) =>
      if va.length() == vb.length() && va.length() == vc.length() {
        let n = va.length()
        let out : Array[Double] = Array(capacity=n)
        for i in 0..<n {
          out.push(f(va[i], vb[i], vc[i]))
        }
        return VecF(out)
      }
    (VecF(va), VecF(vb), Scalar(z)) =>
      if va.length() == vb.length() {
        let n = va.length()
        let out : Array[Double] = Array(capacity=n)
        for i in 0..<n {
          out.push(f(va[i], vb[i], z))
        }
        return VecF(out)
      }
    (VecF(va), Scalar(y), Scalar(z)) => {
      let n = va.length()
      let out : Array[Double] = Array(capacity=n)
      for i in 0..<n {
        out.push(f(va[i], y, z))
      }
      return VecF(out)
    }
    _ => ()
  }
  let kind = promote_kind(
    promote_kind(kind_of(a, ctx), kind_of(b, ctx)),
    kind_of(c, ctx),
  )
  let ca = comps_of(a, ctx)
  let cb = comps_of(b, ctx)
  let cc = comps_of(c, ctx)
  let n = broadcast_len(
    broadcast_len(ca.length(), cb.length(), ctx),
    cc.length(),
    ctx,
  )
  let out : Array[Double] = Array(capacity=n)
  for i in 0..<n {
    out.push(f(ca[i % ca.length()], cb[i % cb.length()], cc[i % cc.length()]))
  }
  rebuild(kind, sim_is_vec(a) || sim_is_vec(b) || sim_is_vec(c), out)
}

///|

///|
/// Reinterpret signed integer components as their u32 bit patterns
/// (WGSL promotion of i32 to u32 is a bit reinterpretation, not a
/// numeric conversion: -1 becomes 4294967295).
fn to_u32_value(v : SimValue) -> SimValue {
  match v {
    Int(x) => UInt(x.reinterpret_as_uint())
    VecI(a) => VecU(a.map(x => x.reinterpret_as_uint()))
    other => other
  }
}

///|
/// Rebuild an integer SimValue from Int64 lanes without passing
/// through Double (which loses low bits above 2^53, corrupting
/// u32 products like 0xFFFFFFFF * 0xFFFFFFFF).
fn rebuild_i64(kind : SimKind, vec : Bool, comps : Array[Int64]) -> SimValue {
  match kind {
    U32K =>
      if vec {
        VecU(comps.map(c => c.to_uint()))
      } else {
        UInt(comps[0].to_uint())
      }
    I32K =>
      if vec {
        VecI(comps.map(c => c.to_int()))
      } else {
        Int(comps[0].to_int())
      }
    F32K => abort("simulate: rebuild_i64 with float kind")
  }
}

///|
fn map3_i64(
  a : SimValue,
  b : SimValue,
  c : SimValue,
  kind : SimKind,
  f : (Int64, Int64, Int64) -> Int64,
  ctx : String,
) -> SimValue {
  match (kind, a, b, c) {
    (I32K, Int(x), Int(y), Int(z)) =>
      return Int(f(x.to_int64(), y.to_int64(), z.to_int64()).to_int())
    (U32K, UInt(x), UInt(y), UInt(z)) =>
      return UInt(f(x.to_int64(), y.to_int64(), z.to_int64()).to_uint())
    _ => ()
  }
  let (a2, b2, c2) = if kind == U32K {
    (to_u32_value(a), to_u32_value(b), to_u32_value(c))
  } else {
    (a, b, c)
  }
  let ca = comps_i64(a2, ctx)
  let cb = comps_i64(b2, ctx)
  let cc = comps_i64(c2, ctx)
  let n = broadcast_len(
    broadcast_len(ca.length(), cb.length(), ctx),
    cc.length(),
    ctx,
  )
  let out : Array[Int64] = Array(capacity=n)
  for i in 0..<n {
    out.push(f(ca[i % ca.length()], cb[i % cb.length()], cc[i % cc.length()]))
  }
  rebuild_i64(kind, sim_is_vec(a) || sim_is_vec(b) || sim_is_vec(c), out)
}

///|
fn map2_i64(
  a : SimValue,
  b : SimValue,
  kind : SimKind,
  f : (Int64, Int64) -> Int64,
  ctx : String,
) -> SimValue {
  match (kind, a, b) {
    (I32K, Int(x), Int(y)) => return Int(f(x.to_int64(), y.to_int64()).to_int())
    (U32K, UInt(x), UInt(y)) =>
      return UInt(f(x.to_int64(), y.to_int64()).to_uint())
    (U32K, Int(x), UInt(y)) =>
      return UInt(f(x.reinterpret_as_uint().to_int64(), y.to_int64()).to_uint())
    (U32K, UInt(x), Int(y)) =>
      return UInt(f(x.to_int64(), y.reinterpret_as_uint().to_int64()).to_uint())
    (U32K, Int(x), Int(y)) =>
      return UInt(
        f(
          x.reinterpret_as_uint().to_int64(),
          y.reinterpret_as_uint().to_int64(),
        ).to_uint(),
      )
    (I32K, Int(x), UInt(y)) =>
      return Int(f(x.to_int64(), y.to_int64()).to_int())
    (I32K, UInt(x), Int(y)) =>
      return Int(f(x.to_int64(), y.to_int64()).to_int())
    _ => ()
  }
  let (a2, b2) = if kind == U32K {
    (to_u32_value(a), to_u32_value(b))
  } else {
    (a, b)
  }
  let ca = comps_i64(a2, ctx)
  let cb = comps_i64(b2, ctx)
  let n = broadcast_len(ca.length(), cb.length(), ctx)
  let out : Array[Int64] = Array(capacity=n)
  for i in 0..<n {
    out.push(f(ca[i % ca.length()], cb[i % cb.length()]))
  }
  rebuild_i64(kind, sim_is_vec(a) || sim_is_vec(b), out)
}

///|
fn coerce_to_type(v : SimValue, ty : WgslType, ctx : String) -> SimValue {
  match ty {
    F32 => Scalar(to_double(v, ctx))
    I32 => Int(to_int32(v, ctx))
    U32 => UInt(to_uint32(v, ctx))
    Bool => Bool(truthy(v))
    Vec2f => vec_of_len(v, 2, F32K, ctx)
    Vec3f => vec_of_len(v, 3, F32K, ctx)
    Vec4f => vec_of_len(v, 4, F32K, ctx)
    Vec2i => vec_of_len(v, 2, I32K, ctx)
    Vec3i => vec_of_len(v, 3, I32K, ctx)
    Vec4i => vec_of_len(v, 4, I32K, ctx)
    Vec2u => vec_of_len(v, 2, U32K, ctx)
    Vec3u => vec_of_len(v, 3, U32K, ctx)
    Vec4u => vec_of_len(v, 4, U32K, ctx)
    Vec2b => vecb_of_len(v, 2, ctx)
    Vec3b => vecb_of_len(v, 3, ctx)
    Vec4b => vecb_of_len(v, 4, ctx)
    AtomicU32 => UInt(to_uint32(v, ctx))
    AtomicI32 => Int(to_int32(v, ctx))
    AtomicVec2u => vec_of_len(v, 2, U32K, ctx)
    Mat2x2f => mat_of_len(v, 2, 2, ctx)
    Mat3x3f => mat_of_len(v, 3, 3, ctx)
    Mat4f => mat_of_len(v, 4, 4, ctx)
    ArrayOf(elem) =>
      match elem {
        F32 =>
          match v {
            Elems(arr) => VecF(arr.map(x => to_double(x, ctx)))
            _ => rebuild(F32K, true, comps_of(v, ctx))
          }
        I32 =>
          match v {
            Elems(arr) => VecI(arr.map(x => to_int32(x, ctx)))
            _ => rebuild(I32K, true, comps_of(v, ctx))
          }
        U32 =>
          match v {
            Elems(arr) => VecU(arr.map(x => to_uint32(x, ctx)))
            _ => rebuild(U32K, true, comps_of(v, ctx))
          }
        _ =>
          match v {
            Elems(arr) => Elems(arr.map(x => coerce_to_type(x, elem, ctx)))
            _ =>
              abort(
                "simulate: array element type unsupported in simulate v1 (" +
                ctx +
                ")",
              )
          }
      }
    Struct(name, fields) =>
      match v {
        Struct(m) => {
          let out : Map[String, SimValue] = Map([], capacity=fields.length())
          for fl in fields {
            let (fname, fty) = fl
            match m.get(fname) {
              Some(fv) =>
                out[fname] = coerce_to_type(fv, fty, ctx + "." + fname)
              None =>
                abort(
                  "simulate: struct '" +
                  name +
                  "' missing field '" +
                  fname +
                  "' (" +
                  ctx +
                  ")",
                )
            }
          }
          Struct(out)
        }
        _ => abort("simulate: expected struct '" + name + "' (" + ctx + ")")
      }
    Ptr(_, inner) => coerce_to_type(v, inner, ctx)
    _ => abort("simulate: unsupported WgslType in simulate v1 (" + ctx + ")")
  }
}

///|
fn splat_comps(first : Double, n : Int32) -> Array[Double] {
  let out : Array[Double] = []
  for _ in 0..<n {
    out.push(first)
  }
  out
}

///|
fn vec_of_len(
  v : SimValue,
  n : Int32,
  kind : SimKind,
  ctx : String,
) -> SimValue {
  let comps = comps_of(v, ctx)
  if comps.length() == n {
    rebuild(kind, true, comps)
  } else if comps.length() == 1 {
    rebuild(kind, true, splat_comps(comps[0], n))
  } else {
    abort("simulate: expected vec of length \{n} (" + ctx + ")")
  }
}

///|
fn zero_of(ty : WgslType) -> SimValue {
  match ty {
    F32 => Scalar(0.0)
    I32 => Int(0)
    U32 => UInt(0U)
    Bool => Bool(false)
    Vec2f => VecF([0.0, 0.0])
    Vec3f => VecF([0.0, 0.0, 0.0])
    Vec4f => VecF([0.0, 0.0, 0.0, 0.0])
    Vec2i => VecI([0, 0])
    Vec3i => VecI([0, 0, 0])
    Vec4i => VecI([0, 0, 0, 0])
    Vec2u => VecU([0U, 0U])
    Vec3u => VecU([0U, 0U, 0U])
    Vec4u => VecU([0U, 0U, 0U, 0U])
    Vec2b => VecB([false, false])
    Vec3b => VecB([false, false, false])
    Vec4b => VecB([false, false, false, false])
    AtomicU32 => UInt(0U)
    AtomicI32 => Int(0)
    AtomicVec2u => VecU([0U, 0U])
    Mat2x2f => mat_zeros(2, 2)
    Mat3x3f => mat_zeros(3, 3)
    Mat4f => mat_zeros(4, 4)
    ArrayOf(elem) =>
      match elem {
        F32 => VecF([])
        I32 => VecI([])
        U32 => VecU([])
        _ => Elems([])
      }
    Struct(_, fields) => {
      let out : Map[String, SimValue] = Map([], capacity=fields.length())
      for fl in fields {
        out[fl.0] = zero_of(fl.1)
      }
      Struct(out)
    }
    Ptr(_, inner) => zero_of(inner)
    _ => abort("simulate: unsupported WgslType in simulate v1")
  }
}

///|
fn vecb_of_len(v : SimValue, n : Int32, ctx : String) -> SimValue {
  match v {
    VecB(a) =>
      if a.length() == n {
        VecB(a)
      } else {
        abort("simulate: expected vec\{n}b (" + ctx + "), got \{a.length()}")
      }
    Bool(b) => VecB(Array::make(n, b))
    _ => abort("simulate: expected vec\{n}b or Bool (" + ctx + ")")
  }
}

///|
/// Convert `v` to the kind/shape of `template` (assignment `=`).
fn coerce_like(v : SimValue, template : SimValue) -> SimValue {
  match template {
    Bool(_) => Bool(truthy(v))
    VecB(bs) => vecb_of_len(v, bs.length(), "assignment")
    TextureData(_, _, _) =>
      match v {
        TextureData(_, _, _) => v
        _ => abort("simulate: assignment TextureData mismatch")
      }
    Struct(tmpl_fields) =>
      match v {
        Struct(m) => {
          let out : Map[String, SimValue] = Map(
            [],
            capacity=tmpl_fields.length(),
          )
          for k, tv in tmpl_fields {
            match m.get(k) {
              Some(nv) => out[k] = coerce_like(nv, tv)
              None =>
                abort("simulate: assignment struct missing field '" + k + "'")
            }
          }
          Struct(out)
        }
        _ => abort("simulate: assignment struct mismatch")
      }
    Elems(tmpl_arr) =>
      match v {
        Elems(arr) => {
          if arr.length() != tmpl_arr.length() {
            abort("simulate: assignment array length mismatch")
          }
          let out : Array[SimValue] = Array(capacity=arr.length())
          for i in 0..<arr.length() {
            out.push(coerce_like(arr[i], tmpl_arr[i]))
          }
          Elems(out)
        }
        _ => abort("simulate: assignment array mismatch")
      }
    _ => {
      let kind = kind_of(template, "assignment")
      let comps = comps_of(v, "assignment")
      let n = shape_of(template)
      if comps.length() == n {
        rebuild(kind, sim_is_vec(template), comps)
      } else if comps.length() == 1 {
        rebuild(kind, sim_is_vec(template), splat_comps(comps[0], n))
      } else {
        abort("simulate: assignment shape mismatch")
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Numeric literals
// ---------------------------------------------------------------------------

///|
fn hex_digit(c : Char) -> Int32 {
  match c {
    '0'..<='9' => c.to_int() - '0'.to_int()
    'a'..<='f' => c.to_int() - 'a'.to_int() + 10
    'A'..<='F' => c.to_int() - 'A'.to_int() + 10
    _ => abort("simulate: bad numeric literal")
  }
}

///|
fn parse_num(text : String) -> SimValue {
  let chars : Array[Char] = []
  for c in text {
    chars.push(c)
  }
  if chars.length() == 0 {
    abort("simulate: bad numeric literal ''")
  }
  let neg = chars[0] == '-'
  let start = if neg { 1 } else { 0 }
  let is_hex = chars.length() >= start + 2 &&
    chars[start] == '0' &&
    (chars[start + 1] == 'x' || chars[start + 1] == 'X')
  if is_hex {
    let mut v : Int64 = 0L
    let mut any = false
    let mut has_u = false
    let mut i = start + 2
    while i < chars.length() {
      let c = chars[i]
      if c == '_' {
        ()
      } else if c == 'u' || c == 'U' {
        has_u = true
      } else {
        v = v * 16L + hex_digit(c).to_int64()
        any = true
      }
      i += 1
    }
    if !any {
      abort("simulate: bad numeric literal '" + text + "'")
    }
    let signed = if neg { -v } else { v }
    if has_u {
      UInt(signed.to_uint())
    } else {
      Int(signed.to_int())
    }
  } else if text.contains(".") || text.contains("e") || text.contains("E") {
    // Float literal: strip `_` separators and a trailing f/F suffix,
    // then defer to the core parser (which handles the sign).
    let b = StringBuilder()
    let mut end = chars.length()
    while end > 0 {
      let c = chars[end - 1]
      if c == 'f' || c == 'F' {
        end -= 1
      } else {
        break
      }
    }
    let mut i = 0
    while i < end {
      if chars[i] != '_' {
        b.write_char(chars[i])
      }
      i += 1
    }
    let cleaned = b.to_string()
    let v = @string.parse_double(cleaned) catch {
      _ => abort("simulate: bad numeric literal '" + text + "'")
    }
    Scalar(v)
  } else {
    let mut v : Int64 = 0L
    let mut any = false
    let mut has_u = false
    let mut i = start
    while i < chars.length() {
      let c = chars[i]
      if c == '_' {
        ()
      } else if c == 'u' || c == 'U' {
        has_u = true
      } else if c >= '0' && c <= '9' {
        v = v * 10L + (c.to_int() - '0'.to_int()).to_int64()
        any = true
      } else {
        abort("simulate: bad numeric literal '" + text + "'")
      }
      i += 1
    }
    if !any {
      abort("simulate: bad numeric literal '" + text + "'")
    }
    let signed = if neg { -v } else { v }
    if has_u {
      UInt(signed.to_uint())
    } else {
      Int(signed.to_int())
    }
  }
}

// ---------------------------------------------------------------------------
// Operators
// ---------------------------------------------------------------------------

///|
fn arith(op : BinOp, a : SimValue, b : SimValue) -> SimValue {
  match (a, b) {
    (Scalar(x), Scalar(y)) =>
      return Scalar(
        match op {
          Add => x + y
          Sub => x - y
          Mul => x * y
          Div => x / y
          Mod => if y == 0.0 { sim_nan() } else { x - (x / y).trunc() * y }
          _ => abort("simulate: arithmetic op on comparison")
        },
      )
    (Scalar(x), Int(y)) => {
      let yf = y.to_int64().to_double()
      return Scalar(
        match op {
          Add => x + yf
          Sub => x - yf
          Mul => x * yf
          Div => x / yf
          Mod => if yf == 0.0 { sim_nan() } else { x - (x / yf).trunc() * yf }
          _ => abort("simulate: arithmetic op on comparison")
        },
      )
    }
    (Int(x), Scalar(y)) => {
      let xf = x.to_int64().to_double()
      return Scalar(
        match op {
          Add => xf + y
          Sub => xf - y
          Mul => xf * y
          Div => xf / y
          Mod => if y == 0.0 { sim_nan() } else { xf - (xf / y).trunc() * y }
          _ => abort("simulate: arithmetic op on comparison")
        },
      )
    }
    (Int(x), Int(y)) => {
      let (xi, yi) = (x.to_int64(), y.to_int64())
      let r = match op {
        Add => xi + yi
        Sub => xi - yi
        Mul => xi * yi
        Div =>
          if yi == 0L {
            abort("simulate: integer division by zero")
          } else {
            xi / yi
          }
        Mod =>
          if yi == 0L {
            abort("simulate: integer division by zero")
          } else {
            xi % yi
          }
        _ => abort("simulate: arithmetic op on comparison")
      }
      return Int(r.to_int())
    }
    (UInt(x), UInt(y)) => {
      let (xu, yu) = (x.to_int64(), y.to_int64())
      let r = match op {
        Add => xu + yu
        Sub => xu - yu
        Mul => xu * yu
        Div =>
          if yu == 0L {
            abort("simulate: integer division by zero")
          } else {
            xu / yu
          }
        Mod =>
          if yu == 0L {
            abort("simulate: integer division by zero")
          } else {
            xu % yu
          }
        _ => abort("simulate: arithmetic op on comparison")
      }
      return UInt(r.to_uint())
    }
    _ => ()
  }
  if is_mat_value(a) || is_mat_value(b) {
    return mat_binop(op, a, b)
  }
  let ctx = "binary operator"
  let kind = promote_kind(kind_of(a, ctx), kind_of(b, ctx))
  if kind == F32K {
    map2(
      a,
      b,
      fn(x, y) {
        match op {
          Add => x + y
          Sub => x - y
          Mul => x * y
          Div => x / y
          Mod => if y == 0.0 { sim_nan() } else { x - (x / y).trunc() * y }
          _ => abort("simulate: arithmetic op on comparison")
        }
      },
      ctx,
    )
  } else {
    map2_i64(
      a,
      b,
      kind,
      fn(x, y) {
        match op {
          Add => x + y
          Sub => x - y
          Mul => x * y
          Div =>
            if y == 0L {
              abort("simulate: integer division by zero")
            } else {
              x / y
            }
          Mod =>
            if y == 0L {
              abort("simulate: integer division by zero")
            } else {
              x % y
            }
          _ => abort("simulate: arithmetic op on comparison")
        }
      },
      ctx,
    )
  }
}

///|
fn sim_not(v : SimValue) -> SimValue {
  match v {
    VecB(bs) => VecB(bs.map(b => !b))
    _ => Bool(!truthy(v))
  }
}

///|
fn neg_i32(x : Int32) -> Int32 {
  // WGSL i32 negation wraps: -INT_MIN == INT_MIN. Routing through
  // Double would saturate at INT_MAX via `to_int()`.
  if x.reinterpret_as_uint() == 0x80000000U {
    x
  } else {
    -x
  }
}

///|
fn sim_abs_value(v : SimValue) -> SimValue {
  match v {
    Int(x) => Int(if x < 0 { neg_i32(x) } else { x })
    VecI(a) => VecI(a.map(x => if x < 0 { neg_i32(x) } else { x }))
    UInt(x) => UInt(x)
    VecU(a) => VecU(a.copy())
    _ => map1(v, x => x.abs(), "abs")
  }
}

///|
fn sim_neg(v : SimValue) -> SimValue {
  match v {
    Int(x) => Int(neg_i32(x))
    VecI(a) => VecI(a.map(x => neg_i32(x)))
    UInt(x) => UInt(0U - x)
    VecU(a) => VecU(a.map(x => 0U - x))
    _ => map1(v, x => -x, "unary -")
  }
}

///|
fn shift_op(a : SimValue, b : SimValue, left : Bool) -> SimValue {
  match (a, b) {
    (Int(x), Int(y)) => {
      let k = (y.to_int64() & 31L).to_int()
      let xi = x.to_int64()
      return Int((if left { xi << k } else { xi >> k }).to_int())
    }
    (Int(x), UInt(y)) => {
      let k = (y.to_int64() & 31L).to_int()
      let xi = x.to_int64()
      return Int((if left { xi << k } else { xi >> k }).to_int())
    }
    (UInt(x), UInt(y)) => {
      let k = (y.to_int64() & 31L).to_int()
      let xu = x.to_int64()
      return UInt((if left { xu << k } else { xu >> k }).to_uint())
    }
    (UInt(x), Int(y)) => {
      let k = (y.to_int64() & 31L).to_int()
      let xu = x.to_int64()
      return UInt((if left { xu << k } else { xu >> k }).to_uint())
    }
    _ => ()
  }
  let kind = match kind_of(a, "shift") {
    U32K => U32K
    _ => I32K
  }
  map2_i64(
    a,
    b,
    kind,
    fn(x, y) {
      let k = (y & 31L).to_int()
      if left {
        x << k
      } else {
        x >> k
      }
    },
    "shift",
  )
}

///|
fn bitwise_op(a : SimValue, b : SimValue, mode : String) -> SimValue {
  match (a, b) {
    (VecB(ba), VecB(bb)) => {
      if ba.length() != bb.length() {
        abort("simulate: VecB length mismatch")
      }
      let out : Array[Bool] = Array(capacity=ba.length())
      for i in 0..<ba.length() {
        out.push(
          match mode {
            "&" => ba[i] && bb[i]
            "|" => ba[i] || bb[i]
            _ => ba[i] != bb[i]
          },
        )
      }
      return VecB(out)
    }
    (Int(x), Int(y)) => {
      let (xi, yi) = (x.to_int64(), y.to_int64())
      let r = match mode {
        "&" => xi & yi
        "|" => xi | yi
        _ => xi ^ yi
      }
      return Int(r.to_int())
    }
    (UInt(x), UInt(y)) => {
      let (xu, yu) = (x.to_int64(), y.to_int64())
      let r = match mode {
        "&" => xu & yu
        "|" => xu | yu
        _ => xu ^ yu
      }
      return UInt(r.to_uint())
    }
    (Int(x), UInt(y)) => {
      let (xu, yu) = (x.reinterpret_as_uint().to_int64(), y.to_int64())
      let r = match mode {
        "&" => xu & yu
        "|" => xu | yu
        _ => xu ^ yu
      }
      return UInt(r.to_uint())
    }
    (UInt(x), Int(y)) => {
      let (xu, yu) = (x.to_int64(), y.reinterpret_as_uint().to_int64())
      let r = match mode {
        "&" => xu & yu
        "|" => xu | yu
        _ => xu ^ yu
      }
      return UInt(r.to_uint())
    }
    _ => ()
  }
  let kind = promote_kind(kind_of(a, "bitwise"), kind_of(b, "bitwise"))
  let rk = match kind {
    F32K => I32K
    _ => kind
  }
  map2_i64(
    a,
    b,
    rk,
    fn(x, y) {
      match mode {
        "&" => x & y
        "|" => x | y
        _ => x ^ y
      }
    },
    "bitwise",
  )
}

///|

///|
fn comps_u32(v : SimValue, ctx : String) -> Array[UInt32] {
  match v {
    UInt(x) => [x]
    VecU(a) => a.copy()
    Int(x) => [x.reinterpret_as_uint()]
    VecI(a) => a.map(x => x.reinterpret_as_uint())
    Scalar(x) => [x.to_int64().to_uint()]
    VecF(a) => a.map(x => x.to_int64().to_uint())
    _ => abort("simulate: integer components expected (" + ctx + ")")
  }
}

///|
fn compare_u32(op : BinOp, a : SimValue, b : SimValue) -> SimValue {
  let ca = comps_u32(a, "comparison")
  let cb = comps_u32(b, "comparison")
  match op {
    Eq | NotEq => {
      let mut eq = ca.length() == cb.length()
      if eq {
        let mut i = 0
        while i < ca.length() {
          if ca[i] != cb[i] {
            eq = false
          }
          i += 1
        }
      }
      Bool(if op == Eq { eq } else { !eq })
    }
    _ =>
      if ca.length() == 1 && cb.length() == 1 {
        let (x, y) = (ca[0], cb[0])
        Bool(
          match op {
            Lt => x < y
            LtEq => x <= y
            Gt => x > y
            GtEq => x >= y
            _ => abort("simulate: bad comparison")
          },
        )
      } else {
        abort("simulate: vec ordered comparison unsupported in simulate v1")
      }
  }
}

///|
fn compare(op : BinOp, a : SimValue, b : SimValue) -> SimValue {
  match (a, b) {
    (Bool(x), Bool(y)) =>
      Bool(
        match op {
          Eq => x == y
          NotEq => x != y
          _ => abort("simulate: ordered comparison on Bool")
        },
      )
    (VecB(ba), VecB(bb)) =>
      match op {
        Eq | NotEq => {
          if ba.length() != bb.length() {
            abort("simulate: VecB length mismatch")
          }
          let out : Array[Bool] = Array(capacity=ba.length())
          for i in 0..<ba.length() {
            out.push(if op == Eq { ba[i] == bb[i] } else { ba[i] != bb[i] })
          }
          VecB(out)
        }
        _ => abort("simulate: ordered comparison on VecB")
      }
    (TextureData(wa, ha, da), TextureData(wb, hb, db)) =>
      match op {
        Eq | NotEq => {
          let eq = wa == wb && ha == hb && da == db
          Bool(if op == Eq { eq } else { !eq })
        }
        _ => abort("simulate: ordered comparison on TextureData")
      }
    (Struct(fa), Struct(fb)) =>
      match op {
        Eq | NotEq => {
          let mut eq = fa.length() == fb.length()
          if eq {
            for k, va in fa {
              match fb.get(k) {
                Some(vb) =>
                  if !sim_equal(va, vb) {
                    eq = false
                    break
                  }
                None => {
                  eq = false
                  break
                }
              }
            }
          }
          Bool(if op == Eq { eq } else { !eq })
        }
        _ => abort("simulate: ordered comparison on Struct")
      }
    (Elems(ea), Elems(eb)) =>
      match op {
        Eq | NotEq => {
          let mut eq = ea.length() == eb.length()
          if eq {
            for i in 0..<ea.length() {
              if !sim_equal(ea[i], eb[i]) {
                eq = false
                break
              }
            }
          }
          Bool(if op == Eq { eq } else { !eq })
        }
        _ => abort("simulate: ordered comparison on array")
      }
    (Scalar(x), Scalar(y)) =>
      Bool(
        match op {
          Eq => x == y
          NotEq => x != y
          Lt => x < y
          LtEq => x <= y
          Gt => x > y
          GtEq => x >= y
          _ => abort("simulate: bad comparison")
        },
      )
    (Int(x), Int(y)) =>
      Bool(
        match op {
          Eq => x == y
          NotEq => x != y
          Lt => x < y
          LtEq => x <= y
          Gt => x > y
          GtEq => x >= y
          _ => abort("simulate: bad comparison")
        },
      )
    (UInt(x), UInt(y)) =>
      Bool(
        match op {
          Eq => x == y
          NotEq => x != y
          Lt => x < y
          LtEq => x <= y
          Gt => x > y
          GtEq => x >= y
          _ => abort("simulate: bad comparison")
        },
      )
    (Scalar(x), Int(y)) => {
      let yf = y.to_int64().to_double()
      Bool(
        match op {
          Eq => x == yf
          NotEq => x != yf
          Lt => x < yf
          LtEq => x <= yf
          Gt => x > yf
          GtEq => x >= yf
          _ => abort("simulate: bad comparison")
        },
      )
    }
    (Int(x), Scalar(y)) => {
      let xf = x.to_int64().to_double()
      Bool(
        match op {
          Eq => xf == y
          NotEq => xf != y
          Lt => xf < y
          LtEq => xf <= y
          Gt => xf > y
          GtEq => xf >= y
          _ => abort("simulate: bad comparison")
        },
      )
    }
    _ =>
      if promote_kind(kind_of(a, "comparison"), kind_of(b, "comparison")) ==
        U32K {
        let ca = comps_u32(a, "comparison")
        let cb = comps_u32(b, "comparison")
        if sim_is_vec(a) || sim_is_vec(b) {
          let n = broadcast_len(ca.length(), cb.length(), "vec comparison")
          let out : Array[Bool] = Array(capacity=n)
          for i in 0..<n {
            let x = ca[i % ca.length()]
            let y = cb[i % cb.length()]
            out.push(
              match op {
                Eq => x == y
                NotEq => x != y
                Lt => x < y
                LtEq => x <= y
                Gt => x > y
                GtEq => x >= y
                _ => abort("simulate: bad comparison")
              },
            )
          }
          VecB(out)
        } else {
          compare_u32(op, a, b)
        }
      } else if is_mat_value(a) || is_mat_value(b) {
        mat_binop(op, a, b)
      } else if sim_is_vec(a) || sim_is_vec(b) {
        let is_f = kind_of(a, "comparison") == F32K ||
          kind_of(b, "comparison") == F32K
        if is_f {
          let ca = comps_of(a, "comparison")
          let cb = comps_of(b, "comparison")
          let n = broadcast_len(ca.length(), cb.length(), "vec comparison")
          let out : Array[Bool] = Array(capacity=n)
          for i in 0..<n {
            let x = ca[i % ca.length()]
            let y = cb[i % cb.length()]
            out.push(
              match op {
                Eq => x == y
                NotEq => x != y
                Lt => x < y
                LtEq => x <= y
                Gt => x > y
                GtEq => x >= y
                _ => abort("simulate: bad comparison")
              },
            )
          }
          VecB(out)
        } else {
          let ca = comps_i64(a, "comparison")
          let cb = comps_i64(b, "comparison")
          let n = broadcast_len(ca.length(), cb.length(), "vec comparison")
          let out : Array[Bool] = Array(capacity=n)
          for i in 0..<n {
            let x = ca[i % ca.length()]
            let y = cb[i % cb.length()]
            out.push(
              match op {
                Eq => x == y
                NotEq => x != y
                Lt => x < y
                LtEq => x <= y
                Gt => x > y
                GtEq => x >= y
                _ => abort("simulate: bad comparison")
              },
            )
          }
          VecB(out)
        }
      } else if kind_of(a, "comparison") == F32K ||
        kind_of(b, "comparison") == F32K {
        let x = to_double(a, "comparison")
        let y = to_double(b, "comparison")
        Bool(
          match op {
            Eq => x == y
            NotEq => x != y
            Lt => x < y
            LtEq => x <= y
            Gt => x > y
            GtEq => x >= y
            _ => abort("simulate: bad comparison")
          },
        )
      } else {
        let ca = comps_i64(a, "comparison")
        let cb = comps_i64(b, "comparison")
        let x = ca[0]
        let y = cb[0]
        Bool(
          match op {
            Eq => x == y
            NotEq => x != y
            Lt => x < y
            LtEq => x <= y
            Gt => x > y
            GtEq => x >= y
            _ => abort("simulate: bad comparison")
          },
        )
      }
  }
}

///|
fn sim_equal(a : SimValue, b : SimValue) -> Bool {
  match compare(Eq, a, b) {
    Bool(x) => x
    VecB(bs) => bs.all(x => x)
    _ => abort("simulate: bad equality")
  }
}

///|
fn apply_unary(op : UnOp, v : SimValue) -> SimValue {
  match op {
    Neg => sim_neg(v)
    Plus => v
    Not => sim_not(v)
    BitNot =>
      match v {
        MatF(_, _, _) => abort("simulate: ~ on matrix unsupported")
        Int(x) => Int(bit_not_i32(x))
        UInt(x) => UInt(bit_not_u32(x))
        Scalar(x) => Scalar(bit_not_i32(x.to_int()).to_int64().to_double())
        VecI(a) => VecI(a.map(x => bit_not_i32(x)))
        VecU(a) => VecU(a.map(x => bit_not_u32(x)))
        VecF(a) =>
          VecF(a.map(x => bit_not_i32(x.to_int()).to_int64().to_double()))
        Bool(_) | VecB(_) => abort("simulate: bitnot on Bool/VecB")
        Struct(_) | Elems(_) | TextureData(_, _, _) =>
          abort("simulate: bitnot on non-integer")
      }
  }
}

// ---------------------------------------------------------------------------
// Variable / member / index access
// ---------------------------------------------------------------------------

///|
fn dotted_path(expr : Expr) -> String? {
  match expr {
    Var(name) => Some(name)
    Member(obj, prop) =>
      if prop == "$" {
        dotted_path(obj)
      } else {
        match dotted_path(obj) {
          Some(base) => Some(base + "." + prop)
          None => None
        }
      }
    _ => None
  }
}

///|
/// Unwrap transparent `$` deref segments (`counter.$.x` -> the
/// `counter.x` target chain) for assignment resolution.
fn strip_dollar(expr : Expr) -> Expr {
  match expr {
    Member(obj, "$") => strip_dollar(obj)
    other => other
  }
}

///|
fn external_value(ext : External) -> SimValue {
  match ext {
    F64(v) => Scalar(v)
    I64(v) => Int(v.to_int())
    Bool(b) => Bool(b)
    Vec2F(x, y) => VecF([x, y])
    Vec3F(x, y, z) => VecF([x, y, z])
    Vec4F(x, y, z, w) => VecF([x, y, z, w])
    FnRef(name) =>
      abort(
        "simulate: external fn '" +
        name +
        "' has no CPU value (not in externals map)",
      )
  }
}

///|
fn lookup_var(sim : Sim, name : String) -> SimValue {
  match sim.env.get(name) {
    Some(v) => v
    None =>
      match sim.externals.get(name) {
        Some(v) => v
        None =>
          match sim.module_env.get(name) {
            Some(v) => v
            None =>
              match sim.func.externals.get(name) {
                Some(ext) => external_value(ext)
                None => abort("simulate: unbound variable '" + name + "'")
              }
          }
      }
  }
}

///|
fn swizzle_index(c : Char) -> Int32 {
  match c {
    'x' | 'r' | 's' => 0
    'y' | 'g' | 't' => 1
    'z' | 'b' | 'p' => 2
    'w' | 'a' | 'q' => 3
    _ => -1
  }
}

///|
/// Indices for a swizzle string, or `None` if `prop` is not one.
fn swizzle_indices_opt(prop : String) -> Array[Int32]? {
  let out : Array[Int32] = []
  for c in prop {
    let idx = swizzle_index(c)
    if idx < 0 {
      return None
    }
    out.push(idx)
  }
  if out.length() == 0 {
    None
  } else {
    Some(out)
  }
}

///|
fn pick_components(
  base : SimValue,
  indices : Array[Int32],
  prop : String,
) -> SimValue {
  match base {
    VecB(ba) => {
      let out : Array[Bool] = Array(capacity=indices.length())
      for idx in indices {
        if idx < 0 || idx >= ba.length() {
          abort("simulate: swizzle '." + prop + "' out of range")
        }
        out.push(ba[idx])
      }
      return if out.length() > 1 { VecB(out) } else { Bool(out[0]) }
    }
    _ => ()
  }
  let kind = kind_of(base, "member '." + prop + "'")
  let comps = comps_of(base, "member '." + prop + "'")
  let picked : Array[Double] = []
  for idx in indices {
    if idx < 0 || idx >= comps.length() {
      abort("simulate: swizzle '." + prop + "' out of range")
    }
    picked.push(comps[idx])
  }
  rebuild(kind, picked.length() > 1, picked)
}

///|
fn eval_member(sim : Sim, obj : Expr, prop : String) -> SimValue {
  // Whole dotted-path external wins first (covers `ext.$` and
  // nested host values), mirroring WGSL lowering's prefix rule
  // for full paths.
  let full : String? = match dotted_path(obj) {
    Some(base) => Some(base + "." + prop)
    None => None
  }
  match full {
    Some(path) =>
      match sim.externals.get(path) {
        Some(v) => return v
        None =>
          match sim.func.externals.get(path) {
            Some(ext) => return external_value(ext)
            None => ()
          }
      }
    None => ()
  }
  if prop == "$" {
    return eval_expr(sim, obj)
  }
  // Struct-returning calls: frexp/modf member access mirrors the
  // WGSL lowering (`frexp(x).fract/.exp`, `modf(x).fract/.whole`).
  // Match by bare callee name (everything up to the last `.`
  // stripped, mirroring wgsl.mbt's `bare_builtin_callee`), so
  // generated `std.frexp`/`std.modf` member calls resolve too.
  match obj {
    Call(callee, fargs) =>
      if last_segment(callee) == "frexp" {
        let v = eval_call(sim, "frexp", fargs)
        match v {
          VecF(a) =>
            return match prop {
              "mantissa" | "fract" => Scalar(a[0])
              "exp" | "exponent" => Int(a[1].to_int())
              _ => abort("simulate: frexp field '." + prop + "' unsupported")
            }
          _ => abort("simulate: frexp result internals")
        }
      } else if last_segment(callee) == "modf" {
        let v = eval_call(sim, "modf", fargs)
        match v {
          VecF(a) =>
            return match prop {
              "fract" => Scalar(a[0])
              "whole" | "int" | "trunc" => Scalar(a[1])
              _ => abort("simulate: modf field '." + prop + "' unsupported")
            }
          _ => abort("simulate: modf result internals")
        }
      } else {
        ()
      }
    _ => ()
  }
  let base = eval_expr(sim, obj)
  match base {
    Struct(fields) =>
      match fields.get(prop) {
        Some(fv) => fv
        None => abort("simulate: struct has no field '" + prop + "'")
      }
    VecF(_) | VecI(_) | VecU(_) | VecB(_) => {
      let indices = match swizzle_indices_opt(prop) {
        Some(ix) => ix
        None =>
          abort(
            "simulate: member '." +
            prop +
            "' unsupported in simulate v1 (swizzle only)",
          )
      }
      pick_components(base, indices, prop)
    }
    _ => abort("simulate: member access on scalar in simulate v1")
  }
}

///|
fn component_at(base : SimValue, idx : Int32) -> SimValue {
  match base {
    MatF(cols, rows, a) => {
      if idx < 0 || idx >= cols {
        abort("simulate: matrix column index out of bounds")
      }
      let col : Array[Double] = []
      for r in 0..<rows {
        col.push(a[idx * rows + r])
      }
      VecF(col)
    }
    Elems(arr) => {
      if idx < 0 || idx >= arr.length() {
        abort("simulate: index out of bounds")
      }
      arr[idx]
    }
    VecF(a) => {
      if idx < 0 || idx >= a.length() {
        abort("simulate: index out of bounds")
      }
      Scalar(a[idx])
    }
    VecI(a) => {
      if idx < 0 || idx >= a.length() {
        abort("simulate: index out of bounds")
      }
      Int(a[idx])
    }
    VecU(a) => {
      if idx < 0 || idx >= a.length() {
        abort("simulate: index out of bounds")
      }
      UInt(a[idx])
    }
    VecB(a) => {
      if idx < 0 || idx >= a.length() {
        abort("simulate: index out of bounds")
      }
      Bool(a[idx])
    }
    _ => abort("simulate: index into scalar in simulate v1")
  }
}

///|
fn set_component(base : SimValue, idx : Int32, value : SimValue) -> SimValue {
  match base {
    VecB(ba) => {
      if idx < 0 || idx >= ba.length() {
        abort("simulate: index out of bounds")
      }
      let out = ba.copy()
      out[idx] = truthy(value)
      return VecB(out)
    }
    _ => ()
  }
  let kind = kind_of(base, "component assignment")
  let comps = comps_of(base, "component assignment")
  if idx < 0 || idx >= comps.length() {
    abort("simulate: index out of bounds")
  }
  comps[idx] = to_double(value, "component assignment")
  rebuild(kind, true, comps)
}

// ---------------------------------------------------------------------------
// Expression evaluation
// ---------------------------------------------------------------------------

///|
fn eval_expr(sim : Sim, expr : Expr) -> SimValue {
  if sim.discarded.val {
    return Bool(false)
  }
  match expr {
    Num(text) => parse_num(text)
    Bool(b) => Bool(b)
    Null => Scalar(0.0)
    Str(s) =>
      abort("simulate: string literal '" + s + "' unsupported in simulate v1")
    Var(name) => lookup_var(sim, name)
    Bin(op, l, r) => {
      let lv = eval_expr(sim, l)
      if sim.discarded.val {
        return Bool(false)
      }
      let rv = eval_expr(sim, r)
      if sim.discarded.val {
        return Bool(false)
      }
      if is_mat_value(lv) || is_mat_value(rv) {
        mat_binop(op, lv, rv)
      } else {
        match op {
          Eq | NotEq | Lt | LtEq | Gt | GtEq => compare(op, lv, rv)
          Shl => shift_op(lv, rv, true)
          Shr => shift_op(lv, rv, false)
          BitAnd => bitwise_op(lv, rv, "&")
          BitOr => bitwise_op(lv, rv, "|")
          BitXor => bitwise_op(lv, rv, "^")
          _ => arith(op, lv, rv)
        }
      }
    }
    Log(op, l, r) =>
      match op {
        And => {
          let lv = eval_expr(sim, l)
          if sim.discarded.val {
            return Bool(false)
          }
          if truthy(lv) {
            let rv = eval_expr(sim, r)
            if sim.discarded.val {
              Bool(false)
            } else {
              Bool(truthy(rv))
            }
          } else {
            Bool(false)
          }
        }
        Or => {
          let lv = eval_expr(sim, l)
          if sim.discarded.val {
            return Bool(false)
          }
          if truthy(lv) {
            Bool(true)
          } else {
            let rv = eval_expr(sim, r)
            if sim.discarded.val {
              Bool(false)
            } else {
              Bool(truthy(rv))
            }
          }
        }
        // Coalesce degrades to the left operand (mirrors lowering);
        // the right operand is not evaluated.
        Coalesce => eval_expr(sim, l)
      }
    Un(op, e) => {
      let ev = eval_expr(sim, e)
      if sim.discarded.val {
        Bool(false)
      } else {
        apply_unary(op, ev)
      }
    }
    Ternary(c, a, b) => {
      let cv = eval_expr(sim, c)
      if sim.discarded.val {
        return Bool(false)
      }
      if truthy(cv) {
        eval_expr(sim, a)
      } else {
        eval_expr(sim, b)
      }
    }
    Index(obj, idx) =>
      match idx {
        Str(prop) => eval_member(sim, obj, prop)
        _ => {
          let base = eval_expr(sim, obj)
          if sim.discarded.val {
            return Bool(false)
          }
          let iv = eval_expr(sim, idx)
          if sim.discarded.val {
            return Bool(false)
          }
          component_at(base, to_int32(iv, "index"))
        }
      }
    Member(obj, prop) => eval_member(sim, obj, prop)
    Call(callee, args) => eval_call(sim, callee, args)
    ArrayLit(elems) => {
      let vals : Array[SimValue] = Array(capacity=elems.length())
      for e in elems {
        let ev = eval_expr(sim, e)
        if sim.discarded.val {
          return Bool(false)
        }
        vals.push(ev)
      }
      array_lit_value(vals, "array literal")
    }
    ObjectLit(fields) => {
      let n = fields.length()
      let vals : Array[(String, SimValue)] = Array(capacity=n)
      let mut all_vec_keys = n == 2 || n == 3 || n == 4
      for f in fields {
        let v = eval_expr(sim, f.1)
        if sim.discarded.val {
          return Bool(false)
        }
        vals.push((f.0, v))
        match v {
          Scalar(_) | Int(_) | UInt(_) => ()
          _ => all_vec_keys = false
        }
        if swizzle_indices_opt(f.0) is None {
          all_vec_keys = false
        }
      }
      if all_vec_keys && !sim.struct_defs.is_empty() {
        for _, sfields in sim.struct_defs {
          if sfields.length() == n {
            let mut exact = true
            for fl in sfields {
              let mut has_k = false
              for p in vals {
                if p.0 == fl.0 {
                  has_k = true
                }
              }
              if !has_k {
                exact = false
                break
              }
            }
            if exact {
              all_vec_keys = false
              break
            }
          }
        }
      }
      if all_vec_keys {
        let comps : Array[Double] = Array(capacity=n)
        for p in vals {
          comps.push(to_double(p.1, "object literal field"))
        }
        VecF(comps)
      } else {
        let m : Map[String, SimValue] = Map([], capacity=n)
        for p in vals {
          m[p.0] = sim_deep_copy(p.1)
        }
        Struct(m)
      }
    }
  }
}

///|
fn array_lit_value(vals : Array[SimValue], ctx : String) -> SimValue {
  if vals.length() == 0 {
    return VecF([])
  }
  let mut has_float = false
  let mut has_uint = false
  let mut use_elems = false
  for v in vals {
    match v {
      MatF(_, _, _) => has_float = true
      Scalar(_) => has_float = true
      UInt(_) => has_uint = true
      Int(_) => ()
      VecF(_)
      | VecI(_)
      | VecU(_)
      | VecB(_)
      | Struct(_)
      | Elems(_)
      | Bool(_)
      | TextureData(_, _, _) => use_elems = true
    }
  }
  if use_elems {
    return Elems(vals)
  }
  let kind = if has_float { F32K } else if has_uint { U32K } else { I32K }
  let comps : Array[Double] = []
  for v in vals {
    comps.push(to_double(v, ctx))
  }
  rebuild(kind, true, comps)
}

// ---------------------------------------------------------------------------
// Statement execution
// ---------------------------------------------------------------------------

///|
fn write_var(sim : Sim, name : String, v : SimValue) -> Unit {
  match sim.env.get(name) {
    Some(_) => sim.env[name] = v
    None =>
      match sim.externals.get(name) {
        Some(_) => sim.externals[name] = v
        None =>
          match sim.module_env.get(name) {
            Some(_) => sim.module_env[name] = v
            None =>
              abort(
                "simulate: assignment to unbound or comptime variable '" +
                name +
                "'",
              )
          }
      }
  }
}

///|
fn read_writable_var(sim : Sim, name : String) -> SimValue {
  match sim.env.get(name) {
    Some(v) => v
    None =>
      match sim.externals.get(name) {
        Some(v) => v
        None =>
          match sim.module_env.get(name) {
            Some(v) => v
            None =>
              abort(
                "simulate: assignment to unbound or comptime variable '" +
                name +
                "'",
              )
          }
      }
  }
}

///|
fn combine_assign(op : String, cur : SimValue, rhs : SimValue) -> SimValue {
  match op {
    "=" => coerce_like(rhs, cur)
    "+=" => arith(Add, cur, rhs)
    "-=" => arith(Sub, cur, rhs)
    "*=" => arith(Mul, cur, rhs)
    "/=" => arith(Div, cur, rhs)
    "%=" => arith(Mod, cur, rhs)
    "&=" => bitwise_op(cur, rhs, "&")
    "|=" => bitwise_op(cur, rhs, "|")
    "^=" => bitwise_op(cur, rhs, "^")
    "<<=" => shift_op(cur, rhs, true)
    ">>=" => shift_op(cur, rhs, false)
    _ => abort("simulate: unsupported assignment op '" + op + "'")
  }
}

///|
priv enum TargetStep {
  Field(String)
  Elem(Int32)
}

///|
priv enum RawTargetStep {
  RawField(String)
  RawElem(Expr)
}

///|
fn peel_target(sim : Sim, target : Expr) -> (String, Array[TargetStep]) {
  let raw : Array[RawTargetStep] = []
  let mut cur = strip_dollar(target)
  let mut root = ""
  while true {
    match cur {
      Var(name) => {
        root = name
        break
      }
      Member(obj, prop) => {
        raw.push(RawField(prop))
        cur = strip_dollar(obj)
      }
      Index(obj, Str(prop)) => {
        raw.push(RawField(prop))
        cur = strip_dollar(obj)
      }
      Index(obj, idx_expr) => {
        raw.push(RawElem(idx_expr))
        cur = strip_dollar(obj)
      }
      _ => abort("simulate: unsupported assignment target in simulate v1")
    }
  }
  let n = raw.length()
  let steps : Array[TargetStep] = Array(capacity=n)
  let mut i = n - 1
  while i >= 0 {
    match raw[i] {
      RawField(prop) => steps.push(Field(prop))
      RawElem(idx_expr) =>
        steps.push(Elem(to_int32(eval_expr(sim, idx_expr), "index assignment")))
    }
    i -= 1
  }
  (root, steps)
}

///|
fn read_target_chain(
  cur : SimValue,
  steps : Array[TargetStep],
  pos : Int32,
) -> SimValue {
  if pos == steps.length() {
    return cur
  }
  match steps[pos] {
    Field(prop) =>
      match cur {
        Struct(fields) =>
          match fields.get(prop) {
            Some(fv) => read_target_chain(fv, steps, pos + 1)
            None => abort("simulate: struct has no field '" + prop + "'")
          }
        VecF(_) | VecI(_) | VecU(_) | VecB(_) => {
          let indices = match swizzle_indices_opt(prop) {
            Some(ix) => ix
            None =>
              abort(
                "simulate: assignment to field '." +
                prop +
                "' unsupported in simulate v1",
              )
          }
          if indices.length() != 1 {
            abort(
              "simulate: multi-component swizzle assignment unsupported in simulate v1",
            )
          }
          if pos + 1 != steps.length() {
            abort(
              "simulate: nested member assignment unsupported in simulate v1",
            )
          }
          pick_components(cur, indices, prop)
        }
        _ =>
          abort(
            "simulate: assignment to field '." +
            prop +
            "' unsupported in simulate v1",
          )
      }
    Elem(idx) => read_target_chain(component_at(cur, idx), steps, pos + 1)
  }
}

///|
fn update_target_chain(
  cur : SimValue,
  steps : Array[TargetStep],
  pos : Int32,
  v : SimValue,
) -> SimValue {
  if pos == steps.length() {
    return v
  }
  match steps[pos] {
    Field(prop) =>
      match cur {
        Struct(fields) =>
          match fields.get(prop) {
            Some(fv) => {
              let updated = update_target_chain(fv, steps, pos + 1, v)
              fields[prop] = updated
              Struct(fields)
            }
            None => abort("simulate: struct has no field '" + prop + "'")
          }
        VecF(_) | VecI(_) | VecU(_) | VecB(_) => {
          let indices = match swizzle_indices_opt(prop) {
            Some(ix) => ix
            None =>
              abort(
                "simulate: assignment to field '." +
                prop +
                "' unsupported in simulate v1",
              )
          }
          if indices.length() != 1 {
            abort(
              "simulate: multi-component swizzle assignment unsupported in simulate v1",
            )
          }
          if pos + 1 != steps.length() {
            abort(
              "simulate: nested member assignment unsupported in simulate v1",
            )
          }
          set_component(cur, indices[0], v)
        }
        _ =>
          abort(
            "simulate: assignment to field '." +
            prop +
            "' unsupported in simulate v1",
          )
      }
    Elem(idx) =>
      match cur {
        Elems(arr) => {
          if idx < 0 || idx >= arr.length() {
            abort("simulate: index out of bounds")
          }
          let updated = update_target_chain(arr[idx], steps, pos + 1, v)
          arr[idx] = updated
          Elems(arr)
        }
        MatF(cols, rows, a) => {
          if idx < 0 || idx >= cols {
            abort("simulate: matrix column index out of bounds")
          }
          let col_v = component_at(cur, idx)
          let updated = update_target_chain(col_v, steps, pos + 1, v)
          let cv = comps_of(updated, "matrix column assignment")
          if cv.length() != rows {
            abort("simulate: matrix column length mismatch")
          }
          let out = a.copy()
          for r in 0..<rows {
            out[idx * rows + r] = cv[r]
          }
          MatF(cols, rows, out)
        }
        VecF(_) | VecI(_) | VecU(_) | VecB(_) => {
          if pos + 1 != steps.length() {
            abort(
              "simulate: nested index assignment unsupported in simulate v1",
            )
          }
          set_component(cur, idx, v)
        }
        _ => abort("simulate: index into scalar in simulate v1")
      }
  }
}

///|
fn get_target_value(sim : Sim, target : Expr) -> SimValue {
  match target {
    Var(name) => lookup_var(sim, name)
    Member(obj, "$") => get_target_value(sim, obj)
    _ => {
      let (root, steps) = peel_target(sim, target)
      let base = read_writable_var(sim, root)
      read_target_chain(base, steps, 0)
    }
  }
}

///|
fn set_target_value(sim : Sim, target : Expr, v : SimValue) -> Unit {
  match target {
    Var(name) => write_var(sim, name, v)
    Member(obj, "$") =>
      match strip_dollar(obj) {
        Var(name) =>
          match sim.externals.get(name) {
            Some(_) => sim.externals[name] = v
            None =>
              abort(
                "simulate: assignment to external '" +
                name +
                ".$' not in externals map",
              )
          }
        _ => set_target_value(sim, obj, v)
      }
    _ => {
      let (root, steps) = peel_target(sim, target)
      let base = read_writable_var(sim, root)
      let next_root = update_target_chain(base, steps, 0, v)
      write_var(sim, root, next_root)
    }
  }
}

///|
fn exec_assign(sim : Sim, target : Expr, op : String, value : Expr) -> Unit {
  let rhs = eval_expr(sim, value)
  if sim.discarded.val {
    return
  }
  match target {
    Var(name) =>
      if op == "=" {
        let cur : SimValue? = match sim.env.get(name) {
          Some(v) => Some(v)
          None => sim.externals.get(name)
        }
        let new_v = match cur {
          Some(cv) => coerce_like(rhs, cv)
          None => rhs
        }
        write_var(sim, name, new_v)
      } else {
        let cur = read_writable_var(sim, name)
        let new_v = coerce_like(combine_assign(op, cur, rhs), cur)
        write_var(sim, name, new_v)
      }
    Member(obj, "$") =>
      match strip_dollar(obj) {
        Var(name) => {
          let cur = eval_expr(sim, target)
          if sim.discarded.val {
            return
          }
          let new_v = if op == "=" {
            coerce_like(rhs, cur)
          } else {
            coerce_like(combine_assign(op, cur, rhs), cur)
          }
          match sim.externals.get(name) {
            Some(_) => sim.externals[name] = new_v
            None =>
              abort(
                "simulate: assignment to external '" +
                name +
                ".$' not in externals map",
              )
          }
        }
        _ => exec_assign(sim, obj, op, value)
      }
    _ => {
      let (root, steps) = peel_target(sim, target)
      if sim.discarded.val {
        return
      }
      let base = read_writable_var(sim, root)
      let cur = read_target_chain(base, steps, 0)
      let new_v = if op == "=" {
        coerce_like(rhs, cur)
      } else {
        coerce_like(combine_assign(op, cur, rhs), cur)
      }
      let next_root = update_target_chain(base, steps, 0, new_v)
      write_var(sim, root, next_root)
    }
  }
}

///|
fn one_like(v : SimValue) -> SimValue {
  match v {
    Scalar(_) => Scalar(1.0)
    Int(_) => Int(1)
    UInt(_) => UInt(1U)
    _ => abort("simulate: ++/-- on vector or Bool unsupported in simulate v1")
  }
}

///|
fn push_scope(sim : Sim) -> Int32 {
  sim.undo_names.length()
}

///|
fn pop_scope(sim : Sim, mark : Int32) -> Unit {
  while sim.undo_names.length() > mark {
    match (sim.undo_names.pop(), sim.undo_prev.pop()) {
      (Some(name), Some(prev)) =>
        match prev {
          Some(v) => sim.env[name] = v
          None => sim.env.remove(name)
        }
      _ => break
    }
  }
}

///|
fn bind_local(sim : Sim, name : String, val : SimValue) -> Unit {
  sim.undo_names.push(name)
  sim.undo_prev.push(sim.env.get(name))
  sim.env[name] = val
}

///|
fn exec_block(sim : Sim, stmts : Array[Stmt]) -> SimFlow {
  let mark = push_scope(sim)
  defer pop_scope(sim, mark)
  for s in stmts {
    let flow = exec_stmt(sim, s)
    match flow {
      Normal => ()
      _ => return flow
    }
  }
  Normal
}

///|

///|
/// Execute a statement in tail position of a value-returning fn,
/// mirroring `wgsl.mbt`'s `lower_tail_stmt`: a trailing expression
/// statement becomes the return value, and tail `if`/`switch`
/// branches recurse into their final statements.
fn eval_tail_stmt(sim : Sim, stmt : Stmt) -> SimFlow {
  match stmt {
    // The ExprStmt/If/Switch arms do not delegate to `exec_stmt`
    // (which burns fuel itself), so burn one step here (R2-N3).
    ExprStmt(e) => {
      burn(sim)
      let res = eval_expr(sim, e)
      if sim.discarded.val {
        Discarded
      } else {
        Return(res)
      }
    }
    If(cond, a, b) => {
      burn(sim)
      if truthy(eval_expr(sim, cond)) {
        eval_tail_block(sim, a)
      } else {
        match b {
          Some(bb) => eval_tail_block(sim, bb)
          None => Normal
        }
      }
    }
    Switch(disc, cases) => {
      burn(sim)
      let dv = eval_expr(sim, disc)
      let mut chosen : Stmt? = None
      let mut default_body : Stmt? = None
      for (cexpr, cbody) in cases {
        match cexpr {
          Some(ce) =>
            if chosen is None && sim_equal(eval_expr(sim, ce), dv) {
              chosen = Some(cbody)
            }
          None => default_body = Some(cbody)
        }
      }
      let raw_flow = match chosen {
        Some(body) => eval_tail_block(sim, body)
        None =>
          match default_body {
            Some(body) => eval_tail_block(sim, body)
            None => Normal
          }
      }
      match raw_flow {
        Break => Normal
        flow => flow
      }
    }
    Block(_) => eval_tail_block(sim, stmt)
    _ => exec_stmt(sim, stmt)
  }
}

///|
fn eval_tail_block(sim : Sim, stmt : Stmt) -> SimFlow {
  match stmt {
    Block(ss) => {
      let n = ss.length()
      if n == 0 {
        return Normal
      }
      let mark = push_scope(sim)
      defer pop_scope(sim, mark)
      for i in 0..<(n - 1) {
        match exec_stmt(sim, ss[i]) {
          Normal => ()
          flow => return flow
        }
      }
      eval_tail_stmt(sim, ss[n - 1])
    }
    other => {
      let mark = push_scope(sim)
      defer pop_scope(sim, mark)
      eval_tail_stmt(sim, other)
    }
  }
}

///|
fn exec_stmt(sim : Sim, stmt : Stmt) -> SimFlow {
  burn(sim)
  if sim.discarded.val {
    return Discarded
  }
  match stmt {
    Block(stmts) => exec_block(sim, stmts)
    Let(name, _, init) => {
      let init_v = eval_expr(sim, init)
      if sim.discarded.val {
        Discarded
      } else {
        bind_local(sim, name, sim_deep_copy(init_v))
        Normal
      }
    }
    Assign(target, op, value) => {
      exec_assign(sim, target, op, value)
      if sim.discarded.val {
        Discarded
      } else {
        Normal
      }
    }
    ExprStmt(e) => {
      ignore(eval_expr(sim, e))
      if sim.discarded.val {
        Discarded
      } else {
        Normal
      }
    }
    Return(None) =>
      if sim.discarded.val {
        Discarded
      } else {
        Return(Scalar(0.0))
      }
    Return(Some(e)) => {
      let rv = eval_expr(sim, e)
      if sim.discarded.val {
        Discarded
      } else {
        Return(rv)
      }
    }
    If(cond, then_stmt, else_stmt) => {
      let cv = eval_expr(sim, cond)
      if sim.discarded.val {
        Discarded
      } else if truthy(cv) {
        exec_stmt(sim, then_stmt)
      } else {
        match else_stmt {
          Some(s) => exec_stmt(sim, s)
          None => Normal
        }
      }
    }
    For(init, cond, update, body) => {
      let mark = push_scope(sim)
      defer pop_scope(sim, mark)
      let init_flow = exec_stmt(sim, init)
      match init_flow {
        Normal => ()
        _ => return init_flow
      }
      while true {
        let cv = eval_expr(sim, cond)
        if sim.discarded.val {
          return Discarded
        }
        if !truthy(cv) {
          break
        }
        burn(sim)
        match exec_stmt(sim, body) {
          Normal => ()
          Break => return Normal
          Continue => ()
          Return(v) => return Return(v)
          Discarded => return Discarded
        }
        match exec_stmt(sim, update) {
          Normal | Continue => ()
          Break => return Normal
          Return(v) => return Return(v)
          Discarded => return Discarded
        }
      }
      Normal
    }
    ForOf(name, _, iter_expr, body) => {
      let iter = eval_expr(sim, iter_expr)
      if sim.discarded.val {
        return Discarded
      }
      let items = iter_components(iter)
      let mark = push_scope(sim)
      defer pop_scope(sim, mark)
      for item in items {
        burn(sim)
        bind_local(sim, name, sim_deep_copy(item))
        match exec_stmt(sim, body) {
          Normal | Continue => ()
          Break => return Normal
          Return(v) => return Return(v)
          Discarded => return Discarded
        }
      }
      Normal
    }
    Break => Break
    Continue => Continue
    Switch(disc_expr, cases) => {
      let disc = eval_expr(sim, disc_expr)
      if sim.discarded.val {
        return Discarded
      }
      let mut chosen : Stmt? = None
      let mut default_stmt : Stmt? = None
      for (case_expr, case_stmt) in cases {
        match case_expr {
          Some(e) =>
            if chosen is None {
              let ce = eval_expr(sim, e)
              if sim.discarded.val {
                return Discarded
              }
              if sim_equal(disc, ce) {
                chosen = Some(case_stmt)
              }
            }
          None => default_stmt = Some(case_stmt)
        }
      }
      let picked = match chosen {
        Some(s) => Some(s)
        None => default_stmt
      }
      match picked {
        Some(s) => {
          let mark = push_scope(sim)
          defer pop_scope(sim, mark)
          match exec_stmt(sim, s) {
            Break => Normal
            flow => flow
          }
        }
        None => Normal
      }
    }
    Postfix(op, target) => {
      let cur = eval_expr(sim, target)
      if sim.discarded.val {
        return Discarded
      }
      let one = one_like(cur)
      let new_v = if op == "++" {
        arith(Add, cur, one)
      } else if op == "--" {
        arith(Sub, cur, one)
      } else {
        abort("simulate: unsupported postfix op '" + op + "'")
      }
      set_target_value(sim, target, new_v)
      Normal
    }
    While(cond, body) => {
      while true {
        let cv = eval_expr(sim, cond)
        if sim.discarded.val {
          return Discarded
        }
        if !truthy(cv) {
          break
        }
        burn(sim)
        match exec_stmt(sim, body) {
          Normal | Continue => ()
          Break => return Normal
          Return(v) => return Return(v)
          Discarded => return Discarded
        }
      }
      Normal
    }
  }
}

///|
fn iter_components(v : SimValue) -> Array[SimValue] {
  match v {
    VecF(a) => a.map(x => Scalar(x))
    VecI(a) => a.map(x => Int(x))
    VecU(a) => a.map(x => UInt(x))
    VecB(a) => a.map(x => Bool(x))
    Elems(a) => a.copy()
    _ => abort("simulate: for-of over non-vector unsupported in simulate v1")
  }
}

// ---------------------------------------------------------------------------
// Calls: normalization, constructors, builtin dispatch
// ---------------------------------------------------------------------------

///|
fn last_segment(name : String) -> String {
  let len = name.length()
  let mut i = len - 1
  while i >= 0 {
    if name.code_unit_at(i) == 0x2E {
      return name.clamped_view(start=i + 1).to_owned()
    }
    i -= 1
  }
  name
}

///|
/// Build a `Var`/`Member` chain expression from dotted segments.
fn chain_expr(parts : Array[String], upto : Int32) -> Expr {
  let mut e = Var(parts[0])
  let mut i = 1
  while i < upto {
    e = Member(e, parts[i])
    i += 1
  }
  e
}

///|
fn eval_atomic_call(
  sim : Sim,
  bare : String,
  arg_exprs : Array[Expr],
) -> SimValue? {
  match bare {
    "atomicLoad" => {
      if arg_exprs.length() != 1 {
        abort("simulate: 'atomicLoad' expects 1 arg")
      }
      Some(get_target_value(sim, arg_exprs[0]))
    }
    "atomicStore" => {
      if arg_exprs.length() != 2 {
        abort("simulate: 'atomicStore' expects 2 args")
      }
      let cur = get_target_value(sim, arg_exprs[0])
      let v = coerce_like(eval_expr(sim, arg_exprs[1]), cur)
      set_target_value(sim, arg_exprs[0], v)
      Some(Scalar(0.0))
    }
    "atomicAdd"
    | "atomicSub"
    | "atomicMax"
    | "atomicMin"
    | "atomicAnd"
    | "atomicOr"
    | "atomicXor"
    | "atomicExchange" => {
      if arg_exprs.length() != 2 {
        abort("simulate: '\{bare}' expects 2 args")
      }
      let old_v = get_target_value(sim, arg_exprs[0])
      let rhs = eval_expr(sim, arg_exprs[1])
      let next_v : SimValue = match old_v {
        UInt(a) => {
          let b = to_uint32(rhs, bare)
          UInt(
            match bare {
              "atomicAdd" => a + b
              "atomicSub" => a - b
              "atomicMax" => if a > b { a } else { b }
              "atomicMin" => if a < b { a } else { b }
              "atomicAnd" => a & b
              "atomicOr" => a | b
              "atomicXor" => a ^ b
              _ => b
            },
          )
        }
        Int(a) => {
          let b = to_int32(rhs, bare)
          Int(
            match bare {
              "atomicAdd" => (a.to_int64() + b.to_int64()).to_int()
              "atomicSub" => (a.to_int64() - b.to_int64()).to_int()
              "atomicMax" => if a > b { a } else { b }
              "atomicMin" => if a < b { a } else { b }
              "atomicAnd" => a & b
              "atomicOr" => a | b
              "atomicXor" => a ^ b
              _ => b
            },
          )
        }
        _ => abort("simulate: '\{bare}' requires Int or UInt atomic slot")
      }
      set_target_value(sim, arg_exprs[0], next_v)
      Some(old_v)
    }
    "atomicCompareExchangeWeak" => {
      if arg_exprs.length() != 3 {
        abort("simulate: 'atomicCompareExchangeWeak' expects 3 args")
      }
      let old_v = get_target_value(sim, arg_exprs[0])
      let cmp_v = eval_expr(sim, arg_exprs[1])
      let new_v = eval_expr(sim, arg_exprs[2])
      let (matched, coerced_new) = match old_v {
        UInt(a) => (a == to_uint32(cmp_v, bare), UInt(to_uint32(new_v, bare)))
        Int(a) => (a == to_int32(cmp_v, bare), Int(to_int32(new_v, bare)))
        _ => abort("simulate: 'atomicCompareExchangeWeak' requires Int or UInt")
      }
      if matched {
        set_target_value(sim, arg_exprs[0], coerced_new)
      }
      Some(Struct(Map([("old_value", old_v), ("exchanged", Bool(matched))])))
    }
    "atomicStoreMax" | "atomicStoreMin" => {
      if arg_exprs.length() != 2 {
        abort("simulate: '\{bare}' expects 2 args")
      }
      let old_v = get_target_value(sim, arg_exprs[0])
      let new_v = eval_expr(sim, arg_exprs[1])
      match (old_v, new_v) {
        (VecU(oa), VecU(na)) if oa.length() == 2 && na.length() == 2 => {
          let old64 = oa[0].to_uint64() | (oa[1].to_uint64() << 32)
          let new64 = na[0].to_uint64() | (na[1].to_uint64() << 32)
          let take = if bare == "atomicStoreMax" {
            new64 > old64
          } else {
            new64 < old64
          }
          if take {
            set_target_value(sim, arg_exprs[0], VecU(na.copy()))
          }
          Some(Scalar(0.0))
        }
        _ => abort("simulate: '\{bare}' expects VecU(2) target and VecU(2) arg")
      }
    }
    _ => None
  }
}

///|
fn tex_xy(coord : SimValue, ctx : String) -> (Int32, Int32) {
  let cs = comps_i64(coord, ctx)
  if cs.length() < 2 {
    abort("simulate: '\{ctx}' expects 2D coordinate vector")
  }
  (cs[0].to_int(), cs[1].to_int())
}

///|
fn make_vecb_ctor(name : String, args : Array[SimValue], n : Int32) -> SimValue {
  if args.length() == 1 {
    return match args[0] {
      VecB(bs) =>
        if bs.length() == n {
          VecB(bs.copy())
        } else {
          abort("simulate: '\{name}' length mismatch")
        }
      _ => VecB(Array::make(n, truthy(args[0])))
    }
  }
  let out : Array[Bool] = Array(capacity=n)
  for a in args {
    match a {
      VecB(bs) =>
        for b in bs {
          out.push(b)
        }
      _ => out.push(truthy(a))
    }
  }
  if out.length() != n {
    abort("simulate: '\{name}' expected \{n} bools, got \{out.length()}")
  }
  VecB(out)
}

///|
fn eval_call(sim : Sim, callee : String, arg_exprs : Array[Expr]) -> SimValue {
  let len = callee.length()
  let mut dot_count = 0
  let mut first_dot = -1
  for i = 0; i < len; i = i + 1 {
    if callee.code_unit_at(i) == 0x2E {
      if dot_count == 0 {
        first_dot = i
      }
      dot_count += 1
    }
  }
  let is_bare = dot_count == 0
  let is_std_or_d = dot_count == 1 &&
    (
      (first_dot == 3 && callee.has_prefix("std.")) ||
      (first_dot == 1 && callee.has_prefix("d."))
    )
  // Bare/`std.`-prefixed builtin/constructor callees resolve as
  // builtins *before* the externals `FnRef` lookup: the generator
  // registers bare names like `mat4f`/`inverseSqrt`/`faceForward`
  // as `FnRef` externals, which must not shadow the builtin.
  let builtin_shadow = if is_bare || is_std_or_d {
    let bare_view = if is_bare {
      callee.clamped_view(start=0)
    } else {
      callee.clamped_view(start=first_dot + 1)
    }
    match bare_view {
      "mat2f"
      | "mat3f"
      | "mat4f"
      | "mat2x2f"
      | "mat3x3f"
      | "mat4x4f"
      | "inverseSqrt"
      | "faceForward" => true
      _ => false
    }
  } else {
    false
  }
  // A host `FnRef` external named verbatim (or via its WGSL name)
  // resolves to that WGSL name before method normalization.
  let fnref_target : String? = if builtin_shadow {
    None
  } else {
    match sim.func.externals.get(callee) {
      Some(FnRef(n)) => Some(n)
      _ => None
    }
  }
  let (name, receiver) : (String, Expr?) = match fnref_target {
    Some(n) => (last_segment(n), None)
    None =>
      if is_bare {
        (callee, None)
      } else if is_std_or_d {
        (callee.clamped_view(start=first_dot + 1).to_owned(), None)
      } else {
        match wgsl_method_name(callee) {
          Some(bare) => {
            let parts : Array[String] = callee
              .split(".")
              .map(v => v.to_owned())
              .collect()
            (bare, Some(chain_expr(parts, parts.length() - 1)))
          }
          None => abort("simulate: unknown callee '" + callee + "'")
        }
      }
  }
  let args : Array[SimValue] = Array(
    capacity=arg_exprs.length() + (if receiver is Some(_) { 1 } else { 0 }),
  )
  if receiver is None {
    if name == "discard" {
      sim.discarded.val = true
      return Bool(false)
    }
    match eval_atomic_call(sim, name, arg_exprs) {
      Some(v) => return v
      None => ()
    }
  }
  match receiver {
    Some(recv) => {
      let rv = eval_expr(sim, recv)
      if sim.discarded.val {
        return Bool(false)
      }
      args.push(rv)
    }
    None => ()
  }
  for a in arg_exprs {
    let av = eval_expr(sim, a)
    if sim.discarded.val {
      return Bool(false)
    }
    args.push(av)
  }
  match sim.siblings.get(name) {
    Some(sf) =>
      if receiver is None {
        return run_simulate(
          sf,
          args,
          sim.externals,
          sim.siblings,
          sim.struct_defs,
          sim.module_env,
          sim.fuel,
          discarded=sim.discarded,
        )
      }
    None => ()
  }
  if receiver is None {
    match sim.struct_defs.get(name) {
      Some(fields) => {
        if args.length() == 0 {
          return zero_of(Struct(name, fields))
        }
        if args.length() != fields.length() {
          abort(
            "simulate: struct '" +
            name +
            "' constructor expects \{fields.length()} args, got \{args.length()}",
          )
        }
        let m : Map[String, SimValue] = Map([], capacity=fields.length())
        for i in 0..<fields.length() {
          let (fname, fty) = fields[i]
          m[fname] = sim_deep_copy(
            coerce_to_type(args[i], fty, name + "." + fname),
          )
        }
        return Struct(m)
      }
      None => ()
    }
  }
  dispatch_call(sim, name, args, callee)
}

///|
fn dispatch_call(
  sim : Sim,
  name0 : String,
  args : Array[SimValue],
  orig : String,
) -> SimValue {
  ignore(sim)
  let name = match name0 {
    "inverseSqrt" => "inversesqrt"
    "faceForward" => "faceforward"
    "mat2f" => "mat2x2f"
    "mat3f" => "mat3x3f"
    "mat4f" => "mat4x4f"
    _ => name0
  }
  // Constructors first: scalar conversions and vecN constructors
  // are not `all_builtins()` rows.
  match name {
    "f32" => {
      need_args(name, args, 1)
      Scalar(to_double(args[0], "f32()"))
    }
    "i32" => {
      need_args(name, args, 1)
      Int(to_int32(args[0], "i32()"))
    }
    "u32" => {
      need_args(name, args, 1)
      UInt(to_uint32(args[0], "u32()"))
    }
    "bool" => {
      need_args(name, args, 1)
      Bool(truthy(args[0]))
    }
    "frexp" => frexp_value(name, args)
    "modf" => modf_value(name, args)
    "vec2f" => make_vec_ctor(name, args, 2, F32K)
    "vec3f" => make_vec_ctor(name, args, 3, F32K)
    "vec4f" => make_vec_ctor(name, args, 4, F32K)
    "vec2i" => make_vec_ctor(name, args, 2, I32K)
    "vec3i" => make_vec_ctor(name, args, 3, I32K)
    "vec4i" => make_vec_ctor(name, args, 4, I32K)
    "vec2u" => make_vec_ctor(name, args, 2, U32K)
    "vec3u" => make_vec_ctor(name, args, 3, U32K)
    "vec4u" => make_vec_ctor(name, args, 4, U32K)
    "vec2b" => make_vecb_ctor(name, args, 2)
    "vec3b" => make_vecb_ctor(name, args, 3)
    "vec4b" => make_vecb_ctor(name, args, 4)
    "textureDimensions" => {
      need_args_range(name, args, 1, 2)
      let lvl = if args.length() == 2 {
        to_int32(args[1], name).max(0)
      } else {
        0
      }
      match args[0] {
        TextureData(w, h, _) => {
          if w <= 0 || h <= 0 {
            abort(
              "simulate: 'textureDimensions' requires positive width and height",
            )
          }
          let dw = if lvl >= 31 { 1 } else { (w >> lvl).max(1) }
          let dh = if lvl >= 31 { 1 } else { (h >> lvl).max(1) }
          VecU([dw.reinterpret_as_uint(), dh.reinterpret_as_uint()])
        }
        _ => abort("simulate: 'textureDimensions' expects TextureData")
      }
    }
    "textureLoad" => {
      need_args_range(name, args, 2, 3)
      match args[0] {
        TextureData(w, h, data) => {
          if w <= 0 || h <= 0 || data.length() < w * h * 4 {
            abort(
              "simulate: 'textureLoad' TextureData dimensions/length mismatch",
            )
          }
          let (cx, cy) = tex_xy(args[1], name)
          if cx < 0 || cx >= w || cy < 0 || cy >= h {
            VecF([0.0, 0.0, 0.0, 0.0])
          } else {
            let base = (cy * w + cx) * 4
            VecF([data[base], data[base + 1], data[base + 2], data[base + 3]])
          }
        }
        _ => abort("simulate: 'textureLoad' expects TextureData")
      }
    }
    "textureStore" => {
      need_args(name, args, 3)
      match args[0] {
        TextureData(w, h, data) => {
          if w <= 0 || h <= 0 || data.length() < w * h * 4 {
            abort(
              "simulate: 'textureStore' TextureData dimensions/length mismatch",
            )
          }
          let (cx, cy) = tex_xy(args[1], name)
          let px = comps_of(args[2], name)
          if px.length() != 4 {
            abort("simulate: 'textureStore' expects 4-component color")
          }
          if cx >= 0 && cx < w && cy >= 0 && cy < h {
            let base = (cy * w + cx) * 4
            for i in 0..<4 {
              data[base + i] = px[i]
            }
          }
          Scalar(0.0)
        }
        _ => abort("simulate: 'textureStore' expects TextureData")
      }
    }
    "array" => array_lit_value(args, "array()")
    _ =>
      match sim_bitcast_opt(name, args) {
        Some(v) => v
        None =>
          if is_matrix_ctor(name) {
            make_mat_ctor(name, args)
          } else {
            dispatch_builtin(name, args, orig)
          }
      }
  }
}

///|
fn is_matrix_ctor(name : String) -> Bool {
  match name {
    "mat2x2f"
    | "mat2x3f"
    | "mat2x4f"
    | "mat3x2f"
    | "mat3x3f"
    | "mat3x4f"
    | "mat4x2f"
    | "mat4x3f"
    | "mat4x4f"
    | "mat4f" => true
    _ => false
  }
}

///|
fn need_args(name : String, args : Array[SimValue], n : Int32) -> Unit {
  if args.length() != n {
    abort("simulate: '" + name + "' expects \{n} args, got \{args.length()}")
  }
}

///|
fn need_args_range(
  name : String,
  args : Array[SimValue],
  lo : Int32,
  hi : Int32,
) -> Unit {
  if args.length() < lo || args.length() > hi {
    abort("simulate: '" + name + "' arity mismatch")
  }
}

///|
fn make_vec_ctor(
  name : String,
  args : Array[SimValue],
  n : Int32,
  kind : SimKind,
) -> SimValue {
  let comps : Array[Double] = []
  for a in args {
    for c in comps_of(a, name + "()") {
      comps.push(c)
    }
  }
  if comps.length() == 1 {
    rebuild(kind, true, splat_comps(comps[0], n))
  } else if comps.length() == n {
    rebuild(kind, true, comps)
  } else {
    abort(
      "simulate: '" +
      name +
      "' component count \{comps.length()} does not match \{n}",
    )
  }
}

// ---------------------------------------------------------------------------
// CPU builtin table (gated on the builtin registry)
// ---------------------------------------------------------------------------

///|
fn dispatch_builtin(
  name : String,
  args : Array[SimValue],
  orig : String,
) -> SimValue {
  match builtin_sig(name) {
    None =>
      abort(
        "simulate: unknown callee '" + orig + "' (no builtin '" + name + "')",
      )
    Some(sig) => {
      ignore(sig)
      builtin_impl(name, args)
    }
  }
}

///|
fn a1(name : String, args : Array[SimValue]) -> SimValue {
  need_args(name, args, 1)
  args[0]
}

///|
fn a2(name : String, args : Array[SimValue]) -> (SimValue, SimValue) {
  need_args(name, args, 2)
  (args[0], args[1])
}

///|
fn a3(name : String, args : Array[SimValue]) -> (SimValue, SimValue, SimValue) {
  need_args(name, args, 3)
  (args[0], args[1], args[2])
}

///|
fn builtin_impl(name : String, args : Array[SimValue]) -> SimValue {
  match name {
    // --- Matrix constructors/helpers (flat column-major MatF). ---
    "identity2" => mat_identity(2)
    "identity3" => mat_identity(3)
    "identity4" => mat_identity(4)
    "translation4" => mat_translation(a1(name, args))
    "scaling4" => mat_scaling(a1(name, args))
    "rotationX4" => mat_rotation(0, to_double(a1(name, args), name))
    "rotationY4" => mat_rotation(1, to_double(a1(name, args), name))
    "rotationZ4" => mat_rotation(2, to_double(a1(name, args), name))
    // Order per builtins.mbt: `translate4(m, v)` is
    // `(translation4(v) * m)` (transform on the left).
    "translate4" => {
      let (m, v) = a2(name, args)
      mat_mul(mat_translation(v), m)
    }
    "scale4" => {
      let (m, v) = a2(name, args)
      mat_mul(mat_scaling(v), m)
    }
    "rotateX4" => {
      let (m, a) = a2(name, args)
      mat_mul(mat_rotation(0, to_double(a, name)), m)
    }
    "rotateY4" => {
      let (m, a) = a2(name, args)
      mat_mul(mat_rotation(1, to_double(a, name)), m)
    }
    "rotateZ4" => {
      let (m, a) = a2(name, args)
      mat_mul(mat_rotation(2, to_double(a, name)), m)
    }
    // --- Transcendentals / roots (componentwise, float math). ---
    "sin" => map1(a1(name, args), x => sim_sin(x), name)
    "cos" => map1(a1(name, args), x => sim_cos(x), name)
    "tan" => map1(a1(name, args), x => sim_tan(x), name)
    "asin" => map1(a1(name, args), x => sim_asin(x), name)
    "acos" => map1(a1(name, args), x => sim_acos(x), name)
    "atan" => map1(a1(name, args), x => sim_atan(x), name)
    "atan2" => {
      let (y, x) = a2(name, args)
      map2(y, x, (yy, xx) => sim_atan2(yy, xx), name)
    }
    "sinh" => map1(a1(name, args), x => sim_sinh(x), name)
    "cosh" => map1(a1(name, args), x => sim_cosh(x), name)
    "tanh" => map1(a1(name, args), x => sim_tanh(x), name)
    "asinh" => map1(a1(name, args), x => sim_asinh(x), name)
    "acosh" => map1(a1(name, args), x => sim_acosh(x), name)
    "atanh" => map1(a1(name, args), x => sim_atanh(x), name)
    "exp" => map1(a1(name, args), x => sim_exp(x), name)
    "exp2" => map1(a1(name, args), x => sim_exp2(x), name)
    "log" => map1(a1(name, args), x => sim_log(x), name)
    "log2" => map1(a1(name, args), x => sim_log(x) / sim_ln2(), name)
    "sqrt" => map1(a1(name, args), x => x.sqrt(), name)
    "inversesqrt" => map1(a1(name, args), x => 1.0 / x.sqrt(), name)
    "pow" => {
      let (x, y) = a2(name, args)
      map2(x, y, (xx, yy) => sim_pow(xx, yy), name)
    }
    "ldexp" => {
      let (x, e) = a2(name, args)
      map2(x, e, (xx, ee) => xx * sim_exp2(ee), name)
    }
    "fma" => {
      let (x, y, z) = a3(name, args)
      map3(x, y, z, (xx, yy, zz) => xx * yy + zz, name)
    }
    "quantizeToF16" => map1(a1(name, args), x => quantize_f16(x), name)
    "saturate" => map1(a1(name, args), x => clamp01(x), name)
    "radians" => map1(a1(name, args), x => x * (sim_pi() / 180.0), name)
    "degrees" => map1(a1(name, args), x => x * (180.0 / sim_pi()), name)
    // --- Componentwise common functions. ---
    "abs" => sim_abs_value(a1(name, args))
    "ceil" => map1(a1(name, args), x => x.ceil(), name)
    "floor" => map1(a1(name, args), x => x.floor(), name)
    "trunc" => map1(a1(name, args), x => x.trunc(), name)
    "round" => map1(a1(name, args), x => round_ties_even(x), name)
    "fract" => map1(a1(name, args), x => x - x.floor(), name)
    "sign" =>
      map1(
        a1(name, args),
        x => if x > 0.0 { 1.0 } else if x < 0.0 { -1.0 } else { 0.0 },
        name,
      )
    "min" => {
      let (x, y) = a2(name, args)
      let rk = promote_kind(kind_of(x, name), kind_of(y, name))
      if rk == F32K {
        map2(x, y, (xx, yy) => sim_fmin(xx, yy), name)
      } else {
        map2_i64(x, y, rk, (xx, yy) => if xx < yy { xx } else { yy }, name)
      }
    }
    "max" => {
      let (x, y) = a2(name, args)
      let rk = promote_kind(kind_of(x, name), kind_of(y, name))
      if rk == F32K {
        map2(x, y, (xx, yy) => sim_fmax(xx, yy), name)
      } else {
        map2_i64(x, y, rk, (xx, yy) => if xx > yy { xx } else { yy }, name)
      }
    }
    "clamp" => {
      let (x, lo, hi) = a3(name, args)
      let rk = promote_kind(
        promote_kind(kind_of(x, name), kind_of(lo, name)),
        kind_of(hi, name),
      )
      if rk == F32K {
        map3(x, lo, hi, (xx, l, h) => sim_fmin(sim_fmax(xx, l), h), name)
      } else {
        map3_i64(
          x,
          lo,
          hi,
          rk,
          (xx, l, h) => if xx < l { l } else if xx > h { h } else { xx },
          name,
        )
      }
    }
    "mix" => {
      let (x, y, a) = a3(name, args)
      map3(x, y, a, (xx, yy, aa) => xx * (1.0 - aa) + yy * aa, name)
    }
    "step" => {
      let (edge, x) = a2(name, args)
      map2(edge, x, (e, xx) => if xx < e { 0.0 } else { 1.0 }, name)
    }
    "smoothstep" => {
      let (e0, e1, x) = a3(name, args)
      map3(
        e0,
        e1,
        x,
        (a, b, xx) => {
          let t = clamp01((xx - a) / (b - a))
          t * t * (3.0 - 2.0 * t)
        },
        name,
      )
    }
    // --- Geometric. ---
    "length" => Scalar(vec_length(comps_of(a1(name, args), name)))
    "distance" => {
      let (x, y) = a2(name, args)
      Scalar(vec_distance(comps_of(x, name), comps_of(y, name), name))
    }
    "dot" => {
      let (x, y) = a2(name, args)
      Scalar(vec_dot(comps_of(x, name), comps_of(y, name), name))
    }
    "normalize" => {
      let v = a1(name, args)
      let comps = comps_of(v, name)
      let len = vec_length(comps)
      if len == 0.0 {
        rebuild(F32K, sim_is_vec(v), comps.map(_ => 0.0))
      } else {
        rebuild(F32K, sim_is_vec(v), comps.map(c => c / len))
      }
    }
    "cross" => {
      let (x, y) = a2(name, args)
      cross_impl(comps_of(x, name), comps_of(y, name))
    }
    "reflect" => {
      let (i, n) = a2(name, args)
      let ic = comps_of(i, name)
      let nc = comps_of(n, name)
      let d = vec_dot(nc, ic, name)
      let out : Array[Double] = []
      for idx in 0..<ic.length() {
        out.push(ic[idx] - 2.0 * d * nc[idx])
      }
      rebuild(F32K, sim_is_vec(i) || sim_is_vec(n), out)
    }
    "refract" => {
      let (i, n, eta_v) = a3(name, args)
      let ic = comps_of(i, name)
      let nc = comps_of(n, name)
      if comps_of(eta_v, name).length() != 1 {
        abort("simulate: 'refract' eta must be scalar")
      }
      let eta = to_double(eta_v, name)
      let d = vec_dot(nc, ic, name)
      let k = 1.0 - eta * eta * (1.0 - d * d)
      let out : Array[Double] = []
      if k < 0.0 {
        for c in ic {
          ignore(c)
          out.push(0.0)
        }
      } else {
        let f = eta * d + k.sqrt()
        for idx in 0..<ic.length() {
          out.push(eta * ic[idx] - f * nc[idx])
        }
      }
      rebuild(F32K, sim_is_vec(i) || sim_is_vec(n), out)
    }
    "faceforward" => {
      let (n, i, nref) = a3(name, args)
      let nc = comps_of(n, name)
      let ic = comps_of(i, name)
      let rc = comps_of(nref, name)
      if vec_dot(rc, ic, name) < 0.0 {
        rebuild(F32K, sim_is_vec(n), nc)
      } else {
        rebuild(F32K, sim_is_vec(n), nc.map(c => -c))
      }
    }
    "transpose" => mat_transpose(a1(name, args))
    // --- Selection / logic / comparisons / operator rows. ---
    "select" => {
      let (f, t, c) = a3(name, args)
      match c {
        VecB(mask) =>
          match (f, t) {
            (VecB(fb), VecB(tb)) => {
              if fb.length() != mask.length() || tb.length() != mask.length() {
                abort("simulate: 'select' VecB mask length mismatch")
              }
              let out : Array[Bool] = Array(capacity=mask.length())
              for i in 0..<mask.length() {
                out.push(if mask[i] { tb[i] } else { fb[i] })
              }
              VecB(out)
            }
            _ => {
              let kind = promote_kind(kind_of(f, name), kind_of(t, name))
              let cf = comps_of(f, name)
              let ct = comps_of(t, name)
              if cf.length() != mask.length() || ct.length() != mask.length() {
                abort("simulate: 'select' vector mask length mismatch")
              }
              let out : Array[Double] = Array(capacity=mask.length())
              for i in 0..<mask.length() {
                out.push(if mask[i] { ct[i] } else { cf[i] })
              }
              rebuild(kind, true, out)
            }
          }
        _ => if truthy(c) { t } else { f }
      }
    }
    "all" =>
      match a1(name, args) {
        Bool(b) => Bool(b)
        VecB(bs) => Bool(bs.all(b => b))
        _ => abort("simulate: 'all' expects Bool or VecB")
      }
    "any" =>
      match a1(name, args) {
        Bool(b) => Bool(b)
        VecB(bs) => Bool(bs.any(b => b))
        _ => abort("simulate: 'any' expects Bool or VecB")
      }
    "eq" => {
      let (x, y) = a2(name, args)
      compare(Eq, x, y)
    }
    "ne" => {
      let (x, y) = a2(name, args)
      compare(NotEq, x, y)
    }
    "lt" => {
      let (x, y) = a2(name, args)
      compare(Lt, x, y)
    }
    "le" => {
      let (x, y) = a2(name, args)
      compare(LtEq, x, y)
    }
    "gt" => {
      let (x, y) = a2(name, args)
      compare(Gt, x, y)
    }
    "ge" => {
      let (x, y) = a2(name, args)
      compare(GtEq, x, y)
    }
    "not" => sim_not(a1(name, args))
    "and" => {
      let (x, y) = a2(name, args)
      Bool(truthy(x) && truthy(y))
    }
    "or" => {
      let (x, y) = a2(name, args)
      Bool(truthy(x) || truthy(y))
    }
    "add" => {
      let (x, y) = a2(name, args)
      arith(Add, x, y)
    }
    "sub" => {
      let (x, y) = a2(name, args)
      arith(Sub, x, y)
    }
    "mul" => {
      let (x, y) = a2(name, args)
      arith(Mul, x, y)
    }
    "div" => {
      let (x, y) = a2(name, args)
      arith(Div, x, y)
    }
    "mod" => {
      let (x, y) = a2(name, args)
      arith(Mod, x, y)
    }
    "neg" => sim_neg(a1(name, args))
    "intdiv" => {
      let (x, y) = a2(name, args)
      let rk = if promote_kind(kind_of(x, name), kind_of(y, name)) == U32K {
        U32K
      } else {
        I32K
      }
      map2_i64(
        x,
        y,
        rk,
        fn(xx, yy) {
          if yy == 0L {
            abort("simulate: integer division by zero")
          } else {
            xx / yy
          }
        },
        name,
      )
    }
    "bitShiftLeft" => {
      let (x, y) = a2(name, args)
      shift_op(x, y, true)
    }
    "bitShiftRight" => {
      let (x, y) = a2(name, args)
      shift_op(x, y, false)
    }
    "allEq" => {
      let (x, y) = a2(name, args)
      Bool(sim_equal(x, y))
    }
    "isCloseTo" => {
      need_args_range(name, args, 2, 3)
      let ca = comps_of(args[0], name)
      let cb = comps_of(args[1], name)
      if ca.length() != cb.length() {
        abort("simulate: 'isCloseTo' vector length mismatch")
      }
      let cp = if args.length() == 3 { comps_of(args[2], name) } else { [0.01] }
      let n = broadcast_len(ca.length(), cp.length(), name)
      let mut ok = true
      for i in 0..<n {
        if !((ca[i] - cb[i]).abs() <= cp[i % cp.length()]) {
          ok = false
        }
      }
      Bool(ok)
    }
    "copy" => sim_deep_copy(a1(name, args))
    "arrayLength" =>
      match a1(name, args) {
        VecF(a) => UInt(a.length().to_int64().to_uint())
        VecI(a) => UInt(a.length().to_int64().to_uint())
        VecU(a) => UInt(a.length().to_int64().to_uint())
        VecB(a) => UInt(a.length().to_int64().to_uint())
        Elems(a) => UInt(a.length().to_int64().to_uint())
        _ => abort("simulate: 'arrayLength' expects a vector/array value")
      }
    // --- Integer bit functions. ---
    "countLeadingZeros" =>
      count_map1(a1(name, args), x => count_leading_zeros(x), name)
    "countTrailingZeros" =>
      count_map1(a1(name, args), x => count_trailing_zeros(x), name)
    "countOneBits" => count_map1(a1(name, args), x => count_one_bits(x), name)
    "firstLeadingBit" => first_leading_bit_value(a1(name, args), name)
    "firstTrailingBit" => first_trailing_bit_value(a1(name, args), name)
    "reverseBits" => count_map1(a1(name, args), x => reverse_bits(x), name)
    "extractBits" => {
      let (e, off_v, cnt_v) = a3(name, args)
      extract_bits_value(e, off_v, cnt_v, name)
    }
    "insertBits" => {
      need_args(name, args, 4)
      insert_bits_value(args[0], args[1], args[2], args[3], name)
    }
    "dot4U8Packed" => {
      let (x, y) = a2(name, args)
      UInt(dot4_u8(to_uint32(x, name), to_uint32(y, name)))
    }
    "dot4I8Packed" => {
      let (x, y) = a2(name, args)
      Int(dot4_i8(to_uint32(x, name), to_uint32(y, name)))
    }
    // --- Packing. ---
    "pack4xU8" => pack4x8(a1(name, args), name, PackU8)
    "pack4xU8Clamp" => pack4x8(a1(name, args), name, PackU8Clamp)
    "pack4xI8" => pack4x8(a1(name, args), name, PackI8)
    "pack4xI8Clamp" => pack4x8(a1(name, args), name, PackI8Clamp)
    "pack4x8unorm" => pack4x8(a1(name, args), name, Pack8Unorm)
    "pack4x8snorm" => pack4x8(a1(name, args), name, Pack8Snorm)
    "pack2x16unorm" => pack2x16(a1(name, args), name, false)
    "pack2x16snorm" => pack2x16(a1(name, args), name, true)
    "pack2x16float" => {
      let v = a1(name, args)
      let ca = comps_of(v, name)
      if ca.length() != 2 {
        abort(
          "simulate: 'pack2x16float' expects vec2f, got \{ca.length()} components",
        )
      }
      let lo = double_to_f16_bits(ca[0]).to_uint()
      let hi = double_to_f16_bits(ca[1]).to_uint()
      UInt(lo | (hi << 16))
    }
    "unpack4xU8" => unpack4x8(a1(name, args), name, PackU8)
    "unpack4xI8" => unpack4x8(a1(name, args), name, PackI8)
    "unpack4x8unorm" => unpack4x8(a1(name, args), name, Pack8Unorm)
    "unpack4x8snorm" => unpack4x8(a1(name, args), name, Pack8Snorm)
    "unpack2x16unorm" => unpack2x16(a1(name, args), name, false)
    "unpack2x16snorm" => unpack2x16(a1(name, args), name, true)
    "unpack2x16float" => {
      let bits = to_uint32(a1(name, args), name)
      let lo = (bits & 0xFFFFU).to_uint16()
      let hi = ((bits >> 16) & 0xFFFFU).to_uint16()
      VecF([decl_f16_bits_to_double(lo), decl_f16_bits_to_double(hi)])
    }
    // --- Bitcast aliases. ---
    "bitcastU32toF32" =>
      Scalar(bitcast_u32_to_f32(to_uint32(a1(name, args), name)))
    "bitcastU32toI32" =>
      Int(to_uint32(a1(name, args), name).reinterpret_as_int())
    "bitcastF32toU32" =>
      UInt(bitcast_f32_to_u32(to_double(a1(name, args), name)))
    // --- Registry-known but unsupported in simulate v1. ---
    _ => abort(unsupported_builtin_msg(name))
  }
}

///|
fn unsupported_builtin_msg(name : String) -> String {
  if barrier_builtin(name) {
    "simulate: barrier '" + name + "' unsupported in simulate v1"
  } else if struct_returning_builtin(name) {
    "simulate: struct-returning builtin '" +
    name +
    "' unsupported in simulate v1"
  } else {
    "simulate: builtin '" +
    name +
    "' not implemented in simulate v1 (supported: componentwise float/int math, transcendentals, geometric, bit ops, pack4x8/pack2x16, select/logic)"
  }
}

///|
fn clamp01(x : Double) -> Double {
  if x < 0.0 {
    0.0
  } else if x > 1.0 {
    1.0
  } else {
    x
  }
}

///|
fn round_half_away(x : Double) -> Double {
  if x >= 0.0 {
    (x + 0.5).floor()
  } else {
    (x - 0.5).ceil()
  }
}

// ---------------------------------------------------------------------------
// Geometry helpers
// ---------------------------------------------------------------------------

///|
fn vec_length(comps : Array[Double]) -> Double {
  let mut s = 0.0
  for c in comps {
    s += c * c
  }
  s.sqrt()
}

///|
fn vec_dot(a : Array[Double], b : Array[Double], ctx : String) -> Double {
  if a.length() != b.length() {
    abort("simulate: vector length mismatch in '" + ctx + "'")
  }
  let mut s = 0.0
  for i in 0..<a.length() {
    s += a[i] * b[i]
  }
  s
}

///|
fn vec_distance(a : Array[Double], b : Array[Double], ctx : String) -> Double {
  if a.length() != b.length() {
    abort("simulate: vector length mismatch in '" + ctx + "'")
  }
  let mut s = 0.0
  for i in 0..<a.length() {
    let d = a[i] - b[i]
    s += d * d
  }
  s.sqrt()
}

///|
fn cross_impl(a : Array[Double], b : Array[Double]) -> SimValue {
  if a.length() != 3 || b.length() != 3 {
    abort("simulate: 'cross' expects vec3 operands")
  }
  VecF([
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ])
}

// ---------------------------------------------------------------------------
// Integer bit helpers (on UInt32 components)
// ---------------------------------------------------------------------------

///|
fn uint_comps(v : SimValue, ctx : String) -> (Bool, Array[UInt32]) {
  match v {
    MatF(_, _, _) =>
      abort("simulate: matrix used as integer bits (" + ctx + ")")
    Scalar(x) => (false, [x.to_int64().to_uint()])
    Int(x) => (false, [x.reinterpret_as_uint()])
    UInt(x) => (false, [x])
    VecF(a) => (true, a.map(x => x.to_int64().to_uint()))
    VecI(a) => (true, a.map(x => x.reinterpret_as_uint()))
    VecU(a) => (true, a.copy())
    Bool(_) | VecB(_) =>
      abort("simulate: Bool/VecB used as integer (" + ctx + ")")
    Struct(_) | Elems(_) | TextureData(_, _, _) =>
      abort("simulate: non-integer used as integer (" + ctx + ")")
  }
}

///|
/// `count*`/`reverseBits` map preserving the operand family
/// (WGSL: `i32`/`vecNi` overloads return `i32`/`vecNi`, unsigned
/// overloads return `u32`/`vecNu`), following
/// `first_leading_bit_value`'s pattern.
fn count_map1(v : SimValue, f : (UInt32) -> UInt32, ctx : String) -> SimValue {
  match v {
    Int(x) => Int(f(x.reinterpret_as_uint()).reinterpret_as_int())
    VecI(a) => VecI(a.map(x => f(x.reinterpret_as_uint()).reinterpret_as_int()))
    UInt(x) => UInt(f(x))
    VecU(a) => VecU(a.map(x => f(x)))
    Scalar(x) => UInt(f(x.to_int64().to_uint()))
    VecF(a) => VecU(a.map(x => f(x.to_int64().to_uint())))
    _ => abort("simulate: integer count operand unsupported (" + ctx + ")")
  }
}

///|
fn uint_map3(
  a : SimValue,
  b : SimValue,
  c : SimValue,
  f : (UInt32, UInt32, UInt32) -> UInt32,
  ctx : String,
) -> SimValue {
  let (va, ca) = uint_comps(a, ctx)
  let (_, cb) = uint_comps(b, ctx)
  let (_, cc) = uint_comps(c, ctx)
  let n = broadcast_len(
    broadcast_len(ca.length(), cb.length(), ctx),
    cc.length(),
    ctx,
  )
  let out : Array[UInt32] = []
  for i in 0..<n {
    out.push(f(ca[i % ca.length()], cb[i % cb.length()], cc[i % cc.length()]))
  }
  if va || sim_is_vec(b) || sim_is_vec(c) {
    VecU(out)
  } else {
    UInt(out[0])
  }
}

///|
fn uint_map4(
  a : SimValue,
  b : SimValue,
  c : SimValue,
  d : SimValue,
  f : (UInt32, UInt32, UInt32, UInt32) -> UInt32,
  ctx : String,
) -> SimValue {
  let (va, ca) = uint_comps(a, ctx)
  let (_, cb) = uint_comps(b, ctx)
  let (_, cc) = uint_comps(c, ctx)
  let (_, cd) = uint_comps(d, ctx)
  let n = broadcast_len(
    broadcast_len(
      broadcast_len(ca.length(), cb.length(), ctx),
      cc.length(),
      ctx,
    ),
    cd.length(),
    ctx,
  )
  let out : Array[UInt32] = []
  for i in 0..<n {
    out.push(
      f(
        ca[i % ca.length()],
        cb[i % cb.length()],
        cc[i % cc.length()],
        cd[i % cd.length()],
      ),
    )
  }
  if va || sim_is_vec(b) || sim_is_vec(c) || sim_is_vec(d) {
    VecU(out)
  } else {
    UInt(out[0])
  }
}

///|
/// MoonBit has no unary `~`; complement is `x ^ all-ones`
/// (equivalently `-x - 1` for signed).
fn bit_not_i32(x : Int32) -> Int32 {
  x ^ -1
}

///|
fn bit_not_u32(x : UInt32) -> UInt32 {
  x ^ 0xFFFFFFFFU
}

///|
fn ush(x : UInt32, n : Int32) -> UInt32 {
  // Logical (unsigned) right shift.
  if n >= 32 {
    0U
  } else if n <= 0 {
    x
  } else {
    x >> n
  }
}

///|
fn count_leading_zeros(x : UInt32) -> UInt32 {
  if x == 0U {
    32U
  } else {
    let mut n = 0
    let mut v = x
    while (v & 0x80000000U) == 0U {
      n += 1
      v = v << 1
    }
    n.to_int64().to_uint()
  }
}

///|
fn count_trailing_zeros(x : UInt32) -> UInt32 {
  if x == 0U {
    32U
  } else {
    let mut n = 0
    let mut v = x
    while (v & 1U) == 0U {
      n += 1
      v = ush(v, 1)
    }
    n.to_int64().to_uint()
  }
}

///|
fn count_one_bits(x : UInt32) -> UInt32 {
  let mut n = 0
  let mut v = x
  while v != 0U {
    if (v & 1U) == 1U {
      n += 1
    }
    v = ush(v, 1)
  }
  n.to_int64().to_uint()
}

///|
fn first_leading_bit(x : UInt32) -> UInt32 {
  if x == 0U {
    0xFFFFFFFFU
  } else {
    (31 - count_leading_zeros(x).reinterpret_as_int()).to_int64().to_uint()
  }
}

///|
fn first_trailing_bit(x : UInt32) -> UInt32 {
  if x == 0U {
    0xFFFFFFFFU
  } else {
    count_trailing_zeros(x)
  }
}

///|
fn reverse_bits(x : UInt32) -> UInt32 {
  let mut r = 0U
  let mut v = x
  for _ in 0..<32 {
    r = (r << 1) | (v & 1U)
    v = ush(v, 1)
  }
  r
}

///|
fn bit_mask(count : UInt32) -> UInt32 {
  let c = count.reinterpret_as_int()
  if c >= 32 {
    0xFFFFFFFFU
  } else if c <= 0 {
    0U
  } else {
    (1U << c) - 1U
  }
}

///|
fn umin32(a : UInt32, b : UInt32) -> UInt32 {
  if a < b {
    a
  } else {
    b
  }
}

///|
fn extract_bits(e : UInt32, offset : UInt32, count : UInt32) -> UInt32 {
  let off = umin32(offset, 32U)
  let c = umin32(count, 32U - off)
  ush(e, off.reinterpret_as_int()) & bit_mask(c)
}

///|
fn extract_bits_i32(x : Int32, offset : UInt32, count : UInt32) -> Int32 {
  let o = umin32(offset, 32U)
  let c = umin32(count, 32U - o)
  if c == 0U {
    return 0
  }
  let ux = x.reinterpret_as_uint()
  let shifted = ush(ux, o.reinterpret_as_int()) & bit_mask(c)
  let sign_bit = shifted & (1U << (c.reinterpret_as_int() - 1))
  // Guard `c < 32U`: shifting by 32 would wrap to <<0 and corrupt
  // every negative i32 into -1.
  if sign_bit != 0U && c < 32U {
    (shifted | (0xFFFFFFFFU << c.reinterpret_as_int())).reinterpret_as_int()
  } else {
    shifted.reinterpret_as_int()
  }
}

///|
fn insert_bits(
  base : UInt32,
  ins : UInt32,
  offset : UInt32,
  count : UInt32,
) -> UInt32 {
  let off = umin32(offset, 32U)
  let c = umin32(count, 32U - off)
  if c == 0U || off >= 32U {
    return base
  }
  let shifted_mask = bit_mask(c) << off.reinterpret_as_int()
  (base & bit_not_u32(shifted_mask)) |
  ((ins << off.reinterpret_as_int()) & shifted_mask)
}

///|
fn byte_at(x : UInt32, i : Int32) -> UInt32 {
  ush(x, i * 8) & 0xFFU
}

///|
fn dot4_u8(a : UInt32, b : UInt32) -> UInt32 {
  let mut s = 0U
  for i in 0..<4 {
    s += byte_at(a, i) * byte_at(b, i)
  }
  s
}

///|
fn signed_byte_at(x : UInt32, i : Int32) -> Int32 {
  let b = byte_at(x, i).reinterpret_as_int()
  if b >= 128 {
    b - 256
  } else {
    b
  }
}

///|
fn dot4_i8(a : UInt32, b : UInt32) -> Int32 {
  let mut s = 0
  for i in 0..<4 {
    s += signed_byte_at(a, i) * signed_byte_at(b, i)
  }
  s
}

// ---------------------------------------------------------------------------
// Packing helpers
// ---------------------------------------------------------------------------

///|
priv enum PackMode {
  PackU8
  PackU8Clamp
  PackI8
  PackI8Clamp
  Pack8Unorm
  Pack8Snorm
}

///|
fn pack_byte(c : Double, mode : PackMode) -> UInt32 {
  match mode {
    PackU8 => c.to_int64().to_uint() & 0xFFU
    PackU8Clamp => {
      let clamped = if c < 0.0 { 0.0 } else if c > 255.0 { 255.0 } else { c }
      round_half_away(clamped).to_int64().to_uint() & 0xFFU
    }
    PackI8 => c.to_int64().to_uint() & 0xFFU
    PackI8Clamp => {
      let r = round_half_away(c)
      let clamped = if r < -128.0 {
        -128.0
      } else if r > 127.0 {
        127.0
      } else {
        r
      }
      clamped.to_int64().to_uint() & 0xFFU
    }
    Pack8Unorm => {
      let v = round_half_away(clamp01(c) * 255.0)
      v.to_int64().to_uint() & 0xFFU
    }
    Pack8Snorm => {
      let cl = if c < -1.0 { -1.0 } else if c > 1.0 { 1.0 } else { c }
      let v = round_half_away(cl * 127.0)
      v.to_int64().to_uint() & 0xFFU
    }
  }
}

///|
fn pack4x8(v : SimValue, name : String, mode : PackMode) -> SimValue {
  let comps = comps_of(v, name)
  if comps.length() != 4 {
    abort("simulate: '" + name + "' expects vec4")
  }
  let mut r = 0U
  for i in 0..<4 {
    r = r | (pack_byte(comps[i], mode) << (i * 8))
  }
  UInt(r)
}

///|
fn unpack4x8(v : SimValue, name : String, mode : PackMode) -> SimValue {
  let x = to_uint32(v, name)
  match mode {
    PackU8 => VecU([byte_at(x, 0), byte_at(x, 1), byte_at(x, 2), byte_at(x, 3)])
    PackI8 =>
      VecI([
        signed_byte_at(x, 0),
        signed_byte_at(x, 1),
        signed_byte_at(x, 2),
        signed_byte_at(x, 3),
      ])
    Pack8Unorm =>
      VecF([
        byte_at(x, 0).to_int64().to_double() / 255.0,
        byte_at(x, 1).to_int64().to_double() / 255.0,
        byte_at(x, 2).to_int64().to_double() / 255.0,
        byte_at(x, 3).to_int64().to_double() / 255.0,
      ])
    Pack8Snorm =>
      VecF([
        (signed_byte_at(x, 0).to_int64().to_double() / 127.0).max(-1.0),
        (signed_byte_at(x, 1).to_int64().to_double() / 127.0).max(-1.0),
        (signed_byte_at(x, 2).to_int64().to_double() / 127.0).max(-1.0),
        (signed_byte_at(x, 3).to_int64().to_double() / 127.0).max(-1.0),
      ])
    _ => abort("simulate: bad unpack mode")
  }
}

///|
fn pack2x16(v : SimValue, name : String, snorm : Bool) -> SimValue {
  let comps = comps_of(v, name)
  if comps.length() != 2 {
    abort("simulate: '" + name + "' expects vec2")
  }
  let conv = fn(c : Double) {
    if snorm {
      let cl = if c < -1.0 { -1.0 } else if c > 1.0 { 1.0 } else { c }
      round_half_away(cl * 32767.0).to_int64().to_uint() & 0xFFFFU
    } else {
      round_half_away(clamp01(c) * 65535.0).to_int64().to_uint() & 0xFFFFU
    }
  }
  UInt(conv(comps[0]) | (conv(comps[1]) << 16))
}

///|
fn unpack2x16(v : SimValue, name : String, snorm : Bool) -> SimValue {
  let x = to_uint32(v, name)
  let lo = x & 0xFFFFU
  let hi = ush(x, 16) & 0xFFFFU
  if snorm {
    let s = fn(u : UInt32) {
      let s16 = u.reinterpret_as_int()
      let signed = if s16 >= 32768 { s16 - 65536 } else { s16 }
      (signed.to_int64().to_double() / 32767.0).max(-1.0)
    }
    VecF([s(lo), s(hi)])
  } else {
    VecF([
      lo.to_int64().to_double() / 65535.0,
      hi.to_int64().to_double() / 65535.0,
    ])
  }
}

///|
fn value_bits_u32(v : SimValue, ctx : String) -> (Bool, Array[UInt32]) {
  match v {
    Scalar(x) => (false, [Float::from_double(x).reinterpret_as_uint()])
    VecF(a) => (true, a.map(x => Float::from_double(x).reinterpret_as_uint()))
    Int(x) => (false, [x.reinterpret_as_uint()])
    VecI(a) => (true, a.map(x => x.reinterpret_as_uint()))
    UInt(x) => (false, [x])
    VecU(a) => (true, a.copy())
    _ => abort("simulate: bitcast operand unsupported (" + ctx + ")")
  }
}

///|
fn sim_bitcast_opt(name : String, args : Array[SimValue]) -> SimValue? {
  if name == "bitcastI32toF32" {
    let v = a1(name, args)
    return Some(Scalar(bitcast_u32_to_f32(to_uint32(v, name))))
  }
  if name == "bitcastF32toI32" {
    let v = a1(name, args)
    return Some(
      Int(bitcast_f32_to_u32(to_double(v, name)).reinterpret_as_int()),
    )
  }
  if name == "bitcastI32toU32" {
    let v = a1(name, args)
    return Some(UInt(to_int32(v, name).reinterpret_as_uint()))
  }
  let target : (SimKind, Int32)? = match name {
    "bitcast_f32" => Some((F32K, 1))
    "bitcast_i32" => Some((I32K, 1))
    "bitcast_u32" => Some((U32K, 1))
    "bitcast_vec2f" => Some((F32K, 2))
    "bitcast_vec3f" => Some((F32K, 3))
    "bitcast_vec4f" => Some((F32K, 4))
    "bitcast_vec2i" => Some((I32K, 2))
    "bitcast_vec3i" => Some((I32K, 3))
    "bitcast_vec4i" => Some((I32K, 4))
    "bitcast_vec2u" => Some((U32K, 2))
    "bitcast_vec3u" => Some((U32K, 3))
    "bitcast_vec4u" => Some((U32K, 4))
    _ => None
  }
  match target {
    None => None
    Some((kind, width)) => {
      let v = a1(name, args)
      let (_, bits) = value_bits_u32(v, name)
      if bits.length() != width {
        abort("simulate: '\{name}' bit width mismatch")
      }
      Some(
        match kind {
          F32K =>
            if width == 1 {
              Scalar(Float::reinterpret_from_uint(bits[0]).to_double())
            } else {
              VecF(bits.map(b => Float::reinterpret_from_uint(b).to_double()))
            }
          I32K =>
            if width == 1 {
              Int(bits[0].reinterpret_as_int())
            } else {
              VecI(bits.map(b => b.reinterpret_as_int()))
            }
          U32K => if width == 1 { UInt(bits[0]) } else { VecU(bits) }
        },
      )
    }
  }
}

///|
fn sim_fmin(x : Double, y : Double) -> Double {
  if x != x {
    y
  } else if y != y {
    x
  } else if x < y {
    x
  } else {
    y
  }
}

///|
fn sim_fmax(x : Double, y : Double) -> Double {
  if x != x {
    y
  } else if y != y {
    x
  } else if x > y {
    x
  } else {
    y
  }
}

///|
fn bitcast_f32_to_u32(x : Double) -> UInt32 {
  Float::from_double(x).reinterpret_as_uint()
}

///|
fn bitcast_u32_to_f32(x : UInt32) -> Double {
  Float::reinterpret_from_uint(x).to_double()
}

///|
// ---------------------------------------------------------------------------
// Transcendentals (delegated to moonbitlang/core/math)
// ---------------------------------------------------------------------------

///|
fn sim_pi() -> Double {
  3.14159265358979323846
}

///|
fn sim_ln2() -> Double {
  0.69314718055994530942
}

///|
fn sim_nan() -> Double {
  0.0 / 0.0
}

///|
fn sim_exp(x : Double) -> Double {
  @libm.exp(x)
}

///|
fn sim_exp2(x : Double) -> Double {
  @libm.pow(2.0, x)
}

///|
fn sim_pow(x : Double, y : Double) -> Double {
  @libm.pow(x, y)
}

///|
fn sim_sin(x : Double) -> Double {
  @libm.sin(x)
}

///|
fn sim_cos(x : Double) -> Double {
  @libm.cos(x)
}

///|
fn sim_tan(x : Double) -> Double {
  @libm.tan(x)
}

///|
fn sim_atan(x : Double) -> Double {
  @libm.atan(x)
}

///|
fn sim_atan2(y : Double, x : Double) -> Double {
  @libm.atan2(y, x)
}

///|
fn sim_asin(x : Double) -> Double {
  @libm.asin(x)
}

///|
fn sim_acos(x : Double) -> Double {
  @libm.acos(x)
}

///|
fn sim_sinh(x : Double) -> Double {
  @libm.sinh(x)
}

///|
fn sim_cosh(x : Double) -> Double {
  @libm.cosh(x)
}

///|
fn sim_tanh(x : Double) -> Double {
  @libm.tanh(x)
}

///|
fn sim_log(x : Double) -> Double {
  @libm.ln(x)
}

///|
fn sim_asinh(x : Double) -> Double {
  @libm.asinh(x)
}

///|
fn sim_acosh(x : Double) -> Double {
  @libm.acosh(x)
}

///|
fn sim_atanh(x : Double) -> Double {
  @libm.atanh(x)
}

///|
/// Whether a value is a (f32) matrix.
fn is_mat_value(v : SimValue) -> Bool {
  match v {
    MatF(_, _, _) => true
    _ => false
  }
}

///|
fn mat_zeros(cols : Int32, rows : Int32) -> SimValue {
  let comps : Array[Double] = []
  for _ in 0..<(cols * rows) {
    comps.push(0.0)
  }
  MatF(cols, rows, comps)
}

///|
fn mat_of_len(
  v : SimValue,
  cols : Int32,
  rows : Int32,
  ctx : String,
) -> SimValue {
  match v {
    MatF(c, r, _) =>
      if c == cols && r == rows {
        v
      } else {
        abort("simulate: matrix shape mismatch (" + ctx + ")")
      }
    _ => abort("simulate: matrix shape mismatch (" + ctx + ")")
  }
}

///|
fn mat_dims(name : String) -> (Int32, Int32) {
  if name == "mat4f" {
    return (4, 4)
  }
  let chars : Array[Char] = name.iter().collect()
  let cols = chars[3].to_int() - '0'.to_int()
  let rows = chars[5].to_int() - '0'.to_int()
  (cols.to_int(), rows.to_int())
}

///|
fn make_mat_ctor(name : String, args : Array[SimValue]) -> SimValue {
  let (cols, rows) = mat_dims(name)
  if args.length() == 0 {
    return mat_zeros(cols, rows)
  }
  if args.length() == 1 {
    match args[0] {
      MatF(c, r, comps) => {
        if c == cols && r == rows {
          return MatF(cols, rows, comps.copy())
        }
        abort("simulate: '" + name + "' copy ctor dimension mismatch")
      }
      Scalar(s) => {
        let comps : Array[Double] = []
        for _ in 0..<(cols * rows) {
          comps.push(0.0)
        }
        let d = if cols < rows { cols } else { rows }
        for i in 0..<d {
          comps[i * rows + i] = s
        }
        return MatF(cols, rows, comps)
      }
      _ => ()
    }
  }
  let comps : Array[Double] = []
  for a in args {
    for c in comps_of(a, name + "()") {
      comps.push(c)
    }
  }
  if comps.length() != cols * rows {
    abort(
      "simulate: '" +
      name +
      "' expects \{cols * rows} components, got \{comps.length()}",
    )
  }
  MatF(cols, rows, comps)
}

///|
fn mat_identity(n : Int32) -> SimValue {
  let comps : Array[Double] = []
  for _ in 0..<(n * n) {
    comps.push(0.0)
  }
  for i in 0..<n {
    comps[i * n + i] = 1.0
  }
  MatF(n, n, comps)
}

///|
fn mat_translation(v : SimValue) -> SimValue {
  let c = comps_of(v, "translation4")
  if c.length() != 3 {
    abort("simulate: translation4 expects a vec3")
  }
  MatF(4, 4, [
    1.0,
    0.0,
    0.0,
    0.0,
    0.0,
    1.0,
    0.0,
    0.0,
    0.0,
    0.0,
    1.0,
    0.0,
    c[0],
    c[1],
    c[2],
    1.0,
  ])
}

///|
fn mat_scaling(v : SimValue) -> SimValue {
  let c = comps_of(v, "scaling4")
  if c.length() != 3 {
    abort("simulate: scaling4 expects a vec3")
  }
  MatF(4, 4, [
    c[0],
    0.0,
    0.0,
    0.0,
    0.0,
    c[1],
    0.0,
    0.0,
    0.0,
    0.0,
    c[2],
    0.0,
    0.0,
    0.0,
    0.0,
    1.0,
  ])
}

///|
fn mat_rotation(axis : Int32, angle : Double) -> SimValue {
  let c = sim_cos(angle)
  let s = sim_sin(angle)
  match axis {
    0 =>
      MatF(4, 4, [
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        c,
        s,
        0.0,
        0.0,
        -s,
        c,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
      ])
    1 =>
      MatF(4, 4, [
        c,
        0.0,
        -s,
        0.0,
        0.0,
        1.0,
        0.0,
        0.0,
        s,
        0.0,
        c,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
      ])
    _ =>
      MatF(4, 4, [
        c,
        s,
        0.0,
        0.0,
        -s,
        c,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
      ])
  }
}

///|
fn mat_mul_values(
  ca : Int32,
  ra : Int32,
  aa : Array[Double],
  cb : Int32,
  rb : Int32,
  bb : Array[Double],
) -> SimValue {
  if ca != rb {
    abort("simulate: matrix multiply dimension mismatch")
  }
  let out : Array[Double] = []
  for c in 0..<cb {
    for r in 0..<ra {
      let mut sum = 0.0
      for k in 0..<ca {
        sum = sum + aa[k * ra + r] * bb[c * rb + k]
      }
      out.push(sum)
    }
  }
  MatF(cb, ra, out)
}

///|
fn mat_transpose(v : SimValue) -> SimValue {
  match v {
    MatF(cols, rows, aa) => {
      let out : Array[Double] = []
      for c in 0..<rows {
        for r in 0..<cols {
          out.push(aa[r * rows + c])
        }
      }
      MatF(rows, cols, out)
    }
    _ => abort("simulate: 'transpose' expects a matrix")
  }
}

///|
fn mat_mul(a : SimValue, b : SimValue) -> SimValue {
  match (a, b) {
    (MatF(ca, ra, aa), MatF(cb, rb, bb)) =>
      mat_mul_values(ca, ra, aa, cb, rb, bb)
    _ => abort("simulate: matrix multiply expects two matrices")
  }
}

///|
fn mat_binop(op : BinOp, a : SimValue, b : SimValue) -> SimValue {
  match (a, b) {
    (MatF(ca, ra, aa), MatF(cb, rb, bb)) =>
      match op {
        Mul => mat_mul_values(ca, ra, aa, cb, rb, bb)
        Add | Sub => {
          if ca != cb || ra != rb {
            abort("simulate: matrix add/sub dimension mismatch")
          }
          let out : Array[Double] = []
          for i in 0..<aa.length() {
            out.push(if op == Add { aa[i] + bb[i] } else { aa[i] - bb[i] })
          }
          MatF(ca, ra, out)
        }
        Eq | NotEq => {
          if ca != cb || ra != rb {
            abort("simulate: matrix equality dimension mismatch")
          }
          let mut eq = true
          for i in 0..<aa.length() {
            if aa[i] != bb[i] {
              eq = false
            }
          }
          Bool(if op == Eq { eq } else { !eq })
        }
        _ => abort("simulate: matrix binary op unsupported")
      }
    (MatF(cols, rows, aa), VecF(v)) =>
      match op {
        Mul => {
          if v.length() != cols {
            abort("simulate: matrix*vector dimension mismatch")
          }
          let out : Array[Double] = []
          for r in 0..<rows {
            let mut sum = 0.0
            for k in 0..<cols {
              sum = sum + aa[k * rows + r] * v[k]
            }
            out.push(sum)
          }
          VecF(out)
        }
        _ => abort("simulate: matrix*vector op unsupported")
      }
    (VecF(v), MatF(cols, rows, aa)) =>
      match op {
        Mul => {
          if v.length() != rows {
            abort("simulate: vector*matrix dimension mismatch")
          }
          let out : Array[Double] = []
          for c in 0..<cols {
            let mut sum = 0.0
            for r in 0..<rows {
              sum = sum + v[r] * aa[c * rows + r]
            }
            out.push(sum)
          }
          VecF(out)
        }
        _ => abort("simulate: vector*matrix op unsupported")
      }
    (MatF(cols, rows, aa), Scalar(s)) => {
      let out : Array[Double] = []
      for x in aa {
        out.push(
          match op {
            Mul => x * s
            Add => x + s
            Sub => x - s
            Div => x / s
            _ => abort("simulate: matrix/scalar op unsupported")
          },
        )
      }
      MatF(cols, rows, out)
    }
    (Scalar(s), MatF(cols, rows, aa)) => {
      let out : Array[Double] = []
      for x in aa {
        out.push(
          match op {
            Mul => s * x
            Add => s + x
            Sub => s - x
            Div => s / x
            _ => abort("simulate: scalar/matrix op unsupported")
          },
        )
      }
      MatF(cols, rows, out)
    }
    _ => abort("simulate: matrix binary op with non-matrix operand")
  }
}

///|
fn frexp_value(name : String, args : Array[SimValue]) -> SimValue {
  need_args(name, args, 1)
  // Vector operands abort: WGSL `frexp(vec)` returns a struct
  // `{ fract: vecNf, exp: vecNi }`, which has no `SimValue`
  // representation (the scalar case packs into `VecF([f, e])`
  // only so `.mantissa`/`.exp` member access can read it back).
  match args[0] {
    VecF(_) | VecI(_) | VecU(_) =>
      abort(
        "simulate: 'frexp' on a vector operand unsupported in simulate v1 (struct return has no SimValue representation; use scalar frexp)",
      )
    _ => ()
  }
  let x = to_double(args[0], name)
  if x == 0.0 || x != x || x == 1.0 / 0.0 || x == -1.0 / 0.0 {
    return VecF([x, 0.0])
  }
  let bits = x.reinterpret_as_uint64()
  let exp_bits = ((bits >> 52) & 0x7FFUL).to_int()
  if exp_bits == 0 {
    let scaled = x * 4503599627370496.0
    let sbits = scaled.reinterpret_as_uint64()
    let sexp = ((sbits >> 52) & 0x7FFUL).to_int()
    let e = sexp - 1022 - 52
    let mbits = (sbits & 0x800F_FFFF_FFFF_FFFFUL) | (1022UL << 52)
    VecF([mbits.reinterpret_as_double(), e.to_double()])
  } else {
    let e = exp_bits - 1022
    let mbits = (bits & 0x800F_FFFF_FFFF_FFFFUL) | (1022UL << 52)
    VecF([mbits.reinterpret_as_double(), e.to_double()])
  }
}

///|
fn modf_value(name : String, args : Array[SimValue]) -> SimValue {
  need_args(name, args, 1)
  // See `frexp_value`: vector struct returns have no `SimValue`
  // representation, so vector operands abort with this message.
  match args[0] {
    VecF(_) | VecI(_) | VecU(_) =>
      abort(
        "simulate: 'modf' on a vector operand unsupported in simulate v1 (struct return has no SimValue representation; use scalar modf)",
      )
    _ => ()
  }
  let x = to_double(args[0], name)
  let whole = if x >= 0.0 { @libm.floor(x) } else { -@libm.floor(-x) }
  VecF([x - whole, whole])
}

///|
/// WGSL `quantizeToF16`: round-to-nearest-even to f16 precision via
/// the schema layer's exact bit conversion, flushing f16
/// subnormals to signed zero.
fn quantize_f16(x : Double) -> Double {
  let bits = double_to_f16_bits(x)
  let exp = (bits >> 10) & 0x1F
  let mant = bits & 0x03FF
  if exp == 0 && mant != 0 {
    if bits >> 15 == 1 {
      -0.0
    } else {
      0.0
    }
  } else {
    decl_f16_bits_to_double(bits)
  }
}

///|
/// WGSL `round`: round to nearest, ties to even.
fn round_ties_even(x : Double) -> Double {
  if x != x || x == 1.0 / 0.0 || x == -1.0 / 0.0 {
    return x
  }
  if x >= 4503599627370496.0 || x <= -4503599627370496.0 {
    return x
  }
  let f = @libm.floor(x)
  let d = x - f
  if d < 0.5 {
    f
  } else if d > 0.5 {
    f + 1.0
  } else if f.to_int64() % 2L == 0L {
    f
  } else {
    f + 1.0
  }
}

///|
fn first_leading_bit_value(v : SimValue, ctx : String) -> SimValue {
  match v {
    Int(x) => Int(first_leading_bit_i32(x))
    VecI(a) => VecI(a.map(x => first_leading_bit_i32(x)))
    UInt(x) => UInt(first_leading_bit(x))
    VecU(a) => VecU(a.map(x => first_leading_bit(x)))
    Scalar(x) => UInt(first_leading_bit(x.to_int64().to_uint()))
    VecF(a) => VecU(a.map(x => first_leading_bit(x.to_int64().to_uint())))
    _ => abort("simulate: firstLeadingBit operand unsupported (" + ctx + ")")
  }
}

///|
fn first_leading_bit_i32(x : Int32) -> Int32 {
  let ux = x.reinterpret_as_uint()
  let smask = 0U - (ux >> 31)
  let d = ux ^ smask
  if d == 0U {
    -1
  } else {
    31 - count_leading_zeros(d).reinterpret_as_int()
  }
}

///|
fn first_trailing_bit_value(v : SimValue, ctx : String) -> SimValue {
  match v {
    Int(x) => Int(first_trailing_bit_i32(x))
    VecI(a) => VecI(a.map(x => first_trailing_bit_i32(x)))
    UInt(x) => UInt(first_trailing_bit(x))
    VecU(a) => VecU(a.map(x => first_trailing_bit(x)))
    Scalar(x) => UInt(first_trailing_bit(x.to_int64().to_uint()))
    VecF(a) => VecU(a.map(x => first_trailing_bit(x.to_int64().to_uint())))
    _ => abort("simulate: firstTrailingBit operand unsupported (" + ctx + ")")
  }
}

///|
fn first_trailing_bit_i32(x : Int32) -> Int32 {
  // No sign-mask flip (that belongs only to firstLeadingBit):
  // the lowest set bit index, -1 iff x == 0.
  if x == 0 {
    -1
  } else {
    count_trailing_zeros(x.reinterpret_as_uint()).reinterpret_as_int()
  }
}

///|
fn extract_bits_value(
  e : SimValue,
  off_v : SimValue,
  cnt_v : SimValue,
  ctx : String,
) -> SimValue {
  let (o, c) = (to_uint32(off_v, ctx), to_uint32(cnt_v, ctx))
  match e {
    Int(x) => Int(extract_bits_i32(x, o, c))
    VecI(a) => VecI(a.map(x => extract_bits_i32(x, o, c)))
    _ =>
      uint_map3(e, off_v, cnt_v, (ee, oo, cc) => extract_bits(ee, oo, cc), ctx)
  }
}

///|
fn insert_bits_value(
  e : SimValue,
  ins : SimValue,
  off_v : SimValue,
  cnt_v : SimValue,
  ctx : String,
) -> SimValue {
  let (o, c) = (to_uint32(off_v, ctx), to_uint32(cnt_v, ctx))
  match (e, ins) {
    (Int(x), Int(y)) => Int(insert_bits_i32(x, y, o, c))
    (VecI(a), VecI(b)) => {
      if a.length() != b.length() {
        abort("simulate: insertBits vec length mismatch")
      }
      let out : Array[Int32] = []
      for i in 0..<a.length() {
        out.push(insert_bits_i32(a[i], b[i], o, c))
      }
      VecI(out)
    }
    _ =>
      uint_map4(
        e,
        ins,
        off_v,
        cnt_v,
        (ee, ii, oo, cc) => insert_bits(ee, ii, oo, cc),
        ctx,
      )
  }
}

///|
fn insert_bits_i32(
  base : Int32,
  ins : Int32,
  offset : UInt32,
  count : UInt32,
) -> Int32 {
  let o = umin32(offset, 32U)
  let c = umin32(count, 32U - o)
  if c == 0U || o >= 32U {
    return base
  }
  let off = o.reinterpret_as_int()
  let shifted_mask = bit_mask(c) << off
  let bu = base.reinterpret_as_uint()
  let iu = ins.reinterpret_as_uint()
  let r = (bu & bit_not_u32(shifted_mask)) | ((iu << off) & shifted_mask)
  r.reinterpret_as_int()
}
