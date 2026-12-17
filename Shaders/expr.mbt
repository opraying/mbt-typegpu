///|
/// Composable, immutable WGSL fragment expression IR (`ShaderExpr`) and emitter
/// context (`ShaderEmitCtx`) for the declarative shader composition engine.

///|
/// Monotonic counter used to assign unique memo keys to `as_local` expressions.
let next_hoist_id : Ref[Int32] = Ref(0)

///|
/// Mutable lowering context threaded through `ShaderExpr` emission for a
/// single pass: accumulates preamble `let` statements, transitive `GpuFn`
/// dependencies, sampled texture keys, and shared sampler usages.
pub struct ShaderEmitCtx {
  preamble : Array[@TypeGpu.Stmt]
  deps : Array[@TypeGpu.GpuFn]
  reads : Array[String]
  samplers : Array[SharedSamplerKind]
  mut next_id : Int32
  priv memo : Map[Int32, String]
  priv dep_names : Map[String, Bool]
}

///|
/// Create a fresh, empty `ShaderEmitCtx`.
pub fn ShaderEmitCtx::new() -> ShaderEmitCtx {
  {
    preamble: [],
    deps: [],
    reads: [],
    samplers: [],
    next_id: 0,
    memo: Map([]),
    dep_names: Map([]),
  }
}

///|
/// Allocate the next unique integer identifier within `self`.
pub fn ShaderEmitCtx::fresh_id(self : ShaderEmitCtx) -> Int32 {
  let id = self.next_id
  self.next_id += 1
  id
}

///|
/// Allocate a fresh, WGSL-safe local variable name seeded from `hint`.
pub fn ShaderEmitCtx::fresh_local(
  self : ShaderEmitCtx,
  hint : String,
) -> String {
  let id = self.fresh_id()
  let clean = sanitize_id(hint)
  let base = if clean.is_empty() || clean.has_prefix("__") {
    "tmp"
  } else {
    let first = clean.code_unit_at(0)
    if first >= 0x30 && first <= 0x39 {
      "v_" + clean
    } else {
      clean
    }
  }
  "\{base}_\{id}"
}

///|
/// Register a `GpuFn` dependency (deduplicated by `f.name`).
pub fn ShaderEmitCtx::register_dep(
  self : ShaderEmitCtx,
  f : @TypeGpu.GpuFn,
) -> Unit {
  if !self.dep_names.contains(f.name) {
    self.dep_names[f.name] = true
    self.deps.push(f)
  }
}

///|
/// Register a texture key read by the current pass (deduplicated in first-use order).
pub fn ShaderEmitCtx::register_read(
  self : ShaderEmitCtx,
  tex_key : String,
) -> Unit {
  if !self.reads.contains(tex_key) {
    self.reads.push(tex_key)
  }
}

///|
/// Register a shared sampler used by the current pass (deduplicated in first-use order).
pub fn ShaderEmitCtx::register_sampler(
  self : ShaderEmitCtx,
  kind : SharedSamplerKind,
) -> Unit {
  if !self.samplers.contains(kind) {
    self.samplers.push(kind)
  }
}

///|
/// Immutable GPU expression builder backed by an emitter closure.
pub struct ShaderExpr {
  priv emit_fn : (ShaderEmitCtx) -> @TypeGpu.Expr
}

///|
/// Emit `self` into `ctx`, returning the lowered `@TypeGpu.Expr`.
pub fn ShaderExpr::emit(
  self : ShaderExpr,
  ctx : ShaderEmitCtx,
) -> @TypeGpu.Expr {
  (self.emit_fn)(ctx)
}

///|
/// Emit `expr` using a fresh `ShaderEmitCtx`, returning
/// `(preamble, lowered_expr, deps, reads, samplers)`.
pub fn emit_shader_expr(
  expr : ShaderExpr,
) -> (
  Array[@TypeGpu.Stmt],
  @TypeGpu.Expr,
  Array[@TypeGpu.GpuFn],
  Array[String],
  Array[SharedSamplerKind],
) {
  let ctx = ShaderEmitCtx::new()
  let lowered = expr.emit(ctx)
  (ctx.preamble, lowered, ctx.deps, ctx.reads, ctx.samplers)
}

///|
/// Format a finite `Double` into a decimal/exponent WGSL `f32` literal string.
fn format_wgsl_f32(v : Double) -> String {
  if v.is_nan() {
    return "0.0"
  }
  if v == 1.0 / 0.0 {
    return "3.4e38"
  }
  if v == -1.0 / 0.0 {
    return "-3.4e38"
  }
  let s = v.to_string()
  if s.contains(".") || s.contains("e") || s.contains("E") {
    s
  } else {
    s + ".0"
  }
}

///|
/// Construct a `f32` literal `ShaderExpr`.
pub fn lit_f(v : Double) -> ShaderExpr {
  let text = format_wgsl_f32(v)
  { emit_fn: _ctx => @TypeGpu.Expr::Num(text), }
}

///|
/// Construct a `u32` literal `ShaderExpr`.
pub fn lit_u(v : UInt32) -> ShaderExpr {
  let text = "\{v}u"
  { emit_fn: _ctx => @TypeGpu.Expr::Num(text), }
}

///|
/// Construct an `i32` literal `ShaderExpr`.
pub fn lit_i(v : Int32) -> ShaderExpr {
  let text = v.to_string()
  { emit_fn: _ctx => @TypeGpu.Expr::Num(text), }
}

///|
/// Construct a `bool` literal `ShaderExpr`.
pub fn lit_bool(v : Bool) -> ShaderExpr {
  { emit_fn: _ctx => @TypeGpu.Expr::Bool(v), }
}

///|
/// Construct a variable reference `ShaderExpr`.
pub fn var_(name : String) -> ShaderExpr {
  { emit_fn: _ctx => @TypeGpu.Expr::Var(name), }
}

///|
/// Wrap an existing `@TypeGpu.Expr` into a `ShaderExpr`.
pub fn raw_expr(expr : @TypeGpu.Expr) -> ShaderExpr {
  { emit_fn: _ctx => expr, }
}

///|
/// Construct a `vec2f(x, y)` expression.
pub fn vec2(x : ShaderExpr, y : ShaderExpr) -> ShaderExpr {
  { emit_fn: ctx => @TypeGpu.Expr::Call("vec2f", [x.emit(ctx), y.emit(ctx)]), }
}

///|
/// Construct a `vec3f(x, y, z)` expression.
pub fn vec3(x : ShaderExpr, y : ShaderExpr, z : ShaderExpr) -> ShaderExpr {
  {
    emit_fn: ctx => {
      @TypeGpu.Expr::Call("vec3f", [x.emit(ctx), y.emit(ctx), z.emit(ctx)])
    },
  }
}

///|
/// Construct a `vec4f(x, y, z, w)` expression.
pub fn vec4(
  x : ShaderExpr,
  y : ShaderExpr,
  z : ShaderExpr,
  w : ShaderExpr,
) -> ShaderExpr {
  {
    emit_fn: ctx => {
      @TypeGpu.Expr::Call("vec4f", [
        x.emit(ctx),
        y.emit(ctx),
        z.emit(ctx),
        w.emit(ctx),
      ])
    },
  }
}

///|
/// Construct a `vec4f(rgb, a)` expression from a `vec3f` and scalar alpha.
pub fn vec4_rgb_a(rgb : ShaderExpr, a : ShaderExpr) -> ShaderExpr {
  {
    emit_fn: ctx => @TypeGpu.Expr::Call("vec4f", [rgb.emit(ctx), a.emit(ctx)]),
  }
}

///|
/// Binary addition `a + b`.
pub fn add(a : ShaderExpr, b : ShaderExpr) -> ShaderExpr {
  {
    emit_fn: ctx => {
      @TypeGpu.Expr::Bin(@TypeGpu.BinOp::Add, a.emit(ctx), b.emit(ctx))
    },
  }
}

///|
/// Binary subtraction `a - b`.
pub fn sub(a : ShaderExpr, b : ShaderExpr) -> ShaderExpr {
  {
    emit_fn: ctx => {
      @TypeGpu.Expr::Bin(@TypeGpu.BinOp::Sub, a.emit(ctx), b.emit(ctx))
    },
  }
}

///|
/// Binary multiplication `a * b`.
pub fn mul(a : ShaderExpr, b : ShaderExpr) -> ShaderExpr {
  {
    emit_fn: ctx => {
      @TypeGpu.Expr::Bin(@TypeGpu.BinOp::Mul, a.emit(ctx), b.emit(ctx))
    },
  }
}

///|
/// Binary division `a / b`.
pub fn div(a : ShaderExpr, b : ShaderExpr) -> ShaderExpr {
  {
    emit_fn: ctx => {
      @TypeGpu.Expr::Bin(@TypeGpu.BinOp::Div, a.emit(ctx), b.emit(ctx))
    },
  }
}

///|
/// Unary negation `-a`.
pub fn neg(a : ShaderExpr) -> ShaderExpr {
  { emit_fn: ctx => @TypeGpu.Expr::Un(@TypeGpu.UnOp::Neg, a.emit(ctx)), }
}

///|
/// Binary comparison `a > b`.
pub fn gt(a : ShaderExpr, b : ShaderExpr) -> ShaderExpr {
  {
    emit_fn: ctx => {
      @TypeGpu.Expr::Bin(@TypeGpu.BinOp::Gt, a.emit(ctx), b.emit(ctx))
    },
  }
}

///|
fn member_access(expr : ShaderExpr, prop : String) -> ShaderExpr {
  { emit_fn: ctx => @TypeGpu.Expr::Member(expr.emit(ctx), prop), }
}

///|
/// Struct field or vector swizzle access `expr.name`.
pub fn prop(expr : ShaderExpr, field : String) -> ShaderExpr {
  member_access(expr, field)
}

///|
/// Method form of `prop(self, field)`.
pub fn ShaderExpr::prop(self : ShaderExpr, field : String) -> ShaderExpr {
  member_access(self, field)
}

///|
/// Method form of `add(self, other)`.
pub fn ShaderExpr::add(self : ShaderExpr, other : ShaderExpr) -> ShaderExpr {
  add(self, other)
}

///|
/// Method form of `sub(self, other)`.
pub fn ShaderExpr::sub(self : ShaderExpr, other : ShaderExpr) -> ShaderExpr {
  sub(self, other)
}

///|
/// Method form of `mul(self, other)`.
pub fn ShaderExpr::mul(self : ShaderExpr, other : ShaderExpr) -> ShaderExpr {
  mul(self, other)
}

///|
/// Method form of `div(self, other)`.
pub fn ShaderExpr::div(self : ShaderExpr, other : ShaderExpr) -> ShaderExpr {
  div(self, other)
}

///|
/// WGSL builtin or named call `name(args...)`.
pub fn call(name : String, args : ArrayView[ShaderExpr]) -> ShaderExpr {
  let captured = args.to_owned()
  {
    emit_fn: ctx => {
      let lowered : Array[@TypeGpu.Expr] = Array(capacity=captured.length())
      for arg in captured {
        lowered.push(arg.emit(ctx))
      }
      @TypeGpu.Expr::Call(name, lowered)
    },
  }
}

///|
/// Call a `@TypeGpu.GpuFn` and automatically record it as a dependency in `ShaderEmitCtx`.
pub fn call_fn(f : @TypeGpu.GpuFn, args : ArrayView[ShaderExpr]) -> ShaderExpr {
  let captured = args.to_owned()
  {
    emit_fn: ctx => {
      ctx.register_dep(f)
      let lowered : Array[@TypeGpu.Expr] = Array(capacity=captured.length())
      for arg in captured {
        lowered.push(arg.emit(ctx))
      }
      @TypeGpu.Expr::Call(f.name, lowered)
    },
  }
}

///|
/// WGSL binding name for a composition texture key (`t_<sanitized_key>`).
pub fn texture_binding_name(tex_key : String) -> String {
  "t_" + sanitize_id(tex_key)
}

///|
/// WGSL binding name for a `SharedSamplerKind` (`s_<sampler>`).
pub fn sampler_binding_name(kind : SharedSamplerKind) -> String {
  match kind {
    LinearClamp => "s_linear_clamp"
    NearestClamp => "s_nearest_clamp"
    LinearRepeat => "s_linear_repeat"
    NearestRepeat => "s_nearest_repeat"
  }
}

///|
/// Sample texture `tex_key` using shared `sampler` at `uv`, recording both
/// the texture read and sampler dependency in `ShaderEmitCtx`.
pub fn tex_sample(
  tex_key : String,
  sampler : SharedSamplerKind,
  uv : ShaderExpr,
) -> ShaderExpr {
  let tname = texture_binding_name(tex_key)
  let sname = sampler_binding_name(sampler)
  {
    emit_fn: ctx => {
      ctx.register_read(tex_key)
      ctx.register_sampler(sampler)
      @TypeGpu.Expr::Call("textureSample", [
        @TypeGpu.Expr::Var(tname),
        @TypeGpu.Expr::Var(sname),
        uv.emit(ctx),
      ])
    },
  }
}

///|
/// Reference a per-node uniform field (`shader_uniforms.n_<id>.<field>`).
pub fn uniform(node_id : String, field : String) -> ShaderExpr {
  let nkey = node_struct_key(node_id)
  let fname = sanitize_field_name(field)
  {
    emit_fn: _ctx => {
      @TypeGpu.Expr::Member(
        @TypeGpu.Expr::Member(@TypeGpu.Expr::Var("shader_uniforms"), nkey),
        fname,
      )
    },
  }
}

///|
/// Reference a system uniform field (`shader_uniforms._sys.<field>`).
pub fn sys(field : String) -> ShaderExpr {
  let fname = sanitize_field_name(field)
  {
    emit_fn: _ctx => {
      @TypeGpu.Expr::Member(
        @TypeGpu.Expr::Member(@TypeGpu.Expr::Var("shader_uniforms"), "_sys"),
        fname,
      )
    },
  }
}

///|
/// Hoist `e` into a memoized `let <tmp> = <e>;` preamble statement once per
/// `ShaderEmitCtx`, returning a `ShaderExpr` that evaluates to `<tmp>`.
pub fn as_local(hint : String, e : ShaderExpr) -> ShaderExpr {
  let key = next_hoist_id.val
  next_hoist_id.val = key + 1
  {
    emit_fn: ctx => {
      match ctx.memo.get(key) {
        Some(existing) => @TypeGpu.Expr::Var(existing)
        None => {
          let lowered = e.emit(ctx)
          let local_name = ctx.fresh_local(hint)
          ctx.memo[key] = local_name
          ctx.preamble.push(@TypeGpu.Stmt::Let(local_name, false, lowered))
          @TypeGpu.Expr::Var(local_name)
        }
      }
    },
  }
}
