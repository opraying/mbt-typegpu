///|
/// Round-2 regression tests for the builtins slice (R2-m3.3 doc
/// part): the verified upstream TypeGPU 0.12.7 `std/matrix`
/// multiplication order and the `isCloseTo` default tolerance,
/// pinned on the WGSL-lowering observable (`GpuFn::to_wgsl`,
/// via `operator_fn_text` in `wgsl.mbt`). The `simulate` side of
/// the same semantics is pinned in `round2_sim_test.mbt`.
///
/// Verified upstream order (transform-on-left / pre-multiply):
/// `translate4(m, v)` = `(translation4(v) * m)`, `scale4(m, v)` =
/// `(scaling4(v) * m)`, `rotateX4(m, a)` = `(rotationX4(a) * m)`,
/// and likewise `rotateY4`/`rotateZ4` — i.e. a point is
/// transformed by `m` first, then by the translation/scaling/
/// rotation. `isCloseTo(a, b)` with no precision defaults to
/// `0.01` (upstream `std/boolean`: `precision = 0.01`).

///|
fn r2b_param(name : String, ty : @TypeGpu.WgslType) -> @TypeGpu.Param {
  { name, ty, }
}

///|
fn r2b_ret_fn(
  name : String,
  params : Array[@TypeGpu.Param],
  ret : @TypeGpu.WgslType,
  expr : @TypeGpu.Expr,
) -> @TypeGpu.GpuFn {
  @TypeGpu.GpuFn::new(
    name,
    params~,
    ret=Some(ret),
    body=@TypeGpu.Stmt::Block([@TypeGpu.Stmt::Return(Some(expr))]),
  )
}

///|
/// The lowered form must be `(transform * m)`: it contains the
/// `* m)` tail and never the old `(m * ` head.
fn r2b_assert_left_multiplied(text : String) -> Unit {
  assert_eq(text.contains("* m)"), true) catch {
    err => abort(err.to_string())
  }
  assert_eq(text.contains("(m * "), false) catch {
    err => abort(err.to_string())
  }
}

///|
test "round2 builtins wgsl: translate4/scale4 left-multiply" {
  let m = @TypeGpu.Expr::Var("m")
  let v = @TypeGpu.Expr::Var("v")
  let params = [
    r2b_param("m", @TypeGpu.WgslType::Mat4f),
    r2b_param("v", @TypeGpu.WgslType::Vec3f),
  ]
  let t = r2b_ret_fn(
    "r2b_translate",
    params,
    @TypeGpu.WgslType::Mat4f,
    @TypeGpu.Expr::Call("translate4", [m, v]),
  )
  r2b_assert_left_multiplied(t.to_wgsl())
  let s = r2b_ret_fn(
    "r2b_scale",
    params,
    @TypeGpu.WgslType::Mat4f,
    @TypeGpu.Expr::Call("scale4", [m, v]),
  )
  r2b_assert_left_multiplied(s.to_wgsl())
}

///|
test "round2 builtins wgsl: rotateX4/rotateY4/rotateZ4 left-multiply" {
  let params = [
    r2b_param("m", @TypeGpu.WgslType::Mat4f),
    r2b_param("a", @TypeGpu.WgslType::F32),
  ]
  for name in ["rotateX4", "rotateY4", "rotateZ4"] {
    let f = r2b_ret_fn(
      "r2b_rotate",
      params,
      @TypeGpu.WgslType::Mat4f,
      @TypeGpu.Expr::Call(name, [
        @TypeGpu.Expr::Var("m"),
        @TypeGpu.Expr::Var("a"),
      ]),
    )
    r2b_assert_left_multiplied(f.to_wgsl())
  }
}

///|
test "round2 builtins wgsl: isCloseTo two-arg default is 0.01" {
  let f = r2b_ret_fn(
    "r2b_close",
    [],
    @TypeGpu.WgslType::Bool,
    @TypeGpu.Expr::Call("isCloseTo", [
      @TypeGpu.Expr::Num("1.0"),
      @TypeGpu.Expr::Num("1.02"),
    ]),
  )
  assert_eq(f.to_wgsl().contains("<= 0.01"), true)
  // Behavioral upper bound through `simulate`: a difference of
  // 0.02 exceeds the 0.01 default (0.005 -> true is pinned in
  // `round2_sim_test.mbt`).
  assert_eq(@TypeGpu.simulate(f, []), @TypeGpu.SimValue::Bool(false))
}

///|
test "round2 builtins registry: and/or resolve to & and |" {
  // WGSL `&&`/`||` are scalar-bool only; `vecNb` operands of the
  // std `and`/`or` fns must lower with `&`/`|`.
  assert_eq(@TypeGpu.wgsl_builtin_name("std.and"), Some("&"))
  assert_eq(@TypeGpu.wgsl_builtin_name("std.or"), Some("|"))
}
