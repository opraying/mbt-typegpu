///|
/// Compute-entry tests: `@compute @workgroup_size(...)` prefixing,
/// storage-buffer declarations (0-based bindings in declaration
/// order), `u32` conversion typing for storage indexing, and the
/// Fragment default that keeps every pre-compute golden unchanged.

///|
fn count_occurrences(haystack : String, needle : String) -> Int {
  let h : Array[Char] = haystack.iter().collect()
  let n : Array[Char] = needle.iter().collect()
  let mut count = 0
  let mut i = 0
  while i + n.length() <= h.length() {
    let mut matches = true
    for j in 0..<n.length() {
      if h[i + j] != n[j] {
        matches = false
      }
    }
    if matches {
      count += 1
      i += n.length()
    } else {
      i += 1
    }
  }
  count
}

///|
fn assert_contains(haystack : String, needle : String) -> Unit {
  assert_eq(haystack.contains(needle), true) catch {
    err => abort(err.to_string())
  }
}

///|
fn step_fn(entry : @TypeGpu.EntryKind) -> @TypeGpu.GpuFn {
  @TypeGpu.GpuFn::new(
    "step",
    params=[{ name: "x", ty: @TypeGpu.WgslType::I32, }],
    entry=entry,
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Assign(
        @TypeGpu.Expr::Index(
          @TypeGpu.Expr::Var("cells"),
          @TypeGpu.Expr::Call("u32", [@TypeGpu.Expr::Var("x")]),
        ),
        "=",
        @TypeGpu.Expr::Call("u32", [@TypeGpu.Expr::Num("1")]),
      ),
    ]),
    storage=[("cells", @TypeGpu.WgslType::U32)],
  )
}

///|
test "compute entry: workgroup_size prefix + storage decl + indexing" {
  let f = step_fn(@TypeGpu.EntryKind::Compute(8, 8, 1))
  assert_eq(
    f.to_wgsl(),
    "@group(0) @binding(0) var<storage, read_write> cells: array<u32>;\n\nstruct step_params { x: i32, };\n@group(0) @binding(1) var<uniform> u_params: step_params;\n@compute @workgroup_size(8, 8, 1)\nfn step() {\n  cells[u32(u_params.x)] = u32(1);\n}\n",
  )
}

///|
test "compute entry: second storage buffer takes binding 1" {
  let f = @TypeGpu.GpuFn::new(
    "step2",
    params=[{ name: "x", ty: @TypeGpu.WgslType::I32, }],
    entry=@TypeGpu.EntryKind::Compute(16, 1, 1),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::ExprStmt(
        @TypeGpu.Expr::Index(
          @TypeGpu.Expr::Var("next_cells"),
          @TypeGpu.Expr::Call("u32", [@TypeGpu.Expr::Var("x")]),
        ),
      ),
    ]),
    storage=[
      ("cells", @TypeGpu.WgslType::U32),
      ("next_cells", @TypeGpu.WgslType::U32),
    ],
  )
  let wgsl = f.to_wgsl()
  assert_contains(wgsl, "@compute @workgroup_size(16, 1, 1)\n")
  assert_contains(
    wgsl,
    "@group(0) @binding(1) var<storage, read_write> next_cells: array<u32>;",
  )
  assert_contains(wgsl, "next_cells[u32(u_params.x)];")
}

///|
test "default entry is Fragment and lowers bare (existing goldens unchanged)" {
  let f = @TypeGpu.GpuFn::new(
    "f",
    params=[{ name: "a", ty: @TypeGpu.WgslType::F32, }],
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(Some(@TypeGpu.Expr::Var("a"))),
    ]),
  )
  assert_eq(f.entry, @TypeGpu.EntryKind::Fragment) catch {
    err => abort(err.to_string())
  }
  assert_eq(f.to_wgsl(), "fn f(a: f32) -> f32 {\n  return a;\n}\n")
}

///|
test "vertex entry lowers bare like fragment (no attribute line)" {
  let f = step_fn(@TypeGpu.EntryKind::Vertex)
  let wgsl = f.to_wgsl()
  assert_eq(wgsl.contains("@vertex"), false) catch {
    err => abort(err.to_string())
  }
  assert_eq(wgsl.contains("@compute"), false) catch {
    err => abort(err.to_string())
  }
  assert_contains(wgsl, "fn step(x: i32) {\n  cells[u32(x)] = u32(1);\n}\n")
}

///|
test "lower_module declares shared storage once; single-fn module matches to_wgsl" {
  let a = step_fn(@TypeGpu.EntryKind::Compute(8, 8, 1))
  let b = step_fn(@TypeGpu.EntryKind::Compute(8, 8, 1))
  let mod_text = @TypeGpu.lower_module([a, b])
  assert_eq(
    count_occurrences(mod_text, "var<storage, read_write> cells"),
    1,
  ) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.lower_module([a]), a.to_wgsl()) catch {
    err => abort(err.to_string())
  }
}
