///|
/// Tests for the WGSL builtin registry (`builtins.mbt`): lookup,
/// source-dialect name normalization, method mapping, and
/// constructor-name recognition. Pure string/registry logic — no
/// device, no lowering snapshots.

///|
fn must_sig(name : String) -> @TypeGpu.BuiltinSig {
  match @TypeGpu.builtin_sig(name) {
    Some(b) => b
    None => abort("builtins_test: missing builtin \{name}")
  }
}

///|
test "builtins sig lookup: scalar forms" {
  let sin = must_sig("sin")
  assert_eq(sin.name, "sin") catch {
    err => abort(err.to_string())
  }
  assert_eq(sin.wgsl, "sin") catch {
    err => abort(err.to_string())
  }
  assert_eq(sin.ret, @TypeGpu.WgslType::F32) catch {
    err => abort(err.to_string())
  }
  assert_eq(sin.params, [@TypeGpu.WgslType::F32]) catch {
    err => abort(err.to_string())
  }
  let atan2 = must_sig("atan2")
  assert_eq(atan2.ret, @TypeGpu.WgslType::F32) catch {
    err => abort(err.to_string())
  }
  assert_eq(
    atan2.params,
    [@TypeGpu.WgslType::F32, @TypeGpu.WgslType::F32],
  ) catch {
    err => abort(err.to_string())
  }
  let clamp = must_sig("clamp")
  assert_eq(clamp.params.length(), 3) catch {
    err => abort(err.to_string())
  }
  assert_eq(clamp.ret, @TypeGpu.WgslType::F32) catch {
    err => abort(err.to_string())
  }
}

///|
test "builtins sig lookup: vector and matrix forms" {
  let length = must_sig("length")
  assert_eq(length.ret, @TypeGpu.WgslType::F32) catch {
    err => abort(err.to_string())
  }
  let cross = must_sig("cross")
  assert_eq(cross.ret, @TypeGpu.WgslType::Vec3f) catch {
    err => abort(err.to_string())
  }
  assert_eq(
    cross.params,
    [@TypeGpu.WgslType::Vec3f, @TypeGpu.WgslType::Vec3f],
  ) catch {
    err => abort(err.to_string())
  }
  let determinant = must_sig("determinant")
  assert_eq(determinant.ret, @TypeGpu.WgslType::F32) catch {
    err => abort(err.to_string())
  }
  assert_eq(determinant.params, [@TypeGpu.WgslType::Mat4f]) catch {
    err => abort(err.to_string())
  }
  let transpose = must_sig("transpose")
  assert_eq(transpose.ret, @TypeGpu.WgslType::Mat4f) catch {
    err => abort(err.to_string())
  }
}

///|
test "builtins sig lookup: unknown and non-canonical names miss" {
  assert_eq(@TypeGpu.builtin_sig("banana"), None) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.builtin_sig("modf"), None) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.builtin_sig("frexp"), None) catch {
    err => abort(err.to_string())
  }
  // Canonical WGSL spellings are all-lowercase.
  assert_eq(@TypeGpu.builtin_sig("inverseSqrt"), None) catch {
    err => abort(err.to_string())
  }
  assert_eq(
    @TypeGpu.builtin_sig("inversesqrt").map(b => b.ret),
    Some(@TypeGpu.WgslType::F32),
  ) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.builtin_sig("faceForward"), None) catch {
    err => abort(err.to_string())
  }
  assert_eq(
    @TypeGpu.builtin_sig("faceforward").map(b => b.ret),
    Some(@TypeGpu.WgslType::Vec3f),
  ) catch {
    err => abort(err.to_string())
  }
  // Lookup is by canonical name only; prefixes need normalization.
  assert_eq(@TypeGpu.builtin_sig("std.sin"), None) catch {
    err => abort(err.to_string())
  }
}

///|
test "builtins wgsl_builtin_name strips std/d prefixes" {
  assert_eq(@TypeGpu.wgsl_builtin_name("sin"), Some("sin")) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.wgsl_builtin_name("std.sin"), Some("sin")) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.wgsl_builtin_name("d.pow"), Some("pow")) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.wgsl_builtin_name("std.abs"), Some("abs")) catch {
    err => abort(err.to_string())
  }
  assert_eq(
    @TypeGpu.wgsl_builtin_name("d.inversesqrt"),
    Some("inversesqrt"),
  ) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.wgsl_builtin_name("std.banana"), None) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.wgsl_builtin_name("banana"), None) catch {
    err => abort(err.to_string())
  }
  // Method-style and other dotted callees are not builtin names.
  assert_eq(@TypeGpu.wgsl_builtin_name("x.abs"), None) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.wgsl_builtin_name("std.sin.x"), None) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.wgsl_builtin_name(""), None) catch {
    err => abort(err.to_string())
  }
}

///|
test "builtins wgsl_method_name maps fluent methods" {
  assert_eq(@TypeGpu.wgsl_method_name("abs"), Some("abs")) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.wgsl_method_name("x.abs"), Some("abs")) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.wgsl_method_name("v.length"), Some("length")) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.wgsl_method_name("clamp"), Some("clamp")) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.wgsl_method_name("mix"), Some("mix")) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.wgsl_method_name("bogus"), None) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.wgsl_method_name("x.bogus"), None) catch {
    err => abort(err.to_string())
  }
  // TypeGPU-only vector extensions have no WGSL builtin name.
  assert_eq(@TypeGpu.wgsl_method_name("add"), None) catch {
    err => abort(err.to_string())
  }
}

///|
test "builtins is_constructor_name recognizes bare WGSL constructors" {
  assert_eq(@TypeGpu.is_constructor_name("vec3f"), true) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.is_constructor_name("vec2f"), true) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.is_constructor_name("vec4i"), true) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.is_constructor_name("vec2u"), true) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.is_constructor_name("mat4x4f"), true) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.is_constructor_name("array"), true) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.is_constructor_name("banana"), false) catch {
    err => abort(err.to_string())
  }
  // Bare names only: no prefixes, no templated forms, no dialect
  // spellings WGSL rejects, no scalar conversions.
  assert_eq(@TypeGpu.is_constructor_name("d.vec3f"), false) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.is_constructor_name("mat4x4<f32>"), false) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.is_constructor_name("mat4f"), false) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.is_constructor_name("f32"), false) catch {
    err => abort(err.to_string())
  }
}

///|
test "builtins registry has no duplicate names" {
  let all = @TypeGpu.all_builtins()
  assert_eq(all.length() >= 30, true) catch {
    err => abort(err.to_string())
  }
  for i in 0..<all.length() {
    assert_eq(all[i].name, all[i].wgsl) catch {
      err => abort(err.to_string())
    }
    for j in (i + 1)..<all.length() {
      assert_eq(all[i].name != all[j].name, true) catch {
        err => abort(err.to_string())
      }
    }
    // Every registered entry round-trips through canonical lookup.
    assert_eq(@TypeGpu.builtin_sig(all[i].name), Some(all[i])) catch {
      err => abort(err.to_string())
    }
  }
}
