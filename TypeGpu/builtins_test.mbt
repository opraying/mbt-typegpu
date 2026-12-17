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
  assert_eq(atan2.params, [@TypeGpu.WgslType::F32, @TypeGpu.WgslType::F32]) catch {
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
  assert_eq(cross.params, [@TypeGpu.WgslType::Vec3f, @TypeGpu.WgslType::Vec3f]) catch {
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
  assert_eq(@TypeGpu.wgsl_builtin_name("d.inversesqrt"), Some("inversesqrt")) catch {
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
  // Operator-form rows resolve to the WGSL operator symbol.
  assert_eq(@TypeGpu.wgsl_builtin_name("std.add"), Some("+")) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.wgsl_builtin_name("d.bitShiftLeft"), Some("<<")) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.wgsl_builtin_name("intdiv"), Some("/")) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.wgsl_builtin_name("eq"), Some("==")) catch {
    err => abort(err.to_string())
  }
  // Helper-only names are not WGSL-callable registry rows.
  assert_eq(@TypeGpu.wgsl_builtin_name("frexp"), None) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.wgsl_builtin_name("workgroupBarrier"), None) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.wgsl_builtin_name("extensionEnabled"), None) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.wgsl_builtin_name("bitcast"), None) catch {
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
  // Conservative scalar/vec receiver methods added with the full
  // registry; `pow` stays out deliberately.
  assert_eq(@TypeGpu.wgsl_method_name("ceil"), Some("ceil")) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.wgsl_method_name("v.round"), Some("round")) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.wgsl_method_name("trunc"), Some("trunc")) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.wgsl_method_name("inversesqrt"), Some("inversesqrt")) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.wgsl_method_name("v.sign"), Some("sign")) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.wgsl_method_name("pow"), None) catch {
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
  // Exact row count: 178 of TypeGPU 0.12.7 std's 189 exports are
  // rows here; the other 11 are frexp/modf (struct returns), the
  // 3 barriers, the 5 comptime-only names, and generic bitcast.
  assert_eq(all.length(), 178) catch {
    err => abort(err.to_string())
  }
  for i in 0..<all.length() {
    // Every row has a non-empty WGSL form (operator rows carry the
    // operator symbol instead of their std name, so name == wgsl
    // only holds for direct WGSL builtins).
    assert_eq(all[i].wgsl != "", true) catch {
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

///|
test "builtins sig lookup: numeric additions and interpolation" {
  let mix = must_sig("mix")
  assert_eq(mix.params, [
    @TypeGpu.WgslType::F32,
    @TypeGpu.WgslType::F32,
    @TypeGpu.WgslType::F32,
  ]) catch {
    err => abort(err.to_string())
  }
  let smoothstep = must_sig("smoothstep")
  assert_eq(smoothstep.ret, @TypeGpu.WgslType::F32) catch {
    err => abort(err.to_string())
  }
  assert_eq(smoothstep.params.length(), 3) catch {
    err => abort(err.to_string())
  }
  let fma = must_sig("fma")
  assert_eq(fma.ret, @TypeGpu.WgslType::F32) catch {
    err => abort(err.to_string())
  }
  assert_eq(fma.params.length(), 3) catch {
    err => abort(err.to_string())
  }
  let count = must_sig("countLeadingZeros")
  assert_eq(count.ret, @TypeGpu.WgslType::U32) catch {
    err => abort(err.to_string())
  }
  assert_eq(count.params, [@TypeGpu.WgslType::U32]) catch {
    err => abort(err.to_string())
  }
  let extract = must_sig("extractBits")
  assert_eq(extract.params.length(), 3) catch {
    err => abort(err.to_string())
  }
  let insert = must_sig("insertBits")
  assert_eq(insert.params.length(), 4) catch {
    err => abort(err.to_string())
  }
  let dot4i = must_sig("dot4I8Packed")
  assert_eq(dot4i.ret, @TypeGpu.WgslType::I32) catch {
    err => abort(err.to_string())
  }
  assert_eq(dot4i.params, [@TypeGpu.WgslType::U32, @TypeGpu.WgslType::U32]) catch {
    err => abort(err.to_string())
  }
  assert_eq(must_sig("saturate").params, [@TypeGpu.WgslType::F32]) catch {
    err => abort(err.to_string())
  }
  assert_eq(must_sig("quantizeToF16").ret, @TypeGpu.WgslType::F32) catch {
    err => abort(err.to_string())
  }
  assert_eq(must_sig("sinh").wgsl, "sinh") catch {
    err => abort(err.to_string())
  }
}

///|
test "builtins sig lookup: derivatives and packing" {
  let dpdx = must_sig("dpdx")
  assert_eq(dpdx.ret, @TypeGpu.WgslType::F32) catch {
    err => abort(err.to_string())
  }
  assert_eq(dpdx.params, [@TypeGpu.WgslType::F32]) catch {
    err => abort(err.to_string())
  }
  assert_eq(must_sig("fwidthFine").ret, @TypeGpu.WgslType::F32) catch {
    err => abort(err.to_string())
  }
  let pack = must_sig("pack2x16float")
  assert_eq(pack.ret, @TypeGpu.WgslType::U32) catch {
    err => abort(err.to_string())
  }
  assert_eq(pack.params, [@TypeGpu.WgslType::Vec2f]) catch {
    err => abort(err.to_string())
  }
  let unpack = must_sig("unpack4xU8")
  assert_eq(unpack.ret, @TypeGpu.WgslType::Vec4u) catch {
    err => abort(err.to_string())
  }
  assert_eq(unpack.params, [@TypeGpu.WgslType::U32]) catch {
    err => abort(err.to_string())
  }
  assert_eq(must_sig("pack4xI8Clamp").params, [@TypeGpu.WgslType::Vec4i]) catch {
    err => abort(err.to_string())
  }
  assert_eq(must_sig("unpack2x16snorm").ret, @TypeGpu.WgslType::Vec2f) catch {
    err => abort(err.to_string())
  }
}

///|
test "builtins sig lookup: subgroup texture and atomic" {
  let ballot = must_sig("subgroupBallot")
  assert_eq(ballot.ret, @TypeGpu.WgslType::Vec4u) catch {
    err => abort(err.to_string())
  }
  assert_eq(ballot.params, [@TypeGpu.WgslType::Bool]) catch {
    err => abort(err.to_string())
  }
  let elect = must_sig("subgroupElect")
  assert_eq(elect.ret, @TypeGpu.WgslType::Bool) catch {
    err => abort(err.to_string())
  }
  assert_eq(elect.params.length(), 0) catch {
    err => abort(err.to_string())
  }
  assert_eq(must_sig("subgroupShuffle").params, [
    @TypeGpu.WgslType::I32,
    @TypeGpu.WgslType::U32,
  ]) catch {
    err => abort(err.to_string())
  }
  assert_eq(must_sig("quadSwapDiagonal").ret, @TypeGpu.WgslType::I32) catch {
    err => abort(err.to_string())
  }
  let sample = must_sig("textureSample")
  assert_eq(sample.ret, @TypeGpu.WgslType::Vec4f) catch {
    err => abort(err.to_string())
  }
  assert_eq(sample.params, [
    @TypeGpu.WgslType::Texture2d,
    @TypeGpu.WgslType::SamplerT,
    @TypeGpu.WgslType::Vec2f,
  ]) catch {
    err => abort(err.to_string())
  }
  assert_eq(must_sig("textureDimensions").ret, @TypeGpu.WgslType::Vec2u) catch {
    err => abort(err.to_string())
  }
  assert_eq(must_sig("textureGather").params[0], @TypeGpu.WgslType::I32) catch {
    err => abort(err.to_string())
  }
  // textureStore is void in WGSL; F32 is the documented placeholder.
  let store = must_sig("textureStore")
  assert_eq(store.ret, @TypeGpu.WgslType::F32) catch {
    err => abort(err.to_string())
  }
  assert_eq(store.params.length(), 3) catch {
    err => abort(err.to_string())
  }
  let atomic_add = must_sig("atomicAdd")
  assert_eq(atomic_add.params, [
    @TypeGpu.WgslType::AtomicU32,
    @TypeGpu.WgslType::U32,
  ]) catch {
    err => abort(err.to_string())
  }
  assert_eq(atomic_add.ret, @TypeGpu.WgslType::U32) catch {
    err => abort(err.to_string())
  }
  assert_eq(must_sig("atomicCompareExchangeWeak").params.length(), 3) catch {
    err => abort(err.to_string())
  }
  assert_eq(must_sig("workgroupUniformLoad").ret, @TypeGpu.WgslType::U32) catch {
    err => abort(err.to_string())
  }
}

///|
test "builtins sig lookup: boolean matrix operators bitcast aliases" {
  let eq = must_sig("eq")
  assert_eq(eq.wgsl, "==") catch {
    err => abort(err.to_string())
  }
  assert_eq(eq.ret, @TypeGpu.WgslType::Bool) catch {
    err => abort(err.to_string())
  }
  assert_eq(must_sig("all").ret, @TypeGpu.WgslType::Bool) catch {
    err => abort(err.to_string())
  }
  assert_eq(must_sig("allEq").ret, @TypeGpu.WgslType::Bool) catch {
    err => abort(err.to_string())
  }
  assert_eq(must_sig("isCloseTo").params.length(), 3) catch {
    err => abort(err.to_string())
  }
  let translate = must_sig("translate4")
  assert_eq(translate.ret, @TypeGpu.WgslType::Mat4f) catch {
    err => abort(err.to_string())
  }
  assert_eq(translate.params, [
    @TypeGpu.WgslType::Mat4f,
    @TypeGpu.WgslType::Vec3f,
  ]) catch {
    err => abort(err.to_string())
  }
  assert_eq(must_sig("identity4").params.length(), 0) catch {
    err => abort(err.to_string())
  }
  assert_eq(must_sig("rotationZ4").params, [@TypeGpu.WgslType::F32]) catch {
    err => abort(err.to_string())
  }
  // Operator-form rows carry the WGSL operator symbol.
  assert_eq(must_sig("add").wgsl, "+") catch {
    err => abort(err.to_string())
  }
  assert_eq(must_sig("neg").wgsl, "-") catch {
    err => abort(err.to_string())
  }
  assert_eq(must_sig("mod").wgsl, "%") catch {
    err => abort(err.to_string())
  }
  assert_eq(must_sig("bitShiftLeft").wgsl, "<<") catch {
    err => abort(err.to_string())
  }
  assert_eq(must_sig("bitShiftRight").wgsl, ">>") catch {
    err => abort(err.to_string())
  }
  let intdiv = must_sig("intdiv")
  assert_eq(intdiv.wgsl, "/") catch {
    err => abort(err.to_string())
  }
  assert_eq(intdiv.ret, @TypeGpu.WgslType::I32) catch {
    err => abort(err.to_string())
  }
  let bc_alias = must_sig("bitcastU32toF32")
  assert_eq(bc_alias.wgsl, "bitcast") catch {
    err => abort(err.to_string())
  }
  assert_eq(bc_alias.ret, @TypeGpu.WgslType::F32) catch {
    err => abort(err.to_string())
  }
  assert_eq(bc_alias.params, [@TypeGpu.WgslType::U32]) catch {
    err => abort(err.to_string())
  }
  assert_eq(must_sig("bitcastF32toU32").ret, @TypeGpu.WgslType::U32) catch {
    err => abort(err.to_string())
  }
  // Generic bitcast is schema-typed: helper-only, no registry row.
  assert_eq(@TypeGpu.builtin_sig("bitcast"), None) catch {
    err => abort(err.to_string())
  }
  // arrayLength / copy / discard rows.
  let array_length = must_sig("arrayLength")
  assert_eq(array_length.ret, @TypeGpu.WgslType::U32) catch {
    err => abort(err.to_string())
  }
  assert_eq(array_length.params, [
    @TypeGpu.WgslType::ArrayOf(@TypeGpu.WgslType::F32),
  ]) catch {
    err => abort(err.to_string())
  }
  assert_eq(must_sig("discard").params.length(), 0) catch {
    err => abort(err.to_string())
  }
  assert_eq(must_sig("copy").ret, @TypeGpu.WgslType::F32) catch {
    err => abort(err.to_string())
  }
}

///|
test "builtins helpers: struct barriers comptime bitcast_wgsl" {
  assert_eq(@TypeGpu.struct_returning_builtin("frexp"), true) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.struct_returning_builtin("modf"), true) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.struct_returning_builtin("ldexp"), false) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.struct_returning_builtin("sin"), false) catch {
    err => abort(err.to_string())
  }
  for name in ["workgroupBarrier", "storageBarrier", "textureBarrier"] {
    assert_eq(@TypeGpu.barrier_builtin(name), true) catch {
      err => abort(err.to_string())
    }
    assert_eq(@TypeGpu.builtin_sig(name), None) catch {
      err => abort(err.to_string())
    }
  }
  assert_eq(@TypeGpu.barrier_builtin("workgroupUniformLoad"), false) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.barrier_builtin("atomicAdd"), false) catch {
    err => abort(err.to_string())
  }
  for
    name in [
      "extensionEnabled", "isBeingTranspiled", "getTargetShaderLanguage", "getShaderStage",
      "range",
    ] {
    assert_eq(@TypeGpu.comptime_only_builtin(name), true) catch {
      err => abort(err.to_string())
    }
    assert_eq(@TypeGpu.builtin_sig(name), None) catch {
      err => abort(err.to_string())
    }
  }
  assert_eq(@TypeGpu.comptime_only_builtin("sin"), false) catch {
    err => abort(err.to_string())
  }
  // bitcast_wgsl: same-width 32-bit scalar/vector pairs are
  // supported; cross-width and unrepresentable types are not.
  assert_eq(
    @TypeGpu.bitcast_wgsl(@TypeGpu.WgslType::F32, @TypeGpu.WgslType::U32),
    Some("bitcast"),
  ) catch {
    err => abort(err.to_string())
  }
  assert_eq(
    @TypeGpu.bitcast_wgsl(@TypeGpu.WgslType::U32, @TypeGpu.WgslType::F32),
    Some("bitcast"),
  ) catch {
    err => abort(err.to_string())
  }
  assert_eq(
    @TypeGpu.bitcast_wgsl(@TypeGpu.WgslType::Vec3f, @TypeGpu.WgslType::Vec3u),
    Some("bitcast"),
  ) catch {
    err => abort(err.to_string())
  }
  assert_eq(
    @TypeGpu.bitcast_wgsl(@TypeGpu.WgslType::Vec4i, @TypeGpu.WgslType::Vec4f),
    Some("bitcast"),
  ) catch {
    err => abort(err.to_string())
  }
  assert_eq(
    @TypeGpu.bitcast_wgsl(@TypeGpu.WgslType::Vec2u, @TypeGpu.WgslType::Vec2f),
    Some("bitcast"),
  ) catch {
    err => abort(err.to_string())
  }
  assert_eq(
    @TypeGpu.bitcast_wgsl(@TypeGpu.WgslType::Bool, @TypeGpu.WgslType::F32),
    None,
  ) catch {
    err => abort(err.to_string())
  }
  assert_eq(
    @TypeGpu.bitcast_wgsl(@TypeGpu.WgslType::F32, @TypeGpu.WgslType::Vec2f),
    None,
  ) catch {
    err => abort(err.to_string())
  }
  assert_eq(
    @TypeGpu.bitcast_wgsl(@TypeGpu.WgslType::Vec2f, @TypeGpu.WgslType::Vec3f),
    None,
  ) catch {
    err => abort(err.to_string())
  }
  assert_eq(
    @TypeGpu.bitcast_wgsl(@TypeGpu.WgslType::Mat4f, @TypeGpu.WgslType::Mat4f),
    None,
  ) catch {
    err => abort(err.to_string())
  }
  assert_eq(
    @TypeGpu.bitcast_wgsl(
      @TypeGpu.WgslType::ArrayOf(@TypeGpu.WgslType::F32),
      @TypeGpu.WgslType::ArrayOf(@TypeGpu.WgslType::F32),
    ),
    None,
  ) catch {
    err => abort(err.to_string())
  }
}
