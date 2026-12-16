///|
/// Snapshot tests for `tsrs_types` (core types + lowering wave):
/// bool-vector comparisons feeding `select`, `frexp`/`modf`
/// struct-member access, method-style calls, `bitcast_<target>`,
/// atomics, and texture sampling against the new `WgslType`
/// variants. Goldens are the exact WGSL the generated
/// registrations lower to.

///|
test "tsrs types boolvec_pick: vec comparison cond feeds select directly" {
  assert_eq(
    @fixtures_gen.tsrs_types_boolvec_pick_gpu_fn.to_wgsl(),
    "fn boolvec_pick(a: vec2f, b: vec2f) -> vec2f {\n  let m = (a < b);\n  return select(b, a, m);\n}\n",
  )
}

///|
test "tsrs types frexp_parts: bare frexp(x).fract / .exp" {
  assert_eq(
    @fixtures_gen.tsrs_types_frexp_parts_gpu_fn.to_wgsl(),
    "fn frexp_parts(x: f32) -> f32 {\n  let m = frexp(x).fract;\n  let e = frexp(x).exp;\n  return (m + f32(e));\n}\n",
  )
}

///|
test "tsrs types modf_parts: modf fields lower to native modf().fract/.whole" {
  assert_eq(
    @fixtures_gen.tsrs_types_modf_parts_gpu_fn.to_wgsl(),
    "fn modf_parts(x: f32) -> f32 {\n  let fr = modf(x).fract;\n  let wh = modf(x).whole;\n  return (fr + wh);\n}\n",
  )
}

///|
test "tsrs types method_abs: x.abs() lowers to abs(x)" {
  assert_eq(
    @fixtures_gen.tsrs_types_method_abs_gpu_fn.to_wgsl(),
    "fn method_abs(x: f32) -> f32 {\n  return abs(x);\n}\n",
  )
}

///|
test "tsrs types method_clamp: v.clamp(a, b) lowers to clamp(v, a, b)" {
  assert_eq(
    @fixtures_gen.tsrs_types_method_clamp_gpu_fn.to_wgsl(),
    "fn method_clamp(v: vec2f) -> vec2f {\n  let c = clamp(v, vec2f(0.0, 0.0), vec2f(1.0, 1.0));\n  return c;\n}\n",
  )
}

///|
test "tsrs types bitcast_conv: bitcast_f32(u) lowers to bitcast<f32>(u)" {
  assert_eq(
    @fixtures_gen.tsrs_types_bitcast_conv_gpu_fn.to_wgsl(),
    "fn bitcast_conv(u: u32) -> f32 {\n  return bitcast<f32>(u);\n}\n",
  )
}

///|
test "tsrs types atomic_add: atomicAdd on storage atomic array" {
  assert_eq(
    @fixtures_gen.tsrs_types_atomic_add_gpu_fn.to_wgsl(),
    "@group(0) @binding(0) var<storage, read_write> counter: array<atomic<u32>>;\n\nfn atomic_add(idx: i32, delta: u32) -> u32 {\n  return atomicAdd(&(counter[idx]), delta);\n}\n",
  )
}

///|
test "tsrs types texture_sample: textureSample on Texture2d + SamplerT params" {
  assert_eq(
    @fixtures_gen.tsrs_types_texture_sample_gpu_fn.to_wgsl(),
    "fn texture_sample(tex: texture_2d<f32>, samp: sampler, uv: vec2f) -> vec4f {\n  return textureSample(tex, samp, uv);\n}\n",
  )
}
