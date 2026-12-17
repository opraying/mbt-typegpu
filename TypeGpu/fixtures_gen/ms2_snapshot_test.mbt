///|
/// Milestone 2B snapshot and simulation tests for `ms2_features.mbt`:
/// structs, StorageArray[Struct], UniformVar/WorkgroupVar module resources,
/// vertex ret_fields, while, multi-line calls, struct literals, chained method
/// calls, and `@Prelude.`-qualified builtins.

///|
test "snapshot ms2_features: wgsl goldens, module dedup, tinyest, and lower_module parity" {
  let step_fn = @fixtures_gen.ms2_features_ms2_step_gpu_fn
  let energy_fn = @fixtures_gen.ms2_features_ms2_energy_gpu_fn
  let vs_fn = @fixtures_gen.ms2_features_ms2_vs_gpu_fn

  assert_eq(
    step_fn.to_wgsl(),
    "struct Particle {\n  pos: vec2f,\n  vel: vec2f,\n};\nstruct Config {\n  dt: f32,\n  steps: i32,\n};\n\n@group(0) @binding(0) var<storage, read_write> particles: array<Particle>;\n\n@group(1) @binding(0) var<uniform> u_cfg: Config;\n\nvar<workgroup> wg_scratch: f32;\n\n@compute @workgroup_size(64, 1, 1)\nfn ms2_step(@builtin(global_invocation_id) gid: vec3u) {\n  let idx = gid.x;\n  var k = 0;\n  while ((k < u_cfg.steps)) {\n    let p = particles[idx];\n    particles[idx] = Particle((p.pos + (p.vel * vec2f(u_cfg.dt, u_cfg.dt))), p.vel);\n    k += 1;\n  }\n  wg_scratch = ceil(abs((u_cfg.dt - 2.5)));\n}\n",
  )
  assert_eq(
    energy_fn.to_wgsl(),
    "struct Particle {\n  pos: vec2f,\n  vel: vec2f,\n};\n\nfn ms2_energy(p: Particle) -> f32 {\n  let e = clamp((dot(p.vel, p.vel) * 0.5), 0.0, 100.0);\n  return e;\n}\n",
  )
  assert_eq(
    vs_fn.to_wgsl(),
    "struct ms2_vs_out {\n  @builtin(position) pos: vec4f,\n  @location(0) uv: vec2f,\n};\n@vertex\nfn ms2_vs(@builtin(vertex_index) vi: u32) -> ms2_vs_out {\n  let x = (f32(vi) * 0.5);\n  return ms2_vs_out(vec4f(x, 0.0, 0.0, 1.0), vec2f(x, 1.0));\n}\n",
  )

  let mod_wgsl = @TypeGpu.resolve_module([step_fn, energy_fn])
  assert_eq(
    mod_wgsl, "struct Particle {\n  pos: vec2f,\n  vel: vec2f,\n};\nstruct Config {\n  dt: f32,\n  steps: i32,\n};\n\n@group(0) @binding(0) var<storage, read_write> particles: array<Particle>;\n\n@group(1) @binding(0) var<uniform> u_cfg: Config;\n\nvar<workgroup> wg_scratch: f32;\n\n@compute @workgroup_size(64, 1, 1)\nfn ms2_step(@builtin(global_invocation_id) gid: vec3u) {\n  let idx = gid.x;\n  var k = 0;\n  while ((k < u_cfg.steps)) {\n    let p = particles[idx];\n    particles[idx] = Particle((p.pos + (p.vel * vec2f(u_cfg.dt, u_cfg.dt))), p.vel);\n    k += 1;\n  }\n  wg_scratch = ceil(abs((u_cfg.dt - 2.5)));\n}\n\nfn ms2_energy(p: Particle) -> f32 {\n  let e = clamp((dot(p.vel, p.vel) * 0.5), 0.0, 100.0);\n  return e;\n}\n",
  )

  assert_true(step_fn.to_tinyest().contains("[15,"))
  assert_eq(@TypeGpu.lower_module([step_fn]), step_fn.to_wgsl())
}

///|
test "snapshot ms2_features: simulate ms2_step and ms2_energy" {
  let step_fn = @fixtures_gen.ms2_features_ms2_step_gpu_fn
  let energy_fn = @fixtures_gen.ms2_features_ms2_energy_gpu_fn

  let p0 = @TypeGpu.SimValue::Struct({
    "pos": @TypeGpu.SimValue::VecF([1.0, 2.0]),
    "vel": @TypeGpu.SimValue::VecF([0.5, -1.0]),
  })
  let p1 = @TypeGpu.SimValue::Struct({
    "pos": @TypeGpu.SimValue::VecF([10.0, 20.0]),
    "vel": @TypeGpu.SimValue::VecF([-2.0, 4.0]),
  })
  let externals : Map[String, @TypeGpu.SimValue] = {
    "particles": @TypeGpu.SimValue::Elems([p0, p1]),
    "u_cfg": @TypeGpu.SimValue::Struct({
      "dt": @TypeGpu.SimValue::Scalar(0.1),
      "steps": @TypeGpu.SimValue::Int(3),
    }),
  }
  ignore(
    @TypeGpu.simulate(
      step_fn,
      [@TypeGpu.SimValue::VecU([0U, 0U, 0U])],
      externals~,
    ),
  )

  let after = match externals.get("particles") {
    Some(@TypeGpu.SimValue::Elems(xs)) => xs
    _ => abort("expected Elems for particles")
  }
  match after[0] {
    @TypeGpu.SimValue::Struct(fields) =>
      match fields.get("pos") {
        Some(@TypeGpu.SimValue::VecF(pos)) => {
          assert_true((pos[0] - 1.15).abs() < 1.0e-9)
          assert_true((pos[1] - 1.7).abs() < 1.0e-9)
        }
        _ => abort("expected VecF for pos")
      }
    _ => abort("expected Struct for particle 0")
  }
  assert_eq(
    after[1],
    @TypeGpu.SimValue::Struct({
      "pos": @TypeGpu.SimValue::VecF([10.0, 20.0]),
      "vel": @TypeGpu.SimValue::VecF([-2.0, 4.0]),
    }),
  )

  let e_in = @TypeGpu.SimValue::Struct({
    "pos": @TypeGpu.SimValue::VecF([0.0, 0.0]),
    "vel": @TypeGpu.SimValue::VecF([3.0, 4.0]),
  })
  assert_eq(
    @TypeGpu.simulate(energy_fn, [e_in]),
    @TypeGpu.SimValue::Scalar(12.5),
  )
}
