///|
/// Compute snapshot test: the Game-of-Life fixture registration
/// (`compute_game_of_life.mbt` via `scripts/prebuild.mbtx`) lowered
/// to WGSL and compared against its exact golden.

///|
test "snapshot compute_game_of_life: wgsl" {
  assert_eq(
    @fixtures_gen.compute_game_of_life_life_step_gpu_fn.to_wgsl(),
    "@group(0) @binding(0) var<storage, read> cells: array<u32>;\n@group(0) @binding(1) var<storage, read_write> next_cells: array<u32>;\n\nstruct life_step_params { width: i32, height: i32, };\n@group(0) @binding(2) var<uniform> life_step_u_params: life_step_params;\n@compute @workgroup_size(8, 8, 1)\nfn life_step(@builtin(global_invocation_id) gid: vec3u) {\n  let x = i32(gid.x);\n  let y = i32(gid.y);\n  var count = u32(0);\n  if (((x > 0) && (y > 0))) {\n    count += cells[u32((((y - 1) * life_step_u_params.width) + (x - 1)))];\n  }\n  if ((y > 0)) {\n    count += cells[u32((((y - 1) * life_step_u_params.width) + x))];\n  }\n  if ((((x + 1) < life_step_u_params.width) && (y > 0))) {\n    count += cells[u32((((y - 1) * life_step_u_params.width) + (x + 1)))];\n  }\n  if ((x > 0)) {\n    count += cells[u32(((y * life_step_u_params.width) + (x - 1)))];\n  }\n  if (((x + 1) < life_step_u_params.width)) {\n    count += cells[u32(((y * life_step_u_params.width) + (x + 1)))];\n  }\n  if (((x > 0) && ((y + 1) < life_step_u_params.height))) {\n    count += cells[u32((((y + 1) * life_step_u_params.width) + (x - 1)))];\n  }\n  if (((y + 1) < life_step_u_params.height)) {\n    count += cells[u32((((y + 1) * life_step_u_params.width) + x))];\n  }\n  if ((((x + 1) < life_step_u_params.width) && ((y + 1) < life_step_u_params.height))) {\n    count += cells[u32((((y + 1) * life_step_u_params.width) + (x + 1)))];\n  }\n  let alive = cells[u32(((y * life_step_u_params.width) + x))];\n  var next_state = u32(0);\n  if ((alive == u32(1))) {\n    if (((count == u32(2)) || (count == u32(3)))) {\n      next_state = u32(1);\n    }\n  }\n  else {\n    if ((count == u32(3))) {\n      next_state = u32(1);\n    }\n  }\n  next_cells[u32(((y * life_step_u_params.width) + x))] = next_state;\n}\n"
  )
}

///|
test "snapshot compute_game_of_life: module form matches fn form" {
  assert_eq(
    @TypeGpu.lower_module([
      @fixtures_gen.compute_game_of_life_life_step_gpu_fn,
    ]),
    @fixtures_gen.compute_game_of_life_life_step_gpu_fn.to_wgsl(),
  )
}
