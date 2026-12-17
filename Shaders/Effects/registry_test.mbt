///|
/// Registry completeness, lookup, and end-to-end compose tests for
/// `opraying/typegpu/Shaders/Effects`.

///|
test "registry: all 29 effects are unique, searchable, and compose cleanly" {
  let entries = @Effects.all_effects()
  assert_eq(entries.length(), 29)

  let names = @Effects.effect_names()
  assert_eq(names.length(), 29)

  let seen : Map[String, Bool] = Map([])
  for entry in entries {
    assert_true(!seen.contains(entry.name))
    seen[entry.name] = true
    assert_true(@Effects.find_effect(entry.name) is Some(_))
  }
  assert_true(@Effects.find_effect("nonexistent_effect") is None)

  assert_eq(@Effects.effects_by_category(Generators).length(), 12)
  assert_eq(@Effects.effects_by_category(Glass).length(), 3)
  assert_eq(@Effects.effects_by_category(Lighting).length(), 4)
  assert_eq(@Effects.effects_by_category(Shapes).length(), 1)
  assert_eq(@Effects.effects_by_category(Filters).length(), 8)
  assert_eq(@Effects.effects_by_category(Transitions).length(), 1)

  // Every generator composes standalone and every child effect composes over aurora_def.
  let vs = @Shaders.full_screen_triangle_vs_fn()
  let child_gen = @Effects.aurora_def()
  for entry in entries {
    let d = (entry.def)()
    let root_node = if d.requires_child {
      let c = @Shaders.ShaderNode::new("base", {
        ..child_gen,
        requires_rtt: true,
      })
      @Shaders.ShaderNode::new("fx", d, children=[c])
    } else {
      @Shaders.ShaderNode::new("gen", d)
    }
    let ir = @Shaders.compose_graph([root_node])
    assert_true(ir.passes.length() >= 1)
    let final_pass = ir.passes[ir.passes.length() - 1]
    let wgsl = @TypeGpu.resolve_module([vs, final_pass.fragment_fn])
    assert_true(wgsl.contains("fn " + vs.name + "("))
    assert_true(wgsl.contains("fn " + final_pass.fragment_fn.name + "("))
  }
}
