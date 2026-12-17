///|
/// Curated registry of all 29 effects in `opraying/typegpu/Shaders/Effects`,
/// organized by category with lookup helpers.

///|
/// High-level functional category of a shader effect definition.
#derive(Eq, Debug)
pub(all) enum EffectCategory {
  Generators
  Lighting
  Glass
  Shapes
  Filters
  Transitions
}

///|
/// Registry descriptor pairing an effect's canonical name and category with
/// its `@Shaders.ShaderDef` constructor.
pub(all) struct EffectEntry {
  name : String
  category : EffectCategory
  def : () -> @Shaders.ShaderDef
}

///|
/// Return all 29 built-in effect entries in stable catalog order.
pub fn all_effects() -> Array[EffectEntry] {
  [
    { name: "aurora", category: Generators, def: aurora_def, },
    { name: "mesh_gradient", category: Generators, def: mesh_gradient_def, },
    {
      name: "flowing_gradient",
      category: Generators,
      def: flowing_gradient_def,
    },
    { name: "conic_gradient", category: Generators, def: conic_gradient_def, },
    {
      name: "diamond_gradient",
      category: Generators,
      def: diamond_gradient_def,
    },
    { name: "color_wheel", category: Generators, def: color_wheel_def, },
    { name: "plasma_noise", category: Generators, def: plasma_noise_def, },
    { name: "fractal_noise", category: Generators, def: fractal_noise_def, },
    { name: "voronoi_cells", category: Generators, def: voronoi_cells_def, },
    { name: "dot_grid", category: Generators, def: dot_grid_def, },
    { name: "checkerboard", category: Generators, def: checkerboard_def, },
    { name: "contour_lines", category: Generators, def: contour_lines_def, },
    { name: "glass", category: Glass, def: glass_def, },
    { name: "fluted_glass", category: Glass, def: fluted_glass_def, },
    { name: "frost", category: Glass, def: frost_def, },
    { name: "drop_shadow", category: Lighting, def: drop_shadow_def, },
    { name: "glow", category: Lighting, def: glow_def, },
    { name: "godrays", category: Lighting, def: godrays_def, },
    { name: "goo", category: Lighting, def: goo_def, },
    {
      name: "sdf_shape",
      category: Shapes,
      def: fn() { sdf_shape_def(kind=Circle) },
    },
    { name: "blur", category: Filters, def: blur_def, },
    {
      name: "chromatic_aberration",
      category: Filters,
      def: chromatic_aberration_def,
    },
    { name: "dither", category: Filters, def: fn() { dither_def() }, },
    { name: "crt_screen", category: Filters, def: crt_screen_def, },
    { name: "film_grain", category: Filters, def: film_grain_def, },
    {
      name: "brightness_contrast",
      category: Filters,
      def: brightness_contrast_def,
    },
    { name: "duotone", category: Filters, def: duotone_def, },
    { name: "vignette", category: Filters, def: vignette_def, },
    {
      name: "wipe_transition",
      category: Transitions,
      def: fn() { wipe_transition_def(kind=Linear) },
    },
  ]
}

///|
/// Look up an effect entry by exact canonical name (`"aurora"`, `"glass"`, ...).
pub fn find_effect(name : String) -> EffectEntry? {
  for entry in all_effects() {
    if entry.name == name {
      return Some(entry)
    }
  }
  None
}

///|
/// Return every built-in effect entry matching `category`.
pub fn effects_by_category(category : EffectCategory) -> Array[EffectEntry] {
  let out : Array[EffectEntry] = []
  for entry in all_effects() {
    if entry.category == category {
      out.push(entry)
    }
  }
  out
}

///|
/// Return the canonical names of all registered effects in `all_effects()`.
pub fn effect_names() -> Array[String] {
  all_effects().map(fn(e) { e.name })
}
