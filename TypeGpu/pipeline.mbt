///|
/// Pipeline inference layer: assembles a declared vertex/fragment
/// (or compute) `GpuFn` pair plus declared bind-group layouts and
/// vertex layouts into a live `@gpu` pipeline, so call sites never
/// hand-compute the shader module text, pipeline layout, vertex
/// buffer descriptors, or color-target state.
///
/// Inference rules (this wave):
/// - Module WGSL is `lower_module([vertex, fragment?])` (storage
///   declarations shared by both stages are emitted once, in
///   first-appearance order, by `lower_module`). One module serves
///   both stages; entry points are the `GpuFn` names.
/// - Pipeline layout: `desc.bind_groups` (in array order, which is
///   group-index order) becomes an explicit pipeline layout via
///   `declare_pipeline_layout`; an empty list selects the backend
///   auto layout (`layout=None`). This asymmetry with compute
///   (which derives an explicit layout when none are given) is
///   intentional: render resources (textures/samplers/external
///   uniforms) are not described by `GpuFn` metadata, so only
///   storage-derived inference would be incomplete and could
///   prune bindings the caller expects. Callers whose render
///   shader declares storage bindings that may be statically
///   unused (but are bound by fixed slot) must therefore pass
///   explicit `bind_groups`. Bindings referenced by the shader
///   (including `GpuFn.storage` externals, emitted at `@group(0)`)
///   must be covered by the caller-supplied `NamedLayout`s — no
///   inference of bind-group layouts from the storage list happens
///   yet, so a mismatch surfaces as a backend validation error.
/// - Vertex attribs: `desc.vertex_layouts` (one `VertexLayoutInfo`
///   per vertex buffer slot, in order) becomes the `@gpu` vertex
///   buffer layouts via `vertex_buffer_layout`. `vertex_layout_for`
///   numbers attributes from location 0 in *each* layout, so a
///   multi-buffer caller must renumber `shader_location`s across
///   layouts to keep them unique. Every vertex parameter carrying
///   a `ParamAttr.location` must have an attribute with the same
///   `shader_location` somewhere across the layouts — checked by
///   the pure `check_vertex_attribs` (and enforced, via `abort`,
///   in `create_render_pipeline2`). Extra attributes the vertex
///   function does not consume are allowed.
/// - Targets: explicit `desc.targets` win. Otherwise, when a
///   fragment stage is present, a single opaque target
///   `{format: desc.format, blend: None, write_mask: ALL}` is
///   derived (the format cannot be inferred from the fragment
///   return type alone, hence the explicit `desc.format`). With
///   no fragment stage and no targets the call aborts.
/// - Primitive / depth-stencil / multisample are passed through
///   from the descriptor (`desc.primitive` etc.), defaulting to
///   the `@gpu.create_render_pipeline` defaults.
///
/// Checked: varying matching (vertex `ret_attr` location vs
/// fragment `@location` inputs, incl. type equality) and
/// storage-binding coverage of explicit layouts (auto-layout
/// pipelines skip both). Deferred: inference of bind groups or
/// targets beyond the rules above.
///
/// Error style mirrors `declare.mbt`: device-touching functions
/// declare `raise @gpu.GpuError`; programmer mismatches detected
/// here (vertex-attrib coverage, missing targets) `abort`.

///|
/// `@gpu.create_render_pipeline` primitive defaults
/// (`TriangleList`, CCW, no culling, no strip index format).
fn default_primitive_state() -> @gpu.PrimitiveState {
  {
    topology: @gpu.PrimitiveTopology::TriangleList,
    strip_index_format: None,
    front_face: @gpu.FrontFace::CCW,
    cull_mode: @gpu.CullMode::NoCull,
    unclipped_depth: false,
  }
}

///|
/// `@gpu.create_render_pipeline` multisample defaults
/// (count 1, mask all-ones, no alpha-to-coverage).
fn default_multisample_state() -> @gpu.MultisampleState {
  { count: 1U, mask: 0xFFFFFFFFU, alpha_to_coverage_enabled: false, }
}

///|
/// Render-pipeline description consumed by
/// `create_render_pipeline2`. `vertex_layouts` runs parallel to
/// the vertex-buffer slots the pipeline declares; `bind_groups`
/// are the declared layouts to assemble (in group order);
/// `targets` empty derives one opaque target at `format` (see
/// the module notes). `pub(all)` so consumers outside this
/// package can build (or adjust) descriptors directly.
pub(all) struct PipelineDesc {
  vertex : GpuFn
  fragment : GpuFn?
  bind_groups : Array[NamedLayout]
  vertex_layouts : Array[VertexLayoutInfo]
  targets : Array[@gpu.ColorTargetState]
  format : @gpu.TextureFormat
  primitive : @gpu.PrimitiveState
  depth_stencil : @gpu.DepthStencilState?
  multisample : @gpu.MultisampleState
}

///|
/// Build a `PipelineDesc` with `@gpu` defaults: no bind groups
/// (auto layout), no vertex buffers, no explicit targets, format
/// `RGBA8Unorm`, default primitive/multisample state, and no
/// depth-stencil state.
pub fn PipelineDesc::new(
  vertex : GpuFn,
  fragment? : GpuFn,
  bind_groups~ : Array[NamedLayout] = [],
  vertex_layouts~ : Array[VertexLayoutInfo] = [],
  targets~ : Array[@gpu.ColorTargetState] = [],
  format~ : @gpu.TextureFormat = @gpu.TextureFormat::RGBA8Unorm,
  primitive~ : @gpu.PrimitiveState = default_primitive_state(),
  depth_stencil? : @gpu.DepthStencilState,
  multisample~ : @gpu.MultisampleState = default_multisample_state(),
) -> PipelineDesc {
  {
    vertex,
    fragment,
    bind_groups,
    vertex_layouts,
    targets,
    format,
    primitive,
    depth_stencil,
    multisample,
  }
}

///|
/// Pure vertex-attribute coverage check: `None` when the vertex
/// function's `@location` parameters are all covered, `Some(msg)`
/// describing the first mismatch otherwise. A mismatch is:
/// - a duplicated `shader_location` across (or within) `layouts`;
/// - a duplicated `@location` among the vertex parameters;
/// - a negative parameter location;
/// - a parameter `@location(n)` with no attribute at location
///   `n` in any layout.
/// Parameters without a location (builtins such as
/// `vertex_index`, undecorated trailing params) impose no
/// requirement, and attributes the function does not consume are
/// allowed. `create_render_pipeline2` aborts on `Some(msg)`.

///|
/// WGSL name of a vertex format (for pipeline check messages).
fn vertex_format_name(fmt : @gpu.VertexFormat) -> String {
  match fmt {
    Uint8x2 => "uint8x2"
    Uint8x4 => "uint8x4"
    Sint8x2 => "sint8x2"
    Sint8x4 => "sint8x4"
    Unorm8x2 => "unorm8x2"
    Unorm8x4 => "unorm8x4"
    Snorm8x2 => "snorm8x2"
    Snorm8x4 => "snorm8x4"
    Uint16x2 => "uint16x2"
    Uint16x4 => "uint16x4"
    Sint16x2 => "sint16x2"
    Sint16x4 => "sint16x4"
    Unorm16x2 => "unorm16x2"
    Unorm16x4 => "unorm16x4"
    Snorm16x2 => "snorm16x2"
    Snorm16x4 => "snorm16x4"
    Float16x2 => "float16x2"
    Float16x4 => "float16x4"
    Float32 => "float32"
    Float32x2 => "float32x2"
    Float32x3 => "float32x3"
    Float32x4 => "float32x4"
    Uint32 => "uint32"
    Uint32x2 => "uint32x2"
    Uint32x3 => "uint32x3"
    Uint32x4 => "uint32x4"
    Sint32 => "sint32"
    Sint32x2 => "sint32x2"
    Sint32x3 => "sint32x3"
    Sint32x4 => "sint32x4"
  }
}

///|
/// Whether a vertex attribute format can feed a parameter of the
/// given WGSL type (exact component-count and family match;
/// the normalized unorm/snorm formats decode to float, so they
/// feed both the `f32` and `f16` vector types of the same width;
/// `Vec3h` has no core WebGPU vertex format and never matches).
fn vertex_format_ok(ty : WgslType, fmt : @gpu.VertexFormat) -> Bool {
  match (ty, fmt) {
    (F32, @gpu.VertexFormat::Float32) => true
    (Vec2f, @gpu.VertexFormat::Float32x2) => true
    (Vec3f, @gpu.VertexFormat::Float32x3) => true
    (Vec4f, @gpu.VertexFormat::Float32x4) => true
    (I32, @gpu.VertexFormat::Sint32) => true
    (Vec2i, @gpu.VertexFormat::Sint32x2) => true
    (Vec3i, @gpu.VertexFormat::Sint32x3) => true
    (Vec4i, @gpu.VertexFormat::Sint32x4) => true
    (U32, @gpu.VertexFormat::Uint32) => true
    (Vec2u, @gpu.VertexFormat::Uint32x2) => true
    (Vec3u, @gpu.VertexFormat::Uint32x3) => true
    (Vec4u, @gpu.VertexFormat::Uint32x4) => true
    (Vec2u, @gpu.VertexFormat::Uint8x2) => true
    (Vec4u, @gpu.VertexFormat::Uint8x4) => true
    (Vec2i, @gpu.VertexFormat::Sint8x2) => true
    (Vec4i, @gpu.VertexFormat::Sint8x4) => true
    (Vec2u, @gpu.VertexFormat::Uint16x2) => true
    (Vec4u, @gpu.VertexFormat::Uint16x4) => true
    (Vec2i, @gpu.VertexFormat::Sint16x2) => true
    (Vec4i, @gpu.VertexFormat::Sint16x4) => true
    (Vec2h, @gpu.VertexFormat::Float16x2) => true
    (Vec4h, @gpu.VertexFormat::Float16x4) => true
    (Vec2f, @gpu.VertexFormat::Unorm8x2) => true
    (Vec2f, @gpu.VertexFormat::Snorm8x2) => true
    (Vec2f, @gpu.VertexFormat::Unorm16x2) => true
    (Vec2f, @gpu.VertexFormat::Snorm16x2) => true
    (Vec2h, @gpu.VertexFormat::Unorm8x2) => true
    (Vec2h, @gpu.VertexFormat::Snorm8x2) => true
    (Vec2h, @gpu.VertexFormat::Unorm16x2) => true
    (Vec2h, @gpu.VertexFormat::Snorm16x2) => true
    (Vec4f, @gpu.VertexFormat::Unorm8x4) => true
    (Vec4f, @gpu.VertexFormat::Snorm8x4) => true
    (Vec4f, @gpu.VertexFormat::Unorm16x4) => true
    (Vec4f, @gpu.VertexFormat::Snorm16x4) => true
    (Vec4h, @gpu.VertexFormat::Unorm8x4) => true
    (Vec4h, @gpu.VertexFormat::Snorm8x4) => true
    (Vec4h, @gpu.VertexFormat::Unorm16x4) => true
    (Vec4h, @gpu.VertexFormat::Snorm16x4) => true
    _ => false
  }
}

///|
pub fn check_vertex_attribs(
  vertex_fn : GpuFn,
  layouts : Array[VertexLayoutInfo],
) -> String? {
  let attrib_locations : Array[UInt32] = []
  let attrib_formats : Map[UInt32, @gpu.VertexFormat] = Map([])
  for info in layouts {
    for attrib in info.attribs {
      if attrib_locations.contains(attrib.shader_location) {
        return Some(
          "duplicate vertex attribute shader_location " +
          "\{attrib.shader_location} across vertex layouts",
        )
      }
      attrib_locations.push(attrib.shader_location)
      attrib_formats[attrib.shader_location] = attrib.format
    }
  }
  let param_locations : Array[Int32] = []
  for i in 0..<vertex_fn.params.length() {
    let param = vertex_fn.params[i]
    let attr = param_attr_for(vertex_fn.param_attrs, i)
    match attr {
      Some(a) =>
        match a.location {
          Some(loc) => {
            if loc < 0 {
              return Some(
                "vertex param \"\{param.name}\" has negative " +
                "@location(\{loc})",
              )
            }
            if param_locations.contains(loc) {
              return Some(
                "duplicate @location(\{loc}) on vertex params " +
                "(param \"\{param.name}\")",
              )
            }
            param_locations.push(loc)
            if !attrib_locations.contains(loc.reinterpret_as_uint()) {
              return Some(
                "vertex param \"\{param.name}\" needs " +
                "@location(\{loc}) but no vertex layout declares " +
                "shader_location \{loc}",
              )
            }
            match attrib_formats.get(loc.reinterpret_as_uint()) {
              Some(fmt) =>
                if !vertex_format_ok(param.ty, fmt) {
                  return Some(
                    "vertex param \"\{param.name}\" @location(\{loc}) " +
                    "is incompatible with vertex format " +
                    vertex_format_name(fmt),
                  )
                }
              None => ()
            }
          }
          None => ()
        }
      None => ()
    }
  }
  None
}

///|
/// Resolve the color targets for `desc`: the explicit targets
/// when given, else the single derived opaque target
/// `{format: desc.format, blend: None, write_mask: ALL}` when a
/// fragment stage is present. Aborts when neither is available
/// (no fragment stage and no targets — a programmer error).
pub fn resolve_color_targets(
  desc : PipelineDesc,
) -> Array[@gpu.ColorTargetState] {
  if !desc.targets.is_empty() {
    desc.targets
  } else {
    match desc.fragment {
      Some(_) =>
        [
          {
            format: desc.format,
            blend: None,
            write_mask: @gpu.COLOR_WRITE_ALL,
          },
        ]
      None =>
        match desc.depth_stencil {
          Some(_) => []
          None =>
            abort(
              "TypeGpu pipeline resolve_color_targets: no fragment " +
              "stage, no depth_stencil, and no explicit targets",
            )
        }
    }
  }
}

///|
/// Pipeline layout for `named_layouts` in array order (group
/// order), or `None` for the backend auto layout when the list
/// is empty. Wraps `declare_pipeline_layout` over the layouts'
/// `GpuBindGroupLayout`s.
pub fn pipeline_layout_of(
  device : @gpu.GpuDevice,
  named_layouts : Array[NamedLayout],
  label~ : String = "",
) -> @gpu.GpuPipelineLayout? raise @gpu.GpuError {
  if named_layouts.is_empty() {
    None
  } else {
    // Order layouts by their declared group index; gaps are
    // filled with empty layouts so `@group(N)` numbers line up
    // with `NamedLayout.index`. Duplicate indices abort.
    let mut max_index : UInt32 = 0U
    for named in named_layouts {
      if named.index > max_index {
        max_index = named.index
      }
    }
    if max_index >= 64U {
      abort(
        "TypeGpu pipeline pipeline_layout_of: group index \{max_index} exceeds maximum (63)",
      )
    }
    let layouts : Array[@gpu.GpuBindGroupLayout] = []
    let gap_layouts : Array[@gpu.GpuBindGroupLayout] = []
    defer (for g in gap_layouts {
      g.release()
    })
    let mut expected : UInt32 = 0U
    while expected <= max_index {
      let mut found : NamedLayout? = None
      for named in named_layouts {
        if named.index == expected {
          match found {
            Some(_) =>
              abort(
                "TypeGpu pipeline pipeline_layout_of: duplicate " +
                "group index \{expected}",
              )
            None => found = Some(named)
          }
        }
      }
      match found {
        Some(named) => layouts.push(named.layout)
        None => {
          let gap = device.create_bind_group_layout(
            [],
            label="\{label}-gap-\{expected}",
          )
          gap_layouts.push(gap)
          layouts.push(gap)
        }
      }
      expected += 1U
    }
    Some(declare_pipeline_layout(device, layouts, label~))
  }
}

///|
/// Parse the integer inside a `location(N)` ret-attr string.
/// Returns `None` for any other shape.
fn parse_location_number(attr : String) -> Int32? {
  if !attr.has_prefix("location(") || !attr.has_suffix(")") {
    return None
  }
  let chars : Array[Char] = []
  for c in attr {
    chars.push(c)
  }
  let mut lo = 9
  let mut hi = chars.length() - 1
  while lo < hi && chars[lo] == ' ' {
    lo += 1
  }
  while hi > lo && chars[hi - 1] == ' ' {
    hi -= 1
  }
  if lo >= hi {
    return None
  }
  let mut neg = false
  if chars[lo] == '-' {
    neg = true
    lo += 1
  }
  if lo >= hi {
    return None
  }
  let mut val : Int64 = 0L
  while lo < hi {
    let code = chars[lo].to_int()
    if code < 48 || code > 57 {
      return None
    }
    val = val * 10L + (code - 48).to_int64()
    if (neg && -val < -2147483648L) || (!neg && val > 2147483647L) {
      return None
    }
    lo += 1
  }
  Some(if neg { (-val).to_int() } else { val.to_int() })
}

///|
/// Varying matching between a vertex stage and a fragment stage.
/// The vertex stage must produce `@builtin(position) vec4<f32>`
/// (as a struct field or the legacy single return), and every
/// fragment parameter carrying `@location(N)` must be produced by
/// a vertex output at the same location with the same type
/// (struct `ret_fields` locations, or the legacy single-output
/// `ret_attr = "location(N)"`). Builtin-attributed fragment
/// inputs need no matching. Returns `None` when compatible.
pub fn check_varyings(vertex : GpuFn, fragment : GpuFn?) -> String? {
  let produced : Map[Int32, WgslType] = Map([])
  for f in vertex.ret_fields {
    match f.attr.location {
      Some(loc) => {
        if produced.contains(loc) {
          return Some("duplicate vertex output @location(\{loc})")
        }
        produced[loc] = f.ty
      }
      None => ()
    }
  }
  let mut has_position = false
  for f in vertex.ret_fields {
    match f.attr.builtin {
      Some("position") => if f.ty == WgslType::Vec4f { has_position = true }
      _ => ()
    }
  }
  match vertex.ret_attr {
    Some("builtin(position)") =>
      if vertex.ret == Some(WgslType::Vec4f) {
        has_position = true
      }
    Some(a) =>
      match parse_location_number(a) {
        Some(loc) =>
          match vertex.ret {
            Some(ty) => {
              if produced.contains(loc) {
                return Some("duplicate vertex output @location(\{loc})")
              }
              produced[loc] = ty
            }
            None => ()
          }
        None => ()
      }
    None => ()
  }
  if !has_position {
    return Some("vertex entry must return @builtin(position) vec4<f32>")
  }
  match fragment {
    None => None
    Some(frag) => {
      for i in 0..<frag.params.length() {
        let attr = param_attr_for(frag.param_attrs, i)
        match attr {
          Some(a) =>
            match a.location {
              Some(loc) =>
                match produced.get(loc) {
                  Some(vty) =>
                    if vty != frag.params[i].ty {
                      return Some("varying type mismatch at @location(\{loc})")
                    }
                  None =>
                    return Some(
                      "fragment input @location(\{loc}) has no matching vertex output",
                    )
                }
              None => ()
            }
          None => ()
        }
      }
      None
    }
  }
}

///|
/// Storage-binding coverage for a whole module of fns: every
/// entry of `merged_module_storage(fns)` (binding index =
/// position in the merged, first-appearance-ordered list at
/// `@group(0)`, mirroring `lower_module`) must be named by some
/// layout whose group index is 0, at exactly that binding
/// number, with the kind matching the inferred access exactly
/// (`"readonly_storage"` for `read`, `"storage"` for
/// `read_write`; a binding with no recorded kind fails). Each
/// params-bearing fn's implicit `<fn>_u_params` uniform binding
/// (`merged storage count + ordinal among params-bearing fns`,
/// mirroring `lower_module` numbering) must likewise be covered
/// by a `uniform` entry. Returns `None` when covered,
/// `Some(msg)` otherwise. Callers using the auto pipeline
/// layout (no explicit layouts) skip this check — reflection
/// covers them instead.
fn flatten_fns_for_layout(fns : ArrayView[GpuFn]) -> Array[GpuFn] {
  let visiting : Map[String, Bool] = Map([])
  let seen : Map[String, Bool] = Map([])
  let out : Array[GpuFn] = []
  fn visit(f : GpuFn) -> Unit {
    if visiting.contains(f.name) || seen.contains(f.name) {
      return
    }
    visiting[f.name] = true
    for dep in f.deps {
      visit(dep)
    }
    visiting.remove(f.name)
    seen[f.name] = true
    out.push(f)
  }
  for f in fns {
    visit(f)
  }
  out
}

///|
fn binding_kind_tag(
  kind : BindingKind,
  name : String,
  writes : Map[String, Bool],
) -> String {
  match kind {
    Uniform(_) => "uniform"
    StorageRead(_) => "readonly_storage"
    StorageReadWrite(_) => "storage"
    StorageStruct(_) =>
      match writes.get(name) {
        Some(true) => "storage"
        _ => "readonly_storage"
      }
    Texture(_) => "texture"
    Sampler => "sampler"
    ComparisonSampler => "comparison_sampler"
    StorageTexture(_, _) => "storage_texture"
  }
}

///|
pub fn check_storage_coverage(
  fns : Array[GpuFn],
  layouts : Array[NamedLayout],
) -> String? {
  let flat_fns = flatten_fns_for_layout(fns[:])
  let merged = merged_module_storage(flat_fns)
  for i in 0..<merged.length() {
    let (name, _, access) = merged[i]
    let want = i.reinterpret_as_uint()
    let expected_kind = if access == "read" {
      "readonly_storage"
    } else {
      "storage"
    }
    let mut covered = false
    let mut wrong_kind = false
    let mut missing_kind = false
    for layout in layouts {
      if layout.index == 0U {
        match layout.binding_index(name) {
          Some(b) =>
            if b == want {
              match layout.kinds.get(b) {
                Some(k) =>
                  if k == expected_kind {
                    covered = true
                  } else {
                    wrong_kind = true
                  }
                None => missing_kind = true
              }
            }
          None => ()
        }
      }
    }
    if covered {
      continue
    }
    if wrong_kind {
      return Some(
        "storage buffer '" +
        name +
        "' (binding \{i}) bound with wrong kind (expected " +
        expected_kind +
        ")",
      )
    }
    if missing_kind {
      return Some(
        "storage buffer '" +
        name +
        "' (binding \{i}) has no kind recorded (expected " +
        expected_kind +
        ")",
      )
    }
    return Some(
      "storage buffer '" +
      name +
      "' (binding \{i}) not covered by any NamedLayout at group 0 (expected " +
      expected_kind +
      ")",
    )
  }
  let all_writes : Map[String, Bool] = Map([])
  for f in flat_fns {
    stmt_write_roots(f.body, all_writes)
  }
  for f in flat_fns {
    for sb in f.bindings {
      if binding_is_storage(sb.kind) {
        let expected_kind = binding_kind_tag(sb.kind, sb.name, all_writes)
        let mut covered = false
        let mut wrong_kind = false
        let mut missing_kind = false
        for layout in layouts {
          if layout.index == sb.group {
            match layout.binding_index(sb.name) {
              Some(b) =>
                if b == sb.binding {
                  match layout.kinds.get(b) {
                    Some(k) =>
                      if k == expected_kind {
                        covered = true
                      } else {
                        wrong_kind = true
                      }
                    None => missing_kind = true
                  }
                }
              None => ()
            }
          }
        }
        if !covered {
          if wrong_kind {
            return Some(
              "storage buffer '" +
              sb.name +
              "' (group \{sb.group} binding \{sb.binding}) bound with wrong kind (expected " +
              expected_kind +
              ")",
            )
          }
          if missing_kind {
            return Some(
              "storage buffer '" +
              sb.name +
              "' (group \{sb.group} binding \{sb.binding}) has no kind recorded (expected " +
              expected_kind +
              ")",
            )
          }
          return Some(
            "storage buffer '" +
            sb.name +
            "' (group \{sb.group} binding \{sb.binding}) not covered by any NamedLayout at group \{sb.group} (expected " +
            expected_kind +
            ")",
          )
        }
      }
    }
  }
  let mut params_ordinal = 0
  for f in flat_fns {
    if compute_uniform_param_count(f) > 0 {
      let binding = merged.length() + params_ordinal
      let need = binding.reinterpret_as_uint()
      params_ordinal += 1
      let uname = wgsl_emit_name(f.name) + "_u_params"
      let mut ucovered = false
      for layout in layouts {
        if layout.index == 0U {
          match layout.kinds.get(need) {
            Some("uniform") => ucovered = true
            _ => ()
          }
        }
      }
      if !ucovered {
        return Some(
          "uniform params '" +
          uname +
          "' (binding \{binding}) not covered by any NamedLayout at group 0 (expected uniform)",
        )
      }
    }
  }
  None
}

///|
/// Create a render pipeline from `desc`: lowers
/// `[vertex, fragment?]` into one shader module, assembles the
/// pipeline layout from `desc.bind_groups` (auto when empty —
/// intentional asymmetry with compute: render resources such as
/// textures/samplers/external uniforms are not in `GpuFn`
/// metadata, so no explicit layout is derived here; callers
/// with declared-but-possibly-unused storage bindings must pass
/// explicit `bind_groups`),
/// derives vertex buffer layouts from `desc.vertex_layouts`, and
/// resolves color targets per `resolve_color_targets`. Aborts on
/// a vertex-attrib coverage mismatch (see `check_vertex_attribs`)
/// or on a fragment-less descriptor without targets; stage
/// bindings the explicit layouts do not cover surface as backend
/// validation errors.
pub fn create_render_pipeline2(
  device : @gpu.GpuDevice,
  desc : PipelineDesc,
  label~ : String = "",
) -> @gpu.GpuRenderPipeline raise @gpu.GpuError {
  match check_vertex_attribs(desc.vertex, desc.vertex_layouts) {
    Some(msg) => abort("TypeGpu pipeline create_render_pipeline2: " + msg)
    None => ()
  }
  match check_varyings(desc.vertex, desc.fragment) {
    Some(msg) => abort("TypeGpu pipeline create_render_pipeline2: " + msg)
    None => ()
  }
  let targets = resolve_color_targets(desc)
  let vertex_entry = { ..desc.vertex, as_entry: true, }
  let fns : Array[GpuFn] = match desc.fragment {
    Some(fragment) => [vertex_entry, { ..fragment, as_entry: true, }]
    None => [vertex_entry]
  }
  if desc.bind_groups.length() > 0 {
    match check_storage_coverage(fns, desc.bind_groups) {
      Some(msg) => abort("TypeGpu pipeline create_render_pipeline2: " + msg)
      None => ()
    }
  }
  let shader_module = device.create_shader_module(
    resolve_module(fns[:]),
    label~,
  )
  defer shader_module.release()
  let layout : @gpu.GpuPipelineLayout? = pipeline_layout_of(
    device,
    desc.bind_groups,
    label~,
  )
  defer (match layout {
    Some(l) => l.release()
    None => ()
  })
  let fragment_module : @gpu.GpuShaderModule? = match desc.fragment {
    Some(_) => Some(shader_module)
    None => None
  }
  let fragment_entry_point = match desc.fragment {
    Some(fragment) => wgsl_emit_name(fragment.name)
    None => ""
  }
  let target_states : Array[@gpu.ColorTargetState?] = targets.map(fn(target) {
    Some(target)
  })
  let vertex_buffers : Array[@gpu.VertexBufferLayout] = desc.vertex_layouts.map(fn(
      info,
    ) {
      vertex_buffer_layout(info)
    },
  )
  let strip_index_format : @gpu.IndexFormat? = desc.primitive.strip_index_format
  let depth_stencil : @gpu.DepthStencilState? = desc.depth_stencil
  device.create_render_pipeline(
    layout?,
    shader_module,
    vertex_entry_point=wgsl_emit_name(desc.vertex.name),
    fragment_module?,
    fragment_entry_point~,
    targets=target_states[:],
    vertex_buffers=vertex_buffers[:],
    topology=desc.primitive.topology,
    strip_index_format?,
    front_face=desc.primitive.front_face,
    cull_mode=desc.primitive.cull_mode,
    unclipped_depth=desc.primitive.unclipped_depth,
    depth_stencil?,
    sample_count=desc.multisample.count,
    sample_mask=desc.multisample.mask,
    alpha_to_coverage_enabled=desc.multisample.alpha_to_coverage_enabled,
    label~,
  )
}

///|
fn wgsl_storage_elem_min_size(elem : WgslType) -> UInt64? {
  match elem {
    F16 => Some(2UL)
    F32 | I32 | U32 | Bool | AtomicU32 | AtomicI32 | Vec2h => Some(4UL)
    Vec2f | Vec2i | Vec2u | AtomicVec2u | Vec3h | Vec4h => Some(8UL)
    Vec3f | Vec4f | Vec3i | Vec4i | Vec3u | Vec4u | Mat2x2f => Some(16UL)
    Mat3x3f => Some(48UL)
    Mat4f => Some(64UL)
    _ => None
  }
}

///|
fn wgsl_param_align_size(ty : WgslType) -> (Int32, Int32) {
  wgsl_type_align_size(ty, true)
}

///|
fn wgsl_type_align_size(
  ty : WgslType,
  uniform_nested_struct : Bool,
) -> (Int32, Int32) {
  match ty {
    F16 => (2, 2)
    F32 | I32 | U32 | Bool | AtomicU32 | AtomicI32 => (4, 4)
    Vec2h => (4, 4)
    Vec3h => (8, 6)
    Vec4h => (8, 8)
    Vec2f | Vec2i | Vec2u | Vec2b | AtomicVec2u => (8, 8)
    Vec3f | Vec3i | Vec3u | Vec3b => (16, 12)
    Vec4f | Vec4i | Vec4u | Vec4b => (16, 16)
    Mat2x2f => (8, 16)
    Mat3x3f => (16, 48)
    Mat4f => (16, 64)
    Ptr(_, inner) => wgsl_type_align_size(inner, uniform_nested_struct)
    ArrayOf(elem) => {
      let (a, s) = wgsl_type_align_size(elem, uniform_nested_struct)
      (a, round_up(s, a))
    }
    Struct(_, fields) => {
      if fields.is_empty() {
        return (1, 0)
      }
      let mut cursor = 0
      let mut max_align = 1
      for pair in fields {
        let fty = pair.1
        let (fa, fsz) = wgsl_type_align_size(fty, uniform_nested_struct)
        let nested_struct = uniform_nested_struct && fty is Struct(_, _)
        let a = if nested_struct { fa.max(16) } else { fa }
        let fp = if nested_struct { round_up(fsz, 16) } else { fsz }
        max_align = max_align.max(a)
        cursor = round_up(cursor, a) + fp
      }
      (max_align, round_up(cursor, max_align))
    }
    _ => (4, 4)
  }
}

///|
fn compute_uniform_params_min_size(f : GpuFn) -> UInt64 {
  let mut cursor = 0
  let mut max_align = 1
  for i in 0..<f.params.length() {
    if compute_builtin_for_index(f, i) is None {
      let (a, sz) = wgsl_param_align_size(f.params[i].ty)
      max_align = max_align.max(a)
      cursor = round_up(cursor, a) + sz
    }
  }
  let total = round_up(cursor, max_align)
  total.max(2).to_uint64()
}

///|
fn entry_stage_visibility(entry : EntryKind) -> UInt32 {
  match entry {
    Compute(_, _, _) => @gpu.SHADER_STAGE_COMPUTE
    Vertex => @gpu.SHADER_STAGE_VERTEX
    Fragment => @gpu.SHADER_STAGE_FRAGMENT
  }
}

///|
fn gpu_binding_layout_for(
  kind : BindingKind,
  name : String,
  writes : Map[String, Bool],
) -> (@gpu.BindingLayout, String, UInt64?) {
  match kind {
    Uniform(ty) => {
      let (_, sz) = wgsl_type_align_size(ty, true)
      (
        @gpu.BindingLayout::Buffer(@gpu.BufferBindingType::Uniform),
        "uniform",
        Some(sz.max(4).to_uint64()),
      )
    }
    StorageRead(ty) => {
      let (a, sz) = wgsl_type_align_size(ty, false)
      (
        @gpu.BindingLayout::Buffer(@gpu.BufferBindingType::ReadOnlyStorage),
        "readonly_storage",
        Some(round_up(sz, a).max(1).to_uint64()),
      )
    }
    StorageReadWrite(ty) => {
      let (a, sz) = wgsl_type_align_size(ty, false)
      (
        @gpu.BindingLayout::Buffer(@gpu.BufferBindingType::Storage),
        "storage",
        Some(round_up(sz, a).max(1).to_uint64()),
      )
    }
    StorageStruct(ty) => {
      let (_, sz) = wgsl_type_align_size(ty, false)
      let is_rw = match writes.get(name) {
        Some(true) => true
        _ => false
      }
      let (bty, tag) = if is_rw {
        (@gpu.BufferBindingType::Storage, "storage")
      } else {
        (@gpu.BufferBindingType::ReadOnlyStorage, "readonly_storage")
      }
      (@gpu.BindingLayout::Buffer(bty), tag, Some(sz.max(4).to_uint64()))
    }
    Texture(ty) => {
      let bl = match ty {
        Texture2d =>
          @gpu.BindingLayout::Texture(
            sample_type=@gpu.TextureSampleType::Float,
            view_dimension=@gpu.TextureViewDimension::D2,
            multisampled=false,
          )
        Texture2dArray =>
          @gpu.BindingLayout::Texture(
            sample_type=@gpu.TextureSampleType::Float,
            view_dimension=@gpu.TextureViewDimension::D2Array,
            multisampled=false,
          )
        Texture3d =>
          @gpu.BindingLayout::Texture(
            sample_type=@gpu.TextureSampleType::Float,
            view_dimension=@gpu.TextureViewDimension::D3,
            multisampled=false,
          )
        TextureCube =>
          @gpu.BindingLayout::Texture(
            sample_type=@gpu.TextureSampleType::Float,
            view_dimension=@gpu.TextureViewDimension::Cube,
            multisampled=false,
          )
        TextureDepth2d =>
          @gpu.BindingLayout::Texture(
            sample_type=@gpu.TextureSampleType::Depth,
            view_dimension=@gpu.TextureViewDimension::D2,
            multisampled=false,
          )
        TextureMultisampled2d =>
          @gpu.BindingLayout::Texture(
            sample_type=@gpu.TextureSampleType::Float,
            view_dimension=@gpu.TextureViewDimension::D2,
            multisampled=true,
          )
        _ =>
          abort(
            "derive_bind_group_layouts: unsupported texture type for binding '" +
            name +
            "'",
          )
      }
      (bl, "texture", None)
    }
    Sampler =>
      (
        @gpu.BindingLayout::Sampler(@gpu.SamplerBindingType::Filtering),
        "sampler",
        None,
      )
    ComparisonSampler =>
      (
        @gpu.BindingLayout::Sampler(@gpu.SamplerBindingType::Comparison),
        "comparison_sampler",
        None,
      )
    StorageTexture(fmt_str, acc_str) => {
      let format = match @gpu.TextureFormat::parse(fmt_str) {
        Some(f) => f
        None =>
          abort(
            "derive_bind_group_layouts: unknown storage texture format '" +
            fmt_str +
            "'",
          )
      }
      let access = match acc_str {
        "write" | "write-only" => @gpu.StorageTextureAccess::WriteOnly
        "read" | "read-only" => @gpu.StorageTextureAccess::ReadOnly
        "read_write" | "read-write" => @gpu.StorageTextureAccess::ReadWrite
        _ =>
          abort(
            "derive_bind_group_layouts: unknown storage texture access '" +
            acc_str +
            "'",
          )
      }
      (
        @gpu.BindingLayout::StorageTexture(
          format~,
          access~,
          view_dimension=@gpu.TextureViewDimension::D2,
        ),
        "storage_texture",
        None,
      )
    }
  }
}

///|
fn collect_fns_and_stage_visibility(
  roots : ArrayView[GpuFn],
) -> (Array[GpuFn], Map[String, UInt32]) {
  let flat = flatten_fns_for_layout(roots)
  let fn_vis : Map[String, UInt32] = Map([])
  fn propagate(f : GpuFn, vis : UInt32) -> Unit {
    let prev = fn_vis.get(f.name).unwrap_or(0U)
    if (prev & vis) == vis && prev != 0U {
      return
    }
    fn_vis[f.name] = prev | vis
    for dep in f.deps {
      propagate(dep, vis)
    }
  }
  for root in roots {
    propagate(root, entry_stage_visibility(root.entry))
  }
  (flat, fn_vis)
}

///|
/// Derive ordered `@group(g)` explicit `NamedLayout` objects across `fns`
/// (including transitive `deps`), merging explicit `ShaderBinding`s and
/// legacy compute `storage`/`u_params` declarations. Returns one `NamedLayout`
/// per non-empty group in ascending `@group` index order.
pub fn derive_bind_group_layouts(
  device : @gpu.GpuDevice,
  fns : ArrayView[GpuFn],
  label~ : String = "",
) -> Array[NamedLayout] raise @gpu.GpuError {
  let (flat_fns, fn_vis) = collect_fns_and_stage_visibility(fns)
  let all_writes = collect_module_writes(flat_fns)
  let group_slots : Map[
    UInt32,
    Array[(UInt32, String, @gpu.BindGroupLayoutEntry, String)],
  ] = Map([])
  let binding_src : Map[String, ShaderBinding] = Map([])
  let legacy_names : Map[String, Bool] = Map([])
  let add_slot = (
    g : UInt32,
    b : UInt32,
    name : String,
    entry : @gpu.BindGroupLayoutEntry,
    kind_tag : String,
  ) => {
    let arr = match group_slots.get(g) {
      Some(xs) => xs
      None => {
        let xs : Array[(UInt32, String, @gpu.BindGroupLayoutEntry, String)] = []
        group_slots[g] = xs
        xs
      }
    }
    arr.push((b, name, entry, kind_tag))
  }
  let merged_storage = merged_module_storage(flat_fns)
  let mut storage_vis = 0U
  for f in flat_fns {
    if f.storage.length() > 0 {
      storage_vis = storage_vis |
        fn_vis.get(f.name).unwrap_or(entry_stage_visibility(f.entry))
    }
  }
  for i in 0..<merged_storage.length() {
    let (name, elem, access) = merged_storage[i]
    let b = i.reinterpret_as_uint()
    let (bty, tag) = if access == "read" {
      (@gpu.BufferBindingType::ReadOnlyStorage, "readonly_storage")
    } else {
      (@gpu.BufferBindingType::Storage, "storage")
    }
    legacy_names[name] = true
    add_slot(
      0U,
      b,
      name,
      {
        binding: b,
        visibility: storage_vis,
        layout: @gpu.BindingLayout::Buffer(bty),
        has_dynamic_offset: false,
        min_binding_size: wgsl_storage_elem_min_size(elem),
      },
      tag,
    )
  }
  let mut next_u_binding = merged_storage.length()
  for f in flat_fns {
    if compute_uniform_param_count(f) > 0 {
      let b = next_u_binding.reinterpret_as_uint()
      next_u_binding += 1
      let uname = wgsl_emit_name(f.name) + "_u_params"
      legacy_names[uname] = true
      add_slot(
        0U,
        b,
        uname,
        {
          binding: b,
          visibility: fn_vis.get(f.name).unwrap_or(@gpu.SHADER_STAGE_COMPUTE),
          layout: @gpu.BindingLayout::Buffer(@gpu.BufferBindingType::Uniform),
          has_dynamic_offset: false,
          min_binding_size: Some(compute_uniform_params_min_size(f)),
        },
        "uniform",
      )
    }
  }
  for f in flat_fns {
    let vis = fn_vis.get(f.name).unwrap_or(entry_stage_visibility(f.entry))
    for sb in f.bindings {
      if legacy_names.contains(sb.name) {
        abort(
          "derive_bind_group_layouts: binding '" +
          sb.name +
          "' collides with legacy storage/u_params binding",
        )
      }
      match binding_src.get(sb.name) {
        Some(prev) =>
          if prev.group != sb.group || prev.binding != sb.binding {
            abort(
              "derive_bind_group_layouts: binding '" +
              sb.name +
              "' declared at multiple @group/@binding slots",
            )
          }
        None => ()
      }
      let arr = match group_slots.get(sb.group) {
        Some(xs) => xs
        None => {
          let xs : Array[(UInt32, String, @gpu.BindGroupLayoutEntry, String)] = []
          group_slots[sb.group] = xs
          xs
        }
      }
      let mut updated = false
      for idx in 0..<arr.length() {
        let (pb, pname, pentry, ptag) = arr[idx]
        if pb == sb.binding {
          let same_binding = match binding_src.get(pname) {
            Some(prev_sb) => pname == sb.name && prev_sb == sb
            None => false
          }
          if !same_binding {
            abort(
              "derive_bind_group_layouts: conflicting binding at @group(\{sb.group}) @binding(\{sb.binding})",
            )
          }
          arr[idx] = (
            pb,
            pname,
            { ..pentry, visibility: pentry.visibility | vis, },
            ptag,
          )
          updated = true
          break
        }
      }
      if !updated {
        binding_src[sb.name] = sb
        let (layout, tag, min_sz) = gpu_binding_layout_for(
          sb.kind,
          sb.name,
          all_writes,
        )
        arr.push(
          (
            sb.binding,
            sb.name,
            {
              binding: sb.binding,
              visibility: vis,
              layout,
              has_dynamic_offset: false,
              min_binding_size: min_sz,
            },
            tag,
          ),
        )
      }
    }
  }
  let groups : Array[UInt32] = []
  for g, _ in group_slots {
    groups.push(g)
  }
  groups.sort()
  let result : Array[NamedLayout] = Array(capacity=groups.length())
  errdefer (for prev in result {
    prev.layout.release()
  })
  for g in groups {
    let arr = group_slots.get(g).unwrap()
    arr.sort_by((a, b) => a.0.compare(b.0))
    let entries : Array[@gpu.BindGroupLayoutEntry] = Array(
      capacity=arr.length(),
    )
    let names : Map[String, UInt32] = Map([])
    let kinds : Map[UInt32, String] = Map([])
    for item in arr {
      let (b, name, entry, tag) = item
      entries.push(entry)
      names[name] = b
      kinds[b] = tag
    }
    let bgl = device.create_bind_group_layout(entries[:], label~)
    result.push({ layout: bgl, index: g, names, kinds, })
  }
  result
}

///|
/// Derive an explicit `@group(0)` bind group layout for a compute
/// fn from its declared storage buffers (binding = declaration
/// index, mirroring lowering) plus the `<fn>_params` uniform when
/// the fn takes non-builtin parameters (binding = storage count).
/// Storage access is inferred with `storage_with_access` exactly
/// as in lowering: a never-written buffer becomes a
/// `ReadOnlyStorage` entry (`"readonly_storage"` kind; a plain
/// writable `Storage` entry would fail WebGPU validation against
/// `var<storage, read>`), a written one a `Storage` entry
/// (`"storage"` kind).
///
/// Each storage entry carries `min_binding_size` matching one WGSL
/// array element stride (`wgsl_storage_elem_min_size`: e.g. `4` for
/// `f32`, `8` for `vec3h`, `16` for `vec3f`/`vec4f`), and any
/// `<fn>_u_params` uniform entry carries the exact aligned WGSL
/// struct size (`compute_uniform_params_min_size`), matching
/// `declare_bind_group` / `bind_group_layout_named` on equivalent
/// layouts.
///
/// The returned `NamedLayout` carries the storage names, the
/// `<fn>_u_params` uniform variable name (as lowered), and kind
/// tags (`"storage"` / `"readonly_storage"` / `"uniform"`) so
/// callers can build matching bind groups via
/// `declare_bind_group`-style assembly.
pub fn derive_compute_layout(
  device : @gpu.GpuDevice,
  f : GpuFn,
  label~ : String = "",
) -> NamedLayout raise @gpu.GpuError {
  if !f.bindings.is_empty() || !f.deps.is_empty() {
    let layouts = derive_bind_group_layouts(device, [f], label~)
    if layouts.is_empty() {
      let empty : Array[@gpu.BindGroupLayoutEntry] = []
      let bgl = device.create_bind_group_layout(empty[:], label~)
      return { layout: bgl, index: 0U, names: {}, kinds: {}, }
    }
    if layouts.length() != 1 || layouts[0].index != 0U {
      for nl in layouts {
        nl.layout.release()
      }
      abort(
        "derive_compute_layout: compute layout requires a single @group(0) layout; use derive_bind_group_layouts",
      )
    }
    return layouts[0]
  }
  let entries : Array[@gpu.BindGroupLayoutEntry] = []
  let names : Map[String, UInt32] = Map([])
  let kinds : Map[UInt32, String] = Map([])
  let with_access = storage_with_access(f.storage, f.body)
  for i in 0..<with_access.length() {
    let (name, elem, access) = with_access[i]
    let b = i.reinterpret_as_uint()
    let (binding_ty, kind) = if access == "read" {
      (@gpu.BufferBindingType::ReadOnlyStorage, "readonly_storage")
    } else {
      (@gpu.BufferBindingType::Storage, "storage")
    }
    entries.push({
      binding: b,
      visibility: @gpu.SHADER_STAGE_COMPUTE,
      layout: @gpu.BindingLayout::Buffer(binding_ty),
      has_dynamic_offset: false,
      min_binding_size: wgsl_storage_elem_min_size(elem),
    })
    names[name] = b
    kinds[b] = kind
  }
  if compute_uniform_param_count(f) > 0 {
    let b = f.storage.length().reinterpret_as_uint()
    entries.push({
      binding: b,
      visibility: @gpu.SHADER_STAGE_COMPUTE,
      layout: @gpu.BindingLayout::Buffer(@gpu.BufferBindingType::Uniform),
      has_dynamic_offset: false,
      min_binding_size: Some(compute_uniform_params_min_size(f)),
    })
    kinds[b] = "uniform"
    names[wgsl_emit_name(f.name) + "_u_params"] = b
  }
  let bgl = device.create_bind_group_layout(entries[:], label~)
  { layout: bgl, index: 0U, names, kinds, }
}

///|
/// Create a compute pipeline from `compute_fn`: the module is
/// `lower_module([compute_fn])` (storage declarations included),
/// the entry point is `compute_fn.name`, and the layout is
/// assembled from `bind_groups` in order. When `bind_groups` is
/// empty and the fn declares storage buffers (or a params
/// uniform), an explicit layout is derived via
/// `derive_compute_layout` instead of the backend auto layout,
/// so the caller can create matching bind groups deterministically
/// (auto layouts prune/reflect backend-side and cannot be matched
/// by name). Storage bindings emitted at `@group(0)` must be
/// covered by the caller-supplied layouts when an explicit layout
/// is used.
pub fn create_compute_pipeline2(
  device : @gpu.GpuDevice,
  compute_fn : GpuFn,
  bind_groups : Array[NamedLayout],
  label~ : String = "",
) -> @gpu.GpuComputePipeline raise @gpu.GpuError {
  let derive_explicit = bind_groups.is_empty() &&
    (
      compute_fn.storage.length() > 0 ||
      compute_fn.bindings.length() > 0 ||
      compute_fn.deps.length() > 0 ||
      compute_uniform_param_count(compute_fn) > 0
    )
  if bind_groups.length() > 0 {
    match check_storage_coverage([compute_fn], bind_groups) {
      Some(msg) => abort("TypeGpu pipeline create_compute_pipeline2: " + msg)
      None => ()
    }
  }
  let shader_module = device.create_shader_module(
    resolve_module([compute_fn]),
    label~,
  )
  defer shader_module.release()
  let derived_layouts : Array[NamedLayout] = if derive_explicit {
    derive_bind_group_layouts(device, [compute_fn], label~)
  } else {
    []
  }
  defer (for nl in derived_layouts {
    nl.layout.release()
  })
  let named_layouts : Array[NamedLayout] = if derive_explicit {
    derived_layouts
  } else {
    bind_groups
  }
  let layout : @gpu.GpuPipelineLayout? = pipeline_layout_of(
    device,
    named_layouts,
    label~,
  )
  defer (match layout {
    Some(l) => l.release()
    None => ()
  })
  device.create_compute_pipeline(
    layout?,
    shader_module,
    entry_point=wgsl_emit_name(compute_fn.name),
    label~,
  )
}
