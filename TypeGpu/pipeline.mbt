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
///   auto layout (`layout=None`). Bindings referenced by the shader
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
pub fn check_vertex_attribs(
  vertex_fn : GpuFn,
  layouts : Array[VertexLayoutInfo],
) -> String? {
  let attrib_locations : Array[UInt32] = []
  for info in layouts {
    for attrib in info.attribs {
      if attrib_locations.contains(attrib.shader_location) {
        return Some(
          "duplicate vertex attribute shader_location " +
          "\{attrib.shader_location} across vertex layouts",
        )
      }
      attrib_locations.push(attrib.shader_location)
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
        abort(
          "TypeGpu pipeline resolve_color_targets: no fragment " +
          "stage and no explicit targets (descriptor.format " +
          "alone cannot describe a fragment-less pipeline)",
        )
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
    let layouts : Array[@gpu.GpuBindGroupLayout] = named_layouts.map(fn(named) {
      named.layout
    })
    Some(declare_pipeline_layout(device, layouts, label~))
  }
}

///|
/// Parse the integer inside a `location(N)` ret-attr string.
/// Returns `None` for any other shape.
fn parse_location_number(attr : String) -> Int? {
  if !attr.has_prefix("location(") {
    return None
  }
  let mut in_parens = false
  let mut neg = false
  let mut val = 0
  let mut seen_digit = false
  for c in attr {
    if c == '(' {
      in_parens = true
    } else if c == ')' {
      break
    } else if in_parens {
      if c == '-' && !seen_digit {
        neg = true
      } else if c.to_int() >= 48 && c.to_int() <= 57 {
        val = val * 10 + (c.to_int() - 48)
        seen_digit = true
      } else if c != ' ' {
        return None
      }
    }
  }
  if !in_parens || !seen_digit {
    None
  } else if neg {
    Some(-val)
  } else {
    Some(val)
  }
}

///|
/// Varying matching between a vertex stage and a fragment stage:
/// every fragment parameter carrying `@location(N)` must be
/// produced by the vertex stage's single return value when it is
/// decorated `ret_attr = "location(N)"` with a compatible type.
/// Builtin-attributed params (position, front_facing, ...) need no
/// matching. Returns `None` when compatible, `Some(msg)`
/// otherwise. A fragment with no location inputs always matches.
pub fn check_varyings(
  vertex : GpuFn,
  fragment : GpuFn?,
) -> String? {
  match fragment {
    None => None
    Some(frag) => {
      let mut produced_loc : Int? = None
      match vertex.ret_attr {
        Some(a) =>
          if a.has_prefix("location(") {
            produced_loc = parse_location_number(a)
          }
        None => ()
      }
      for i in 0..<frag.params.length() {
        let attr = param_attr_for(frag.param_attrs, i)
        match attr {
          Some(a) =>
            match a.location {
              Some(loc) =>
                match produced_loc {
                  Some(ploc) =>
                    if ploc == loc {
                      match vertex.ret {
                        Some(vty) =>
                          if vty != frag.params[i].ty {
                            return Some(
                              "varying type mismatch at @location(\{loc})",
                            )
                          }
                        None =>
                          return Some(
                            "vertex output @location(\{loc}) has no return type",
                          )
                      }
                    } else {
                      return Some(
                        "fragment input @location(\{loc}) has no matching vertex output",
                      )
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
/// Storage-binding coverage: every entry in `f.storage` (binding
/// index = declaration order at `@group(0)`) must be named by some
/// layout whose group index is 0, at exactly that binding number.
/// Returns `None` when covered, `Some(msg)` otherwise. Callers
/// using the auto pipeline layout (no explicit layouts) skip this
/// check — reflection covers them instead.
pub fn check_storage_coverage(
  f : GpuFn,
  layouts : Array[NamedLayout],
) -> String? {
  for i in 0..<f.storage.length() {
    let (name, _) = f.storage[i]
    let mut covered = false
    for layout in layouts {
      if layout.index == 0U {
        match layout.binding_index(name) {
          Some(b) =>
            if b == i.reinterpret_as_uint() {
              covered = true
            }
          None => ()
        }
      }
    }
    if !covered {
      return Some(
        "storage buffer '\{name}' (binding \{i}) not covered by any NamedLayout at group 0",
      )
    }
  }
  None
}

///|
/// Create a render pipeline from `desc`: lowers
/// `[vertex, fragment?]` into one shader module, assembles the
/// pipeline layout from `desc.bind_groups` (auto when empty),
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
  let fns : Array[GpuFn] = match desc.fragment {
    Some(fragment) => [desc.vertex, fragment]
    None => [desc.vertex]
  }
  if desc.bind_groups.length() > 0 {
    for f in fns {
      match check_storage_coverage(f, desc.bind_groups) {
        Some(msg) =>
          abort("TypeGpu pipeline create_render_pipeline2: " + msg)
        None => ()
      }
    }
  }
  let shader_module = device.create_shader_module(lower_module(fns), label~)
  let layout : @gpu.GpuPipelineLayout? = pipeline_layout_of(
    device,
    desc.bind_groups,
    label~,
  )
  let fragment_module : @gpu.GpuShaderModule? = match desc.fragment {
    Some(_) => Some(shader_module)
    None => None
  }
  let fragment_entry_point = match desc.fragment {
    Some(fragment) => fragment.name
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
    vertex_entry_point=desc.vertex.name,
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
/// Create a compute pipeline from `compute_fn`: the module is
/// `lower_module([compute_fn])` (storage declarations included),
/// the entry point is `compute_fn.name`, and the layout is
/// assembled from `bind_groups` in order (auto when empty).
/// Storage bindings emitted at `@group(0)` must be covered by
/// the caller-supplied layouts when an explicit layout is used.
pub fn create_compute_pipeline2(
  device : @gpu.GpuDevice,
  compute_fn : GpuFn,
  bind_groups : Array[NamedLayout],
  label~ : String = "",
) -> @gpu.GpuComputePipeline raise @gpu.GpuError {
  if bind_groups.length() > 0 {
    match check_storage_coverage(compute_fn, bind_groups) {
      Some(msg) =>
        abort("TypeGpu pipeline create_compute_pipeline2: " + msg)
      None => ()
    }
  }
  let shader_module = device.create_shader_module(
    lower_module([compute_fn]),
    label~,
  )
  let layout : @gpu.GpuPipelineLayout? = pipeline_layout_of(
    device,
    bind_groups,
    label~,
  )
  device.create_compute_pipeline(
    layout?,
    shader_module,
    entry_point=compute_fn.name,
    label~,
  )
}
