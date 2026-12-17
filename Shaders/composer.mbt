///|
/// Declarative shader graph composer: lowers a tree of `ShaderNode`s into
/// leaves-to-root RTT passes plus a final canvas pass (`CompositionIR`),
/// wiring blend modes, masks, UV transforms, tone mapping, and sRGB output.

///|
/// The four shared texture samplers managed by `PassManager` at `@group(2)`.
#derive(Eq, Debug)
pub(all) enum SharedSamplerKind {
  LinearClamp
  NearestClamp
  LinearRepeat
  NearestRepeat
}

///|
/// Per-node fragment build context passed to `ShaderDef.build_fragment`.
pub(all) struct NodeFragmentCtx {
  node_id : String
  uv : ShaderExpr
  child : ShaderExpr?
  child_tex_key : String?
  aspect : ShaderExpr
}

///|
/// Declarative shader definition describing resource/composition flags,
/// uniform schema fields, and fragment expression builder.
pub(all) struct ShaderDef {
  name : String
  requires_rtt : Bool
  requires_child : Bool
  accepts_uv : Bool
  uniform_fields : Array[UniformFieldSpec]
  build_fragment : (NodeFragmentCtx) -> ShaderExpr
}

///|
/// Construct a `ShaderDef` with sensible defaults.
pub fn ShaderDef::new(
  name : String,
  requires_rtt~ : Bool = false,
  requires_child~ : Bool = false,
  accepts_uv~ : Bool = false,
  uniform_fields~ : ArrayView[UniformFieldSpec] = [],
  build_fragment~ : (NodeFragmentCtx) -> ShaderExpr,
) -> ShaderDef {
  {
    name,
    requires_rtt,
    requires_child,
    accepts_uv,
    uniform_fields: uniform_fields.to_owned(),
    build_fragment,
  }
}

///|
/// Instance node in a declarative shader composition tree.
pub(all) struct ShaderNode {
  id : String
  def : ShaderDef
  visible : Bool
  opacity : Double
  blend_mode : @kit.BlendMode
  mask_type : @kit.MaskType?
  transform : @kit.TransformConfig
  uniform_values : Map[String, @TypeGpu.Value]
  children : Array[ShaderNode]
}

///|
/// Construct a `ShaderNode` with default visibility, full opacity, normal
/// blending, no mask, identity transform, and optional uniform overrides/children.
pub fn ShaderNode::new(
  id : String,
  def : ShaderDef,
  visible~ : Bool = true,
  opacity~ : Double = 1.0,
  blend_mode~ : @kit.BlendMode = @kit.BlendMode::Normal,
  mask_type~ : @kit.MaskType? = None,
  transform~ : @kit.TransformConfig = @kit.default_transform(),
  uniform_values~ : Map[String, @TypeGpu.Value] = Map([]),
  children~ : ArrayView[ShaderNode] = [],
) -> ShaderNode {
  {
    id,
    def,
    visible,
    opacity,
    blend_mode,
    mask_type,
    transform,
    uniform_values,
    children: children.to_owned(),
  }
}

///|
/// Composition-level output options affecting the final canvas pass.
#derive(Eq, Debug)
pub(all) struct ComposeOptions {
  tone_mapping : @kit.ToneMappingMode
  output_srgb : Bool
  flip_y : Bool
  premultiply_alpha : Bool
}

///|
/// Default `ComposeOptions` (`Linear` tone mapping, `output_srgb = true`,
/// `flip_y = true` so `base_uv` uses top-left origin matching WebGPU RTT
/// coordinates, `premultiply_alpha = false`).
pub fn default_compose_options() -> ComposeOptions {
  {
    tone_mapping: @kit.ToneMappingMode::Linear,
    output_srgb: true,
    flip_y: true,
    premultiply_alpha: false,
  }
}

///|
/// Destination of a compiled render pass.
#derive(Eq, Debug)
pub(all) enum PassTarget {
  Rtt(String)
  Canvas
}

///|
/// Single lowered render pass inside a `CompositionIR`.
pub struct PassSpec {
  id : String
  target : PassTarget
  fragment_fn : @TypeGpu.GpuFn
  reads : Array[String]
  samplers : Array[SharedSamplerKind]
  wgsl_hash : String
}

///|
/// Complete compiled composition IR produced by `compose_graph`.
pub struct CompositionIR {
  passes : Array[PassSpec]
  rtt_keys : Array[String]
  structural_hash : String
  uniform_specs : Array[NodeUniformSpec]
  combined_uniform_ty : @TypeGpu.WgslType
}

///|
/// Fullscreen 3-vertex triangle vertex shader emitting clip-space positions and
/// `@location(0) uv : vec2f` (with optional Y-flip).
pub fn full_screen_triangle_vs_fn(flip_y~ : Bool = false) -> @TypeGpu.GpuFn {
  let px = @TypeGpu.Expr::Member(@TypeGpu.Expr::Var("p"), "x")
  let py = @TypeGpu.Expr::Member(@TypeGpu.Expr::Var("p"), "y")
  let u_expr = @TypeGpu.Expr::Bin(
    @TypeGpu.BinOp::Add,
    @TypeGpu.Expr::Bin(@TypeGpu.BinOp::Mul, px, @TypeGpu.Expr::Num("0.5")),
    @TypeGpu.Expr::Num("0.5"),
  )
  let raw_v = @TypeGpu.Expr::Bin(
    @TypeGpu.BinOp::Add,
    @TypeGpu.Expr::Bin(@TypeGpu.BinOp::Mul, py, @TypeGpu.Expr::Num("0.5")),
    @TypeGpu.Expr::Num("0.5"),
  )
  let v_expr = if flip_y {
    @TypeGpu.Expr::Bin(@TypeGpu.BinOp::Sub, @TypeGpu.Expr::Num("1.0"), raw_v)
  } else {
    raw_v
  }
  @TypeGpu.GpuFn::new(
    if flip_y {
      "full_screen_triangle_vs_flip"
    } else {
      "full_screen_triangle_vs"
    },
    params=[{ name: "vi", ty: @TypeGpu.WgslType::U32, }],
    param_attrs=[
      { location: None, builtin: Some("vertex_index"), interpolate: None, },
    ],
    ret_fields=[
      {
        name: "pos",
        ty: @TypeGpu.WgslType::Vec4f,
        attr: { location: None, builtin: Some("position"), interpolate: None, },
      },
      {
        name: "uv",
        ty: @TypeGpu.WgslType::Vec2f,
        attr: { location: Some(0), builtin: None, interpolate: None, },
      },
    ],
    entry=@TypeGpu.EntryKind::Vertex,
    as_entry=true,
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Let(
        "tri",
        false,
        @TypeGpu.Expr::ArrayLit([
          @TypeGpu.Expr::Call("vec2f", [
            @TypeGpu.Expr::Num("-1.0"),
            @TypeGpu.Expr::Num("-1.0"),
          ]),
          @TypeGpu.Expr::Call("vec2f", [
            @TypeGpu.Expr::Num("3.0"),
            @TypeGpu.Expr::Num("-1.0"),
          ]),
          @TypeGpu.Expr::Call("vec2f", [
            @TypeGpu.Expr::Num("-1.0"),
            @TypeGpu.Expr::Num("3.0"),
          ]),
        ]),
      ),
      @TypeGpu.Stmt::Let(
        "p",
        false,
        @TypeGpu.Expr::Index(
          @TypeGpu.Expr::Var("tri"),
          @TypeGpu.Expr::Bin(
            @TypeGpu.BinOp::Mod,
            @TypeGpu.Expr::Var("vi"),
            @TypeGpu.Expr::Num("3u"),
          ),
        ),
      ),
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::ObjectLit([
            (
              "pos",
              @TypeGpu.Expr::Call("vec4f", [
                @TypeGpu.Expr::Var("p"),
                @TypeGpu.Expr::Num("0.0"),
                @TypeGpu.Expr::Num("1.0"),
              ]),
            ),
            ("uv", @TypeGpu.Expr::Call("vec2f", [u_expr, v_expr])),
          ]),
        ),
      ),
    ]),
  )
}

///|
/// FNV-1a 32-bit digest with length suffix (`<hex>:<len>`).
fn fnv1a_hash(text : String) -> String {
  let mut h : UInt32 = 0x811C9DC5U
  for ch in text {
    h = h ^ ch.to_int().reinterpret_as_uint()
    h = h * 0x01000193U
  }
  let hex_digits = "0123456789abcdef"
  let buf = StringBuilder()
  let mut shift = 28
  while shift >= 0 {
    let nib = ((h >> shift) & 0xFU).reinterpret_as_int()
    buf.write_char(hex_digits.code_unit_at(nib).to_int().unsafe_to_char())
    shift -= 4
  }
  "\{buf.to_string()}:\{text.length()}"
}

///|
fn blend_mode_tag(mode : @kit.BlendMode) -> String {
  match mode {
    Normal => "Normal"
    NormalOklch => "NormalOklch"
    NormalOklab => "NormalOklab"
    Multiply => "Multiply"
    Screen => "Screen"
    LinearDodge => "LinearDodge"
    Overlay => "Overlay"
    Difference => "Difference"
    ColorDodge => "ColorDodge"
    Exclusion => "Exclusion"
    Color => "Color"
    Luminosity => "Luminosity"
    Darken => "Darken"
    Lighten => "Lighten"
    ColorBurn => "ColorBurn"
    LinearBurn => "LinearBurn"
    SoftLight => "SoftLight"
    HardLight => "HardLight"
    Hue => "Hue"
    Saturation => "Saturation"
  }
}

///|
fn mask_type_tag(mt : @kit.MaskType?) -> String {
  match mt {
    None => "none"
    Some(Alpha) => "Alpha"
    Some(AlphaInverted) => "AlphaInverted"
    Some(Luminance) => "Luminance"
    Some(LuminanceInverted) => "LuminanceInverted"
  }
}

///|
fn tonemap_tag(mode : @kit.ToneMappingMode) -> String {
  match mode {
    Linear => "Linear"
    Reinhard => "Reinhard"
    Cineon => "Cineon"
    Aces => "Aces"
    Agx => "Agx"
    Neutral => "Neutral"
    Hable => "Hable"
    Unreal => "Unreal"
  }
}

///|
fn collect_nodes_and_validate(
  nodes : ArrayView[ShaderNode],
  parent_id : String,
  seen_ids : Map[String, Bool],
  seen_keys : Map[String, String],
  uniform_specs : Array[NodeUniformSpec],
  hash_parts : Array[String],
) -> Unit {
  for node in nodes {
    if node.id.is_empty() {
      abort("Shaders compose_graph: node id must not be empty")
    }
    if seen_ids.contains(node.id) {
      abort("Shaders compose_graph: duplicate node id '\{node.id}'")
    }
    seen_ids[node.id] = true
    let skey = node_struct_key(node.id)
    match seen_keys.get(skey) {
      Some(prev_id) =>
        abort(
          "Shaders compose_graph: node id '\{node.id}' collides with '\{prev_id}' under sanitized key '\{skey}'",
        )
      None => seen_keys[skey] = node.id
    }
    let fields : Array[UniformFieldSpec] = Array(
      capacity=node.def.uniform_fields.length(),
    )
    for f in node.def.uniform_fields {
      let init_val = match node.uniform_values.get(f.name) {
        Some(v) => v
        None => f.default_value
      }
      fields.push({ name: f.name, ty: f.ty, default_value: init_val, })
    }
    uniform_specs.push({ node_id: node.id, struct_key: skey, fields, })
    let xform_active = @kit.needs_transformation(node.transform)
    let xform_tag = if xform_active {
      let t = node.transform
      "1:\{t.offset_x},\{t.offset_y},\{t.rotation},\{t.scale},\{t.anchor_x},\{t.anchor_y},\{edge_mode_tag(t.edges)}"
    } else {
      "0"
    }
    hash_parts.push(
      "id=\{node.id}|p=\{parent_id}|def=\{node.def.name}|vis=\{node.visible}|op=\{node.opacity}|bm=\{blend_mode_tag(node.blend_mode)}|mask=\{mask_type_tag(node.mask_type)}|rtt=\{node.def.requires_rtt}|child=\{node.def.requires_child}|xf=\{xform_tag}",
    )
    collect_nodes_and_validate(
      node.children[:],
      node.id,
      seen_ids,
      seen_keys,
      uniform_specs,
      hash_parts,
    )
  }
}

///|
fn build_pass_spec(
  pass_id : String,
  target : PassTarget,
  root_expr : ShaderExpr,
  combined_uniform_ty : @TypeGpu.WgslType,
  vs_fn : @TypeGpu.GpuFn,
) -> PassSpec {
  let (preamble, ret_expr, deps, reads, samplers) = emit_shader_expr(root_expr)
  let bindings : Array[@TypeGpu.ShaderBinding] = [
    {
      group: 0U,
      binding: 0U,
      name: "shader_uniforms",
      kind: @TypeGpu.BindingKind::Uniform(combined_uniform_ty),
    },
  ]
  for i in 0..<reads.length() {
    bindings.push({
      group: 1U,
      binding: i.reinterpret_as_uint(),
      name: texture_binding_name(reads[i]),
      kind: @TypeGpu.BindingKind::Texture(@TypeGpu.WgslType::Texture2d),
    })
  }
  for i in 0..<samplers.length() {
    bindings.push({
      group: 2U,
      binding: i.reinterpret_as_uint(),
      name: sampler_binding_name(samplers[i]),
      kind: @TypeGpu.BindingKind::Sampler,
    })
  }
  let stmts = preamble.copy()
  stmts.push(@TypeGpu.Stmt::Return(Some(ret_expr)))
  let fn_name = "frag_" + sanitize_id(pass_id)
  let fragment_fn = @TypeGpu.GpuFn::new(
    fn_name,
    params=[{ name: "uv", ty: @TypeGpu.WgslType::Vec2f, }],
    param_attrs=[{ location: Some(0), builtin: None, interpolate: None, }],
    ret=Some(@TypeGpu.WgslType::Vec4f),
    entry=@TypeGpu.EntryKind::Fragment,
    as_entry=true,
    bindings=bindings[:],
    deps=deps[:],
    body=@TypeGpu.Stmt::Block(stmts),
  )
  let wgsl = @TypeGpu.resolve_module([vs_fn, fragment_fn])
  let target_tag = match target {
    Rtt(_) => "rtt"
    Canvas => "canvas"
  }
  let wgsl_hash = fnv1a_hash("\{target_tag}|\{wgsl}")
  { id: pass_id, target, fragment_fn, reads, samplers, wgsl_hash, }
}

///|
priv struct ComposeWalkState {
  base_uv : ShaderExpr
  aspect_expr : ShaderExpr
  rtt_boundaries : Array[(String, ShaderExpr)]
  rtt_keys : Array[String]
  mut rtt_counter : Int32
}

///|
fn ComposeWalkState::emit_rtt(
  self : ComposeWalkState,
  expr : ShaderExpr,
) -> String {
  let key = "rtt_\{self.rtt_counter}"
  self.rtt_counter += 1
  self.rtt_boundaries.push((key, expr))
  self.rtt_keys.push(key)
  key
}

///|
fn edge_mode_tag(mode : @kit.EdgeMode) -> String {
  match mode {
    Transparent => "transparent"
    Mirror => "mirror"
    Wrap => "wrap"
    Stretch => "stretch"
  }
}

///|
fn ComposeWalkState::apply_node_transform(
  self : ComposeWalkState,
  expr : ShaderExpr,
  node : ShaderNode,
) -> ShaderExpr {
  if !@kit.needs_transformation(node.transform) {
    return expr
  }
  let key = self.emit_rtt(expr)
  let t = node.transform
  let transformed_uv = as_local(
    "xf_uv",
    call_fn(@kit.apply_uv_transform_fn(), [
      self.base_uv,
      lit_f(t.offset_x),
      lit_f(t.offset_y),
      lit_f(t.rotation),
      lit_f(t.scale),
      lit_f(t.anchor_x),
      lit_f(t.anchor_y),
      self.aspect_expr,
    ]),
  )
  match t.edges {
    Stretch => tex_sample(key, LinearClamp, transformed_uv)
    Wrap => tex_sample(key, LinearRepeat, transformed_uv)
    Mirror => {
      let ones = vec2(lit_f(1.0), lit_f(1.0))
      let period = mul(
        call("fract", [mul(transformed_uv, lit_f(0.5))]),
        lit_f(2.0),
      )
      let mirrored = sub(ones, call("abs", [sub(period, ones)]))
      tex_sample(key, LinearClamp, mirrored)
    }
    Transparent => {
      let u = member_access(transformed_uv, "x")
      let v = member_access(transformed_uv, "y")
      let in_x = mul(
        call("step", [lit_f(0.0), u]),
        call("step", [u, lit_f(1.0)]),
      )
      let in_y = mul(
        call("step", [lit_f(0.0), v]),
        call("step", [v, lit_f(1.0)]),
      )
      let mask = as_local("xf_mask", mul(in_x, in_y))
      let s = as_local(
        "xf_sample",
        tex_sample(key, LinearClamp, transformed_uv),
      )
      vec4_rgb_a(
        mul(member_access(s, "rgb"), mask),
        mul(member_access(s, "a"), mask),
      )
    }
  }
}

///|
fn compose_siblings(
  state : ComposeWalkState,
  nodes : ArrayView[ShaderNode],
) -> ShaderExpr? {
  let mut accumulated : ShaderExpr? = None
  for node in nodes {
    if !node.visible {
      continue
    }
    let node_expr = if node.def.requires_child && node.children.is_empty() {
      // Leaf filter operating over preceding sibling output.
      let (child_expr, child_key) = match accumulated {
        Some(acc) =>
          if node.def.requires_rtt {
            let k = state.emit_rtt(acc)
            (Some(tex_sample(k, LinearClamp, state.base_uv)), Some(k))
          } else {
            (Some(acc), None)
          }
        None => (None, None)
      }
      let raw = (node.def.build_fragment)({
        node_id: node.id,
        uv: state.base_uv,
        child: child_expr,
        child_tex_key: child_key,
        aspect: state.aspect_expr,
      })
      let maybe_rtt = match node.mask_type {
        Some(_) => {
          let k = state.emit_rtt(raw)
          tex_sample(k, LinearClamp, state.base_uv)
        }
        None => raw
      }
      let transformed = state.apply_node_transform(maybe_rtt, node)
      let blended = match accumulated {
        Some(prev) =>
          if node.blend_mode == @kit.BlendMode::Normal && node.opacity == 1.0 {
            transformed
          } else {
            call_fn(@kit.blend_fn_for(node.blend_mode), [
              prev,
              transformed,
              lit_f(node.opacity),
            ])
          }
        None =>
          if node.blend_mode == @kit.BlendMode::Normal && node.opacity == 1.0 {
            transformed
          } else {
            let base = vec4(lit_f(1.0), lit_f(1.0), lit_f(1.0), lit_f(0.0))
            call_fn(@kit.blend_fn_for(node.blend_mode), [
              base,
              transformed,
              lit_f(node.opacity),
            ])
          }
      }
      accumulated = Some(blended)
      continue
    } else {
      compose_node(state, node)
    }
    accumulated = match accumulated {
      None =>
        if node.blend_mode == @kit.BlendMode::Normal && node.opacity == 1.0 {
          Some(node_expr)
        } else {
          let base = vec4(lit_f(1.0), lit_f(1.0), lit_f(1.0), lit_f(0.0))
          Some(
            call_fn(@kit.blend_fn_for(node.blend_mode), [
              base,
              node_expr,
              lit_f(node.opacity),
            ]),
          )
        }
      Some(prev) =>
        Some(
          call_fn(@kit.blend_fn_for(node.blend_mode), [
            prev,
            node_expr,
            lit_f(node.opacity),
          ]),
        )
    }
  }
  accumulated
}

///|
fn compose_node(state : ComposeWalkState, node : ShaderNode) -> ShaderExpr {
  let visible_children : Array[ShaderNode] = []
  for c in node.children {
    if c.visible {
      visible_children.push(c)
    }
  }
  match node.mask_type {
    Some(mt) =>
      if visible_children.is_empty() {
        let raw = (node.def.build_fragment)({
          node_id: node.id,
          uv: state.base_uv,
          child: None,
          child_tex_key: None,
          aspect: state.aspect_expr,
        })
        let k = state.emit_rtt(raw)
        state.apply_node_transform(
          tex_sample(k, LinearClamp, state.base_uv),
          node,
        )
      } else if !node.def.requires_child {
        // Node renders target; children composite into an RTT mask.
        let mask_composed = compose_siblings(state, visible_children[:]).unwrap_or(
          vec4(lit_f(0.0), lit_f(0.0), lit_f(0.0), lit_f(0.0)),
        )
        let mask_key = state.emit_rtt(mask_composed)
        let mask_sample = tex_sample(mask_key, LinearClamp, state.base_uv)
        let target_raw = (node.def.build_fragment)({
          node_id: node.id,
          uv: state.base_uv,
          child: None,
          child_tex_key: None,
          aspect: state.aspect_expr,
        })
        let target_expr = if node.def.requires_rtt {
          let tk = state.emit_rtt(target_raw)
          tex_sample(tk, LinearClamp, state.base_uv)
        } else {
          target_raw
        }
        let masked = call_fn(@kit.mask_fn_for(mt), [target_expr, mask_sample])
        state.apply_node_transform(masked, node)
      } else if visible_children.length() >= 2 {
        let split = visible_children.length() - 1
        let target_children : Array[ShaderNode] = []
        for i in 0..<split {
          target_children.push(visible_children[i])
        }
        let target_composed = compose_siblings(state, target_children[:]).unwrap_or(
          vec4(lit_f(0.0), lit_f(0.0), lit_f(0.0), lit_f(0.0)),
        )
        let (child_expr, child_key) = if node.def.requires_rtt {
          let k = state.emit_rtt(target_composed)
          (Some(tex_sample(k, LinearClamp, state.base_uv)), Some(k))
        } else {
          (Some(target_composed), None)
        }
        let target_raw = (node.def.build_fragment)({
          node_id: node.id,
          uv: state.base_uv,
          child: child_expr,
          child_tex_key: child_key,
          aspect: state.aspect_expr,
        })
        let mask_expr = compose_node(state, visible_children[split])
        let mask_key = state.emit_rtt(mask_expr)
        let mask_sample = tex_sample(mask_key, LinearClamp, state.base_uv)
        let masked = call_fn(@kit.mask_fn_for(mt), [target_raw, mask_sample])
        state.apply_node_transform(masked, node)
      } else {
        let mask_expr = compose_node(state, visible_children[0])
        let mask_key = state.emit_rtt(mask_expr)
        let mask_sample = tex_sample(mask_key, LinearClamp, state.base_uv)
        let target_raw = (node.def.build_fragment)({
          node_id: node.id,
          uv: state.base_uv,
          child: Some(mask_sample),
          child_tex_key: Some(mask_key),
          aspect: state.aspect_expr,
        })
        let masked = call_fn(@kit.mask_fn_for(mt), [target_raw, mask_sample])
        state.apply_node_transform(masked, node)
      }
    None =>
      if visible_children.is_empty() {
        let raw = (node.def.build_fragment)({
          node_id: node.id,
          uv: state.base_uv,
          child: None,
          child_tex_key: None,
          aspect: state.aspect_expr,
        })
        let maybe_rtt = if node.def.requires_rtt {
          let k = state.emit_rtt(raw)
          tex_sample(k, LinearClamp, state.base_uv)
        } else {
          raw
        }
        state.apply_node_transform(maybe_rtt, node)
      } else {
        let composed_children = compose_siblings(state, visible_children[:]).unwrap_or(
          vec4(lit_f(0.0), lit_f(0.0), lit_f(0.0), lit_f(0.0)),
        )
        let (child_expr, child_key) = if node.def.requires_rtt {
          let k = state.emit_rtt(composed_children)
          (Some(tex_sample(k, LinearClamp, state.base_uv)), Some(k))
        } else {
          (Some(composed_children), None)
        }
        let raw = (node.def.build_fragment)({
          node_id: node.id,
          uv: state.base_uv,
          child: child_expr,
          child_tex_key: child_key,
          aspect: state.aspect_expr,
        })
        state.apply_node_transform(raw, node)
      }
  }
}

///|
/// Compose a forest of `ShaderNode` trees into a `CompositionIR`:
/// validates unique non-empty node IDs, collects per-node uniform schemas,
/// emits leaves-to-root RTT passes for `requires_rtt` / transforms / masked
/// composites, and appends one final `PassTarget::Canvas` pass with tone
/// mapping and optional linear-to-sRGB conversion.
pub fn compose_graph(
  roots : ArrayView[ShaderNode],
  options~ : ComposeOptions = default_compose_options(),
) -> CompositionIR {
  let seen_ids : Map[String, Bool] = Map([])
  let seen_keys : Map[String, String] = Map([])
  let uniform_specs : Array[NodeUniformSpec] = []
  let hash_parts : Array[String] = [
    "tone=\{tonemap_tag(options.tone_mapping)}",
    "srgb=\{options.output_srgb}",
    "flip_y=\{options.flip_y}",
    "premul=\{options.premultiply_alpha}",
  ]
  collect_nodes_and_validate(
    roots, "", seen_ids, seen_keys, uniform_specs, hash_parts,
  )
  let combined_uniform_ty = combined_uniform_wgsl_ty(uniform_specs[:])
  let structural_hash = fnv1a_hash(hash_parts.join("|"))

  let base_uv = if options.flip_y {
    vec2(
      member_access(var_("uv"), "x"),
      sub(lit_f(1.0), member_access(var_("uv"), "y")),
    )
  } else {
    var_("uv")
  }
  let state : ComposeWalkState = {
    base_uv,
    aspect_expr: sys("aspect"),
    rtt_boundaries: [],
    rtt_keys: [],
    rtt_counter: 0,
  }

  let root_expr = compose_siblings(state, roots).unwrap_or(
    vec4(lit_f(0.0), lit_f(0.0), lit_f(0.0), lit_f(0.0)),
  )

  let vs_fn = full_screen_triangle_vs_fn()
  let passes : Array[PassSpec] = []
  for pair in state.rtt_boundaries {
    let (key, expr) = pair
    passes.push(
      build_pass_spec(
        "pass_" + key,
        PassTarget::Rtt(key),
        expr,
        combined_uniform_ty,
        vs_fn,
      ),
    )
  }

  let composed_local = as_local("composed", root_expr)
  let tonemapped = call_fn(@kit.tonemap_fn_for(options.tone_mapping), [
    member_access(composed_local, "rgb"),
  ])
  let final_rgb = if options.output_srgb {
    call_fn(@Color.linear_to_srgb_fn(), [tonemapped])
  } else {
    tonemapped
  }
  let final_alpha = member_access(composed_local, "a")
  let output_rgb = if options.premultiply_alpha {
    mul(final_rgb, final_alpha)
  } else {
    final_rgb
  }
  let final_expr = vec4_rgb_a(output_rgb, final_alpha)
  passes.push(
    build_pass_spec(
      "pass_canvas",
      PassTarget::Canvas,
      final_expr,
      combined_uniform_ty,
      vs_fn,
    ),
  )

  {
    passes,
    rtt_keys: state.rtt_keys,
    structural_hash,
    uniform_specs,
    combined_uniform_ty,
  }
}
