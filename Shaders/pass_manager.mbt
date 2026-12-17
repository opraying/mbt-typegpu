///|
/// Render-pass execution manager: caches compiled render pipelines by WGSL
/// hash, manages the 4 shared samplers, allocates/resizes/reuses RTT
/// `TypedTexture`s, and executes leaves-to-root RTT passes followed by the final
/// canvas pass.

///|
/// The 4 shared samplers bound at `@group(2)` when sampled by a pass.
pub struct SharedSamplers {
  linear_clamp : @gpu.GpuSampler
  nearest_clamp : @gpu.GpuSampler
  linear_repeat : @gpu.GpuSampler
  nearest_repeat : @gpu.GpuSampler
}

///|
/// Allocate the 4 `SharedSamplers` on `root`.
pub fn SharedSamplers::new(
  root : @TypeGpu.Root,
) -> SharedSamplers raise @gpu.GpuError {
  let linear_clamp = root.sampler2(
    @TypeGpu.SamplerProps::new(
      address_mode_u=@gpu.AddressMode::ClampToEdge,
      address_mode_v=@gpu.AddressMode::ClampToEdge,
      mag_filter=@gpu.FilterMode::Linear,
      min_filter=@gpu.FilterMode::Linear,
      label="shaders_linear_clamp",
    ),
  )
  let nearest_clamp = root.sampler2(
    @TypeGpu.SamplerProps::new(
      address_mode_u=@gpu.AddressMode::ClampToEdge,
      address_mode_v=@gpu.AddressMode::ClampToEdge,
      mag_filter=@gpu.FilterMode::Nearest,
      min_filter=@gpu.FilterMode::Nearest,
      label="shaders_nearest_clamp",
    ),
  )
  let linear_repeat = root.sampler2(
    @TypeGpu.SamplerProps::new(
      address_mode_u=@gpu.AddressMode::Repeat,
      address_mode_v=@gpu.AddressMode::Repeat,
      mag_filter=@gpu.FilterMode::Linear,
      min_filter=@gpu.FilterMode::Linear,
      label="shaders_linear_repeat",
    ),
  )
  let nearest_repeat = root.sampler2(
    @TypeGpu.SamplerProps::new(
      address_mode_u=@gpu.AddressMode::Repeat,
      address_mode_v=@gpu.AddressMode::Repeat,
      mag_filter=@gpu.FilterMode::Nearest,
      min_filter=@gpu.FilterMode::Nearest,
      label="shaders_nearest_repeat",
    ),
  )
  { linear_clamp, nearest_clamp, linear_repeat, nearest_repeat, }
}

///|
/// Resolve the `@gpu.GpuSampler` for `kind`.
pub fn SharedSamplers::for_kind(
  self : SharedSamplers,
  kind : SharedSamplerKind,
) -> @gpu.GpuSampler {
  match kind {
    LinearClamp => self.linear_clamp
    NearestClamp => self.nearest_clamp
    LinearRepeat => self.linear_repeat
    NearestRepeat => self.nearest_repeat
  }
}

///|
priv struct CachedPipeline {
  handle : @TypeGpu.RenderPipelineHandle
  layouts : Array[@TypeGpu.NamedLayout]
}

///|
priv struct ExecutablePass {
  spec : PassSpec
  handle : @TypeGpu.RenderPipelineHandle
  bg0 : @gpu.GpuBindGroup?
  bg1 : @gpu.GpuBindGroup?
  bg2 : @gpu.GpuBindGroup?
}

///|
/// Manages compiled pipelines, shared samplers, RTT render targets, and
/// bind groups for executing a `CompositionIR`.
pub struct PassManager {
  root : @TypeGpu.Root
  canvas_format : @gpu.TextureFormat
  rtt_format : @gpu.TextureFormat
  samplers : SharedSamplers
  priv mut width : Int32
  priv mut height : Int32
  priv pm_root : @TypeGpu.Root
  priv mut rtt_root : @TypeGpu.Root
  priv mut bg_root : @TypeGpu.Root
  priv pipeline_cache : Map[String, CachedPipeline]
  priv owned_bgls : Array[@gpu.GpuBindGroupLayout]
  priv rtt_textures : Map[String, @TypeGpu.TypedTexture]
  priv rtt_views : Map[String, @gpu.GpuTextureView]
  priv passes : Array[ExecutablePass]
  priv mut current_ir : CompositionIR?
  priv mut current_store : UniformStore?
  priv mut media_views : Map[String, @gpu.GpuTextureView]
  priv mut disposed : Bool
}

///|
/// Create a `PassManager` bound to `root` at initial dimensions `(width, height)`.
pub fn PassManager::new(
  root : @TypeGpu.Root,
  width~ : Int32 = 1,
  height~ : Int32 = 1,
  canvas_format~ : @gpu.TextureFormat = @gpu.TextureFormat::RGBA8Unorm,
  rtt_format~ : @gpu.TextureFormat = @gpu.TextureFormat::RGBA8Unorm,
) -> PassManager raise @gpu.GpuError {
  let pm_root = root.fork()
  let rtt_root = root.fork()
  let bg_root = root.fork()
  let samplers = SharedSamplers::new(pm_root)
  {
    root,
    canvas_format,
    rtt_format,
    samplers,
    width: width.max(1),
    height: height.max(1),
    pm_root,
    rtt_root,
    bg_root,
    pipeline_cache: Map([]),
    owned_bgls: [],
    rtt_textures: Map([]),
    rtt_views: Map([]),
    passes: [],
    current_ir: None,
    current_store: None,
    media_views: Map([]),
    disposed: false,
  }
}

///|
fn PassManager::ensure_live(self : PassManager, what : String) -> Unit {
  if self.disposed {
    abort("Shaders PassManager: cannot " + what + " after dispose()")
  }
}

///|
fn PassManager::get_or_compile_pipeline(
  self : PassManager,
  pass : PassSpec,
  target_format : @gpu.TextureFormat,
) -> CachedPipeline raise @gpu.GpuError {
  let cache_key = pass.wgsl_hash + ":" + target_format.name()
  match self.pipeline_cache.get(cache_key) {
    Some(cached) => cached
    None => {
      let vs = full_screen_triangle_vs_fn()
      let layouts = @TypeGpu.derive_bind_group_layouts(
        self.root.device,
        [vs, pass.fragment_fn],
        label=pass.id,
      )
      for nl in layouts {
        self.owned_bgls.push(nl.layout)
      }
      let desc : @TypeGpu.PipelineDesc = {
        ..@TypeGpu.PipelineDesc::new(
          vs,
          fragment=pass.fragment_fn,
          bind_groups=layouts,
        ),
        format: target_format,
      }
      let handle = self.pm_root.render_handle(desc, label=pass.id)
      let cached : CachedPipeline = { handle, layouts, }
      self.pipeline_cache[cache_key] = cached
      cached
    }
  }
}

///|
fn PassManager::build_pass_bind_groups(
  self : PassManager,
  pass : PassSpec,
  layouts : Array[@TypeGpu.NamedLayout],
  store : UniformStore,
) -> (@gpu.GpuBindGroup?, @gpu.GpuBindGroup?, @gpu.GpuBindGroup?) raise @gpu.GpuError {
  let mut bg0 : @gpu.GpuBindGroup? = None
  let mut bg1 : @gpu.GpuBindGroup? = None
  let mut bg2 : @gpu.GpuBindGroup? = None
  for nl in layouts {
    if nl.index == 0U {
      if nl.binding_index("shader_uniforms") is Some(_) {
        bg0 = Some(
          self.bg_root.bind_group(
            nl,
            [("shader_uniforms", store.as_binding())],
            label=pass.id + "-u",
          ),
        )
      }
    } else if nl.index == 1U {
      let entries : Array[(String, @gpu.BindingResource)] = []
      for key in pass.reads {
        let view = match self.rtt_views.get(key) {
          Some(v) => v
          None =>
            match self.media_views.get(key) {
              Some(mv) => mv
              None =>
                abort(
                  "Shaders PassManager: pass '\{pass.id}' references missing texture '\{key}'",
                )
            }
        }
        entries.push((texture_binding_name(key), view.as_binding()))
      }
      bg1 = Some(self.bg_root.bind_group(nl, entries, label=pass.id + "-t"))
    } else if nl.index == 2U {
      let entries : Array[(String, @gpu.BindingResource)] = []
      for kind in pass.samplers {
        entries.push(
          (
            sampler_binding_name(kind),
            self.samplers.for_kind(kind).as_binding(),
          ),
        )
      }
      bg2 = Some(self.bg_root.bind_group(nl, entries, label=pass.id + "-s"))
    }
  }
  (bg0, bg1, bg2)
}

///|
fn PassManager::rtt_keys_match(
  self : PassManager,
  keys : Array[String],
) -> Bool {
  if self.rtt_textures.length() != keys.length() {
    return false
  }
  for key in keys {
    match self.rtt_textures.get(key) {
      Some(tex) =>
        if tex.width != self.width || tex.height != self.height {
          return false
        }
      None => return false
    }
  }
  true
}

///|
fn PassManager::allocate_rtts(
  self : PassManager,
  keys : Array[String],
) -> Unit raise @gpu.GpuError {
  self.rtt_root.dispose()
  self.rtt_root = self.root.fork()
  self.rtt_textures.clear()
  self.rtt_views.clear()
  let usages = @gpu.TEXTURE_USAGE_RENDER_ATTACHMENT |
    @gpu.TEXTURE_USAGE_TEXTURE_BINDING |
    @gpu.TEXTURE_USAGE_COPY_SRC
  for key in keys {
    let tex = self.rtt_root.typed_texture(
      self.width,
      self.height,
      self.rtt_format,
      usages~,
      label="rtt:" + key,
    )
    let view = tex.view(label="rtt-view:" + key)
    self.rtt_textures[key] = tex
    self.rtt_views[key] = view
  }
}

///|
fn PassManager::rebuild_passes(
  self : PassManager,
  ir : CompositionIR,
  store : UniformStore,
) -> Unit raise @gpu.GpuError {
  self.bg_root.dispose()
  self.bg_root = self.root.fork()
  self.passes.clear()
  for pass in ir.passes {
    let fmt = match pass.target {
      Rtt(_) => self.rtt_format
      Canvas => self.canvas_format
    }
    let cached = self.get_or_compile_pipeline(pass, fmt)
    let (bg0, bg1, bg2) = self.build_pass_bind_groups(
      pass,
      cached.layouts,
      store,
    )
    self.passes.push({ spec: pass, handle: cached.handle, bg0, bg1, bg2, })
  }
}

///|
/// Configure `self` to execute `ir` bound to `store`, allocating or reusing RTT
/// textures and compiling/caching render pipelines by `wgsl_hash`.
pub fn PassManager::set_composition(
  self : PassManager,
  ir : CompositionIR,
  store : UniformStore,
  media_views~ : Map[String, @gpu.GpuTextureView] = Map([]),
) -> Unit raise @gpu.GpuError {
  self.ensure_live("set_composition")
  self.current_ir = Some(ir)
  self.current_store = Some(store)
  self.media_views = media_views
  if !self.rtt_keys_match(ir.rtt_keys) {
    self.allocate_rtts(ir.rtt_keys)
  }
  self.rebuild_passes(ir, store)
}

///|
/// Resize all RTT render targets to `(width, height)`, rebuilding texture bind
/// groups. Returns `true` if RTT textures were recreated.
pub fn PassManager::resize(
  self : PassManager,
  width : Int32,
  height : Int32,
) -> Bool raise @gpu.GpuError {
  self.ensure_live("resize")
  let w = width.max(1)
  let h = height.max(1)
  if w == self.width && h == self.height {
    return false
  }
  self.width = w
  self.height = h
  match (self.current_ir, self.current_store) {
    (Some(ir), Some(store)) => {
      if ir.rtt_keys.is_empty() {
        return false
      }
      self.allocate_rtts(ir.rtt_keys)
      self.rebuild_passes(ir, store)
      true
    }
    _ => false
  }
}

///|
fn exec_pass_into(
  enc : @gpu.GpuCommandEncoder,
  pass : ExecutablePass,
  target_view : @gpu.GpuTextureView,
  clear_color : @gpu.Color?,
) -> Unit raise @gpu.GpuError {
  let mut h = pass.handle
  match pass.bg0 {
    Some(bg) => h = h.with_bind_group(0U, bg)
    None => ()
  }
  match pass.bg1 {
    Some(bg) => h = h.with_bind_group(1U, bg)
    None => ()
  }
  match pass.bg2 {
    Some(bg) => h = h.with_bind_group(2U, bg)
    None => ()
  }
  h.draw_into(
    enc,
    target_view,
    clear_color~,
    vertex_count=3U,
    label=pass.spec.id,
  )
}

///|
/// Re-execute only the RTT passes of the current composition, batched into a
/// single command encoder and one queue submission.
pub fn PassManager::repaint_rtt(self : PassManager) -> Unit raise @gpu.GpuError {
  self.ensure_live("repaint_rtt")
  let clear : @gpu.Color? = Some({ r: 0.0, g: 0.0, b: 0.0, a: 0.0, })
  let dev = self.root.device
  let enc = dev.create_command_encoder(label="pass-manager-rtt")
  let mut encoded = false
  for pass in self.passes {
    match pass.spec.target {
      Rtt(key) =>
        match self.rtt_views.get(key) {
          Some(view) => {
            exec_pass_into(enc, pass, view, clear)
            encoded = true
          }
          None => ()
        }
      Canvas => ()
    }
  }
  if encoded {
    let cmd = enc.finish()
    ignore(dev.submit([cmd]))
  }
}

///|
/// Execute all RTT passes and then draw the final `Canvas` pass to
/// `target_view`, batched into a single command encoder and one queue
/// submission per frame.
pub fn PassManager::render(
  self : PassManager,
  target_view : @gpu.GpuTextureView,
  clear_color~ : @gpu.Color? = Some({ r: 0.0, g: 0.0, b: 0.0, a: 0.0, }),
) -> Unit raise @gpu.GpuError {
  self.ensure_live("render")
  let rtt_clear : @gpu.Color? = Some({ r: 0.0, g: 0.0, b: 0.0, a: 0.0, })
  let dev = self.root.device
  let enc = dev.create_command_encoder(label="pass-manager-frame")
  let mut encoded = false
  for pass in self.passes {
    match pass.spec.target {
      Rtt(key) =>
        match self.rtt_views.get(key) {
          Some(view) => {
            exec_pass_into(enc, pass, view, rtt_clear)
            encoded = true
          }
          None => ()
        }
      Canvas => {
        exec_pass_into(enc, pass, target_view, clear_color)
        encoded = true
      }
    }
  }
  if encoded {
    let cmd = enc.finish()
    ignore(dev.submit([cmd]))
  }
}

///|
/// Number of currently allocated live RTT textures.
pub fn PassManager::texture_count(self : PassManager) -> Int32 {
  self.rtt_textures.length()
}

///|
/// Number of passes (RTT + final canvas) in the active composition.
pub fn PassManager::pass_count(self : PassManager) -> Int32 {
  self.passes.length()
}

///|
/// Number of cached compiled pipelines in `self`.
pub fn PassManager::pipeline_count(self : PassManager) -> Int32 {
  self.pipeline_cache.length()
}

///|
/// Look up a live RTT `TypedTexture` by key.
pub fn PassManager::rtt_texture(
  self : PassManager,
  key : String,
) -> @TypeGpu.TypedTexture? {
  self.rtt_textures.get(key)
}

///|
/// Look up a live RTT `@gpu.GpuTextureView` by key.
pub fn PassManager::rtt_view(
  self : PassManager,
  key : String,
) -> @gpu.GpuTextureView? {
  self.rtt_views.get(key)
}

///|
/// Release all pipelines, bind groups, layouts, samplers, and RTT textures.
/// Idempotent.
pub fn PassManager::dispose(self : PassManager) -> Unit {
  if self.disposed {
    return
  }
  self.disposed = true
  self.bg_root.dispose()
  self.rtt_root.dispose()
  self.pm_root.dispose()
  for bgl in self.owned_bgls {
    bgl.release()
  }
  self.owned_bgls.clear()
  self.rtt_textures.clear()
  self.rtt_views.clear()
  self.passes.clear()
  self.pipeline_cache.clear()
  self.media_views.clear()
  self.current_ir = None
  self.current_store = None
}
