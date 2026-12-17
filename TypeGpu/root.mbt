///|
/// Runtime root: a device-bound resource registry with
/// fork/dispose semantics — the MoonBit equivalent of TS
/// TypeGPU's `init`/`initFromDevice` root and its resource
/// groups. Resources created through a `Root` are recorded in
/// creation order and destroyed/released in reverse order by
/// `dispose()`. `fork()` creates an independent child registry
/// over the same device (disposing the child never affects the
/// parent). This is the idiomatic MoonBit shape rather than a
/// transliteration of the JS root object: there is no global
/// singleton device and no lazy `ready` promise — the root wraps
/// an explicit `@gpu.GpuDevice`.
///
/// Also home to the small `Slot`/`Lazy` cells (TS `tgpu.slot` /
/// `tgpu.lazy` equivalents): mutable references resolved by the
/// host at bind time.

///|
pub(all) enum RootObject {
  Buffer(@gpu.GpuBuffer)
  Texture(@gpu.GpuTexture)
  TextureView(@gpu.GpuTextureView)
  Sampler(@gpu.GpuSampler)
  ShaderModule(@gpu.GpuShaderModule)
  BindGroupLayout(@gpu.GpuBindGroupLayout)
  BindGroup(@gpu.GpuBindGroup)
  RenderPipeline(@gpu.GpuRenderPipeline)
  ComputePipeline(@gpu.GpuComputePipeline)
  QuerySet(@gpu.GpuQuerySet)
}

///|
pub struct Root {
  device : @gpu.GpuDevice
  priv objects : Array[RootObject]
  priv mut disposed : Bool
}

///|
pub fn Root::new(device : @gpu.GpuDevice) -> Root {
  { device, objects: [], disposed: false, }
}

///|
/// Independent child registry over the same device.
pub fn Root::fork(self : Root) -> Root {
  { device: self.device, objects: [], disposed: false, }
}

///|
pub fn Root::is_disposed(self : Root) -> Bool {
  self.disposed
}

///|
fn Root::ensure_live(self : Root, what : String) -> Unit {
  if self.disposed {
    abort("TypeGpu root: cannot create " + what + " on a disposed root")
  }
}

///|
fn Root::register(self : Root, obj : RootObject) -> Unit {
  self.objects.push(obj)
}

///|
/// Destroy/release every registered object in reverse creation
/// order. Idempotent: disposing twice is a no-op.
pub fn Root::dispose(self : Root) -> Unit {
  if self.disposed {
    return
  }
  self.disposed = true
  let mut i = self.objects.length() - 1
  while i >= 0 {
    match self.objects[i] {
      Buffer(buf) => buf.destroy()
      Texture(tex) => tex.destroy()
      TextureView(view) => view.release()
      Sampler(sampler) => sampler.release()
      ShaderModule(shader) => shader.release()
      BindGroupLayout(layout) => layout.release()
      BindGroup(group) => group.release()
      RenderPipeline(pipeline) => pipeline.release()
      ComputePipeline(pipeline) => pipeline.release()
      QuerySet(qs) => qs.destroy()
    }
    i -= 1
  }
  self.objects.clear()
}

///|
pub fn Root::storage_buffer(
  self : Root,
  layout : Layout,
  value : Value,
  label~ : String = "",
) -> @gpu.GpuBuffer raise @gpu.GpuError {
  self.ensure_live("storage buffer")
  let buf = create_storage_buffer(self.device, layout, value, label~)
  self.register(Buffer(buf))
  buf
}

///|
pub fn Root::uniform_buffer(
  self : Root,
  layout : Layout,
  value : Value,
  label~ : String = "",
) -> @gpu.GpuBuffer raise @gpu.GpuError {
  self.ensure_live("uniform buffer")
  let buf = create_uniform_buffer(self.device, layout, value, label~)
  self.register(Buffer(buf))
  buf
}

///|
pub fn Root::buffer2(
  self : Root,
  layout : Layout,
  value : Value,
  usages : UInt32,
  label~ : String = "",
) -> @gpu.GpuBuffer raise @gpu.GpuError {
  self.ensure_live("buffer")
  let buf = create_buffer2(self.device, layout, value, usages, label~)
  self.register(Buffer(buf))
  buf
}

///|
/// Raw buffer escape hatch (registered like the declare helpers).
pub fn Root::buffer(
  self : Root,
  size~ : UInt64,
  usage~ : UInt32,
  label~ : String = "",
) -> @gpu.GpuBuffer raise @gpu.GpuError {
  self.ensure_live("buffer")
  let buf = self.device.create_buffer(size~, usage~, label~)
  self.register(Buffer(buf))
  buf
}

///|
pub fn Root::shader_module(
  self : Root,
  wgsl : String,
  label~ : String = "",
) -> @gpu.GpuShaderModule raise @gpu.GpuError {
  self.ensure_live("shader module")
  let shader = self.device.create_shader_module(wgsl, label~)
  self.register(ShaderModule(shader))
  shader
}

///|
pub fn Root::texture2(
  self : Root,
  width : Int32,
  height : Int32,
  format : @gpu.TextureFormat,
  usages~ : UInt32 = @gpu.TEXTURE_USAGE_TEXTURE_BINDING |
    @gpu.TEXTURE_USAGE_COPY_DST,
  mip_level_count~ : Int32 = 1,
  sample_count~ : Int32 = 1,
  depth_or_array_layers~ : Int32 = 1,
  dimension~ : @gpu.TextureDimension = @gpu.TextureDimension::D2,
  view_formats~ : ArrayView[@gpu.TextureFormat] = [],
  label~ : String = "",
) -> @gpu.GpuTexture raise @gpu.GpuError {
  self.ensure_live("texture")
  let tex = create_texture2(
    self.device,
    width,
    height,
    format,
    usages~,
    mip_level_count~,
    sample_count~,
    depth_or_array_layers~,
    dimension~,
    view_formats=view_formats.to_owned(),
    label~,
  )
  self.register(Texture(tex))
  tex
}

///|
pub fn Root::texture_view(
  self : Root,
  tex : @gpu.GpuTexture,
) -> @gpu.GpuTextureView raise @gpu.GpuError {
  self.ensure_live("texture view")
  let view = tex.create_view()
  self.register(TextureView(view))
  view
}

///|
pub fn Root::sampler2(
  self : Root,
  props : SamplerProps,
) -> @gpu.GpuSampler raise @gpu.GpuError {
  self.ensure_live("sampler")
  let sampler = create_sampler2(self.device, props)
  self.register(Sampler(sampler))
  sampler
}

///|
pub fn Root::comparison_sampler2(
  self : Root,
  props : SamplerProps,
) -> @gpu.GpuSampler raise @gpu.GpuError {
  self.ensure_live("comparison sampler")
  let sampler = create_comparison_sampler2(self.device, props)
  self.register(Sampler(sampler))
  sampler
}

///|
/// Named layout via `bind_group_layout_named`; the layout object
/// is registered for release on dispose.
pub fn Root::named_layout(
  self : Root,
  entries : Array[(String, DeclaredBinding)],
  visibility~ : UInt32 = @gpu.SHADER_STAGE_VERTEX | @gpu.SHADER_STAGE_FRAGMENT,
  visibilities? : Array[UInt32],
  index~ : UInt32 = 0U,
  label~ : String = "",
) -> NamedLayout raise @gpu.GpuError {
  self.ensure_live("bind group layout")
  let named = bind_group_layout_named(
    self.device,
    entries,
    visibility~,
    visibilities?,
    index~,
    label~,
  )
  self.register(BindGroupLayout(named.layout))
  named
}

///|
/// Derived explicit compute layout for `f` (see
/// `derive_compute_layout`); registered for release.
pub fn Root::compute_layout(
  self : Root,
  f : GpuFn,
  label~ : String = "",
) -> NamedLayout raise @gpu.GpuError {
  self.ensure_live("compute layout")
  let named = derive_compute_layout(self.device, f, label~)
  self.register(BindGroupLayout(named.layout))
  named
}

///|
fn create_bind_group_from_resources(
  device : @gpu.GpuDevice,
  named : NamedLayout,
  entries : ArrayView[(String, @gpu.BindingResource)],
  label~ : String = "",
) -> @gpu.GpuBindGroup raise @gpu.GpuError {
  let seen : Map[String, Bool] = Map([])
  let group_entries : Array[@gpu.BindGroupEntry] = []
  for entry in entries {
    let (name, resource) = entry
    if seen.contains(name) {
      abort(
        "TypeGpu root bind_group: duplicate binding '" +
        name +
        "' in layout at index \{named.index}",
      )
    }
    seen[name] = true
    match named.binding_index(name) {
      Some(binding) => group_entries.push({ binding, resource, })
      None =>
        abort(
          "TypeGpu root bind_group: no binding named '" +
          name +
          "' in layout at index \{named.index}",
        )
    }
  }
  device.create_bind_group(named.layout, group_entries[:], label~)
}

///|
/// Build a bind group against `named` resolving entry names via
/// the layout's name map (unknown names abort). The group is
/// registered for release on dispose.
pub fn Root::bind_group(
  self : Root,
  named : NamedLayout,
  entries : Array[(String, @gpu.BindingResource)],
  label~ : String = "",
) -> @gpu.GpuBindGroup raise @gpu.GpuError {
  self.ensure_live("bind group")
  let group = create_bind_group_from_resources(
    self.device,
    named,
    entries[:],
    label~,
  )
  self.register(BindGroup(group))
  group
}

///|
pub fn Root::compute_pipeline(
  self : Root,
  f : GpuFn,
  bind_groups~ : Array[NamedLayout] = [],
  label~ : String = "",
) -> @gpu.GpuComputePipeline raise @gpu.GpuError {
  self.ensure_live("compute pipeline")
  let pipeline = create_compute_pipeline2(self.device, f, bind_groups, label~)
  self.register(ComputePipeline(pipeline))
  pipeline
}

///|
pub fn Root::render_pipeline(
  self : Root,
  desc : PipelineDesc,
  label~ : String = "",
) -> @gpu.GpuRenderPipeline raise @gpu.GpuError {
  self.ensure_live("render pipeline")
  let pipeline = create_render_pipeline2(self.device, desc, label~)
  self.register(RenderPipeline(pipeline))
  pipeline
}

// ---------------------------------------------------------------------------
// Slot / Lazy cells
// ---------------------------------------------------------------------------

///|
/// A mutable host-side cell (TS `tgpu.slot` equivalent): fill it
/// once (or replace) and resolve at bind/submit time.
pub struct Slot[T] {
  priv mut value : T
}

///|
pub fn[T] Slot::new(value : T) -> Slot[T] {
  { value, }
}

///|
pub fn[T] Slot::get(self : Slot[T]) -> T {
  self.value
}

///|
pub fn[T] Slot::set(self : Slot[T], value : T) -> Unit {
  self.value = value
}

///|
/// Memoizing thunk (TS `tgpu.lazy` equivalent): the thunk runs
/// at most once, on first `get`.
pub struct Lazy[T] {
  priv mut thunk : (() -> T)?
  priv mut cache : T?
}

///|
pub fn[T] Lazy::new(thunk : () -> T) -> Lazy[T] {
  { thunk: Some(thunk), cache: None, }
}

///|
pub fn[T] Lazy::get(self : Lazy[T]) -> T {
  match self.cache {
    Some(v) => v
    None =>
      match self.thunk {
        Some(thunk) => {
          self.thunk = None
          let v = thunk()
          self.cache = Some(v)
          v
        }
        None => abort("TypeGpu lazy: re-entrant or cleared thunk")
      }
  }
}
