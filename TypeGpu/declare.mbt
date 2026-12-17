///|
/// Runtime declaration layer: turns a schema `Layout` + `Value` into
/// live WebGPU objects (`@gpu.GpuBuffer`, bind groups, pipeline
/// layouts) so call sites never hand-compute sizes, usages, WGSL
/// struct text, or bind-group entries.
///
/// Design notes:
/// - Buffer sizes come from `size_of` (`schema.mbt`), with the WebGPU
///   minimums applied: uniform buffers are at least 16 bytes (the
///   `minBindingSize` granularity for uniform bindings), storage
///   buffers at least 4 (the `COPY_BUFFER_ALIGNMENT` granularity).
///   `buffer_bytes` is the pure content computation shared by create
///   and update; the device-facing functions are thin wrappers around
///   `pack` + `create_buffer`/`write`.
/// - `DeclaredBinding::UniformBuffer`/`StorageBuffer` carry the
///   `Layout` so `declare_bind_group` can set a precise
///   `min_binding_size = Some(buffer_size(layout))` in the bind group
///   layout entry. That makes the layout self-validating: binding a
///   buffer smaller than the declared layout is rejected by the
///   backend instead of silently reading out of bounds in WGSL.
/// - Texture/sampler layout entries use mainstream defaults
///   (`Float`/`D2`/non-multisampled, `Filtering`) because
///   `@gpu.GpuTextureView` exposes no format/dimension getters to
///   derive them from. Visibility is one bitmask for the whole group
///   (per-entry visibility is expressible in raw `@gpu` but rarely
///   needed); pass `visibility=@gpu.SHADER_STAGE_COMPUTE` for compute.
///
/// Error style mirrors `@gpu`: device-touching functions declare
/// `raise @gpu.GpuError` and propagate failures from buffer creation,
/// writes, and bind-group assembly. Pure helpers (`buffer_bytes`,
/// `buffer_size`, `uniform_struct_wgsl`) never raise (a value/layout
/// mismatch aborts inside `pack`, same as `schema.mbt`).

///|
/// WGSL struct declaration for a `StructOf` layout under `name`,
/// delegating to `wgsl_struct` with the struct renamed to `name`.
/// Non-struct layouts yield `""` (mirroring `wgsl_struct`).
pub fn uniform_struct_wgsl(name : String, layout : Layout) -> String {
  match layout {
    StructOf(_, fields) => emit_struct_decl(name, fields, uniform_space=true)
    _ => wgsl_struct(layout)
  }
}

///|
/// Byte size of a declared buffer for `layout` in `space`: the WGSL
/// `size_of`, raised to the WebGPU minimum for the space (16 bytes
/// uniform, 4 bytes storage).
pub fn buffer_size(layout : Layout, space~ : AddressSpace = Uniform) -> Int32 {
  let n = size_of(layout, space)
  match space {
    Uniform => round_up(n.max(16), 4)
    Storage => round_up(n.max(4), 4)
  }
}

///|
/// Packed initial/updated contents for a declared buffer: `pack`
/// zero-padded up to `buffer_size` for the space.
pub fn buffer_bytes(
  layout : Layout,
  value : Value,
  space~ : AddressSpace = Uniform,
) -> Bytes {
  let packed = pack(layout, value, space~)
  let min_sz = buffer_size(layout, space~)
  let cur = packed.length()
  let target = round_up(cur.max(min_sz), 4)
  if cur == target {
    packed
  } else {
    let out = FixedArray::make(target, b'\x00')
    for i in 0..<cur {
      out[i] = packed[i]
    }
    out.unsafe_reinterpret_as_bytes()
  }
}

///|
/// Whether a layout (unwrapping `Aligned`/`Sized`) is a
/// runtime-sized array.
pub fn is_runtime_array_layout(layout : Layout) -> Bool {
  match layout {
    RuntimeArrayOf(_) => true
    Aligned(_, inner) => is_runtime_array_layout(inner)
    Sized(_, inner) => is_runtime_array_layout(inner)
    _ => false
  }
}

///|
/// Minimum valid bind-group entry size for `layout` in `space`:
/// WGSL assumes at least one element of a trailing runtime-sized
/// array, so `size_of` (0 for the runtime part) would understate
/// the requirement and explicit-layout pipeline creation would
/// reject the binding. For all other layouts this is `size_of`.
pub fn min_binding_size_of(layout : Layout, space : AddressSpace) -> Int32 {
  match layout {
    RuntimeArrayOf(_) => stride_of(layout, space)
    Aligned(_, inner) => min_binding_size_of(inner, space)
    Sized(_, inner) =>
      min_binding_size_of(inner, space).max(size_of(layout, space))
    StructOf(_, fields) => {
      if fields.length() == 0 {
        return size_of(layout, space)
      }
      let last = fields[fields.length() - 1]
      if is_runtime_array_layout(last.1) {
        let mut cursor = 0
        let mut last_off = 0
        for i in 0..<fields.length() {
          let fty = fields[i].1
          let nested_struct = space == Uniform && is_struct_layout(fty)
          let base_a = align_of(fty, space)
          let a = if nested_struct { base_a.max(16) } else { base_a }
          cursor = round_up(cursor, a)
          last_off = cursor
          if i + 1 < fields.length() {
            let footprint = size_of(fty, space)
            cursor += if nested_struct {
              round_up(footprint, 16)
            } else {
              footprint
            }
          }
        }
        // WGSL minimum size for a struct ending in a runtime-sized
        // array is `OffsetOf(last) + ArrayStride(last)` — no
        // round-up to the outer struct alignment (that would
        // wrongly reject legal 1-3 element trailing buffers).
        last_off + stride_of(last.1, space)
      } else {
        size_of(layout, space)
      }
    }
    _ => size_of(layout, space)
  }
}

///|
/// Convenience layout for a flat `f32` array — the common storage
/// buffer payload. Negative counts clamp to 0.
pub fn f32_array_layout(count : Int32) -> Layout {
  ArrayOf(F32, count.max(0))
}

///|
/// Create a uniform buffer holding `value` packed per `layout`
/// (`GPUBufferUsage.UNIFORM | COPY_DST`, size `buffer_size`).
pub fn create_uniform_buffer(
  device : @gpu.GpuDevice,
  layout : Layout,
  value : Value,
  label~ : String = "",
) -> @gpu.GpuBuffer raise @gpu.GpuError {
  let bytes = buffer_bytes(layout, value, space=Uniform)
  let buf = device.create_buffer(
    size=bytes.length().to_uint64(),
    usage=@gpu.BUFFER_USAGE_UNIFORM | @gpu.BUFFER_USAGE_COPY_DST,
    label~,
  )
  buf.write(bytes[:])
  buf
}

///|
/// Create a storage buffer holding `value` packed per `layout`
/// (`GPUBufferUsage.STORAGE | COPY_DST`, size `buffer_size`).
pub fn create_storage_buffer(
  device : @gpu.GpuDevice,
  layout : Layout,
  value : Value,
  label~ : String = "",
) -> @gpu.GpuBuffer raise @gpu.GpuError {
  let bytes = buffer_bytes(layout, value, space=Storage)
  let buf = device.create_buffer(
    size=bytes.length().to_uint64(),
    usage=@gpu.BUFFER_USAGE_STORAGE | @gpu.BUFFER_USAGE_COPY_DST,
    label~,
  )
  buf.write(bytes[:])
  buf
}

///|
/// Rewrite `buffer`'s contents with `value` packed per `layout`.
/// Pass `space=Storage` for storage buffers (array strides differ
/// between spaces); uniform is the default.
pub fn update_buffer(
  buffer : @gpu.GpuBuffer,
  layout : Layout,
  value : Value,
  space~ : AddressSpace = Uniform,
) -> Unit raise @gpu.GpuError {
  let bytes = buffer_bytes(layout, value, space~)
  buffer.write(bytes[:])
}

///|
/// One declared bind-group entry: the resource to bind at a binding
/// index, plus (for buffers) the layout its bind-group-layout entry
/// is derived from. `StorageBuffer` maps to the writable
/// `BufferBindingType::Storage`; `ReadonlyStorageBuffer` maps to
/// `ReadOnlyStorage` (`read` access in WGSL). `StorageTextureView`
/// carries its format (the `@gpu` binding layout needs one; views
/// expose no format getter) and maps to a write-only storage texture
/// (`D2`). `ComparisonSampler` maps to `SamplerBindingType::Comparison`
/// (samplers used with `textureSampleCompare*`).
pub(all) enum DeclaredBinding {
  UniformBuffer(@gpu.GpuBuffer, Layout)
  StorageBuffer(@gpu.GpuBuffer, Layout)
  ReadonlyStorageBuffer(@gpu.GpuBuffer, Layout)
  TextureView(@gpu.GpuTextureView)
  StorageTextureView(@gpu.GpuTextureView, @gpu.TextureFormat)
  Sampler(@gpu.GpuSampler)
  ComparisonSampler(@gpu.GpuSampler)
  /// Sampled texture with explicit sample type / view dimension /
  /// multisampled flag (the plain `TextureView` defaults to
  /// Float/D2/false).
  TextureViewEx(
    @gpu.GpuTextureView,
    @gpu.TextureSampleType,
    @gpu.TextureViewDimension,
    Bool,
  )
  /// Storage texture with explicit access mode and view dimension
  /// (the plain `StorageTextureView` defaults to WriteOnly/D2).
  StorageTextureViewEx(
    @gpu.GpuTextureView,
    @gpu.TextureFormat,
    @gpu.StorageTextureAccess,
    @gpu.TextureViewDimension,
  )
  /// Non-filtering sampler binding (required by unfilterable
  /// float textures; plain `Sampler` is Filtering).
  NonFilteringSampler(@gpu.GpuSampler)
}

///|
/// Bind-group-layout entry for one declared binding at `visibility`.
/// Buffer entries require `min_binding_size = Some(buffer_size(layout))`;
/// texture entries default to `Float`/`D2`/non-multisampled and
/// sampler entries to `Filtering` (see module notes).
fn layout_entry_for(
  binding : UInt32,
  decl : DeclaredBinding,
  visibility : UInt32,
) -> @gpu.BindGroupLayoutEntry {
  match decl {
    UniformBuffer(_, layout) =>
      {
        binding,
        visibility,
        layout: @gpu.BindingLayout::Buffer(@gpu.BufferBindingType::Uniform),
        has_dynamic_offset: false,
        min_binding_size: Some(min_binding_size_of(layout, Uniform).to_uint64()),
      }
    StorageBuffer(_, layout) =>
      {
        binding,
        visibility,
        layout: @gpu.BindingLayout::Buffer(@gpu.BufferBindingType::Storage),
        has_dynamic_offset: false,
        min_binding_size: Some(min_binding_size_of(layout, Storage).to_uint64()),
      }
    ReadonlyStorageBuffer(_, layout) =>
      {
        binding,
        visibility,
        layout: @gpu.BindingLayout::Buffer(
          @gpu.BufferBindingType::ReadOnlyStorage,
        ),
        has_dynamic_offset: false,
        min_binding_size: Some(min_binding_size_of(layout, Storage).to_uint64()),
      }
    TextureView(_) =>
      {
        binding,
        visibility,
        layout: @gpu.BindingLayout::Texture(
          sample_type=@gpu.TextureSampleType::Float,
          view_dimension=@gpu.TextureViewDimension::D2,
          multisampled=false,
        ),
        has_dynamic_offset: false,
        min_binding_size: None,
      }
    StorageTextureView(_, format) =>
      {
        binding,
        visibility,
        layout: @gpu.BindingLayout::StorageTexture(
          format~,
          access=@gpu.StorageTextureAccess::WriteOnly,
          view_dimension=@gpu.TextureViewDimension::D2,
        ),
        has_dynamic_offset: false,
        min_binding_size: None,
      }
    Sampler(_) =>
      {
        binding,
        visibility,
        layout: @gpu.BindingLayout::Sampler(@gpu.SamplerBindingType::Filtering),
        has_dynamic_offset: false,
        min_binding_size: None,
      }
    ComparisonSampler(_) =>
      {
        binding,
        visibility,
        layout: @gpu.BindingLayout::Sampler(@gpu.SamplerBindingType::Comparison),
        has_dynamic_offset: false,
        min_binding_size: None,
      }
    TextureViewEx(_, sample_type, view_dimension, multisampled) =>
      {
        binding,
        visibility,
        layout: @gpu.BindingLayout::Texture(
          sample_type~,
          view_dimension~,
          multisampled~,
        ),
        has_dynamic_offset: false,
        min_binding_size: None,
      }
    StorageTextureViewEx(_, format, access, view_dimension) =>
      {
        binding,
        visibility,
        layout: @gpu.BindingLayout::StorageTexture(
          format~,
          access~,
          view_dimension~,
        ),
        has_dynamic_offset: false,
        min_binding_size: None,
      }
    NonFilteringSampler(_) =>
      {
        binding,
        visibility,
        layout: @gpu.BindingLayout::Sampler(
          @gpu.SamplerBindingType::NonFiltering,
        ),
        has_dynamic_offset: false,
        min_binding_size: None,
      }
  }
}

///|
/// Bind-group entry (resource side) for one declared binding.
fn group_entry_for(
  binding : UInt32,
  decl : DeclaredBinding,
) -> @gpu.BindGroupEntry {
  match decl {
    UniformBuffer(buf, _) => { binding, resource: buf.as_binding(), }
    StorageBuffer(buf, _) => { binding, resource: buf.as_binding(), }
    ReadonlyStorageBuffer(buf, _) => { binding, resource: buf.as_binding(), }
    TextureView(view) => { binding, resource: view.as_binding(), }
    StorageTextureView(view, _) =>
      { binding, resource: view.as_storage_binding(), }
    Sampler(sampler) => { binding, resource: sampler.as_binding(), }
    ComparisonSampler(sampler) => { binding, resource: sampler.as_binding(), }
    TextureViewEx(view, _, _, _) => { binding, resource: view.as_binding(), }
    StorageTextureViewEx(view, _, _, _) =>
      { binding, resource: view.as_storage_binding(), }
    NonFilteringSampler(sampler) => { binding, resource: sampler.as_binding(), }
  }
}

///|
/// Stable kind tag for a declared binding, recorded on
/// `NamedLayout.kinds` for coverage checks.
fn declared_kind(decl : DeclaredBinding) -> String {
  match decl {
    UniformBuffer(_, _) => "uniform"
    StorageBuffer(_, _) => "storage"
    ReadonlyStorageBuffer(_, _) => "readonly_storage"
    TextureView(_) | TextureViewEx(_, _, _, _) => "texture"
    StorageTextureView(_, _) | StorageTextureViewEx(_, _, _, _) =>
      "storage_texture"
    Sampler(_) => "sampler"
    ComparisonSampler(_) => "comparison_sampler"
    NonFilteringSampler(_) => "non_filtering_sampler"
  }
}

///|
/// Build a bind group layout + bind group pair from `entries`
/// (binding index, declared binding). Every entry gets the same
/// `visibility` stage bitmask (default vertex|fragment). Buffer
/// entries require `min_binding_size = Some(buffer_size(layout))`;
/// texture entries default to `Float`/`D2`/non-multisampled and
/// sampler entries to `Filtering` (see module notes).
pub fn declare_bind_group(
  device : @gpu.GpuDevice,
  entries : Array[(UInt32, DeclaredBinding)],
  visibility~ : UInt32 = @gpu.SHADER_STAGE_VERTEX | @gpu.SHADER_STAGE_FRAGMENT,
  label~ : String = "",
) -> (@gpu.GpuBindGroupLayout, @gpu.GpuBindGroup) raise @gpu.GpuError {
  let layout_entries : Array[@gpu.BindGroupLayoutEntry] = []
  let group_entries : Array[@gpu.BindGroupEntry] = []
  for (binding, decl) in entries {
    layout_entries.push(layout_entry_for(binding, decl, visibility))
    group_entries.push(group_entry_for(binding, decl))
  }
  let bgl = device.create_bind_group_layout(layout_entries[:], label~)
  let bg = device.create_bind_group(bgl, group_entries[:], label~)
  (bgl, bg)
}

///|
/// Build a pipeline layout from already-created bind group layouts.
pub fn declare_pipeline_layout(
  device : @gpu.GpuDevice,
  layouts : Array[@gpu.GpuBindGroupLayout],
  label~ : String = "",
) -> @gpu.GpuPipelineLayout raise @gpu.GpuError {
  device.create_pipeline_layout(layouts[:], label~)
}

///|
/// A bind group layout paired with the group `index` it is meant to
/// occupy in a pipeline layout and the binding number recorded for
/// each declared entry name (entry order: first entry is binding 0).
/// Mirrors TypeGPU's named `bindGroupLayout({...})` object, whose
/// `$idx` forces the group index when the layout is placed in a
/// pipeline layout.
pub(all) struct NamedLayout {
  layout : @gpu.GpuBindGroupLayout
  index : UInt32
  names : Map[String, UInt32]
  /// Binding number -> declared kind tag (see `declared_kind`).
  kinds : Map[UInt32, String]
}

///|
/// Binding number recorded for `name` in `named`, or `None` when the
/// layout declares no such entry.
pub fn NamedLayout::binding_index(self : NamedLayout, name : String) -> UInt32? {
  self.names.get(name)
}

///|
/// Create a named bind group layout: binding numbers are the entry
/// order (0, 1, 2, ...), entry names are recorded in the returned
/// `NamedLayout` for lookup by `create_bind_group_named`. Every
/// entry uses `visibility` (default vertex|fragment) unless
/// `visibilities` is non-empty, in which case it is a parallel array
/// with one stage bitmask per entry. `index` records the group index
/// this layout is intended for (default 0). Duplicate entry names
/// abort (programmer error, like a schema `pack` mismatch).
pub fn bind_group_layout_named(
  device : @gpu.GpuDevice,
  entries : Array[(String, DeclaredBinding)],
  visibility~ : UInt32 = @gpu.SHADER_STAGE_VERTEX | @gpu.SHADER_STAGE_FRAGMENT,
  visibilities~ : Array[UInt32] = [],
  index~ : UInt32 = 0U,
  label~ : String = "",
) -> NamedLayout raise @gpu.GpuError {
  if visibilities.length() > 0 && visibilities.length() != entries.length() {
    abort(
      "TypeGpu declare bind_group_layout_named: visibilities has " +
      "\{visibilities.length()} entries for \{entries.length()} named entries",
    )
  }
  let names : Map[String, UInt32] = Map([])
  let kinds : Map[UInt32, String] = Map([])
  let layout_entries : Array[@gpu.BindGroupLayoutEntry] = []
  for i, (name, decl) in entries {
    match names.get(name) {
      Some(_) =>
        abort(
          "TypeGpu declare bind_group_layout_named: duplicate entry " +
          "name \"\{name}\"",
        )
      None => ()
    }
    let binding = i.reinterpret_as_uint()
    names[name] = binding
    kinds[binding] = declared_kind(decl)
    let entry_visibility = if visibilities.length() > 0 {
      visibilities[i]
    } else {
      visibility
    }
    layout_entries.push(layout_entry_for(binding, decl, entry_visibility))
  }
  let layout = device.create_bind_group_layout(layout_entries[:], label~)
  { layout, index, names, kinds, }
}

///|
/// Create a bind group for `named` from `values` (entry name,
/// declared binding), resolving each name to the binding number the
/// layout recorded for it — values may be given in any order and may
/// omit entries (the backend validates completeness). An unknown or
/// duplicated name aborts: a name the layout never declared is a
/// programmer error, not a device failure (same style as a schema
/// `pack` mismatch). The declared binding's kind is not cross-checked
/// against the layout entry (the `@gpu` handles expose no getters to
/// do so); the backend validates the assembled group.
pub fn create_bind_group_named(
  device : @gpu.GpuDevice,
  named : NamedLayout,
  values : Array[(String, DeclaredBinding)],
  label~ : String = "",
) -> @gpu.GpuBindGroup raise @gpu.GpuError {
  let seen : Array[String] = []
  let group_entries : Array[@gpu.BindGroupEntry] = []
  for (name, decl) in values {
    if seen.contains(name) {
      abort(
        "TypeGpu declare create_bind_group_named: duplicate value " +
        "for entry \"\{name}\"",
      )
    }
    seen.push(name)
    match named.names.get(name) {
      Some(binding) => group_entries.push(group_entry_for(binding, decl))
      None =>
        abort(
          "TypeGpu declare create_bind_group_named: no entry named " +
          "\"\{name}\" in this NamedLayout",
        )
    }
  }
  device.create_bind_group(named.layout, group_entries[:], label~)
}

///|
/// Address space a raw buffer usage bitmask packs against: storage
/// buffers use storage strides/minimums, everything else (uniform,
/// vertex, ...) uses uniform strides/minimums.
fn space_for_usages(usages : UInt32) -> AddressSpace {
  if (usages & @gpu.BUFFER_USAGE_STORAGE) != 0U {
    Storage
  } else {
    Uniform
  }
}

///|
/// `buffer_size` for a raw usage bitmask: the storage minimum (4)
/// when the STORAGE bit is set, the uniform minimum (16) otherwise.
pub fn buffer_size_for_usages(layout : Layout, usages : UInt32) -> Int32 {
  buffer_size(layout, space=space_for_usages(usages))
}

///|
/// Create a buffer holding `value` packed per `layout` with exactly
/// the caller's `usages` bits — plus `COPY_DST`, which the initial
/// upload (`write`) requires and is therefore always OR-ed in. The
/// packing space (and thus the size) follows `buffer_size_for_usages`:
/// STORAGE bit set packs as storage, otherwise as uniform. Prefer
/// `create_uniform_buffer`/`create_storage_buffer` for the common
/// cases; this is the escape hatch for vertex/index/indirect buffers
/// and multi-usage buffers.
pub fn create_buffer2(
  device : @gpu.GpuDevice,
  layout : Layout,
  value : Value,
  usages : UInt32,
  label~ : String = "",
) -> @gpu.GpuBuffer raise @gpu.GpuError {
  let bytes = buffer_bytes(layout, value, space=space_for_usages(usages))
  let buf = device.create_buffer(
    size=bytes.length().to_uint64(),
    usage=usages | @gpu.BUFFER_USAGE_COPY_DST,
    label~,
  )
  buf.write(bytes[:])
  buf
}

///|
/// Wrap `buffer` as a uniform `DeclaredBinding` over `layout`.
pub fn as_uniform_binding(
  buffer : @gpu.GpuBuffer,
  layout : Layout,
) -> DeclaredBinding {
  UniformBuffer(buffer, layout)
}

///|
/// Wrap `buffer` as a writable-storage `DeclaredBinding` over `layout`.
pub fn as_storage_binding(
  buffer : @gpu.GpuBuffer,
  layout : Layout,
) -> DeclaredBinding {
  StorageBuffer(buffer, layout)
}

///|
/// Wrap `buffer` as a read-only-storage `DeclaredBinding` over
/// `layout` (bind-group-layout entry `ReadOnlyStorage`).
pub fn as_readonly_storage_binding(
  buffer : @gpu.GpuBuffer,
  layout : Layout,
) -> DeclaredBinding {
  ReadonlyStorageBuffer(buffer, layout)
}

///|
/// Create a 2D texture (dimension/depth/view-formats overridable)
/// with `Int` dimensions clamped to at least 1. Defaults mirror a
/// sampled, uploadable texture: usage `TEXTURE_BINDING | COPY_DST`,
/// one mip level, one sample. `usages` is the raw
/// `GPUTextureUsage` bitmask (there is no `@gpu` usage enum; see the
/// `TEXTURE_USAGE_*` constants). Mirrors TypeGPU's
/// `root.createTexture({...})` + `texture.$usage('sampled')` subset
/// expressible over `@gpu.GpuDevice::create_texture`.
pub fn create_texture2(
  device : @gpu.GpuDevice,
  width : Int32,
  height : Int32,
  format : @gpu.TextureFormat,
  usages~ : UInt32 = @gpu.TEXTURE_USAGE_TEXTURE_BINDING |
    @gpu.TEXTURE_USAGE_COPY_DST,
  mip_level_count~ : Int32 = 1,
  sample_count~ : Int32 = 1,
  depth_or_array_layers~ : Int32 = 1,
  dimension~ : @gpu.TextureDimension = @gpu.TextureDimension::D2,
  view_formats~ : Array[@gpu.TextureFormat] = [],
  label~ : String = "",
) -> @gpu.GpuTexture raise @gpu.GpuError {
  device.create_texture(
    width=width.max(1).reinterpret_as_uint(),
    height=height.max(1).reinterpret_as_uint(),
    format~,
    usage=usages,
    depth_or_array_layers=depth_or_array_layers.max(1).reinterpret_as_uint(),
    dimension~,
    mip_level_count=mip_level_count.max(1).reinterpret_as_uint(),
    sample_count=sample_count.max(1).reinterpret_as_uint(),
    view_formats=view_formats[:],
    label~,
  )
}

///|
/// Sampler creation properties, mirroring the labeled parameters of
/// `@gpu.GpuDevice::create_sampler` (whose defaults this type's
/// `SamplerProps::new` repeats). `compare` is the typed
/// `@gpu.CompareFunction?` (the `@gpu` parameter is already typed —
/// no string parsing needed); `label` defaults to `""`.
pub(all) struct SamplerProps {
  address_mode_u : @gpu.AddressMode
  address_mode_v : @gpu.AddressMode
  address_mode_w : @gpu.AddressMode
  mag_filter : @gpu.FilterMode
  min_filter : @gpu.FilterMode
  mipmap_filter : @gpu.MipmapFilterMode
  lod_min_clamp : Float
  lod_max_clamp : Float
  compare : @gpu.CompareFunction?
  max_anisotropy : UInt32
  label : String
}

///|
/// Sampler properties with `@gpu.create_sampler` defaults
/// (clamp-to-edge, nearest everywhere, LOD clamp [0, 32], no
/// comparison, anisotropy 1).
pub fn SamplerProps::new(
  address_mode_u~ : @gpu.AddressMode = @gpu.AddressMode::ClampToEdge,
  address_mode_v~ : @gpu.AddressMode = @gpu.AddressMode::ClampToEdge,
  address_mode_w~ : @gpu.AddressMode = @gpu.AddressMode::ClampToEdge,
  mag_filter~ : @gpu.FilterMode = @gpu.FilterMode::Nearest,
  min_filter~ : @gpu.FilterMode = @gpu.FilterMode::Nearest,
  mipmap_filter~ : @gpu.MipmapFilterMode = @gpu.MipmapFilterMode::Nearest,
  lod_min_clamp~ : Float = 0.0,
  lod_max_clamp~ : Float = 32.0,
  compare? : @gpu.CompareFunction,
  max_anisotropy~ : UInt32 = 1U,
  label~ : String = "",
) -> SamplerProps {
  {
    address_mode_u,
    address_mode_v,
    address_mode_w,
    mag_filter,
    min_filter,
    mipmap_filter,
    lod_min_clamp,
    lod_max_clamp,
    compare,
    max_anisotropy,
    label,
  }
}

///|
/// Default sampler properties (see `SamplerProps::new`).
pub fn default_sampler_props() -> SamplerProps {
  SamplerProps::new()
}

///|
/// Create a sampler from `props` via `@gpu.GpuDevice::create_sampler`.
fn create_sampler_with_compare(
  device : @gpu.GpuDevice,
  props : SamplerProps,
  compare : @gpu.CompareFunction?,
) -> @gpu.GpuSampler raise @gpu.GpuError {
  device.create_sampler(
    address_mode_u=props.address_mode_u,
    address_mode_v=props.address_mode_v,
    address_mode_w=props.address_mode_w,
    mag_filter=props.mag_filter,
    min_filter=props.min_filter,
    mipmap_filter=props.mipmap_filter,
    lod_min_clamp=props.lod_min_clamp,
    lod_max_clamp=props.lod_max_clamp,
    compare?,
    max_anisotropy=props.max_anisotropy,
    label=props.label,
  )
}

///|
/// Create a (filtering) sampler from `props`; mirrors TypeGPU's
/// `createSampler(props)`.
pub fn create_sampler2(
  device : @gpu.GpuDevice,
  props : SamplerProps,
) -> @gpu.GpuSampler raise @gpu.GpuError {
  create_sampler_with_compare(device, props, props.compare)
}

///|
/// Create a comparison sampler from `props` (for use with
/// `DeclaredBinding::ComparisonSampler`): when `props.compare` is
/// `None`, `LessEqual` is assumed. Mirrors TypeGPU's
/// `createComparisonSampler(props)`.
pub fn create_comparison_sampler2(
  device : @gpu.GpuDevice,
  props : SamplerProps,
) -> @gpu.GpuSampler raise @gpu.GpuError {
  let compare = match props.compare {
    Some(c) => c
    None => @gpu.CompareFunction::LessEqual
  }
  create_sampler_with_compare(device, props, Some(compare))
}

///|
/// One vertex attribute derived from a schema layout: which buffer
/// slot it lives in (always 0 here — one buffer per layout), its
/// `@gpu` vertex format, its packed byte offset within a vertex,
/// and its shader location (sequential from 0; matrices consume one
/// location per column).
pub(all) struct VertexAttrib {
  buffer_slot : UInt32
  format : @gpu.VertexFormat
  offset : UInt32
  shader_location : UInt32
}

///|
/// A derived vertex buffer layout: packed `stride` (bytes per
/// vertex, no alignment padding — vertex buffers are packed),
/// `step_mode`, and the per-field attributes.
pub(all) struct VertexLayoutInfo {
  stride : UInt32
  step_mode : @gpu.VertexStepMode
  attribs : Array[VertexAttrib]
}

///|
fn push_vertex_attrib(
  attribs : Array[VertexAttrib],
  format : @gpu.VertexFormat,
  offset : Int32,
  location : Int32,
  buffer_slot : UInt32,
) -> Unit {
  attribs.push({
    buffer_slot,
    format,
    offset: offset.reinterpret_as_uint(),
    shader_location: location.reinterpret_as_uint(),
  })
}

///|
/// Append the attribs for `fields` packed back-to-back starting at
/// `offset`/`location`; returns the next free offset/location.
fn append_vertex_fields(
  fields : Array[(String, Layout)],
  attribs : Array[VertexAttrib],
  offset : Int32,
  location : Int32,
  buffer_slot : UInt32,
) -> (Int32, Int32) {
  let mut cur_offset = offset
  let mut cur_location = location
  for (_, field_layout) in fields {
    let (next_offset, next_location) = append_vertex_attribs(
      field_layout, attribs, cur_offset, cur_location, buffer_slot,
    )
    cur_offset = next_offset
    cur_location = next_location
  }
  (cur_offset, cur_location)
}

///|
/// Append attribs for one layout packed at `offset`/`location`;
/// returns the next free offset/location. Matrices expand to one
/// `vecN` attribute per column, packed back-to-back (for `Mat3f`
/// that is stride-12 columns — *not* the 16-byte column stride
/// `pack` uses in host-shareable buffers; vertex data is authored
/// packed here). `Aligned` is ignored (vertex buffers are packed,
/// no alignment padding); `Sized(n, x)` advances the offset by at
/// least `n`. Array/disarray fields abort: vertex attributes are
/// per-field scalars/vectors/matrices (a whole `ArrayOf(StructOf)`
/// layout is handled by `vertex_layout_for`).
fn append_vertex_attribs(
  layout : Layout,
  attribs : Array[VertexAttrib],
  offset : Int32,
  location : Int32,
  buffer_slot : UInt32,
) -> (Int32, Int32) {
  match layout {
    F32 => {
      push_vertex_attrib(
        attribs,
        @gpu.VertexFormat::Float32,
        offset,
        location,
        buffer_slot,
      )
      (offset + 4, location + 1)
    }
    I32 => {
      push_vertex_attrib(
        attribs,
        @gpu.VertexFormat::Sint32,
        offset,
        location,
        buffer_slot,
      )
      (offset + 4, location + 1)
    }
    U32 => {
      push_vertex_attrib(
        attribs,
        @gpu.VertexFormat::Uint32,
        offset,
        location,
        buffer_slot,
      )
      (offset + 4, location + 1)
    }
    Bool =>
      abort(
        "TypeGpu declare vertex_layout_for: Bool cannot be used as a WGSL vertex input",
      )
    F16 =>
      abort(
        "TypeGpu declare vertex_layout_for: scalar f16 has no " +
        "@gpu.VertexFormat (only Float16x2/Float16x4 exist)",
      )
    U16 =>
      abort(
        "TypeGpu declare vertex_layout_for: U16 is an index/host scalar with no WGSL vertex attribute format",
      )
    AtomicU32 | AtomicI32 | AtomicVec2u =>
      abort(
        "TypeGpu declare vertex_layout_for: atomics cannot be vertex attributes",
      )
    Vec2b | Vec3b | Vec4b =>
      abort(
        "TypeGpu declare vertex_layout_for: bool vectors cannot be vertex attributes",
      )
    RawBuffer(_) =>
      abort(
        "TypeGpu declare vertex_layout_for: RawBuffer cannot be a vertex attribute",
      )
    VertexPacked(fmt) =>
      match fmt.to_vertex_format() {
        Some(vfmt) => {
          push_vertex_attrib(attribs, vfmt, offset, location, buffer_slot)
          (offset + fmt.byte_size(), location + 1)
        }
        None =>
          abort(
            "TypeGpu declare vertex_layout_for: " +
            fmt.name() +
            " has no @gpu.VertexFormat in opraying/webgpu (unorm10-10-10-2 / unorm8x4-bgra are host-pack only)",
          )
      }
    Vec2f => {
      push_vertex_attrib(
        attribs,
        @gpu.VertexFormat::Float32x2,
        offset,
        location,
        buffer_slot,
      )
      (offset + 8, location + 1)
    }
    Vec3f => {
      push_vertex_attrib(
        attribs,
        @gpu.VertexFormat::Float32x3,
        offset,
        location,
        buffer_slot,
      )
      (offset + 12, location + 1)
    }
    Vec4f => {
      push_vertex_attrib(
        attribs,
        @gpu.VertexFormat::Float32x4,
        offset,
        location,
        buffer_slot,
      )
      (offset + 16, location + 1)
    }
    Vec2i => {
      push_vertex_attrib(
        attribs,
        @gpu.VertexFormat::Sint32x2,
        offset,
        location,
        buffer_slot,
      )
      (offset + 8, location + 1)
    }
    Vec3i => {
      push_vertex_attrib(
        attribs,
        @gpu.VertexFormat::Sint32x3,
        offset,
        location,
        buffer_slot,
      )
      (offset + 12, location + 1)
    }
    Vec4i => {
      push_vertex_attrib(
        attribs,
        @gpu.VertexFormat::Sint32x4,
        offset,
        location,
        buffer_slot,
      )
      (offset + 16, location + 1)
    }
    Vec2u => {
      push_vertex_attrib(
        attribs,
        @gpu.VertexFormat::Uint32x2,
        offset,
        location,
        buffer_slot,
      )
      (offset + 8, location + 1)
    }
    Vec3u => {
      push_vertex_attrib(
        attribs,
        @gpu.VertexFormat::Uint32x3,
        offset,
        location,
        buffer_slot,
      )
      (offset + 12, location + 1)
    }
    Vec4u => {
      push_vertex_attrib(
        attribs,
        @gpu.VertexFormat::Uint32x4,
        offset,
        location,
        buffer_slot,
      )
      (offset + 16, location + 1)
    }
    Vec2h => {
      push_vertex_attrib(
        attribs,
        @gpu.VertexFormat::Float16x2,
        offset,
        location,
        buffer_slot,
      )
      (offset + 4, location + 1)
    }
    Vec3h =>
      abort(
        "TypeGpu declare vertex_layout_for: vec3<f16> has no " +
        "@gpu.VertexFormat (no Float16x3 variant)",
      )
    Vec4h => {
      push_vertex_attrib(
        attribs,
        @gpu.VertexFormat::Float16x4,
        offset,
        location,
        buffer_slot,
      )
      (offset + 8, location + 1)
    }
    Mat2f => {
      for i in 0..<2 {
        push_vertex_attrib(
          attribs,
          @gpu.VertexFormat::Float32x2,
          offset + i * 8,
          location + i,
          buffer_slot,
        )
      }
      (offset + 16, location + 2)
    }
    Mat3f => {
      for i in 0..<3 {
        push_vertex_attrib(
          attribs,
          @gpu.VertexFormat::Float32x3,
          offset + i * 12,
          location + i,
          buffer_slot,
        )
      }
      (offset + 36, location + 3)
    }
    Mat4f => {
      for i in 0..<4 {
        push_vertex_attrib(
          attribs,
          @gpu.VertexFormat::Float32x4,
          offset + i * 16,
          location + i,
          buffer_slot,
        )
      }
      (offset + 64, location + 4)
    }
    StructOf(_, fields) =>
      append_vertex_fields(fields, attribs, offset, location, buffer_slot)
    UnstructOf(fields) =>
      append_vertex_fields(fields, attribs, offset, location, buffer_slot)
    Aligned(_, inner) =>
      append_vertex_attribs(inner, attribs, offset, location, buffer_slot)
    Sized(n, inner) => {
      let (end, next_location) = append_vertex_attribs(
        inner, attribs, offset, location, buffer_slot,
      )
      (end.max(offset + n.max(0)), next_location)
    }
    ArrayOf(_, _) =>
      abort(
        "TypeGpu declare vertex_layout_for: array fields are not " +
        "supported (only a top-level ArrayOf(StructOf) layout is)",
      )
    DisarrayOf(_, _) =>
      abort(
        "TypeGpu declare vertex_layout_for: disarray fields are " +
        "not supported (only a top-level DisarrayOf(StructOf) layout is)",
      )
    // Added for `RuntimeArrayOf` (schema wave): runtime arrays
    // have no fixed vertex-attribute footprint, mirroring the
    // `ArrayOf` field rejection above.
    RuntimeArrayOf(_) =>
      abort(
        "TypeGpu declare vertex_layout_for: runtime array fields " +
        "are not supported (no fixed attribute footprint)",
      )
  }
}

///|
/// Assemble a `VertexLayoutInfo` from collected attribs.
fn make_vertex_info(
  attribs : Array[VertexAttrib],
  stride_end : Int32,
  step_mode : @gpu.VertexStepMode,
) -> VertexLayoutInfo {
  { stride: stride_end.reinterpret_as_uint(), step_mode, attribs, }
}

///|
/// Derive a packed vertex layout for `layout` (pure, no device):
/// struct fields (including nested structs/`UnstructOf`) become
/// sequential attributes at packed offsets with sequential shader
/// locations (`base_location~` offsets the first location and
/// `buffer_slot~` sets every attribute's `buffer_slot`, for
/// multi-buffer declarations); a plain scalar/vector layout is a single attribute;
/// a top-level `ArrayOf(StructOf)`/`DisarrayOf(StructOf)` treats
/// the element fields as attributes with `stride` = packed element
/// size (the upstream `schemaForCount` shape). `Aligned` wrappers
/// are ignored (packed vertex data has no alignment padding).
/// Unsupported shapes abort with a message (see
/// `append_vertex_attribs`).
pub fn vertex_layout_for(
  layout : Layout,
  step_mode~ : @gpu.VertexStepMode = @gpu.VertexStepMode::Vertex,
  base_location~ : Int32 = 0,
  buffer_slot~ : UInt32 = 0U,
) -> VertexLayoutInfo {
  match layout {
    Aligned(_, inner) =>
      vertex_layout_for(inner, step_mode~, base_location~, buffer_slot~)
    Sized(n, inner) => {
      let info = vertex_layout_for(
        inner,
        step_mode~,
        base_location~,
        buffer_slot~,
      )
      let min_stride = n.max(0).reinterpret_as_uint()
      if min_stride > info.stride {
        {
          stride: min_stride,
          step_mode: info.step_mode,
          attribs: info.attribs,
        }
      } else {
        info
      }
    }
    ArrayOf(StructOf(_, fields), _) | ArrayOf(UnstructOf(fields), _) => {
      let attribs : Array[VertexAttrib] = []
      let (end, _) = append_vertex_fields(
        fields, attribs, 0, base_location, buffer_slot,
      )
      make_vertex_info(attribs, end, step_mode)
    }
    DisarrayOf(StructOf(_, fields), _) | DisarrayOf(UnstructOf(fields), _) => {
      let attribs : Array[VertexAttrib] = []
      let (end, _) = append_vertex_fields(
        fields, attribs, 0, base_location, buffer_slot,
      )
      make_vertex_info(attribs, end, step_mode)
    }
    ArrayOf(_, _) =>
      abort(
        "TypeGpu declare vertex_layout_for: ArrayOf is only " +
        "supported with a StructOf/UnstructOf element",
      )
    DisarrayOf(_, _) =>
      abort(
        "TypeGpu declare vertex_layout_for: DisarrayOf is only " +
        "supported with a StructOf/UnstructOf element",
      )
    _ => {
      let attribs : Array[VertexAttrib] = []
      let (end, _) = append_vertex_attribs(
        layout, attribs, 0, base_location, buffer_slot,
      )
      make_vertex_info(attribs, end, step_mode)
    }
  }
}

///|
/// Convert a derived `VertexLayoutInfo` to the `@gpu` descriptor
/// `create_render_pipeline(vertex_buffers=...)` consumes (single
/// buffer slot 0).
pub fn vertex_buffer_layout(info : VertexLayoutInfo) -> @gpu.VertexBufferLayout {
  {
    array_stride: info.stride.to_uint64(),
    step_mode: info.step_mode,
    attributes: info.attribs.map(fn(a) {
      {
        format: a.format,
        offset: a.offset.to_uint64(),
        shader_location: a.shader_location,
      }
    }),
  }
}

///|
/// WGSL alignment of `layout` in `space` (upstream `d.alignmentOf`
/// equivalent), delegating to `schema.mbt`'s public `align_of`.
pub fn alignment_of(layout : Layout, space : AddressSpace) -> Int32 {
  align_of(layout, space)
}

///|
/// Size of `layout` packed back-to-back with no container padding —
/// a local mirror of `schema.mbt`'s private `packed_size_of`
/// (regular structs contribute their unrounded end offset via
/// `field_offsets` + last-field `size_of`; `Aligned` rounds up to
/// its effective alignment; `Sized` is `max(n, packed(inner))`;
/// everything else is `size_of`).
fn decl_packed_size(layout : Layout, space : AddressSpace) -> Int32 {
  packed_size_of(layout, space)
}

///|
/// Whether `layout` packs with no padding anywhere in `space`
/// (upstream `d.isContiguous` equivalent):
/// - all scalar and vector leaves (including `Vec3*`, whose
///   `size == trueSize` with no internal padding) are contiguous;
///   only `Mat3f` has 16-byte padded columns (`48 > 36`);
/// - `ArrayOf` is contiguous when its element is and the element
///   stride (`stride_of`) equals the packed element size (arrays of
///   `Vec3*` fail this because their stride rounds up to 16);
/// - `DisarrayOf`/`UnstructOf` are packed by construction, so they
///   are contiguous exactly when their elements/fields are;
/// - `StructOf` is contiguous when every field is, each field sits
///   at its packed prefix offset (`field_offsets` introduces no
///   padding), and the packed total reaches `size_of` (no trailing
///   round-up padding);
/// - `Aligned`/`Sized` defer to the inner layout plus their own
///   packed-vs-`size_of` agreement.
pub fn is_contiguous(layout : Layout, space : AddressSpace) -> Bool {
  match layout {
    F32 | I32 | U32 | Bool | F16 | U16 | AtomicU32 | AtomicI32 | RawBuffer(_) =>
      true
    Vec2f
    | Vec3f
    | Vec4f
    | Vec2i
    | Vec3i
    | Vec4i
    | Vec2u
    | Vec3u
    | Vec4u
    | Vec2h
    | Vec3h
    | Vec4h
    | Vec2b
    | Vec3b
    | Vec4b
    | AtomicVec2u
    | VertexPacked(_) => true
    Mat2f | Mat4f => true
    Mat3f => false
    ArrayOf(elem, count) =>
      if count <= 0 {
        true
      } else {
        is_contiguous(elem, space) &&
        stride_of(layout, space) == decl_packed_size(elem, space)
      }
    DisarrayOf(elem, count) =>
      if count <= 0 {
        true
      } else {
        is_contiguous(elem, space)
      }
    // Added for `RuntimeArrayOf` (schema wave): mirrors `ArrayOf`
    // without a count — contiguous when the element is and the
    // runtime stride leaves no inter-element gap.
    RuntimeArrayOf(elem) =>
      is_contiguous(elem, space) &&
      stride_of(layout, space) == decl_packed_size(elem, space)
    StructOf(_, fields) => {
      let offsets = field_offsets(fields, space)
      let mut expected = 0
      let mut ok = true
      for i in 0..<fields.length() {
        if offsets[i] != expected || !is_contiguous(fields[i].1, space) {
          ok = false
        }
        expected += decl_packed_size(fields[i].1, space)
      }
      ok && expected == size_of(layout, space)
    }
    UnstructOf(fields) => {
      let mut ok = true
      for (_, f) in fields {
        if !is_contiguous(f, space) {
          ok = false
        }
      }
      ok
    }
    Aligned(_, inner) =>
      is_contiguous(inner, space) &&
      decl_packed_size(inner, space) == size_of(layout, space)
    Sized(_, inner) =>
      is_contiguous(inner, space) &&
      decl_packed_size(inner, space) == size_of(layout, space)
  }
}

///|
/// Bytes from the start of `layout` until the first padding gap in
/// depth-first field order (upstream
/// `d.getLongestContiguousPrefix` equivalent, as defined here):
/// leaves report their packed size (`Vec3*` their component bytes,
/// `Mat3f` its first column's 12 bytes); arrays report the first
/// element's prefix when the element is not fully packed or the
/// element stride leaves a gap before the second element, else
/// `count * packed(elem)`; structs walk `field_offsets` against
/// packed prefixes and stop at the first offset gap or inner
/// prefix end; `UnstructOf` walks packed prefixes likewise.
pub fn longest_contiguous_prefix(
  layout : Layout,
  space : AddressSpace,
) -> Int32 {
  match layout {
    Mat3f => 12
    ArrayOf(elem, count) =>
      if count <= 0 {
        0
      } else {
        let packed_elem = decl_packed_size(elem, space)
        let prefix = longest_contiguous_prefix(elem, space)
        if prefix < packed_elem {
          prefix
        } else if stride_of(layout, space) != packed_elem {
          packed_elem
        } else {
          packed_elem * count
        }
      }
    DisarrayOf(elem, count) =>
      if count <= 0 {
        0
      } else {
        let packed_elem = decl_packed_size(elem, space)
        let prefix = longest_contiguous_prefix(elem, space)
        if prefix < packed_elem {
          prefix
        } else {
          packed_elem * count
        }
      }
    StructOf(_, fields) => {
      let offsets = field_offsets(fields, space)
      let mut expected = 0
      for i in 0..<fields.length() {
        if offsets[i] != expected {
          return expected
        }
        let packed_field = decl_packed_size(fields[i].1, space)
        let prefix = longest_contiguous_prefix(fields[i].1, space)
        if prefix < packed_field {
          return expected + prefix
        }
        expected += packed_field
      }
      expected
    }
    UnstructOf(fields) => {
      let mut expected = 0
      for (_, f) in fields {
        let packed_field = decl_packed_size(f, space)
        let prefix = longest_contiguous_prefix(f, space)
        if prefix < packed_field {
          return expected + prefix
        }
        expected += packed_field
      }
      expected
    }
    RuntimeArrayOf(elem) => longest_contiguous_prefix(elem, space)
    Aligned(_, inner) => longest_contiguous_prefix(inner, space)
    Sized(_, inner) => longest_contiguous_prefix(inner, space)
    _ => decl_packed_size(layout, space)
  }
}

///|
/// Read 4 little-endian bytes at `offset` as `UInt32`; aborts when
/// the range falls outside `bytes`.
fn decl_read_u32_at(bytes : Bytes, offset : Int32) -> UInt32 {
  if offset < 0 || offset + 4 > bytes.length() {
    abort(
      "TypeGpu declare unpack: cannot read 4 bytes at offset " +
      "\{offset} from a \{bytes.length()}-byte buffer",
    )
  }
  bytes[offset].to_uint() |
  (bytes[offset + 1].to_uint() << 8) |
  (bytes[offset + 2].to_uint() << 16) |
  (bytes[offset + 3].to_uint() << 24)
}

///|
/// Signed counterpart of `decl_read_u32_at`.
fn decl_read_i32_at(bytes : Bytes, offset : Int32) -> Int32 {
  decl_read_u32_at(bytes, offset).reinterpret_as_int()
}

///|
/// Read 2 little-endian bytes at `offset` as `UInt16` bits; aborts
/// when the range falls outside `bytes`.
fn decl_read_u16_at(bytes : Bytes, offset : Int32) -> UInt16 {
  if offset < 0 || offset + 2 > bytes.length() {
    abort(
      "TypeGpu declare unpack: cannot read 2 bytes at offset " +
      "\{offset} from a \{bytes.length()}-byte buffer",
    )
  }
  (bytes[offset].to_uint() | (bytes[offset + 1].to_uint() << 8)).to_uint16()
}

///|
/// `f32` at `offset` widened to `Double` (the `ScalarF`/`VecOf`
/// component carrier) — exact for every f32 value.
fn decl_read_f64_at(bytes : Bytes, offset : Int32) -> Double {
  Float::reinterpret_from_uint(decl_read_u32_at(bytes, offset)).to_double()
}

///|
/// Decode f16 bits to `Double` via exact f16->f32 widening
/// (subnormals normalized, infinities/NaN payloads preserved in the
/// widened f32 bit pattern).
fn decl_f16_bits_to_double(bits : UInt16) -> Double {
  let u = bits.to_uint()
  let sign = (u >> 15) & 1U
  let exp = ((u >> 10) & 0x1FU).reinterpret_as_int()
  let frac = u & 0x3FFU
  let bits32 : UInt32 = if exp == 31 {
    (sign << 31) | (0xFFU << 23) | (frac << 13)
  } else if exp == 0 {
    if frac == 0U {
      sign << 31
    } else {
      let mut e = -14
      let mut f = frac
      while (f & 0x400U) == 0U {
        f = f << 1
        e -= 1
      }
      (sign << 31) |
      ((e + 127).reinterpret_as_uint() << 23) |
      ((f & 0x3FFU) << 13)
    }
  } else {
    (sign << 31) | ((exp + 112).reinterpret_as_uint() << 23) | (frac << 13)
  }
  Float::reinterpret_from_uint(bits32).to_double()
}

///|
/// `n` consecutive f32 components at `offset` as a `VecOf`.
fn decl_read_vec_f(bytes : Bytes, offset : Int32, n : Int32) -> Value {
  let xs : Array[Double] = Array(capacity=n.max(0))
  for i in 0..<n {
    xs.push(decl_read_f64_at(bytes, offset + i * 4))
  }
  VecOf(xs)
}

///|
/// `n` consecutive i32 components at `offset` as a `VecOf` of
/// doubles (exact: f64 represents every i32).
fn decl_read_vec_i(bytes : Bytes, offset : Int32, n : Int32) -> Value {
  let xs : Array[Double] = Array(capacity=n.max(0))
  for i in 0..<n {
    xs.push(decl_read_i32_at(bytes, offset + i * 4).to_double())
  }
  VecOf(xs)
}

///|
/// `n` consecutive u32 components at `offset` as a `VecOf` of
/// doubles (exact: f64 represents every u32).
fn decl_read_vec_u(bytes : Bytes, offset : Int32, n : Int32) -> Value {
  let xs : Array[Double] = Array(capacity=n.max(0))
  for i in 0..<n {
    xs.push(decl_read_u32_at(bytes, offset + i * 4).to_double())
  }
  VecOf(xs)
}

///|
/// `n` consecutive f16 components at `offset` as a `VecOf` of
/// widened doubles.
fn decl_read_vec_h(bytes : Bytes, offset : Int32, n : Int32) -> Value {
  let xs : Array[Double] = Array(capacity=n.max(0))
  for i in 0..<n {
    xs.push(decl_f16_bits_to_double(decl_read_u16_at(bytes, offset + i * 2)))
  }
  VecOf(xs)
}

///|
fn decl_read_u8_at(bytes : Bytes, offset : Int32) -> Int32 {
  if offset < 0 || offset >= bytes.length() {
    abort(
      "TypeGpu declare unpack: cannot read 1 byte at offset " +
      "\{offset} from a \{bytes.length()}-byte buffer",
    )
  }
  bytes[offset].to_int()
}

///|
fn decl_read_s8_at(bytes : Bytes, offset : Int32) -> Int32 {
  let u = decl_read_u8_at(bytes, offset)
  if u >= 128 {
    u - 256
  } else {
    u
  }
}

///|
fn decl_read_i16_at(bytes : Bytes, offset : Int32) -> Int32 {
  let u = decl_read_u16_at(bytes, offset).to_int()
  if u >= 32768 {
    u - 65536
  } else {
    u
  }
}

///|
fn decl_unpack_vertex_packed(
  fmt : VertexPackedFormat,
  bytes : Bytes,
  offset : Int32,
) -> Value {
  let xs : Array[Double] = Array(capacity=fmt.component_count())
  match fmt {
    Unorm8x2 | Unorm8x4 =>
      for i in 0..<fmt.component_count() {
        xs.push(decl_read_u8_at(bytes, offset + i).to_double() / 255.0)
      }
    Snorm8x2 | Snorm8x4 =>
      for i in 0..<fmt.component_count() {
        let q = decl_read_s8_at(bytes, offset + i).to_double() / 127.0
        xs.push(if q < -1.0 { -1.0 } else { q })
      }
    Uint8x2 | Uint8x4 =>
      for i in 0..<fmt.component_count() {
        xs.push(decl_read_u8_at(bytes, offset + i).to_double())
      }
    Sint8x2 | Sint8x4 =>
      for i in 0..<fmt.component_count() {
        xs.push(decl_read_s8_at(bytes, offset + i).to_double())
      }
    Unorm16x2 | Unorm16x4 =>
      for i in 0..<fmt.component_count() {
        xs.push(
          decl_read_u16_at(bytes, offset + i * 2).to_int().to_double() / 65535.0,
        )
      }
    Snorm16x2 | Snorm16x4 =>
      for i in 0..<fmt.component_count() {
        let q = decl_read_i16_at(bytes, offset + i * 2).to_double() / 32767.0
        xs.push(if q < -1.0 { -1.0 } else { q })
      }
    Uint16x2 | Uint16x4 =>
      for i in 0..<fmt.component_count() {
        xs.push(decl_read_u16_at(bytes, offset + i * 2).to_int().to_double())
      }
    Sint16x2 | Sint16x4 =>
      for i in 0..<fmt.component_count() {
        xs.push(decl_read_i16_at(bytes, offset + i * 2).to_double())
      }
    Unorm10_10_10_2 => {
      let w = decl_read_u32_at(bytes, offset)
      xs.push((w & 0x3FFU).to_int64().to_double() / 1023.0)
      xs.push(((w >> 10) & 0x3FFU).to_int64().to_double() / 1023.0)
      xs.push(((w >> 20) & 0x3FFU).to_int64().to_double() / 1023.0)
      xs.push(((w >> 30) & 0x3U).to_int64().to_double() / 3.0)
    }
    Unorm8x4Bgra => {
      let b = decl_read_u8_at(bytes, offset).to_double() / 255.0
      let g = decl_read_u8_at(bytes, offset + 1).to_double() / 255.0
      let r = decl_read_u8_at(bytes, offset + 2).to_double() / 255.0
      let a = decl_read_u8_at(bytes, offset + 3).to_double() / 255.0
      xs.push(r)
      xs.push(g)
      xs.push(b)
      xs.push(a)
    }
  }
  VecOf(xs)
}

///|
fn decl_read_vec_b(bytes : Bytes, offset : Int32, n : Int32) -> Value {
  let xs : Array[Double] = Array(capacity=n.max(0))
  for i in 0..<n {
    xs.push(
      if decl_read_u32_at(bytes, offset + i * 4) != 0U {
        1.0
      } else {
        0.0
      },
    )
  }
  VecOf(xs)
}

///|
/// Read the value of `layout` at byte `offset` of `bytes` in
/// `space` (the inverse of `schema.pack_into`): struct fields at
/// `field_offsets`, array elements at `stride_of`, disarray elements
/// at their packed size, `Mat3f` columns at their 16-byte stride,
/// `Aligned`/`Sized` transparent to their inner layout. `F16`
/// reads back as raw `ScalarH` bits (exact for any payload);
/// `f16` vectors read back as widened `VecOf` doubles. Reading
/// past the end of `bytes` aborts.
fn decl_unpack_at(
  layout : Layout,
  space : AddressSpace,
  bytes : Bytes,
  offset : Int32,
) -> Value {
  match layout {
    F32 => ScalarF(decl_read_f64_at(bytes, offset))
    I32 | AtomicI32 => ScalarI(decl_read_i32_at(bytes, offset).to_int64())
    U32 | AtomicU32 => ScalarU(decl_read_u32_at(bytes, offset))
    U16 => ScalarU(decl_read_u16_at(bytes, offset).to_uint())
    Bool => ScalarB(decl_read_u32_at(bytes, offset) != 0U)
    F16 => ScalarH(decl_read_u16_at(bytes, offset))
    Vec2b => decl_read_vec_b(bytes, offset, 2)
    Vec3b => decl_read_vec_b(bytes, offset, 3)
    Vec4b => decl_read_vec_b(bytes, offset, 4)
    RawBuffer(n) => {
      let sz = n.max(0)
      let items : Array[Value] = Array(capacity=sz)
      for i in 0..<sz {
        items.push(
          ScalarU(decl_read_u8_at(bytes, offset + i).reinterpret_as_uint()),
        )
      }
      ElemsOf(items)
    }
    VertexPacked(fmt) => decl_unpack_vertex_packed(fmt, bytes, offset)
    Vec2f => decl_read_vec_f(bytes, offset, 2)
    Vec3f => decl_read_vec_f(bytes, offset, 3)
    Vec4f => decl_read_vec_f(bytes, offset, 4)
    Vec2i => decl_read_vec_i(bytes, offset, 2)
    Vec3i => decl_read_vec_i(bytes, offset, 3)
    Vec4i => decl_read_vec_i(bytes, offset, 4)
    Vec2u | AtomicVec2u => decl_read_vec_u(bytes, offset, 2)
    Vec3u => decl_read_vec_u(bytes, offset, 3)
    Vec4u => decl_read_vec_u(bytes, offset, 4)
    Vec2h => decl_read_vec_h(bytes, offset, 2)
    Vec3h => decl_read_vec_h(bytes, offset, 3)
    Vec4h => decl_read_vec_h(bytes, offset, 4)
    Mat2f => decl_read_vec_f(bytes, offset, 4)
    Mat3f => {
      let xs : Array[Double] = Array(capacity=9)
      for c in 0..<3 {
        let base = offset + c * 16
        xs.push(decl_read_f64_at(bytes, base))
        xs.push(decl_read_f64_at(bytes, base + 4))
        xs.push(decl_read_f64_at(bytes, base + 8))
      }
      VecOf(xs)
    }
    Mat4f => decl_read_vec_f(bytes, offset, 16)
    ArrayOf(elem, count) => {
      let stride = stride_of(layout, space)
      let items : Array[Value] = Array(capacity=count.max(0))
      for i in 0..<count.max(0) {
        items.push(decl_unpack_at(elem, space, bytes, offset + i * stride))
      }
      ElemsOf(items)
    }
    DisarrayOf(elem, count) => {
      let stride = decl_packed_size(elem, space)
      let items : Array[Value] = Array(capacity=count.max(0))
      for i in 0..<count.max(0) {
        items.push(decl_unpack_at(elem, space, bytes, offset + i * stride))
      }
      ElemsOf(items)
    }
    // Added for `RuntimeArrayOf` (schema wave): no count exists
    // in the layout, so the element count is inferred from the
    // remaining bytes — every element whose stride slot starts
    // inside `bytes` is read (the exact inverse of `pack`, which
    // pads each element to `stride_of`). This is only meaningful
    // for a trailing (or top-level) runtime array: a non-trailing
    // one would absorb the following fields' bytes, which WGSL
    // forbids anyway.
    RuntimeArrayOf(elem) => {
      let stride = stride_of(layout, space)
      let elem_size = size_of(elem, space)
      let remaining = bytes.length() - offset
      let count = if stride <= 0 || elem_size <= 0 || remaining < elem_size {
        0
      } else {
        let full = remaining / stride
        let rem = remaining % stride
        if rem >= elem_size {
          full + 1
        } else {
          full
        }
      }
      let items : Array[Value] = Array(capacity=count.max(0))
      for i in 0..<count {
        items.push(decl_unpack_at(elem, space, bytes, offset + i * stride))
      }
      ElemsOf(items)
    }
    StructOf(_, fields) => {
      let values : Array[Value] = Array(capacity=fields.length())
      let mut cursor = 0
      for i in 0..<fields.length() {
        let fty = fields[i].1
        let nested_struct = space == Uniform && is_struct_layout(fty)
        let base_a = align_of(fty, space)
        let a = if nested_struct { base_a.max(16) } else { base_a }
        cursor = round_up(cursor, a)
        values.push(decl_unpack_at(fty, space, bytes, offset + cursor))
        if i + 1 < fields.length() {
          let footprint = size_of(fty, space)
          cursor += if nested_struct {
            round_up(footprint, 16)
          } else {
            footprint
          }
        }
      }
      FieldsOf(values)
    }
    UnstructOf(fields) => {
      let values : Array[Value] = Array(capacity=fields.length())
      let mut cur = offset
      for (_, f) in fields {
        values.push(decl_unpack_at(f, space, bytes, cur))
        cur += decl_packed_size(f, space)
      }
      FieldsOf(values)
    }
    Aligned(_, inner) => decl_unpack_at(inner, space, bytes, offset)
    Sized(_, inner) => decl_unpack_at(inner, space, bytes, offset)
  }
}

///|
/// Inverse of `pack`: read a `layout` value from `bytes` in `space`
/// (upstream `readFromArrayBuffer` equivalent). Bytes beyond the
/// layout's size are ignored; padding bytes are skipped via
/// `field_offsets`/strides. Reading past the end of `bytes` aborts.
pub fn unpack(layout : Layout, space : AddressSpace, bytes : Bytes) -> Value {
  decl_unpack_at(layout, space, bytes, 0)
}

///|
/// Produce a zero-filled buffer of `buffer_size(layout, space)` with
/// the named top-level struct fields in `patch` written at their
/// `field_offsets` (upstream `patchArrayBuffer` equivalent, flat
/// form): only direct `StructOf` fields are addressable — nested
/// paths are not supported — an unknown field name aborts, a field
/// whose `size_of` footprint extends past the buffer aborts, and a
/// repeated name overwrites the earlier value. Unpatched fields and
/// all padding stay zero.
pub fn patch_bytes(
  layout : Layout,
  space : AddressSpace,
  patch : Array[(String, Value)],
) -> Bytes {
  match layout {
    StructOf(_, fields) => {
      let mut target = buffer_size(layout, space~)
      let all = @gpu.ByteWriter::new(capacity=target.max(64))
      let entries : Array[(Int32, Layout, Int32, Int32)] = Array(
        capacity=patch.length(),
      )
      for (name, value) in patch {
        let mut found = false
        let mut found_offset = 0
        let mut found_layout : Layout = F32
        let mut cursor = 0
        for i in 0..<fields.length() {
          let (fname, fty) = fields[i]
          let nested_struct = space == Uniform && is_struct_layout(fty)
          let base_a = align_of(fty, space)
          let a = if nested_struct { base_a.max(16) } else { base_a }
          cursor = round_up(cursor, a)
          if fname == name {
            found = true
            found_offset = cursor
            found_layout = fty
            break
          }
          let footprint = size_of(fty, space)
          cursor += if nested_struct {
            round_up(footprint, 16)
          } else {
            footprint
          }
        }
        if !found {
          abort(
            "TypeGpu declare patch_bytes: no field named \"\{name}\" " +
            "in struct layout",
          )
        }
        let start = all.length()
        pack_into(all, found_layout, value, space)
        pad_to(all, start + size_of(found_layout, space))
        let len = all.length() - start
        let end = found_offset + len
        if end > target {
          target = end
        }
        entries.push((found_offset, found_layout, start, len))
      }
      let view = all.bytes_view()
      let out = FixedArray::make(target, b'\x00')
      for entry in entries {
        let (off, flayout, start, len) = entry
        let footprint = if is_runtime_array_layout(flayout) {
          len
        } else {
          size_of(flayout, space).min(len)
        }
        for j in 0..<footprint {
          out[off + j] = view[start + j]
        }
      }
      out.unsafe_reinterpret_as_bytes()
    }
    _ =>
      abort(
        "TypeGpu declare patch_bytes: layout must be StructOf " +
        "(named top-level fields only; nested paths are not supported)",
      )
  }
}

///|
/// One minimal byte-range write produced by `patch_ranges`.
#derive(Eq, Debug)
pub(all) struct PatchWrite {
  offset : Int32
  data : Bytes
}

///|
fn unwrap_layout_decorators(layout : Layout) -> Layout {
  let mut cur = layout
  for ;; {
    match cur {
      Aligned(_, inner) | Sized(_, inner) => cur = inner
      _ => return cur
    }
  }
}

///|
fn parse_patch_index(s : String) -> Int32 {
  if s.is_empty() {
    abort("TypeGpu declare patch_ranges: empty index '[]' in path")
  }
  let mut v = 0
  for c in s {
    if !c.is_numeric() {
      abort("TypeGpu declare patch_ranges: non-numeric index '[\{s}]' in path")
    }
    v = v * 10 + (c.to_int() - '0'.to_int())
  }
  v
}

///|
fn resolve_patch_field(
  layout : Layout,
  space : AddressSpace,
  fname : String,
) -> (Int32, Layout, Bool) {
  let inner = unwrap_layout_decorators(layout)
  match inner {
    StructOf(_, fields) => {
      let mut cursor = 0
      for i in 0..<fields.length() {
        let (n, fty) = fields[i]
        let nested_struct = space == Uniform && is_struct_layout(fty)
        let base_a = align_of(fty, space)
        let a = if nested_struct { base_a.max(16) } else { base_a }
        cursor = round_up(cursor, a)
        if n == fname {
          return (cursor, fty, false)
        }
        let footprint = size_of(fty, space)
        cursor += if nested_struct {
          round_up(footprint, 16)
        } else {
          footprint
        }
      }
      abort(
        "TypeGpu declare patch_ranges: no field named '\{fname}' in StructOf",
      )
    }
    UnstructOf(fields) => {
      let mut cursor = 0
      for item in fields {
        let (n, fty) = item
        if n == fname {
          return (cursor, fty, true)
        }
        cursor += decl_packed_size(fty, space)
      }
      abort(
        "TypeGpu declare patch_ranges: no field named '\{fname}' in UnstructOf",
      )
    }
    _ =>
      abort(
        "TypeGpu declare patch_ranges: cannot access field '.\{fname}' on non-struct layout",
      )
  }
}

///|
fn resolve_patch_index(
  layout : Layout,
  space : AddressSpace,
  idx : Int32,
) -> (Int32, Layout, Bool) {
  let inner = unwrap_layout_decorators(layout)
  match inner {
    ArrayOf(elem, count) => {
      if idx < 0 || idx >= count {
        abort(
          "TypeGpu declare patch_ranges: index \{idx} out of bounds (count=\{count})",
        )
      }
      (idx * stride_of(inner, space), elem, false)
    }
    RuntimeArrayOf(elem) => {
      if idx < 0 {
        abort("TypeGpu declare patch_ranges: negative index \{idx}")
      }
      (idx * stride_of(inner, space), elem, false)
    }
    DisarrayOf(elem, count) => {
      if idx < 0 || idx >= count {
        abort(
          "TypeGpu declare patch_ranges: index \{idx} out of bounds (count=\{count})",
        )
      }
      (idx * decl_packed_size(elem, space), elem, true)
    }
    _ =>
      abort(
        "TypeGpu declare patch_ranges: cannot index [\{idx}] on non-array layout",
      )
  }
}

///|
fn resolve_patch_path(
  root : Layout,
  space : AddressSpace,
  path : String,
) -> (Int32, Layout, Bool) {
  if path.is_empty() {
    return (0, root, false)
  }
  let mut cur_layout = root
  let mut cur_offset = 0
  let mut is_packed = false
  for seg_view in path.split(".") {
    let seg = seg_view.to_owned()
    if seg.is_empty() {
      abort("TypeGpu declare patch_ranges: empty segment in path '\{path}'")
    }
    let len = seg.length()
    let mut pos = 0
    while pos < len && seg.code_unit_at(pos) != 0x5B {
      pos += 1
    }
    if pos > 0 {
      let fname = seg.clamped_view(start=0, end=pos).to_owned()
      let (step_off, next_layout, step_packed) = resolve_patch_field(
        cur_layout, space, fname,
      )
      cur_offset += step_off
      cur_layout = next_layout
      is_packed = step_packed
    }
    while pos < len {
      if seg.code_unit_at(pos) != 0x5B {
        abort(
          "TypeGpu declare patch_ranges: expected '[' in segment '\{seg}' of path '\{path}'",
        )
      }
      let close = match seg.clamped_view(start=pos + 1).find("]") {
        Some(rel) => pos + 1 + rel
        None =>
          abort(
            "TypeGpu declare patch_ranges: missing ']' in segment '\{seg}' of path '\{path}'",
          )
      }
      let idx_str = seg.clamped_view(start=pos + 1, end=close).to_owned()
      let idx = parse_patch_index(idx_str)
      let (step_off, next_layout, step_packed) = resolve_patch_index(
        cur_layout, space, idx,
      )
      cur_offset += step_off
      cur_layout = next_layout
      is_packed = step_packed
      pos = close + 1
    }
  }
  (cur_offset, cur_layout, is_packed)
}

///|
/// Resolve dotted/indexed field paths (`"cam.pos"`, `"items[2].tint"`, `"[3].w"`)
/// into minimal merged non-overlapping `(offset, Bytes)` writes in ascending
/// offset order. When patches overlap, later entries in `patches` win.
pub fn patch_ranges(
  layout : Layout,
  space : AddressSpace,
  patches : ArrayView[(String, Value)],
) -> Array[PatchWrite] {
  if patches.is_empty() {
    return []
  }
  let raw : Array[(Int32, Bytes, Int32)] = Array(capacity=patches.length())
  for i in 0..<patches.length() {
    let (path, value) = patches[i]
    let (offset, target_layout, is_packed) = resolve_patch_path(
      layout, space, path,
    )
    let writer = @gpu.ByteWriter::new(
      capacity=pack_capacity_hint(target_layout, value, space).max(16),
    )
    pack_into(writer, target_layout, value, space)
    if !is_runtime_array_layout(target_layout) {
      let target_sz = if is_packed {
        decl_packed_size(target_layout, space)
      } else {
        size_of(target_layout, space)
      }
      pad_to(writer, target_sz)
    }
    let bytes = writer.bytes_view().to_owned()
    if !bytes.is_empty() {
      raw.push((offset, bytes, i))
    }
  }
  if raw.is_empty() {
    return []
  }
  raw.sort_by(fn(a, b) { if a.0 != b.0 { a.0 - b.0 } else { a.2 - b.2 } })
  let out : Array[PatchWrite] = []
  let mut g_start = 0
  let mut group_start_off = raw[0].0
  let mut group_end_off = raw[0].0 + raw[0].1.length()
  let emit_group = fn(lo : Int32, hi : Int32, s_off : Int32, e_off : Int32) {
    let group_items : Array[(Int32, Bytes, Int32)] = Array(capacity=hi - lo)
    for k in lo..<hi {
      group_items.push(raw[k])
    }
    group_items.sort_by(fn(a, b) { a.2 - b.2 })
    let len = e_off - s_off
    let buf = FixedArray::make(len, b'\x00')
    for item in group_items {
      let base = item.0 - s_off
      let b = item.1
      for j in 0..<b.length() {
        buf[base + j] = b[j]
      }
    }
    out.push({ offset: s_off, data: buf.unsafe_reinterpret_as_bytes(), })
  }
  for idx in 1..<raw.length() {
    let item = raw[idx]
    let item_start = item.0
    let item_end = item_start + item.1.length()
    if item_start <= group_end_off {
      if item_end > group_end_off {
        group_end_off = item_end
      }
    } else {
      emit_group(g_start, idx, group_start_off, group_end_off)
      g_start = idx
      group_start_off = item_start
      group_end_off = item_end
    }
  }
  emit_group(g_start, raw.length(), group_start_off, group_end_off)
  out
}
