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
    StructOf(_, fields) => wgsl_struct(StructOf(name, fields))
    _ => wgsl_struct(layout)
  }
}

///|
/// Byte size of a declared buffer for `layout` in `space`: the WGSL
/// `size_of`, raised to the WebGPU minimum for the space (16 bytes
/// uniform, 4 bytes storage).
pub fn buffer_size(
  layout : Layout,
  space~ : AddressSpace = Uniform,
) -> Int32 {
  let n = size_of(layout, space)
  match space {
    Uniform => n.max(16)
    Storage => n.max(4)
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
  let packed = pack(layout, value, space=space)
  let target = buffer_size(layout, space=space)
  let cur = packed.length()
  if cur >= target {
    packed
  } else {
    Bytes::makei(target, fn(i) {
      if i < cur { packed[i] } else { b'\x00' }
    })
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
    label=label,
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
    label=label,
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
  let bytes = buffer_bytes(layout, value, space=space)
  buffer.write(bytes[:])
}

///|
/// One declared bind-group entry: the resource to bind at a binding
/// index, plus (for buffers) the layout its bind-group-layout entry
/// is derived from.
pub(all) enum DeclaredBinding {
  UniformBuffer(@gpu.GpuBuffer, Layout)
  StorageBuffer(@gpu.GpuBuffer, Layout)
  TextureView(@gpu.GpuTextureView)
  Sampler(@gpu.GpuSampler)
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
  visibility~ : UInt32 =
    @gpu.SHADER_STAGE_VERTEX | @gpu.SHADER_STAGE_FRAGMENT,
  label~ : String = "",
) -> (@gpu.GpuBindGroupLayout, @gpu.GpuBindGroup) raise @gpu.GpuError {
  let layout_entries : Array[@gpu.BindGroupLayoutEntry] = []
  let group_entries : Array[@gpu.BindGroupEntry] = []
  for (binding, decl) in entries {
    match decl {
      UniformBuffer(buf, layout) => {
        layout_entries.push({
          binding,
          visibility,
          layout: @gpu.BindingLayout::Buffer(
            @gpu.BufferBindingType::Uniform,
          ),
          has_dynamic_offset: false,
          min_binding_size: Some(
            buffer_size(layout, space=Uniform).to_uint64(),
          ),
        })
        group_entries.push({ binding, resource: buf.as_binding(), })
      }
      StorageBuffer(buf, layout) => {
        layout_entries.push({
          binding,
          visibility,
          layout: @gpu.BindingLayout::Buffer(
            @gpu.BufferBindingType::Storage,
          ),
          has_dynamic_offset: false,
          min_binding_size: Some(
            buffer_size(layout, space=Storage).to_uint64(),
          ),
        })
        group_entries.push({ binding, resource: buf.as_binding(), })
      }
      TextureView(view) => {
        layout_entries.push({
          binding,
          visibility,
          layout: @gpu.BindingLayout::Texture(
            sample_type=@gpu.TextureSampleType::Float,
            view_dimension=@gpu.TextureViewDimension::D2,
            multisampled=false,
          ),
          has_dynamic_offset: false,
          min_binding_size: None,
        })
        group_entries.push({ binding, resource: view.as_binding(), })
      }
      Sampler(sampler) => {
        layout_entries.push({
          binding,
          visibility,
          layout: @gpu.BindingLayout::Sampler(
            @gpu.SamplerBindingType::Filtering,
          ),
          has_dynamic_offset: false,
          min_binding_size: None,
        })
        group_entries.push({ binding, resource: sampler.as_binding(), })
      }
    }
  }
  let bgl = device.create_bind_group_layout(layout_entries[:], label=label)
  let bg = device.create_bind_group(bgl, group_entries[:], label=label)
  (bgl, bg)
}

///|
/// Build a pipeline layout from already-created bind group layouts.
pub fn declare_pipeline_layout(
  device : @gpu.GpuDevice,
  layouts : Array[@gpu.GpuBindGroupLayout],
  label~ : String = "",
) -> @gpu.GpuPipelineLayout raise @gpu.GpuError {
  device.create_pipeline_layout(layouts[:], label=label)
}
