///|
/// High-level typed runtime handles over `Root`: `TypedBuffer`, `TypedTexture`,
/// `ComputePipelineHandle`, `GuardedComputePipeline`, `RenderPipelineHandle`,
/// `TimestampQuerySet`, and `Slot`/`Lazy` WGSL specialization helpers.

///|
/// Host external override resolved from a fixed value, `Slot`, or `Lazy` cell.
pub(all) enum ExternalSlot {
  Fixed(String, External)
  FromSlot(String, Slot[External])
  FromLazy(String, Lazy[External])
}

///|
/// Resolve a single `ExternalSlot` into its current `(name, External)` pair.
pub fn ExternalSlot::resolve(self : ExternalSlot) -> (String, External) {
  match self {
    Fixed(name, ext) => (name, ext)
    FromSlot(name, slot) => (name, slot.get())
    FromLazy(name, lz) => (name, lz.get())
  }
}

///|
/// Resolve a slice of `ExternalSlot` values into concrete `(name, External)` pairs.
pub fn resolve_external_slots(
  slots : ArrayView[ExternalSlot],
) -> Array[(String, External)] {
  let out : Array[(String, External)] = Array(capacity=slots.length())
  for s in slots {
    out.push(s.resolve())
  }
  out
}

///|
/// Return a copy of `self` with `overrides` merged into its `externals` map
/// (and propagated recursively to transitive `deps`). Does not mutate `self`.
pub fn GpuFn::with_externals(
  self : GpuFn,
  overrides : ArrayView[(String, External)],
) -> GpuFn {
  if overrides.is_empty() {
    return self
  }
  let merged : Map[String, External] = Map(
    [],
    capacity=self.externals.length() + overrides.length(),
  )
  for k, v in self.externals {
    merged[k] = v
  }
  for item in overrides {
    merged[item.0] = item.1
  }
  let next_deps : Array[GpuFn] = Array(capacity=self.deps.length())
  for d in self.deps {
    next_deps.push(d.with_externals(overrides))
  }
  { ..self, externals: merged, deps: next_deps, }
}

///|
/// Lower `fns` via `resolve_module` after applying host `slots` overrides to each
/// entry and its transitive `deps`.
pub fn Root::resolve_module(
  self : Root,
  fns : ArrayView[GpuFn],
  slots~ : ArrayView[(String, External)] = [],
) -> String {
  ignore(self)
  if slots.is_empty() {
    resolve_module(fns)
  } else {
    let specialized : Array[GpuFn] = Array(capacity=fns.length())
    for f in fns {
      specialized.push(f.with_externals(slots))
    }
    resolve_module(specialized[:])
  }
}

///|
/// Align byte size up to 4 bytes with a 4-byte minimum (WebGPU `writeBuffer`
/// and buffer-size granularity).
fn align4_min4(n : Int32) -> Int32 {
  round_up(n.max(4), 4)
}

///|
/// Zero-pad `bytes` up to `target_len`.
fn pad_bytes_to(bytes : Bytes, target_len : Int32) -> Bytes {
  if bytes.length() >= target_len {
    bytes
  } else {
    let out = FixedArray::make(target_len, b'\x00')
    for i in 0..<bytes.length() {
      out[i] = bytes[i]
    }
    out.unsafe_reinterpret_as_bytes()
  }
}

///|
/// Decode `UInt64` little-endian at byte `offset`.
fn read_u64_le(bytes : Bytes, offset : Int32) -> UInt64 {
  let mut acc = 0UL
  for i in 0..<8 {
    acc = acc | (bytes[offset + i].to_uint64() << (i * 8))
  }
  acc
}

///|
/// Write `UInt64` as 4-byte-aligned vector-u32 components helper: ceiling division.
fn ceil_div_u32(n : UInt32, d : UInt32) -> UInt32 {
  if n == 0U {
    return 0U
  }
  let dd = if d == 0U { 1U } else { d }
  (n - 1U) / dd + 1U
}

// ---------------------------------------------------------------------------
// TypedBuffer
// ---------------------------------------------------------------------------

///|
/// Schema-typed GPU buffer registered on a `Root`, supporting typed full writes,
/// nested sparse `patch` writes, readback unpacking, and vertex layout derivation.
pub struct TypedBuffer {
  raw : @gpu.GpuBuffer
  layout : Layout
  space : AddressSpace
  device : @gpu.GpuDevice
  priv mut byte_len : Int32
}

///|
fn packed_len_for_buffer(
  layout : Layout,
  initial : Value?,
  space : AddressSpace,
  fn_name : String,
) -> Bytes {
  match initial {
    Some(v) => pack(layout, v, space~)
    None => {
      let sz = size_of(layout, space)
      if sz <= 0 {
        abort(
          "TypeGpu \{fn_name}: runtime-sized or 0-byte layout requires explicit initial value",
        )
      }
      Bytes::make(sz, b'\x00')
    }
  }
}

///|
/// Create a `TypedBuffer` from `layout` and `usages`, automatically tracked on
/// `self`. `space` is inferred from `usages` (`Uniform` when `BUFFER_USAGE_UNIFORM`
/// is set without `BUFFER_USAGE_STORAGE`, otherwise `Storage`).
pub fn Root::typed_buffer(
  self : Root,
  layout : Layout,
  initial~ : Value? = None,
  usages~ : UInt32,
  label~ : String = "",
) -> TypedBuffer raise @gpu.GpuError {
  self.ensure_live("typed buffer")
  if (usages & (@gpu.BUFFER_USAGE_MAP_READ | @gpu.BUFFER_USAGE_MAP_WRITE)) != 0U {
    abort(
      "TypeGpu typed_buffer: MAP_READ/MAP_WRITE usages are incompatible with write_buffer/staging readback; omit map flags (read() uses COPY_SRC)",
    )
  }
  let space = space_for_usages(usages)
  let init_bytes = packed_len_for_buffer(layout, initial, space, "typed_buffer")
  let aligned_sz = align4_min4(init_bytes.length())
  let padded = pad_bytes_to(init_bytes, aligned_sz)
  let raw = self.buffer(
    size=aligned_sz.to_uint64(),
    usage=usages | @gpu.BUFFER_USAGE_COPY_DST | @gpu.BUFFER_USAGE_COPY_SRC,
    label~,
  )
  self.device.write_buffer(raw, padded[:])
  { raw, layout, space, device: self.device, byte_len: init_bytes.length(), }
}

///|
/// Create a `TypedBuffer` configured for uniform reads (`UNIFORM | COPY_DST | COPY_SRC`).
pub fn Root::typed_uniform(
  self : Root,
  layout : Layout,
  initial~ : Value? = None,
  label~ : String = "",
) -> TypedBuffer raise @gpu.GpuError {
  self.typed_buffer(layout, initial~, usages=@gpu.BUFFER_USAGE_UNIFORM, label~)
}

///|
/// Create a `TypedBuffer` configured for storage access. When `readable` is
/// `false`, `BUFFER_USAGE_COPY_SRC` is omitted so the buffer cannot be read back
/// or sub-word read-modify-write patched.
pub fn Root::typed_storage(
  self : Root,
  layout : Layout,
  initial~ : Value? = None,
  readable~ : Bool = true,
  label~ : String = "",
) -> TypedBuffer raise @gpu.GpuError {
  self.ensure_live("typed storage buffer")
  let space : AddressSpace = Storage
  let init_bytes = packed_len_for_buffer(
    layout, initial, space, "typed_storage",
  )
  let aligned_sz = align4_min4(init_bytes.length())
  let padded = pad_bytes_to(init_bytes, aligned_sz)
  let base_usage = @gpu.BUFFER_USAGE_STORAGE | @gpu.BUFFER_USAGE_COPY_DST
  let usage = if readable {
    base_usage | @gpu.BUFFER_USAGE_COPY_SRC
  } else {
    base_usage
  }
  let raw = self.buffer(size=aligned_sz.to_uint64(), usage~, label~)
  self.device.write_buffer(raw, padded[:])
  { raw, layout, space, device: self.device, byte_len: init_bytes.length(), }
}

///|
/// Pack and upload a full replacement value into `self`, zero-padding to 4B.
pub fn TypedBuffer::write(
  self : TypedBuffer,
  value : Value,
) -> Unit raise @gpu.GpuError {
  let packed = pack(self.layout, value, space=self.space)
  let aligned_sz = align4_min4(packed.length())
  let padded = pad_bytes_to(packed, aligned_sz)
  if padded.length().to_uint64() > self.raw.size() {
    abort(
      "TypeGpu TypedBuffer::write: packed size \{padded.length()} exceeds buffer size \{self.raw.size()}",
    )
  }
  self.device.write_buffer(self.raw, padded[:])
  self.byte_len = packed.length()
}

///|
/// Apply minimal sparse field/element patches (`"cam.pos"`, `"items[2].tint"`)
/// on `self` without overwriting sibling GPU-written fields. Misaligned
/// sub-word ranges widen to 4-byte boundaries via `raw.read(...)` (requires
/// `BUFFER_USAGE_COPY_SRC`).
pub fn TypedBuffer::patch(
  self : TypedBuffer,
  patches : ArrayView[(String, Value)],
) -> Unit raise @gpu.GpuError {
  let writes = patch_ranges(self.layout, self.space, patches)
  for w in writes {
    let off = w.offset
    let len = w.data.length()
    if (off + len).to_uint64() > self.raw.size() {
      abort(
        "TypeGpu TypedBuffer::patch: range \{off}..+\{len} exceeds buffer size \{self.raw.size()}",
      )
    }
    if off % 4 == 0 && len % 4 == 0 {
      self.device.write_buffer(self.raw, w.data[:], offset=off.to_uint64())
    } else {
      if (self.raw.usage() & @gpu.BUFFER_USAGE_COPY_SRC) == 0U {
        abort(
          "TypeGpu TypedBuffer::patch: misaligned range \{off}..+\{len} requires BUFFER_USAGE_COPY_SRC",
        )
      }
      let a_start = off - off % 4
      let mut a_end = round_up(off + len, 4)
      let buf_sz = self.raw.size().to_int()
      if a_end > buf_sz {
        a_end = buf_sz
      }
      let window = self.raw.read(
        offset=a_start.to_uint64(),
        size=(a_end - a_start).to_uint64(),
      )
      let merged = FixedArray::make(window.length(), b'\x00')
      for i in 0..<window.length() {
        merged[i] = window[i]
      }
      let rel = off - a_start
      for i in 0..<len {
        merged[rel + i] = w.data[i]
      }
      let bytes = merged.unsafe_reinterpret_as_bytes()
      self.device.write_buffer(self.raw, bytes[:], offset=a_start.to_uint64())
    }
  }
}

///|
/// Read back buffer contents and unpack according to `self.layout` and `self.space`.
pub fn TypedBuffer::read(self : TypedBuffer) -> Value raise @gpu.GpuError {
  if (
      self.raw.usage() &
      (@gpu.BUFFER_USAGE_COPY_SRC | @gpu.BUFFER_USAGE_MAP_READ)
    ) ==
    0U {
    abort(
      "TypeGpu TypedBuffer::read: buffer needs BUFFER_USAGE_COPY_SRC or BUFFER_USAGE_MAP_READ",
    )
  }
  let read_sz = align4_min4(self.byte_len).to_uint64().min(self.raw.size())
  let bytes = self.raw.read(size=read_sz)
  let logical = if self.byte_len > 0 && self.byte_len < bytes.length() {
    bytes[:self.byte_len].to_owned()
  } else {
    bytes
  }
  unpack(self.layout, self.space, logical)
}

///|
/// Whole-buffer binding resource for bind group assembly.
pub fn TypedBuffer::as_binding(self : TypedBuffer) -> @gpu.BindingResource {
  self.raw.as_binding()
}

///|
/// Byte-slice binding resource for bind group assembly.
pub fn TypedBuffer::as_slice(
  self : TypedBuffer,
  offset~ : UInt64,
  size~ : UInt64,
) -> @gpu.BindingResource {
  self.raw.as_binding(offset~, size~)
}

///|
fn check_vertex_struct_fields(
  fields : Array[(String, Layout)],
  space : AddressSpace,
  base_location : Int32,
  buffer_slot : UInt32,
) -> Unit {
  let aligned_offs = field_offsets(fields, space)
  let packed = vertex_layout_for(
    StructOf("", fields),
    base_location~,
    buffer_slot~,
  )
  let packed_offs = field_offsets(fields, Storage)
  let _ = packed_offs
  // Each field's first packed attrib starts at cumulative packed size; verify
  // that no StructOf alignment padding shifts any field vs packed vertex layout.
  let mut packed_cursor = 0
  let mut attrib_idx = 0
  for i in 0..<fields.length() {
    if attrib_idx < packed.attribs.length() {
      let aoff = packed.attribs[attrib_idx].offset.reinterpret_as_int()
      if aligned_offs[i] != aoff || aligned_offs[i] != packed_cursor {
        abort(
          "TypeGpu TypedBuffer::vertex_layout: StructOf field '\{fields[i].0}' has alignment offset \{aligned_offs[i]} != packed vertex offset \{aoff}; use DisarrayOf(UnstructOf(...), count)",
        )
      }
      // Advance attribute index past all attribs emitted by fields[i].1.
      let field_info = vertex_layout_for(fields[i].1)
      attrib_idx += field_info.attribs.length()
      packed_cursor += field_info.stride.reinterpret_as_int()
    }
  }
}

///|
/// Derive a packed `VertexLayoutInfo` for this buffer's `Layout`. Aborts if a
/// padded `ArrayOf`/`DisarrayOf` or padded `StructOf` stride/field offsets disagree
/// with packed vertex layout (use `DisarrayOf(UnstructOf(...), count)` instead).
pub fn TypedBuffer::vertex_layout(
  self : TypedBuffer,
  buffer_slot~ : UInt32 = 0U,
  step_mode~ : @gpu.VertexStepMode = @gpu.VertexStepMode::Vertex,
  base_location~ : Int32 = 0,
) -> VertexLayoutInfo {
  let info = vertex_layout_for(
    self.layout,
    step_mode~,
    base_location~,
    buffer_slot~,
  )
  match unwrap_layout_decorators(self.layout) {
    ArrayOf(inner, _) => {
      let buf_stride = stride_of(self.layout, self.space).reinterpret_as_uint()
      if info.stride != buf_stride {
        abort(
          "TypeGpu TypedBuffer::vertex_layout: ArrayOf buffer stride (\{buf_stride}) differs from packed vertex stride (\{info.stride}); use DisarrayOf(UnstructOf(...), count)",
        )
      }
      match unwrap_layout_decorators(inner) {
        StructOf(_, fields) =>
          check_vertex_struct_fields(
            fields,
            self.space,
            base_location,
            buffer_slot,
          )
        _ => ()
      }
    }
    DisarrayOf(inner, _) => {
      let elem_unwrapped = unwrap_layout_decorators(inner)
      match elem_unwrapped {
        StructOf(_, fields) => {
          let buf_stride = packed_size_of(inner, self.space).reinterpret_as_uint()
          if info.stride != buf_stride {
            abort(
              "TypeGpu TypedBuffer::vertex_layout: DisarrayOf(StructOf) buffer stride (\{buf_stride}) differs from packed vertex stride (\{info.stride}); use DisarrayOf(UnstructOf(...), count)",
            )
          }
          check_vertex_struct_fields(
            fields,
            self.space,
            base_location,
            buffer_slot,
          )
        }
        _ => {
          let buf_stride = packed_size_of(inner, self.space).reinterpret_as_uint()
          if info.stride != buf_stride {
            abort(
              "TypeGpu TypedBuffer::vertex_layout: DisarrayOf element byte size (\{buf_stride}) differs from packed vertex stride (\{info.stride})",
            )
          }
        }
      }
    }
    StructOf(_, fields) =>
      check_vertex_struct_fields(fields, self.space, base_location, buffer_slot)
    _ => ()
  }
  info
}

// ---------------------------------------------------------------------------
// TypedTexture
// ---------------------------------------------------------------------------

///|
/// Dimension- and format-aware GPU texture handle tracked on a `Root`, with
/// view creation, uploads, render-pass clears, and mipmap generation.
pub struct TypedTexture {
  raw : @gpu.GpuTexture
  width : Int32
  height : Int32
  format : @gpu.TextureFormat
  mip_level_count : Int32
  sample_count : Int32
  dimension : @gpu.TextureDimension
  root : Root
}

///|
/// Create a `TypedTexture` tracked by `self` (wraps `Root::texture2`).
pub fn Root::typed_texture(
  self : Root,
  width : Int32,
  height : Int32,
  format : @gpu.TextureFormat,
  usages~ : UInt32 = @gpu.TEXTURE_USAGE_TEXTURE_BINDING |
    @gpu.TEXTURE_USAGE_COPY_DST,
  mip_level_count~ : Int32 = 1,
  sample_count~ : Int32 = 1,
  dimension~ : @gpu.TextureDimension = @gpu.TextureDimension::D2,
  label~ : String = "",
) -> TypedTexture raise @gpu.GpuError {
  self.ensure_live("typed texture")
  let w = width.max(1)
  let h = height.max(1)
  let mips = mip_level_count.max(1)
  let samples = sample_count.max(1)
  let raw = self.texture2(
    w,
    h,
    format,
    usages~,
    mip_level_count=mips,
    sample_count=samples,
    dimension~,
    label~,
  )
  {
    raw,
    width: w,
    height: h,
    format,
    mip_level_count: mips,
    sample_count: samples,
    dimension,
    root: self,
  }
}

///|
/// Create and register a subresource `@gpu.GpuTextureView` of `self`.
pub fn TypedTexture::view(
  self : TypedTexture,
  aspect~ : @gpu.TextureAspect = @gpu.TextureAspect::All,
  base_mip_level~ : Int32 = 0,
  mip_level_count~ : Int32? = None,
  base_array_layer~ : Int32 = 0,
  array_layer_count~ : Int32? = None,
  format~ : @gpu.TextureFormat? = None,
  dimension~ : @gpu.TextureViewDimension? = None,
  label~ : String = "",
) -> @gpu.GpuTextureView raise @gpu.GpuError {
  self.root.ensure_live("typed texture view")
  let desc : @gpu.TextureViewDescriptor = {
    label: if label.is_empty() {
      None
    } else {
      Some(label)
    },
    format,
    dimension,
    aspect,
    base_mip_level: base_mip_level.max(0).reinterpret_as_uint(),
    mip_level_count: mip_level_count.map(n => n.max(1).reinterpret_as_uint()),
    base_array_layer: base_array_layer.max(0).reinterpret_as_uint(),
    array_layer_count: array_layer_count.map(n => n.max(1).reinterpret_as_uint()),
  }
  let v = self.raw.create_view(desc~)
  self.root.register(TextureView(v))
  v
}

///|
/// Upload pixel `data` into `mip_level` of `self`, validating byte length
/// against `bytes_per_row * rows_per_image`.
pub fn TypedTexture::write(
  self : TypedTexture,
  data : Bytes,
  bytes_per_row~ : UInt32,
  rows_per_image~ : Int32 = 0,
  mip_level~ : Int32 = 0,
) -> Unit raise @gpu.GpuError {
  if mip_level < 0 || mip_level >= self.mip_level_count {
    abort(
      "TypeGpu TypedTexture::write: mip_level \{mip_level} out of bounds (count=\{self.mip_level_count})",
    )
  }
  let lw = (self.width >> mip_level).max(1)
  let lh = (self.height >> mip_level).max(1)
  if rows_per_image > 0 && rows_per_image < lh {
    abort(
      "TypeGpu TypedTexture::write: rows_per_image \{rows_per_image} is less than mip height \{lh}",
    )
  }
  let rows = if rows_per_image > 0 { rows_per_image } else { lh }
  let need = bytes_per_row.reinterpret_as_int() * rows
  if data.length() < need {
    abort(
      "TypeGpu TypedTexture::write: expected at least \{need} bytes for \{lw}x\{lh}, got \{data.length()}",
    )
  }
  self.root.device.write_texture(
    self.raw,
    data[:],
    bytes_per_row~,
    width=lw.reinterpret_as_uint(),
    height=lh.reinterpret_as_uint(),
    mip_level=mip_level.reinterpret_as_uint(),
  )
}

///|
/// Clear `mip_level` of `self` to `color` via a render pass (requires
/// `TEXTURE_USAGE_RENDER_ATTACHMENT`).
pub fn TypedTexture::clear(
  self : TypedTexture,
  color~ : @gpu.Color = { r: 0.0, g: 0.0, b: 0.0, a: 0.0, },
  mip_level~ : Int32 = 0,
) -> Unit raise @gpu.GpuError {
  if self.dimension != @gpu.TextureDimension::D2 {
    abort(
      "TypeGpu TypedTexture::clear: only D2 textures are supported by single-pass clear",
    )
  }
  if (self.raw.usage() & @gpu.TEXTURE_USAGE_RENDER_ATTACHMENT) == 0U {
    abort(
      "TypeGpu TypedTexture::clear: texture requires TEXTURE_USAGE_RENDER_ATTACHMENT",
    )
  }
  if mip_level < 0 || mip_level >= self.mip_level_count {
    abort(
      "TypeGpu TypedTexture::clear: mip_level \{mip_level} out of bounds (count=\{self.mip_level_count})",
    )
  }
  let view_desc : @gpu.TextureViewDescriptor = {
    label: None,
    format: None,
    dimension: Some(@gpu.TextureViewDimension::D2),
    aspect: @gpu.TextureAspect::All,
    base_mip_level: mip_level.reinterpret_as_uint(),
    mip_level_count: Some(1U),
    base_array_layer: 0U,
    array_layer_count: Some(1U),
  }
  let v = self.raw.create_view(desc=view_desc)
  defer v.release()
  let enc = self.root.device.create_command_encoder(label="typegpu-tex-clear")
  let pass = enc.begin_render_pass([
    Some({
      view: v.handle,
      resolve_target: None,
      load: @gpu.LoadOp::Clear,
      store: @gpu.StoreOp::Store,
      clear: color,
    }),
  ])
  pass.end()
  let cmd = enc.finish()
  ignore(self.root.device.submit([cmd]))
}

///|
/// Generate mip levels `1..<mip_level_count` by bilinear downsampling each prior
/// mip level with a fullscreen render pass (y-flipped UV for top-left render
/// target orientation). Requires `RENDER_ATTACHMENT | TEXTURE_BINDING`.
pub fn TypedTexture::generate_mipmaps(
  self : TypedTexture,
) -> Unit raise @gpu.GpuError {
  if self.mip_level_count <= 1 {
    return
  }
  if self.dimension != @gpu.TextureDimension::D2 || self.sample_count != 1 {
    abort(
      "TypeGpu TypedTexture::generate_mipmaps: requires single-sampled D2 texture",
    )
  }
  let required = @gpu.TEXTURE_USAGE_RENDER_ATTACHMENT |
    @gpu.TEXTURE_USAGE_TEXTURE_BINDING
  if (self.raw.usage() & required) != required {
    abort(
      "TypeGpu TypedTexture::generate_mipmaps: texture requires TEXTURE_USAGE_RENDER_ATTACHMENT | TEXTURE_USAGE_TEXTURE_BINDING",
    )
  }
  let vert = full_screen_triangle_uv()
  let frag = GpuFn::new(
    "m3_mipmap_frag",
    params=[{ name: "uv", ty: WgslType::Vec2f, }],
    param_attrs=[{ location: Some(0), builtin: None, interpolate: None, }],
    ret=Some(WgslType::Vec4f),
    entry=EntryKind::Fragment,
    as_entry=true,
    bindings=[
      {
        group: 0U,
        binding: 0U,
        name: "src_tex",
        kind: BindingKind::Texture(WgslType::Texture2d),
      },
      { group: 0U, binding: 1U, name: "src_samp", kind: BindingKind::Sampler, },
    ],
    body=Stmt::Block([
      Stmt::Return(
        Some(
          Expr::Call("textureSample", [
            Expr::Var("src_tex"),
            Expr::Var("src_samp"),
            Expr::Call("vec2f", [
              Expr::Member(Expr::Var("uv"), "x"),
              Expr::Bin(
                BinOp::Sub,
                Expr::Num("1.0"),
                Expr::Member(Expr::Var("uv"), "y"),
              ),
            ]),
          ]),
        ),
      ),
    ]),
  )
  let dev = self.root.device
  let layouts = derive_bind_group_layouts(
    dev,
    [vert, frag],
    label="typegpu-mipmap",
  )
  defer (for nl in layouts {
    nl.layout.release()
  })
  let desc : PipelineDesc = {
    ..PipelineDesc::new(vert, fragment=frag, bind_groups=layouts),
    format: self.format,
  }
  let pipeline = create_render_pipeline2(dev, desc, label="typegpu-mipmap")
  defer pipeline.release()
  let sampler = create_sampler2(dev, {
    ..default_sampler_props(),
    mag_filter: @gpu.FilterMode::Linear,
    min_filter: @gpu.FilterMode::Linear,
  })
  defer sampler.release()

  for level in 1..<self.mip_level_count {
    let src_desc : @gpu.TextureViewDescriptor = {
      label: None,
      format: None,
      dimension: Some(@gpu.TextureViewDimension::D2),
      aspect: @gpu.TextureAspect::All,
      base_mip_level: (level - 1).reinterpret_as_uint(),
      mip_level_count: Some(1U),
      base_array_layer: 0U,
      array_layer_count: Some(1U),
    }
    let dst_desc : @gpu.TextureViewDescriptor = {
      label: None,
      format: None,
      dimension: Some(@gpu.TextureViewDimension::D2),
      aspect: @gpu.TextureAspect::All,
      base_mip_level: level.reinterpret_as_uint(),
      mip_level_count: Some(1U),
      base_array_layer: 0U,
      array_layer_count: Some(1U),
    }
    let src_view = self.raw.create_view(desc=src_desc)
    defer src_view.release()
    let dst_view = self.raw.create_view(desc=dst_desc)
    defer dst_view.release()
    let bg = dev.create_bind_group(layouts[0].layout, [
      { binding: 0U, resource: src_view.as_binding(), },
      { binding: 1U, resource: sampler.as_binding(), },
    ])
    defer bg.release()
    let enc = dev.create_command_encoder(label="typegpu-mipmap-pass")
    let pass = enc.begin_render_pass([
      Some({
        view: dst_view.handle,
        resolve_target: None,
        load: @gpu.LoadOp::Clear,
        store: @gpu.StoreOp::Store,
        clear: { r: 0.0, g: 0.0, b: 0.0, a: 0.0, },
      }),
    ])
    pass.set_pipeline(pipeline)
    pass.set_bind_group(0U, bg)
    pass.draw(3U)
    pass.end()
    let cmd = enc.finish()
    ignore(dev.submit([cmd]))
  }
}

// ---------------------------------------------------------------------------
// ComputePipelineHandle
// ---------------------------------------------------------------------------

///|
/// Stateful ergonomic compute pipeline wrapper tracked on a `Root`.
pub struct ComputePipelineHandle {
  pipeline : @gpu.GpuComputePipeline
  layouts : Array[NamedLayout]
  priv device : @gpu.GpuDevice
  priv groups : Map[UInt32, @gpu.GpuBindGroup]
}

///|
/// Derive bind group layouts (when `bind_groups` is empty), compile the compute
/// pipeline for `f`, and track both on `self`.
pub fn Root::compute_handle(
  self : Root,
  f : GpuFn,
  bind_groups~ : ArrayView[NamedLayout] = [],
  label~ : String = "",
) -> ComputePipelineHandle raise @gpu.GpuError {
  self.ensure_live("compute handle")
  let layouts : Array[NamedLayout] = if bind_groups.is_empty() {
    let derived = derive_bind_group_layouts(self.device, [f], label~)
    for nl in derived {
      self.register(BindGroupLayout(nl.layout))
    }
    derived
  } else {
    bind_groups.to_owned()
  }
  let pipeline = self.compute_pipeline(f, bind_groups=layouts, label~)
  { pipeline, layouts, device: self.device, groups: Map([]), }
}

///|
/// Bind named resources against `named`, register the resulting bind group on
/// `root`, and attach it at group `named.index`.
pub fn ComputePipelineHandle::with_named_group(
  self : ComputePipelineHandle,
  root : Root,
  named : NamedLayout,
  entries : ArrayView[(String, @gpu.BindingResource)],
  label~ : String = "",
) -> ComputePipelineHandle raise @gpu.GpuError {
  let bg = root.bind_group(named, entries.to_owned(), label~)
  self.groups[named.index] = bg
  self
}

///|
/// Attach a pre-built bind group at group `index`.
pub fn ComputePipelineHandle::with_bind_group(
  self : ComputePipelineHandle,
  index : UInt32,
  bg : @gpu.GpuBindGroup,
) -> ComputePipelineHandle {
  self.groups[index] = bg
  self
}

///|
/// Encode a compute pass into a caller-owned command encoder, setting bound
/// groups in ascending group order and dispatching `dispatch_workgroups(x, y, z)`.
/// The caller owns the encoder lifecycle (one `submit` per frame).
pub fn ComputePipelineHandle::dispatch_into(
  self : ComputePipelineHandle,
  enc : @gpu.GpuCommandEncoder,
  x : UInt32,
  y~ : UInt32 = 1U,
  z~ : UInt32 = 1U,
  label~ : String = "",
) -> Unit raise @gpu.GpuError {
  let pass = enc.begin_compute_pass(label~)
  pass.set_pipeline(self.pipeline)
  let idxs : Array[UInt32] = Array(capacity=self.groups.length())
  for k, _ in self.groups {
    idxs.push(k)
  }
  idxs.sort()
  for idx in idxs {
    match self.groups.get(idx) {
      Some(bg) => pass.set_bind_group(idx, bg)
      None => ()
    }
  }
  pass.dispatch_workgroups(x, y~, z~)
  pass.end()
}

///|
/// Encode a compute pass setting bound groups in ascending group order and
/// submit `dispatch_workgroups(x, y, z)` as its own command buffer.
pub fn ComputePipelineHandle::dispatch_workgroups(
  self : ComputePipelineHandle,
  x : UInt32,
  y~ : UInt32 = 1U,
  z~ : UInt32 = 1U,
  label~ : String = "",
) -> Unit raise @gpu.GpuError {
  let enc = self.device.create_command_encoder(label~)
  self.dispatch_into(enc, x, y~, z~, label~)
  let cmd = enc.finish()
  ignore(self.device.submit([cmd]))
}

// ---------------------------------------------------------------------------
// GuardedComputePipeline
// ---------------------------------------------------------------------------

///|
fn find_compute_gid_param(f : GpuFn) -> String {
  for i in 0..<f.params.length() {
    if i < f.param_attrs.length() {
      match f.param_attrs[i].builtin {
        Some("global_invocation_id") => return f.params[i].name
        _ => ()
      }
    }
  }
  for i in 0..<f.params.length() {
    let p = f.params[i]
    let has_other_builtin = i < f.param_attrs.length() &&
      f.param_attrs[i].builtin is Some(_)
    if p.name == "gid" && p.ty == WgslType::Vec3u && !has_other_builtin {
      return p.name
    }
  }
  abort(
    "TypeGpu guarded_compute: compute fn '\{f.name}' needs a @builtin(global_invocation_id) or vec3u 'gid' param",
  )
}

///|
fn collect_used_binding_groups(f : GpuFn, used : Map[UInt32, Bool]) -> Unit {
  if !f.storage.is_empty() || compute_uniform_param_count(f) > 0 {
    used[0U] = true
  }
  for sb in f.bindings {
    used[sb.group] = true
  }
  for dep in f.deps {
    collect_used_binding_groups(dep, used)
  }
}

///|
fn pick_guard_group(used : Map[UInt32, Bool]) -> UInt32 {
  for g in 0U..<4U {
    if !used.contains(g) {
      return g
    }
  }
  abort(
    "TypeGpu guarded_compute: all 4 bind groups (0..3) are already used; cannot allocate _guard_size group",
  )
}

///|
/// Boundary-guarded compute pipeline that prepends a scalar-OR bounds check
/// (`if (gid.x >= _guard_size.x || ...) { return; }`) against an internal
/// `Vec4u` uniform buffer and auto-computes workgroup dispatch counts.
pub struct GuardedComputePipeline {
  pipeline : @gpu.GpuComputePipeline
  layouts : Array[NamedLayout]
  guarded_fn : GpuFn
  guard_group : UInt32
  guard_buf : TypedBuffer
  guard_bg : @gpu.GpuBindGroup
  priv gap_groups : Map[UInt32, @gpu.GpuBindGroup]
  wg_x : UInt32
  wg_y : UInt32
  wg_z : UInt32
  priv device : @gpu.GpuDevice
}

///|
/// Access the synthesized boundary-guarded `GpuFn` AST/metadata.
pub fn GuardedComputePipeline::guarded_fn(
  self : GuardedComputePipeline,
) -> GpuFn {
  self.guarded_fn
}

///|
/// Wrap compute fn `f` in an early-return bounds guard backed by an internal
/// `Vec4u` uniform buffer at `@group(G) @binding(0)` (`G` is the lowest unused
/// group index in `0..3`).
pub fn Root::guarded_compute(
  self : Root,
  f : GpuFn,
  label~ : String = "",
) -> GuardedComputePipeline raise @gpu.GpuError {
  self.ensure_live("guarded compute pipeline")
  let (wx, wy, wz) = match f.entry {
    Compute(x, y, z) =>
      (
        x.max(1).reinterpret_as_uint(),
        y.max(1).reinterpret_as_uint(),
        z.max(1).reinterpret_as_uint(),
      )
    _ =>
      abort(
        "TypeGpu guarded_compute: fn '\{f.name}' must have Compute EntryKind",
      )
  }
  let gid_name = find_compute_gid_param(f)
  let used_groups : Map[UInt32, Bool] = Map([])
  collect_used_binding_groups(f, used_groups)
  let guard_group = pick_guard_group(used_groups)
  let guard_binding : ShaderBinding = {
    group: guard_group,
    binding: 0U,
    name: "_guard_size",
    kind: BindingKind::Uniform(WgslType::Vec4u),
  }
  let next_bindings = f.bindings.copy()
  next_bindings.push(guard_binding)
  let oob_cond = Expr::Log(
    LogOp::Or,
    Expr::Bin(
      BinOp::GtEq,
      Expr::Member(Expr::Var(gid_name), "x"),
      Expr::Member(Expr::Var("_guard_size"), "x"),
    ),
    Expr::Log(
      LogOp::Or,
      Expr::Bin(
        BinOp::GtEq,
        Expr::Member(Expr::Var(gid_name), "y"),
        Expr::Member(Expr::Var("_guard_size"), "y"),
      ),
      Expr::Bin(
        BinOp::GtEq,
        Expr::Member(Expr::Var(gid_name), "z"),
        Expr::Member(Expr::Var("_guard_size"), "z"),
      ),
    ),
  )
  let guarded_body = Stmt::Block([
    Stmt::If(oob_cond, Stmt::Block([Stmt::Return(None)]), None),
    f.body,
  ])
  let guarded : GpuFn = { ..f, bindings: next_bindings, body: guarded_body, }
  let layouts = derive_bind_group_layouts(self.device, [guarded], label~)
  let gap_groups : Map[UInt32, @gpu.GpuBindGroup] = Map([])
  let mut max_g = 0U
  for nl in layouts {
    self.register(BindGroupLayout(nl.layout))
    if nl.index > max_g {
      max_g = nl.index
    }
  }
  // Fill any intermediate gap group indices (e.g., if user only binds group 2
  // and guard takes group 0, group 1 needs an empty BGL + BG for completeness).
  let full_layouts : Array[NamedLayout] = []
  for g in 0U..<=max_g {
    let mut found : NamedLayout? = None
    for nl in layouts {
      if nl.index == g {
        found = Some(nl)
        break
      }
    }
    match found {
      Some(nl) => full_layouts.push(nl)
      None => {
        let gap_bgl = self.device.create_bind_group_layout(
          [],
          label=if label.is_empty() {
            "guard-gap-\{g}"
          } else {
            "\{label}-gap-\{g}"
          },
        )
        self.register(BindGroupLayout(gap_bgl))
        let gap_bg = self.device.create_bind_group(gap_bgl, [])
        self.register(BindGroup(gap_bg))
        gap_groups[g] = gap_bg
        full_layouts.push({
          layout: gap_bgl,
          index: g,
          names: Map([]),
          kinds: Map([]),
        })
      }
    }
  }
  let pipeline = self.compute_pipeline(
    guarded,
    bind_groups=full_layouts,
    label~,
  )
  let guard_buf = self.typed_uniform(
    Layout::Vec4u,
    initial=Some(Value::VecOf([1.0, 1.0, 1.0, 0.0])),
    label=if label.is_empty() { "_guard_size" } else { label + "-guard" },
  )
  let mut guard_layout : NamedLayout? = None
  for nl in full_layouts {
    if nl.index == guard_group {
      guard_layout = Some(nl)
      break
    }
  }
  let gl = match guard_layout {
    Some(l) => l
    None =>
      abort(
        "TypeGpu guarded_compute: missing derived layout for guard group \{guard_group}",
      )
  }
  let guard_bg = self.bind_group(gl, [("_guard_size", guard_buf.as_binding())])
  {
    pipeline,
    layouts: full_layouts,
    guarded_fn: guarded,
    guard_group,
    guard_buf,
    guard_bg,
    gap_groups,
    wg_x: wx,
    wg_y: wy,
    wg_z: wz,
    device: self.device,
  }
}

///|
/// Dispatch `(x, y, z)` logical threads: updates `_guard_size`, binds `entries`
/// across non-guard groups, and dispatches `ceil(threads / workgroup_size)`
/// workgroups so tail invocations return without touching buffers.
pub fn GuardedComputePipeline::dispatch_threads(
  self : GuardedComputePipeline,
  root : Root,
  entries : ArrayView[(String, @gpu.BindingResource)],
  x : UInt32,
  y~ : UInt32 = 1U,
  z~ : UInt32 = 1U,
) -> Unit raise @gpu.GpuError {
  root.ensure_live("guarded compute dispatch")
  if x == 0U || y == 0U || z == 0U {
    return
  }
  for item in entries {
    let mut known = false
    for nl in self.layouts {
      if nl.index != self.guard_group && nl.binding_index(item.0) is Some(_) {
        known = true
        break
      }
    }
    if !known {
      abort(
        "TypeGpu GuardedComputePipeline::dispatch_threads: unknown binding '\{item.0}'",
      )
    }
  }
  self.guard_buf.write(
    Value::VecOf([
      x.to_int64().to_double(),
      y.to_int64().to_double(),
      z.to_int64().to_double(),
      0.0,
    ]),
  )
  let tmp_bgs : Array[@gpu.GpuBindGroup] = []
  defer (for bg in tmp_bgs {
    bg.release()
  })
  let enc = self.device.create_command_encoder(label="typegpu-guarded-compute")
  let pass = enc.begin_compute_pass()
  pass.set_pipeline(self.pipeline)
  for nl in self.layouts {
    if nl.index == self.guard_group {
      pass.set_bind_group(self.guard_group, self.guard_bg)
    } else if self.gap_groups.get(nl.index) is Some(gap_bg) {
      pass.set_bind_group(nl.index, gap_bg)
    } else {
      let group_entries : Array[(String, @gpu.BindingResource)] = []
      for item in entries {
        if nl.binding_index(item.0) is Some(_) {
          group_entries.push(item)
        }
      }
      let bg = create_bind_group_from_resources(
        self.device,
        nl,
        group_entries[:],
      )
      tmp_bgs.push(bg)
      pass.set_bind_group(nl.index, bg)
    }
  }
  pass.dispatch_workgroups(
    ceil_div_u32(x, self.wg_x),
    y=ceil_div_u32(y, self.wg_y),
    z=ceil_div_u32(z, self.wg_z),
  )
  pass.end()
  let cmd = enc.finish()
  ignore(self.device.submit([cmd]))
}

// ---------------------------------------------------------------------------
// RenderPipelineHandle
// ---------------------------------------------------------------------------

///|
/// Stateful ergonomic render pipeline handle tracked on a `Root`.
pub struct RenderPipelineHandle {
  pipeline : @gpu.GpuRenderPipeline
  priv device : @gpu.GpuDevice
  priv vertex_bufs : Map[UInt32, TypedBuffer]
  priv mut index_buf : (TypedBuffer, @gpu.IndexFormat)?
  priv groups : Map[UInt32, @gpu.GpuBindGroup]
}

///|
/// Compile and register a `RenderPipelineHandle` from `desc`.
pub fn Root::render_handle(
  self : Root,
  desc : PipelineDesc,
  label~ : String = "",
) -> RenderPipelineHandle raise @gpu.GpuError {
  self.ensure_live("render handle")
  let pipeline = self.render_pipeline(desc, label~)
  {
    pipeline,
    device: self.device,
    vertex_bufs: Map([]),
    index_buf: None,
    groups: Map([]),
  }
}

///|
/// Attach vertex `TypedBuffer` at vertex buffer `slot`.
pub fn RenderPipelineHandle::with_vertex(
  self : RenderPipelineHandle,
  slot : UInt32,
  buf : TypedBuffer,
) -> RenderPipelineHandle {
  self.vertex_bufs[slot] = buf
  self
}

///|
/// Attach an index `TypedBuffer` with `@gpu.IndexFormat`.
pub fn RenderPipelineHandle::with_index(
  self : RenderPipelineHandle,
  buf : TypedBuffer,
  format : @gpu.IndexFormat,
) -> RenderPipelineHandle {
  self.index_buf = Some((buf, format))
  self
}

///|
/// Attach a pre-built bind group at group `index`.
pub fn RenderPipelineHandle::with_bind_group(
  self : RenderPipelineHandle,
  index : UInt32,
  bg : @gpu.GpuBindGroup,
) -> RenderPipelineHandle {
  self.groups[index] = bg
  self
}

///|
fn RenderPipelineHandle::encode_common(
  self : RenderPipelineHandle,
  pass : @gpu.GpuRenderPass,
) -> Unit raise @gpu.GpuError {
  pass.set_pipeline(self.pipeline)
  let gkeys : Array[UInt32] = Array(capacity=self.groups.length())
  for k, _ in self.groups {
    gkeys.push(k)
  }
  gkeys.sort()
  for k in gkeys {
    match self.groups.get(k) {
      Some(bg) => pass.set_bind_group(k, bg)
      None => ()
    }
  }
  let vkeys : Array[UInt32] = Array(capacity=self.vertex_bufs.length())
  for k, _ in self.vertex_bufs {
    vkeys.push(k)
  }
  vkeys.sort()
  for k in vkeys {
    match self.vertex_bufs.get(k) {
      Some(vb) => pass.set_vertex_buffer(k, vb.raw)
      None => ()
    }
  }
  match self.index_buf {
    Some((ib, fmt)) => pass.set_index_buffer(ib.raw, fmt)
    None => ()
  }
}

///|
/// Encode one single-attachment render pass into a caller-owned command
/// encoder (`LoadOp::Clear` when `clear_color` is `Some`, else `LoadOp::Load`)
/// and draw `vertex_count` vertices x `instance_count` instances. The caller
/// owns the encoder lifecycle (`finish` + one `submit` per frame), so many
/// passes can be batched into a single submission.
pub fn RenderPipelineHandle::draw_into(
  self : RenderPipelineHandle,
  enc : @gpu.GpuCommandEncoder,
  color_view : @gpu.GpuTextureView,
  clear_color~ : @gpu.Color? = None,
  vertex_count~ : UInt32,
  instance_count~ : UInt32 = 1U,
  label~ : String = "",
) -> Unit raise @gpu.GpuError {
  let (load, clear) = match clear_color {
    Some(c) => (@gpu.LoadOp::Clear, c)
    None => (@gpu.LoadOp::Load, { r: 0.0, g: 0.0, b: 0.0, a: 0.0, })
  }
  let pass = enc.begin_render_pass(
    [
      Some({
        view: color_view.handle,
        resolve_target: None,
        load,
        store: @gpu.StoreOp::Store,
        clear,
      }),
    ],
    label~,
  )
  self.encode_common(pass)
  pass.draw(vertex_count, instance_count~)
  pass.end()
}

///|
/// Execute one single-attachment render pass (`LoadOp::Clear` when `clear_color`
/// is `Some`, else `LoadOp::Load`) and draw `vertex_count` vertices x
/// `instance_count` instances, submitting it as its own command buffer.
/// Prefer `draw_into` with a shared frame encoder when batching passes.
pub fn RenderPipelineHandle::draw_once(
  self : RenderPipelineHandle,
  color_view : @gpu.GpuTextureView,
  clear_color~ : @gpu.Color? = None,
  vertex_count~ : UInt32,
  instance_count~ : UInt32 = 1U,
  label~ : String = "",
) -> Unit raise @gpu.GpuError {
  let enc = self.device.create_command_encoder(label~)
  self.draw_into(
    enc,
    color_view,
    clear_color~,
    vertex_count~,
    instance_count~,
    label~,
  )
  let cmd = enc.finish()
  ignore(self.device.submit([cmd]))
}

///|
/// Encode one single-attachment indexed render pass into a caller-owned
/// command encoder (aborts if no index buffer was attached via `with_index`).
pub fn RenderPipelineHandle::draw_indexed_into(
  self : RenderPipelineHandle,
  enc : @gpu.GpuCommandEncoder,
  color_view : @gpu.GpuTextureView,
  clear_color~ : @gpu.Color? = None,
  index_count~ : UInt32,
  instance_count~ : UInt32 = 1U,
  label~ : String = "",
) -> Unit raise @gpu.GpuError {
  if self.index_buf is None {
    abort(
      "TypeGpu RenderPipelineHandle::draw_indexed_into: no index buffer set",
    )
  }
  let (load, clear) = match clear_color {
    Some(c) => (@gpu.LoadOp::Clear, c)
    None => (@gpu.LoadOp::Load, { r: 0.0, g: 0.0, b: 0.0, a: 0.0, })
  }
  let pass = enc.begin_render_pass(
    [
      Some({
        view: color_view.handle,
        resolve_target: None,
        load,
        store: @gpu.StoreOp::Store,
        clear,
      }),
    ],
    label~,
  )
  self.encode_common(pass)
  pass.draw_indexed(index_count, instance_count~)
  pass.end()
}

///|
/// Execute one single-attachment indexed render pass (aborts if no index buffer
/// was attached via `with_index`), submitting it as its own command buffer.
pub fn RenderPipelineHandle::draw_indexed_once(
  self : RenderPipelineHandle,
  color_view : @gpu.GpuTextureView,
  clear_color~ : @gpu.Color? = None,
  index_count~ : UInt32,
  instance_count~ : UInt32 = 1U,
  label~ : String = "",
) -> Unit raise @gpu.GpuError {
  let enc = self.device.create_command_encoder(label~)
  self.draw_indexed_into(
    enc,
    color_view,
    clear_color~,
    index_count~,
    instance_count~,
    label~,
  )
  let cmd = enc.finish()
  ignore(self.device.submit([cmd]))
}

// ---------------------------------------------------------------------------
// TimestampQuerySet
// ---------------------------------------------------------------------------

///|
/// Root-tracked timestamp query set paired with its `QUERY_RESOLVE | COPY_SRC`
/// resolve buffer for reading nanosecond GPU timing deltas.
pub struct TimestampQuerySet {
  raw : @gpu.GpuQuerySet
  resolve_buf : @gpu.GpuBuffer
  count : Int32
  priv device : @gpu.GpuDevice
}

///|
/// Allocate and track a `Timestamp` query set (`count >= 2`) and resolve buffer.
pub fn Root::timestamp_query_set(
  self : Root,
  count~ : Int32 = 2,
  label~ : String = "",
) -> TimestampQuerySet raise @gpu.GpuError {
  self.ensure_live("timestamp query set")
  let n = count.max(2)
  let raw = self.device.create_query_set(
    type_=@gpu.QueryType::Timestamp,
    count=n.reinterpret_as_uint(),
    label~,
  )
  self.register(QuerySet(raw))
  let resolve_buf = self.buffer(
    size=(n * 8).to_uint64(),
    usage=@gpu.BUFFER_USAGE_QUERY_RESOLVE | @gpu.BUFFER_USAGE_COPY_SRC,
    label=if label.is_empty() {
      "timestamp-resolve"
    } else {
      label + "-resolve"
    },
  )
  { raw, resolve_buf, count: n, device: self.device, }
}

///|
/// Build `@gpu.TimestampWrites` descriptor targeting `self`.
pub fn TimestampQuerySet::timestamp_writes(
  self : TimestampQuerySet,
  beginning~ : UInt32? = Some(0U),
  end~ : UInt32? = Some(1U),
) -> @gpu.TimestampWrites {
  {
    query_set: self.raw.handle,
    beginning_of_pass_write_index: beginning,
    end_of_pass_write_index: end,
  }
}

///|
/// Resolve `query_count` timestamps into `self.resolve_buf`, finish and submit
/// `encoder` (consuming `encoder`), and return nanosecond deltas relative to
/// query 0 (`[t1 - t0, ..., t_{n-1} - t0]`, saturating at 0 if non-monotonic).
pub fn TimestampQuerySet::resolve_ns(
  self : TimestampQuerySet,
  root : Root,
  encoder : @gpu.GpuCommandEncoder,
  query_count~ : UInt32,
) -> Array[UInt64] raise @gpu.GpuError {
  root.ensure_live("timestamp query resolve")
  if query_count > self.count.reinterpret_as_uint() {
    abort(
      "TypeGpu TimestampQuerySet::resolve_ns: query_count \{query_count} exceeds query set count \{self.count}",
    )
  }
  let qc = query_count.reinterpret_as_int()
  if qc <= 1 {
    let cmd = encoder.finish()
    ignore(self.device.submit([cmd]))
    return []
  }
  encoder.resolve_query_set(
    self.raw,
    first_query=0U,
    query_count=qc.reinterpret_as_uint(),
    self.resolve_buf,
    destination_offset=0UL,
  )
  let cmd = encoder.finish()
  ignore(self.device.submit([cmd]))
  let bytes = self.resolve_buf.read(size=(qc * 8).to_uint64())
  let t0 = read_u64_le(bytes, 0)
  let deltas : Array[UInt64] = Array(capacity=qc - 1)
  for i in 1..<qc {
    let ti = read_u64_le(bytes, i * 8)
    deltas.push(if ti >= t0 { ti - t0 } else { 0UL })
  }
  deltas
}
