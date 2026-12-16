///|
/// Tests for the deepened runtime declaration layer (`declare.mbt`,
/// second wave): named bind-group layouts, raw-usage buffers,
/// texture/sampler creation on `FakeExecutor`, packed vertex layout
/// derivation, `unpack`/`patch_bytes`, and the
/// alignment/contiguity/prefix metrics. Pure or fake-device only —
/// no real GPU (works on native and js).

///|
test "declare2 vertex_layout_for packs struct/scalar/array layouts" {
  let vertex = @TypeGpu.StructOf("Vertex", [
    ("pos", @TypeGpu.Layout::Vec3f),
    ("uv", @TypeGpu.Layout::Vec2f),
    ("color", @TypeGpu.Layout::Vec4f),
  ])
  let info = @TypeGpu.vertex_layout_for(vertex)
  // Packed back-to-back: 12 + 8 + 16, no alignment padding.
  assert_eq(info.stride, 36U) catch {
    err => abort(err.to_string())
  }
  assert_eq(info.attribs.length(), 3) catch {
    err => abort(err.to_string())
  }
  assert_eq(info.step_mode, @gpu.VertexStepMode::Vertex) catch {
    err => abort(err.to_string())
  }
  assert_eq(info.attribs[0].format, @gpu.VertexFormat::Float32x3) catch {
    err => abort(err.to_string())
  }
  assert_eq(info.attribs[0].offset, 0U) catch {
    err => abort(err.to_string())
  }
  assert_eq(info.attribs[1].format, @gpu.VertexFormat::Float32x2) catch {
    err => abort(err.to_string())
  }
  assert_eq(info.attribs[1].offset, 12U) catch {
    err => abort(err.to_string())
  }
  assert_eq(info.attribs[1].shader_location, 1U) catch {
    err => abort(err.to_string())
  }
  assert_eq(info.attribs[2].format, @gpu.VertexFormat::Float32x4) catch {
    err => abort(err.to_string())
  }
  assert_eq(info.attribs[2].offset, 20U) catch {
    err => abort(err.to_string())
  }
  assert_eq(info.attribs[2].shader_location, 2U) catch {
    err => abort(err.to_string())
  }
  assert_eq(info.attribs[2].buffer_slot, 0U) catch {
    err => abort(err.to_string())
  }
  // Conversion to the @gpu descriptor consumed by render pipelines.
  let desc = @TypeGpu.vertex_buffer_layout(info)
  assert_eq(desc.array_stride, 36UL) catch {
    err => abort(err.to_string())
  }
  assert_eq(desc.attributes.length(), 3) catch {
    err => abort(err.to_string())
  }
  assert_eq(desc.attributes[1].offset, 12UL) catch {
    err => abort(err.to_string())
  }
  assert_eq(desc.attributes[1].shader_location, 1U) catch {
    err => abort(err.to_string())
  }
  // Plain scalar / vector layouts are a single attribute.
  let scalar = @TypeGpu.vertex_layout_for(@TypeGpu.Layout::F32)
  assert_eq(scalar.stride, 4U) catch {
    err => abort(err.to_string())
  }
  assert_eq(scalar.attribs.length(), 1) catch {
    err => abort(err.to_string())
  }
  assert_eq(scalar.attribs[0].format, @gpu.VertexFormat::Float32) catch {
    err => abort(err.to_string())
  }
  let vec2 = @TypeGpu.vertex_layout_for(@TypeGpu.Layout::Vec2f)
  assert_eq(vec2.stride, 8U) catch {
    err => abort(err.to_string())
  }
  assert_eq(vec2.attribs[0].format, @gpu.VertexFormat::Float32x2) catch {
    err => abort(err.to_string())
  }
  // Integer fields map to the uint vertex formats.
  let with_id = @TypeGpu.StructOf("WithId", [
    ("id", @TypeGpu.Layout::U32),
    ("pos", @TypeGpu.Layout::Vec3f),
    ("tiles", @TypeGpu.Layout::Vec2u),
    ("tint", @TypeGpu.Layout::Vec4h),
  ])
  let id_info = @TypeGpu.vertex_layout_for(with_id)
  assert_eq(id_info.stride, 32U) catch {
    err => abort(err.to_string())
  }
  assert_eq(id_info.attribs[0].format, @gpu.VertexFormat::Uint32) catch {
    err => abort(err.to_string())
  }
  assert_eq(id_info.attribs[2].format, @gpu.VertexFormat::Uint32x2) catch {
    err => abort(err.to_string())
  }
  assert_eq(id_info.attribs[2].offset, 16U) catch {
    err => abort(err.to_string())
  }
  assert_eq(id_info.attribs[3].format, @gpu.VertexFormat::Float16x4) catch {
    err => abort(err.to_string())
  }
  assert_eq(id_info.attribs[3].offset, 24U) catch {
    err => abort(err.to_string())
  }
  // ArrayOf(StructOf): element fields are the attribs, stride is the
  // packed element size.
  let array_info = @TypeGpu.vertex_layout_for(
    @TypeGpu.Layout::ArrayOf(vertex, 4),
    step_mode=@gpu.VertexStepMode::Instance,
  )
  assert_eq(array_info.stride, 36U) catch {
    err => abort(err.to_string())
  }
  assert_eq(array_info.attribs.length(), 3) catch {
    err => abort(err.to_string())
  }
  assert_eq(array_info.step_mode, @gpu.VertexStepMode::Instance) catch {
    err => abort(err.to_string())
  }
  // Matrix fields expand to one vec4 attrib per column.
  let mat = @TypeGpu.StructOf("Mat", [
    ("model", @TypeGpu.Layout::Mat4f),
    ("pos", @TypeGpu.Layout::Vec3f),
  ])
  let mat_info = @TypeGpu.vertex_layout_for(mat)
  assert_eq(mat_info.stride, 76U) catch {
    err => abort(err.to_string())
  }
  assert_eq(mat_info.attribs.length(), 5) catch {
    err => abort(err.to_string())
  }
  assert_eq(mat_info.attribs[3].offset, 48U) catch {
    err => abort(err.to_string())
  }
  assert_eq(mat_info.attribs[4].offset, 64U) catch {
    err => abort(err.to_string())
  }
  assert_eq(mat_info.attribs[4].shader_location, 4U) catch {
    err => abort(err.to_string())
  }
}

///|
test "declare2 unpack round-trips pack for structs and arrays" {
  // Struct with alignment padding: x@0, v@16, c@32 in uniform.
  let layout = @TypeGpu.StructOf("P", [
    ("x", @TypeGpu.Layout::F32),
    ("v", @TypeGpu.Layout::Vec3f),
    ("c", @TypeGpu.Layout::Vec4f),
  ])
  let value = @TypeGpu.Value::FieldsOf([
    @TypeGpu.Value::ScalarF(1.5),
    @TypeGpu.Value::VecOf([1.0, 2.0, 3.0]),
    @TypeGpu.Value::VecOf([4.0, 5.0, 6.0, 7.0]),
  ])
  let bytes = @TypeGpu.pack(layout, value)
  assert_eq(
    @TypeGpu.unpack(layout, @TypeGpu.AddressSpace::Uniform, bytes),
    value,
  ) catch {
    err => abort(err.to_string())
  }
  // Scalar leaves of every kind, storage space.
  let scalars = @TypeGpu.StructOf("S", [
    ("n", @TypeGpu.Layout::U32),
    ("neg", @TypeGpu.Layout::I32),
    ("flag", @TypeGpu.Layout::Bool),
  ])
  let scalar_value = @TypeGpu.Value::FieldsOf([
    @TypeGpu.Value::ScalarU(0x12345678U),
    @TypeGpu.Value::ScalarI(-7L),
    @TypeGpu.Value::ScalarB(true),
  ])
  let scalar_bytes = @TypeGpu.pack(
    scalars,
    scalar_value,
    space=@TypeGpu.AddressSpace::Storage,
  )
  assert_eq(
    @TypeGpu.unpack(scalars, @TypeGpu.AddressSpace::Storage, scalar_bytes),
    scalar_value,
  ) catch {
    err => abort(err.to_string())
  }
  // Storage float array: stride 4.
  let arr = @TypeGpu.Layout::ArrayOf(@TypeGpu.Layout::F32, 3)
  let arr_value = @TypeGpu.Value::ElemsOf([
    @TypeGpu.Value::ScalarF(0.5),
    @TypeGpu.Value::ScalarF(-2.5),
    @TypeGpu.Value::ScalarF(3.0),
  ])
  let arr_bytes = @TypeGpu.pack(
    arr,
    arr_value,
    space=@TypeGpu.AddressSpace::Storage,
  )
  assert_eq(
    @TypeGpu.unpack(arr, @TypeGpu.AddressSpace::Storage, arr_bytes),
    arr_value,
  ) catch {
    err => abort(err.to_string())
  }
  // Uniform vec2 array: stride 16.
  let vec_arr = @TypeGpu.Layout::ArrayOf(@TypeGpu.Layout::Vec2f, 2)
  let vec_value = @TypeGpu.Value::ElemsOf([
    @TypeGpu.Value::VecOf([1.5, 2.5]),
    @TypeGpu.Value::VecOf([-3.5, 4.5]),
  ])
  let vec_bytes = @TypeGpu.pack(vec_arr, vec_value)
  assert_eq(
    @TypeGpu.unpack(vec_arr, @TypeGpu.AddressSpace::Uniform, vec_bytes),
    vec_value,
  ) catch {
    err => abort(err.to_string())
  }
  // buffer_bytes padding (16-byte uniform minimum) is ignored by
  // unpack beyond the layout size.
  let small = @TypeGpu.StructOf("Small", [("t", @TypeGpu.Layout::F32)])
  let small_value = @TypeGpu.Value::FieldsOf([@TypeGpu.Value::ScalarF(2.5)])
  assert_eq(
    @TypeGpu.unpack(
      small,
      @TypeGpu.AddressSpace::Uniform,
      @TypeGpu.buffer_bytes(small, small_value),
    ),
    small_value,
  ) catch {
    err => abort(err.to_string())
  }
}

///|
test "declare2 unpack round-trips int, half, matrix, and packed forms" {
  // Integer vectors travel as exact doubles in VecOf.
  let vec3u = @TypeGpu.Layout::Vec3u
  let vec3u_value = @TypeGpu.Value::VecOf([1.0, 2.0, 300.0])
  assert_eq(
    @TypeGpu.unpack(
      vec3u,
      @TypeGpu.AddressSpace::Storage,
      @TypeGpu.pack(vec3u, vec3u_value, space=@TypeGpu.AddressSpace::Storage),
    ),
    vec3u_value,
  ) catch {
    err => abort(err.to_string())
  }
  let vec2i = @TypeGpu.Layout::Vec2i
  let vec2i_value = @TypeGpu.Value::VecOf([-1.0, 2.0])
  assert_eq(
    @TypeGpu.unpack(
      vec2i,
      @TypeGpu.AddressSpace::Uniform,
      @TypeGpu.pack(vec2i, vec2i_value),
    ),
    vec2i_value,
  ) catch {
    err => abort(err.to_string())
  }
  // f16 scalar round-trips as raw ScalarH bits.
  let f16_value = @TypeGpu.Value::ScalarH(0xC2B3U.to_uint16())
  assert_eq(
    @TypeGpu.unpack(
      @TypeGpu.Layout::F16,
      @TypeGpu.AddressSpace::Uniform,
      @TypeGpu.pack(@TypeGpu.Layout::F16, f16_value),
    ),
    f16_value,
  ) catch {
    err => abort(err.to_string())
  }
  // f16 vectors widen back to exact doubles.
  let vec2h = @TypeGpu.Layout::Vec2h
  let vec2h_value = @TypeGpu.Value::VecOf([1.5, -0.5])
  assert_eq(
    @TypeGpu.unpack(
      vec2h,
      @TypeGpu.AddressSpace::Uniform,
      @TypeGpu.pack(vec2h, vec2h_value),
    ),
    vec2h_value,
  ) catch {
    err => abort(err.to_string())
  }
  // Matrices: mat4 sequential, mat3 columns at 16-byte stride.
  let mat4_value = @TypeGpu.Value::VecOf([
    0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0,
    15.0,
  ])
  assert_eq(
    @TypeGpu.unpack(
      @TypeGpu.Layout::Mat4f,
      @TypeGpu.AddressSpace::Uniform,
      @TypeGpu.pack(@TypeGpu.Layout::Mat4f, mat4_value),
    ),
    mat4_value,
  ) catch {
    err => abort(err.to_string())
  }
  let mat3_value = @TypeGpu.Value::VecOf([
    1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0,
  ])
  assert_eq(
    @TypeGpu.unpack(
      @TypeGpu.Layout::Mat3f,
      @TypeGpu.AddressSpace::Uniform,
      @TypeGpu.pack(@TypeGpu.Layout::Mat3f, mat3_value),
    ),
    mat3_value,
  ) catch {
    err => abort(err.to_string())
  }
  // Packed forms: disarray elements and unstruct fields back-to-back.
  let disarray = @TypeGpu.DisarrayOf(@TypeGpu.Layout::F32, 2)
  let disarray_value = @TypeGpu.Value::ElemsOf([
    @TypeGpu.Value::ScalarF(4.5),
    @TypeGpu.Value::ScalarF(-1.25),
  ])
  assert_eq(
    @TypeGpu.unpack(
      disarray,
      @TypeGpu.AddressSpace::Storage,
      @TypeGpu.pack(
        disarray,
        disarray_value,
        space=@TypeGpu.AddressSpace::Storage,
      ),
    ),
    disarray_value,
  ) catch {
    err => abort(err.to_string())
  }
  let unstruct = @TypeGpu.UnstructOf([
    ("a", @TypeGpu.Layout::F32),
    ("v", @TypeGpu.Layout::Vec3f),
  ])
  let unstruct_value = @TypeGpu.Value::FieldsOf([
    @TypeGpu.Value::ScalarF(9.5),
    @TypeGpu.Value::VecOf([1.0, 0.5, -2.0]),
  ])
  assert_eq(
    @TypeGpu.unpack(
      unstruct,
      @TypeGpu.AddressSpace::Uniform,
      @TypeGpu.pack(unstruct, unstruct_value),
    ),
    unstruct_value,
  ) catch {
    err => abort(err.to_string())
  }
}

///|
test "declare2 patch_bytes writes named fields into a zero buffer" {
  // Offsets in uniform: a@0, b@4, c@16; size 32.
  let layout = @TypeGpu.StructOf("P", [
    ("a", @TypeGpu.Layout::F32),
    ("b", @TypeGpu.Layout::F32),
    ("c", @TypeGpu.Layout::Vec4f),
  ])
  let only_c = @TypeGpu.patch_bytes(layout, @TypeGpu.AddressSpace::Uniform, [
    ("c", @TypeGpu.Value::VecOf([1.0, 0.0, 0.0, 0.0])),
  ])
  assert_eq(only_c.length(), 32) catch {
    err => abort(err.to_string())
  }
  // Unpatched fields and padding stay zero.
  assert_eq(only_c[3], b'\x00') catch {
    err => abort(err.to_string())
  }
  assert_eq(only_c[15], b'\x00') catch {
    err => abort(err.to_string())
  }
  // 1.0f32 LE at offset 16: last byte 0x3F at 19.
  assert_eq(only_c[19], b'\x3f') catch {
    err => abort(err.to_string())
  }
  // Patching a scalar by name; 2.0f32 LE = 00 00 00 40.
  let only_a = @TypeGpu.patch_bytes(layout, @TypeGpu.AddressSpace::Uniform, [
    ("a", @TypeGpu.Value::ScalarF(2.0)),
  ])
  assert_eq(only_a[3], b'\x40') catch {
    err => abort(err.to_string())
  }
  assert_eq(only_a[19], b'\x00') catch {
    err => abort(err.to_string())
  }
  // Multiple fields in one patch, written in patch order.
  let both = @TypeGpu.patch_bytes(layout, @TypeGpu.AddressSpace::Uniform, [
    ("c", @TypeGpu.Value::VecOf([3.0, 0.0, 0.0, 0.0])),
    ("a", @TypeGpu.Value::ScalarF(2.0)),
  ])
  assert_eq(both[3], b'\x40') catch {
    err => abort(err.to_string())
  }
  assert_eq(both[18], b'\x40') catch {
    err => abort(err.to_string())
  }
  // Storage space: same offsets for this layout.
  let stored = @TypeGpu.patch_bytes(layout, @TypeGpu.AddressSpace::Storage, [
    ("b", @TypeGpu.Value::ScalarF(1.0)),
  ])
  assert_eq(stored.length(), 32) catch {
    err => abort(err.to_string())
  }
  assert_eq(stored[7], b'\x3f') catch {
    err => abort(err.to_string())
  }
}

///|
test "declare2 alignment, contiguity, and longest prefix" {
  let uni = @TypeGpu.AddressSpace::Uniform
  let sto = @TypeGpu.AddressSpace::Storage
  // alignment_of mirrors schema align_of.
  assert_eq(@TypeGpu.alignment_of(@TypeGpu.Layout::F32, uni), 4) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.alignment_of(@TypeGpu.Layout::Vec2f, uni), 8) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.alignment_of(@TypeGpu.Layout::Vec3f, uni), 16) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.alignment_of(@TypeGpu.Layout::Vec3h, uni), 8) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.alignment_of(@TypeGpu.Layout::Mat2f, uni), 8) catch {
    err => abort(err.to_string())
  }
  assert_eq(
    @TypeGpu.alignment_of(
      @TypeGpu.Layout::ArrayOf(@TypeGpu.Layout::F32, 4),
      uni,
    ),
    16,
  ) catch {
    err => abort(err.to_string())
  }
  assert_eq(
    @TypeGpu.alignment_of(
      @TypeGpu.Layout::ArrayOf(@TypeGpu.Layout::F32, 4),
      sto,
    ),
    4,
  ) catch {
    err => abort(err.to_string())
  }
  assert_eq(
    @TypeGpu.alignment_of(
      @TypeGpu.StructOf("S", [
        ("a", @TypeGpu.Layout::F32),
        ("v", @TypeGpu.Layout::Vec4f),
      ]),
      uni,
    ),
    16,
  ) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.alignment_of(@TypeGpu.StructOf("E", []), uni), 4) catch {
    err => abort(err.to_string())
  }
  assert_eq(
    @TypeGpu.alignment_of(@TypeGpu.Aligned(32, @TypeGpu.Layout::F32), uni),
    32,
  ) catch {
    err => abort(err.to_string())
  }
  // is_contiguous: leaves (vec3 forms and Mat3f excluded).
  assert_eq(@TypeGpu.is_contiguous(@TypeGpu.Layout::F32, uni), true) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.is_contiguous(@TypeGpu.Layout::Vec2f, uni), true) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.is_contiguous(@TypeGpu.Layout::Vec3f, uni), false) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.is_contiguous(@TypeGpu.Layout::Vec4f, uni), true) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.is_contiguous(@TypeGpu.Layout::Mat4f, uni), true) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.is_contiguous(@TypeGpu.Layout::Mat3f, uni), false) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.is_contiguous(@TypeGpu.Layout::F16, uni), true) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.is_contiguous(@TypeGpu.Layout::Vec3h, sto), false) catch {
    err => abort(err.to_string())
  }
  // Arrays depend on the space's element stride.
  let f32_arr = @TypeGpu.Layout::ArrayOf(@TypeGpu.Layout::F32, 4)
  assert_eq(@TypeGpu.is_contiguous(f32_arr, sto), true) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.is_contiguous(f32_arr, uni), false) catch {
    err => abort(err.to_string())
  }
  assert_eq(
    @TypeGpu.is_contiguous(
      @TypeGpu.Layout::ArrayOf(@TypeGpu.Layout::Vec4f, 2),
      uni,
    ),
    true,
  ) catch {
    err => abort(err.to_string())
  }
  assert_eq(
    @TypeGpu.is_contiguous(
      @TypeGpu.Layout::ArrayOf(@TypeGpu.Layout::Vec3f, 2),
      sto,
    ),
    false,
  ) catch {
    err => abort(err.to_string())
  }
  assert_eq(
    @TypeGpu.is_contiguous(@TypeGpu.DisarrayOf(@TypeGpu.Layout::F32, 3), uni),
    true,
  ) catch {
    err => abort(err.to_string())
  }
  // Structs: internal padding or trailing round-up breaks it.
  let pair = @TypeGpu.StructOf("Pair", [
    ("a", @TypeGpu.Layout::F32),
    ("b", @TypeGpu.Layout::F32),
  ])
  assert_eq(@TypeGpu.is_contiguous(pair, uni), true) catch {
    err => abort(err.to_string())
  }
  let padded = @TypeGpu.StructOf("Padded", [
    ("a", @TypeGpu.Layout::F32),
    ("b", @TypeGpu.Layout::Vec2f),
  ])
  assert_eq(@TypeGpu.is_contiguous(padded, uni), false) catch {
    err => abort(err.to_string())
  }
  let vec2s = @TypeGpu.StructOf("Vec2s", [
    ("v", @TypeGpu.Layout::Vec2f),
    ("w", @TypeGpu.Layout::Vec2f),
  ])
  assert_eq(@TypeGpu.is_contiguous(vec2s, uni), true) catch {
    err => abort(err.to_string())
  }
  let trailing = @TypeGpu.StructOf("Trailing", [
    ("pos", @TypeGpu.Layout::Vec4f),
    ("uv", @TypeGpu.Layout::Vec2f),
  ])
  assert_eq(@TypeGpu.is_contiguous(trailing, uni), false) catch {
    err => abort(err.to_string())
  }
  // longest_contiguous_prefix stops at the first padding gap.
  assert_eq(@TypeGpu.longest_contiguous_prefix(@TypeGpu.Layout::F32, uni), 4) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.longest_contiguous_prefix(@TypeGpu.Layout::Vec3f, uni), 12) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.longest_contiguous_prefix(@TypeGpu.Layout::Mat3f, uni), 12) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.longest_contiguous_prefix(padded, uni), 4) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.longest_contiguous_prefix(pair, uni), 8) catch {
    err => abort(err.to_string())
  }
  let three = @TypeGpu.StructOf("Three", [
    ("v", @TypeGpu.Layout::Vec2f),
    ("x", @TypeGpu.Layout::F32),
    ("c", @TypeGpu.Layout::Vec4f),
  ])
  assert_eq(@TypeGpu.longest_contiguous_prefix(three, uni), 12) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.longest_contiguous_prefix(f32_arr, uni), 4) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.longest_contiguous_prefix(f32_arr, sto), 16) catch {
    err => abort(err.to_string())
  }
  assert_eq(
    @TypeGpu.longest_contiguous_prefix(
      @TypeGpu.Layout::ArrayOf(@TypeGpu.Layout::Vec3f, 3),
      uni,
    ),
    12,
  ) catch {
    err => abort(err.to_string())
  }
  assert_eq(
    @TypeGpu.longest_contiguous_prefix(
      @TypeGpu.DisarrayOf(@TypeGpu.Layout::F32, 3),
      uni,
    ),
    12,
  ) catch {
    err => abort(err.to_string())
  }
  // Depth-first: a gap inside a nested struct stops the prefix there.
  let nested = @TypeGpu.StructOf("Outer", [
    (
      "inner",
      @TypeGpu.StructOf("Inner", [
        ("a", @TypeGpu.Layout::F32),
        ("b", @TypeGpu.Layout::Vec2f),
      ]),
    ),
    ("x", @TypeGpu.Layout::F32),
  ])
  assert_eq(@TypeGpu.longest_contiguous_prefix(nested, uni), 4) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.is_contiguous(nested, uni), false) catch {
    err => abort(err.to_string())
  }
}

///|
test "declare2 named layout and bind group on FakeExecutor" {
  let fake = @gpu.FakeExecutor::new()
  let device = @gpu.GpuDevice::new(fake)
  let layout = @TypeGpu.StructOf("Params", [("t", @TypeGpu.Layout::F32)])
  let arr = @TypeGpu.f32_array_layout(2)
  let uni = @TypeGpu.create_uniform_buffer(
    device,
    layout,
    @TypeGpu.Value::FieldsOf([@TypeGpu.Value::ScalarF(1.0)]),
  )
  let sto = @TypeGpu.create_storage_buffer(
    device,
    arr,
    @TypeGpu.Value::ElemsOf([
      @TypeGpu.Value::ScalarF(5.0),
      @TypeGpu.Value::ScalarF(6.0),
    ]),
  )
  let tex = @TypeGpu.create_texture2(
    device,
    2,
    2,
    @gpu.TextureFormat::RGBA8Unorm,
  )
  let view = tex.create_view()
  let samp = @TypeGpu.create_sampler2(device, @TypeGpu.SamplerProps::new())
  let named = @TypeGpu.bind_group_layout_named(
    device,
    [
      ("params", @TypeGpu.DeclaredBinding::UniformBuffer(uni, layout)),
      ("data", @TypeGpu.DeclaredBinding::StorageBuffer(sto, arr)),
      ("tex", @TypeGpu.DeclaredBinding::TextureView(view)),
      ("samp", @TypeGpu.DeclaredBinding::Sampler(samp)),
    ],
    visibility=@gpu.SHADER_STAGE_COMPUTE,
    index=2U,
    label="g0",
  )
  assert_eq(named.index, 2U) catch {
    err => abort(err.to_string())
  }
  assert_eq(named.binding_index("params"), Some(0U)) catch {
    err => abort(err.to_string())
  }
  assert_eq(named.binding_index("data"), Some(1U)) catch {
    err => abort(err.to_string())
  }
  assert_eq(named.binding_index("tex"), Some(2U)) catch {
    err => abort(err.to_string())
  }
  assert_eq(named.binding_index("samp"), Some(3U)) catch {
    err => abort(err.to_string())
  }
  assert_eq(named.binding_index("missing") is None, true) catch {
    err => abort(err.to_string())
  }
  assert_eq(named.names.get("tex"), Some(2U)) catch {
    err => abort(err.to_string())
  }
  // Values resolve by name in any order; a subset is allowed (the
  // backend validates completeness). Missing names abort, so only
  // the happy path + lookup are exercised here.
  let bg = @TypeGpu.create_bind_group_named(device, named, [
    ("samp", @TypeGpu.DeclaredBinding::Sampler(samp)),
    ("params", @TypeGpu.as_uniform_binding(uni, layout)),
    ("data", @TypeGpu.as_storage_binding(sto, arr)),
    ("tex", @TypeGpu.DeclaredBinding::TextureView(view)),
  ])
  ignore(bg)
  // Read-only storage + comparison sampler entries, with per-entry
  // visibilities.
  let csamp = @TypeGpu.create_comparison_sampler2(
    device,
    @TypeGpu.SamplerProps::new(),
  )
  let named2 = @TypeGpu.bind_group_layout_named(
    device,
    [
      ("ro", @TypeGpu.DeclaredBinding::ReadonlyStorageBuffer(sto, arr)),
      ("cmp", @TypeGpu.DeclaredBinding::ComparisonSampler(csamp)),
    ],
    visibilities=[@gpu.SHADER_STAGE_COMPUTE, @gpu.SHADER_STAGE_FRAGMENT],
  )
  let bg2 = @TypeGpu.create_bind_group_named(device, named2, [
    ("ro", @TypeGpu.as_readonly_storage_binding(sto, arr)),
    ("cmp", @TypeGpu.DeclaredBinding::ComparisonSampler(csamp)),
  ])
  ignore(bg2)
  uni.destroy()
  sto.destroy()
  tex.destroy()
}

///|
test "declare2 create_buffer2 honors raw usages and space minimums" {
  let fake = @gpu.FakeExecutor::new()
  let device = @gpu.GpuDevice::new(fake)
  let arr = @TypeGpu.f32_array_layout(2)
  let vals = @TypeGpu.Value::ElemsOf([
    @TypeGpu.Value::ScalarF(5.0),
    @TypeGpu.Value::ScalarF(6.0),
  ])
  // Storage bit: storage packing (8 bytes, no uniform minimum).
  let sto = @TypeGpu.create_buffer2(
    device,
    arr,
    vals,
    @gpu.BUFFER_USAGE_STORAGE | @gpu.BUFFER_USAGE_COPY_SRC,
    label="sto2",
  )
  assert_eq(sto.size(), 8UL) catch {
    err => abort(err.to_string())
  }
  assert_eq(sto.usage() & @gpu.BUFFER_USAGE_STORAGE, @gpu.BUFFER_USAGE_STORAGE) catch {
    err => abort(err.to_string())
  }
  assert_eq(
    sto.usage() & @gpu.BUFFER_USAGE_COPY_SRC,
    @gpu.BUFFER_USAGE_COPY_SRC,
  ) catch {
    err => abort(err.to_string())
  }
  // COPY_DST is always OR-ed in for the initial upload.
  assert_eq(
    sto.usage() & @gpu.BUFFER_USAGE_COPY_DST,
    @gpu.BUFFER_USAGE_COPY_DST,
  ) catch {
    err => abort(err.to_string())
  }
  let sto_read = sto.read()
  assert_eq(sto_read[7], b'\x40') catch {
    err => abort(err.to_string())
  }
  // No storage bit: uniform packing with the 16-byte minimum.
  let small = @TypeGpu.StructOf("Small", [("t", @TypeGpu.Layout::F32)])
  let uni = @TypeGpu.create_buffer2(
    device,
    small,
    @TypeGpu.Value::FieldsOf([@TypeGpu.Value::ScalarF(1.0)]),
    @gpu.BUFFER_USAGE_UNIFORM,
  )
  assert_eq(uni.size(), 16UL) catch {
    err => abort(err.to_string())
  }
  // Vertex usage with a Vec3f payload: uniform-space size (16).
  let vert = @TypeGpu.create_buffer2(
    device,
    @TypeGpu.Layout::Vec3f,
    @TypeGpu.Value::VecOf([1.0, 2.0, 3.0]),
    @gpu.BUFFER_USAGE_VERTEX,
  )
  assert_eq(vert.size(), 16UL) catch {
    err => abort(err.to_string())
  }
  assert_eq(vert.usage() & @gpu.BUFFER_USAGE_VERTEX, @gpu.BUFFER_USAGE_VERTEX) catch {
    err => abort(err.to_string())
  }
  let vert_read = vert.read()
  assert_eq(vert_read[3], b'\x3f') catch {
    err => abort(err.to_string())
  }
  assert_eq(vert_read[11], b'\x40') catch {
    err => abort(err.to_string())
  }
  // Pure size computation behind create_buffer2.
  assert_eq(
    @TypeGpu.buffer_size_for_usages(
      @TypeGpu.Layout::F32,
      @gpu.BUFFER_USAGE_STORAGE,
    ),
    4,
  ) catch {
    err => abort(err.to_string())
  }
  assert_eq(
    @TypeGpu.buffer_size_for_usages(
      @TypeGpu.Layout::F32,
      @gpu.BUFFER_USAGE_UNIFORM,
    ),
    16,
  ) catch {
    err => abort(err.to_string())
  }
  assert_eq(
    @TypeGpu.buffer_size_for_usages(
      @TypeGpu.Layout::ArrayOf(@TypeGpu.Layout::F32, 4),
      @gpu.BUFFER_USAGE_VERTEX,
    ),
    64,
  ) catch {
    err => abort(err.to_string())
  }
  sto.destroy()
  uni.destroy()
  vert.destroy()
}

///|
test "declare2 texture and sampler creation on FakeExecutor" {
  let fake = @gpu.FakeExecutor::new()
  let device = @gpu.GpuDevice::new(fake)
  // Defaults: sampled + uploadable, 1 mip, 1 sample, D2.
  let tex = @TypeGpu.create_texture2(
    device,
    4,
    3,
    @gpu.TextureFormat::RGBA8Unorm,
  )
  assert_eq(tex.width(), 4U) catch {
    err => abort(err.to_string())
  }
  assert_eq(tex.height(), 3U) catch {
    err => abort(err.to_string())
  }
  assert_eq(tex.format(), @gpu.TextureFormat::RGBA8Unorm) catch {
    err => abort(err.to_string())
  }
  assert_eq(tex.mip_level_count(), 1U) catch {
    err => abort(err.to_string())
  }
  assert_eq(tex.sample_count(), 1U) catch {
    err => abort(err.to_string())
  }
  assert_eq(tex.dimension(), @gpu.TextureDimension::D2) catch {
    err => abort(err.to_string())
  }
  assert_eq(
    tex.usage(),
    @gpu.TEXTURE_USAGE_TEXTURE_BINDING | @gpu.TEXTURE_USAGE_COPY_DST,
  ) catch {
    err => abort(err.to_string())
  }
  // Explicit usages/mips/samples pass through.
  let rt = @TypeGpu.create_texture2(
    device,
    8,
    8,
    @gpu.TextureFormat::RGBA8Unorm,
    usages=@gpu.TEXTURE_USAGE_RENDER_ATTACHMENT,
    mip_level_count=3,
    sample_count=4,
    label="rt",
  )
  assert_eq(rt.mip_level_count(), 3U) catch {
    err => abort(err.to_string())
  }
  assert_eq(rt.sample_count(), 4U) catch {
    err => abort(err.to_string())
  }
  assert_eq(rt.usage(), @gpu.TEXTURE_USAGE_RENDER_ATTACHMENT) catch {
    err => abort(err.to_string())
  }
  let view = tex.create_view()
  ignore(view)
  // SamplerProps defaults mirror @gpu.create_sampler defaults.
  let props = @TypeGpu.default_sampler_props()
  assert_eq(props.address_mode_u, @gpu.AddressMode::ClampToEdge) catch {
    err => abort(err.to_string())
  }
  assert_eq(props.compare is None, true) catch {
    err => abort(err.to_string())
  }
  assert_eq(props.max_anisotropy, 1U) catch {
    err => abort(err.to_string())
  }
  assert_eq(props.lod_max_clamp, 32.0) catch {
    err => abort(err.to_string())
  }
  let samp = @TypeGpu.create_sampler2(device, props)
  ignore(samp)
  let fancy = @TypeGpu.create_sampler2(
    device,
    @TypeGpu.SamplerProps::new(
      address_mode_u=@gpu.AddressMode::Repeat,
      address_mode_v=@gpu.AddressMode::MirrorRepeat,
      mag_filter=@gpu.FilterMode::Linear,
      min_filter=@gpu.FilterMode::Linear,
      mipmap_filter=@gpu.MipmapFilterMode::Linear,
      max_anisotropy=4U,
    ),
  )
  ignore(fancy)
  let csamp = @TypeGpu.create_comparison_sampler2(
    device,
    @TypeGpu.SamplerProps::new(compare=@gpu.CompareFunction::Less),
  )
  ignore(csamp)
  tex.destroy()
  rt.destroy()
}

///|
test "declare min_binding_size_of runtime arrays" {
  assert_eq(
    @TypeGpu.min_binding_size_of(
      @TypeGpu.Layout::RuntimeArrayOf(@TypeGpu.Layout::Vec4f),
      @TypeGpu.AddressSpace::Storage,
    ),
    16,
  ) catch {
    err => abort(err.to_string())
  }
  let buf = @TypeGpu.Layout::StructOf("BufRt", [
    ("n", @TypeGpu.Layout::U32),
    ("data", @TypeGpu.Layout::RuntimeArrayOf(@TypeGpu.Layout::F32)),
  ])
  assert_eq(
    @TypeGpu.min_binding_size_of(buf, @TypeGpu.AddressSpace::Storage),
    8,
  ) catch {
    err => abort(err.to_string())
  }
  let patched = @TypeGpu.patch_bytes(
    buf,
    @TypeGpu.AddressSpace::Storage,
    [
      (
        "data",
        @TypeGpu.Value::ElemsOf([
          @TypeGpu.Value::ScalarF(1.0),
          @TypeGpu.Value::ScalarF(2.0),
        ]),
      ),
    ],
  )
  assert_eq(patched.length() >= 12, true) catch {
    err => abort(err.to_string())
  }
  assert_eq(
    @TypeGpu.unpack(buf, @TypeGpu.AddressSpace::Storage, patched),
    @TypeGpu.Value::FieldsOf([
      @TypeGpu.Value::ScalarU(0U),
      @TypeGpu.Value::ElemsOf([
        @TypeGpu.Value::ScalarF(1.0),
        @TypeGpu.Value::ScalarF(2.0),
      ]),
    ]),
  ) catch {
    err => abort(err.to_string())
  }
}
