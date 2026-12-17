///|
/// Schema layout goldens: sizes/alignments/offsets, WGSL types,
/// packed bytes, `Aligned`/`Sized` padding emission, packed
/// unstruct/disarray forms, and host-shareability.

///|
test "schema vec3u in struct: tail pad and offsets" {
  let fields : Array[(String, @TypeGpu.Layout)] = [
    ("a", @TypeGpu.Layout::F32),
    ("v", @TypeGpu.Layout::Vec3u),
    ("b", @TypeGpu.Layout::F32),
  ]
  let params = @TypeGpu.StructOf("ParamsU", fields)
  assert_eq(@TypeGpu.size_of(params, Uniform), 32) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.field_offsets(fields, Uniform), [0, 16, 28]) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.wgsl_type(@TypeGpu.Layout::Vec3u), "vec3<u32>") catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.align_of(@TypeGpu.Layout::Vec3u, Uniform), 16) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.size_of(@TypeGpu.Layout::Vec3u, Uniform), 12) catch {
    err => abort(err.to_string())
  }
  // Pack: vec3u components at 16/20/24, following f32 at 28.
  let bytes = @TypeGpu.pack(
    params,
    @TypeGpu.Value::FieldsOf([
      @TypeGpu.Value::ScalarF(0.0),
      @TypeGpu.Value::VecOf([1.0, 2.0, 3.0]),
      @TypeGpu.Value::ScalarF(4.0),
    ]),
  )
  assert_eq(bytes.length(), 32) catch {
    err => abort(err.to_string())
  }
  assert_eq(bytes[16], b'\x01')
  assert_eq(bytes[20], b'\x02')
  assert_eq(bytes[24], b'\x03')
  // 4.0f32 at 28..31 -> byte 31 = 0x40.
  assert_eq(bytes[31], b'\x40')
}

///|
test "schema integer vectors: sizes, aligns, wgsl types, pack" {
  assert_eq(@TypeGpu.size_of(@TypeGpu.Layout::Vec2i, Uniform), 8) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.size_of(@TypeGpu.Layout::Vec4u, Uniform), 16) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.align_of(@TypeGpu.Layout::Vec2i, Storage), 8) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.align_of(@TypeGpu.Layout::Vec4i, Storage), 16) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.wgsl_type(@TypeGpu.Layout::Vec2i), "vec2<i32>") catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.wgsl_type(@TypeGpu.Layout::Vec4u), "vec4<u32>") catch {
    err => abort(err.to_string())
  }
  let bytes = @TypeGpu.pack(
    @TypeGpu.Layout::Vec3i,
    @TypeGpu.Value::VecOf([-1.0, 2.0, -3.0]),
  )
  assert_eq(bytes.length(), 12) catch {
    err => abort(err.to_string())
  }
  // -1i32 LE = FF FF FF FF; 2i32 = 02 00 00 00 at offset 4;
  // -3i32 LE = FD FF FF FF at offset 8.
  assert_eq(bytes[0], b'\xff')
  assert_eq(bytes[4], b'\x02')
  assert_eq(bytes[8], b'\xfd')
  assert_eq(bytes[9], b'\xff')
}

///|
test "schema matrices: mat2f/mat3f sizes, aligns, wgsl, pack" {
  assert_eq(@TypeGpu.size_of(@TypeGpu.Layout::Mat2f, Uniform), 16) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.size_of(@TypeGpu.Layout::Mat3f, Uniform), 48) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.align_of(@TypeGpu.Layout::Mat2f, Uniform), 8) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.align_of(@TypeGpu.Layout::Mat3f, Uniform), 16) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.wgsl_type(@TypeGpu.Layout::Mat2f), "mat2x2<f32>") catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.wgsl_type(@TypeGpu.Layout::Mat3f), "mat3x3<f32>") catch {
    err => abort(err.to_string())
  }
  // Mat3f column-major: column 2 starts at byte 16 (4th component).
  let bytes = @TypeGpu.pack(
    @TypeGpu.Layout::Mat3f,
    @TypeGpu.Value::VecOf([0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
  )
  assert_eq(bytes.length(), 48) catch {
    err => abort(err.to_string())
  }
  // 4.0f32 LE = 00 00 80 40 at bytes 16..19; column tail pad zeroed.
  assert_eq(bytes[18], b'\x80')
  assert_eq(bytes[19], b'\x40')
  assert_eq(bytes[28], b'\x00')
}

///|
test "schema f16: sizes, aligns, wgsl, pack bytes" {
  assert_eq(@TypeGpu.size_of(@TypeGpu.Layout::F16, Uniform), 2) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.align_of(@TypeGpu.Layout::F16, Uniform), 2) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.size_of(@TypeGpu.Layout::Vec2h, Uniform), 4) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.size_of(@TypeGpu.Layout::Vec3h, Uniform), 6) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.size_of(@TypeGpu.Layout::Vec4h, Uniform), 8) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.align_of(@TypeGpu.Layout::Vec2h, Uniform), 4) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.align_of(@TypeGpu.Layout::Vec3h, Uniform), 8) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.align_of(@TypeGpu.Layout::Vec4h, Uniform), 8) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.wgsl_type(@TypeGpu.Layout::F16), "f16") catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.wgsl_type(@TypeGpu.Layout::Vec2h), "vec2<f16>") catch {
    err => abort(err.to_string())
  }
  // 1.0f16 = 0x3C00 -> LE 00 3C
  let one = @TypeGpu.pack(@TypeGpu.Layout::F16, @TypeGpu.Value::ScalarF(1.0))
  assert_eq(one.length(), 2) catch {
    err => abort(err.to_string())
  }
  assert_eq(one[0], b'\x00')
  assert_eq(one[1], b'\x3c')
  // -2.0f16 = 0xC000 -> LE 00 C0
  let neg_two = @TypeGpu.pack(
    @TypeGpu.Layout::F16,
    @TypeGpu.Value::ScalarF(-2.0),
  )
  assert_eq(neg_two[1], b'\xc0')
  // 0.5f16 = 0x3800 -> LE 00 38
  let half = @TypeGpu.pack(@TypeGpu.Layout::F16, @TypeGpu.Value::ScalarF(0.5))
  assert_eq(half[1], b'\x38')
  // Raw bits round-trip through ScalarH.
  let raw = @TypeGpu.pack(@TypeGpu.Layout::F16, @TypeGpu.Value::ScalarH(0x3C00))
  assert_eq(raw[1], b'\x3c')
  // vec2h components pack back-to-back.
  let v2 = @TypeGpu.pack(
    @TypeGpu.Layout::Vec2h,
    @TypeGpu.Value::VecOf([1.0, 0.5]),
  )
  assert_eq(v2.length(), 4) catch {
    err => abort(err.to_string())
  }
  assert_eq(v2[3], b'\x38')
}

///|
test "schema aligned field: offset and wgsl pad emission" {
  let fields : Array[(String, @TypeGpu.Layout)] = [
    ("a", @TypeGpu.Layout::F32),
    ("b", @TypeGpu.Layout::Aligned(16, @TypeGpu.Layout::F32)),
    ("c", @TypeGpu.Layout::F32),
  ]
  let s = @TypeGpu.StructOf("AlignedParams", fields)
  assert_eq(@TypeGpu.field_offsets(fields, Uniform), [0, 16, 20]) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.size_of(s, Uniform), 32) catch {
    err => abort(err.to_string())
  }
  assert_eq(
    @TypeGpu.align_of(
      @TypeGpu.Layout::Aligned(16, @TypeGpu.Layout::F32),
      Uniform,
    ),
    16,
  ) catch {
    err => abort(err.to_string())
  }
  // Alignment below the inner alignment clamps up to the inner align.
  assert_eq(
    @TypeGpu.align_of(
      @TypeGpu.Layout::Aligned(2, @TypeGpu.Layout::Vec3f),
      Uniform,
    ),
    16,
  ) catch {
    err => abort(err.to_string())
  }
  assert_eq(
    @TypeGpu.wgsl_struct(s),
    "struct AlignedParams {\n  a: f32,\n  @align(16) b: f32,\n  c: f32,\n}",
  ) catch {
    err => abort(err.to_string())
  }
  assert_eq(
    @TypeGpu.wgsl_type(@TypeGpu.Layout::Aligned(16, @TypeGpu.Layout::F32)),
    "f32",
  ) catch {
    err => abort(err.to_string())
  }
  // Pack: b lands at byte 16, pad bytes zeroed.
  let bytes = @TypeGpu.pack(
    s,
    @TypeGpu.Value::FieldsOf([
      @TypeGpu.Value::ScalarF(1.0),
      @TypeGpu.Value::ScalarF(2.0),
      @TypeGpu.Value::ScalarF(3.0),
    ]),
  )
  assert_eq(bytes.length(), 32) catch {
    err => abort(err.to_string())
  }
  assert_eq(bytes[4], b'\x00')
  // 2.0f32 at 16..19 -> byte 19 = 0x40
  assert_eq(bytes[19], b'\x40')
}

///|
test "schema sized field: trailing pad and clamped size" {
  let sized16 = @TypeGpu.Layout::Sized(16, @TypeGpu.Layout::F32)
  assert_eq(@TypeGpu.size_of(sized16, Uniform), 16) catch {
    err => abort(err.to_string())
  }
  // Requesting fewer bytes than the inner layout clamps up.
  assert_eq(
    @TypeGpu.size_of(@TypeGpu.Layout::Sized(2, @TypeGpu.Layout::F32), Uniform),
    4,
  ) catch {
    err => abort(err.to_string())
  }
  let fields : Array[(String, @TypeGpu.Layout)] = [
    ("a", sized16),
    ("b", @TypeGpu.Layout::F32),
  ]
  let s = @TypeGpu.StructOf("SizedParams", fields)
  assert_eq(@TypeGpu.field_offsets(fields, Uniform), [0, 16]) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.size_of(s, Uniform), 20) catch {
    err => abort(err.to_string())
  }
  assert_eq(
    @TypeGpu.wgsl_struct(s),
    "struct SizedParams {\n  @size(16) a: f32,\n  b: f32,\n}",
  ) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.wgsl_type(sized16), "f32") catch {
    err => abort(err.to_string())
  }
  // Pack: b at byte 16, sized trailing pad zeroed.
  let bytes = @TypeGpu.pack(
    s,
    @TypeGpu.Value::FieldsOf([
      @TypeGpu.Value::ScalarF(1.0),
      @TypeGpu.Value::ScalarF(2.0),
    ]),
  )
  assert_eq(bytes[19], b'\x40')
}

///|
test "schema unstructof: packed offsets, size, pack bytes" {
  let fields : Array[(String, @TypeGpu.Layout)] = [
    ("a", @TypeGpu.Layout::F32),
    ("v", @TypeGpu.Layout::Vec3f),
    ("b", @TypeGpu.Layout::F32),
  ]
  let u = @TypeGpu.Layout::UnstructOf(fields)
  // Packed: a@0, v@4 (12 bytes, no tail pad), b@16; total 20.
  assert_eq(@TypeGpu.size_of(u, Uniform), 20) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.align_of(u, Uniform), 1) catch {
    err => abort(err.to_string())
  }
  let u_aligned = @TypeGpu.Layout::UnstructOf([
    ("a", @TypeGpu.Layout::Aligned(16, @TypeGpu.Layout::F32)),
    ("b", @TypeGpu.Layout::Vec3f),
  ])
  assert_eq(@TypeGpu.align_of(u_aligned, Uniform), 16) catch {
    err => abort(err.to_string())
  }
  assert_eq(
    @TypeGpu.wgsl_struct(u),
    "struct Unstruct {\n  a: f32,\n  v: vec3f,\n  b: f32,\n}",
  ) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.wgsl_type(u), "Unstruct") catch {
    err => abort(err.to_string())
  }
  let bytes = @TypeGpu.pack(
    u,
    @TypeGpu.Value::FieldsOf([
      @TypeGpu.Value::ScalarF(1.0),
      @TypeGpu.Value::VecOf([2.0, 3.0, 4.0]),
      @TypeGpu.Value::ScalarF(5.0),
    ]),
  )
  assert_eq(bytes.length(), 20) catch {
    err => abort(err.to_string())
  }
  // 2.0f32 at byte 4 (v.x), 5.0f32 at byte 16 (b) -> 0x40 at 19.
  assert_eq(bytes[7], b'\x40')
  assert_eq(bytes[19], b'\x40')
}

///|
test "schema disarrayof: packed stride vs arrayof stride" {
  let dis = @TypeGpu.Layout::DisarrayOf(@TypeGpu.Layout::Vec3f, 3)
  let arr = @TypeGpu.Layout::ArrayOf(@TypeGpu.Layout::Vec3f, 3)
  assert_eq(@TypeGpu.stride_of(dis, Storage), 12) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.size_of(dis, Storage), 36) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.stride_of(arr, Storage), 16) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.size_of(arr, Storage), 48) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.wgsl_type(dis), "array<vec3f, 3>") catch {
    err => abort(err.to_string())
  }
  // Packed elements back-to-back: second vec3 x-component at byte 12.
  let bytes = @TypeGpu.pack(
    dis,
    @TypeGpu.Value::ElemsOf([
      @TypeGpu.Value::VecOf([1.0, 0.0, 0.0]),
      @TypeGpu.Value::VecOf([7.0, 0.0, 0.0]),
      @TypeGpu.Value::VecOf([0.0, 0.0, 0.0]),
    ]),
    space=Storage,
  )
  assert_eq(bytes.length(), 36) catch {
    err => abort(err.to_string())
  }
  // 7.0f32 LE = 00 00 E0 40 at bytes 12..15.
  assert_eq(bytes[14], b'\xe0')
  assert_eq(bytes[15], b'\x40')
}

///|
test "schema arrayof stride: uniform vs storage (pinned)" {
  let arr = @TypeGpu.Layout::ArrayOf(@TypeGpu.Layout::F32, 4)
  // Both spaces use element alignment (align 4, stride 4, size 16);
  // uniform array shareability fails WGSL %16 stride rule.
  assert_eq(@TypeGpu.stride_of(arr, Uniform), 4) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.size_of(arr, Uniform), 16) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.align_of(arr, Uniform), 4) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.is_host_shareable(arr, Uniform), false) catch {
    err => abort(err.to_string())
  }
  // Storage: element alignment governs, stride 4 * 4 = 16.
  assert_eq(@TypeGpu.stride_of(arr, Storage), 4) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.size_of(arr, Storage), 16) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.align_of(arr, Storage), 4) catch {
    err => abort(err.to_string())
  }
  let aligned_arr = @TypeGpu.Layout::ArrayOf(
    @TypeGpu.Layout::Aligned(16, @TypeGpu.Layout::F32),
    4,
  )
  assert_eq(@TypeGpu.stride_of(aligned_arr, Uniform), 16) catch {
    err => abort(err.to_string())
  }
  // Decorated array elements are forbidden by WGSL; wrap in a StructOf instead.
  assert_eq(@TypeGpu.is_host_shareable(aligned_arr, Uniform), false) catch {
    err => abort(err.to_string())
  }
  let struct_cell_arr = @TypeGpu.Layout::ArrayOf(
    @TypeGpu.StructOf("AlignedCell", [
      ("v", @TypeGpu.Layout::Aligned(16, @TypeGpu.Layout::F32)),
    ]),
    4,
  )
  assert_eq(@TypeGpu.is_host_shareable(struct_cell_arr, Uniform), true) catch {
    err => abort(err.to_string())
  }
  let vec4_arr = @TypeGpu.Layout::ArrayOf(@TypeGpu.Layout::Vec4f, 4)
  assert_eq(@TypeGpu.stride_of(vec4_arr, Uniform), 16) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.is_host_shareable(vec4_arr, Uniform), true) catch {
    err => abort(err.to_string())
  }
}

///|
test "schema is_host_shareable matrix" {
  assert_eq(@TypeGpu.is_host_shareable(@TypeGpu.Layout::F32, Uniform), true) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.is_host_shareable(@TypeGpu.Layout::Bool, Uniform), false) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.is_host_shareable(@TypeGpu.Layout::Bool, Storage), false) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.is_host_shareable(@TypeGpu.Layout::Vec3f, Uniform), true) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.is_host_shareable(@TypeGpu.Layout::Mat3f, Storage), true) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.is_host_shareable(@TypeGpu.Layout::F16, Uniform), true) catch {
    err => abort(err.to_string())
  }
  assert_eq(
    @TypeGpu.is_host_shareable(
      @TypeGpu.Layout::ArrayOf(@TypeGpu.Layout::Bool, 2),
      Uniform,
    ),
    false,
  ) catch {
    err => abort(err.to_string())
  }
  assert_eq(
    @TypeGpu.is_host_shareable(
      @TypeGpu.StructOf("WithBool", [("b", @TypeGpu.Layout::Bool)]),
      Uniform,
    ),
    false,
  ) catch {
    err => abort(err.to_string())
  }
  assert_eq(
    @TypeGpu.is_host_shareable(
      @TypeGpu.StructOf("Plain", [("x", @TypeGpu.Layout::F32)]),
      Uniform,
    ),
    true,
  ) catch {
    err => abort(err.to_string())
  }
  assert_eq(
    @TypeGpu.is_host_shareable(
      @TypeGpu.Layout::UnstructOf([("x", @TypeGpu.Layout::F32)]),
      Uniform,
    ),
    false,
  ) catch {
    err => abort(err.to_string())
  }
  assert_eq(
    @TypeGpu.is_host_shareable(
      @TypeGpu.Layout::DisarrayOf(@TypeGpu.Layout::F32, 2),
      Storage,
    ),
    false,
  ) catch {
    err => abort(err.to_string())
  }
  assert_eq(
    @TypeGpu.is_host_shareable(
      @TypeGpu.Layout::Aligned(16, @TypeGpu.Layout::Bool),
      Uniform,
    ),
    false,
  ) catch {
    err => abort(err.to_string())
  }
  assert_eq(
    @TypeGpu.is_host_shareable(
      @TypeGpu.Layout::Sized(16, @TypeGpu.Layout::F32),
      Uniform,
    ),
    true,
  ) catch {
    err => abort(err.to_string())
  }
}

///|
test "schema runtime array: size/align/stride/wgsl pins" {
  let rt_f32 = @TypeGpu.Layout::RuntimeArrayOf(@TypeGpu.Layout::F32)
  // Fixed size is 0 in both spaces (elements sized at buffer
  // creation as stride * count, not here).
  assert_eq(@TypeGpu.size_of(rt_f32, Storage), 0) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.size_of(rt_f32, Uniform), 0) catch {
    err => abort(err.to_string())
  }
  assert_eq(
    @TypeGpu.size_of(
      @TypeGpu.Layout::RuntimeArrayOf(@TypeGpu.Layout::Vec3f),
      Storage,
    ),
    0,
  ) catch {
    err => abort(err.to_string())
  }
  // Alignment is the element alignment in both spaces — no
  // uniform bump (runtime arrays are illegal in uniform WGSL).
  assert_eq(@TypeGpu.align_of(rt_f32, Storage), 4) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.align_of(rt_f32, Uniform), 4) catch {
    err => abort(err.to_string())
  }
  assert_eq(
    @TypeGpu.align_of(
      @TypeGpu.Layout::RuntimeArrayOf(@TypeGpu.Layout::Vec3f),
      Uniform,
    ),
    16,
  ) catch {
    err => abort(err.to_string())
  }
  // Stride: element size rounded up to the (element-aligned)
  // runtime-array alignment — scalar stride 4 in both spaces
  // (a counted uniform array would stride 16), vec3f 12 -> 16.
  assert_eq(@TypeGpu.stride_of(rt_f32, Storage), 4) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.stride_of(rt_f32, Uniform), 4) catch {
    err => abort(err.to_string())
  }
  assert_eq(
    @TypeGpu.stride_of(
      @TypeGpu.Layout::RuntimeArrayOf(@TypeGpu.Layout::Vec3f),
      Storage,
    ),
    16,
  ) catch {
    err => abort(err.to_string())
  }
  assert_eq(
    @TypeGpu.stride_of(
      @TypeGpu.Layout::RuntimeArrayOf(@TypeGpu.Layout::Vec3f),
      Uniform,
    ),
    16,
  ) catch {
    err => abort(err.to_string())
  }
  // `Sized` around a runtime array reports the runtime stride.
  assert_eq(@TypeGpu.stride_of(@TypeGpu.Layout::Sized(16, rt_f32), Storage), 4) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.wgsl_type(rt_f32), "array<f32>") catch {
    err => abort(err.to_string())
  }
  assert_eq(
    @TypeGpu.wgsl_type(@TypeGpu.Layout::RuntimeArrayOf(@TypeGpu.Layout::Vec3f)),
    "array<vec3f>",
  ) catch {
    err => abort(err.to_string())
  }
}

///|
test "schema runtime array in struct: trailing offsets and wgsl" {
  let fields : Array[(String, @TypeGpu.Layout)] = [
    ("n", @TypeGpu.Layout::U32),
    ("data", @TypeGpu.Layout::RuntimeArrayOf(@TypeGpu.Layout::F32)),
  ]
  let buf = @TypeGpu.StructOf("Buf", fields)
  assert_eq(@TypeGpu.field_offsets(fields, Storage), [0, 4]) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.field_offsets(fields, Uniform), [0, 4]) catch {
    err => abort(err.to_string())
  }
  // Fixed struct size excludes the runtime elements entirely.
  assert_eq(@TypeGpu.size_of(buf, Storage), 4) catch {
    err => abort(err.to_string())
  }
  assert_eq(
    @TypeGpu.wgsl_struct(buf),
    "struct Buf {\n  n: u32,\n  data: array<f32>,\n}",
  ) catch {
    err => abort(err.to_string())
  }
  // Alignment pad before the trailing member still applies:
  // vec3f member occupies 12 fixed bytes, runtime member at 12.
  let fields2 : Array[(String, @TypeGpu.Layout)] = [
    ("v", @TypeGpu.Layout::Vec3f),
    ("data", @TypeGpu.Layout::RuntimeArrayOf(@TypeGpu.Layout::F32)),
  ]
  assert_eq(@TypeGpu.field_offsets(fields2, Storage), [0, 12]) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.size_of(@TypeGpu.StructOf("Buf2", fields2), Storage), 16) catch {
    err => abort(err.to_string())
  }
  // Non-trailing runtime array (WGSL-invalid, caller's problem):
  // offsets stay deterministic — it contributes 0 fixed bytes,
  // so the following field lands at offset 0.
  let fields3 : Array[(String, @TypeGpu.Layout)] = [
    ("data", @TypeGpu.Layout::RuntimeArrayOf(@TypeGpu.Layout::F32)),
    ("b", @TypeGpu.Layout::F32),
  ]
  assert_eq(@TypeGpu.field_offsets(fields3, Storage), [0, 0]) catch {
    err => abort(err.to_string())
  }
}

///|
test "schema runtime array pack: elems at stride offsets" {
  let rt_f32 = @TypeGpu.Layout::RuntimeArrayOf(@TypeGpu.Layout::F32)
  let bytes = @TypeGpu.pack(
    rt_f32,
    @TypeGpu.Value::ElemsOf([
      @TypeGpu.Value::ScalarF(1.0),
      @TypeGpu.Value::ScalarF(2.0),
      @TypeGpu.Value::ScalarF(3.0),
    ]),
    space=Storage,
  )
  // 3 elements * stride 4; `pack` does not pad/truncate to the
  // fixed size (0) — the items define the length.
  assert_eq(bytes.length(), 12) catch {
    err => abort(err.to_string())
  }
  // 1.0f32 LE at 0..3 -> byte 3 = 0x3F; 2.0 at 4..7 -> 0x40 at 7;
  // 3.0f32 at 8..11 -> 00 00 40 40.
  assert_eq(bytes[3], b'\x3f')
  assert_eq(bytes[7], b'\x40')
  assert_eq(bytes[10], b'\x40')
  assert_eq(bytes[11], b'\x40')
  // Empty runtime array packs to zero bytes.
  let empty = @TypeGpu.pack(rt_f32, @TypeGpu.Value::ElemsOf([]), space=Storage)
  assert_eq(empty.length(), 0) catch {
    err => abort(err.to_string())
  }
  // Vec3f elements stride 16 (not the packed 12): second element
  // starts at byte 16, stride pad bytes 12..15 zeroed.
  let vbytes = @TypeGpu.pack(
    @TypeGpu.Layout::RuntimeArrayOf(@TypeGpu.Layout::Vec3f),
    @TypeGpu.Value::ElemsOf([
      @TypeGpu.Value::VecOf([1.0, 0.0, 0.0]),
      @TypeGpu.Value::VecOf([2.0, 0.0, 0.0]),
    ]),
    space=Storage,
  )
  assert_eq(vbytes.length(), 32) catch {
    err => abort(err.to_string())
  }
  assert_eq(vbytes[12], b'\x00')
  // 2.0f32 at 16..19 -> byte 19 = 0x40.
  assert_eq(vbytes[19], b'\x40')
}

///|
test "schema runtime array in struct pack and unpack round-trip" {
  let fields : Array[(String, @TypeGpu.Layout)] = [
    ("n", @TypeGpu.Layout::U32),
    ("data", @TypeGpu.Layout::RuntimeArrayOf(@TypeGpu.Layout::F32)),
  ]
  let buf = @TypeGpu.StructOf("Buf", fields)
  let value = @TypeGpu.Value::FieldsOf([
    @TypeGpu.Value::ScalarU(2U),
    @TypeGpu.Value::ElemsOf([
      @TypeGpu.Value::ScalarF(7.0),
      @TypeGpu.Value::ScalarF(8.0),
    ]),
  ])
  let bytes = @TypeGpu.pack(buf, value, space=Storage)
  // Fixed prefix (n at 0) + 2 runtime elements at stride 4 from
  // offset 4 — past the fixed struct size (4), which `pack`
  // never truncates to.
  assert_eq(bytes.length(), 12) catch {
    err => abort(err.to_string())
  }
  assert_eq(bytes[0], b'\x02')
  // 7.0f32 at 4..7 -> 00 00 E0 40; 8.0f32 at 8..11 -> .. 41 at 11.
  assert_eq(bytes[6], b'\xe0')
  assert_eq(bytes[7], b'\x40')
  assert_eq(bytes[11], b'\x41')
  // `declare.unpack` is the exact inverse: elements at stride
  // offsets from the field offset, count from remaining bytes.
  assert_eq(@TypeGpu.unpack(buf, Storage, bytes), value) catch {
    err => abort(err.to_string())
  }
  // Standalone runtime array round-trips the same way.
  let rt = @TypeGpu.Layout::RuntimeArrayOf(@TypeGpu.Layout::F32)
  let rt_value = @TypeGpu.Value::ElemsOf([
    @TypeGpu.Value::ScalarF(5.0),
    @TypeGpu.Value::ScalarF(6.0),
  ])
  let rt_bytes = @TypeGpu.pack(rt, rt_value, space=Storage)
  assert_eq(rt_bytes.length(), 8) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.unpack(rt, Storage, rt_bytes), rt_value) catch {
    err => abort(err.to_string())
  }
  assert_eq(
    @TypeGpu.unpack(rt, Storage, @TypeGpu.pack(rt, @TypeGpu.Value::ElemsOf([]))),
    @TypeGpu.Value::ElemsOf([]),
  ) catch {
    err => abort(err.to_string())
  }
}

///|
test "schema runtime array is_host_shareable matrix" {
  let rt_f32 = @TypeGpu.Layout::RuntimeArrayOf(@TypeGpu.Layout::F32)
  // Storage only: uniform runtime arrays are not WGSL-legal.
  assert_eq(@TypeGpu.is_host_shareable(rt_f32, Storage), true) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.is_host_shareable(rt_f32, Uniform), false) catch {
    err => abort(err.to_string())
  }
  // Inner shareability governs in storage.
  assert_eq(
    @TypeGpu.is_host_shareable(
      @TypeGpu.Layout::RuntimeArrayOf(@TypeGpu.Layout::Bool),
      Storage,
    ),
    false,
  ) catch {
    err => abort(err.to_string())
  }
  assert_eq(
    @TypeGpu.is_host_shareable(
      @TypeGpu.Layout::RuntimeArrayOf(@TypeGpu.Layout::Vec3f),
      Storage,
    ),
    true,
  ) catch {
    err => abort(err.to_string())
  }
  // Nested in a (trailing) struct member: the struct inherits
  // the space rule.
  let buf = @TypeGpu.StructOf("BufShare", [
    ("n", @TypeGpu.Layout::U32),
    ("data", rt_f32),
  ])
  assert_eq(@TypeGpu.is_host_shareable(buf, Storage), true) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.is_host_shareable(buf, Uniform), false) catch {
    err => abort(err.to_string())
  }
  // @size on a runtime-sized array is WGSL-illegal (naga:
  // "requires a type with creation-fixed footprint"), so Sized
  // does not defer — it rejects. Aligned preserves illegality in
  // Uniform (runtime arrays are storage-only regardless).
  assert_eq(
    @TypeGpu.is_host_shareable(@TypeGpu.Layout::Sized(16, rt_f32), Storage),
    false,
  ) catch {
    err => abort(err.to_string())
  }
  assert_eq(
    @TypeGpu.is_host_shareable(@TypeGpu.Layout::Aligned(16, rt_f32), Uniform),
    false,
  ) catch {
    err => abort(err.to_string())
  }
}
