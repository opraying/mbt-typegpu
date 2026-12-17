///|
/// Milestone 3 unit tests: new `Layout` variants (`U16`, `AtomicU32`, `AtomicI32`,
/// `Vec2b`/`Vec3b`/`Vec4b`, `RawBuffer`, `VertexPacked`), `is_loose`, vertex format
/// derivation, schema serialization round-trips, sparse `patch_ranges`, and high-level
/// typed runtime handles (`TypedBuffer`, `TypedTexture`, `ComputePipelineHandle`,
/// `GuardedComputePipeline`, `RenderPipelineHandle`, `TimestampQuerySet`,
/// `ExternalSlot` / `with_externals`).

///|
fn m3_approx(a : Double, b : Double, tol~ : Double = 1.0e-5) -> Bool {
  (a - b).abs() <= tol
}

///|
test "m3 schema: new Layout align/size/wgsl_type/host_shareable/is_loose" {
  assert_eq(@TypeGpu.align_of(@TypeGpu.Layout::U16, Uniform), 2)
  assert_eq(@TypeGpu.size_of(@TypeGpu.Layout::U16, Uniform), 2)
  assert_eq(@TypeGpu.wgsl_type(@TypeGpu.Layout::U16), "u16")
  assert_eq(@TypeGpu.is_host_shareable(@TypeGpu.Layout::U16, Uniform), false)
  assert_eq(@TypeGpu.is_host_shareable(@TypeGpu.Layout::U16, Storage), false)

  assert_eq(@TypeGpu.align_of(@TypeGpu.Layout::AtomicU32, Storage), 4)
  assert_eq(@TypeGpu.size_of(@TypeGpu.Layout::AtomicU32, Storage), 4)
  assert_eq(@TypeGpu.wgsl_type(@TypeGpu.Layout::AtomicU32), "atomic<u32>")
  assert_eq(@TypeGpu.wgsl_type(@TypeGpu.Layout::AtomicI32), "atomic<i32>")
  assert_eq(
    @TypeGpu.is_host_shareable(@TypeGpu.Layout::AtomicU32, Storage),
    true,
  )
  assert_eq(
    @TypeGpu.is_host_shareable(@TypeGpu.Layout::AtomicU32, Uniform),
    false,
  )
  assert_eq(
    @TypeGpu.is_host_shareable(@TypeGpu.Layout::AtomicI32, Storage),
    true,
  )
  assert_eq(
    @TypeGpu.is_host_shareable(@TypeGpu.Layout::AtomicI32, Uniform),
    false,
  )

  assert_eq(@TypeGpu.align_of(@TypeGpu.Layout::Vec2b, Storage), 8)
  assert_eq(@TypeGpu.size_of(@TypeGpu.Layout::Vec2b, Storage), 8)
  assert_eq(@TypeGpu.align_of(@TypeGpu.Layout::Vec3b, Storage), 16)
  assert_eq(@TypeGpu.size_of(@TypeGpu.Layout::Vec3b, Storage), 12)
  assert_eq(@TypeGpu.align_of(@TypeGpu.Layout::Vec4b, Storage), 16)
  assert_eq(@TypeGpu.size_of(@TypeGpu.Layout::Vec4b, Storage), 16)
  assert_eq(@TypeGpu.is_host_shareable(@TypeGpu.Layout::Vec3b, Storage), false)

  assert_eq(@TypeGpu.align_of(@TypeGpu.Layout::RawBuffer(10), Storage), 4)
  assert_eq(@TypeGpu.size_of(@TypeGpu.Layout::RawBuffer(10), Storage), 10)
  assert_eq(@TypeGpu.wgsl_type(@TypeGpu.Layout::RawBuffer(10)), "array<u32, 3>")
  assert_eq(
    @TypeGpu.is_host_shareable(@TypeGpu.Layout::RawBuffer(8), Uniform),
    true,
  )
  assert_eq(
    @TypeGpu.is_host_shareable(@TypeGpu.Layout::RawBuffer(6), Storage),
    false,
  )

  assert_eq(@TypeGpu.is_loose(@TypeGpu.Layout::VertexPacked(Unorm8x4)), true)
  assert_eq(
    @TypeGpu.is_loose(
      @TypeGpu.Layout::DisarrayOf(
        @TypeGpu.Layout::UnstructOf([("a", @TypeGpu.Layout::F32)]),
        2,
      ),
    ),
    true,
  )
  assert_eq(@TypeGpu.is_loose(@TypeGpu.Layout::Vec4f), false)
}

///|
test "m3 schema: U16, Atomics, Vec3b, RawBuffer pack/unpack roundtrips" {
  let b16 = @TypeGpu.pack(
    @TypeGpu.Layout::U16,
    @TypeGpu.Value::ScalarU(0x1234U),
    space=Storage,
  )
  assert_eq(b16.length(), 2)
  assert_eq(
    @TypeGpu.unpack(@TypeGpu.Layout::U16, Storage, b16),
    @TypeGpu.Value::ScalarU(0x1234U),
  )

  let ba_u = @TypeGpu.pack(
    @TypeGpu.Layout::AtomicU32,
    @TypeGpu.Value::ScalarU(42U),
    space=Storage,
  )
  assert_eq(
    @TypeGpu.unpack(@TypeGpu.Layout::AtomicU32, Storage, ba_u),
    @TypeGpu.Value::ScalarU(42U),
  )
  let ba_i = @TypeGpu.pack(
    @TypeGpu.Layout::AtomicI32,
    @TypeGpu.Value::ScalarI(-17L),
    space=Storage,
  )
  assert_eq(
    @TypeGpu.unpack(@TypeGpu.Layout::AtomicI32, Storage, ba_i),
    @TypeGpu.Value::ScalarI(-17L),
  )

  let bb3 = @TypeGpu.pack(
    @TypeGpu.Layout::Vec3b,
    @TypeGpu.Value::VecOf([1.0, 0.0, -3.0]),
    space=Storage,
  )
  assert_eq(
    @TypeGpu.unpack(@TypeGpu.Layout::Vec3b, Storage, bb3),
    @TypeGpu.Value::VecOf([1.0, 0.0, 1.0]),
  )

  let raw_l = @TypeGpu.Layout::RawBuffer(8)
  let raw_b = @TypeGpu.pack(
    raw_l,
    @TypeGpu.Value::ElemsOf([
      @TypeGpu.Value::ScalarU(10U),
      @TypeGpu.Value::ScalarU(20U),
      @TypeGpu.Value::ScalarU(255U),
    ]),
    space=Storage,
  )
  assert_eq(raw_b.length(), 8)
  assert_eq(
    @TypeGpu.unpack(raw_l, Storage, raw_b),
    @TypeGpu.Value::ElemsOf([
      @TypeGpu.Value::ScalarU(10U),
      @TypeGpu.Value::ScalarU(20U),
      @TypeGpu.Value::ScalarU(255U),
      @TypeGpu.Value::ScalarU(0U),
      @TypeGpu.Value::ScalarU(0U),
      @TypeGpu.Value::ScalarU(0U),
      @TypeGpu.Value::ScalarU(0U),
      @TypeGpu.Value::ScalarU(0U),
    ]),
  )
}

///|
test "m3 schema: all 18 packed vertex formats pack/unpack, clamp, round & vertex_layout_for" {
  // Specific byte checks
  let unorm8_clamp = @TypeGpu.pack(
    @TypeGpu.Layout::VertexPacked(Unorm8x4),
    @TypeGpu.Value::VecOf([1.7, 0.5, -0.2, 1.0]),
    space=Storage,
  )
  assert_eq(unorm8_clamp[0].to_int(), 255)
  assert_eq(unorm8_clamp[1].to_int(), 128)
  assert_eq(unorm8_clamp[2].to_int(), 0)
  assert_eq(unorm8_clamp[3].to_int(), 255)

  let snorm8_neg = @TypeGpu.pack(
    @TypeGpu.Layout::VertexPacked(Snorm8x2),
    @TypeGpu.Value::VecOf([-1.0, 1.0]),
    space=Storage,
  )
  assert_eq(snorm8_neg[0].to_int(), 0x81) // -127
  assert_eq(snorm8_neg[1].to_int(), 0x7F) // +127

  let uint16_clamp = @TypeGpu.pack(
    @TypeGpu.Layout::VertexPacked(Uint16x2),
    @TypeGpu.Value::VecOf([70000.0, -5.0]),
    space=Storage,
  )
  assert_eq((uint16_clamp[0].to_int(), uint16_clamp[1].to_int()), (255, 255))
  assert_eq((uint16_clamp[2].to_int(), uint16_clamp[3].to_int()), (0, 0))

  // Unorm10_10_10_2 exact bytes: r=1.0 (1023), g=0.0 (0), b=1.0 (1023), a=2/3 (2)
  // w = 1023 | (1023 << 20) | (2 << 30) = 0xBFF003FF
  let p10 = @TypeGpu.pack(
    @TypeGpu.Layout::VertexPacked(Unorm10_10_10_2),
    @TypeGpu.Value::VecOf([1.0, 0.0, 1.0, 2.0 / 3.0]),
    space=Storage,
  )
  assert_eq(
    (p10[0].to_int(), p10[1].to_int(), p10[2].to_int(), p10[3].to_int()),
    (0xFF, 0x03, 0xF0, 0xBF),
  )
  match
    @TypeGpu.unpack(
      @TypeGpu.Layout::VertexPacked(Unorm10_10_10_2),
      Storage,
      p10,
    ) {
    @TypeGpu.Value::VecOf(xs) => {
      assert_true(m3_approx(xs[0], 1.0))
      assert_true(m3_approx(xs[1], 0.0))
      assert_true(m3_approx(xs[2], 1.0))
      assert_true(m3_approx(xs[3], 2.0 / 3.0, tol=1.0e-3))
    }
    _ => abort("expected VecOf")
  }

  // Unorm8x4Bgra exact byte reorder [r,g,b,a] -> [b,g,r,a] and inverse
  let bgra = @TypeGpu.pack(
    @TypeGpu.Layout::VertexPacked(Unorm8x4Bgra),
    @TypeGpu.Value::VecOf([1.0, 0.0, 0.5, 0.25]),
    space=Storage,
  )
  assert_eq(
    (bgra[0].to_int(), bgra[1].to_int(), bgra[2].to_int(), bgra[3].to_int()),
    (128, 0, 255, 64),
  )
  match
    @TypeGpu.unpack(@TypeGpu.Layout::VertexPacked(Unorm8x4Bgra), Storage, bgra) {
    @TypeGpu.Value::VecOf(xs) => {
      assert_true(m3_approx(xs[0], 1.0))
      assert_true(m3_approx(xs[1], 0.0))
      assert_true(m3_approx(xs[2], 128.0 / 255.0, tol=1.0e-3))
      assert_true(m3_approx(xs[3], 64.0 / 255.0, tol=1.0e-3))
    }
    _ => abort("expected VecOf")
  }

  // All 16 standard WebGPU VertexFormats
  let std_cases : Array[
    (@TypeGpu.VertexPackedFormat, @gpu.VertexFormat, Array[Double], UInt32),
  ] = [
    (Unorm8x2, @gpu.VertexFormat::Unorm8x2, [0.0, 1.0], 2U),
    (Unorm8x4, @gpu.VertexFormat::Unorm8x4, [0.0, 0.5, 1.0, 0.25], 4U),
    (Snorm8x2, @gpu.VertexFormat::Snorm8x2, [-1.0, 0.5], 2U),
    (Snorm8x4, @gpu.VertexFormat::Snorm8x4, [-1.0, 0.0, 0.5, 1.0], 4U),
    (Uint8x2, @gpu.VertexFormat::Uint8x2, [3.0, 200.0], 2U),
    (Uint8x4, @gpu.VertexFormat::Uint8x4, [1.0, 2.0, 3.0, 4.0], 4U),
    (Sint8x2, @gpu.VertexFormat::Sint8x2, [-128.0, 127.0], 2U),
    (Sint8x4, @gpu.VertexFormat::Sint8x4, [-5.0, 0.0, 5.0, -100.0], 4U),
    (Unorm16x2, @gpu.VertexFormat::Unorm16x2, [0.25, 1.0], 4U),
    (Unorm16x4, @gpu.VertexFormat::Unorm16x4, [0.0, 0.25, 0.75, 1.0], 8U),
    (Snorm16x2, @gpu.VertexFormat::Snorm16x2, [-1.0, 0.5], 4U),
    (Snorm16x4, @gpu.VertexFormat::Snorm16x4, [-1.0, 0.0, 0.5, 1.0], 8U),
    (Uint16x2, @gpu.VertexFormat::Uint16x2, [1000.0, 65000.0], 4U),
    (Uint16x4, @gpu.VertexFormat::Uint16x4, [1.0, 2.0, 30000.0, 40000.0], 8U),
    (Sint16x2, @gpu.VertexFormat::Sint16x2, [-32000.0, 32000.0], 4U),
    (Sint16x4, @gpu.VertexFormat::Sint16x4, [-10.0, 0.0, 100.0, -30000.0], 8U),
  ]
  for item in std_cases {
    let (pfmt, expected_vfmt, sample, expected_stride) = item
    let l = @TypeGpu.Layout::VertexPacked(pfmt)
    let info = @TypeGpu.vertex_layout_for(l)
    assert_eq(info.stride, expected_stride)
    assert_eq(info.attribs[0].format, expected_vfmt)
    let packed = @TypeGpu.pack(l, @TypeGpu.Value::VecOf(sample), space=Storage)
    match @TypeGpu.unpack(l, Storage, packed) {
      @TypeGpu.Value::VecOf(out) =>
        for i in 0..<sample.length() {
          assert_true(m3_approx(out[i], sample[i], tol=0.02))
        }
      _ => abort("expected VecOf")
    }
  }

  let vert_l = @TypeGpu.Layout::DisarrayOf(
    @TypeGpu.Layout::UnstructOf([
      ("pos", @TypeGpu.Layout::Vec2f),
      ("color", @TypeGpu.Layout::VertexPacked(Unorm8x4)),
    ]),
    3,
  )
  let vinfo = @TypeGpu.vertex_layout_for(vert_l)
  assert_eq(vinfo.stride, 12U)
  assert_eq(vinfo.attribs[0].format, @gpu.VertexFormat::Float32x2)
  assert_eq(vinfo.attribs[0].offset, 0U)
  assert_eq(vinfo.attribs[1].format, @gpu.VertexFormat::Unorm8x4)
  assert_eq(vinfo.attribs[1].offset, 8U)
}

///|
test "panic m3 schema: Unorm10_10_10_2 aborts in vertex_layout_for" {
  ignore(
    @TypeGpu.vertex_layout_for(@TypeGpu.Layout::VertexPacked(Unorm10_10_10_2)),
  )
}

///|
test "m3 serial: roundtrip all new Layout variants" {
  let schemas : Array[@TypeGpu.Layout] = [
    @TypeGpu.Layout::U16,
    @TypeGpu.Layout::AtomicU32,
    @TypeGpu.Layout::AtomicI32,
    @TypeGpu.Layout::Vec2b,
    @TypeGpu.Layout::Vec3b,
    @TypeGpu.Layout::Vec4b,
    @TypeGpu.Layout::RawBuffer(12),
    @TypeGpu.Layout::VertexPacked(Unorm8x2),
    @TypeGpu.Layout::VertexPacked(Unorm8x4),
    @TypeGpu.Layout::VertexPacked(Snorm8x2),
    @TypeGpu.Layout::VertexPacked(Snorm8x4),
    @TypeGpu.Layout::VertexPacked(Uint8x2),
    @TypeGpu.Layout::VertexPacked(Uint8x4),
    @TypeGpu.Layout::VertexPacked(Sint8x2),
    @TypeGpu.Layout::VertexPacked(Sint8x4),
    @TypeGpu.Layout::VertexPacked(Unorm16x2),
    @TypeGpu.Layout::VertexPacked(Unorm16x4),
    @TypeGpu.Layout::VertexPacked(Snorm16x2),
    @TypeGpu.Layout::VertexPacked(Snorm16x4),
    @TypeGpu.Layout::VertexPacked(Uint16x2),
    @TypeGpu.Layout::VertexPacked(Uint16x4),
    @TypeGpu.Layout::VertexPacked(Sint16x2),
    @TypeGpu.Layout::VertexPacked(Sint16x4),
    @TypeGpu.Layout::VertexPacked(Unorm10_10_10_2),
    @TypeGpu.Layout::VertexPacked(Unorm8x4Bgra),
  ]
  for s in schemas {
    let encoded = @TypeGpu.serialize_schema(s)
    let decoded = @TypeGpu.deserialize_schema(encoded)
    assert_eq(decoded, s)
  }
}

///|
fn m3_apply_patches(base : Bytes, writes : Array[@TypeGpu.PatchWrite]) -> Bytes {
  let out = FixedArray::make(base.length(), b'\x00')
  for i in 0..<base.length() {
    out[i] = base[i]
  }
  for w in writes {
    for j in 0..<w.data.length() {
      out[w.offset + j] = w.data[j]
    }
  }
  out.unsafe_reinterpret_as_bytes()
}

///|
test "m3 patch_ranges: nested cam.pos, items[2].tint, runtime root [1].w, merge & overlap" {
  let cam_layout = @TypeGpu.Layout::StructOf("Cam", [
    ("pos", @TypeGpu.Layout::Vec4f),
    ("fov", @TypeGpu.Layout::F32),
  ])
  let item_layout = @TypeGpu.Layout::StructOf("Item", [
    ("pos", @TypeGpu.Layout::Vec4f),
    ("tint", @TypeGpu.Layout::Vec4f),
  ])
  let root_layout = @TypeGpu.Layout::StructOf("Scene", [
    ("cam", @TypeGpu.Layout::Aligned(16, cam_layout)),
    ("items", @TypeGpu.Layout::ArrayOf(item_layout, 3)),
    ("tail", @TypeGpu.Layout::F32),
    ("extra", @TypeGpu.Layout::F32),
  ])

  let initial = @TypeGpu.Value::FieldsOf([
    @TypeGpu.Value::FieldsOf([
      @TypeGpu.Value::VecOf([1.0, 2.0, 3.0, 4.0]),
      @TypeGpu.Value::ScalarF(0.5),
    ]),
    @TypeGpu.Value::ElemsOf([
      @TypeGpu.Value::FieldsOf([
        @TypeGpu.Value::VecOf([0.0, 0.0, 0.0, 0.0]),
        @TypeGpu.Value::VecOf([0.0, 0.0, 0.0, 0.0]),
      ]),
      @TypeGpu.Value::FieldsOf([
        @TypeGpu.Value::VecOf([0.0, 0.0, 0.0, 0.0]),
        @TypeGpu.Value::VecOf([0.0, 0.0, 0.0, 0.0]),
      ]),
      @TypeGpu.Value::FieldsOf([
        @TypeGpu.Value::VecOf([5.0, 6.0, 7.0, 8.0]),
        @TypeGpu.Value::VecOf([0.1, 0.2, 0.3, 0.4]),
      ]),
    ]),
    @TypeGpu.Value::ScalarF(1.0),
    @TypeGpu.Value::ScalarF(2.0),
  ])

  // Nested Uniform writes stay separate when non-adjacent
  let ws = @TypeGpu.patch_ranges(root_layout, Uniform, [
    ("cam.pos", @TypeGpu.Value::VecOf([9.0, 8.0, 7.0, 6.0])),
    ("items[2].tint", @TypeGpu.Value::VecOf([0.5, 0.6, 0.7, 0.8])),
  ])
  assert_eq(ws.length(), 2)
  assert_eq(ws[0].offset, 0)
  assert_eq(ws[0].data.length(), 16)
  // cam padded to 32 in Uniform; items start at 32; item[2] starts at 32+64=96; tint at 96+16=112
  assert_eq(ws[1].offset, 112)
  assert_eq(ws[1].data.length(), 16)

  let expected_full = @TypeGpu.pack(
    root_layout,
    @TypeGpu.Value::FieldsOf([
      @TypeGpu.Value::FieldsOf([
        @TypeGpu.Value::VecOf([9.0, 8.0, 7.0, 6.0]),
        @TypeGpu.Value::ScalarF(0.5),
      ]),
      @TypeGpu.Value::ElemsOf([
        @TypeGpu.Value::FieldsOf([
          @TypeGpu.Value::VecOf([0.0, 0.0, 0.0, 0.0]),
          @TypeGpu.Value::VecOf([0.0, 0.0, 0.0, 0.0]),
        ]),
        @TypeGpu.Value::FieldsOf([
          @TypeGpu.Value::VecOf([0.0, 0.0, 0.0, 0.0]),
          @TypeGpu.Value::VecOf([0.0, 0.0, 0.0, 0.0]),
        ]),
        @TypeGpu.Value::FieldsOf([
          @TypeGpu.Value::VecOf([5.0, 6.0, 7.0, 8.0]),
          @TypeGpu.Value::VecOf([0.5, 0.6, 0.7, 0.8]),
        ]),
      ]),
      @TypeGpu.Value::ScalarF(1.0),
      @TypeGpu.Value::ScalarF(2.0),
    ]),
    space=Uniform,
  )
  let base_bytes = @TypeGpu.pack(root_layout, initial, space=Uniform)
  assert_eq(m3_apply_patches(base_bytes, ws), expected_full)

  // Touching patches (`tail` @128..132 and `extra` @132..136) merge into one 8B write
  let touching = @TypeGpu.patch_ranges(root_layout, Storage, [
    ("extra", @TypeGpu.Value::ScalarF(44.0)),
    ("tail", @TypeGpu.Value::ScalarF(33.0)),
  ])
  assert_eq(touching.length(), 1)
  assert_eq(touching[0].data.length(), 8)
  assert_eq(
    @TypeGpu.unpack(@TypeGpu.Layout::Vec2f, Storage, touching[0].data),
    @TypeGpu.Value::VecOf([33.0, 44.0]),
  )

  // Overlapping patches: later patch in input wins!
  let overlap = @TypeGpu.patch_ranges(cam_layout, Storage, [
    ("pos", @TypeGpu.Value::VecOf([1.0, 2.0, 3.0, 4.0])),
    ("pos", @TypeGpu.Value::VecOf([10.0, 20.0, 30.0, 40.0])),
  ])
  assert_eq(overlap.length(), 1)
  assert_eq(
    @TypeGpu.unpack(@TypeGpu.Layout::Vec4f, Storage, overlap[0].data),
    @TypeGpu.Value::VecOf([10.0, 20.0, 30.0, 40.0]),
  )

  // Runtime root `[1].w`
  let rt_struct = @TypeGpu.Layout::RuntimeArrayOf(
    @TypeGpu.Layout::StructOf("S", [
      ("a", @TypeGpu.Layout::F32),
      ("w", @TypeGpu.Layout::U32),
    ]),
  )
  let rt_patch = @TypeGpu.patch_ranges(rt_struct, Storage, [
    ("[1].w", @TypeGpu.Value::ScalarU(99U)),
  ])
  assert_eq(rt_patch.length(), 1)
  assert_eq(rt_patch[0].offset, 12)
  assert_eq(
    @TypeGpu.unpack(@TypeGpu.Layout::U32, Storage, rt_patch[0].data),
    @TypeGpu.Value::ScalarU(99U),
  )
}

///|
test "panic m3 patch_ranges: unknown field aborts" {
  let l = @TypeGpu.Layout::StructOf("S", [("a", @TypeGpu.Layout::F32)])
  ignore(
    @TypeGpu.patch_ranges(l, Uniform, [
      ("missing", @TypeGpu.Value::ScalarF(1.0)),
    ]),
  )
}

///|
test "panic m3 patch_ranges: out of bounds ArrayOf index aborts" {
  let l = @TypeGpu.Layout::ArrayOf(@TypeGpu.Layout::F32, 2)
  ignore(
    @TypeGpu.patch_ranges(l, Storage, [("[2]", @TypeGpu.Value::ScalarF(1.0))]),
  )
}

///|
test "m3 runtime: TypedBuffer write/patch/read & Root::dispose on FakeExecutor" {
  let fake = @gpu.FakeExecutor::new()
  let device = @gpu.GpuDevice::new(fake)
  let root = @TypeGpu.Root::new(device)

  let cam_layout = @TypeGpu.Layout::StructOf("Cam", [
    ("pos", @TypeGpu.Layout::Vec4f),
    ("fov", @TypeGpu.Layout::F32),
  ])
  let scene_layout = @TypeGpu.Layout::StructOf("Scene", [
    ("cam", cam_layout),
    ("flag", @TypeGpu.Layout::U32),
  ])
  let init = @TypeGpu.Value::FieldsOf([
    @TypeGpu.Value::FieldsOf([
      @TypeGpu.Value::VecOf([1.0, 2.0, 3.0, 4.0]),
      @TypeGpu.Value::ScalarF(0.5),
    ]),
    @TypeGpu.Value::ScalarU(7U),
  ])
  let tb = root.typed_storage(scene_layout, initial=Some(init), label="scene")
  assert_eq(tb.read(), init)

  let call_count_before = fake.calls.length()
  tb.patch([("cam.pos", @TypeGpu.Value::VecOf([9.0, 8.0, 7.0, 6.0]))])
  let mut write_calls = 0
  for i in call_count_before..<fake.calls.length() {
    if fake.calls[i].has_prefix("write_buffer ") {
      write_calls += 1
      assert_true(fake.calls[i].contains("offset=0 bytes=16"))
    }
  }
  assert_eq(write_calls, 1)

  let expected_after = @TypeGpu.Value::FieldsOf([
    @TypeGpu.Value::FieldsOf([
      @TypeGpu.Value::VecOf([9.0, 8.0, 7.0, 6.0]),
      @TypeGpu.Value::ScalarF(0.5),
    ]),
    @TypeGpu.Value::ScalarU(7U),
  ])
  assert_eq(tb.read(), expected_after)

  // Unaligned 2-byte U16 patch widens to 4B read-modify-write preserving adjacent field
  let pair_l = @TypeGpu.Layout::StructOf("Pair", [
    ("a", @TypeGpu.Layout::U16),
    ("b", @TypeGpu.Layout::U16),
  ])
  let pair_buf = root.typed_storage(
    pair_l,
    initial=Some(
      @TypeGpu.Value::FieldsOf([
        @TypeGpu.Value::ScalarU(11U),
        @TypeGpu.Value::ScalarU(22U),
      ]),
    ),
    label="u16pair",
  )
  pair_buf.patch([("b", @TypeGpu.Value::ScalarU(99U))])
  assert_eq(
    pair_buf.read(),
    @TypeGpu.Value::FieldsOf([
      @TypeGpu.Value::ScalarU(11U),
      @TypeGpu.Value::ScalarU(99U),
    ]),
  )

  let tex = root.typed_texture(
    4,
    4,
    @gpu.TextureFormat::RGBA8Unorm,
    usages=@gpu.TEXTURE_USAGE_TEXTURE_BINDING |
      @gpu.TEXTURE_USAGE_RENDER_ATTACHMENT |
      @gpu.TEXTURE_USAGE_COPY_DST,
    mip_level_count=3,
    label="mip-tex",
  )
  let tview = tex.view(base_mip_level=0, mip_level_count=Some(1))
  let tex_bytes = Bytes::make(64, b'\x80')
  tex.write(tex_bytes, bytes_per_row=16U)
  tex.clear(color={ r: 0.1, g: 0.2, b: 0.3, a: 1.0, })
  tex.generate_mipmaps()
  ignore(tview)

  let qs = root.timestamp_query_set(count=2, label="m3-ts")
  let enc = device.create_command_encoder(label="m3-ts-enc")
  let cp = enc.begin_compute_pass(timestamp_writes=qs.timestamp_writes())
  cp.end()
  let deltas = qs.resolve_ns(root, enc, query_count=2U)
  assert_eq(deltas.length(), 1)

  root.dispose()
  assert_true(root.is_disposed())
}

///|
test "m3 runtime: ExternalSlot, GpuFn::with_externals & Root::resolve_module" {
  let fake = @gpu.FakeExecutor::new()
  let device = @gpu.GpuDevice::new(fake)
  let root = @TypeGpu.Root::new(device)

  let leaf = @TypeGpu.GpuFn::new(
    "spec_leaf",
    params=[{ name: "x", ty: @TypeGpu.WgslType::F32, }],
    ret=Some(@TypeGpu.WgslType::F32),
    externals={ "k": @TypeGpu.External::F64(1.0) },
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Bin(
            @TypeGpu.BinOp::Mul,
            @TypeGpu.Expr::Var("x"),
            @TypeGpu.Expr::Var("k"),
          ),
        ),
      ),
    ]),
  )
  let caller = @TypeGpu.GpuFn::new(
    "spec_caller",
    params=[{ name: "x", ty: @TypeGpu.WgslType::F32, }],
    ret=Some(@TypeGpu.WgslType::F32),
    deps=[leaf],
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(@TypeGpu.Expr::Call("spec_leaf", [@TypeGpu.Expr::Var("x")])),
      ),
    ]),
  )
  let wgsl_before = @TypeGpu.resolve_module([caller])
  assert_true(wgsl_before.contains("(x * 1.0)"))

  let slot_k = @TypeGpu.Slot::new(@TypeGpu.External::F64(2.5))
  let lazy_b = @TypeGpu.Lazy::new(fn() { @TypeGpu.External::F64(4.0) })
  let resolved = @TypeGpu.resolve_external_slots([
    @TypeGpu.ExternalSlot::FromSlot("k", slot_k),
    @TypeGpu.ExternalSlot::FromLazy("unused_b", lazy_b),
    @TypeGpu.ExternalSlot::Fixed("unused_f", @TypeGpu.External::F64(9.0)),
  ])
  let wgsl_after = root.resolve_module([caller], slots=resolved[:])
  assert_true(wgsl_after.contains("(x * 2.5)"))
  // Original GpuFn remains unmutated
  assert_true(@TypeGpu.resolve_module([caller]).contains("(x * 1.0)"))
  root.dispose()
}

///|
test "m3 runtime: GuardedComputePipeline, ComputePipelineHandle & derive_compute_layout FakeExecutor" {
  let fake = @gpu.FakeExecutor::new()
  let device = @gpu.GpuDevice::new(fake)
  let root = @TypeGpu.Root::new(device)

  let cs = @TypeGpu.GpuFn::new(
    "guarded_fill",
    params=[{ name: "gid", ty: @TypeGpu.WgslType::Vec3u, }],
    param_attrs=[
      {
        location: None,
        builtin: Some("global_invocation_id"),
        interpolate: None,
      },
    ],
    entry=@TypeGpu.EntryKind::Compute(64, 1, 1),
    bindings=[
      {
        group: 0U,
        binding: 0U,
        name: "out",
        kind: @TypeGpu.BindingKind::StorageReadWrite(@TypeGpu.WgslType::U32),
      },
    ],
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Assign(
        @TypeGpu.Expr::Index(
          @TypeGpu.Expr::Var("out"),
          @TypeGpu.Expr::Member(@TypeGpu.Expr::Var("gid"), "x"),
        ),
        "=",
        @TypeGpu.Expr::Num("1u"),
      ),
    ]),
  )
  let guarded = root.guarded_compute(cs, label="guarded")
  assert_eq(guarded.guard_group, 1U)
  let gwgsl = @TypeGpu.resolve_module([guarded.guarded_fn()])
  assert_true(gwgsl.contains("_guard_size"))
  assert_true(gwgsl.contains("return;"))
  assert_eq(guarded.layouts.length(), 2)

  let buf = root.typed_storage(
    @TypeGpu.Layout::RuntimeArrayOf(@TypeGpu.Layout::U32),
    initial=Some(
      @TypeGpu.Value::ElemsOf([
        @TypeGpu.Value::ScalarU(0U),
        @TypeGpu.Value::ScalarU(0U),
      ]),
    ),
    label="gbuf",
  )
  guarded.dispatch_threads(root, [("out", buf.as_binding())], 70U)
  assert_eq(fake.compute_pipelines.length(), 1)

  // ComputePipelineHandle + derive_compute_layout + root.bind_group by name
  let legacy_cs = @TypeGpu.GpuFn::new(
    "legacy_mul",
    params=[
      { name: "gid", ty: @TypeGpu.WgslType::Vec3u, },
      { name: "scale", ty: @TypeGpu.WgslType::F32, },
    ],
    param_attrs=[
      {
        location: None,
        builtin: Some("global_invocation_id"),
        interpolate: None,
      },
    ],
    storage=[("data", @TypeGpu.WgslType::F32)],
    entry=@TypeGpu.EntryKind::Compute(1, 1, 1),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Assign(
        @TypeGpu.Expr::Index(
          @TypeGpu.Expr::Var("data"),
          @TypeGpu.Expr::Member(@TypeGpu.Expr::Var("gid"), "x"),
        ),
        "*=",
        @TypeGpu.Expr::Var("scale"),
      ),
    ]),
  )
  let named = root.compute_layout(legacy_cs, label="legacy-named")
  let data_b = root.typed_storage(
    @TypeGpu.Layout::ArrayOf(@TypeGpu.Layout::F32, 2),
    initial=Some(
      @TypeGpu.Value::ElemsOf([
        @TypeGpu.Value::ScalarF(2.0),
        @TypeGpu.Value::ScalarF(3.0),
      ]),
    ),
    label="data",
  )
  let u_b = root.typed_uniform(
    @TypeGpu.Layout::StructOf("Params", [("scale", @TypeGpu.Layout::F32)]),
    initial=Some(@TypeGpu.Value::FieldsOf([@TypeGpu.Value::ScalarF(4.0)])),
    label="u_params",
  )
  ignore(
    root
    .compute_handle(legacy_cs, bind_groups=[named], label="legacy-h")
    .with_named_group(root, named, [
      ("data", data_b.as_binding()),
      ("legacy_mul_u_params", u_b.as_binding()),
    ])
    .dispatch_workgroups(2U),
  )
  assert_eq(fake.compute_pipelines.length(), 2)
  root.dispose()
}

///|
test "m3 review p0-1: patch_ranges respects packed size inside UnstructOf and DisarrayOf" {
  let inner_s = @TypeGpu.Layout::StructOf("S3", [("v", @TypeGpu.Layout::Vec3f)])
  // UnstructOf places `s` at 0..12 and `tail` at 12..16 (size_of(inner_s) is 16!).
  let u = @TypeGpu.Layout::UnstructOf([
    ("s", inner_s),
    ("tail", @TypeGpu.Layout::F32),
  ])
  let pw_u = @TypeGpu.patch_ranges(u, Storage, [
    ("s", @TypeGpu.Value::FieldsOf([@TypeGpu.Value::VecOf([1.0, 2.0, 3.0])])),
  ])
  assert_eq(pw_u.length(), 1)
  assert_eq(pw_u[0].offset, 0)
  assert_eq(pw_u[0].data.length(), 12)

  // DisarrayOf places [0] at 0..12 and [1] at 12..24.
  let d = @TypeGpu.Layout::DisarrayOf(inner_s, 2)
  let pw_d = @TypeGpu.patch_ranges(d, Storage, [
    ("[0]", @TypeGpu.Value::FieldsOf([@TypeGpu.Value::VecOf([4.0, 5.0, 6.0])])),
  ])
  assert_eq(pw_d.length(), 1)
  assert_eq(pw_d[0].offset, 0)
  assert_eq(pw_d[0].data.length(), 12)
}

///|
test "m3 review p0-2 & p1-5: GuardedComputePipeline picks group 0 when unused and releases transient bind groups" {
  let fake = @gpu.FakeExecutor::new()
  let device = @gpu.GpuDevice::new(fake)
  let root = @TypeGpu.Root::new(device)
  // Compute fn with `@group(1)` only and no group 0 -> guard should take group 0 cleanly!
  let cs = @TypeGpu.GpuFn::new(
    "only_g1",
    params=[{ name: "gid", ty: @TypeGpu.WgslType::Vec3u, }],
    param_attrs=[
      {
        location: None,
        builtin: Some("global_invocation_id"),
        interpolate: None,
      },
    ],
    bindings=[
      {
        group: 1U,
        binding: 0U,
        name: "out",
        kind: @TypeGpu.BindingKind::StorageReadWrite(@TypeGpu.WgslType::U32),
      },
    ],
    entry=@TypeGpu.EntryKind::Compute(8, 1, 1),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Assign(
        @TypeGpu.Expr::Index(
          @TypeGpu.Expr::Var("out"),
          @TypeGpu.Expr::Member(@TypeGpu.Expr::Var("gid"), "x"),
        ),
        "=",
        @TypeGpu.Expr::Member(@TypeGpu.Expr::Var("gid"), "x"),
      ),
    ]),
  )
  let g = root.guarded_compute(cs, label="g0")
  assert_eq(g.guard_group, 0U)
  let buf = root.typed_storage(
    @TypeGpu.Layout::RuntimeArrayOf(@TypeGpu.Layout::U32),
    initial=Some(@TypeGpu.Value::ElemsOf([@TypeGpu.Value::ScalarU(0U)])),
  )
  let before_bgs = fake.bind_groups.length()
  let calls_before_bg = fake.calls.length()
  g.dispatch_threads(root, [("out", buf.as_binding())], 4U)
  g.dispatch_threads(root, [("out", buf.as_binding())], 4U)
  let mut released_bgs = 0
  for i in calls_before_bg..<fake.calls.length() {
    if fake.calls[i].has_prefix("releaseBindGroup ") {
      released_bgs += 1
    }
  }
  // Transient per-dispatch bind group must be released immediately after each submit.
  assert_eq(released_bgs, 2)
  assert_eq(fake.bind_groups.length(), before_bgs)
  root.dispose()
}

///|
test "m3 review p1-7 & p1-6: RuntimeArrayOf(U16) preserves exact logical element count and clear releases views" {
  let fake = @gpu.FakeExecutor::new()
  let device = @gpu.GpuDevice::new(fake)
  let root = @TypeGpu.Root::new(device)
  let u16_buf = root.typed_storage(
    @TypeGpu.Layout::RuntimeArrayOf(@TypeGpu.Layout::U16),
    initial=Some(@TypeGpu.Value::ElemsOf([@TypeGpu.Value::ScalarU(42U)])),
  )
  // Simulate FakeExecutor readback (exact buffer size 4, logical length 2)
  assert_eq(
    u16_buf.read(),
    @TypeGpu.Value::ElemsOf([@TypeGpu.Value::ScalarU(42U)]),
  )

  let tex = root.typed_texture(
    4,
    4,
    @gpu.TextureFormat::RGBA8Unorm,
    usages=@gpu.TEXTURE_USAGE_RENDER_ATTACHMENT |
      @gpu.TEXTURE_USAGE_TEXTURE_BINDING,
  )
  let calls_before = fake.calls.length()
  tex.clear()
  let mut released_views = 0
  for i in calls_before..<fake.calls.length() {
    if fake.calls[i].has_prefix("release_view ") {
      released_views += 1
    }
  }
  assert_eq(released_views, 1)
  root.dispose()
}

///|
test "panic m3 review p0-4: vertex_layout rejects DisarrayOf(StructOf) with internal padding" {
  let fake = @gpu.FakeExecutor::new()
  let device = @gpu.GpuDevice::new(fake)
  let root = @TypeGpu.Root::new(device)
  let padded_v = @TypeGpu.Layout::StructOf("PaddedV", [
    ("a", @TypeGpu.Layout::F32),
    ("b", @TypeGpu.Layout::Vec4f),
  ])
  let tb = root.typed_buffer(
    @TypeGpu.Layout::DisarrayOf(padded_v, 2),
    usages=@gpu.BUFFER_USAGE_VERTEX,
  )
  let _ = tb.vertex_layout()
}

///|
test "panic m3 review p1-8: resolve_ns rejects out-of-range query_count" {
  let fake = @gpu.FakeExecutor::new()
  let device = @gpu.GpuDevice::new(fake)
  let root = @TypeGpu.Root::new(device)
  let qs = root.timestamp_query_set(count=2)
  let enc = device.create_command_encoder()
  let _ = qs.resolve_ns(root, enc, query_count=4U)
}
