///|
/// Pure tests for the runtime declaration layer (`declare.mbt`):
/// WGSL generation, buffer sizes/contents, and one `FakeExecutor`
/// device round-trip exercising create/update/bind-group assembly
/// without a real GPU (works on native and js).

///|
test "declare uniform struct WGSL renames the struct" {
  let layout = @TypeGpu.StructOf("Params", [
    ("t", @TypeGpu.Layout::F32),
    ("phase", @TypeGpu.Layout::F32),
  ])
  assert_eq(
    @TypeGpu.uniform_struct_wgsl("Uniforms", layout),
    "struct Uniforms {\n  t: f32,\n  phase: f32,\n}",
  ) catch {
    err => abort(err.to_string())
  }
  // Same name passes through; non-struct layouts produce "".
  assert_eq(
    @TypeGpu.uniform_struct_wgsl("Params", layout),
    "struct Params {\n  t: f32,\n  phase: f32,\n}",
  ) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.uniform_struct_wgsl("Ignored", @TypeGpu.Layout::F32), "")
    catch {
    err => abort(err.to_string())
  }
}

///|
test "declare storage array WGSL and sizes" {
  let arr = @TypeGpu.f32_array_layout(4)
  assert_eq(@TypeGpu.wgsl_type(arr), "array<f32, 4>") catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.size_of(arr, Storage), 16) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.buffer_size(arr, space=Storage), 16) catch {
    err => abort(err.to_string())
  }
  // Negative counts clamp to an empty array.
  assert_eq(@TypeGpu.size_of(@TypeGpu.f32_array_layout(-3), Storage), 0)
    catch {
    err => abort(err.to_string())
  }
  // Struct wrapping an array field.
  let holder = @TypeGpu.StructOf("Holder", [("data", arr)])
  assert_eq(
    @TypeGpu.uniform_struct_wgsl("Holder", holder),
    "struct Holder {\n  data: array<f32, 4>,\n}",
  ) catch {
    err => abort(err.to_string())
  }
}

///|
test "declare buffer_size applies the 16-byte uniform minimum" {
  // Bare scalar: size_of is 4, uniform buffers pad to 16.
  assert_eq(@TypeGpu.buffer_size(@TypeGpu.Layout::F32), 16) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.buffer_size(@TypeGpu.Layout::F32, space=Storage), 4)
    catch {
    err => abort(err.to_string())
  }
  // Small uniform struct (size_of 8) also pads to 16.
  let small = @TypeGpu.StructOf("P", [
    ("t", @TypeGpu.Layout::F32),
    ("phase", @TypeGpu.Layout::F32),
  ])
  assert_eq(@TypeGpu.size_of(small, Uniform), 8) catch {
    err => abort(err.to_string())
  }
  assert_eq(@TypeGpu.buffer_size(small), 16) catch {
    err => abort(err.to_string())
  }
  // Larger layouts keep their natural size.
  assert_eq(@TypeGpu.buffer_size(@TypeGpu.Layout::Mat4f), 64) catch {
    err => abort(err.to_string())
  }
}

///|
test "declare buffer_bytes packs and zero-pads to buffer_size" {
  let layout = @TypeGpu.StructOf("P", [
    ("a", @TypeGpu.Layout::F32),
    ("b", @TypeGpu.Layout::F32),
  ])
  let value = @TypeGpu.Value::FieldsOf([
    @TypeGpu.Value::ScalarF(1.0),
    @TypeGpu.Value::ScalarF(2.0),
  ])
  // Uniform: one 16-byte chunk, float payload then zeros.
  let uni = @TypeGpu.buffer_bytes(layout, value)
  assert_eq(uni.length(), 16) catch {
    err => abort(err.to_string())
  }
  // 1.0f32 LE = 00 00 80 3F, 2.0f32 LE = 00 00 00 40
  assert_eq(uni[2], b'\x80') catch {
    err => abort(err.to_string())
  }
  assert_eq(uni[3], b'\x3f') catch {
    err => abort(err.to_string())
  }
  assert_eq(uni[7], b'\x40') catch {
    err => abort(err.to_string())
  }
  assert_eq(uni[8], b'\x00') catch {
    err => abort(err.to_string())
  }
  assert_eq(uni[15], b'\x00') catch {
    err => abort(err.to_string())
  }
  // Storage: exact size_of (8), no 16-byte padding.
  let sto = @TypeGpu.buffer_bytes(layout, value, space=Storage)
  assert_eq(sto.length(), 8) catch {
    err => abort(err.to_string())
  }
  assert_eq(sto[3], b'\x3f') catch {
    err => abort(err.to_string())
  }
  // Storage float array: stride-packed elements.
  let arr_bytes = @TypeGpu.buffer_bytes(
    @TypeGpu.f32_array_layout(2),
    @TypeGpu.Value::ElemsOf([
      @TypeGpu.Value::ScalarF(1.0),
      @TypeGpu.Value::ScalarF(2.0),
    ]),
    space=Storage,
  )
  assert_eq(arr_bytes.length(), 8) catch {
    err => abort(err.to_string())
  }
  assert_eq(arr_bytes[7], b'\x40') catch {
    err => abort(err.to_string())
  }
}

///|
test "declare layer: buffers, update, and bind group on FakeExecutor" {
  let fake = @gpu.FakeExecutor::new()
  let device = @gpu.GpuDevice::new(fake)
  let layout = @TypeGpu.StructOf("Params", [
    ("t", @TypeGpu.Layout::F32),
    ("phase", @TypeGpu.Layout::F32),
  ])
  let values = @TypeGpu.Value::FieldsOf([
    @TypeGpu.Value::ScalarF(1.0),
    @TypeGpu.Value::ScalarF(2.0),
  ])
  // Uniform buffer: 16-byte minimum size, UNIFORM|COPY_DST usage,
  // packed contents readable back.
  let uni = @TypeGpu.create_uniform_buffer(
    device,
    layout,
    values,
    label="params",
  )
  assert_eq(uni.size(), 16UL) catch {
    err => abort(err.to_string())
  }
  assert_eq(
    uni.usage() & (@gpu.BUFFER_USAGE_UNIFORM | @gpu.BUFFER_USAGE_COPY_DST),
    @gpu.BUFFER_USAGE_UNIFORM | @gpu.BUFFER_USAGE_COPY_DST,
  ) catch {
    err => abort(err.to_string())
  }
  let read1 = uni.read()
  assert_eq(read1.length(), 16) catch {
    err => abort(err.to_string())
  }
  assert_eq(read1[3], b'\x3f') catch {
    err => abort(err.to_string())
  }
  // Update rewrites contents in place (3.0f32 LE = 00 00 40 40).
  @TypeGpu.update_buffer(
    uni,
    layout,
    @TypeGpu.Value::FieldsOf([
      @TypeGpu.Value::ScalarF(3.0),
      @TypeGpu.Value::ScalarF(4.0),
    ]),
  )
  let read2 = uni.read()
  assert_eq(read2[2], b'\x40') catch {
    err => abort(err.to_string())
  }
  assert_eq(read2[3], b'\x40') catch {
    err => abort(err.to_string())
  }
  // Storage buffer + bind group + pipeline layout assembly.
  let sto = @TypeGpu.create_storage_buffer(
    device,
    @TypeGpu.f32_array_layout(2),
    @TypeGpu.Value::ElemsOf([
      @TypeGpu.Value::ScalarF(5.0),
      @TypeGpu.Value::ScalarF(6.0),
    ]),
    label="data",
  )
  assert_eq(sto.size(), 8UL) catch {
    err => abort(err.to_string())
  }
  let (bgl, bg) = @TypeGpu.declare_bind_group(
    device,
    [
      (0U, @TypeGpu.DeclaredBinding::UniformBuffer(uni, layout)),
      (
        1U,
        @TypeGpu.DeclaredBinding::StorageBuffer(
          sto,
          @TypeGpu.f32_array_layout(2),
        ),
      ),
    ],
    visibility=@gpu.SHADER_STAGE_COMPUTE,
  )
  let pl = @TypeGpu.declare_pipeline_layout(device, [bgl])
  ignore(bg)
  ignore(pl)
  uni.destroy()
  sto.destroy()
}
