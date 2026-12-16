///|
test "root registry: create/dispose/fork/named bind group" {
  let fake = @gpu.FakeExecutor::new()
  let device = @gpu.GpuDevice::new(fake)
  let root = @TypeGpu.Root::new(device)
  let arr = @TypeGpu.f32_array_layout(2)
  let buf = root.storage_buffer(
    arr,
    @TypeGpu.Value::ElemsOf([
      @TypeGpu.Value::ScalarF(1.0),
      @TypeGpu.Value::ScalarF(2.0),
    ]),
    label="data",
  )
  ignore(buf)
  let ubuf = root.uniform_buffer(
    @TypeGpu.StructOf("Params", [("t", @TypeGpu.Layout::F32)]),
    @TypeGpu.Value::FieldsOf([@TypeGpu.Value::ScalarF(0.5)]),
  )
  ignore(ubuf)
  assert_eq(fake.buffers.length(), 2)

  let named = root.named_layout(
    [
      ("data", @TypeGpu.DeclaredBinding::StorageBuffer(buf, arr)),
      (
        "params",
        @TypeGpu.DeclaredBinding::UniformBuffer(
          ubuf,
          @TypeGpu.StructOf("Params", [("t", @TypeGpu.Layout::F32)]),
        ),
      ),
    ],
    visibility=@gpu.SHADER_STAGE_COMPUTE,
  )
  let group = root.bind_group(named, [
    ("params", ubuf.as_binding()),
    ("data", buf.as_binding()),
  ])
  ignore(group)
  // Names resolved to layout bindings regardless of entry order.
  let seen : Array[UInt32] = []
  for (_, desc) in fake.bind_groups {
    for e in desc.entries {
      seen.push(e.binding)
    }
  }
  seen.sort()
  assert_eq(seen, [0U, 1U])

  // Fork independence: disposing the child leaves parent live.
  let child = root.fork()
  let child_buf = child.storage_buffer(
    arr,
    @TypeGpu.Value::ElemsOf([
      @TypeGpu.Value::ScalarF(3.0),
      @TypeGpu.Value::ScalarF(4.0),
    ]),
  )
  ignore(child_buf)
  assert_eq(fake.buffers.length(), 3)
  child.dispose()
  assert_true(child.is_disposed())
  assert_eq(fake.buffers.length(), 2)
  assert_false(root.is_disposed())

  // Dispose destroys parent registrations; idempotent; creators abort.
  root.dispose()
  assert_eq(fake.buffers.length(), 0)
  root.dispose()
}

///|
test "root slot and lazy cells" {
  let slot = @TypeGpu.Slot::new(1)
  assert_eq(slot.get(), 1)
  slot.set(41)
  assert_eq(slot.get() + 1, 42)
  let calls : Ref[Int32] = Ref(0)
  let lazy_cell = @TypeGpu.Lazy::new(fn() {
    calls.val += 1
    42
  })
  assert_eq(lazy_cell.get(), 42)
  assert_eq(lazy_cell.get(), 42)
  assert_eq(calls.val, 1)
}
