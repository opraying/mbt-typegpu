///|
/// Shared helpers for the real-GPU validation tests: canonical
/// `GpuFn`s under test, byte decoders, and buffer construction
/// helpers (kept in the library file so every import is a real
/// dependency of the checked build, not test-only).

///|
pub fn gol_gpu_fn() -> @TypeGpu.GpuFn {
  @fixtures_gen.compute_game_of_life_life_step_gpu_fn
}

///|
pub fn matmul_gpu_fn() -> @TypeGpu.GpuFn {
  @examples.workbench_matmul_workbench_matmul_gpu_fn
}

///|
pub fn new_executor() -> @WebGPUNative.WgpuExecutor raise @gpu.GpuError {
  @WebGPUNative.WgpuExecutor::new()
}

///|
pub fn u32_le(bytes : Bytes, offset : Int32) -> UInt32 {
  bytes[offset].to_uint() |
  (bytes[offset + 1].to_uint() << 8) |
  (bytes[offset + 2].to_uint() << 16) |
  (bytes[offset + 3].to_uint() << 24)
}

///|
fn pow2i(n : Int32) -> Double {
  let mut r = 1.0
  if n >= 0 {
    for _ in 0..<n {
      r *= 2.0
    }
  } else {
    for _ in 0..<-n {
      r /= 2.0
    }
  }
  r
}

///|
fn f32_of_bits(b : UInt32) -> Double {
  let sign = if b >> 31 == 1U { -1.0 } else { 1.0 }
  let exp = ((b >> 23) & 0xFFU).reinterpret_as_int()
  let mant = (b & 0x7FFFFFU).to_int64().to_double()
  if exp == 0 {
    sign * (mant / 8388608.0) * pow2i(-126)
  } else if exp == 255 {
    if mant == 0.0 {
      sign * (1.0 / 0.0)
    } else {
      0.0 / 0.0
    }
  } else {
    sign * (1.0 + mant / 8388608.0) * pow2i(exp - 127)
  }
}

///|
pub fn f32_bits_le(bytes : Bytes, offset : Int32) -> Double {
  f32_of_bits(u32_le(bytes, offset))
}

///|
pub fn u32_elems(values : Array[UInt32]) -> @TypeGpu.Value {
  @TypeGpu.Value::ElemsOf(values.map(v => @TypeGpu.Value::ScalarU(v)))
}

///|
pub fn f32_elems(values : Array[Double]) -> @TypeGpu.Value {
  @TypeGpu.Value::ElemsOf(values.map(v => @TypeGpu.Value::ScalarF(v)))
}

///|
/// Storage buffer with COPY_SRC added so `buf.read()` readback is
/// legal on a real device (`create_storage_buffer` in the declare
/// layer intentionally creates STORAGE|COPY_DST only).
pub fn storage_buf(
  device : @gpu.GpuDevice,
  layout : @TypeGpu.Layout,
  value : @TypeGpu.Value,
  label~ : String = "",
) -> @gpu.GpuBuffer raise @gpu.GpuError {
  let bytes = @TypeGpu.pack(layout, value, space=@TypeGpu.AddressSpace::Storage)
  let buf = device.create_buffer(
    size=bytes.length().to_uint64(),
    usage=@gpu.BUFFER_USAGE_STORAGE |
      @gpu.BUFFER_USAGE_COPY_SRC |
      @gpu.BUFFER_USAGE_COPY_DST,
    label~,
  )
  buf.write(bytes[:])
  buf
}

///|
pub fn boids_gpu_fn() -> @TypeGpu.GpuFn {
  @examples.workbench_boids_step_workbench_boids_step_gpu_fn
}
