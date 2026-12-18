///|
/// Matrix multiplication compute kernel: one invocation per output
/// cell computes the dot product of its row of `mat_a` with its
/// column of `mat_b` and writes `mat_out` (all flat row-major storage
/// arrays).
///
/// Ported math (not copied verbatim) from the `multiply` kernel in
/// `typegpu/matrix-multiplication.ts` in example-gpu-workbench
/// (upstream docs example `algorithms/matrix-multiplication`).
/// License: MIT, Copyright (c) 2026 Yifeng "Evan" Wang (`LICENSE` at
/// the workbench root).
///
/// Simplifications: upstream packs each matrix into a struct
/// `{ size: vec2f, numbers: array<f32, 36> }` (rows = `size.x` of the
/// first matrix, shared = `size.y` of the first, cols = `size.y` of
/// the second; invocation (0, 0) also writes the result size). Here
/// the numbers are flat `StorageArray[Double]` buffers and the three
/// dims travel as uniform params (`rows`/`shared`/`cols`); the result
/// size write is dropped (dims are known to the caller). Workgroup
/// stays 8x8 as upstream. Guards mirror upstream (`gid.x < rows &&
/// gid.y < cols`); index expressions are uncast like the cocos-app
/// `life_compute.mbt` copy (WGSL lowering emits them directly).
/// No host helpers defined here; `i32` is a WGSL external on device
/// and a host stub in `support.mbt`; storage names below lower to
/// the `var<storage>` buffers in declaration order.
pub let mat_a : StorageArray[Double] = []

///|
pub let mat_b : StorageArray[Double] = []

///|
pub let mat_out : StorageArray[Double] = []

///|
/// @compute(8, 8, 1)
pub fn workbench_matmul(
  gid : Vec3u,
  rows : Int32,
  shared : Int32,
  cols : Int32,
) -> Unit {
  let row = i32(gid.x)
  let col = i32(gid.y)
  if row < rows && col < cols {
    let mut result = 0.0
    for k in 0..<shared {
      result += mat_a[row * shared + k] * mat_b[k * cols + col]
    }
    mat_out[row * cols + col] = result
  }
}
