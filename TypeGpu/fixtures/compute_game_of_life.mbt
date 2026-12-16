/// Compute fixture: one Game-of-Life step on a flat `array<u32>`
/// cell grid (0 = dead, 1 = alive), lowered to WGSL `@compute`.
///
/// Generator conventions exercised here (see `scripts/prebuild.mbtx`):
/// - `/// @compute(8, 8, 1)` marks a compute entry with workgroup
///   size (8, 8, 1); missing dimensions would default to 1.
/// - `pub let <name> : StorageArray[UInt] = []` declares a runtime
///   storage buffer (`array<u32>`). The `= []` initializer is a
///   generator-only placeholder: fixture sources are scanned by the
///   prebuild parser, never compiled or evaluated. A storage name
///   referenced in a marked fn becomes a `storage=` entry (binding
///   order = declaration order); without the annotation the same
///   reference would fall back to a plain `FnRef` external.
/// - `gid` is a compute builtin param (lowered to
///   `@builtin(global_invocation_id)`); `gid.x`/`gid.y` are the cell
///   coords. The remaining scalar params (`width`, `height`) bundle
///   into a uniform struct (`u_params`) at the binding after the
///   storage buffers. The caller dispatches one invocation per
///   in-bounds cell; each of the 8 neighbour reads is bounds-checked
///   below.
/// - Reads come from `cells` and writes go to `next_cells`
///   (ping-pong buffers, so parallel invocations never race).
/// `UInt` maps to WGSL `u32`; indices are cast with `u32(...)`
/// because WGSL storage indexing is unsigned.

pub let cells : StorageArray[UInt] = []
pub let next_cells : StorageArray[UInt] = []

/// @compute(8, 8, 1)
pub fn life_step(gid : Vec3u, width : Int, height : Int) -> Unit {
  let x = i32(gid.x)
  let y = i32(gid.y)
  let mut count = u32(0)
  if x > 0 && y > 0 {
    count += cells[u32((y - 1) * width + (x - 1))]
  }
  if y > 0 {
    count += cells[u32((y - 1) * width + x)]
  }
  if x + 1 < width && y > 0 {
    count += cells[u32((y - 1) * width + (x + 1))]
  }
  if x > 0 {
    count += cells[u32(y * width + (x - 1))]
  }
  if x + 1 < width {
    count += cells[u32(y * width + (x + 1))]
  }
  if x > 0 && y + 1 < height {
    count += cells[u32((y + 1) * width + (x - 1))]
  }
  if y + 1 < height {
    count += cells[u32((y + 1) * width + x)]
  }
  if x + 1 < width && y + 1 < height {
    count += cells[u32((y + 1) * width + (x + 1))]
  }
  let alive = cells[u32(y * width + x)]
  let mut next_state = u32(0)
  if alive == u32(1) {
    if count == u32(2) || count == u32(3) {
      next_state = u32(1)
    }
  } else {
    if count == u32(3) {
      next_state = u32(1)
    }
  }
  next_cells[u32(y * width + x)] = next_state
}
