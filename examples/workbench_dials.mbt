///|
/// Gauge/dial coverage value: segmented arc track, filled segments
/// up to the current reading, a faded head segment, and the solid
/// needle at the reading angle, combined as max(track, fill, needle)
/// and returned as the scalar tone in [0, 1]. The caller maps the
/// tone to ink/paper (upstream dithers it against a blue-noise /
/// Bayer matrix, which is dropped here).
///
/// Ported math (not copied verbatim) from the fragment body in
/// `dither/gauge.ts` in example-gpu-workbench (the dithercn gauge:
/// "dithered arc blocks, solid head as a needle"), whose dial
/// config (`value`, `segments`, `variant` half/dial/ring) lives in
/// `dither/entries/gauge.ts` / `dither/dials.ts`. The
/// `typegpu/dial-fragments/batch*.ts` files and `typegpu/dials.ts`
/// were checked first: they hold only `DialConfig` objects (ranges
/// per scene), no fragment math. License: MIT, Copyright (c) 2026
/// Yifeng "Evan" Wang (`LICENSE` at the workbench root).
///
/// Simplifications: `form` selects the upstream variants (0 = half:
/// center y 0.7, start -pi/2, sweep pi; 1 = dial: 0.56, -3pi/4,
/// 3pi/2; 2 = ring: 0.5, 0, 2pi, outer radius 0.36 vs 0.4; thickness
/// 0.09) via the guarded-assignment idiom of `holt_reveal_angular`.
/// `value` is upstream's normalized reading (`live.value / 100`
/// clamped to [0, 1] host-side); the animated wobble
/// `+ 0.03 * sin(t * 0.65)` (upstream `motion = 1` when animate) is
/// kept, so pass a constant `t` for a static reading. `step(...)`
/// products are inlined as range guards, `smoothstep(0, 0.01, x)`
/// as clamp + cubic, `mix(a, b, step(amount, 0.999))` as a guarded
/// assignment, and `ceil(filled - 1e-5)` as `floor(filled - 1e-5) + 1`
/// (identical for every finite `filled`, including exact integers).
/// Dropped: the dither cell quantization (cell size / resolution /
/// blue-noise threshold / `quantise`) — hence the head segment's
/// `outerNow` radius bump (`isHead * cellSize / res.y`) collapses to
/// `outer`, and the paper/ink color mix to the scalar tone. No host
/// helpers defined; `sin`/`atan2`/`sqrt`/`fract`/`floor`/`abs`/
/// `min`/`max`/`clamp` are WGSL externals.
/// @gpu
pub fn workbench_dials(
  u : Double,
  v : Double,
  t : Double,
  aspect : Double,
  value : Double,
  segments : Double,
  form : Double,
) -> Double {
  let px = (u - 0.5) * aspect
  let mut cy = 0.7
  let mut start = 0.0 - 1.5707964
  let mut sweep = 3.1415927
  let mut outer = 0.4
  if form > 0.5 {
    cy = 0.56
    start = 0.0 - 2.3561945
    sweep = 4.712389
  }
  if form > 1.5 {
    cy = 0.5
    start = 0.0
    sweep = 6.2831855
    outer = 0.36
  }
  let inner = outer - 0.09
  let py = v - cy
  let rad = sqrt(px * px + py * py)
  let ang = atan2(px, 0.0 - py)
  let wrapped = fract((ang - start) / 6.2831855 + 1.0) * 6.2831855
  let along = wrapped / max(sweep, 0.0001)
  let mut in_sweep = 0.0
  if along >= 0.0 && along <= 1.0 {
    in_sweep = 1.0
  }
  let segs = max(segments, 2.0)
  let slot = along * segs
  let idx = floor(slot)
  let slot_frac = fract(slot)
  let mut in_block = 0.0
  if slot_frac >= 0.12 && slot_frac <= 0.88 {
    in_block = 1.0
  }
  let load = clamp(value + 0.03 * sin(t * 0.65), 0.0, 1.0)
  let filled = load * segs
  let amount = clamp(filled - idx, 0.0, 1.0)
  let mut head_edge = 0.88
  if amount <= 0.999 {
    head_edge = max(amount, 0.04)
  }
  let mut in_head = 0.0
  if slot_frac <= head_edge {
    in_head = 1.0
  }
  let active = floor(filled - 0.00001) + 1.0
  let from_head = active - 1.0 - idx
  let dens = max(0.5625, 1.0 - from_head * 0.0625)
  let mut in_track = 0.0
  if rad >= inner && rad <= outer {
    in_track = in_sweep * in_block
  }
  let mut in_fill = 0.0
  if rad >= inner && rad <= outer && amount > 0.001 {
    in_fill = in_sweep * in_block * in_head
  }
  let track = in_track * 0.14
  let fill = in_fill * dens
  let needle_ang = start + sweep * load
  let ndiff = abs(ang - needle_ang)
  let nwrap = min(ndiff, 6.2831855 - ndiff)
  let narg = clamp(nwrap * max(rad, 0.001) / 0.01, 0.0, 1.0)
  let nsoft = 1.0 - narg * narg * (3.0 - 2.0 * narg)
  let mut needle = 0.0
  if rad >= inner - 0.015 && rad <= outer + 0.05 {
    needle = nsoft * 0.95
  }
  max(max(track, fill), needle)
}
