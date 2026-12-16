# TypeGPU for MoonBit

`opraying/typegpu` — a TypeGPU-equivalent shader authoring package for
MoonBit, built on `opraying/webgpu`.

TypeScript's TypeGPU gets its ergonomics from a build plugin: functions
marked `"use gpu"` are rewritten at build time into metadata-carrying
functions whose bodies are serialized as a compact AST ("tinyest"),
which the runtime then lowers to WGSL with typed uniforms/buffers
inferred from data schemas (`d.struct`, `d.vec2f`, …).

MoonBit needs only part of that machinery, because the language itself
provides the rest:

- **Operators** are overloaded natively (`impl Add for Vec2f`), so the
  plugin's operator rewriting is unnecessary;
- **Structs are layouts**: a MoonBit `struct` declaration is the schema.
  The `.mbtx` generator (the same prebuild pattern used by
  `opraying/jni`/`objc2`) emits WGSL struct definitions, field offsets,
  and packing functions from it;
- What the plugin still must do — **control-flow lowering** (`if`,
  loops, `break`/`continue`, `match`) into a typed AST, and
  **registration boilerplate** (names, params, externals) — is done by
  `scripts/prebuild.mbtx` over functions marked `/// @gpu`.

## Packages

| Package | Role |
|---|---|
| `TypeGpu` | tinyest AST types + serialization, WGSL lowering (vertex/fragment/compute entries, storage bindings, `@location`/`@builtin`/`@interpolate` param attrs, struct-valued entry returns via `ret_fields`), data schemas/layout/packing, the 189-entry WGSL builtins registry, runtime declaration layer (buffers/bind groups/textures/samplers, vertex-layout derivation, data IO), pipeline creation helpers, and a CPU `simulate` interpreter (matrix constructors/arithmetic, scalar `frexp`/`modf` member access, WGSL ties-to-even `round`, transcendentals via `core/math`) |
| `TypeGpu/fixtures` | MoonBit translations of TSRS `ts_ext_typegpu` cases (generator inputs; not compiled) |
| `TypeGpu/fixtures_gen` | Generator output (checked in): `GpuFn` registrations per fixture + snapshot tests |
| `examples` | Ported Holt-kit and example-gpu-workbench shader bodies (generator inputs + compiled support types) |

## Snapshot parity

Parity with upstream TypeGPU is pinned by MoonBit tests, not by
checked-in WGSL files: `scripts/ci.sh` regenerates every fixture
registration via the prebuild (`scripts/prebuild.mbtx`) and fails if
`TypeGpu/fixtures_gen/` changes, then runs the test suites.
Tinyest (AST serialization) goldens mirror TSRS `theirs.ts` output
(`~/Workspace/github/tsrs/crates/ts_ext_typegpu/cases`: 59 pinned
upstream rows + 9 local probes; JS-text-only transform behaviors —
hoisting, auto-naming wrappers, `__tsover_*` rewrites — have no
MoonBit counterpart by design). WGSL goldens pin the lowering of
each covered path. Lowered modules are additionally validated with
`naga` during acceptance (all self-contained modules pass; fixtures
that reference host externals or runtime-sized array params are
ast-semantics snapshots by design).

## Usage sketch

```moonbit
/// @gpu
pub fn rotate(v : Vec2f, angle : Float) -> Vec2f {
  let c = cos(angle)
  let s = sin(angle)
  return vec2f(v.x * c - v.y * s, v.x * s + v.y * c)
}
```

After `moon build` (prebuild runs the generator), `rotate_gpu_fn`
exists next to the source: a `@TypeGpu.GpuFn` carrying the tinyest
AST, ready for lowering via `@TypeGpu.lower_module([rotate_gpu_fn])`
(or per-fn `GpuFn::to_wgsl()`). Struct-valued entry returns (e.g. a
vertex shader emitting `@builtin(position)` plus `@location`
varyings) are supported via `ret_fields`: lowering emits a
`<fn>_out` struct and returns it instead of a scalar.

## Engine integration (cocos-app)

`cocos-app` (`mbt-platforms`) runs TypeGPU shaders inside the vendored
cocos2d engine: `Game/dissolve_shader.mbt` marks `dissolve_mask` with
`/// @gpu`; the generator (standalone mode:
`moonx scripts/prebuild.mbtx <file>` writes `<stem>.gpu.mbt` **next to
the input file**) emits the registration, and `Game/widgets.mbt`
lowers it with `lower_module`, composes it with the engine's vertex
entry and a binding-4 uniform struct, and registers the result as a
custom `Material.shader` program whose `phase` uniform is animated
from a Director fixed system. First engine run caught a real lowering
bug — a tail if-expression was emitted as a bare statement block
(no `return`), producing an invalid pipeline; `to_wgsl` now lowers
tail if-expressions to branch `return`s (regression-tested).

Generator subset limits (learned from the cocos-app integration):
scanned files must avoid `@pkg.`-qualified calls, `#|` multiline
strings, multi-line call arguments, record literals, and
`Type::ctor` definitions — put host helpers in unscanned sibling
files (same package) and keep marked bodies to plain calls,
operators, lets, if/for/match and tail expressions. Tail
if-expressions lower to branch `return`s, including
multi-statement branches.

## Examples

Ported shader-effect examples live in `examples/` (one effect per
file; generator inputs only — no `moon.pkg`, so the package build
ignores them). Each marked function follows the gallery contract
(scalar `Double` params, `Vec2f` warp or `Double` value/coverage
return); run the generator standalone to emit the `<stem>.gpu.mbt`
registration beside each source. Per-file headers record provenance,
license, and any simplification made to fit the generator subset.

| Example | Source | Effect |
|---|---|---|
| `examples/holt_uv_transform.mbt` | Holt kit `guest/shaders/src/gpu/kit/uvTransform.ts` (`applyUVTransform`) | Rotate/scale/offset uv about an anchor in aspect-corrected square space |
| `examples/holt_warp_bulge.mbt` | Holt kit `guest/shaders/src/gpu/kit/warpMaps.ts` (`bulgeUV`) | Bulge/pinch warp with smooth + quadratic falloff |
| `examples/holt_reveal_angular.mbt` | Holt kit `guest/shaders/src/gpu/kit/reveal.ts` (`angularCoord`) | Clock-sweep coverage coordinate (cw/ccw/both modes) |
| `examples/workbench_disco.mbt` | example-gpu-workbench `typegpu/disco.ts` | Iterative fract-warp radial field with cosine-palette intensity, scalarized |
| `examples/workbench_circles.mbt` | example-gpu-workbench `typegpu/sdf.ts` (+ `circles.ts` edge fade) | Pulsing disc SDF soft coverage mask |
| `examples/workbench_noise.mbt` | example-gpu-workbench `typegpu/noise.ts` | Animated 4-octave value-noise fbm field (perlin3d approximated) |
| `examples/workbench_matmul.mbt` | example-gpu-workbench `typegpu/matrix-multiplication.ts` (`multiply` kernel) | Compute matmul: one invocation per output cell over flat storage arrays, dims as uniform params |
| `examples/workbench_boids_step.mbt` | example-gpu-workbench `typegpu/boids.ts` (`simulate` kernel) | Compute boids step (reduced): bounded neighbour scan with separation/alignment/cohesion, ping-pong storage |
| `examples/workbench_raymarch.mbt` | example-gpu-workbench `typegpu/ray-marching.ts` (`rayMarch` loop) | Fragment ray march: 64-step sphere tracing of smooth-unioned spheres + rotating box over a checker floor, scalarized |
| `examples/workbench_sdf.mbt` | example-gpu-workbench `typegpu/sdf.ts` (+ `ray-marching.ts` smooth union/box) | Combined SDF field: pulsing disc smooth-unioned with a rotating box, raw signed distance |
| `examples/workbench_dials.mbt` | example-gpu-workbench `dither/gauge.ts` (dial configs in `dither/entries/gauge.ts`; `typegpu/dial-fragments/batch*.ts` are config-only) | Gauge/dial tone: segmented arc track + filled segments + needle at the reading angle (value/segments/form params), scalarized |
| `examples/holt_wave_step.mbt` | Holt kit `guest/shaders/src/gpu/kit/waves.ts` (`propagateKernel`) | Compute damped wave step: `(avg - prev) * damp` over prev/curr/next flat storage with edge-clamped neighbours + Gaussian cursor splat |

Compute entries use `EntryKind::Compute(wg_x, wg_y, wg_z)` (generator
marker: `/// @compute(8, 8, 1)`). Params named `gid`/`wgid`/`lid`
lower to `@builtin(global_invocation_id|workgroup_id|local_invocation_id)`;
remaining scalar params bundle into a `<fn>_params` uniform struct
bound after the storage buffers as the per-fn `<fn>_u_params`
variable (`<fn>_u_params.<name>` in the body).
Storage buffers are declared in the generator dialect as
`pub let cells : StorageArray[UInt] = []` and become
`var<storage, …>` globals in declaration order, with the access
mode inferred from the body: `read_write` iff the body writes the
buffer (assignment, postfix, or atomic RMW), otherwise `read` —
see `fixtures/compute_game_of_life.mbt` for the full convention.
