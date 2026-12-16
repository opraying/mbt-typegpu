# TSRS parity status (opraying/typegpu vs TSRS `ts_ext_typegpu`, 68 cases)

Census performed 2026-12-16 against
`tsrs/crates/ts_ext_typegpu/cases/` (68 case directories; several
auto-naming cases duplicate the same input, so distinct semantics
are fewer). Status meanings: **COVERED** = MoonBit fixture +
snapshot (tinyest and/or WGSL) pinning the same semantics ·
**PARTIAL** = fixture exists but a facet is unpinned or only partly
exercised · **GAP-A** = expressible today, fixture added ·
**GAP-B** = blocked by a named generator construct (exact abort
recorded) · **GAP-C** = TS-source-transform surface with no
MoonBit analog (idiom given instead).

## Counts after the 2026-12-16 alignment round

| status | then (census) | +alignment | +completion |
|---|---|---|---|
| COVERED | 10 | 14 | 16 |
| PARTIAL | 13 | 10 | 15 |
| GAP-A | 1 | 0 | 0 |
| GAP-B | 11 | 11 | 4 |
| GAP-C | 33 | 33 | 33 |

Per category: tinyest-ast **9/9 COVERED** (index-access and logical
upgraded in the alignment round — co-located `a[i]` + `o["k"]`
fixture and nested `(a && b) || (c ?? a)` fixture, tinyest bodies
byte-identical to TSRS `theirs.ts`); externals now 4 COVERED
(`$`-deref landed in the completion round) / 1 GAP-C (private
props); shells-wraps-argument now COVERED in shape; use-gpu
hoisting rows moved GAP-B -> PARTIAL (nested marked fns lift to
top-level registrations; TS emission-order/comment semantics
remain GAP-C).

## GAP-B (4 remaining) — blocked constructs and MoonBit idioms

Resolved since the census: `$` deref is supported end-to-end
(tokenizer, transparent lowering/simulate semantics, `tsrs_deref`
fixture pinning the TSRS tinyest shape) and nested marked fns lift
automatically to top-level registrations (`tsrs_nested` fixture;
registration is order-independent because fixtures are scanned,
not compiled — TS hoisting emission order remains GAP-C).

Remaining GAP-B rows reduce to inline fn/arrow expressions as call
arguments or object values (3 shell-arg rows + object-methods
row). Idiom: named top-level `/// @gpu fn` (or arrow-let)
referenced by name; the callee becomes an `FnRef` external /
sibling (see `tsrs_sibling`).
4. **Named record construction** `Point { x: 1 }` — now a hard
   abort with guidance (previously a silent misparse). Idiom:
   object literals `{ x: value }` for entry returns
   (`ret_fields`), or a plain constructor call.

Also GAP-B-class (kept as loud aborts, documented idioms):
call-rooted method chains `x.abs().ceil()` — bind the receiver
with `let` first (`let t = x.abs(); t.ceil()`), which is also the
natural MoonBit style; `@`-prefixed calls (`@sin(x)`) — MoonBit
has no `@name` call syntax, use bare/`@pkg.`-free names per the
generator subset.

## GAP-C (33) — TS transform surface, intentionally not implemented

Import aliasing (`tgpu as ...`, default/namespace imports),
AUTONAME wrapping (`.$name(...)`), class-field shells and
`this.*` access, export-list/default-export forms, comment
carry-over and emission reordering (hoisting), `typescript-syntax-
as-type`. MoonBit equivalents: package imports are explicit in
`moon.pkg`; names come from the MoonBit binding; struct/layout
names are given at declaration (`StructOf("Params", ...)`,
`label~`); marked fns are found by scanning top-level items —
source order and nesting do not affect registration.

## Known approximations (by design)

- `??` (coalesce) lowers to its left operand in WGSL (typed WGSL
  values are never null); the AST/tinyest shape is fully pinned.
- Fixtures referencing host externals (`ext`, `cfg`, sibling
  `FnRef`s) are snapshot-only by design: standalone WGSL cannot
  naga-validate without host declarations (5 of 57 swept modules).
- Unsized `array<T>` value parameters are pinned at AST level;
  WGSL forbids them as parameters (4 swept modules).

## Beyond TSRS: core runtime, serial, ecosystem

- **Root/fluent layer** (`TypeGpu/root.mbt`): `Root` registry with
  `fork()`/`dispose()` (reverse-order destroy/release), named
  bind-group construction, and `Slot`/`Lazy` cells — the MoonBit
  equivalents of TS `init`/`initFromDevice`, resource groups,
  `tgpu.slot` and `tgpu.lazy`. Deliberately not ported:
  `privateVar`/`workgroupVar` (storage buffers cover the use
  cases; workgroup-memory optimization is a future lowering
  extension), `unroll` (WGSL loops are already emitted; unrolling
  is a resolve-time optimization), `immediate`/`querySet`
  (platform surfaces already in `@gpu`), `resolveWithContext`
  (comptime inlining + `simulate` externals are the equivalents).
- **Serial** (`TypeGpu/serial.mbt`): `serialize_schema` /
  `deserialize_schema` speaking the TS `SerializedDataSchema` JSON
  wire format for the Layout subset (leaf `d` keys, array/
  disarray/struct/unstruct, align/size decorated). Texture/atomic
  schemas live in the `WgslType` domain here; location-style data
  attribs abort loudly (they are `ParamAttr`s in this port).
- **Ecosystem shader libraries**: `@typegpu/color` core
  conversions (srgb/oklab/ycbcr/hsv, 10 fns in
  `fixtures/eco_color.mbt`; hex parsing is host-side in
  `examples/support.mbt` mirroring upstream's comptime fns;
  gamut-mapping trio not ported — full CSS gamut mapping is a
  project of its own), `@typegpu/sdf` core 2d/3d distance
  functions (`fixtures/eco_sdf.mbt`; bezier pair, triangle,
  rhombus, box-frame and jump-flood not ported),
  `@typegpu/noise` hashes/generators as pure state functions
  (`fixtures/eco_noise.mbt`; perlin2d/3d are cache-backed in
  upstream and not ported). `@typegpu/gl` and `@typegpu/three`
  are intentionally abandoned: MoonBit has its own Three.js port
  to integrate against later, and WebGL interop has no native
  meaning here.
- **Real-GPU validation** (`GpuLiveTest/`): Game-of-Life, matmul
  and boids compute kernels plus a struct-IO render pass run
  through `create_*_pipeline2` on Metal (wgpu-native via
  mbt-webgpu's `WebGPUNative`) and compared against `simulate`.
