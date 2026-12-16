# typegpu

`opraying/typegpu` (`native+js`) is a TypeGPU-equivalent shader authoring
package for MoonBit: typed data schemas with WGSL layout/packing, a
tinyest AST mirroring the TypeScript TypeGPU plugin's serialized form,
WGSL lowering, and a `.mbtx` prebuild generator that rewrites marked
(`/// @gpu`) MoonBit functions into registered `GpuFn` values.
Parity targets are the TSRS `ts_ext_typegpu` cases in
`~/Workspace/github/tsrs/crates/ts_ext_typegpu/cases`.

## Layout

| Path | Role |
| --- | --- |
| `TypeGpu/` | Core package: AST (`ast.mbt`), tinyest serialization (`tinyest.mbt`), WGSL lowering (`wgsl.mbt`), schemas/layout/packing (`schema.mbt`) |
| `TypeGpu/fixtures/` | MoonBit translations of TSRS cases (generator inputs, marked `/// @gpu`; subset dialect documented in `scripts/prebuild.mbtx`) |
| `TypeGpu/fixtures_gen/` | Generated registrations + snapshot tests; **generated files are checked in** — regenerate, never hand-edit |
| `scripts/prebuild.mbtx` | Generator + prebuild hook (`--moonbit-unstable-prebuild`); no-args mode scans fixtures and prints `{}` JSON on stdout, diagnostics on stderr |

## Invariants

- **Tinyest parity first**: serialization kind codes and shapes follow
  `theirs.ts` in the TSRS cases; changes to the encoding need a
  corresponding case update rationale.
- **Generated code is committed**: `fixtures_gen/` output is the
  snapshot baseline; `scripts/ci.sh` fails if regeneration changes it.
- **Core stays dependency-light**: `TypeGpu` depends only on
  `opraying/webgpu` (IR + `ByteWriter`) and core; no platform surface
  code (hosts live in consumers such as `opraying/cocos-app`).
- **Single-process checking**: run `./scripts/ci.sh` once; do not loop
  `moon check` per package and do not delete `_build` first.
- **No machine-local paths** in tracked files (TSRS path in docs is the
  workspace-relative `crates/ts_ext_typegpu` reference).

## Forced Recipes

| # | Situation | Command (from repo root) | Forbidden substitutes |
| R1 | Regenerate fixtures | `moonx scripts/prebuild.mbtx` (or any `moon build`, prebuild runs it) | hand-editing `TypeGpu/fixtures_gen/*.gpu.mbt` |
| R2 | Snapshot gate | `./scripts/ci.sh` | skipping the regeneration diff |
| R3 | Tests | `moon test --target native TypeGpu TypeGpu/fixtures_gen` (+ `--target js`) | — |

## Guardrails

- **Write-if-changed**: regeneration must be idempotent; if output
  differs, review the diff as a deliberate snapshot change.
- **Subset honesty**: generator/lowering limitations (control-flow
  subset, family-blind rasterization hooks, runtime-sized array
  params) are documented in `README.md`; do not silently widen claims.

## Workspace & Temporary Files

- **Shared workspace**: attach via `mbt-workspace` or a consumer's
  `moon.work` member (e.g. `cocos-app` vendors it under
  `../../../github/mbt-typegpu`); registry pins live in `moon.mod`.
  Never commit `_build/` or `.mooncakes/`.
- **Temp files (`scratchpad/`)**: probes and logs go to the consumer
  workspace's `scratchpad/`, never `/tmp`.

## Development & Release Workflow

- **Daily loop**: edit `TypeGpu/` core or fixtures → `moonx
  scripts/prebuild.mbtx` → `moon test --target native TypeGpu
  TypeGpu/fixtures_gen` → `./scripts/ci.sh` once → commit.
- **Releases**: milestones are automated by `../mbt-workspace`; never
  bump versions or `moon publish` by hand in this repo.
