# Build, Test & Packaging Guide (`opraying/typegpu`)

How to generate registrations, check, test, benchmark, and package consumer SDKs for `opraying/typegpu` (`native + js`).
Repository invariants live in [`AGENTS.md`](AGENTS.md).

## 1. Prerequisites

- MoonBit toolchain (`moon` / `moonx` / `moonfmt` v0.10.22+).
- Native `wgpu-native` static kit (resolved via `opraying/webgpu` for `GpuLiveTest` Metal/Vulkan/DX12 validation).
- Node.js (for `scripts/check-mbt-idioms.mjs` and `--target js` test runs).

## 2. Unified CLI and Forced Recipes

| Command | Role |
| --- | --- |
| `./scripts/typegpu-build.sh generate [Pkg ...] [--with-deps] [-j N] [--force] [--check]` | Run `scripts/prebuild.mbtx` write-if-changed over `TypeGpu/fixtures/` and `examples/`. |
| `./scripts/typegpu-build.sh check [Pkg ...]` | Run ONE `moon check --deny-warn --target native` and ONE `--target js`. |
| `./scripts/typegpu-build.sh test [args...]` | Run `moon test` on `native` (`TypeGpu`, `TypeGpu/fixtures_gen`, `GpuLiveTest`) and `js`. |
| `./scripts/typegpu-build.sh build <path>` / `run <path>` | `moon build` / `moon run` (`MOON_TARGET=native\|js`). |
| `./scripts/typegpu-build.sh pack [--generate] [--check]` | Stage consumer tarball `_release/typegpu-<version>.tar.gz`. |
| `./scripts/typegpu-build.sh publish-check` | Tree invariants, 0-warning dual-target check, and `.moonignore` archive check (keeps `scripts/prebuild.mbtx`). |
| `./scripts/typegpu-build.sh fmt` / `fmt-check` | Format / check hand-written MoonBit sources via `moonfmt`. |

| # | Situation | Command |
| --- | --- | --- |
| **R1** | Regenerate fixtures after editing generator/inputs | `./scripts/typegpu-build.sh generate TypeGpu --with-deps` then `check` |
| **R2** | Verify all `.gpu.mbt` snapshots match generator | `./scripts/typegpu-build.sh generate --check` |
| **R3** | 0-warning dual-target check | `./scripts/typegpu-build.sh check` |
| **R4** | Runtime + Metal GPU tests | `./scripts/typegpu-build.sh test` |
| **R5** | Tree, idiom, fmt & packaging checks | `./scripts/check-tree.sh` and `./scripts/typegpu-build.sh publish-check` |
| **R6** | Full CI gate, once | `./scripts/ci.sh` |
| **R7** | Consumer SDK tarball & standalone smoke | `./scripts/typegpu-build.sh pack --check` and `./scripts/test-sdk-consumer.sh` |
| **R14** | Force rewrite generated files | `./scripts/typegpu-build.sh generate --force` |
| **R15** | Standalone `.gpu.mbt` generation beside input | `moonx scripts/prebuild.mbtx <path/to/shader.mbt>` |
