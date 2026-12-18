# typegpu (`mbt-typegpu`)

Module `opraying/typegpu` (`supported_targets = "native+js"`): TypeGPU-style build-time shader authoring for MoonBit built on `opraying/webgpu`, providing typed data schemas (`Layout` layout/alignment/packing/serde), tinyest AST serialization, WGSL lowering (`Vertex`/`Fragment`/`Compute`, storage/uniform/texture bindings, struct returns), runtime declaration/pipeline helpers (`Root`, `NamedLayout`, `PipelineDesc`), CPU `simulate` interpreter, and the `scripts/prebuild.mbtx` prebuild generator.

## Layout

| Path | Role |
| --- | --- |
| `TypeGpu/` | Hand-written core (`ast.mbt`, `tinyest.mbt`, `wgsl.mbt`, `schema.mbt`, `builtins.mbt`, `declare.mbt`, `pipeline.mbt`, `root.mbt`, `serial.mbt`, `simulate.mbt`, `common.mbt`) |
| `TypeGpu/fixtures/` | Generator dialect inputs mirroring upstream TypeGPU/TSRS cases (`/// @gpu`, arrow lets, `$` deref; not compiled) |
| `TypeGpu/fixtures_gen/` | Committed `*.gpu.mbt` registrations emitted by `scripts/prebuild.mbtx` + WGSL/tinyest/simulate snapshot tests |
| `examples/` | Ported Holt and gpu-workbench shader bodies (`*.mbt` inputs, generated `*.gpu.mbt`, and host `support.mbt`) |
| `GpuLiveTest/` | Native-only real-GPU validation (`wgpu-native`/Metal) comparing GPU compute/render outputs against `simulate` |
| `scripts/` | `typegpu-build.sh`, `ci.sh`, `check-tree.sh`, `check-fmt.sh`, `check-mbt-idioms.mjs`, `pack-sdk.sh`, `test-sdk-consumer.sh`, `prebuild.mbtx` |
| `BUILD.md`, `README.md` | Build/packaging cookbook and human introduction (`AGENTS.md` keeps only forced rules) |

## Invariants

- **Core target isolation & dependency lightness**: `TypeGpu/` and `examples/` are strictly `native+js` with zero raw `extern` FFI, depending only on `opraying/webgpu/WebGPU`; `GpuLiveTest/` is `native`-only via `opraying/webgpu/WebGPUNative`.
- **Snapshot & tinyest parity**: `TypeGpu/fixtures_gen/*.gpu.mbt` and `examples/*.gpu.mbt` are generated outputs of `scripts/prebuild.mbtx` — regenerate instead of hand-editing; `./scripts/typegpu-build.sh generate --check` fails on stale snapshots.
- **Single-process checking & loop bans**: Always run `./scripts/typegpu-build.sh check` (one `moon check --deny-warn` per target `native`/`js`). Never loop `for p in ...; moon check`, never delete `_build/` first, and never run `ci.sh` per file save.
- **No machine-local paths or credentials**: Resolve tools via `PATH` and env vars (`MOON_HOME`, `MOON_WORK`, `API_BASELINE_DIR`); never hardcode `/Users/...` or host credentials.

## Forced Recipes

| # | Situation | Command (from repo root) | Forbidden substitutes |
| --- | --- | --- | --- |
| R1 | Inner loop: regenerate fixtures after edit | `./scripts/typegpu-build.sh generate TypeGpu --with-deps` then `check` | hand-editing `*.gpu.mbt`; `ci.sh` |
| R2 | Regenerate / verify all `*.gpu.mbt` snapshots | `./scripts/typegpu-build.sh generate --check` | deleting caches first |
| R3 | Whole-module 0-warning check (`native` + `js`) | `./scripts/typegpu-build.sh check` | `for p in ...; moon check` |
| R4 | Unit + live GPU tests (`native` + `js`) | `./scripts/typegpu-build.sh test` | skipping `js` or `GpuLiveTest` |
| R5 | Tree, idiom, fmt & packaging invariants | `./scripts/check-tree.sh` and `./scripts/typegpu-build.sh publish-check` | skipping `--check` |
| R6 | Full CI gate (**once** at end) | `./scripts/ci.sh` | running `ci.sh` per save |
| R7 | Consumer SDK tarball & standalone smoke | `./scripts/typegpu-build.sh pack --check` and `./scripts/test-sdk-consumer.sh` | packing without `--check` |
| R14 | Force rewrite all generated `.gpu.mbt` files | `./scripts/typegpu-build.sh generate --force` | `rm -rf _build` / `_cache` |
| R15 | Standalone shader file prebuild | `moonx scripts/prebuild.mbtx <file.mbt>` | manual boilerplate registration |

## Guardrails

- **Write-if-changed**: `scripts/prebuild.mbtx` only writes `<stem>.gpu.mbt` when bytes differ (unless `TYPEGPU_PREBUILD_FORCE=1`), keeping warm incremental `moon check` intact; `.moonignore` keeps `scripts/prebuild.mbtx` in packaged archives while excluding dev scripts/fixtures.
- **Formatting exclusions**: `scripts/check-fmt.sh` formats all hand-written compiled sources (`TypeGpu/`, `GpuLiveTest/`, `examples/support.mbt`, `scripts/prebuild.mbtx`) while skipping generator dialect inputs (`TypeGpu/fixtures/`, shader `examples/*.mbt`) and single-line `*.gpu.mbt`.
- **Regression check**: After editing build/CI scripts or generators, run `../../mbt-platforms/verify-script-ux.sh` and `../../mbt-platforms/bench-platforms.py --only typegpu` (or `benchmarks/run-bench.py` for `TypeGpuBench`).

## Workspace & Temporary Files

- **Shared workspace**: Build/test via `source "$HOME/.cache/mbt/workspaces/core/env.sh"` (or an isolated `mbt-workspace ws init` dir); never leave tracked `_build/`, `.mooncakes/`, or `moon.work` in the repo.
- **Temp files (`scratchpad/`)**: Put all agent temp files, logs, probes, and consumer smoke workspaces in `scratchpad/` (gitignored & `.moonignore`d) — never `/tmp`, `$TMPDIR`, or `$HOME`. Never commit or import it.
- **Ephemeral workspaces (exception, must expire)**: A non-core workspace is allowed ONLY for an isolated branch override, a custom member subset absent from core, or parallel-session isolation. It MUST be named with task + date (`$HOME/.cache/mbt/workspaces/<task>-<MMDD>` or `scratchpad/<task>-ws-<MMDD>`) and MUST be deleted at task end. Backstop collector: `mbt-workspace ws gc --clean` (default expiry 48h; `core` and `proofs/` are never collected). Unnamed or undated workspaces are garbage by definition.
- **Task-end cleanup contract (proof-only retention)**: A task is NOT done until cleanup runs. Delete every build workspace/directory you created (cache workspaces, trial `*-ws` dirs, in-repo `_build/`, introduced `node_modules/`/`target/`), then run `mbt-workspace ws hygiene --clean`. Retain ONLY acceptance/handoff proof under `scratchpad/proofs/<MMDD>-<task>/`: screenshots of finished pages, trimmed logs for failures/blockers, and a short report — enough for a human to verify the result and continue the work. Limits per proof dir: at most 20 files and 100 MB total (one representative screenshot per page; tail logs and redact secrets). Everything else left in `scratchpad/` becomes garbage. The final reply MUST carry a cleanup line — `Cleanup: deleted <dirs>; proofs retained at <path> (<n> files, <size>)` — no cleanup line means the task is incomplete.

## Development & Release Workflow

- **Daily loop**: Load workspace env → edit `TypeGpu/` or fixtures → `./scripts/typegpu-build.sh generate` → `./scripts/typegpu-build.sh fmt` → `moon info` (`pkg.generated.mbti`) → `./scripts/typegpu-build.sh check` & `test` → `./scripts/ci.sh` once → commit with Conventional Commits (`feat:`, `fix:`, `feat!:` for breaking public API changes).
- **No manual versioning**: Never bump `moon.mod` `version`, tag `v*`, or run `moon publish` manually; releases and package audits run in `../mbt-workspace`.
