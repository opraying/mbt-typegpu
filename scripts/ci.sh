#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

if [[ -z "${MOON_HOME:-}" && -d "/Users/kee/Workspace/mbt-platforms/local-registry/moon-home" ]]; then
  export MOON_HOME="/Users/kee/Workspace/mbt-platforms/local-registry/moon-home"
fi
unset MOON_WORK MOON_REGISTRY_API MOONCAKES_REGISTRY

echo "==> 1. Registry update"
moon update

echo "==> 2. Snapshot freshness (regenerate fixtures_gen + examples, expect no diff)"
before="$(find TypeGpu/fixtures_gen examples -name '*.gpu.mbt' -exec shasum {} + | sort)"
moonx scripts/prebuild.mbtx >/dev/null 2>&1
for gen in examples/*.gpu.mbt; do
  moonx scripts/prebuild.mbtx "${gen%.gpu.mbt}.mbt" >/dev/null 2>&1
done
after="$(find TypeGpu/fixtures_gen examples -name '*.gpu.mbt' -exec shasum {} + | sort)"
if [[ "${before}" != "${after}" ]]; then
  echo "generated snapshots are stale — regenerated output differs; review and commit the new snapshots" >&2
  diff <(echo "${before}") <(echo "${after}") >&2 || true
  exit 1
fi

echo "==> 3. Check native + js (TypeGpu, fixtures, examples)"
moon check --deny-warn --target native TypeGpu TypeGpu/fixtures_gen examples
moon check --deny-warn --target js TypeGpu TypeGpu/fixtures_gen examples

echo "==> 4. Tests native + js"
moon test --target native TypeGpu TypeGpu/fixtures_gen
moon test --target js TypeGpu TypeGpu/fixtures_gen

echo "==> 5. Real-GPU validation (native only, wgpu-native/Metal)"
moon check --deny-warn --target native GpuLiveTest
moon test --target native GpuLiveTest

echo "CI passed!"
