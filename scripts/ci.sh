#!/usr/bin/env bash
# Main CI gate for opraying/typegpu. Run once at the end of a change.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

echo "==> 1. tree integrity (scripts/check-tree.sh)"
./scripts/check-tree.sh

echo "==> 2. MoonBit idiom & overlay ratchet (scripts/check-mbt-idioms.mjs)"
node scripts/check-mbt-idioms.mjs

echo "==> 3. moonfmt (hand-written MoonBit sources)"
./scripts/check-fmt.sh check

echo "==> 4. snapshot freshness (scripts/typegpu-build.sh generate --check)"
./scripts/typegpu-build.sh generate --check

echo "==> 5. whole-module 0-warning check (native + js)"
./scripts/typegpu-build.sh check

echo "==> 6. package tests (native incl. GpuLiveTest + js)"
./scripts/typegpu-build.sh test

echo "==> 7. .moonignore packaging check"
./scripts/typegpu-build.sh publish-check

echo "==> 8. consumer SDK tarball & standalone check"
./scripts/pack-sdk.sh --check

echo "ci: ok"
