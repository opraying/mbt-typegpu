#!/usr/bin/env bash
# Scaffold a minimal standalone MoonBit app importing opraying/typegpu.
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <target-dir> [module-name]" >&2
  exit 2
fi

DEST="$1"
MOD="${2:-demo/typegpu_app}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VERSION="$(sed -n 's/^version *= *"\([^"]*\)".*/\1/p' "${SCRIPT_DIR}/../moon.mod" | head -1)"
VERSION="${VERSION:-0.1.0}"

mkdir -p "${DEST}"
cat > "${DEST}/moon.mod" <<EOF
name = "${MOD}"
version = "0.1.0"
preferred_target = "native"
supported_targets = "native+js"

import {
  "opraying/typegpu@${VERSION}",
}
EOF

cat > "${DEST}/moon.pkg" <<'EOF'
import {
  "opraying/typegpu/TypeGpu",
}

pkgtype(kind: "executable")

supported_targets = "native+js"
EOF

cat > "${DEST}/main.mbt" <<'EOF'
///|
fn main {
  let f = @TypeGpu.full_screen_triangle()
  let wgsl = @TypeGpu.lower_module([f])
  println("typegpu starter ok: wgsl_bytes=" + wgsl.length().to_string())
}
EOF

echo "scaffolded ${MOD} in ${DEST} (opraying/typegpu@${VERSION})"
