#!/usr/bin/env bash
# Unpack a packed SDK tarball into scratchpad/ and verify a standalone
# consumer app via moon.work on both --target native and --target js.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

export PATH="${PATH}:${HOME}/.moon/bin"
ROOT="$(pwd)"
if [[ -z "${MOON_HOME:-}" && -d "${ROOT}/../../mbt-platforms/local-registry/moon-home" ]]; then
  export MOON_HOME="$(cd "${ROOT}/../../mbt-platforms/local-registry/moon-home" && pwd)"
fi
unset MOON_WORK MOON_REGISTRY_API MOONCAKES_REGISTRY

VERSION="$(sed -n 's/^version *= *"\([^"]*\)".*/\1/p' moon.mod | head -1)"
if [[ -z "${VERSION}" ]]; then
  echo "error: could not parse version from moon.mod" >&2
  exit 1
fi

mkdir -p "${ROOT}/scratchpad"
WORK="$(mktemp -d "${ROOT}/scratchpad/sdk-consumer.XXXXXX")"
trap 'rm -rf "${WORK}"' EXIT

mkdir -p _release
TARBALL="${ROOT}/_release/typegpu-${VERSION}.tar.gz"
if [[ "${TYPEGPU_SDK_REUSE:-0}" != 1 || ! -f "${TARBALL}" ]]; then
  echo "==> packing SDK (${VERSION})"
  ./scripts/pack-sdk.sh
fi

SDK="typegpu-${VERSION}"
tar -xzf "${TARBALL}" -C "${WORK}"

for excluded in BUILD.md AGENTS.public.md docs examples GpuLiveTest TypeGpu/fixtures TypeGpu/fixtures_gen node_modules flake.nix flake.lock .zed .envrc .mooncakes scripts/ci.sh; do
  if [[ -e "${WORK}/${SDK}/${excluded}" ]]; then
    echo "error: packed SDK contains excluded path '${excluded}'" >&2
    exit 1
  fi
done

if [[ ! -f "${WORK}/${SDK}/scripts/prebuild.mbtx" ]]; then
  echo "error: packed SDK missing scripts/prebuild.mbtx" >&2
  exit 1
fi

DEMO="${WORK}/hello-consumer"
mkdir -p "${DEMO}"

cat > "${WORK}/moon.work" <<EOF
members = [
  "${SDK}",
  "hello-consumer",
]
EOF

cat > "${DEMO}/moon.mod" <<EOF
name = "demo/typegpu_consumer"
version = "0.1.0"
import {
  "opraying/typegpu@${VERSION}",
}
preferred_target = "native"
supported_targets = "native+js"
EOF

cat > "${DEMO}/moon.pkg" <<'EOF'
import {
  "opraying/typegpu/TypeGpu",
}

pkgtype(kind: "executable")

supported_targets = "native+js"
EOF

cat > "${DEMO}/main.mbt" <<'EOF'
///|
fn main {
  let f = @TypeGpu.GpuFn::new(
    "add_one",
    params=[{ name: "x", ty: @TypeGpu.WgslType::F32, }],
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Bin(
            @TypeGpu.BinOp::Add,
            @TypeGpu.Expr::Var("x"),
            @TypeGpu.Expr::Num("1.0"),
          ),
        ),
      ),
    ]),
  )
  let wgsl = @TypeGpu.lower_module([f])
  if !wgsl.contains("fn add_one(") {
    abort("expected add_one WGSL function, got: " + wgsl)
  }
  let res = @TypeGpu.simulate(f, [@TypeGpu.SimValue::Scalar(41.0)])
  let ans = match res {
    @TypeGpu.SimValue::Scalar(v) => v.to_string()
    _ => "?"
  }
  println("typegpu sdk consumer: ok (" + ans + ")")
}
EOF

echo "==> native consumer check + run"
NATIVE_OUT="$(cd "${DEMO}" && moon check . --target native --deny-warn >/dev/null && moon run . --target native)"
case "${NATIVE_OUT}" in
  *"typegpu sdk consumer: ok ("*) ;;
  *)
    echo "error: native output mismatch: ${NATIVE_OUT}" >&2
    exit 1
    ;;
esac
echo "    ${NATIVE_OUT}"

echo "==> js consumer check + run"
JS_OUT="$(cd "${DEMO}" && moon check . --target js --deny-warn >/dev/null && moon run . --target js)"
case "${JS_OUT}" in
  *"typegpu sdk consumer: ok ("*) ;;
  *)
    echo "error: js output mismatch: ${JS_OUT}" >&2
    exit 1
    ;;
esac
echo "    ${JS_OUT}"

echo "mbt-typegpu sdk consumer: ok (native + js)"
