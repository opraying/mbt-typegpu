#!/usr/bin/env bash
# Build a consumer-facing source SDK tarball under _release/.
#
# Usage:
#   ./scripts/pack-sdk.sh              # pack current tree
#   ./scripts/pack-sdk.sh --generate   # run generate hook first, then pack
#   ./scripts/pack-sdk.sh --check      # pack then run moon check --deny-warn inside stage
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
REPO_ROOT="$(pwd)"

export PATH="${PATH}:${HOME}/.moon/bin"
if [[ -z "${MOON_HOME:-}" && -d "${REPO_ROOT}/../../mbt-platforms/local-registry/moon-home" ]]; then
  export MOON_HOME="$(cd "${REPO_ROOT}/../../mbt-platforms/local-registry/moon-home" && pwd)"
fi
unset MOON_REGISTRY_API MOONCAKES_REGISTRY

DO_GENERATE=0
DO_CHECK=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --generate) DO_GENERATE=1; shift ;;
    --check) DO_CHECK=1; shift ;;
    -j|--jobs)
      if [[ $# -lt 2 || ! "$2" =~ ^[1-9][0-9]*$ ]]; then
        echo "error: $1 requires a positive integer" >&2
        exit 1
      fi
      shift 2
      ;;
    -j*)
      val="${1#-j}"
      if [[ ! "${val}" =~ ^[1-9][0-9]*$ ]]; then
        echo "error: -j requires a positive integer" >&2
        exit 1
      fi
      shift
      ;;
    --jobs=*)
      val="${1#--jobs=}"
      if [[ ! "${val}" =~ ^[1-9][0-9]*$ ]]; then
        echo "error: --jobs requires a positive integer" >&2
        exit 1
      fi
      shift
      ;;
    -h|--help)
      sed -n '2,8p' "$0"
      exit 0
      ;;
    *)
      echo "unknown arg: $1" >&2
      exit 1
      ;;
  esac
done

VERSION="$(sed -n 's/^version *= *"\([^"]*\)".*/\1/p' moon.mod | head -1)"
VERSION="${VERSION:-0.1.0}"
NAME="typegpu-${VERSION}"
OUT_ROOT="_release"
TARBALL="${OUT_ROOT}/${NAME}.tar.gz"
mkdir -p "${OUT_ROOT}"
TMP="$(mktemp -d "${OUT_ROOT}/.pack.XXXXXX")"
STAGE="${TMP}/${NAME}"
trap 'rm -rf "${TMP}"' EXIT

if [[ "${DO_GENERATE}" -eq 1 ]]; then
  ./scripts/typegpu-build.sh generate
fi

mkdir -p "${STAGE}"
rsync -a \
  --exclude '/BUILD.md' \
  --exclude '/AGENTS.public.md' \
  --exclude '/docs/' \
  --exclude '/examples/' \
  --exclude '/GpuLiveTest/' \
  --exclude '/TypeGpu/fixtures/' \
  --exclude '/TypeGpu/fixtures_gen/' \
  --exclude '/scripts/_build/' \
  --exclude '/scripts/*.sh' \
  --exclude '/scripts/*.mjs' \
  --exclude '/scripts/*.json' \
  --exclude '/vendor/' \
  --exclude '/node_modules/' \
  --exclude '/flake.nix' \
  --exclude '/flake.lock' \
  --exclude '/.zed/' \
  --exclude '/.envrc' \
  --exclude '/.mooncakes/' \
  --exclude '/moon.work*' \
  --exclude '.git/' \
  --exclude '.direnv/' \
  --exclude '_build/' \
  --exclude '_cache/' \
  --exclude '_release/' \
  --exclude '.worktrees/' \
  --exclude 'scratchpad/' \
  --exclude '.gemini-task/' \
  --exclude '**/pkg.generated.mbti' \
  --exclude '.DS_Store' \
  ./ "${STAGE}/"

if [[ ! -f "${STAGE}/scripts/prebuild.mbtx" ]]; then
  echo "error: staged SDK missing required scripts/prebuild.mbtx" >&2
  exit 1
fi
if [[ ! -f "${STAGE}/Prelude/prelude.mbt" ]]; then
  echo "error: staged SDK missing required Prelude/prelude.mbt" >&2
  exit 1
fi
for eco_req in Color/color.mbt Sdf/sdf.mbt Sdf/jump_flood.mbt Noise/noise.mbt Geometry/geometry.mbt Shaders/Kit/blend.mbt Shaders/composer.mbt Shaders/Effects/registry.mbt; do
  if [[ ! -f "${STAGE}/${eco_req}" ]]; then
    echo "error: staged SDK missing required ${eco_req}" >&2
    exit 1
  fi
done

for forbidden in BUILD.md AGENTS.public.md docs examples GpuLiveTest TypeGpu/fixtures TypeGpu/fixtures_gen node_modules flake.nix flake.lock .zed .envrc .mooncakes scripts/ci.sh; do
  if [[ -e "${STAGE}/${forbidden}" ]]; then
    echo "error: staged SDK contains excluded path: ${forbidden}" >&2
    exit 1
  fi
done

if command -v pigz >/dev/null 2>&1; then
  tar -C "${TMP}" -cf - "${NAME}" | pigz -1 > "${TARBALL}"
else
  GZIP=-1 tar -C "${TMP}" -czf "${TARBALL}" "${NAME}"
fi
echo "wrote ${TARBALL}"

if [[ "${DO_CHECK}" -eq 1 ]]; then
  echo "==> moon check in staged SDK (native + js)"
  (
    cd "${STAGE}"
    unset MOON_WORK
    moon check --deny-warn --target native TypeGpu Prelude Color Sdf Noise Geometry Shaders/Kit Shaders Shaders/Effects
    moon check --deny-warn --target js TypeGpu Prelude Color Sdf Noise Geometry Shaders/Kit Shaders Shaders/Effects
  )
fi
