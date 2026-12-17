#!/usr/bin/env bash
# Unified generate, check, test, build, run, publish-check, fmt, and pack CLI for mbt-typegpu.
#
# Usage:
#   ./scripts/typegpu-build.sh generate [Pkg ...] [--with-deps] [-j N|--jobs N] [--force] [--check]
#   ./scripts/typegpu-build.sh check [Pkg ...]
#   ./scripts/typegpu-build.sh test [moon test args...]
#   ./scripts/typegpu-build.sh build <path> [args...]
#   ./scripts/typegpu-build.sh run <path> [-- args...]
#   ./scripts/typegpu-build.sh pack [--generate] [--check] [-j N]
#   ./scripts/typegpu-build.sh publish-check
#   ./scripts/typegpu-build.sh fmt | fmt-check
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

export PATH="${PATH}:${HOME}/.moon/bin"

if [[ -z "${MOON_HOME:-}" && -d "${REPO_ROOT}/../../mbt-platforms/local-registry/moon-home" ]]; then
  export MOON_HOME="$(cd "${REPO_ROOT}/../../mbt-platforms/local-registry/moon-home" && pwd)"
fi
unset MOON_REGISTRY_API MOONCAKES_REGISTRY

usage() {
  cat <<'EOF'
Usage:
  ./scripts/typegpu-build.sh <command> [args...]

Core commands:
  generate [Pkg ...] [--with-deps] [-j N|--jobs N] [--force] [--check]
                           Regenerate `TypeGpu/fixtures_gen/*.gpu.mbt` and `examples/*.gpu.mbt` via prebuild.mbtx.
  check [Pkg ...]          Run ONE `moon check --deny-warn` per target (`native` and `js`, or `MOON_TARGET`).
  test [args...]           Run `moon test` on `native` (`TypeGpu`, `TypeGpu/fixtures_gen`, `GpuLiveTest`, `Prelude`, `Color`, `Sdf`, `Noise`, `Geometry`, `Shaders/Kit`, `Shaders`, `Shaders/Effects`) and `js` (all except `GpuLiveTest`).
  build <path> [args...]   Run `moon build <path> --target <native|js>`.
  run <path> [-- args...]  Run `moon run <path> --target <native|js>`.
  pack [--generate] [--check] [-j N]
                           Stage consumer SDK tarball under `_release/`.

Quality commands:
  publish-check            Verify tree invariants, 0-warning check, and .moonignore archive.
  fmt                      Format tracked hand-written MoonBit sources via moonfmt.
  fmt-check                Verify MoonBit formatting without modifying files.
EOF
}

strip_pkg_prefix() {
  local p="$1"
  p="${p#opraying/typegpu/}"
  printf '%s\n' "${p}"
}

cmd="${1:-}"
[[ $# -gt 0 ]] && shift
case "${cmd}" in
  generate|generated)
    DO_CHECK=0
    DO_FORCE=0
    while [[ $# -gt 0 ]]; do
      case "$1" in
        --check) DO_CHECK=1; shift ;;
        --with-deps) shift ;;
        --force) DO_FORCE=1; shift ;;
        -j|--jobs)
          if [[ $# -lt 2 || ! "$2" =~ ^[1-9][0-9]*$ ]]; then
            echo "error: $1 requires a positive integer" >&2
            exit 1
          fi
          shift 2
          ;;
        -j*)
          jval="${1#-j}"
          if [[ ! "${jval}" =~ ^[1-9][0-9]*$ ]]; then
            echo "error: -j requires a positive integer" >&2
            exit 1
          fi
          shift
          ;;
        --jobs=*)
          jval="${1#--jobs=}"
          if [[ ! "${jval}" =~ ^[1-9][0-9]*$ ]]; then
            echo "error: --jobs requires a positive integer" >&2
            exit 1
          fi
          shift
          ;;
        -h|--help) usage; exit 0 ;;
        --*)
          echo "error: unknown flag for generate: $1" >&2
          exit 1
          ;;
        *) shift ;;
      esac
    done
    if [[ "${DO_CHECK}" -eq 1 ]]; then
      before="$(find TypeGpu/fixtures_gen examples -name '*.gpu.mbt' -exec shasum {} + | sort)"
    fi
    if [[ "${DO_FORCE}" -eq 1 ]]; then
      export TYPEGPU_PREBUILD_FORCE=1
    fi
    moonx scripts/prebuild.mbtx >/dev/null
    ex_inputs=()
    for gen in examples/*.gpu.mbt; do
      src="${gen%.gpu.mbt}.mbt"
      if [[ -f "${src}" ]]; then
        ex_inputs+=("${src}")
      fi
    done
    if [[ ${#ex_inputs[@]} -gt 0 ]]; then
      moonx scripts/prebuild.mbtx "${ex_inputs[@]}"
    fi
    if [[ "${DO_CHECK}" -eq 1 ]]; then
      after="$(find TypeGpu/fixtures_gen examples -name '*.gpu.mbt' -exec shasum {} + | sort)"
      if [[ "${before}" != "${after}" ]]; then
        echo "generated snapshots are stale — regenerated output differs; review and commit the new snapshots" >&2
        diff <(echo "${before}") <(echo "${after}") >&2 || :
        exit 1
      fi
      echo "generate --check: snapshots up to date"
    fi
    ;;
  check)
    PKGS=()
    for a in "$@"; do
      case "$a" in
        -h|--help) usage; exit 0 ;;
        *) PKGS+=("$(strip_pkg_prefix "$a")") ;;
      esac
    done
    if [[ ${#PKGS[@]} -gt 0 ]]; then
      if [[ "${MOON_TARGET:-}" == "js" ]]; then
        moon check --deny-warn --target js "${PKGS[@]}"
      elif [[ "${MOON_TARGET:-}" == "native" ]]; then
        moon check --deny-warn --target native "${PKGS[@]}"
      else
        moon check --deny-warn --target native "${PKGS[@]}"
        moon check --deny-warn --target js "${PKGS[@]}"
      fi
    else
      if [[ -n "${MOON_TARGET:-}" ]]; then
        if [[ "${MOON_TARGET}" == "native" ]]; then
          moon check --deny-warn --target native TypeGpu TypeGpu/fixtures_gen examples GpuLiveTest Prelude Color Sdf Noise Geometry Shaders/Kit Shaders Shaders/Effects
        else
          moon check --deny-warn --target "${MOON_TARGET}" TypeGpu TypeGpu/fixtures_gen examples Prelude Color Sdf Noise Geometry Shaders/Kit Shaders Shaders/Effects
        fi
      else
        moon check --deny-warn --target native TypeGpu TypeGpu/fixtures_gen examples GpuLiveTest Prelude Color Sdf Noise Geometry Shaders/Kit Shaders Shaders/Effects
        moon check --deny-warn --target js TypeGpu TypeGpu/fixtures_gen examples Prelude Color Sdf Noise Geometry Shaders/Kit Shaders Shaders/Effects
      fi
    fi
    ;;
  test)
    if [[ $# -gt 0 ]]; then
      if [[ -n "${MOON_TARGET:-}" ]]; then
        moon test --target "${MOON_TARGET}" "$@"
      else
        moon test --target native "$@"
        moon test --target js "$@"
      fi
    else
      if [[ "${MOON_TARGET:-}" == "js" ]]; then
        moon test --target js TypeGpu TypeGpu/fixtures_gen Prelude Color Sdf Noise Geometry Shaders/Kit Shaders Shaders/Effects
      elif [[ "${MOON_TARGET:-}" == "native" ]]; then
        moon test --target native TypeGpu TypeGpu/fixtures_gen GpuLiveTest Prelude Color Sdf Noise Geometry Shaders/Kit Shaders Shaders/Effects
      else
        moon test --target native TypeGpu TypeGpu/fixtures_gen GpuLiveTest Prelude Color Sdf Noise Geometry Shaders/Kit Shaders Shaders/Effects
        moon test --target js TypeGpu TypeGpu/fixtures_gen Prelude Color Sdf Noise Geometry Shaders/Kit Shaders Shaders/Effects
      fi
    fi
    ;;
  build)
    if [[ $# -eq 0 ]]; then
      echo "error: build requires <path>" >&2
      exit 1
    fi
    if [[ "$1" == "-h" || "$1" == "--help" ]]; then
      usage
      exit 0
    fi
    moon build "$@" --target "${MOON_TARGET:-native}"
    ;;
  run)
    if [[ $# -eq 0 ]]; then
      echo "error: run requires <path>" >&2
      exit 1
    fi
    if [[ "$1" == "-h" || "$1" == "--help" ]]; then
      usage
      exit 0
    fi
    moon run "$@" --target "${MOON_TARGET:-native}"
    ;;
  publish-check)
    ./scripts/check-tree.sh
    "$0" check
    list="$(moon package --list --target-dir _build/publish-check 2>&1)"
    rm -rf _build/publish-check
    if [[ -d _build && -z "$(ls -A _build 2>/dev/null)" ]]; then
      rmdir _build
    fi
    if grep -E '^(examples|GpuLiveTest|TypeGpu/fixtures|TypeGpu/fixtures_gen|docs|vendor|node_modules|scripts/_build|\.zed|\.direnv|\.mooncakes|_build|_cache|_release|scratchpad|\.gemini-task)/|(^|/)pkg\.generated\.mbti$|(^|/)\.DS_Store$|^(BUILD\.md|AGENTS\.public\.md|flake\.nix|flake\.lock|\.envrc)$|\.(sh|py|mjs|cjs|ts|patch|yml|yaml|supp)$' <<<"${list}" >&2; then
      echo "error: archive would ship excluded files (see .moonignore)" >&2
      exit 1
    fi
    if ! grep -qx 'scripts/prebuild\.mbtx' <<<"${list}"; then
      echo "error: archive is missing required prebuild script scripts/prebuild.mbtx" >&2
      exit 1
    fi
    if ! grep -qx 'Prelude/prelude\.mbt' <<<"${list}" || ! grep -qx 'Prelude/moon\.pkg' <<<"${list}"; then
      echo "error: archive is missing required Prelude package files" >&2
      exit 1
    fi
    for eco_req in Color/color.mbt Color/moon.pkg Sdf/sdf.mbt Sdf/jump_flood.mbt Sdf/moon.pkg Noise/noise.mbt Noise/moon.pkg Geometry/geometry.mbt Geometry/moon.pkg Shaders/Kit/moon.pkg Shaders/Kit/blend.mbt Shaders/Kit/blur.mbt Shaders/moon.pkg Shaders/composer.mbt Shaders/pass_manager.mbt Shaders/Effects/moon.pkg Shaders/Effects/registry.mbt; do
      if ! grep -qx "${eco_req}" <<<"${list}"; then
        echo "error: archive is missing required ecosystem file ${eco_req}" >&2
        exit 1
      fi
    done
    echo "publish-check: ok ($(awk '/^[A-Za-z0-9_.\/-]+$/{n++} END{print n+0}' <<<"${list}") files in the archive)"
    ;;
  pack)
    ./scripts/pack-sdk.sh "$@"
    ;;
  fmt)
    ./scripts/check-fmt.sh write
    ;;
  fmt-check)
    ./scripts/check-fmt.sh check
    ;;
  -h|--help|"")
    usage
    [[ -n "${cmd}" ]] && exit 0 || exit 2
    ;;
  *)
    echo "error: unknown command '${cmd}'" >&2
    usage >&2
    exit 2
    ;;
esac
