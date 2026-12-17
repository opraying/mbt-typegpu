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
if [[ ! -f "${WORK}/${SDK}/Prelude/prelude.mbt" ]]; then
  echo "error: packed SDK missing Prelude/prelude.mbt" >&2
  exit 1
fi
for eco_req in Color/color.mbt Sdf/sdf.mbt Sdf/jump_flood.mbt Noise/noise.mbt Geometry/geometry.mbt Shaders/Kit/blend.mbt Shaders/composer.mbt Shaders/Effects/registry.mbt; do
  if [[ ! -f "${WORK}/${SDK}/${eco_req}" ]]; then
    echo "error: packed SDK missing ${eco_req}" >&2
    exit 1
  fi
done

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
  "opraying/typegpu/Prelude",
  "opraying/typegpu/Color",
  "opraying/typegpu/Sdf",
  "opraying/typegpu/Noise",
  "opraying/typegpu/Geometry",
  "opraying/typegpu/Shaders/Kit" @shaders_kit,
  "opraying/typegpu/Shaders",
  "opraying/typegpu/Shaders/Effects",
}

pkgtype(kind: "executable")

supported_targets = "native+js"
EOF

cat > "${DEMO}/shader.mbt" <<'EOF'
///|
pub struct VertOut {
  pos : @Prelude.Vec4f // @builtin(position)
  uv : @Prelude.Vec2f // @location(0)
}

///|
pub struct SimCfg {
  scale : Double
}

///|
pub let sim_cfg : @Prelude.UniformVar[SimCfg] = @Prelude.UniformVar::new({
  scale: 0.5,
})

///|
pub let wg_sum : @Prelude.WorkgroupVar[Double] = @Prelude.WorkgroupVar::new(0.0)

///|
/// Non-GPU host helper with `@TypeGpu.` ref and char literal (must be skipped safely).
pub fn host_helper(flag : Bool) -> Char {
  let _ = @TypeGpu.EntryKind::Vertex
  if flag {
    'x'
  } else {
    'y'
  }
}

///|
/// @vertex
pub fn vs_main(
  vi : UInt, // @builtin(vertex_index)
) -> VertOut {
  let x = @Prelude.f32(vi) * sim_cfg.get().scale
  let m = @Prelude.Mat4f::identity()
  let v = m.mul_vec(@Prelude.vec4f(x, 0.0, 0.0, 1.0))
  let uv2 = v.xy().scale(1.0)
  let out = VertOut::{
    pos: v,
    uv: @Prelude.vec2f(uv2.x, 1.0),
  }
  return out
}

///| @gpu
pub fn accumulate(n : Int) -> Double {
  let mut i = 0
  let mut acc = 0.0
  while i < n {
    acc = acc +
      @Prelude.clamp(
        @Prelude.f32(i) * sim_cfg.get().scale,
        0.0,
        10.0,
      )
    i = i + 1
  }
  wg_sum.set(acc)
  acc
}
EOF

(cd "${DEMO}" && moonx "${WORK}/${SDK}/scripts/prebuild.mbtx" --scan "${DEMO}")
if [[ ! -f "${DEMO}/shader.gpu.mbt" ]]; then
  echo "error: prebuild --scan did not emit shader.gpu.mbt" >&2
  exit 1
fi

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

  let mod_wgsl = @TypeGpu.resolve_module([
    shader_vs_main_gpu_fn, shader_accumulate_gpu_fn,
  ])
  if !mod_wgsl.contains("@builtin(position)") ||
    !mod_wgsl.contains("vs_main_out(") ||
    !mod_wgsl.contains("while (") ||
    !mod_wgsl.contains("var<workgroup> wg_sum: f32;") ||
    !mod_wgsl.contains("var<uniform> sim_cfg: SimCfg;") ||
    !mod_wgsl.contains("fn accumulate(") {
    abort("unexpected shader.gpu.mbt resolve_module output:\n" + mod_wgsl)
  }
  let sim_ext : Map[String, @TypeGpu.SimValue] = {
    "sim_cfg": @TypeGpu.SimValue::Struct({
      "scale": @TypeGpu.SimValue::Scalar(0.5),
    }),
  }
  let sim_acc = @TypeGpu.simulate(
    shader_accumulate_gpu_fn,
    [@TypeGpu.SimValue::Int(4)],
    externals=sim_ext,
  )
  if sim_acc != @TypeGpu.SimValue::Scalar(3.0) {
    abort("expected simulate accumulate(4) == 3.0")
  }
  let host_acc = accumulate(4)
  if host_acc != 3.0 {
    abort("expected host accumulate(4) == 3.0")
  }
  let vs_res = vs_main(2U)
  if vs_res.pos.x != 1.0 || wg_sum.get() != 3.0 || host_helper(true) != 'x' {
    abort("unexpected vs_main/wg_sum/host_helper result")
  }
  println("typegpu prelude consumer: ok (" + host_acc.to_string() + ")")

  let hex_rgb = @Color.parse_hex_rgb("#FF8000")
  match hex_rgb {
    Some(_) => ()
    None => abort("expected parse_hex_rgb")
  }
  let eco_wgsl = @TypeGpu.resolve_module([
    @Color.aces_fn(),
    @Sdf.sd_disk_fn(),
    @Noise.perlin_2d_sample_fn(),
    @Geometry.circle_vertex_fn(),
  ])
  if !eco_wgsl.contains("fn aces(") ||
    !eco_wgsl.contains("fn sd_disk(") ||
    !eco_wgsl.contains("fn perlin_2d_sample(") ||
    !eco_wgsl.contains("fn circle_vertex(") {
    abort("expected ecosystem WGSL functions")
  }
  let d_disk = @TypeGpu.simulate(@Sdf.sd_disk_fn(), [
    @TypeGpu.SimValue::VecF([3.0, 4.0]),
    @TypeGpu.SimValue::Scalar(2.0),
  ])
  if d_disk != @TypeGpu.SimValue::Scalar(3.0) {
    abort("expected sd_disk(3,4, 2) == 3.0")
  }
  println("typegpu eco consumer: ok")

  let sg = @Shaders.ShaderNode::new(
    "glass",
    @Effects.glass_def(),
    blend_mode=@shaders_kit.BlendMode::Normal,
    children=[@Effects.aurora_node("bg")],
  )
  let ir = @Shaders.compose_graph([sg])
  if ir.passes.length() < 2 {
    abort("expected multi-pass shaders IR")
  }
  let canvas_pass = ir.passes[ir.passes.length() - 1]
  let shaders_wgsl = @TypeGpu.resolve_module([
    @Shaders.full_screen_triangle_vs_fn(),
    canvas_pass.fragment_fn,
  ])
  if !shaders_wgsl.contains("fn frag_pass_canvas(") {
    abort("expected frag_pass_canvas in shaders consumer WGSL")
  }
  println("typegpu shaders consumer: ok")
}
EOF

echo "==> native consumer check + run"
NATIVE_OUT="$(cd "${DEMO}" && moon check . --target native --deny-warn >/dev/null && moon run . --target native)"
case "${NATIVE_OUT}" in
  *"typegpu sdk consumer: ok ("*"typegpu prelude consumer: ok (3)"*"typegpu eco consumer: ok"*"typegpu shaders consumer: ok"*) ;;
  *)
    echo "error: native output mismatch: ${NATIVE_OUT}" >&2
    exit 1
    ;;
esac
echo "    ${NATIVE_OUT}"

echo "==> js consumer check + run"
JS_OUT="$(cd "${DEMO}" && moon check . --target js --deny-warn >/dev/null && moon run . --target js)"
case "${JS_OUT}" in
  *"typegpu sdk consumer: ok ("*"typegpu prelude consumer: ok (3)"*"typegpu eco consumer: ok"*"typegpu shaders consumer: ok"*) ;;
  *)
    echo "error: js output mismatch: ${JS_OUT}" >&2
    exit 1
    ;;
esac
echo "    ${JS_OUT}"

echo "mbt-typegpu sdk consumer: ok (native + js)"
