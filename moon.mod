// TypeGPU for MoonBit — build-time shader authoring on
// `opraying/webgpu`: typed data schemas (layout + packing), a tinyest
// AST mirroring the TypeScript TypeGPU plugin's serialized form, WGSL
// lowering, and a `.mbtx` prebuild generator that rewrites marked
// MoonBit functions (`/// @gpu`) into registered `GpuFn` values plus
// WGSL snapshots. Snapshot parity targets live in
// `crates/ts_ext_typegpu` of the `tsrs` repo (TypeGPU upstream tests).

name = "opraying/typegpu"

version = "0.1.0"

readme = "README.md"

repository = "https://github.com/opraying/mbt-typegpu"

license = "Apache-2.0"

keywords = [ "webgpu", "wgsl", "shader", "typegpu", "moonbit" ]

preferred_target = "native"

supported_targets = "native+js"

description = "TypeGPU-style build-time shader authoring for MoonBit (tinyest AST + WGSL lowering + schema layout codegen)"

import {
  "opraying/webgpu@0.6.7",
}

options(
  "--moonbit-unstable-prebuild": "scripts/prebuild.mbtx",
)
