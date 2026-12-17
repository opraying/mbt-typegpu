# `opraying/typegpu` — Consumer Guide

## Architecture

`opraying/typegpu` provides TypeGPU-style build-time shader authoring on top of `opraying/webgpu` (`WebGPU`), targeting both `native` and `js` with zero raw FFI in core shader authoring code. Marked MoonBit shader functions (`/// @gpu`, `/// @vertex`, `/// @fragment`, `/// @compute(x, y, z)`) are serialized by the module prebuild hook (`scripts/prebuild.mbtx`) into `@TypeGpu.GpuFn` values with tinyest ASTs, lowered on demand to WGSL via `lower_module`, paired with WGSL-compliant binary `Layout` schemas (`pack`/`unpack`/`patch_bytes`), bound via `Root` / `NamedLayout` / `create_render_pipeline2` / `create_compute_pipeline2`, and unit-tested on CPU with `@TypeGpu.simulate`.

## Packages

- `opraying/typegpu/TypeGpu` (`native+js`): Core `GpuFn` AST & tinyest serializer, `lower_module` / `GpuFn::to_wgsl` WGSL compiler, `Layout` / `Value` binary layout & packing (`pack`, `unpack`, `patch_bytes`, `serialize_schema`, `deserialize_schema`), WGSL builtins signature registry, `Root` / `Slot` / `Lazy` & `DeclaredBinding` / `PipelineDesc` helpers, and CPU `simulate` / `simulate_module` interpreter.

## Common Usage Patterns

```moonbit
fn lower_and_run_sim() -> String {
  let add_one = @TypeGpu.GpuFn::new(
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
  let wgsl = @TypeGpu.lower_module([add_one])
  let _ = @TypeGpu.simulate(add_one, [@TypeGpu.SimValue::Scalar(41.0)])
  wgsl
}
```

- **Resource lifetime tracking**: Create GPU buffers/textures/samplers/pipelines through `@TypeGpu.Root::new(device)` (and scoped child `root.fork()`) and call `defer root.dispose()` to destroy/release owned GPU objects in reverse order.
- **Shader compilation & validation**: Compose vertex + fragment `@TypeGpu.GpuFn` values via `@TypeGpu.lower_module([vs, fs])`, validate interfaces with `check_vertex_attribs` / `check_varyings`, and build `@TypeGpu.PipelineDesc::new(vs, fragment=fs, ...)` with `create_render_pipeline2` or `create_compute_pipeline2`.

## Consumer Invariants & Pitfalls

- **Prebuild dialect constraints**: Functions rewritten by the `/// @gpu` generator must stay within the supported MoonBit subset (no `@pkg.`-qualified calls inside marked bodies, no `#|` multiline strings, no multi-line call argument lists, no named record literals inside shader bodies; put host helper wrappers in sibling files without `/// @gpu`).
- **Address-space layout rules**: Uniform buffers require 16-byte alignment padding (`buffer_size(layout, space=Uniform)`); storage runtime arrays (`RuntimeArrayOf`) must only appear as the last field of a top-level struct or standalone storage binding.
- **Clean teardown**: Disposing a `Root` invalidates all operations on that `Root`; do not mix manual `.destroy()` with `Root`-managed handles.
