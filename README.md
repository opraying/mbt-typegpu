# TypeGPU for MoonBit (`opraying/typegpu`)

`opraying/typegpu` (`native + js`) is a TypeGPU-style shader authoring library for MoonBit built on `opraying/webgpu`.

TypeScript's TypeGPU relies on a build plugin that serializes marked shader functions into a compact AST ("tinyest") and lowers them to WGSL alongside typed schemas for buffers and bind groups. MoonBit expresses most shader arithmetic natively, while `@opraying/typegpu` provides:

- **Tinyest AST & WGSL lowering (`TypeGpu`)**: Vertex, fragment, and compute entry generation (`lower_module`, `GpuFn::to_wgsl`), storage/uniform/texture bindings, `@location` / `@builtin` / `@interpolate` attributes, struct-valued entry returns (`ret_fields`), and tail expression lowering.
- **Typed Data Schemas & Packing (`Layout` / `Value`)**: WGSL-compliant alignment, size, stride, field offset computation, JSON schema serialization (`serialize_schema` / `deserialize_schema`), `f16` / vector / matrix / runtime-array binary `pack` / `unpack` / `patch_bytes`, and vertex buffer layout derivation (`vertex_layout_for`).
- **Declarative Runtime & Pipelines (`Root`, `PipelineDesc`)**: Device-backed uniform/storage buffers, `NamedLayout` bind groups, automatic compute bind-group layout derivation, `Slot` / `Lazy` cells, and hierarchical `Root` / `fork()` / `dispose()` resource management.
- **CPU Shader Simulator (`simulate` / `simulate_module`)**: Cross-target (`native + js`) CPU execution of `GpuFn` shaders supporting vectors, matrices, swizzles, bitcasts, IEEE-754 packing, and WGSL builtins for fast unit tests and offline verification.
- **Build-Time Codegen Hook (`prebuild.mbtx`)**: Scans `/// @gpu`, `/// @vertex`, `/// @fragment`, and `/// @compute(x, y, z)` functions (plus arrow `let`s and `StorageArray[T]` declarations) to emit `@TypeGpu.GpuFn` registrations (`*.gpu.mbt`).

## Packages

| Package | Targets | Role |
| --- | --- | --- |
| `opraying/typegpu/TypeGpu` | `native+js` | Core tinyest AST, WGSL lowering, schemas/packing, 189+ WGSL builtin signatures, runtime declarations/pipelines, `Root`, and CPU `simulate` |

## Usage Example

### Procedural `@TypeGpu.GpuFn` Construction, WGSL Lowering & CPU Simulation

```moonbit
fn shader_example() -> (String, @TypeGpu.SimValue) {
  let f = @TypeGpu.GpuFn::new(
    "rotate_x",
    params=[
      { name: "x", ty: @TypeGpu.WgslType::F32, },
      { name: "y", ty: @TypeGpu.WgslType::F32, },
      { name: "angle", ty: @TypeGpu.WgslType::F32, },
    ],
    ret=Some(@TypeGpu.WgslType::Vec2f),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Let("c", false, @TypeGpu.Expr::Call("cos", [@TypeGpu.Expr::Var("angle")])),
      @TypeGpu.Stmt::Let("s", false, @TypeGpu.Expr::Call("sin", [@TypeGpu.Expr::Var("angle")])),
      @TypeGpu.Stmt::Return(
        Some(
          @TypeGpu.Expr::Call("vec2f", [
            @TypeGpu.Expr::Bin(
              @TypeGpu.BinOp::Sub,
              @TypeGpu.Expr::Bin(@TypeGpu.BinOp::Mul, @TypeGpu.Expr::Var("x"), @TypeGpu.Expr::Var("c")),
              @TypeGpu.Expr::Bin(@TypeGpu.BinOp::Mul, @TypeGpu.Expr::Var("y"), @TypeGpu.Expr::Var("s")),
            ),
            @TypeGpu.Expr::Bin(
              @TypeGpu.BinOp::Add,
              @TypeGpu.Expr::Bin(@TypeGpu.BinOp::Mul, @TypeGpu.Expr::Var("x"), @TypeGpu.Expr::Var("s")),
              @TypeGpu.Expr::Bin(@TypeGpu.BinOp::Mul, @TypeGpu.Expr::Var("y"), @TypeGpu.Expr::Var("c")),
            ),
          ]),
        ),
      ),
    ]),
  )
  let wgsl = @TypeGpu.lower_module([f])
  let sim = @TypeGpu.simulate(f, [
    @TypeGpu.SimValue::Scalar(1.0),
    @TypeGpu.SimValue::Scalar(0.0),
    @TypeGpu.SimValue::Scalar(0.0),
  ])
  (wgsl, sim)
}
```

### Marked Shader Prebuild Authoring

```moonbit
/// @gpu
pub fn rotate(v : Vec2f, angle : Float) -> Vec2f {
  let c = cos(angle)
  let s = sin(angle)
  return vec2f(v.x * c - v.y * s, v.x * s + v.y * c)
}
```

Standalone generation via the module prebuild tool produces `<stem>.gpu.mbt` containing `<stem>_rotate_gpu_fn : @TypeGpu.GpuFn`:

- Compute entries support `/// @compute(wg_x, wg_y, wg_z)` where parameters named `gid` / `wgid` / `lid` map to `@builtin(global_invocation_id|workgroup_id|local_invocation_id)` and remaining scalar parameters pack into `<fn>_u_params`.
- Storage buffers declared as `pub let cells : StorageArray[UInt] = []` become `var<storage, read|read_write>` globals inferred from body writes and atomic RMW calls.
- Generator dialect rules: keep `/// @gpu` shader bodies free of `@pkg.`-qualified calls, `#|` multiline strings, multi-line call arguments, and named struct/record literals (use `{ field: val }` object literals for `ret_fields` returns).
