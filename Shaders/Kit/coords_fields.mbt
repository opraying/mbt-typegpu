///|
/// Coordinate frames, UV transforms, anti-aliasing helpers, tilings, and
/// procedural noise/wave fields for `opraying/typegpu/Shaders/Kit`.

///|
/// Edge handling policy outside the `[0, 1]^2` UV domain.
#derive(Eq, Debug)
pub(all) enum EdgeMode {
  Stretch
  Transparent
  Mirror
  Wrap
}

///|
/// 2D layer transform configuration in UV space.
#derive(Eq, Debug)
pub(all) struct TransformConfig {
  offset_x : Double
  offset_y : Double
  rotation : Double
  scale : Double
  anchor_x : Double
  anchor_y : Double
  edges : EdgeMode
}

///|
/// Default identity `TransformConfig` (`0, 0, 0, 1, 0.5, 0.5, Transparent`).
pub fn default_transform() -> TransformConfig {
  {
    offset_x: 0.0,
    offset_y: 0.0,
    rotation: 0.0,
    scale: 1.0,
    anchor_x: 0.5,
    anchor_y: 0.5,
    edges: EdgeMode::Transparent,
  }
}

///|
/// Return `true` when `cfg` differs from the identity transform.
pub fn needs_transformation(cfg : TransformConfig) -> Bool {
  cfg.offset_x != 0.0 ||
  cfg.offset_y != 0.0 ||
  cfg.rotation != 0.0 ||
  cfg.scale != 1.0 ||
  cfg.anchor_x != 0.5 ||
  cfg.anchor_y != 0.5
}

///|
/// Convert normalized UV coordinates to pixel coordinates (`viewport_coord(uv : vec2f, viewport_size : vec2f) -> vec2f`).
pub fn viewport_coord_fn() -> @TypeGpu.GpuFn {
  @TypeGpu.GpuFn::new(
    "viewport_coord",
    params=[
      { name: "uv", ty: @TypeGpu.WgslType::Vec2f, },
      { name: "viewport_size", ty: @TypeGpu.WgslType::Vec2f, },
    ],
    ret=Some(@TypeGpu.WgslType::Vec2f),
    body=@TypeGpu.Stmt::Block([
      kc_ret(kc_mul(kc_v("uv"), kc_v("viewport_size"))),
    ]),
  )
}

///|
/// Guarded viewport aspect ratio `x / max(y, 1e-6)` (`aspect_of(viewport : vec2f) -> f32`).
pub fn aspect_of_fn() -> @TypeGpu.GpuFn {
  let vp = kc_v("viewport")
  @TypeGpu.GpuFn::new(
    "aspect_of",
    params=[{ name: "viewport", ty: @TypeGpu.WgslType::Vec2f, }],
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      kc_ret(
        kc_div(
          kc_mem(vp, "x"),
          kc_call("max", [kc_mem(vp, "y"), kc_num("1.0e-6")]),
        ),
      ),
    ]),
  )
}

///|
/// Aspect-aware 2D UV transform (`apply_uv_transform(uv, offset_x, offset_y, rotation, scale, anchor_x, anchor_y, aspect) -> vec2f`).
pub fn apply_uv_transform_fn() -> @TypeGpu.GpuFn {
  let uv = kc_v("uv")
  let deg_to_rad = kc_num("0.017453292519943295")
  @TypeGpu.GpuFn::new(
    "apply_uv_transform",
    params=[
      { name: "uv", ty: @TypeGpu.WgslType::Vec2f, },
      { name: "offset_x", ty: @TypeGpu.WgslType::F32, },
      { name: "offset_y", ty: @TypeGpu.WgslType::F32, },
      { name: "rotation", ty: @TypeGpu.WgslType::F32, },
      { name: "scale", ty: @TypeGpu.WgslType::F32, },
      { name: "anchor_x", ty: @TypeGpu.WgslType::F32, },
      { name: "anchor_y", ty: @TypeGpu.WgslType::F32, },
      { name: "aspect", ty: @TypeGpu.WgslType::F32, },
    ],
    ret=Some(@TypeGpu.WgslType::Vec2f),
    body=@TypeGpu.Stmt::Block([
      kc_let("rotation_rad", kc_mul(kc_v("rotation"), deg_to_rad)),
      kc_let("cos_angle", kc_call("cos", [kc_v("rotation_rad")])),
      kc_let("sin_angle", kc_call("sin", [kc_v("rotation_rad")])),
      kc_let(
        "centered_x",
        kc_div(kc_sub(kc_mem(uv, "x"), kc_v("anchor_x")), kc_v("scale")),
      ),
      kc_let(
        "centered_y",
        kc_div(kc_sub(kc_mem(uv, "y"), kc_v("anchor_y")), kc_v("scale")),
      ),
      kc_let("square_x", kc_mul(kc_v("centered_x"), kc_v("aspect"))),
      kc_let("square_y", kc_v("centered_y")),
      kc_let(
        "rotated_x",
        kc_sub(
          kc_mul(kc_v("square_x"), kc_v("cos_angle")),
          kc_mul(kc_v("square_y"), kc_v("sin_angle")),
        ),
      ),
      kc_let(
        "rotated_y",
        kc_add(
          kc_mul(kc_v("square_x"), kc_v("sin_angle")),
          kc_mul(kc_v("square_y"), kc_v("cos_angle")),
        ),
      ),
      kc_let(
        "final_x",
        kc_add(
          kc_sub(kc_div(kc_v("rotated_x"), kc_v("aspect")), kc_v("offset_x")),
          kc_v("anchor_x"),
        ),
      ),
      kc_let(
        "final_y",
        kc_add(kc_sub(kc_v("rotated_y"), kc_v("offset_y")), kc_v("anchor_y")),
      ),
      kc_ret(kc_vec2f(kc_v("final_x"), kc_v("final_y"))),
    ]),
  )
}

///|
/// Exact inverse of `apply_uv_transform` (`apply_inverse_uv_transform(uv, offset_x, offset_y, rotation, scale, anchor_x, anchor_y, aspect) -> vec2f`).
pub fn apply_inverse_uv_transform_fn() -> @TypeGpu.GpuFn {
  let uv = kc_v("uv")
  let deg_to_rad = kc_num("0.017453292519943295")
  @TypeGpu.GpuFn::new(
    "apply_inverse_uv_transform",
    params=[
      { name: "uv", ty: @TypeGpu.WgslType::Vec2f, },
      { name: "offset_x", ty: @TypeGpu.WgslType::F32, },
      { name: "offset_y", ty: @TypeGpu.WgslType::F32, },
      { name: "rotation", ty: @TypeGpu.WgslType::F32, },
      { name: "scale", ty: @TypeGpu.WgslType::F32, },
      { name: "anchor_x", ty: @TypeGpu.WgslType::F32, },
      { name: "anchor_y", ty: @TypeGpu.WgslType::F32, },
      { name: "aspect", ty: @TypeGpu.WgslType::F32, },
    ],
    ret=Some(@TypeGpu.WgslType::Vec2f),
    body=@TypeGpu.Stmt::Block([
      kc_let(
        "centered_x",
        kc_add(kc_sub(kc_mem(uv, "x"), kc_v("anchor_x")), kc_v("offset_x")),
      ),
      kc_let(
        "centered_y",
        kc_add(kc_sub(kc_mem(uv, "y"), kc_v("anchor_y")), kc_v("offset_y")),
      ),
      kc_let("square_x", kc_mul(kc_v("centered_x"), kc_v("aspect"))),
      kc_let("square_y", kc_v("centered_y")),
      kc_let("rotation_rad", kc_neg(kc_mul(kc_v("rotation"), deg_to_rad))),
      kc_let("cos_angle", kc_call("cos", [kc_v("rotation_rad")])),
      kc_let("sin_angle", kc_call("sin", [kc_v("rotation_rad")])),
      kc_let(
        "rotated_x",
        kc_sub(
          kc_mul(kc_v("square_x"), kc_v("cos_angle")),
          kc_mul(kc_v("square_y"), kc_v("sin_angle")),
        ),
      ),
      kc_let(
        "rotated_y",
        kc_add(
          kc_mul(kc_v("square_x"), kc_v("sin_angle")),
          kc_mul(kc_v("square_y"), kc_v("cos_angle")),
        ),
      ),
      kc_let(
        "scaled_x",
        kc_mul(kc_div(kc_v("rotated_x"), kc_v("aspect")), kc_v("scale")),
      ),
      kc_let("scaled_y", kc_mul(kc_v("rotated_y"), kc_v("scale"))),
      kc_ret(
        kc_vec2f(
          kc_add(kc_v("scaled_x"), kc_v("anchor_x")),
          kc_add(kc_v("scaled_y"), kc_v("anchor_y")),
        ),
      ),
    ]),
  )
}

///|
/// Anti-aliased rotated rounded-rectangle clip mask (`apply_rect_clip_mask(uv, center_x, center_y, half_width, half_height, corner_radius, rotation, aspect, aa_feather) -> f32`).
pub fn apply_rect_clip_mask_fn() -> @TypeGpu.GpuFn {
  let uv = kc_v("uv")
  let deg_to_rad = kc_num("0.017453292519943295")
  @TypeGpu.GpuFn::new(
    "apply_rect_clip_mask",
    params=[
      { name: "uv", ty: @TypeGpu.WgslType::Vec2f, },
      { name: "center_x", ty: @TypeGpu.WgslType::F32, },
      { name: "center_y", ty: @TypeGpu.WgslType::F32, },
      { name: "half_width", ty: @TypeGpu.WgslType::F32, },
      { name: "half_height", ty: @TypeGpu.WgslType::F32, },
      { name: "corner_radius", ty: @TypeGpu.WgslType::F32, },
      { name: "rotation", ty: @TypeGpu.WgslType::F32, },
      { name: "aspect", ty: @TypeGpu.WgslType::F32, },
      { name: "aa_feather", ty: @TypeGpu.WgslType::F32, },
    ],
    ret=Some(@TypeGpu.WgslType::F32),
    deps=[@Sdf.sd_rounded_box2d_fn()],
    body=@TypeGpu.Stmt::Block([
      kc_let("centered_x", kc_sub(kc_mem(uv, "x"), kc_v("center_x"))),
      kc_let("centered_y", kc_sub(kc_mem(uv, "y"), kc_v("center_y"))),
      kc_let("rot_rad", kc_neg(kc_mul(kc_v("rotation"), deg_to_rad))),
      kc_let("cos_a", kc_call("cos", [kc_v("rot_rad")])),
      kc_let("sin_a", kc_call("sin", [kc_v("rot_rad")])),
      kc_let("sq_x", kc_mul(kc_v("centered_x"), kc_v("aspect"))),
      kc_let("sq_y", kc_v("centered_y")),
      kc_let(
        "rotated_x",
        kc_sub(
          kc_mul(kc_v("sq_x"), kc_v("cos_a")),
          kc_mul(kc_v("sq_y"), kc_v("sin_a")),
        ),
      ),
      kc_let(
        "rotated_y",
        kc_add(
          kc_mul(kc_v("sq_x"), kc_v("sin_a")),
          kc_mul(kc_v("sq_y"), kc_v("cos_a")),
        ),
      ),
      kc_let(
        "sdf",
        kc_call("sd_rounded_box2d", [
          kc_vec2f(kc_v("rotated_x"), kc_v("rotated_y")),
          kc_vec2f(
            kc_mul(kc_v("half_width"), kc_v("aspect")),
            kc_v("half_height"),
          ),
          kc_v("corner_radius"),
        ]),
      ),
      kc_let("feather", kc_call("max", [kc_v("aa_feather"), kc_num("1.0e-7")])),
      kc_let(
        "ramp",
        kc_sub(
          kc_num("1.0"),
          kc_call("smoothstep", [
            kc_neg(kc_v("feather")),
            kc_v("feather"),
            kc_v("sdf"),
          ]),
        ),
      ),
      kc_let(
        "binary",
        kc_call("select", [
          kc_num("0.0"),
          kc_num("1.0"),
          kc_le(kc_v("sdf"), kc_num("0.0")),
        ]),
      ),
      kc_ret(
        kc_call("select", [
          kc_v("ramp"),
          kc_v("binary"),
          kc_le(kc_v("aa_feather"), kc_num("0.0")),
        ]),
      ),
    ]),
  )
}

///|
/// Anti-aliased step function over `[edge - width, edge + width]` (`aa_step(edge : f32, x : f32, width : f32) -> f32`).
pub fn aa_step_fn() -> @TypeGpu.GpuFn {
  @TypeGpu.GpuFn::new(
    "aa_step",
    params=[
      { name: "edge", ty: @TypeGpu.WgslType::F32, },
      { name: "x", ty: @TypeGpu.WgslType::F32, },
      { name: "width", ty: @TypeGpu.WgslType::F32, },
    ],
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      kc_let("w", kc_call("max", [kc_v("width"), kc_num("1.0e-5")])),
      kc_ret(
        kc_call("smoothstep", [
          kc_sub(kc_v("edge"), kc_v("w")),
          kc_add(kc_v("edge"), kc_v("w")),
          kc_v("x"),
        ]),
      ),
    ]),
  )
}

///|
/// Anti-aliased inside coverage mask for a signed distance field (`aa_mask(sdf : f32, feather : f32) -> f32`).
pub fn aa_mask_fn() -> @TypeGpu.GpuFn {
  @TypeGpu.GpuFn::new(
    "aa_mask",
    params=[
      { name: "sdf", ty: @TypeGpu.WgslType::F32, },
      { name: "feather", ty: @TypeGpu.WgslType::F32, },
    ],
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      kc_let("w", kc_call("max", [kc_v("feather"), kc_num("1.0e-5")])),
      kc_ret(
        kc_sub(
          kc_num("1.0"),
          kc_call("smoothstep", [kc_neg(kc_v("w")), kc_v("w"), kc_v("sdf")]),
        ),
      ),
    ]),
  )
}

///|
/// Square lattice tiling returning `vec4f(local.x, local.y, cell.x, cell.y)` (`tile_grid(p : vec2f) -> vec4f`).
pub fn tile_grid_fn() -> @TypeGpu.GpuFn {
  let p = kc_v("p")
  let local_ = kc_v("local_uv")
  let cell = kc_v("cell")
  @TypeGpu.GpuFn::new(
    "tile_grid",
    params=[{ name: "p", ty: @TypeGpu.WgslType::Vec2f, }],
    ret=Some(@TypeGpu.WgslType::Vec4f),
    body=@TypeGpu.Stmt::Block([
      kc_let("local_uv", kc_call("fract", [p])),
      kc_let("cell", kc_call("floor", [p])),
      kc_ret(
        kc_call("vec4f", [
          kc_mem(local_, "x"),
          kc_mem(local_, "y"),
          kc_mem(cell, "x"),
          kc_mem(cell, "y"),
        ]),
      ),
    ]),
  )
}

///|
/// Hexagonal lattice lookup returning `vec4f(gv.x, gv.y, id.x, id.y)` (`tile_hex(p : vec2f) -> vec4f`).
pub fn tile_hex_fn() -> @TypeGpu.GpuFn {
  let p = kc_v("p")
  let s = kc_v("s")
  let sh = kc_v("sh")
  let a = kc_v("a")
  let b = kc_v("b")
  let gv = kc_v("gv")
  let floored_mod2 = fn(q : @TypeGpu.Expr, m : @TypeGpu.Expr) -> @TypeGpu.Expr {
    kc_vec2f(
      kc_sub(
        kc_mem(q, "x"),
        kc_mul(
          kc_mem(m, "x"),
          kc_call("floor", [kc_div(kc_mem(q, "x"), kc_mem(m, "x"))]),
        ),
      ),
      kc_sub(
        kc_mem(q, "y"),
        kc_mul(
          kc_mem(m, "y"),
          kc_call("floor", [kc_div(kc_mem(q, "y"), kc_mem(m, "y"))]),
        ),
      ),
    )
  }
  @TypeGpu.GpuFn::new(
    "tile_hex",
    params=[{ name: "p", ty: @TypeGpu.WgslType::Vec2f, }],
    ret=Some(@TypeGpu.WgslType::Vec4f),
    body=@TypeGpu.Stmt::Block([
      kc_let("s", kc_vec2f(kc_num("1.7320508075688772"), kc_num("1.0"))),
      kc_let("sh", kc_mul(s, kc_num("0.5"))),
      kc_let("a", kc_sub(floored_mod2(p, s), sh)),
      kc_let("b", kc_sub(floored_mod2(kc_sub(p, sh), s), sh)),
      kc_let(
        "gv",
        kc_call("select", [
          b,
          a,
          kc_lt(kc_call("dot", [a, a]), kc_call("dot", [b, b])),
        ]),
      ),
      kc_let("id", kc_sub(p, gv)),
      kc_ret(
        kc_call("vec4f", [
          kc_mem(gv, "x"),
          kc_mem(gv, "y"),
          kc_mem(kc_v("id"), "x"),
          kc_mem(kc_v("id"), "y"),
        ]),
      ),
    ]),
  )
}

///|
/// Running-bond brick tiling with odd-row 0.5 stagger returning `vec4f(local_x, local_y, cell_x, row)` (`tile_brick(p : vec2f) -> vec4f`).
pub fn tile_brick_fn() -> @TypeGpu.GpuFn {
  let p = kc_v("p")
  let row = kc_v("row")
  @TypeGpu.GpuFn::new(
    "tile_brick",
    params=[{ name: "p", ty: @TypeGpu.WgslType::Vec2f, }],
    ret=Some(@TypeGpu.WgslType::Vec4f),
    body=@TypeGpu.Stmt::Block([
      kc_let("row", kc_call("floor", [kc_mem(p, "y")])),
      kc_let(
        "row_mod2",
        kc_sub(
          row,
          kc_mul(kc_num("2.0"), kc_call("floor", [kc_div(row, kc_num("2.0"))])),
        ),
      ),
      kc_let(
        "shifted_x",
        kc_add(kc_mem(p, "x"), kc_mul(kc_v("row_mod2"), kc_num("0.5"))),
      ),
      kc_let("cell_x", kc_call("floor", [kc_v("shifted_x")])),
      kc_let("local_x", kc_call("fract", [kc_v("shifted_x")])),
      kc_let("local_y", kc_call("fract", [kc_mem(p, "y")])),
      kc_ret(
        kc_call("vec4f", [kc_v("local_x"), kc_v("local_y"), kc_v("cell_x"), row]),
      ),
    ]),
  )
}

///|
/// 2D fractional Brownian motion built on `@Noise.perlin_2d_sample_fn()` (`fbm_2d(p, octaves, lacunarity, gain) -> f32`).
pub fn fbm_2d_fn() -> @TypeGpu.GpuFn {
  let i = kc_v("i")
  @TypeGpu.GpuFn::new(
    "fbm_2d",
    params=[
      { name: "p", ty: @TypeGpu.WgslType::Vec2f, },
      { name: "octaves", ty: @TypeGpu.WgslType::I32, },
      { name: "lacunarity", ty: @TypeGpu.WgslType::F32, },
      { name: "gain", ty: @TypeGpu.WgslType::F32, },
    ],
    ret=Some(@TypeGpu.WgslType::F32),
    deps=[@Noise.perlin_2d_sample_fn()],
    body=@TypeGpu.Stmt::Block([
      kc_let("n", kc_call("clamp", [kc_v("octaves"), kc_num("1"), kc_num("8")])),
      kc_mut("freq", kc_num("1.0")),
      kc_mut("amp", kc_num("1.0")),
      kc_mut("sum", kc_num("0.0")),
      kc_mut("norm", kc_num("0.0")),
      @TypeGpu.Stmt::For(
        kc_mut("i", kc_num("0")),
        kc_lt(i, kc_v("n")),
        kc_set(i, "+=", kc_num("1")),
        @TypeGpu.Stmt::Block([
          kc_set(
            kc_v("sum"),
            "+=",
            kc_mul(
              kc_call("perlin_2d_sample", [kc_mul(kc_v("p"), kc_v("freq"))]),
              kc_v("amp"),
            ),
          ),
          kc_set(kc_v("norm"), "+=", kc_v("amp")),
          kc_set(kc_v("freq"), "*=", kc_v("lacunarity")),
          kc_set(kc_v("amp"), "*=", kc_v("gain")),
        ]),
      ),
      kc_ret(
        kc_div(kc_v("sum"), kc_call("max", [kc_v("norm"), kc_num("1.0e-6")])),
      ),
    ]),
  )
}

///|
/// 3D fractional Brownian motion built on `@Noise.perlin_3d_sample_fn()` (`fbm_3d(p, octaves, lacunarity, gain) -> f32`).
pub fn fbm_3d_fn() -> @TypeGpu.GpuFn {
  let i = kc_v("i")
  @TypeGpu.GpuFn::new(
    "fbm_3d",
    params=[
      { name: "p", ty: @TypeGpu.WgslType::Vec3f, },
      { name: "octaves", ty: @TypeGpu.WgslType::I32, },
      { name: "lacunarity", ty: @TypeGpu.WgslType::F32, },
      { name: "gain", ty: @TypeGpu.WgslType::F32, },
    ],
    ret=Some(@TypeGpu.WgslType::F32),
    deps=[@Noise.perlin_3d_sample_fn()],
    body=@TypeGpu.Stmt::Block([
      kc_let("n", kc_call("clamp", [kc_v("octaves"), kc_num("1"), kc_num("8")])),
      kc_mut("freq", kc_num("1.0")),
      kc_mut("amp", kc_num("1.0")),
      kc_mut("sum", kc_num("0.0")),
      kc_mut("norm", kc_num("0.0")),
      @TypeGpu.Stmt::For(
        kc_mut("i", kc_num("0")),
        kc_lt(i, kc_v("n")),
        kc_set(i, "+=", kc_num("1")),
        @TypeGpu.Stmt::Block([
          kc_set(
            kc_v("sum"),
            "+=",
            kc_mul(
              kc_call("perlin_3d_sample", [kc_mul(kc_v("p"), kc_v("freq"))]),
              kc_v("amp"),
            ),
          ),
          kc_set(kc_v("norm"), "+=", kc_v("amp")),
          kc_set(kc_v("freq"), "*=", kc_v("lacunarity")),
          kc_set(kc_v("amp"), "*=", kc_v("gain")),
        ]),
      ),
      kc_ret(
        kc_div(kc_v("sum"), kc_call("max", [kc_v("norm"), kc_num("1.0e-6")])),
      ),
    ]),
  )
}

///|
/// Divergence-free 2D curl noise field `(dpsi/dy, -dpsi/dx)` (`curl_noise_2d(p : vec2f, eps : f32) -> vec2f`).
pub fn curl_noise_2d_fn() -> @TypeGpu.GpuFn {
  let p = kc_v("p")
  let h = kc_v("h")
  let two_h = kc_mul(kc_num("2.0"), h)
  @TypeGpu.GpuFn::new(
    "curl_noise_2d",
    params=[
      { name: "p", ty: @TypeGpu.WgslType::Vec2f, },
      { name: "eps", ty: @TypeGpu.WgslType::F32, },
    ],
    ret=Some(@TypeGpu.WgslType::Vec2f),
    deps=[@Noise.perlin_2d_sample_fn()],
    body=@TypeGpu.Stmt::Block([
      kc_let("h", kc_call("max", [kc_v("eps"), kc_num("1.0e-4")])),
      kc_let(
        "n_py",
        kc_call("perlin_2d_sample", [kc_add(p, kc_vec2f(kc_num("0.0"), h))]),
      ),
      kc_let(
        "n_ny",
        kc_call("perlin_2d_sample", [kc_sub(p, kc_vec2f(kc_num("0.0"), h))]),
      ),
      kc_let(
        "n_px",
        kc_call("perlin_2d_sample", [kc_add(p, kc_vec2f(h, kc_num("0.0")))]),
      ),
      kc_let(
        "n_nx",
        kc_call("perlin_2d_sample", [kc_sub(p, kc_vec2f(h, kc_num("0.0")))]),
      ),
      kc_let("dndy", kc_div(kc_sub(kc_v("n_py"), kc_v("n_ny")), two_h)),
      kc_let("dndx", kc_div(kc_sub(kc_v("n_px"), kc_v("n_nx")), two_h)),
      kc_ret(kc_vec2f(kc_v("dndy"), kc_neg(kc_v("dndx")))),
    ]),
  )
}

///|
fn kit_voronoi_hash2_fn() -> @TypeGpu.GpuFn {
  let bxor = fn(a : @TypeGpu.Expr, b : @TypeGpu.Expr) -> @TypeGpu.Expr {
    @TypeGpu.Expr::Bin(@TypeGpu.BinOp::BitXor, a, b)
  }
  let cell = kc_v("cell")
  @TypeGpu.GpuFn::new(
    "kit_voronoi_hash2",
    params=[{ name: "cell", ty: @TypeGpu.WgslType::Vec2i, }],
    ret=Some(@TypeGpu.WgslType::Vec2f),
    deps=[@Noise.hash_fn(), @Noise.rotl_fn(), @Noise.u32_to_01_fn()],
    body=@TypeGpu.Stmt::Block([
      kc_let("ux", kc_call("bitcast_u32", [kc_mem(cell, "x")])),
      kc_let("uy", kc_call("bitcast_u32", [kc_mem(cell, "y")])),
      kc_let(
        "hx",
        kc_call("hash", [
          bxor(
            bxor(kc_v("ux"), kc_num("0x4AB57DFBu")),
            kc_call("rotl", [
              kc_mul(kc_v("uy"), kc_num("0x9E3779B9u")),
              kc_num("13u"),
            ]),
          ),
        ]),
      ),
      kc_let("hy", kc_call("hash", [bxor(kc_v("hx"), kc_num("0xACDEDA47u"))])),
      kc_ret(
        kc_vec2f(
          kc_call("u32_to_01", [kc_v("hx")]),
          kc_call("u32_to_01", [kc_v("hy")]),
        ),
      ),
    ]),
  )
}

///|
/// 3x3 cellular Voronoi fold returning `vec2f(F1, F2)` (`voronoi_2d(p : vec2f, jitter : f32) -> vec2f`).
pub fn voronoi_2d_fn() -> @TypeGpu.GpuFn {
  let p = kc_v("p")
  let ny = kc_v("ny")
  let nx = kc_v("nx")
  let d1 = kc_v("d1")
  let d2 = kc_v("d2")
  let dd = kc_v("dd")
  @TypeGpu.GpuFn::new(
    "voronoi_2d",
    params=[
      { name: "p", ty: @TypeGpu.WgslType::Vec2f, },
      { name: "jitter", ty: @TypeGpu.WgslType::F32, },
    ],
    ret=Some(@TypeGpu.WgslType::Vec2f),
    deps=[kit_voronoi_hash2_fn()],
    body=@TypeGpu.Stmt::Block([
      kc_let("cell", kc_call("vec2i", [kc_call("floor", [p])])),
      kc_let("local_uv", kc_call("fract", [p])),
      kc_mut("d1", kc_num("10.0")),
      kc_mut("d2", kc_num("10.0")),
      @TypeGpu.Stmt::For(
        kc_mut("ny", kc_num("-1")),
        kc_le(ny, kc_num("1")),
        kc_set(ny, "+=", kc_num("1")),
        @TypeGpu.Stmt::Block([
          @TypeGpu.Stmt::For(
            kc_mut("nx", kc_num("-1")),
            kc_le(nx, kc_num("1")),
            kc_set(nx, "+=", kc_num("1")),
            @TypeGpu.Stmt::Block([
              kc_let("offset_i", kc_call("vec2i", [nx, ny])),
              kc_let(
                "offset_f",
                kc_vec2f(kc_call("f32", [nx]), kc_call("f32", [ny])),
              ),
              kc_let(
                "h",
                kc_call("kit_voronoi_hash2", [
                  kc_add(kc_v("cell"), kc_v("offset_i")),
                ]),
              ),
              kc_let(
                "feature",
                kc_call("mix", [
                  kc_vec2f(kc_num("0.5"), kc_num("0.5")),
                  kc_v("h"),
                  kc_v("jitter"),
                ]),
              ),
              kc_let(
                "dd",
                kc_call("length", [
                  kc_sub(
                    kc_v("local_uv"),
                    kc_add(kc_v("offset_f"), kc_v("feature")),
                  ),
                ]),
              ),
              kc_set(d2, "=", kc_call("min", [d2, kc_call("max", [dd, d1])])),
              kc_set(d1, "=", kc_call("min", [d1, dd])),
            ]),
          ),
        ]),
      ),
      kc_ret(kc_vec2f(d1, d2)),
    ]),
  )
}

///|
/// Multi-octave directional sine wave stack normalized to `[-1, 1]` (`wave_stack(p, time, octaves, lacunarity, gain) -> f32`).
pub fn wave_stack_fn() -> @TypeGpu.GpuFn {
  let i = kc_v("i")
  let golden = kc_num("2.39996322972865332")
  @TypeGpu.GpuFn::new(
    "wave_stack",
    params=[
      { name: "p", ty: @TypeGpu.WgslType::Vec2f, },
      { name: "time", ty: @TypeGpu.WgslType::F32, },
      { name: "octaves", ty: @TypeGpu.WgslType::I32, },
      { name: "lacunarity", ty: @TypeGpu.WgslType::F32, },
      { name: "gain", ty: @TypeGpu.WgslType::F32, },
    ],
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      kc_let("n", kc_call("clamp", [kc_v("octaves"), kc_num("1"), kc_num("8")])),
      kc_mut("freq", kc_num("1.0")),
      kc_mut("amp", kc_num("1.0")),
      kc_mut("sum", kc_num("0.0")),
      kc_mut("norm", kc_num("0.0")),
      @TypeGpu.Stmt::For(
        kc_mut("i", kc_num("0")),
        kc_lt(i, kc_v("n")),
        kc_set(i, "+=", kc_num("1")),
        @TypeGpu.Stmt::Block([
          kc_let("fi", kc_call("f32", [i])),
          kc_let("angle", kc_mul(kc_v("fi"), golden)),
          kc_let(
            "dir",
            kc_vec2f(
              kc_call("cos", [kc_v("angle")]),
              kc_call("sin", [kc_v("angle")]),
            ),
          ),
          kc_let(
            "phase",
            kc_mul(
              kc_v("time"),
              kc_add(kc_num("1.0"), kc_mul(kc_v("fi"), kc_num("0.37"))),
            ),
          ),
          kc_let(
            "w",
            kc_call("sin", [
              kc_add(
                kc_mul(kc_call("dot", [kc_v("p"), kc_v("dir")]), kc_v("freq")),
                kc_v("phase"),
              ),
            ]),
          ),
          kc_set(kc_v("sum"), "+=", kc_mul(kc_v("w"), kc_v("amp"))),
          kc_set(kc_v("norm"), "+=", kc_v("amp")),
          kc_set(kc_v("freq"), "*=", kc_v("lacunarity")),
          kc_set(kc_v("amp"), "*=", kc_v("gain")),
        ]),
      ),
      kc_ret(
        kc_div(kc_v("sum"), kc_call("max", [kc_v("norm"), kc_num("1.0e-6")])),
      ),
    ]),
  )
}
