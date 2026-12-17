///|
/// Alpha and luminance mask primitives for `opraying/typegpu/Shaders/Kit`.

///|
/// Supported mask modes scaling target alpha by mask alpha or luminance.
#derive(Eq, Debug)
pub(all) enum MaskType {
  Alpha
  AlphaInverted
  Luminance
  LuminanceInverted
}

///|
/// Alpha mask (`mask_alpha(target : vec4f, mask : vec4f) -> vec4f`).
pub fn mask_alpha_fn() -> @TypeGpu.GpuFn {
  let target = kc_v("target")
  let mask = kc_v("mask")
  @TypeGpu.GpuFn::new(
    "mask_alpha",
    params=[
      { name: "target", ty: @TypeGpu.WgslType::Vec4f, },
      { name: "mask", ty: @TypeGpu.WgslType::Vec4f, },
    ],
    ret=Some(@TypeGpu.WgslType::Vec4f),
    body=@TypeGpu.Stmt::Block([
      kc_ret(
        kc_vec4f_rgb_a(
          kc_mem(target, "xyz"),
          kc_mul(kc_mem(target, "w"), kc_mem(mask, "w")),
        ),
      ),
    ]),
  )
}

///|
/// Inverted alpha mask (`mask_alpha_inverted(target : vec4f, mask : vec4f) -> vec4f`).
pub fn mask_alpha_inverted_fn() -> @TypeGpu.GpuFn {
  let target = kc_v("target")
  let mask = kc_v("mask")
  @TypeGpu.GpuFn::new(
    "mask_alpha_inverted",
    params=[
      { name: "target", ty: @TypeGpu.WgslType::Vec4f, },
      { name: "mask", ty: @TypeGpu.WgslType::Vec4f, },
    ],
    ret=Some(@TypeGpu.WgslType::Vec4f),
    body=@TypeGpu.Stmt::Block([
      kc_ret(
        kc_vec4f_rgb_a(
          kc_mem(target, "xyz"),
          kc_mul(kc_mem(target, "w"), kc_sub(kc_num("1.0"), kc_mem(mask, "w"))),
        ),
      ),
    ]),
  )
}

///|
/// ITU-R BT.709 luminance mask (`mask_luminance(target : vec4f, mask : vec4f) -> vec4f`).
pub fn mask_luminance_fn() -> @TypeGpu.GpuFn {
  let target = kc_v("target")
  let mask = kc_v("mask")
  let weights = kc_vec3f(kc_num("0.2126"), kc_num("0.7152"), kc_num("0.0722"))
  @TypeGpu.GpuFn::new(
    "mask_luminance",
    params=[
      { name: "target", ty: @TypeGpu.WgslType::Vec4f, },
      { name: "mask", ty: @TypeGpu.WgslType::Vec4f, },
    ],
    ret=Some(@TypeGpu.WgslType::Vec4f),
    body=@TypeGpu.Stmt::Block([
      kc_let("lum", kc_call("dot", [kc_mem(mask, "xyz"), weights])),
      kc_ret(
        kc_vec4f_rgb_a(
          kc_mem(target, "xyz"),
          kc_mul(kc_mem(target, "w"), kc_v("lum")),
        ),
      ),
    ]),
  )
}

///|
/// Inverted ITU-R BT.709 luminance mask (`mask_luminance_inverted(target : vec4f, mask : vec4f) -> vec4f`).
pub fn mask_luminance_inverted_fn() -> @TypeGpu.GpuFn {
  let target = kc_v("target")
  let mask = kc_v("mask")
  let weights = kc_vec3f(kc_num("0.2126"), kc_num("0.7152"), kc_num("0.0722"))
  @TypeGpu.GpuFn::new(
    "mask_luminance_inverted",
    params=[
      { name: "target", ty: @TypeGpu.WgslType::Vec4f, },
      { name: "mask", ty: @TypeGpu.WgslType::Vec4f, },
    ],
    ret=Some(@TypeGpu.WgslType::Vec4f),
    body=@TypeGpu.Stmt::Block([
      kc_let("lum", kc_call("dot", [kc_mem(mask, "xyz"), weights])),
      kc_ret(
        kc_vec4f_rgb_a(
          kc_mem(target, "xyz"),
          kc_mul(kc_mem(target, "w"), kc_sub(kc_num("1.0"), kc_v("lum"))),
        ),
      ),
    ]),
  )
}

///|
/// Return the `GpuFn` implementing the given `MaskType`.
pub fn mask_fn_for(mask_type : MaskType) -> @TypeGpu.GpuFn {
  match mask_type {
    Alpha => mask_alpha_fn()
    AlphaInverted => mask_alpha_inverted_fn()
    Luminance => mask_luminance_fn()
    LuminanceInverted => mask_luminance_inverted_fn()
  }
}
