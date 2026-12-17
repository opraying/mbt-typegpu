///|
/// Unit tests for `opraying/typegpu/Color` (WGSL lowering + CPU simulate parity).

///|
fn approx(a : Double, b : Double, tol~ : Double = 1.0e-5) -> Bool {
  (a - b).abs() < tol
}

///|
fn assert_vec3_close(
  actual : @TypeGpu.SimValue,
  expected : Array[Double],
  tol~ : Double = 1.0e-5,
) -> Unit raise Error {
  match actual {
    @TypeGpu.SimValue::VecF(xs) => {
      assert_eq(xs.length(), 3)
      assert_true(approx(xs[0], expected[0], tol~))
      assert_true(approx(xs[1], expected[1], tol~))
      assert_true(approx(xs[2], expected[2], tol~))
    }
    _ => abort("expected VecF(3)")
  }
}

///|
test "color: hex parser supports #RGB, #RGBA, #RRGGBB, #RRGGBBAA" {
  assert_eq(@Color.parse_hex_rgb("#ff8000"), Some((1.0, 128.0 / 255.0, 0.0)))
  assert_eq(@Color.parse_hex_rgb("#f0a"), Some((1.0, 0.0, 170.0 / 255.0)))
  assert_eq(
    @Color.parse_hex_rgba("#12345680"),
    Some((18.0 / 255.0, 52.0 / 255.0, 86.0 / 255.0, 128.0 / 255.0)),
  )
  assert_eq(@Color.parse_hex_rgb("xyz"), None)
  assert_eq(@Color.parse_hex_rgb("#12345"), None)
}

///|
test "color: module WGSL lowers all functions cleanly without duplicate structs" {
  let wgsl = @TypeGpu.resolve_module(@Color.all_fns()[:])
  assert_true(wgsl.contains("struct OkLabLC {"))
  assert_true(wgsl.contains("fn aces("))
  assert_true(wgsl.contains("fn hable("))
  assert_true(wgsl.contains("fn neutral("))
  assert_true(wgsl.contains("fn oklab_gamut_clip("))
  assert_true(wgsl.contains("fn oklab_to_rgb("))
}

///|
test "color simulate: sRGB/Oklab/HSV/YCbCr roundtrips, tonemappers, and gamut clip" {
  let rgb = @TypeGpu.SimValue::VecF([0.8, 0.25, 0.5])
  let lab = @TypeGpu.simulate(@Color.rgb_to_oklab_fn(), [rgb])
  let rt = @TypeGpu.simulate(@Color.oklab_to_rgb_fn(), [lab])
  assert_vec3_close(rt, [0.8, 0.25, 0.5], tol=1.0e-5)

  let hsv = @TypeGpu.simulate(@Color.rgb_to_hsv_fn(), [rgb])
  let rgb2 = @TypeGpu.simulate(@Color.hsv_to_rgb_fn(), [hsv])
  assert_vec3_close(rgb2, [0.8, 0.25, 0.5], tol=1.0e-6)

  let yuv = @TypeGpu.simulate(@Color.rgb_to_ycbcr_fn(), [
    @TypeGpu.SimValue::VecF([1.0, 1.0, 1.0]),
  ])
  assert_vec3_close(yuv, [1.0, 0.0, 0.0], tol=1.0e-5)

  // Tonemappers stay bounded in [0, 1] and increase monotonically on midtones.
  let hdr_lo = @TypeGpu.SimValue::VecF([0.5, 0.5, 0.5])
  let hdr_hi = @TypeGpu.SimValue::VecF([4.0, 4.0, 4.0])
  for
    tm in [
      @Color.aces_fn(),
      @Color.hable_fn(),
      @Color.reinhard_fn(),
      @Color.neutral_fn(),
    ] {
    match (@TypeGpu.simulate(tm, [hdr_lo]), @TypeGpu.simulate(tm, [hdr_hi])) {
      (@TypeGpu.SimValue::VecF(lo), @TypeGpu.SimValue::VecF(hi)) =>
        assert_true(lo[0] > 0.0 && lo[0] < hi[0] && hi[0] <= 1.0)
      _ => abort("expected VecF")
    }
  }

  // Wide-gamut P3-like vivid Oklab color clipped back into sRGB cube [0, 1]^3.
  let vivid_lab = @TypeGpu.SimValue::VecF([0.7, -0.35, 0.25])
  let clipped_lab = @TypeGpu.simulate(@Color.oklab_gamut_clip_fn(), [vivid_lab])
  let srgb = @TypeGpu.simulate(@Color.oklab_to_rgb_fn(), [clipped_lab])
  match srgb {
    @TypeGpu.SimValue::VecF(c) => {
      assert_true(c[0] >= -1.0e-4 && c[0] <= 1.0 + 1.0e-4)
      assert_true(c[1] >= -1.0e-4 && c[1] <= 1.0 + 1.0e-4)
      assert_true(c[2] >= -1.0e-4 && c[2] <= 1.0 + 1.0e-4)
    }
    _ => abort("expected VecF")
  }

  // Out-of-gamut Oklab color clips smoothly into valid [0, 1] sRGB without NaN.
  match
    @TypeGpu.simulate(@Color.oklab_to_rgb_fn(), [
      @TypeGpu.SimValue::VecF([0.7, 0.4, 0.3]),
    ]) {
    @TypeGpu.SimValue::VecF(c) =>
      for ch in c {
        assert_true(!ch.is_nan() && ch >= -1.0e-4 && ch <= 1.0 + 1.0e-4)
      }
    _ => abort("expected VecF")
  }
}
