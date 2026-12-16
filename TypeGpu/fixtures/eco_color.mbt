/// Port of @typegpu/color (0.12.1) shader snippets as MoonBit
/// marked fns. Oklab constants/formulas follow the upstream
/// package (Björn Ottosson parametrization); the CSS gamut-mapping
/// trio (oklabGamutClip*) is intentionally not ported — see
/// docs/TSRS_PARITY.md. Upstream's hexToRgb/hexToRgba/hexToOklab
/// are comptime host parsers, not WGSL snippets — their MoonBit
/// equivalents are `parse_hex_color` in examples/support.mbt.

/// @gpu
pub fn cbrt(x : Float) -> Float {
  sign(x) * pow(abs(x), 1.0 / 3.0)
}

/// @gpu
pub fn linear_to_srgb(linear : Vec3f) -> Vec3f {
  // Componentwise select (upstream uses one vec3f select; the
  // per-component form is simulate-friendly and WGSL-equivalent).
  vec3f(
    select(12.92 * linear.x, 1.055 * pow(linear.x, 1.0 / 2.4) - 0.055, linear.x > 0.0031308),
    select(12.92 * linear.y, 1.055 * pow(linear.y, 1.0 / 2.4) - 0.055, linear.y > 0.0031308),
    select(12.92 * linear.z, 1.055 * pow(linear.z, 1.0 / 2.4) - 0.055, linear.z > 0.0031308)
  )
}

/// @gpu
pub fn srgb_to_linear(rgb : Vec3f) -> Vec3f {
  vec3f(
    select(rgb.x / 12.92, pow((rgb.x + 0.055) / 1.055, 2.4), rgb.x > 0.04045),
    select(rgb.y / 12.92, pow((rgb.y + 0.055) / 1.055, 2.4), rgb.y > 0.04045),
    select(rgb.z / 12.92, pow((rgb.z + 0.055) / 1.055, 2.4), rgb.z > 0.04045)
  )
}

/// @gpu
pub fn linear_rgb_to_oklab(rgb : Vec3f) -> Vec3f {
  let l = 0.4122214708 * rgb.x + 0.5363325363 * rgb.y + 0.0514459929 * rgb.z
  let m = 0.2119034982 * rgb.x + 0.6806995451 * rgb.y + 0.1073969566 * rgb.z
  let s = 0.0883024619 * rgb.x + 0.2817188376 * rgb.y + 0.6299787005 * rgb.z
  let l_ = cbrt(l)
  let m_ = cbrt(m)
  let s_ = cbrt(s)
  vec3f(
    0.2104542553 * l_ + 0.793617785 * m_ - 0.0040720468 * s_,
    1.9779984951 * l_ - 2.428592205 * m_ + 0.4505937099 * s_,
    0.0259040371 * l_ + 0.7827717662 * m_ - 0.808675766 * s_
  )
}

/// @gpu
pub fn rgb_to_oklab(rgb : Vec3f) -> Vec3f {
  linear_rgb_to_oklab(srgb_to_linear(rgb))
}

/// @gpu
pub fn oklab_to_linear_rgb(lab : Vec3f) -> Vec3f {
  let l_ = lab.x + 0.3963377774 * lab.y + 0.2158037573 * lab.z
  let m_ = lab.x - 0.1055613458 * lab.y - 0.0638541728 * lab.z
  let s_ = lab.x - 0.0894841775 * lab.y - 1.291485548 * lab.z
  let l = l_ * l_ * l_
  let m = m_ * m_ * m_
  let s = s_ * s_ * s_
  vec3f(
    4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
    -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
    -0.0041960863 * l - 0.7034186147 * m + 1.707614701 * s
  )
}

/// @gpu
pub fn oklab_to_rgb(lab : Vec3f) -> Vec3f {
  linear_to_srgb(oklab_to_linear_rgb(lab))
}

/// @gpu
pub fn rgb_to_ycbcr(rgb : Vec3f) -> Vec3f {
  let m = mat3x3f(
    vec3f(0.299, 0.587, 0.114),
    vec3f(-0.168736, -0.331264, 0.5),
    vec3f(0.5, -0.418688, -0.081312)
  )
  mul(rgb, m)
}

/// @gpu
pub fn hsv_to_rgb(hsv : Vec3f) -> Vec3f {
  let h = hsv.x
  let s = hsv.y
  let v = hsv.z
  let i = floor(h * 6.0)
  let f = h * 6.0 - i
  let p = v * (1.0 - s)
  let q = v * (1.0 - f * s)
  let t = v * (1.0 - (1.0 - f) * s)
  let mut r = 0.0
  let mut g = 0.0
  let mut b = 0.0
  match i32(i) % 6 {
    0 => {
      r = v
      g = t
      b = p
    }
    1 => {
      r = q
      g = v
      b = p
    }
    2 => {
      r = p
      g = v
      b = t
    }
    3 => {
      r = p
      g = q
      b = v
    }
    4 => {
      r = t
      g = p
      b = v
    }
    _ => {
      r = v
      g = p
      b = q
    }
  }
  vec3f(r, g, b)
}

/// @gpu
pub fn rgb_to_hsv(rgb : Vec3f) -> Vec3f {
  let r = rgb.x
  let g = rgb.y
  let b = rgb.z
  let max_c = max(r, max(g, b))
  let min_c = min(r, min(g, b))
  let delta = max_c - min_c
  let mut s = 0.0
  if max_c != 0.0 {
    s = delta / max_c
  }
  let mut h = 0.0
  if max_c != min_c {
    if max_c == r {
      let mut cond = 0.0
      if g < b {
        cond = 6.0
      }
      h = (g - b + delta * cond) / (6.0 * delta)
    } else if max_c == g {
      h = (b - r + delta * 2.0) / (6.0 * delta)
    } else {
      h = (r - g + delta * 4.0) / (6.0 * delta)
    }
  }
  vec3f(h, s, max_c)
}
