///|
/// Blackbox tests for `opraying/typegpu/Prelude` (native + js):
/// vector/matrix arithmetic, WGSL math helpers, scalar conversions,
/// and resource stand-ins.

///|
fn prelude_approx(a : Double, b : Double) -> Bool {
  (a - b).abs() < 1.0e-12
}

///|
test "prelude: vec2f/vec3f/vec4f arithmetic, negation, scale, and methods" {
  let a = @Prelude.vec2f(3.0, -4.0)
  let b = @Prelude.vec2f(1.5, 2.0)
  assert_eq(a + b, @Prelude.vec2f(4.5, -2.0))
  assert_eq(a - b, @Prelude.vec2f(1.5, -6.0))
  assert_eq(a * b, @Prelude.vec2f(4.5, -8.0))
  assert_eq(a / b, @Prelude.vec2f(2.0, -2.0))
  assert_eq(-a, @Prelude.vec2f(-3.0, 4.0))
  assert_eq(a.scale(2.0), @Prelude.vec2f(6.0, -8.0))
  assert_eq(a.abs(), @Prelude.vec2f(3.0, 4.0))
  assert_eq(a.length(), 5.0)
  assert_eq(a.min(b), @Prelude.vec2f(1.5, -4.0))
  assert_eq(a.max(b), @Prelude.vec2f(3.0, 2.0))

  let v3 = @Prelude.vec3f(-1.2, 2.7, 3.0)
  assert_eq(v3.floor(), @Prelude.vec3f(-2.0, 2.0, 3.0))
  assert_eq(v3.ceil(), @Prelude.vec3f(-1.0, 3.0, 3.0))
  assert_eq(v3.xy(), @Prelude.vec2f(-1.2, 2.7))

  let v4 = @Prelude.vec4f(1.0, 2.0, 3.0, 4.0)
  assert_eq(v4.xy(), @Prelude.vec2f(1.0, 2.0))
  assert_eq(v4.xyz(), @Prelude.vec3f(1.0, 2.0, 3.0))
}

///|
test "prelude: wgsl integer vector safe division and scalar conversions" {
  let vi = @Prelude.vec2i(-2147483648, 7)
  let zd = @Prelude.vec2i(-1, 0)
  assert_eq(vi / zd, vi)
  assert_eq(
    @Prelude.vec2u(9U, 5U) / @Prelude.vec2u(3U, 0U),
    @Prelude.vec2u(3U, 5U),
  )

  assert_eq(@Prelude.i32(-1.7), -1)
  assert_eq(@Prelude.i32(1.0e20), 2147483647)
  assert_eq(@Prelude.i32(-1.0e20), -2147483648)
  assert_eq(@Prelude.i32(0.0 / 0.0), 0)
  assert_eq(@Prelude.u32(-3.0), 0U)
  assert_eq(@Prelude.u32(4.9), 4U)
  assert_eq(@Prelude.f32(3), 3.0)
  assert_eq(@Prelude.f32(true), 1.0)
  assert_eq(@Prelude.select("no", "yes", true), "yes")
  assert_eq(@Prelude.select("no", "yes", false), "no")
}

///|
test "prelude: floor, fract, round half-even, smoothstep, step, mix, clamp, saturate" {
  assert_eq(@Prelude.floor(-1.2), -2.0)
  assert_eq(@Prelude.fract(-0.25), 0.75)
  assert_eq(@Prelude.round(2.5), 2.0)
  assert_eq(@Prelude.round(3.5), 4.0)
  assert_eq(@Prelude.round(-2.5), -2.0)
  assert_eq(@Prelude.smoothstep(0.0, 1.0, 0.5), 0.5)
  assert_eq(@Prelude.smoothstep(0.0, 1.0, 0.0), 0.0)
  assert_eq(@Prelude.smoothstep(0.0, 1.0, 1.0), 1.0)

  assert_eq(@Prelude.step(0.5, 0.4), 0.0)
  assert_eq(@Prelude.step(0.5, 0.5), 1.0)
  assert_eq(@Prelude.mix(10.0, 20.0, 0.25), 12.5)
  assert_eq(@Prelude.clamp(-2.0, 0.0, 5.0), 0.0)
  assert_eq(@Prelude.saturate(1.75), 1.0)

  let lo = @Prelude.vec3f(0.0, 0.0, 0.0)
  let hi = @Prelude.vec3f(10.0, 10.0, 10.0)
  let x = @Prelude.vec3f(-1.0, 5.0, 12.0)
  assert_eq(@Prelude.clamp(x, lo, hi), @Prelude.vec3f(0.0, 5.0, 10.0))
  assert_eq(
    @Prelude.mix(lo, hi, @Prelude.vec3f(0.1, 0.5, 1.0)),
    @Prelude.vec3f(1.0, 5.0, 10.0),
  )
  assert_eq(
    @Prelude.step(@Prelude.vec3f(1.0, 2.0, 3.0), @Prelude.vec3f(0.5, 2.0, 4.0)),
    @Prelude.vec3f(0.0, 1.0, 1.0),
  )
  assert_eq(
    @Prelude.saturate(@Prelude.vec3f(-0.2, 0.4, 2.5)),
    @Prelude.vec3f(0.0, 0.4, 1.0),
  )
}

///|
test "prelude: dot, cross, normalize, reflect, mat4x4f, resource stand-ins" {
  assert_eq(
    @Prelude.dot(@Prelude.vec3f(1.0, 2.0, 3.0), @Prelude.vec3f(4.0, -5.0, 6.0)),
    12.0,
  )
  assert_eq(
    @Prelude.cross(@Prelude.vec3f(1.0, 0.0, 0.0), @Prelude.vec3f(0.0, 1.0, 0.0)),
    @Prelude.vec3f(0.0, 0.0, 1.0),
  )
  let n = @Prelude.normalize(@Prelude.vec3f(3.0, 0.0, 4.0))
  assert_true(prelude_approx(n.x, 0.6))
  assert_true(prelude_approx(n.y, 0.0))
  assert_true(prelude_approx(n.z, 0.8))

  assert_eq(
    @Prelude.reflect(
      @Prelude.vec3f(1.0, -1.0, 0.0),
      @Prelude.vec3f(0.0, 1.0, 0.0),
    ),
    @Prelude.vec3f(1.0, 1.0, 0.0),
  )

  let id = @Prelude.Mat4f::identity()
  let v = @Prelude.vec4f(1.0, 2.0, 3.0, 1.0)
  assert_eq(id.mul_vec(v), v)
  assert_eq(id * id, id)

  let tr = @Prelude.mat4x4f(
    @Prelude.vec4f(1.0, 0.0, 0.0, 0.0),
    @Prelude.vec4f(0.0, 1.0, 0.0, 0.0),
    @Prelude.vec4f(0.0, 0.0, 1.0, 0.0),
    @Prelude.vec4f(10.0, -5.0, 2.0, 1.0),
  )
  assert_eq(tr.mul_vec(v), @Prelude.vec4f(11.0, -3.0, 5.0, 1.0))

  let uv = @Prelude.UniformVar::new(@Prelude.vec2f(1.0, 2.0))
  assert_eq(uv.get(), @Prelude.vec2f(1.0, 2.0))
  let uv_def : @Prelude.UniformVar[@Prelude.Vec2f] = @Prelude.UniformVar::default()
  assert_eq(uv_def.get(), @Prelude.vec2f(0.0, 0.0))
  let wg = @Prelude.WorkgroupVar::new(0.0)
  wg.set(3.5)
  assert_eq(wg.get(), 3.5)
  let wg_def : @Prelude.WorkgroupVar[Double] = @Prelude.WorkgroupVar::default()
  assert_eq(wg_def.get(), 0.0)
  @Prelude.discard()
  @Prelude.workgroup_barrier()
  @Prelude.storage_barrier()
  @Prelude.texture_barrier()

  // P0-2 & P2-9 regressions: bit-cast semantics, NaN min/max, -0.0 round, Mat aliases
  assert_eq(@Prelude.i32(0xFFFF_FFFFU), -1)
  assert_eq(@Prelude.i32(0x8000_0000U), -2147483648)
  assert_eq(@Prelude.u32(-1), 0xFFFF_FFFFU)
  assert_eq(@Prelude.min(1.0, 0.0 / 0.0), 1.0)
  assert_eq(@Prelude.min(0.0 / 0.0, 1.0), 1.0)
  assert_eq(@Prelude.max(1.0, 0.0 / 0.0), 1.0)
  assert_eq(@Prelude.max(0.0 / 0.0, 1.0), 1.0)
  let neg_zero = @Prelude.round(-0.25)
  assert_true(neg_zero == 0.0 && 1.0 / neg_zero < 0.0)
  let m2 : @Prelude.Mat2x2f = @Prelude.mat2f(
    @Prelude.vec2f(1.0, 0.0),
    @Prelude.vec2f(0.0, 1.0),
  )
  assert_eq(m2, @Prelude.Mat2f::identity())
  let m3 : @Prelude.Mat3x3f = @Prelude.mat3f(
    @Prelude.vec3f(1.0, 0.0, 0.0),
    @Prelude.vec3f(0.0, 1.0, 0.0),
    @Prelude.vec3f(0.0, 0.0, 1.0),
  )
  assert_eq(m3, @Prelude.Mat3f::identity())
  let m4 : @Prelude.Mat4x4f = @Prelude.mat4f(
    @Prelude.vec4f(1.0, 0.0, 0.0, 0.0),
    @Prelude.vec4f(0.0, 1.0, 0.0, 0.0),
    @Prelude.vec4f(0.0, 0.0, 1.0, 0.0),
    @Prelude.vec4f(0.0, 0.0, 0.0, 1.0),
  )
  assert_eq(m4, @Prelude.Mat4f::identity())
}
