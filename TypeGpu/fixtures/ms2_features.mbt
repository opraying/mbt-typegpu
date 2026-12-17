/// Milestone 2B generator fixture: structs, StorageArray[Struct], UniformVar /
/// WorkgroupVar module resources, vertex ret_fields, while, multi-line calls,
/// struct literals, chained method calls, and @Prelude.-qualified builtins.

pub struct Particle {
  pos : Vec2f
  vel : Vec2f
}

pub struct Config {
  dt : Float
  steps : Int
}

pub struct VsOut {
  pos : Vec4f // @builtin(position)
  uv : Vec2f // @location(0)
}

pub let particles : StorageArray[Particle] = []
pub let u_cfg : UniformVar[Config] = UniformVar::default()
pub let wg_scratch : WorkgroupVar[Float] = WorkgroupVar::default()

/// @compute(64)
pub fn ms2_step(gid : Vec3u) -> Unit {
  let idx = gid.x
  let mut k = 0
  while k < u_cfg.steps {
    let p = particles[idx]
    particles[idx] = Particle::{
      pos: p.pos + p.vel * u_cfg.dt,
      vel: p.vel,
    }
    k += 1
  }
  wg_scratch = (u_cfg.dt - 2.5).abs().ceil()
}

/// @gpu
pub fn ms2_energy(p : Particle) -> Float {
  let e = @Prelude.clamp(
    dot(p.vel, p.vel) * 0.5,
    0.0,
    100.0,
  )
  e
}

/// @vertex
pub fn ms2_vs(
  vi : UInt, // @builtin(vertex_index)
) -> VsOut {
  let x = f32(vi) * 0.5
  return VsOut::{
    pos: vec4f(
      x,
      0.0,
      0.0,
      1.0,
    ),
    uv: vec2f(x, 1.0),
  }
}
