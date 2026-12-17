///|
/// Official TypeGPU 2D/3D Signed Distance Field primitives and smooth operators
/// (`opraying/typegpu/Sdf`), mirroring upstream `@typegpu/sdf`.

///|
fn v(name : String) -> @TypeGpu.Expr {
  @TypeGpu.Expr::Var(name)
}

///|
fn num(lit : String) -> @TypeGpu.Expr {
  @TypeGpu.Expr::Num(lit)
}

///|
fn add(a : @TypeGpu.Expr, b : @TypeGpu.Expr) -> @TypeGpu.Expr {
  @TypeGpu.Expr::Bin(@TypeGpu.BinOp::Add, a, b)
}

///|
fn sub(a : @TypeGpu.Expr, b : @TypeGpu.Expr) -> @TypeGpu.Expr {
  @TypeGpu.Expr::Bin(@TypeGpu.BinOp::Sub, a, b)
}

///|
fn mul(a : @TypeGpu.Expr, b : @TypeGpu.Expr) -> @TypeGpu.Expr {
  @TypeGpu.Expr::Bin(@TypeGpu.BinOp::Mul, a, b)
}

///|
fn div(a : @TypeGpu.Expr, b : @TypeGpu.Expr) -> @TypeGpu.Expr {
  @TypeGpu.Expr::Bin(@TypeGpu.BinOp::Div, a, b)
}

///|
fn call(name : String, args : Array[@TypeGpu.Expr]) -> @TypeGpu.Expr {
  @TypeGpu.Expr::Call(name, args)
}

///|
fn mem(obj : @TypeGpu.Expr, prop : String) -> @TypeGpu.Expr {
  @TypeGpu.Expr::Member(obj, prop)
}

///|
fn let_(name : String, init : @TypeGpu.Expr) -> @TypeGpu.Stmt {
  @TypeGpu.Stmt::Let(name, false, init)
}

///|
fn mut_(name : String, init : @TypeGpu.Expr) -> @TypeGpu.Stmt {
  @TypeGpu.Stmt::Let(name, true, init)
}

///|
fn ret(e : @TypeGpu.Expr) -> @TypeGpu.Stmt {
  @TypeGpu.Stmt::Return(Some(e))
}

///|
fn neg(e : @TypeGpu.Expr) -> @TypeGpu.Expr {
  @TypeGpu.Expr::Un(@TypeGpu.UnOp::Neg, e)
}

///|
fn dot2(e : @TypeGpu.Expr) -> @TypeGpu.Expr {
  call("dot", [e, e])
}

///|
/// 2D signed distance to a filled disk (`sd_disk(point : vec2f, radius : f32) -> f32`).
pub fn sd_disk_fn() -> @TypeGpu.GpuFn {
  @TypeGpu.GpuFn::new(
    "sd_disk",
    params=[
      { name: "point", ty: @TypeGpu.WgslType::Vec2f, },
      { name: "radius", ty: @TypeGpu.WgslType::F32, },
    ],
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      ret(sub(call("length", [v("point")]), v("radius"))),
    ]),
  )
}

///|
/// 2D signed distance to an axis-aligned box (`sd_box2d(point : vec2f, size : vec2f) -> f32`).
pub fn sd_box2d_fn() -> @TypeGpu.GpuFn {
  let d = v("d")
  @TypeGpu.GpuFn::new(
    "sd_box2d",
    params=[
      { name: "point", ty: @TypeGpu.WgslType::Vec2f, },
      { name: "size", ty: @TypeGpu.WgslType::Vec2f, },
    ],
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      let_("d", sub(call("abs", [v("point")]), v("size"))),
      ret(
        add(
          call("length", [call("max", [d, call("vec2f", [num("0.0")])])]),
          call("min", [call("max", [mem(d, "x"), mem(d, "y")]), num("0.0")]),
        ),
      ),
    ]),
  )
}

///|
/// 2D signed distance to a rounded box (`sd_rounded_box2d(point : vec2f, size : vec2f, corner_radius : f32) -> f32`).
pub fn sd_rounded_box2d_fn() -> @TypeGpu.GpuFn {
  let d = v("d")
  let cr = v("corner_radius")
  @TypeGpu.GpuFn::new(
    "sd_rounded_box2d",
    params=[
      { name: "point", ty: @TypeGpu.WgslType::Vec2f, },
      { name: "size", ty: @TypeGpu.WgslType::Vec2f, },
      { name: "corner_radius", ty: @TypeGpu.WgslType::F32, },
    ],
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      let_(
        "d",
        add(sub(call("abs", [v("point")]), v("size")), call("vec2f", [cr])),
      ),
      ret(
        sub(
          add(
            call("length", [call("max", [d, call("vec2f", [num("0.0")])])]),
            call("min", [call("max", [mem(d, "x"), mem(d, "y")]), num("0.0")]),
          ),
          cr,
        ),
      ),
    ]),
  )
}

///|
/// 2D unsigned distance to a line segment `a..b` (`sd_line(point : vec2f, a : vec2f, b : vec2f) -> f32`).
pub fn sd_line_fn() -> @TypeGpu.GpuFn {
  @TypeGpu.GpuFn::new(
    "sd_line",
    params=[
      { name: "point", ty: @TypeGpu.WgslType::Vec2f, },
      { name: "a", ty: @TypeGpu.WgslType::Vec2f, },
      { name: "b", ty: @TypeGpu.WgslType::Vec2f, },
    ],
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      let_("pa", sub(v("point"), v("a"))),
      let_("ba", sub(v("b"), v("a"))),
      let_(
        "h",
        call("saturate", [div(call("dot", [v("pa"), v("ba")]), dot2(v("ba")))]),
      ),
      ret(call("distance", [v("pa"), mul(v("ba"), v("h"))])),
    ]),
  )
}

///|
/// 2D signed distance to a circular pie sector (`sc = vec2f(sin(a/2), cos(a/2))`).
pub fn sd_pie_fn() -> @TypeGpu.GpuFn {
  let q = v("q")
  let sc = v("sc")
  @TypeGpu.GpuFn::new(
    "sd_pie",
    params=[
      { name: "point", ty: @TypeGpu.WgslType::Vec2f, },
      { name: "sc", ty: @TypeGpu.WgslType::Vec2f, },
      { name: "radius", ty: @TypeGpu.WgslType::F32, },
    ],
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      let_(
        "q",
        call("vec2f", [
          call("abs", [mem(v("point"), "x")]),
          mem(v("point"), "y"),
        ]),
      ),
      let_("l", sub(call("length", [q]), v("radius"))),
      let_(
        "m",
        call("distance", [
          q,
          mul(
            sc,
            call("clamp", [call("dot", [q, sc]), num("0.0"), v("radius")]),
          ),
        ]),
      ),
      ret(
        call("max", [
          v("l"),
          mul(
            v("m"),
            call("sign", [
              sub(
                mul(mem(sc, "y"), mem(q, "x")),
                mul(mem(sc, "x"), mem(q, "y")),
              ),
            ]),
          ),
        ]),
      ),
    ]),
  )
}

///|
/// 2D unsigned distance to a circular arc (`sc = vec2f(sin(a/2), cos(a/2))`).
pub fn sd_arc_fn() -> @TypeGpu.GpuFn {
  let pos = v("pos")
  let sc = v("sc")
  @TypeGpu.GpuFn::new(
    "sd_arc",
    params=[
      { name: "position", ty: @TypeGpu.WgslType::Vec2f, },
      { name: "sc", ty: @TypeGpu.WgslType::Vec2f, },
      { name: "radius", ty: @TypeGpu.WgslType::F32, },
    ],
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      let_(
        "pos",
        call("vec2f", [
          call("abs", [mem(v("position"), "x")]),
          mem(v("position"), "y"),
        ]),
      ),
      @TypeGpu.Stmt::If(
        @TypeGpu.Expr::Bin(
          @TypeGpu.BinOp::Gt,
          mul(mem(sc, "y"), mem(pos, "x")),
          mul(mem(sc, "x"), mem(pos, "y")),
        ),
        @TypeGpu.Stmt::Block([
          ret(call("length", [sub(pos, mul(sc, v("radius")))])),
        ]),
        None,
      ),
      ret(call("abs", [sub(call("length", [pos]), v("radius"))])),
    ]),
  )
}

///|
/// 2D signed distance to a flat-top regular hexagon (`sd_hexagon2d(point : vec2f, radius : f32) -> f32`).
pub fn sd_hexagon2d_fn() -> @TypeGpu.GpuFn {
  let k = v("k")
  let p = v("p")
  @TypeGpu.GpuFn::new(
    "sd_hexagon2d",
    params=[
      { name: "point", ty: @TypeGpu.WgslType::Vec2f, },
      { name: "radius", ty: @TypeGpu.WgslType::F32, },
    ],
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      let_(
        "k",
        call("vec3f", [num("-0.866025404"), num("0.5"), num("0.577350269")]),
      ),
      mut_("p", call("abs", [v("point")])),
      @TypeGpu.Stmt::Assign(
        p,
        "-=",
        mul(
          mem(k, "xy"),
          mul(
            num("2.0"),
            call("min", [call("dot", [mem(k, "xy"), p]), num("0.0")]),
          ),
        ),
      ),
      @TypeGpu.Stmt::Assign(
        p,
        "-=",
        call("vec2f", [
          call("clamp", [
            mem(p, "x"),
            mul(neg(mem(k, "z")), v("radius")),
            mul(mem(k, "z"), v("radius")),
          ]),
          v("radius"),
        ]),
      ),
      ret(mul(call("length", [p]), call("sign", [mem(p, "y")]))),
    ]),
  )
}

///|
/// 2D exact distance to a quadratic Bezier curve `a -> b -> c` (`sd_bezier(point, a, b, c) -> f32`).
pub fn sd_bezier_fn() -> @TypeGpu.GpuFn {
  let va = v("va")
  let vb = v("vb")
  let vc = v("vc")
  let vd = v("vd")
  let t = v("t")
  @TypeGpu.GpuFn::new(
    "sd_bezier",
    params=[
      { name: "point", ty: @TypeGpu.WgslType::Vec2f, },
      { name: "a", ty: @TypeGpu.WgslType::Vec2f, },
      { name: "b", ty: @TypeGpu.WgslType::Vec2f, },
      { name: "c", ty: @TypeGpu.WgslType::Vec2f, },
    ],
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      let_("va", sub(v("b"), v("a"))),
      let_("vb", add(sub(v("a"), mul(v("b"), num("2.0"))), v("c"))),
      let_("vc", mul(va, num("2.0"))),
      let_("vd", sub(v("a"), v("point"))),
      let_("dot_b", call("max", [dot2(vb), num("0.0001")])),
      let_("kk", div(num("1.0"), v("dot_b"))),
      let_("kx", mul(v("kk"), call("dot", [va, vb]))),
      let_(
        "ky",
        div(
          mul(v("kk"), add(mul(num("2.0"), dot2(va)), call("dot", [vd, vb]))),
          num("3.0"),
        ),
      ),
      let_("kz", mul(v("kk"), call("dot", [vd, va]))),
      mut_("res", num("0.0")),
      let_("p", sub(v("ky"), mul(v("kx"), v("kx")))),
      let_("p3", mul(mul(v("p"), v("p")), v("p"))),
      let_(
        "q",
        add(
          mul(
            v("kx"),
            sub(
              mul(mul(num("2.0"), v("kx")), v("kx")),
              mul(num("3.0"), v("ky")),
            ),
          ),
          v("kz"),
        ),
      ),
      mut_("h", add(mul(v("q"), v("q")), mul(num("4.0"), v("p3")))),
      @TypeGpu.Stmt::If(
        @TypeGpu.Expr::Bin(@TypeGpu.BinOp::GtEq, v("h"), num("0.0")),
        @TypeGpu.Stmt::Block([
          @TypeGpu.Stmt::Assign(v("h"), "=", call("sqrt", [v("h")])),
          let_(
            "x",
            mul(
              sub(call("vec2f", [v("h"), neg(v("h"))]), call("vec2f", [v("q")])),
              num("0.5"),
            ),
          ),
          let_(
            "uv",
            mul(
              call("sign", [v("x")]),
              call("pow", [
                call("abs", [v("x")]),
                call("vec2f", [div(num("1.0"), num("3.0"))]),
              ]),
            ),
          ),
          let_(
            "t",
            call("saturate", [
              sub(add(mem(v("uv"), "x"), mem(v("uv"), "y")), v("kx")),
            ]),
          ),
          @TypeGpu.Stmt::Assign(
            v("res"),
            "=",
            dot2(add(vd, mul(add(vc, mul(vb, t)), t))),
          ),
        ]),
        Some(
          @TypeGpu.Stmt::Block([
            let_("z", call("sqrt", [neg(v("p"))])),
            let_(
              "ang",
              div(
                call("acos", [div(v("q"), mul(mul(v("p"), v("z")), num("2.0")))]),
                num("3.0"),
              ),
            ),
            let_("m", call("cos", [v("ang")])),
            let_("n", mul(call("sin", [v("ang")]), num("1.732050808"))),
            let_(
              "ts",
              sub(
                mul(
                  call("vec3f", [
                    add(v("m"), v("m")),
                    sub(neg(v("n")), v("m")),
                    sub(v("n"), v("m")),
                  ]),
                  v("z"),
                ),
                call("vec3f", [v("kx")]),
              ),
            ),
            let_("tc", call("saturate", [v("ts")])),
            let_("tx", mem(v("tc"), "x")),
            let_("ty", mem(v("tc"), "y")),
            @TypeGpu.Stmt::Assign(
              v("res"),
              "=",
              call("min", [
                dot2(add(vd, mul(add(vc, mul(vb, v("tx"))), v("tx")))),
                dot2(add(vd, mul(add(vc, mul(vb, v("ty"))), v("ty")))),
              ]),
            ),
          ]),
        ),
      ),
      ret(call("sqrt", [v("res")])),
    ]),
  )
}

///|
/// 3D signed distance to a sphere (`sd_sphere(point : vec3f, radius : f32) -> f32`).
pub fn sd_sphere_fn() -> @TypeGpu.GpuFn {
  @TypeGpu.GpuFn::new(
    "sd_sphere",
    params=[
      { name: "point", ty: @TypeGpu.WgslType::Vec3f, },
      { name: "radius", ty: @TypeGpu.WgslType::F32, },
    ],
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      ret(sub(call("length", [v("point")]), v("radius"))),
    ]),
  )
}

///|
/// 3D signed distance to a box (`sd_box3d(point : vec3f, size : vec3f) -> f32`).
pub fn sd_box3d_fn() -> @TypeGpu.GpuFn {
  let d = v("d")
  @TypeGpu.GpuFn::new(
    "sd_box3d",
    params=[
      { name: "point", ty: @TypeGpu.WgslType::Vec3f, },
      { name: "size", ty: @TypeGpu.WgslType::Vec3f, },
    ],
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      let_("d", sub(call("abs", [v("point")]), v("size"))),
      ret(
        add(
          call("length", [call("max", [d, call("vec3f", [num("0.0")])])]),
          call("min", [
            call("max", [mem(d, "x"), call("max", [mem(d, "y"), mem(d, "z")])]),
            num("0.0"),
          ]),
        ),
      ),
    ]),
  )
}

///|
/// 3D signed distance to a rounded box (`sd_rounded_box3d(point : vec3f, size : vec3f, corner_radius : f32) -> f32`).
pub fn sd_rounded_box3d_fn() -> @TypeGpu.GpuFn {
  let d = v("d")
  let cr = v("corner_radius")
  @TypeGpu.GpuFn::new(
    "sd_rounded_box3d",
    params=[
      { name: "point", ty: @TypeGpu.WgslType::Vec3f, },
      { name: "size", ty: @TypeGpu.WgslType::Vec3f, },
      { name: "corner_radius", ty: @TypeGpu.WgslType::F32, },
    ],
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      let_(
        "d",
        add(sub(call("abs", [v("point")]), v("size")), call("vec3f", [cr])),
      ),
      ret(
        sub(
          add(
            call("length", [call("max", [d, call("vec3f", [num("0.0")])])]),
            call("min", [
              call("max", [mem(d, "x"), call("max", [mem(d, "y"), mem(d, "z")])]),
              num("0.0"),
            ]),
          ),
          cr,
        ),
      ),
    ]),
  )
}

///|
/// 3D signed distance to a hollow box frame (`sd_box_frame3d(point, size, thickness) -> f32`).
pub fn sd_box_frame3d_fn() -> @TypeGpu.GpuFn {
  let p1 = v("p1")
  let q = v("q")
  let axis_d = fn(
    a : @TypeGpu.Expr,
    b : @TypeGpu.Expr,
    c : @TypeGpu.Expr,
  ) -> @TypeGpu.Expr {
    add(
      call("length", [
        call("max", [call("vec3f", [a, b, c]), call("vec3f", [num("0.0")])]),
      ]),
      call("min", [call("max", [a, call("max", [b, c])]), num("0.0")]),
    )
  }
  @TypeGpu.GpuFn::new(
    "sd_box_frame3d",
    params=[
      { name: "point", ty: @TypeGpu.WgslType::Vec3f, },
      { name: "size", ty: @TypeGpu.WgslType::Vec3f, },
      { name: "thickness", ty: @TypeGpu.WgslType::F32, },
    ],
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      let_("p1", sub(call("abs", [v("point")]), v("size"))),
      let_(
        "q",
        sub(
          call("abs", [add(p1, call("vec3f", [v("thickness")]))]),
          call("vec3f", [v("thickness")]),
        ),
      ),
      let_("d1", axis_d(mem(p1, "x"), mem(q, "y"), mem(q, "z"))),
      let_("d2", axis_d(mem(q, "x"), mem(p1, "y"), mem(q, "z"))),
      let_("d3", axis_d(mem(q, "x"), mem(q, "y"), mem(p1, "z"))),
      ret(call("min", [call("min", [v("d1"), v("d2")]), v("d3")])),
    ]),
  )
}

///|
/// 3D signed distance to an infinite plane (`dot(point, normal) + height`).
pub fn sd_plane_fn() -> @TypeGpu.GpuFn {
  @TypeGpu.GpuFn::new(
    "sd_plane",
    params=[
      { name: "point", ty: @TypeGpu.WgslType::Vec3f, },
      { name: "normal", ty: @TypeGpu.WgslType::Vec3f, },
      { name: "height", ty: @TypeGpu.WgslType::F32, },
    ],
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      ret(add(call("dot", [v("point"), v("normal")]), v("height"))),
    ]),
  )
}

///|
/// 3D unsigned distance to a line segment `a..b`.
pub fn sd_line3d_fn() -> @TypeGpu.GpuFn {
  @TypeGpu.GpuFn::new(
    "sd_line3d",
    params=[
      { name: "point", ty: @TypeGpu.WgslType::Vec3f, },
      { name: "a", ty: @TypeGpu.WgslType::Vec3f, },
      { name: "b", ty: @TypeGpu.WgslType::Vec3f, },
    ],
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      let_("pa", sub(v("point"), v("a"))),
      let_("ba", sub(v("b"), v("a"))),
      let_(
        "h",
        call("saturate", [div(call("dot", [v("pa"), v("ba")]), dot2(v("ba")))]),
      ),
      ret(call("distance", [v("pa"), mul(v("ba"), v("h"))])),
    ]),
  )
}

///|
/// 3D signed distance to a capsule `a..b` with `radius`.
pub fn sd_capsule_fn() -> @TypeGpu.GpuFn {
  @TypeGpu.GpuFn::new(
    "sd_capsule",
    params=[
      { name: "point", ty: @TypeGpu.WgslType::Vec3f, },
      { name: "a", ty: @TypeGpu.WgslType::Vec3f, },
      { name: "b", ty: @TypeGpu.WgslType::Vec3f, },
      { name: "radius", ty: @TypeGpu.WgslType::F32, },
    ],
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      let_("pa", sub(v("point"), v("a"))),
      let_("ba", sub(v("b"), v("a"))),
      let_(
        "h",
        call("saturate", [div(call("dot", [v("pa"), v("ba")]), dot2(v("ba")))]),
      ),
      ret(sub(call("distance", [v("pa"), mul(v("ba"), v("h"))]), v("radius"))),
    ]),
  )
}

///|
/// 3D signed distance to a Y-aligned capped cylinder (`r`, half-height `h`).
pub fn sd_capped_cylinder_fn() -> @TypeGpu.GpuFn {
  let dd = v("dd")
  @TypeGpu.GpuFn::new(
    "sd_capped_cylinder",
    params=[
      { name: "p", ty: @TypeGpu.WgslType::Vec3f, },
      { name: "r", ty: @TypeGpu.WgslType::F32, },
      { name: "h", ty: @TypeGpu.WgslType::F32, },
    ],
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      let_(
        "dd",
        sub(
          call("abs", [
            call("vec2f", [
              call("length", [mem(v("p"), "xz")]),
              mem(v("p"), "y"),
            ]),
          ]),
          call("vec2f", [v("r"), v("h")]),
        ),
      ),
      ret(
        add(
          call("min", [call("max", [mem(dd, "x"), mem(dd, "y")]), num("0.0")]),
          call("length", [call("max", [dd, call("vec2f", [num("0.0")])])]),
        ),
      ),
    ]),
  )
}

///|
/// 3D signed distance to a torus in the XZ plane (`major_radius`, `minor_radius`).
pub fn sd_torus_fn() -> @TypeGpu.GpuFn {
  let p = v("point")
  @TypeGpu.GpuFn::new(
    "sd_torus",
    params=[
      { name: "point", ty: @TypeGpu.WgslType::Vec3f, },
      { name: "major_radius", ty: @TypeGpu.WgslType::F32, },
      { name: "minor_radius", ty: @TypeGpu.WgslType::F32, },
    ],
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      let_(
        "q",
        call("vec2f", [
          sub(call("length", [mem(p, "xz")]), v("major_radius")),
          mem(p, "y"),
        ]),
      ),
      ret(sub(call("length", [v("q")]), v("minor_radius"))),
    ]),
  )
}

///|
/// 3D signed distance to a capped torus arc in the XY plane (`sc = vec2f(sin(a/2), cos(a/2))`).
pub fn sd_capped_torus_fn() -> @TypeGpu.GpuFn {
  let p = v("p")
  let sc = v("sc")
  @TypeGpu.GpuFn::new(
    "sd_capped_torus",
    params=[
      { name: "point", ty: @TypeGpu.WgslType::Vec3f, },
      { name: "sc", ty: @TypeGpu.WgslType::Vec2f, },
      { name: "major_radius", ty: @TypeGpu.WgslType::F32, },
      { name: "minor_radius", ty: @TypeGpu.WgslType::F32, },
    ],
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      let_(
        "p",
        call("vec3f", [
          call("abs", [mem(v("point"), "x")]),
          mem(v("point"), "yz"),
        ]),
      ),
      let_(
        "dist",
        @TypeGpu.Expr::Ternary(
          @TypeGpu.Expr::Bin(
            @TypeGpu.BinOp::Gt,
            mul(mem(sc, "y"), mem(p, "x")),
            mul(mem(sc, "x"), mem(p, "y")),
          ),
          call("length", [
            call("vec3f", [
              sub(mem(p, "xy"), mul(sc, v("major_radius"))),
              mem(p, "z"),
            ]),
          ]),
          call("length", [
            call("vec2f", [
              sub(call("length", [mem(p, "xy")]), v("major_radius")),
              mem(p, "z"),
            ]),
          ]),
        ),
      ),
      ret(sub(v("dist"), v("minor_radius"))),
    ]),
  )
}

///|
/// 3D unsigned distance to a filled triangle `(a, b, c)`.
pub fn sd_triangle3d_fn() -> @TypeGpu.GpuFn {
  let ba = v("ba")
  let pa = v("pa")
  let cb = v("cb")
  let pb = v("pb")
  let ac = v("ac")
  let pc = v("pc")
  let nor = v("nor")
  let edge_d2 = fn(e : @TypeGpu.Expr, px : @TypeGpu.Expr) -> @TypeGpu.Expr {
    dot2(
      sub(mul(e, call("saturate", [div(call("dot", [e, px]), dot2(e))])), px),
    )
  }
  @TypeGpu.GpuFn::new(
    "sd_triangle3d",
    params=[
      { name: "p", ty: @TypeGpu.WgslType::Vec3f, },
      { name: "a", ty: @TypeGpu.WgslType::Vec3f, },
      { name: "b", ty: @TypeGpu.WgslType::Vec3f, },
      { name: "c", ty: @TypeGpu.WgslType::Vec3f, },
    ],
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      let_("ba", sub(v("b"), v("a"))),
      let_("pa", sub(v("p"), v("a"))),
      let_("cb", sub(v("c"), v("b"))),
      let_("pb", sub(v("p"), v("b"))),
      let_("ac", sub(v("a"), v("c"))),
      let_("pc", sub(v("p"), v("c"))),
      let_("nor", call("cross", [ba, ac])),
      let_(
        "cond",
        @TypeGpu.Expr::Bin(
          @TypeGpu.BinOp::Lt,
          add(
            add(
              call("sign", [call("dot", [call("cross", [ba, nor]), pa])]),
              call("sign", [call("dot", [call("cross", [cb, nor]), pb])]),
            ),
            call("sign", [call("dot", [call("cross", [ac, nor]), pc])]),
          ),
          num("2.0"),
        ),
      ),
      let_(
        "d_face",
        div(mul(call("dot", [nor, pa]), call("dot", [nor, pa])), dot2(nor)),
      ),
      let_(
        "d_edge",
        call("min", [
          call("min", [edge_d2(ba, pa), edge_d2(cb, pb)]),
          edge_d2(ac, pc),
        ]),
      ),
      ret(call("sqrt", [call("select", [v("d_face"), v("d_edge"), v("cond")])])),
    ]),
  )
}

///|
/// 3D signed distance to a rounded rhombus extruded along Y (`la`, `lb`, `h`, `ra`).
pub fn sd_rhombus3d_fn() -> @TypeGpu.GpuFn {
  let ap = v("ap")
  let b = v("b")
  let ndot_expr = fn(x : @TypeGpu.Expr, y : @TypeGpu.Expr) -> @TypeGpu.Expr {
    sub(mul(mem(x, "x"), mem(y, "x")), mul(mem(x, "y"), mem(y, "y")))
  }
  @TypeGpu.GpuFn::new(
    "sd_rhombus3d",
    params=[
      { name: "p", ty: @TypeGpu.WgslType::Vec3f, },
      { name: "la", ty: @TypeGpu.WgslType::F32, },
      { name: "lb", ty: @TypeGpu.WgslType::F32, },
      { name: "h", ty: @TypeGpu.WgslType::F32, },
      { name: "ra", ty: @TypeGpu.WgslType::F32, },
    ],
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      let_("ap", call("abs", [v("p")])),
      let_("b", call("vec2f", [v("la"), v("lb")])),
      let_(
        "f",
        call("clamp", [
          div(ndot_expr(b, sub(b, mul(mem(ap, "xz"), num("2.0")))), dot2(b)),
          num("-1.0"),
          num("1.0"),
        ]),
      ),
      let_(
        "q",
        call("vec2f", [
          sub(
            mul(
              call("length", [
                sub(
                  mem(ap, "xz"),
                  mul(
                    mul(
                      b,
                      call("vec2f", [
                        sub(num("1.0"), v("f")),
                        add(num("1.0"), v("f")),
                      ]),
                    ),
                    num("0.5"),
                  ),
                ),
              ]),
              call("sign", [
                sub(
                  add(
                    mul(mem(ap, "x"), mem(b, "y")),
                    mul(mem(ap, "z"), mem(b, "x")),
                  ),
                  mul(mem(b, "x"), mem(b, "y")),
                ),
              ]),
            ),
            v("ra"),
          ),
          sub(mem(ap, "y"), v("h")),
        ]),
      ),
      ret(
        add(
          call("min", [
            call("max", [mem(v("q"), "x"), mem(v("q"), "y")]),
            num("0.0"),
          ]),
          call("length", [call("max", [v("q"), call("vec2f", [num("0.0")])])]),
        ),
      ),
    ]),
  )
}

///|
/// Exact SDF union (`min(d1, d2)`).
pub fn op_union_fn() -> @TypeGpu.GpuFn {
  @TypeGpu.GpuFn::new(
    "op_union",
    params=[
      { name: "d1", ty: @TypeGpu.WgslType::F32, },
      { name: "d2", ty: @TypeGpu.WgslType::F32, },
    ],
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([ret(call("min", [v("d1"), v("d2")]))]),
  )
}

///|
/// Smooth polynomial SDF union (`op_smooth_union(d1, d2, k)`).
pub fn op_smooth_union_fn() -> @TypeGpu.GpuFn {
  @TypeGpu.GpuFn::new(
    "op_smooth_union",
    params=[
      { name: "d1", ty: @TypeGpu.WgslType::F32, },
      { name: "d2", ty: @TypeGpu.WgslType::F32, },
      { name: "k", ty: @TypeGpu.WgslType::F32, },
    ],
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      let_(
        "h",
        div(
          call("max", [
            sub(v("k"), call("abs", [sub(v("d1"), v("d2"))])),
            num("0.0"),
          ]),
          v("k"),
        ),
      ),
      ret(
        sub(
          call("min", [v("d1"), v("d2")]),
          mul(mul(mul(v("h"), v("h")), v("k")), num("0.25")),
        ),
      ),
    ]),
  )
}

///|
/// Smooth polynomial SDF subtraction `d1 - d2` (`op_smooth_difference(d1, d2, k)`).
pub fn op_smooth_difference_fn() -> @TypeGpu.GpuFn {
  @TypeGpu.GpuFn::new(
    "op_smooth_difference",
    params=[
      { name: "d1", ty: @TypeGpu.WgslType::F32, },
      { name: "d2", ty: @TypeGpu.WgslType::F32, },
      { name: "k", ty: @TypeGpu.WgslType::F32, },
    ],
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      let_(
        "h",
        div(
          call("max", [
            sub(v("k"), call("abs", [add(v("d1"), v("d2"))])),
            num("0.0"),
          ]),
          v("k"),
        ),
      ),
      ret(
        add(
          call("max", [neg(v("d2")), v("d1")]),
          mul(mul(mul(v("h"), v("h")), v("k")), num("0.25")),
        ),
      ),
    ]),
  )
}

///|
fn make_extrude_fn(name : String, axis : String) -> @TypeGpu.GpuFn {
  let w = v("w")
  @TypeGpu.GpuFn::new(
    name,
    params=[
      { name: "point", ty: @TypeGpu.WgslType::Vec3f, },
      { name: "d2", ty: @TypeGpu.WgslType::F32, },
      { name: "half_height", ty: @TypeGpu.WgslType::F32, },
    ],
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      let_(
        "w",
        call("vec2f", [
          v("d2"),
          sub(call("abs", [mem(v("point"), axis)]), v("half_height")),
        ]),
      ),
      ret(
        add(
          call("min", [call("max", [mem(w, "x"), mem(w, "y")]), num("0.0")]),
          call("length", [call("max", [w, call("vec2f", [num("0.0")])])]),
        ),
      ),
    ]),
  )
}

///|
/// Extrude a 2D YZ-plane SDF along X by `half_height`.
pub fn op_extrude_x_fn() -> @TypeGpu.GpuFn {
  make_extrude_fn("op_extrude_x", "x")
}

///|
/// Extrude a 2D XZ-plane SDF along Y by `half_height`.
pub fn op_extrude_y_fn() -> @TypeGpu.GpuFn {
  make_extrude_fn("op_extrude_y", "y")
}

///|
/// Extrude a 2D XY-plane SDF along Z by `half_height`.
pub fn op_extrude_z_fn() -> @TypeGpu.GpuFn {
  make_extrude_fn("op_extrude_z", "z")
}

///|
/// Return all `@Sdf` 2D/3D primitives and operators for module lowering.
pub fn all_fns() -> Array[@TypeGpu.GpuFn] {
  [
    sd_disk_fn(),
    sd_box2d_fn(),
    sd_rounded_box2d_fn(),
    sd_line_fn(),
    sd_pie_fn(),
    sd_arc_fn(),
    sd_hexagon2d_fn(),
    sd_bezier_fn(),
    sd_sphere_fn(),
    sd_box3d_fn(),
    sd_rounded_box3d_fn(),
    sd_box_frame3d_fn(),
    sd_plane_fn(),
    sd_line3d_fn(),
    sd_capsule_fn(),
    sd_capped_cylinder_fn(),
    sd_torus_fn(),
    sd_capped_torus_fn(),
    sd_triangle3d_fn(),
    sd_rhombus3d_fn(),
    op_union_fn(),
    op_smooth_union_fn(),
    op_smooth_difference_fn(),
    op_extrude_x_fn(),
    op_extrude_y_fn(),
    op_extrude_z_fn(),
  ]
}
