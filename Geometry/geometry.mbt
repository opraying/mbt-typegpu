///|
/// Official TypeGPU 2D/polyline geometry package (`opraying/typegpu/Geometry`),
/// mirroring upstream `@typegpu/geometry` (`circle`, `lines/*`, join/cap slots).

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
fn band(a : @TypeGpu.Expr, b : @TypeGpu.Expr) -> @TypeGpu.Expr {
  @TypeGpu.Expr::Bin(@TypeGpu.BinOp::BitAnd, a, b)
}

///|
fn shl(a : @TypeGpu.Expr, b : @TypeGpu.Expr) -> @TypeGpu.Expr {
  @TypeGpu.Expr::Bin(@TypeGpu.BinOp::Shl, a, b)
}

///|
fn shr(a : @TypeGpu.Expr, b : @TypeGpu.Expr) -> @TypeGpu.Expr {
  @TypeGpu.Expr::Bin(@TypeGpu.BinOp::Shr, a, b)
}

///|
fn eq(a : @TypeGpu.Expr, b : @TypeGpu.Expr) -> @TypeGpu.Expr {
  @TypeGpu.Expr::Bin(@TypeGpu.BinOp::Eq, a, b)
}

///|
fn neq(a : @TypeGpu.Expr, b : @TypeGpu.Expr) -> @TypeGpu.Expr {
  @TypeGpu.Expr::Bin(@TypeGpu.BinOp::NotEq, a, b)
}

///|
fn lt(a : @TypeGpu.Expr, b : @TypeGpu.Expr) -> @TypeGpu.Expr {
  @TypeGpu.Expr::Bin(@TypeGpu.BinOp::Lt, a, b)
}

///|
fn le(a : @TypeGpu.Expr, b : @TypeGpu.Expr) -> @TypeGpu.Expr {
  @TypeGpu.Expr::Bin(@TypeGpu.BinOp::LtEq, a, b)
}

///|
fn gt(a : @TypeGpu.Expr, b : @TypeGpu.Expr) -> @TypeGpu.Expr {
  @TypeGpu.Expr::Bin(@TypeGpu.BinOp::Gt, a, b)
}

///|
fn ge(a : @TypeGpu.Expr, b : @TypeGpu.Expr) -> @TypeGpu.Expr {
  @TypeGpu.Expr::Bin(@TypeGpu.BinOp::GtEq, a, b)
}

///|
fn land(a : @TypeGpu.Expr, b : @TypeGpu.Expr) -> @TypeGpu.Expr {
  @TypeGpu.Expr::Log(@TypeGpu.LogOp::And, a, b)
}

///|
fn lor(a : @TypeGpu.Expr, b : @TypeGpu.Expr) -> @TypeGpu.Expr {
  @TypeGpu.Expr::Log(@TypeGpu.LogOp::Or, a, b)
}

///|
fn neg(a : @TypeGpu.Expr) -> @TypeGpu.Expr {
  @TypeGpu.Expr::Un(@TypeGpu.UnOp::Neg, a)
}

///|
fn lnot(a : @TypeGpu.Expr) -> @TypeGpu.Expr {
  @TypeGpu.Expr::Un(@TypeGpu.UnOp::Not, a)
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
/// Return the number of triangle-list vertices produced by `circle_vertex_fn`
/// up to subdivision level `subdiv_level`.
pub fn circle_vertex_count(subdiv_level : Int32) -> Int32 {
  let mut total = 3
  if subdiv_level > 0 {
    for level in 0..<subdiv_level {
      total += 9 * (1 << level)
    }
  }
  total
}

///|
fn subdiv_level_result_ty() -> @TypeGpu.WgslType {
  @TypeGpu.WgslType::Struct("SubdivLevelResult", [
    ("level", @TypeGpu.WgslType::U32),
    ("point_count", @TypeGpu.WgslType::U32),
    ("vertex_count_in_level", @TypeGpu.WgslType::U32),
    ("vertex_index_in_level", @TypeGpu.WgslType::U32),
  ])
}

///|
/// Resolve which Humus subdivision ring and local vertex index correspond to
/// triangle-list vertex `vertex_index`.
pub fn circle_subdiv_level_fn() -> @TypeGpu.GpuFn {
  let level = v("level")
  let point_count = v("point_count")
  let tri_count = v("triangle_count")
  let vc_in_level = v("vertex_count_in_level")
  let total_vc = v("total_vertex_count")
  let new_vc = v("new_vertex_count")
  let vi = v("vertex_index")
  @TypeGpu.GpuFn::new(
    "circle_subdiv_level",
    params=[{ name: "vertex_index", ty: @TypeGpu.WgslType::U32, }],
    ret=Some(subdiv_level_result_ty()),
    body=@TypeGpu.Stmt::Block([
      mut_("total_vertex_count", num("0u")),
      @TypeGpu.Stmt::For(
        mut_("level", num("0u")),
        lt(level, num("8u")),
        @TypeGpu.Stmt::Assign(level, "+=", num("1u")),
        @TypeGpu.Stmt::Block([
          let_("point_count", mul(num("3u"), shl(num("1u"), level))),
          let_(
            "triangle_count",
            call("select", [
              num("1u"),
              mul(num("3u"), shl(num("1u"), sub(level, num("1u")))),
              gt(level, num("0u")),
            ]),
          ),
          let_("vertex_count_in_level", mul(num("3u"), tri_count)),
          let_("new_vertex_count", add(total_vc, vc_in_level)),
          @TypeGpu.Stmt::If(
            lt(vi, new_vc),
            @TypeGpu.Stmt::Block([
              ret(
                @TypeGpu.Expr::ObjectLit([
                  ("level", level),
                  ("point_count", point_count),
                  ("vertex_count_in_level", vc_in_level),
                  ("vertex_index_in_level", sub(vi, total_vc)),
                ]),
              ),
            ]),
            None,
          ),
          @TypeGpu.Stmt::Assign(total_vc, "=", new_vc),
        ]),
      ),
      ret(
        @TypeGpu.Expr::ObjectLit([
          ("level", num("0u")),
          ("point_count", num("0u")),
          ("vertex_count_in_level", num("0u")),
          ("vertex_index_in_level", num("0u")),
        ]),
      ),
    ]),
  )
}

///|
/// Map a local ring vertex index `i` to the ring perimeter point index
/// `u32((2 * (i + 1)) / 3)`.
pub fn circle_consecutive_tri_idx_fn() -> @TypeGpu.GpuFn {
  @TypeGpu.GpuFn::new(
    "circle_consecutive_tri_idx",
    params=[{ name: "i", ty: @TypeGpu.WgslType::U32, }],
    ret=Some(@TypeGpu.WgslType::U32),
    body=@TypeGpu.Stmt::Block([
      ret(div(mul(num("2u"), add(v("i"), num("1u"))), num("3u"))),
    ]),
  )
}

///|
/// Compute unit-circle `(cos(theta), sin(theta))` position for triangle-list
/// vertex `vertex_index`.
pub fn circle_vertex_fn() -> @TypeGpu.GpuFn {
  let subdiv = v("subdiv")
  let angle = v("angle")
  let two_pi = num("6.283185307179586")
  @TypeGpu.GpuFn::new(
    "circle_vertex",
    params=[{ name: "vertex_index", ty: @TypeGpu.WgslType::U32, }],
    ret=Some(@TypeGpu.WgslType::Vec2f),
    body=@TypeGpu.Stmt::Block([
      let_("subdiv", call("circle_subdiv_level", [v("vertex_index")])),
      let_(
        "i",
        call("circle_consecutive_tri_idx", [
          mem(subdiv, "vertex_index_in_level"),
        ]),
      ),
      let_("point_count", mem(subdiv, "point_count")),
      let_(
        "angle",
        div(mul(two_pi, call("f32", [v("i")])), call("f32", [v("point_count")])),
      ),
      ret(call("vec2f", [call("cos", [angle]), call("sin", [angle])])),
    ]),
    deps=[circle_subdiv_level_fn(), circle_consecutive_tri_idx_fn()],
  )
}

///|
/// Generate unit circle vertex positions `(x, y)` on the host matching
/// `circle_vertex_fn` up to subdivision level `subdiv_level`.
pub fn circle_geometry(subdiv_level : Int32) -> Array[(Double, Double)] {
  let count = circle_vertex_count(subdiv_level)
  let two_pi = 6.283185307179586
  Array::makei(count, vertex_index => {
    let mut total_vc = 0
    let mut chosen_points = 3
    let mut local_idx = 0
    for level in 0..<8 {
      let point_count = 3 * (1 << level)
      let tri_count = if level == 0 { 1 } else { 3 * (1 << (level - 1)) }
      let vc_in_level = 3 * tri_count
      let new_vc = total_vc + vc_in_level
      if vertex_index < new_vc {
        chosen_points = point_count
        local_idx = vertex_index - total_vc
        break
      }
      total_vc = new_vc
    }
    let idx = 2 * (local_idx + 1) / 3
    let angle = two_pi * idx.to_double() / chosen_points.to_double()
    (@math.cos(angle), @math.sin(angle))
  })
}

///|
/// WGSL struct type for polyline control points `(position: vec2f, radius: f32)`.
pub fn line_control_point_ty() -> @TypeGpu.WgslType {
  @TypeGpu.WgslType::Struct("LineControlPoint", [
    ("position", @TypeGpu.WgslType::Vec2f),
    ("radius", @TypeGpu.WgslType::F32),
  ])
}

///|
/// WGSL struct type for line vertex shader outputs `(vertex_position: vec2f, w: f32)`.
pub fn line_segment_output_ty() -> @TypeGpu.WgslType {
  @TypeGpu.WgslType::Struct("LineSegmentOutput", [
    ("vertex_position", @TypeGpu.WgslType::Vec2f),
    ("w", @TypeGpu.WgslType::F32),
  ])
}

///|
fn external_normals_ty() -> @TypeGpu.WgslType {
  @TypeGpu.WgslType::Struct("ExternalNormals", [
    ("n_l", @TypeGpu.WgslType::Vec2f),
    ("n_r", @TypeGpu.WgslType::Vec2f),
  ])
}

///|
fn join_result_ty() -> @TypeGpu.WgslType {
  @TypeGpu.WgslType::Struct("JoinResult", [
    ("d_l", @TypeGpu.WgslType::Vec2f),
    ("d_r", @TypeGpu.WgslType::Vec2f),
    ("should_join_l", @TypeGpu.WgslType::Bool),
    ("should_join_r", @TypeGpu.WgslType::Bool),
    ("is_hairpin", @TypeGpu.WgslType::Bool),
  ])
}

///|
/// WGSL struct type passed into join/cap vertex generators.
pub fn join_input_ty() -> @TypeGpu.WgslType {
  @TypeGpu.WgslType::Struct("JoinInput", [
    ("c", line_control_point_ty()),
    ("v", @TypeGpu.WgslType::Vec2f),
    ("d", @TypeGpu.WgslType::Vec2f),
    ("fw", @TypeGpu.WgslType::Vec2f),
    ("cross", @TypeGpu.WgslType::Vec2f),
    ("start", @TypeGpu.WgslType::Vec2f),
    ("end", @TypeGpu.WgslType::Vec2f),
  ])
}

///|
fn line_intersection_ty() -> @TypeGpu.WgslType {
  @TypeGpu.WgslType::Struct("LineIntersection", [
    ("valid", @TypeGpu.WgslType::Bool),
    ("t", @TypeGpu.WgslType::F32),
    ("point", @TypeGpu.WgslType::Vec2f),
  ])
}

///|
fn make_join_input_fn() -> @TypeGpu.GpuFn {
  @TypeGpu.GpuFn::new(
    "make_join_input",
    params=[
      { name: "c", ty: line_control_point_ty(), },
      { name: "v", ty: @TypeGpu.WgslType::Vec2f, },
      { name: "d", ty: @TypeGpu.WgslType::Vec2f, },
      { name: "fw", ty: @TypeGpu.WgslType::Vec2f, },
      { name: "cross", ty: @TypeGpu.WgslType::Vec2f, },
      { name: "start", ty: @TypeGpu.WgslType::Vec2f, },
      { name: "end", ty: @TypeGpu.WgslType::Vec2f, },
    ],
    ret=Some(join_input_ty()),
    body=@TypeGpu.Stmt::Block([
      ret(
        @TypeGpu.Expr::ObjectLit([
          ("c", v("c")),
          ("v", v("v")),
          ("d", v("d")),
          ("fw", v("fw")),
          ("cross", v("cross")),
          ("start", v("start")),
          ("end", v("end")),
        ]),
      ),
    ]),
  )
}

///|
/// Rotate a 2D vector counter-clockwise by 90 degrees: `vec2f(-v.y, v.x)`.
pub fn rot90ccw_fn() -> @TypeGpu.GpuFn {
  @TypeGpu.GpuFn::new(
    "rot90ccw",
    params=[{ name: "vec", ty: @TypeGpu.WgslType::Vec2f, }],
    ret=Some(@TypeGpu.WgslType::Vec2f),
    body=@TypeGpu.Stmt::Block([
      ret(call("vec2f", [neg(mem(v("vec"), "y")), mem(v("vec"), "x")])),
    ]),
  )
}

///|
/// Rotate a 2D vector clockwise by 90 degrees: `vec2f(v.y, -v.x)`.
pub fn rot90cw_fn() -> @TypeGpu.GpuFn {
  @TypeGpu.GpuFn::new(
    "rot90cw",
    params=[{ name: "vec", ty: @TypeGpu.WgslType::Vec2f, }],
    ret=Some(@TypeGpu.WgslType::Vec2f),
    body=@TypeGpu.Stmt::Block([
      ret(call("vec2f", [mem(v("vec"), "y"), neg(mem(v("vec"), "x"))])),
    ]),
  )
}

///|
/// Compute the 2D scalar cross product `a.x * b.y - a.y * b.x`.
pub fn cross2d_fn() -> @TypeGpu.GpuFn {
  @TypeGpu.GpuFn::new(
    "cross2d",
    params=[
      { name: "a", ty: @TypeGpu.WgslType::Vec2f, },
      { name: "b", ty: @TypeGpu.WgslType::Vec2f, },
    ],
    ret=Some(@TypeGpu.WgslType::F32),
    body=@TypeGpu.Stmt::Block([
      ret(
        sub(
          mul(mem(v("a"), "x"), mem(v("b"), "y")),
          mul(mem(v("a"), "y"), mem(v("b"), "x")),
        ),
      ),
    ]),
  )
}

///|
/// Compute the unit bisector vector along the counter-clockwise arc from `a` to `b`.
pub fn bisect_ccw_fn() -> @TypeGpu.GpuFn {
  let a = v("a")
  let b = v("b")
  @TypeGpu.GpuFn::new(
    "bisect_ccw",
    params=[
      { name: "a", ty: @TypeGpu.WgslType::Vec2f, },
      { name: "b", ty: @TypeGpu.WgslType::Vec2f, },
    ],
    ret=Some(@TypeGpu.WgslType::Vec2f),
    body=@TypeGpu.Stmt::Block([
      let_("sin_val", call("cross2d", [a, b])),
      let_(
        "sin_sign",
        call("select", [num("-1.0"), num("1.0"), ge(v("sin_val"), num("0.0"))]),
      ),
      let_("ortho_a", call("rot90ccw", [a])),
      let_("ortho_b", call("rot90cw", [b])),
      let_(
        "dir",
        call("select", [
          mul(add(a, b), v("sin_sign")),
          add(v("ortho_a"), v("ortho_b")),
          lt(call("dot", [a, b]), num("0.0")),
        ]),
      ),
      ret(call("normalize", [v("dir")])),
    ]),
    deps=[cross2d_fn(), rot90ccw_fn(), rot90cw_fn()],
  )
}

///|
/// Compute the miter intersection vector of two unit circle tangents at `a` and `b`.
pub fn miter_point_no_check_fn() -> @TypeGpu.GpuFn {
  @TypeGpu.GpuFn::new(
    "miter_point_no_check",
    params=[
      { name: "a", ty: @TypeGpu.WgslType::Vec2f, },
      { name: "b", ty: @TypeGpu.WgslType::Vec2f, },
    ],
    ret=Some(@TypeGpu.WgslType::Vec2f),
    body=@TypeGpu.Stmt::Block([
      let_("ab", add(v("a"), v("b"))),
      ret(mul(v("ab"), div(num("2.0"), call("dot", [v("ab"), v("ab")])))),
    ]),
  )
}

///|
/// Compute the normalized bisector `normalize(a + b)` for angles well under 180 deg.
pub fn bisect_no_check_fn() -> @TypeGpu.GpuFn {
  @TypeGpu.GpuFn::new(
    "bisect_no_check",
    params=[
      { name: "a", ty: @TypeGpu.WgslType::Vec2f, },
      { name: "b", ty: @TypeGpu.WgslType::Vec2f, },
    ],
    ret=Some(@TypeGpu.WgslType::Vec2f),
    body=@TypeGpu.Stmt::Block([ret(call("normalize", [add(v("a"), v("b"))]))]),
  )
}

///|
/// Approximate spherical linear interpolation between 2D unit vectors `a` and `b`.
pub fn slerp_approx_fn() -> @TypeGpu.GpuFn {
  let a = v("a")
  let b = v("b")
  let t = v("t")
  @TypeGpu.GpuFn::new(
    "slerp_approx",
    params=[
      { name: "a", ty: @TypeGpu.WgslType::Vec2f, },
      { name: "b", ty: @TypeGpu.WgslType::Vec2f, },
      { name: "t", ty: @TypeGpu.WgslType::F32, },
    ],
    ret=Some(@TypeGpu.WgslType::Vec2f),
    body=@TypeGpu.Stmt::Block([
      let_("mid", call("bisect_no_check", [a, b])),
      mut_("a_cur", call("vec2f", [a])),
      mut_("b_cur", call("vec2f", [v("mid")])),
      mut_("t_cur", mul(num("2.0"), t)),
      @TypeGpu.Stmt::If(
        gt(t, num("0.5")),
        @TypeGpu.Stmt::Block([
          @TypeGpu.Stmt::Assign(v("a_cur"), "=", call("vec2f", [v("mid")])),
          @TypeGpu.Stmt::Assign(v("b_cur"), "=", call("vec2f", [b])),
          @TypeGpu.Stmt::Assign(v("t_cur"), "-=", num("1.0")),
        ]),
        None,
      ),
      ret(
        call("normalize", [call("mix", [v("a_cur"), v("b_cur"), v("t_cur")])]),
      ),
    ]),
    deps=[bisect_no_check_fn()],
  )
}

///|
/// Intersect segments `(a1, a2)` and `(b1, b2)` returning `LineIntersection`.
pub fn intersect_lines_fn() -> @TypeGpu.GpuFn {
  let a = v("a")
  let b = v("b")
  let axb = v("axb")
  let t = v("t")
  @TypeGpu.GpuFn::new(
    "intersect_lines",
    params=[
      { name: "a1", ty: @TypeGpu.WgslType::Vec2f, },
      { name: "a2", ty: @TypeGpu.WgslType::Vec2f, },
      { name: "b1", ty: @TypeGpu.WgslType::Vec2f, },
      { name: "b2", ty: @TypeGpu.WgslType::Vec2f, },
    ],
    ret=Some(line_intersection_ty()),
    body=@TypeGpu.Stmt::Block([
      let_("a", sub(v("a2"), v("a1"))),
      let_("b", sub(v("b2"), v("b1"))),
      let_("axb", call("cross2d", [a, b])),
      let_("ab_vec", sub(v("b1"), v("a1"))),
      let_("t", div(call("cross2d", [v("ab_vec"), b]), axb)),
      ret(
        @TypeGpu.Expr::ObjectLit([
          (
            "valid",
            land(
              neq(axb, num("0.0")),
              land(ge(t, num("0.0")), le(t, num("1.0"))),
            ),
          ),
          ("t", t),
          ("point", add(v("a1"), mul(a, t))),
        ]),
      ),
    ]),
    deps=[cross2d_fn()],
  )
}

///|
/// Compute left and right external tangent normals for two circles separated
/// by `distance` with radii `r1` and `r2`.
pub fn external_normals_fn() -> @TypeGpu.GpuFn {
  let dist = v("distance")
  let d2i = v("dist2_inv")
  let cml = v("cos_mul_len")
  let cdl = v("cos_div_len")
  let sdl = v("sin_div_len")
  let a = v("a")
  let b = v("b")
  let c = v("c")
  let d = v("d")
  @TypeGpu.GpuFn::new(
    "external_normals",
    params=[
      { name: "distance", ty: @TypeGpu.WgslType::Vec2f, },
      { name: "r1", ty: @TypeGpu.WgslType::F32, },
      { name: "r2", ty: @TypeGpu.WgslType::F32, },
    ],
    ret=Some(external_normals_ty()),
    body=@TypeGpu.Stmt::Block([
      let_("dist2_inv", div(num("1.0"), call("dot", [dist, dist]))),
      let_("cos_mul_len", sub(v("r1"), v("r2"))),
      let_("cos_div_len", mul(cml, d2i)),
      let_(
        "sin_div_len",
        call("sqrt", [
          mul(call("max", [num("0.0"), sub(num("1.0"), mul(cml, cdl))]), d2i),
        ]),
      ),
      let_("a", mul(mem(dist, "x"), cdl)),
      let_("b", mul(mem(dist, "y"), sdl)),
      let_("c", mul(mem(dist, "x"), sdl)),
      let_("d", mul(mem(dist, "y"), cdl)),
      let_("n_l", call("vec2f", [sub(a, b), add(c, d)])),
      let_("n_r", call("vec2f", [add(a, b), add(neg(c), d)])),
      ret(@TypeGpu.Expr::ObjectLit([("n_l", v("n_l")), ("n_r", v("n_r"))])),
    ]),
  )
}

///|
/// Resolve miter vs join flags at the control point joining segments `ab` and `bc`.
pub fn solve_join_fn() -> @TypeGpu.GpuFn {
  let limit = num("0.99")
  let ab = v("ab")
  let bc = v("bc")
  let e_ab = v("e_ab")
  let e_bc = v("e_bc")
  let u_l = v("under_limit_l")
  let u_r = v("under_limit_r")
  let hp = v("is_hairpin")
  let tc_l = v("too_close_l")
  let tc_r = v("too_close_r")
  let sj_l = v("should_join_l")
  let sj_r = v("should_join_r")
  let not_cap = lnot(v("is_cap"))
  @TypeGpu.GpuFn::new(
    "solve_join",
    params=[
      { name: "ab", ty: @TypeGpu.WgslType::Vec2f, },
      { name: "bc", ty: @TypeGpu.WgslType::Vec2f, },
      { name: "e_ab", ty: external_normals_ty(), },
      { name: "e_bc", ty: external_normals_ty(), },
      { name: "join_limit", ty: @TypeGpu.WgslType::F32, },
      { name: "is_cap", ty: @TypeGpu.WgslType::Bool, },
    ],
    ret=Some(join_result_ty()),
    body=@TypeGpu.Stmt::Block([
      let_(
        "under_limit_l",
        lt(call("dot", [mem(e_ab, "n_l"), bc]), v("join_limit")),
      ),
      let_(
        "under_limit_r",
        lt(call("dot", [mem(e_ab, "n_r"), bc]), v("join_limit")),
      ),
      let_(
        "is_hairpin",
        lor(
          land(lt(call("dot", [ab, bc]), num("0.0")), eq(u_l, u_r)),
          lt(
            call("dot", [call("normalize", [ab]), call("normalize", [bc])]),
            neg(limit),
          ),
        ),
      ),
      let_(
        "too_close_l",
        gt(call("dot", [mem(e_ab, "n_l"), mem(e_bc, "n_l")]), limit),
      ),
      let_(
        "too_close_r",
        gt(call("dot", [mem(e_ab, "n_r"), mem(e_bc, "n_r")]), limit),
      ),
      let_("should_join_l", lor(hp, land(u_l, lnot(tc_l)))),
      let_("should_join_r", lor(hp, land(u_r, lnot(tc_r)))),
      let_(
        "d_l_miter",
        call("miter_point_no_check", [mem(e_ab, "n_l"), mem(e_bc, "n_l")]),
      ),
      let_(
        "d_r_miter",
        call("miter_point_no_check", [mem(e_bc, "n_r"), mem(e_ab, "n_r")]),
      ),
      let_(
        "d_l",
        call("select", [
          mem(e_bc, "n_l"),
          v("d_l_miter"),
          land(not_cap, lnot(sj_l)),
        ]),
      ),
      let_(
        "d_r",
        call("select", [
          mem(e_bc, "n_r"),
          v("d_r_miter"),
          land(not_cap, lnot(sj_r)),
        ]),
      ),
      ret(
        @TypeGpu.Expr::ObjectLit([
          ("d_l", v("d_l")),
          ("d_r", v("d_r")),
          ("should_join_l", sj_l),
          ("should_join_r", sj_r),
          ("is_hairpin", hp),
        ]),
      ),
    ]),
    deps=[miter_point_no_check_fn()],
  )
}

///|
/// Line join geometry style supported by `polyline_vertex_fn`.
#derive(Eq, Debug)
pub(all) enum JoinStyle {
  Bevel
  Miter
  Round
}

///|
/// Line end-cap geometry style supported by `line_vertex_fn` and `polyline_vertex_fn`.
#derive(Eq, Debug)
pub(all) enum CapStyle {
  Butt
  Square
  Arrow
  Triangle
  Wedge
  Round
}

///|
/// Bevel join vertex generator (`(join, join_vertex_index, max_join_count) -> vec2f`).
pub fn join_bevel_fn() -> @TypeGpu.GpuFn {
  let join = v("join")
  let jvi = v("join_vertex_index")
  let mjc = v("max_join_count")
  let c = mem(join, "c")
  @TypeGpu.GpuFn::new(
    "join_bevel",
    params=[
      { name: "join", ty: join_input_ty(), },
      { name: "join_vertex_index", ty: @TypeGpu.WgslType::U32, },
      { name: "max_join_count", ty: @TypeGpu.WgslType::U32, },
    ],
    ret=Some(@TypeGpu.WgslType::Vec2f),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::If(
        eq(jvi, num("0u")),
        @TypeGpu.Stmt::Block([ret(call("vec2f", [mem(join, "v")]))]),
        None,
      ),
      let_("t", div(call("f32", [jvi]), call("f32", [mjc]))),
      let_(
        "dir",
        call("mix", [
          mem(join, "d"),
          mul(add(mem(join, "start"), mem(join, "end")), num("0.5")),
          v("t"),
        ]),
      ),
      ret(add(mem(c, "position"), mul(v("dir"), mem(c, "radius")))),
    ]),
  )
}

///|
fn miter_point_bisector_when_cw_fn() -> @TypeGpu.GpuFn {
  let a = v("a")
  let b = v("b")
  @TypeGpu.GpuFn::new(
    "miter_point_bisector_when_cw",
    params=[
      { name: "a", ty: @TypeGpu.WgslType::Vec2f, },
      { name: "b", ty: @TypeGpu.WgslType::Vec2f, },
    ],
    ret=Some(@TypeGpu.WgslType::Vec2f),
    body=@TypeGpu.Stmt::Block([
      let_("sin_val", call("cross2d", [a, b])),
      @TypeGpu.Stmt::If(
        le(v("sin_val"), num("0.0")),
        @TypeGpu.Stmt::Block([ret(call("bisect_ccw", [a, b]))]),
        None,
      ),
      ret(call("miter_point_no_check", [a, b])),
    ]),
    deps=[cross2d_fn(), bisect_ccw_fn(), miter_point_no_check_fn()],
  )
}

///|
fn miter_point_fn() -> @TypeGpu.GpuFn {
  let a = v("a")
  let b = v("b")
  @TypeGpu.GpuFn::new(
    "miter_point",
    params=[
      { name: "a", ty: @TypeGpu.WgslType::Vec2f, },
      { name: "b", ty: @TypeGpu.WgslType::Vec2f, },
    ],
    ret=Some(@TypeGpu.WgslType::Vec2f),
    body=@TypeGpu.Stmt::Block([
      let_("sin_val", call("cross2d", [a, b])),
      let_("b2", call("dot", [b, b])),
      let_("cos_val", call("dot", [a, b])),
      let_("diff", sub(v("b2"), v("cos_val"))),
      let_("t", div(v("diff"), v("sin_val"))),
      ret(add(a, mul(call("rot90ccw", [a]), v("t")))),
    ]),
    deps=[cross2d_fn(), rot90ccw_fn()],
  )
}

///|
fn miter_limit_fn() -> @TypeGpu.GpuFn {
  let m = v("miter")
  let lr = v("limit_ratio")
  let m2 = v("m2")
  let l2 = v("l2")
  @TypeGpu.GpuFn::new(
    "miter_limit",
    params=[
      { name: "miter", ty: @TypeGpu.WgslType::Vec2f, },
      { name: "limit_ratio", ty: @TypeGpu.WgslType::F32, },
    ],
    ret=Some(@TypeGpu.WgslType::Vec2f),
    body=@TypeGpu.Stmt::Block([
      let_("m2", call("dot", [m, m])),
      let_("l2", mul(lr, lr)),
      @TypeGpu.Stmt::If(
        gt(m2, l2),
        @TypeGpu.Stmt::Block([
          ret(
            mul(
              call("normalize", [m]),
              add(
                div(
                  mul(sub(lr, num("1.0")), sub(l2, num("1.0"))),
                  sub(m2, num("1.0")),
                ),
                num("1.0"),
              ),
            ),
          ),
        ]),
        None,
      ),
      ret(call("vec2f", [m])),
    ]),
  )
}

///|
/// Miter join vertex generator parameterized by `limit` (default `2.0`,
/// overridable via external `"miter_join_limit"`).
pub fn join_miter_fn(limit~ : Double = 2.0) -> @TypeGpu.GpuFn {
  let join = v("join")
  let jvi = v("join_vertex_index")
  let c = mem(join, "c")
  @TypeGpu.GpuFn::new(
    "join_miter",
    params=[
      { name: "join", ty: join_input_ty(), },
      { name: "join_vertex_index", ty: @TypeGpu.WgslType::U32, },
      { name: "max_join_count", ty: @TypeGpu.WgslType::U32, },
    ],
    ret=Some(@TypeGpu.WgslType::Vec2f),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::If(
        eq(jvi, num("0u")),
        @TypeGpu.Stmt::Block([ret(call("vec2f", [mem(join, "v")]))]),
        None,
      ),
      let_(
        "miter_v",
        call("miter_limit", [
          call("miter_point_bisector_when_cw", [
            mem(join, "start"),
            mem(join, "end"),
          ]),
          v("miter_join_limit"),
        ]),
      ),
      let_(
        "dir",
        call("select", [
          call("miter_point", [mem(join, "d"), v("miter_v")]),
          v("miter_v"),
          gt(jvi, num("1u")),
        ]),
      ),
      ret(add(mem(c, "position"), mul(v("dir"), mem(c, "radius")))),
    ]),
    externals={ "miter_join_limit": @TypeGpu.External::F64(limit) },
    deps=[miter_point_bisector_when_cw_fn(), miter_point_fn(), miter_limit_fn()],
  )
}

///|
/// Round join/cap vertex generator (`(join, join_vertex_index, max_join_count) -> vec2f`).
pub fn join_round_fn() -> @TypeGpu.GpuFn {
  let join = v("join")
  let jvi = v("join_vertex_index")
  let mjc = v("max_join_count")
  let c = mem(join, "c")
  @TypeGpu.GpuFn::new(
    "join_round",
    params=[
      { name: "join", ty: join_input_ty(), },
      { name: "join_vertex_index", ty: @TypeGpu.WgslType::U32, },
      { name: "max_join_count", ty: @TypeGpu.WgslType::U32, },
    ],
    ret=Some(@TypeGpu.WgslType::Vec2f),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::If(
        eq(jvi, num("0u")),
        @TypeGpu.Stmt::Block([ret(call("vec2f", [mem(join, "v")]))]),
        None,
      ),
      let_(
        "dir",
        call("slerp_approx", [
          mem(join, "d"),
          call("bisect_ccw", [mem(join, "start"), mem(join, "end")]),
          div(call("f32", [jvi]), call("f32", [mjc])),
        ]),
      ),
      ret(add(mem(c, "position"), mul(v("dir"), mem(c, "radius")))),
    ]),
    deps=[slerp_approx_fn(), bisect_ccw_fn()],
  )
}

///|
/// Flat butt end-cap vertex generator.
pub fn cap_butt_fn() -> @TypeGpu.GpuFn {
  let join = v("join")
  let c = mem(join, "c")
  @TypeGpu.GpuFn::new(
    "cap_butt",
    params=[
      { name: "join", ty: join_input_ty(), },
      { name: "join_vertex_index", ty: @TypeGpu.WgslType::U32, },
      { name: "max_join_count", ty: @TypeGpu.WgslType::U32, },
    ],
    ret=Some(@TypeGpu.WgslType::Vec2f),
    body=@TypeGpu.Stmt::Block([
      ret(add(mem(c, "position"), mul(mem(join, "cross"), mem(c, "radius")))),
    ]),
  )
}

///|
/// Square end-cap vertex generator extending forward by half-width `C.radius`.
pub fn cap_square_fn() -> @TypeGpu.GpuFn {
  let join = v("join")
  let jvi = v("join_vertex_index")
  let c = mem(join, "c")
  @TypeGpu.GpuFn::new(
    "cap_square",
    params=[
      { name: "join", ty: join_input_ty(), },
      { name: "join_vertex_index", ty: @TypeGpu.WgslType::U32, },
      { name: "max_join_count", ty: @TypeGpu.WgslType::U32, },
    ],
    ret=Some(@TypeGpu.WgslType::Vec2f),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::If(
        eq(jvi, num("0u")),
        @TypeGpu.Stmt::Block([ret(call("vec2f", [mem(join, "v")]))]),
        None,
      ),
      ret(
        add(
          mem(c, "position"),
          mul(
            call("select", [
              add(mem(join, "fw"), mem(join, "cross")),
              mem(join, "fw"),
              gt(jvi, num("1u")),
            ]),
            mem(c, "radius"),
          ),
        ),
      ),
    ]),
  )
}

///|
/// Arrow end-cap vertex generator with comptime/slot-overridable geometry.
pub fn cap_arrow_fn(
  length~ : Double = 7.5,
  width~ : Double = 1.5,
  slant~ : Double = 0.8,
) -> @TypeGpu.GpuFn {
  let join = v("join")
  let jvi = v("join_vertex_index")
  let c = mem(join, "c")
  @TypeGpu.GpuFn::new(
    "cap_arrow",
    params=[
      { name: "join", ty: join_input_ty(), },
      { name: "join_vertex_index", ty: @TypeGpu.WgslType::U32, },
      { name: "max_join_count", ty: @TypeGpu.WgslType::U32, },
    ],
    ret=Some(@TypeGpu.WgslType::Vec2f),
    body=@TypeGpu.Stmt::Block([
      let_(
        "v0",
        sub(mem(join, "cross"), mul(mem(join, "fw"), v("arrow_length"))),
      ),
      let_(
        "v1",
        add(
          v("v0"),
          mul(
            sub(mem(join, "cross"), mul(mem(join, "fw"), v("arrow_slant"))),
            v("arrow_width"),
          ),
        ),
      ),
      @TypeGpu.Stmt::If(
        eq(jvi, num("0u")),
        @TypeGpu.Stmt::Block([
          ret(add(mem(c, "position"), mul(v("v0"), mem(c, "radius")))),
        ]),
        None,
      ),
      @TypeGpu.Stmt::If(
        eq(jvi, num("1u")),
        @TypeGpu.Stmt::Block([
          ret(add(mem(c, "position"), mul(v("v1"), mem(c, "radius")))),
        ]),
        None,
      ),
      ret(call("vec2f", [mem(c, "position")])),
    ]),
    externals={
      "arrow_length": @TypeGpu.External::F64(length),
      "arrow_width": @TypeGpu.External::F64(width),
      "arrow_slant": @TypeGpu.External::F64(slant),
    },
  )
}

///|
/// Triangular pointed end-cap vertex generator.
pub fn cap_triangle_fn() -> @TypeGpu.GpuFn {
  let join = v("join")
  let jvi = v("join_vertex_index")
  let c = mem(join, "c")
  @TypeGpu.GpuFn::new(
    "cap_triangle",
    params=[
      { name: "join", ty: join_input_ty(), },
      { name: "join_vertex_index", ty: @TypeGpu.WgslType::U32, },
      { name: "max_join_count", ty: @TypeGpu.WgslType::U32, },
    ],
    ret=Some(@TypeGpu.WgslType::Vec2f),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::If(
        eq(jvi, num("0u")),
        @TypeGpu.Stmt::Block([ret(call("vec2f", [mem(join, "v")]))]),
        None,
      ),
      ret(add(mem(c, "position"), mul(mem(join, "fw"), mem(c, "radius")))),
    ]),
  )
}

///|
/// Inverted wedge end-cap vertex generator.
pub fn cap_wedge_fn() -> @TypeGpu.GpuFn {
  let join = v("join")
  let jvi = v("join_vertex_index")
  let c = mem(join, "c")
  @TypeGpu.GpuFn::new(
    "cap_wedge",
    params=[
      { name: "join", ty: join_input_ty(), },
      { name: "join_vertex_index", ty: @TypeGpu.WgslType::U32, },
      { name: "max_join_count", ty: @TypeGpu.WgslType::U32, },
    ],
    ret=Some(@TypeGpu.WgslType::Vec2f),
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::If(
        eq(jvi, num("0u")),
        @TypeGpu.Stmt::Block([ret(call("vec2f", [mem(join, "v")]))]),
        None,
      ),
      ret(
        add(
          mem(c, "position"),
          mul(add(mem(join, "fw"), mem(join, "cross")), mem(c, "radius")),
        ),
      ),
    ]),
  )
}

///|
/// Return the `GpuFn` implementing `style : JoinStyle`.
pub fn join_fn_for(style : JoinStyle) -> @TypeGpu.GpuFn {
  match style {
    Bevel => join_bevel_fn()
    Miter => join_miter_fn()
    Round => join_round_fn()
  }
}

///|
/// Return the `GpuFn` implementing `style : CapStyle`.
pub fn cap_fn_for(style : CapStyle) -> @TypeGpu.GpuFn {
  match style {
    Butt => cap_butt_fn()
    Square => cap_square_fn()
    Arrow => cap_arrow_fn()
    Triangle => cap_triangle_fn()
    Wedge => cap_wedge_fn()
    Round => join_round_fn()
  }
}

///|
fn find_join_or_cap_dep(wgsl_name : String) -> @TypeGpu.GpuFn? {
  let candidates = [
    join_bevel_fn(),
    join_miter_fn(),
    join_round_fn(),
    cap_butt_fn(),
    cap_square_fn(),
    cap_arrow_fn(),
    cap_triangle_fn(),
    cap_wedge_fn(),
  ]
  for f in candidates {
    if f.name == wgsl_name {
      return Some(f)
    }
  }
  None
}

///|
fn push_unique_dep(deps : Array[@TypeGpu.GpuFn], f : @TypeGpu.GpuFn) -> Unit {
  for d in deps {
    if d.name == f.name {
      return
    }
  }
  deps.push(f)
}

///|
fn ext_map_from(
  pairs : ArrayView[(String, @TypeGpu.External)],
) -> Map[String, @TypeGpu.External] {
  let out : Map[String, @TypeGpu.External] = Map([], capacity=pairs.length())
  for pair in pairs {
    out[pair.0] = pair.1
  }
  out
}

///|
/// Triangulation index buffer generator for one line segment with
/// `join_triangle_count` cap/join triangles per corner.
pub fn line_segment_indices(join_triangle_count : Int32) -> Array[UInt32] {
  let indices : Array[UInt32] = [0U, 5U, 2U, 0U, 3U, 1U, 1U, 3U, 4U, 1U, 5U, 0U]
  if join_triangle_count > 0 {
    for i in 0..<join_triangle_count {
      for j in 0..<4 {
        let vi = (i * 4 + j + 6).reinterpret_as_uint()
        let end_v = if j < 2 { 0U } else { 1U }
        let a = if j % 2 == 0 { end_v } else { vi - 4U }
        let b = if j % 2 == 0 { vi - 4U } else { end_v }
        indices.push(vi)
        indices.push(a)
        indices.push(b)
      }
    }
  }
  indices
}

///|
/// Wireframe line-list index buffer generator matching `line_segment_indices`.
pub fn line_segment_wireframe_indices(
  join_triangle_count : Int32,
) -> Array[UInt32] {
  let out : Array[UInt32] = [
    0U, 1U, 0U, 2U, 0U, 3U, 0U, 5U, 1U, 3U, 1U, 4U, 1U, 5U, 2U, 5U, 3U, 4U,
  ]
  if join_triangle_count > 0 {
    for i in 0..<join_triangle_count {
      for j in 0..<4 {
        let vi = (i * 4 + j + 6).reinterpret_as_uint()
        let end_v = if j < 2 { 0U } else { 1U }
        let a = if j % 2 == 0 { end_v } else { vi - 4U }
        let b = if j % 2 == 0 { vi - 4U } else { end_v }
        out.push(vi)
        out.push(a)
        out.push(vi)
        out.push(b)
      }
    }
  }
  out
}

///|
/// Variable-width single-segment line vertex shader generator parameterized via
/// `@TypeGpu.Slot` / `ExternalSlot` for `start_cap_fn` and `end_cap_fn`.
pub fn line_vertex_fn(
  start_cap~ : CapStyle = Round,
  end_cap~ : CapStyle = Round,
  start_cap_slot? : @TypeGpu.Slot[@TypeGpu.External],
  end_cap_slot? : @TypeGpu.Slot[@TypeGpu.External],
) -> @TypeGpu.GpuFn {
  let a = v("a")
  let b = v("b")
  let vi = v("vertex_index")
  let mjc = v("max_join_count")
  let ab = v("ab")
  let rad_ab_d = v("radius_ab_delta")
  let e_ab = v("e_ab")
  let d2 = v("d2")
  let d3 = v("d3")
  let d4 = v("d4")
  let d5 = v("d5")
  let v2 = v("v2")
  let v3 = v("v3")
  let v4 = v("v4")
  let v5 = v("v5")
  let core_idx = v("core_vertex_index")
  let join_idx = v("join_vertex_index")
  let norm_ab = v("norm_ab")
  let norm_ba = v("norm_ba")
  let cross_l = v("cross_l")
  let cross_r = v("cross_r")
  let join = v("join")

  let start_default = cap_fn_for(start_cap)
  let end_default = cap_fn_for(end_cap)
  let slot_specs : Array[@TypeGpu.ExternalSlot] = [
    match start_cap_slot {
      Some(s) => @TypeGpu.ExternalSlot::FromSlot("start_cap_fn", s)
      None =>
        @TypeGpu.ExternalSlot::Fixed(
          "start_cap_fn",
          @TypeGpu.External::FnRef(start_default.name),
        )
    },
    match end_cap_slot {
      Some(s) => @TypeGpu.ExternalSlot::FromSlot("end_cap_fn", s)
      None =>
        @TypeGpu.ExternalSlot::Fixed(
          "end_cap_fn",
          @TypeGpu.External::FnRef(end_default.name),
        )
    },
  ]
  let resolved = @TypeGpu.resolve_external_slots(slot_specs[:])
  let deps : Array[@TypeGpu.GpuFn] = [
    external_normals_fn(),
    rot90ccw_fn(),
    rot90cw_fn(),
    make_join_input_fn(),
    start_default,
  ]
  push_unique_dep(deps, end_default)
  for pair in resolved {
    match pair.1 {
      @TypeGpu.External::FnRef(fn_name) =>
        match find_join_or_cap_dep(fn_name) {
          Some(f) => push_unique_dep(deps, f)
          None => ()
        }
      _ => ()
    }
  }

  @TypeGpu.GpuFn::new(
    "line_variable_width",
    params=[
      { name: "a", ty: line_control_point_ty(), },
      { name: "b", ty: line_control_point_ty(), },
      { name: "vertex_index", ty: @TypeGpu.WgslType::U32, },
      { name: "max_join_count", ty: @TypeGpu.WgslType::U32, },
    ],
    ret=Some(line_segment_output_ty()),
    body=@TypeGpu.Stmt::Block([
      let_("ab", sub(mem(b, "position"), mem(a, "position"))),
      let_("radius_ab_delta", sub(mem(a, "radius"), mem(b, "radius"))),
      @TypeGpu.Stmt::If(
        le(call("dot", [ab, ab]), mul(rad_ab_d, rad_ab_d)),
        @TypeGpu.Stmt::Block([
          ret(
            @TypeGpu.Expr::ObjectLit([
              ("vertex_position", call("vec2f", [num("0.0"), num("0.0")])),
              ("w", num("1.0")),
            ]),
          ),
        ]),
        None,
      ),
      let_(
        "e_ab",
        call("external_normals", [ab, mem(a, "radius"), mem(b, "radius")]),
      ),
      let_("d2", mem(e_ab, "n_l")),
      let_("d3", mem(e_ab, "n_r")),
      let_("d4", mem(e_ab, "n_r")),
      let_("d5", mem(e_ab, "n_l")),
      let_("v2", add(mem(a, "position"), mul(d2, mem(a, "radius")))),
      let_("v3", add(mem(a, "position"), mul(d3, mem(a, "radius")))),
      let_("v4", add(mem(b, "position"), mul(d4, mem(b, "radius")))),
      let_("v5", add(mem(b, "position"), mul(d5, mem(b, "radius")))),
      @TypeGpu.Stmt::If(
        eq(vi, num("0u")),
        @TypeGpu.Stmt::Block([
          ret(
            @TypeGpu.Expr::ObjectLit([
              ("vertex_position", mem(a, "position")),
              ("w", div(num("1.0"), mem(a, "radius"))),
            ]),
          ),
        ]),
        None,
      ),
      @TypeGpu.Stmt::If(
        eq(vi, num("1u")),
        @TypeGpu.Stmt::Block([
          ret(
            @TypeGpu.Expr::ObjectLit([
              ("vertex_position", mem(b, "position")),
              ("w", div(num("1.0"), mem(b, "radius"))),
            ]),
          ),
        ]),
        None,
      ),
      let_("core_vertex_index", band(sub(vi, num("2u")), num("3u"))),
      let_("join_vertex_index", shr(sub(vi, num("2u")), num("2u"))),
      let_("norm_ab", call("normalize", [ab])),
      let_("norm_ba", neg(norm_ab)),
      let_("cross_l", call("rot90ccw", [norm_ab])),
      let_("cross_r", call("rot90cw", [norm_ab])),
      mut_(
        "join",
        call("make_join_input", [a, v2, d2, norm_ba, cross_l, d2, d3]),
      ),
      @TypeGpu.Stmt::If(
        eq(core_idx, num("0u")),
        @TypeGpu.Stmt::Block([]),
        Some(
          @TypeGpu.Stmt::If(
            eq(core_idx, num("1u")),
            @TypeGpu.Stmt::Block([
              @TypeGpu.Stmt::Assign(
                join,
                "=",
                call("make_join_input", [a, v3, d3, norm_ba, cross_r, d2, d3]),
              ),
            ]),
            Some(
              @TypeGpu.Stmt::If(
                eq(core_idx, num("2u")),
                @TypeGpu.Stmt::Block([
                  @TypeGpu.Stmt::Assign(
                    join,
                    "=",
                    call("make_join_input", [
                      b, v4, d4, norm_ab, cross_r, d4, d5,
                    ]),
                  ),
                ]),
                Some(
                  @TypeGpu.Stmt::Block([
                    @TypeGpu.Stmt::Assign(
                      join,
                      "=",
                      call("make_join_input", [
                        b, v5, d5, norm_ab, cross_l, d4, d5,
                      ]),
                    ),
                  ]),
                ),
              ),
            ),
          ),
        ),
      ),
      mut_("vertex_position", call("vec2f", [mem(join, "v")])),
      @TypeGpu.Stmt::If(
        lt(core_idx, num("2u")),
        @TypeGpu.Stmt::Block([
          @TypeGpu.Stmt::Assign(
            v("vertex_position"),
            "=",
            call("start_cap_fn", [join, join_idx, mjc]),
          ),
        ]),
        Some(
          @TypeGpu.Stmt::Block([
            @TypeGpu.Stmt::Assign(
              v("vertex_position"),
              "=",
              call("end_cap_fn", [join, join_idx, mjc]),
            ),
          ]),
        ),
      ),
      let_(
        "w",
        call("select", [
          div(num("1.0"), mem(a, "radius")),
          div(num("1.0"), mem(b, "radius")),
          ge(core_idx, num("2u")),
        ]),
      ),
      ret(
        @TypeGpu.Expr::ObjectLit([
          ("vertex_position", v("vertex_position")),
          ("w", v("w")),
        ]),
      ),
    ]),
    externals=ext_map_from(resolved[:]),
    deps=deps[:],
  )
}

///|
/// Variable-width polyline vertex shader generator (`A, B, C, D` stencil)
/// parameterized via `@TypeGpu.Slot` / `ExternalSlot` for joins and caps.
pub fn polyline_vertex_fn(
  join_style~ : JoinStyle = Round,
  start_cap~ : CapStyle = Round,
  end_cap~ : CapStyle = Round,
  join_slot? : @TypeGpu.Slot[@TypeGpu.External],
  start_cap_slot? : @TypeGpu.Slot[@TypeGpu.External],
  end_cap_slot? : @TypeGpu.Slot[@TypeGpu.External],
) -> @TypeGpu.GpuFn {
  let a = v("a")
  let b = v("b")
  let c = v("c")
  let d = v("d")
  let vi = v("vertex_index")
  let mjc = v("max_join_count")
  let ab = v("ab")
  let bc = v("bc")
  let dc = v("dc")
  let cb = v("cb")
  let rab_d = v("radius_ab_delta")
  let rbc_d = v("radius_bc_delta")
  let rcd_d = v("radius_cd_delta")
  let is_cap_b = v("is_cap_b")
  let is_cap_c = v("is_cap_c")
  let e_ab = v("e_ab")
  let e_bc = v("e_bc")
  let e_cb = v("e_cb")
  let e_dc = v("e_dc")
  let join_b = v("join_b")
  let join_c = v("join_c")
  let d2 = v("d2")
  let d3 = v("d3")
  let d4 = v("d4")
  let d5 = v("d5")
  let v2o = v("v2_orig")
  let v3o = v("v3_orig")
  let v4o = v("v4_orig")
  let v5o = v("v5_orig")
  let lim_l = v("lim_l")
  let lim_r = v("lim_r")
  let v2 = v("v2")
  let v3 = v("v3")
  let v4 = v("v4")
  let v5 = v("v5")
  let core_idx = v("core_vertex_index")
  let join_idx = v("join_vertex_index")
  let is_cap = v("is_cap")
  let should_join = v("should_join")
  let norm_bc = v("norm_bc")
  let norm_cb = v("norm_cb")
  let cross_l = v("cross_l")
  let cross_r = v("cross_r")
  let join = v("join")

  let join_default = join_fn_for(join_style)
  let start_default = cap_fn_for(start_cap)
  let end_default = cap_fn_for(end_cap)
  let slot_specs : Array[@TypeGpu.ExternalSlot] = [
    match join_slot {
      Some(s) => @TypeGpu.ExternalSlot::FromSlot("join_fn", s)
      None =>
        @TypeGpu.ExternalSlot::Fixed(
          "join_fn",
          @TypeGpu.External::FnRef(join_default.name),
        )
    },
    match start_cap_slot {
      Some(s) => @TypeGpu.ExternalSlot::FromSlot("start_cap_fn", s)
      None =>
        @TypeGpu.ExternalSlot::Fixed(
          "start_cap_fn",
          @TypeGpu.External::FnRef(start_default.name),
        )
    },
    match end_cap_slot {
      Some(s) => @TypeGpu.ExternalSlot::FromSlot("end_cap_fn", s)
      None =>
        @TypeGpu.ExternalSlot::Fixed(
          "end_cap_fn",
          @TypeGpu.External::FnRef(end_default.name),
        )
    },
  ]
  let resolved = @TypeGpu.resolve_external_slots(slot_specs[:])
  let deps : Array[@TypeGpu.GpuFn] = [
    external_normals_fn(),
    solve_join_fn(),
    intersect_lines_fn(),
    rot90ccw_fn(),
    rot90cw_fn(),
    make_join_input_fn(),
    join_default,
  ]
  push_unique_dep(deps, start_default)
  push_unique_dep(deps, end_default)
  for pair in resolved {
    match pair.1 {
      @TypeGpu.External::FnRef(fn_name) =>
        match find_join_or_cap_dep(fn_name) {
          Some(f) => push_unique_dep(deps, f)
          None => ()
        }
      _ => ()
    }
  }

  let make_ext_normals = @TypeGpu.GpuFn::new(
    "make_external_normals",
    params=[
      { name: "n_l", ty: @TypeGpu.WgslType::Vec2f, },
      { name: "n_r", ty: @TypeGpu.WgslType::Vec2f, },
    ],
    ret=Some(external_normals_ty()),
    body=@TypeGpu.Stmt::Block([
      ret(@TypeGpu.Expr::ObjectLit([("n_l", v("n_l")), ("n_r", v("n_r"))])),
    ]),
  )
  push_unique_dep(deps, make_ext_normals)

  @TypeGpu.GpuFn::new(
    "polyline_variable_width",
    params=[
      { name: "a", ty: line_control_point_ty(), },
      { name: "b", ty: line_control_point_ty(), },
      { name: "c", ty: line_control_point_ty(), },
      { name: "d", ty: line_control_point_ty(), },
      { name: "vertex_index", ty: @TypeGpu.WgslType::U32, },
      { name: "max_join_count", ty: @TypeGpu.WgslType::U32, },
    ],
    ret=Some(line_segment_output_ty()),
    body=@TypeGpu.Stmt::Block([
      let_("ab", sub(mem(b, "position"), mem(a, "position"))),
      let_("bc", sub(mem(c, "position"), mem(b, "position"))),
      let_("dc", sub(mem(c, "position"), mem(d, "position"))),
      let_("cb", neg(bc)),
      let_("radius_ab_delta", sub(mem(a, "radius"), mem(b, "radius"))),
      let_("radius_bc_delta", sub(mem(b, "radius"), mem(c, "radius"))),
      let_("radius_cd_delta", sub(mem(c, "radius"), mem(d, "radius"))),
      @TypeGpu.Stmt::If(
        le(call("dot", [bc, bc]), mul(rbc_d, rbc_d)),
        @TypeGpu.Stmt::Block([
          ret(
            @TypeGpu.Expr::ObjectLit([
              ("vertex_position", call("vec2f", [num("0.0"), num("0.0")])),
              ("w", num("1.0")),
            ]),
          ),
        ]),
        None,
      ),
      let_("is_cap_b", le(call("dot", [ab, ab]), mul(rab_d, rab_d))),
      let_("is_cap_c", le(call("dot", [dc, dc]), mul(rcd_d, rcd_d))),
      let_(
        "e_ab",
        call("external_normals", [ab, mem(a, "radius"), mem(b, "radius")]),
      ),
      let_(
        "e_bc",
        call("external_normals", [bc, mem(b, "radius"), mem(c, "radius")]),
      ),
      let_(
        "e_cb",
        call("make_external_normals", [mem(e_bc, "n_r"), mem(e_bc, "n_l")]),
      ),
      let_(
        "e_dc",
        call("external_normals", [dc, mem(d, "radius"), mem(c, "radius")]),
      ),
      let_("join_limit", call("dot", [mem(e_bc, "n_l"), bc])),
      let_(
        "join_b",
        call("solve_join", [ab, bc, e_ab, e_bc, v("join_limit"), is_cap_b]),
      ),
      let_(
        "join_c",
        call("solve_join", [dc, cb, e_dc, e_cb, neg(v("join_limit")), is_cap_c]),
      ),
      let_("d2", mem(join_b, "d_l")),
      let_("d3", mem(join_b, "d_r")),
      let_("d4", mem(join_c, "d_l")),
      let_("d5", mem(join_c, "d_r")),
      let_("v2_orig", add(mem(b, "position"), mul(d2, mem(b, "radius")))),
      let_("v3_orig", add(mem(b, "position"), mul(d3, mem(b, "radius")))),
      let_("v4_orig", add(mem(c, "position"), mul(d4, mem(c, "radius")))),
      let_("v5_orig", add(mem(c, "position"), mul(d5, mem(c, "radius")))),
      let_(
        "lim_l",
        call("intersect_lines", [
          mem(b, "position"),
          v2o,
          mem(c, "position"),
          v5o,
        ]),
      ),
      let_(
        "lim_r",
        call("intersect_lines", [
          mem(b, "position"),
          v3o,
          mem(c, "position"),
          v4o,
        ]),
      ),
      let_(
        "v2",
        call("select", [v2o, mem(lim_l, "point"), mem(lim_l, "valid")]),
      ),
      let_(
        "v5",
        call("select", [v5o, mem(lim_l, "point"), mem(lim_l, "valid")]),
      ),
      let_(
        "v3",
        call("select", [v3o, mem(lim_r, "point"), mem(lim_r, "valid")]),
      ),
      let_(
        "v4",
        call("select", [v4o, mem(lim_r, "point"), mem(lim_r, "valid")]),
      ),
      @TypeGpu.Stmt::If(
        eq(vi, num("0u")),
        @TypeGpu.Stmt::Block([
          ret(
            @TypeGpu.Expr::ObjectLit([
              ("vertex_position", mem(b, "position")),
              ("w", div(num("1.0"), mem(b, "radius"))),
            ]),
          ),
        ]),
        None,
      ),
      @TypeGpu.Stmt::If(
        eq(vi, num("1u")),
        @TypeGpu.Stmt::Block([
          ret(
            @TypeGpu.Expr::ObjectLit([
              ("vertex_position", mem(c, "position")),
              ("w", div(num("1.0"), mem(c, "radius"))),
            ]),
          ),
        ]),
        None,
      ),
      let_("core_vertex_index", band(sub(vi, num("2u")), num("3u"))),
      let_("join_vertex_index", shr(sub(vi, num("2u")), num("2u"))),
      let_("norm_bc", call("normalize", [bc])),
      let_("norm_cb", neg(norm_bc)),
      let_("cross_l", call("rot90ccw", [norm_bc])),
      let_("cross_r", call("rot90cw", [norm_bc])),
      mut_("is_cap", @TypeGpu.Expr::Bool(false)),
      mut_("should_join", @TypeGpu.Expr::Bool(false)),
      mut_(
        "join",
        call("make_join_input", [b, v2, d2, norm_cb, cross_l, d2, d3]),
      ),
      @TypeGpu.Stmt::If(
        eq(core_idx, num("0u")),
        @TypeGpu.Stmt::Block([
          @TypeGpu.Stmt::Assign(is_cap, "=", is_cap_b),
          @TypeGpu.Stmt::Assign(should_join, "=", mem(join_b, "should_join_l")),
          @TypeGpu.Stmt::Assign(
            join,
            "=",
            call("make_join_input", [
              b,
              v2,
              d2,
              norm_cb,
              cross_l,
              d2,
              call("select", [
                mem(e_ab, "n_l"),
                d3,
                lor(mem(join_b, "is_hairpin"), is_cap_b),
              ]),
            ]),
          ),
        ]),
        Some(
          @TypeGpu.Stmt::If(
            eq(core_idx, num("1u")),
            @TypeGpu.Stmt::Block([
              @TypeGpu.Stmt::Assign(is_cap, "=", is_cap_b),
              @TypeGpu.Stmt::Assign(
                should_join,
                "=",
                mem(join_b, "should_join_r"),
              ),
              @TypeGpu.Stmt::Assign(
                join,
                "=",
                call("make_join_input", [
                  b,
                  v3,
                  d3,
                  norm_cb,
                  cross_r,
                  call("select", [
                    mem(e_ab, "n_r"),
                    d2,
                    lor(mem(join_b, "is_hairpin"), is_cap_b),
                  ]),
                  d3,
                ]),
              ),
            ]),
            Some(
              @TypeGpu.Stmt::If(
                eq(core_idx, num("2u")),
                @TypeGpu.Stmt::Block([
                  @TypeGpu.Stmt::Assign(is_cap, "=", is_cap_c),
                  @TypeGpu.Stmt::Assign(
                    should_join,
                    "=",
                    mem(join_c, "should_join_l"),
                  ),
                  @TypeGpu.Stmt::Assign(
                    join,
                    "=",
                    call("make_join_input", [
                      c,
                      v4,
                      d4,
                      norm_bc,
                      cross_r,
                      d4,
                      call("select", [
                        mem(e_dc, "n_l"),
                        d5,
                        lor(mem(join_c, "is_hairpin"), is_cap_c),
                      ]),
                    ]),
                  ),
                ]),
                Some(
                  @TypeGpu.Stmt::Block([
                    @TypeGpu.Stmt::Assign(is_cap, "=", is_cap_c),
                    @TypeGpu.Stmt::Assign(
                      should_join,
                      "=",
                      mem(join_c, "should_join_r"),
                    ),
                    @TypeGpu.Stmt::Assign(
                      join,
                      "=",
                      call("make_join_input", [
                        c,
                        v5,
                        d5,
                        norm_bc,
                        cross_l,
                        call("select", [
                          mem(e_dc, "n_r"),
                          d4,
                          lor(mem(join_c, "is_hairpin"), is_cap_c),
                        ]),
                        d5,
                      ]),
                    ),
                  ]),
                ),
              ),
            ),
          ),
        ),
      ),
      mut_("vertex_position", call("vec2f", [mem(join, "v")])),
      @TypeGpu.Stmt::If(
        is_cap,
        @TypeGpu.Stmt::Block([
          @TypeGpu.Stmt::If(
            lt(core_idx, num("2u")),
            @TypeGpu.Stmt::Block([
              @TypeGpu.Stmt::Assign(
                v("vertex_position"),
                "=",
                call("start_cap_fn", [join, join_idx, mjc]),
              ),
            ]),
            Some(
              @TypeGpu.Stmt::Block([
                @TypeGpu.Stmt::Assign(
                  v("vertex_position"),
                  "=",
                  call("end_cap_fn", [join, join_idx, mjc]),
                ),
              ]),
            ),
          ),
        ]),
        Some(
          @TypeGpu.Stmt::If(
            should_join,
            @TypeGpu.Stmt::Block([
              @TypeGpu.Stmt::Assign(
                v("vertex_position"),
                "=",
                call("join_fn", [join, join_idx, mjc]),
              ),
            ]),
            None,
          ),
        ),
      ),
      let_(
        "w",
        call("select", [
          div(num("1.0"), mem(b, "radius")),
          div(num("1.0"), mem(c, "radius")),
          ge(core_idx, num("2u")),
        ]),
      ),
      ret(
        @TypeGpu.Expr::ObjectLit([
          ("vertex_position", v("vertex_position")),
          ("w", v("w")),
        ]),
      ),
    ]),
    externals=ext_map_from(resolved[:]),
    deps=deps[:],
  )
}

///|
/// Return all pure functions in `opraying/typegpu/Geometry` ready for
/// `@TypeGpu.resolve_module(...)`.
pub fn all_fns() -> Array[@TypeGpu.GpuFn] {
  [
    circle_subdiv_level_fn(),
    circle_consecutive_tri_idx_fn(),
    circle_vertex_fn(),
    rot90ccw_fn(),
    rot90cw_fn(),
    cross2d_fn(),
    bisect_ccw_fn(),
    miter_point_no_check_fn(),
    bisect_no_check_fn(),
    slerp_approx_fn(),
    intersect_lines_fn(),
    external_normals_fn(),
    solve_join_fn(),
    join_bevel_fn(),
    join_miter_fn(),
    join_round_fn(),
    cap_butt_fn(),
    cap_square_fn(),
    cap_arrow_fn(),
    cap_triangle_fn(),
    cap_wedge_fn(),
    line_vertex_fn(),
    polyline_vertex_fn(),
  ]
}
