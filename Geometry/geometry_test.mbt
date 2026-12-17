///|
/// Unit tests for `opraying/typegpu/Geometry` (WGSL lowering, slot
/// specialization across join/cap styles, circle triangulation, and CPU
/// simulate parity for segments/joins/caps).

///|
fn approx(a : Double, b : Double, tol~ : Double = 1.0e-4) -> Bool {
  (a - b).abs() < tol
}

///|
fn cp(x : Double, y : Double, r : Double) -> @TypeGpu.SimValue {
  @TypeGpu.SimValue::Struct({
    "position": @TypeGpu.SimValue::VecF([x, y]),
    "radius": @TypeGpu.SimValue::Scalar(r),
  })
}

///|
fn extract_seg_out(v : @TypeGpu.SimValue) -> (Double, Double, Double) {
  match v {
    @TypeGpu.SimValue::Struct(fields) =>
      match (fields.get("vertex_position"), fields.get("w")) {
        (Some(@TypeGpu.SimValue::VecF(pos)), Some(@TypeGpu.SimValue::Scalar(w))) =>
          (pos[0], pos[1], w)
        _ => abort("expected LineSegmentOutput fields")
      }
    _ => abort("expected Struct LineSegmentOutput")
  }
}

///|
test "geometry: circle vertices, indices, and all join/cap WGSL slot specializations" {
  assert_eq(@Geometry.circle_vertex_count(0), 3)
  assert_eq(@Geometry.circle_vertex_count(1), 12)
  assert_eq(@Geometry.circle_vertex_count(2), 30)

  let host_circle = @Geometry.circle_geometry(1)
  assert_eq(host_circle.length(), 12)
  for pt in host_circle {
    let r = (pt.0 * pt.0 + pt.1 * pt.1).sqrt()
    assert_true(approx(r, 1.0))
  }

  let base_wgsl = @TypeGpu.resolve_module(@Geometry.all_fns()[:])
  for
    name in [
      "fn circle_vertex(", "fn external_normals(", "fn solve_join(", "fn join_bevel(",
      "fn join_miter(", "fn join_round(", "fn cap_butt(", "fn cap_square(", "fn cap_arrow(",
      "fn cap_triangle(", "fn cap_wedge(", "fn line_variable_width(", "fn polyline_variable_width(",
    ] {
    assert_true(base_wgsl.contains(name))
  }

  // Slot-based specialization for Bevel/Miter/Round joins and Arrow/Butt/Square/Triangle/Wedge caps.
  let join_slot = @TypeGpu.Slot::new(@TypeGpu.External::FnRef("join_bevel"))
  let start_slot = @TypeGpu.Slot::new(@TypeGpu.External::FnRef("cap_triangle"))
  let end_slot = @TypeGpu.Slot::new(@TypeGpu.External::FnRef("cap_arrow"))
  let bevel_poly = @Geometry.polyline_vertex_fn(
    join_slot~,
    start_cap_slot=start_slot,
    end_cap_slot=end_slot,
  )
  let bevel_wgsl = @TypeGpu.resolve_module([bevel_poly])
  assert_true(bevel_wgsl.contains("join_bevel("))
  assert_true(bevel_wgsl.contains("cap_triangle("))
  assert_true(bevel_wgsl.contains("cap_arrow("))

  join_slot.set(@TypeGpu.External::FnRef("join_miter"))
  start_slot.set(@TypeGpu.External::FnRef("cap_butt"))
  end_slot.set(@TypeGpu.External::FnRef("cap_wedge"))
  let miter_poly = @Geometry.polyline_vertex_fn(
    join_slot~,
    start_cap_slot=start_slot,
    end_cap_slot=end_slot,
  )
  let miter_wgsl = @TypeGpu.resolve_module([miter_poly])
  assert_true(miter_wgsl.contains("join_miter("))
  assert_true(miter_wgsl.contains("cap_butt("))
  assert_true(miter_wgsl.contains("cap_wedge("))

  let idx = @Geometry.line_segment_indices(2)
  let wire = @Geometry.line_segment_wireframe_indices(2)
  assert_eq(idx.length(), 12 + 2 * 4 * 3)
  assert_eq(wire.length(), 18 + 2 * 4 * 4)
}

///|
test "geometry simulate: circle_vertex_fn, external_normals, and solve_join parity" {
  // All 12 vertices of subdivision level 1 sit on the unit circle and match circle_geometry(1).
  let host = @Geometry.circle_geometry(1)
  let cfn = @Geometry.circle_vertex_fn()
  for vi in 0..<12 {
    let sim_pt = @TypeGpu.simulate(cfn, [
      @TypeGpu.SimValue::UInt(vi.reinterpret_as_uint()),
    ])
    match sim_pt {
      @TypeGpu.SimValue::VecF(xy) => {
        assert_true(approx(xy[0], host[vi].0))
        assert_true(approx(xy[1], host[vi].1))
      }
      _ => abort("expected VecF from circle_vertex_fn")
    }
  }

  // Horizontal segment (0,0)->(4,0) equal radius 1.0 => external normals (0,1) and (0,-1).
  let en = @TypeGpu.simulate(@Geometry.external_normals_fn(), [
    @TypeGpu.SimValue::VecF([4.0, 0.0]),
    @TypeGpu.SimValue::Scalar(1.0),
    @TypeGpu.SimValue::Scalar(1.0),
  ])
  match en {
    @TypeGpu.SimValue::Struct(fields) => {
      match fields.get("n_l") {
        Some(@TypeGpu.SimValue::VecF(nl)) =>
          assert_true(approx(nl[0], 0.0) && approx(nl[1], 1.0))
        _ => abort("missing n_l")
      }
      match fields.get("n_r") {
        Some(@TypeGpu.SimValue::VecF(nr)) =>
          assert_true(approx(nr[0], 0.0) && approx(nr[1], -1.0))
        _ => abort("missing n_r")
      }
    }
    _ => abort("expected ExternalNormals struct")
  }

  // 90-degree left turn solve_join checks hairline/join booleans cleanly.
  let e_ab = @TypeGpu.simulate(@Geometry.external_normals_fn(), [
    @TypeGpu.SimValue::VecF([4.0, 0.0]),
    @TypeGpu.SimValue::Scalar(1.0),
    @TypeGpu.SimValue::Scalar(1.0),
  ])
  let e_bc = @TypeGpu.simulate(@Geometry.external_normals_fn(), [
    @TypeGpu.SimValue::VecF([0.0, 4.0]),
    @TypeGpu.SimValue::Scalar(1.0),
    @TypeGpu.SimValue::Scalar(1.0),
  ])
  let sj = @TypeGpu.simulate(@Geometry.solve_join_fn(), [
    @TypeGpu.SimValue::VecF([4.0, 0.0]),
    @TypeGpu.SimValue::VecF([0.0, 4.0]),
    e_ab,
    e_bc,
    @TypeGpu.SimValue::Scalar(0.0),
    @TypeGpu.SimValue::Bool(false),
  ])
  match sj {
    @TypeGpu.SimValue::Struct(fields) => {
      assert_eq(fields.get("is_hairpin"), Some(@TypeGpu.SimValue::Bool(false)))
      assert_eq(
        fields.get("should_join_r"),
        Some(@TypeGpu.SimValue::Bool(true)),
      )
    }
    _ => abort("expected JoinResult struct")
  }
}

///|
test "geometry simulate: line and polyline vertex shaders across joins and caps" {
  // Single segment A=(0,0,r=1) -> B=(4,0,r=2) with Square start / Triangle end caps.
  let lfn = @Geometry.line_vertex_fn(
    start_cap=@Geometry.CapStyle::Square,
    end_cap=@Geometry.CapStyle::Triangle,
  )
  let (x0, y0, w0) = extract_seg_out(
    @TypeGpu.simulate(lfn, [
      cp(0.0, 0.0, 1.0),
      cp(4.0, 0.0, 2.0),
      @TypeGpu.SimValue::UInt(0U),
      @TypeGpu.SimValue::UInt(2U),
    ]),
  )
  assert_true(approx(x0, 0.0) && approx(y0, 0.0) && approx(w0, 1.0))

  let (x1, y1, w1) = extract_seg_out(
    @TypeGpu.simulate(lfn, [
      cp(0.0, 0.0, 1.0),
      cp(4.0, 0.0, 2.0),
      @TypeGpu.SimValue::UInt(1U),
      @TypeGpu.SimValue::UInt(2U),
    ]),
  )
  assert_true(approx(x1, 4.0) && approx(y1, 0.0) && approx(w1, 0.5))

  // Triangle end cap forward tip vertex (core_vertex_index=2, join_vertex_index=1 -> vi=6): B.pos + (1,0)*2 = (6, 0).
  let (xt, yt, wt) = extract_seg_out(
    @TypeGpu.simulate(lfn, [
      cp(0.0, 0.0, 1.0),
      cp(4.0, 0.0, 2.0),
      @TypeGpu.SimValue::UInt(8U),
      @TypeGpu.SimValue::UInt(2U),
    ]),
  )
  assert_true(approx(xt, 6.0) && approx(yt, 0.0) && approx(wt, 0.5))

  // Polyline 90-degree turn B=(0,0,r=1) -> C=(4,0,r=1) -> D=(4,4,r=1) with Bevel & Miter joins.
  let poly_miter = @Geometry.polyline_vertex_fn(
    join_style=@Geometry.JoinStyle::Miter,
    start_cap=@Geometry.CapStyle::Butt,
    end_cap=@Geometry.CapStyle::Square,
  )
  let poly_bevel = @Geometry.polyline_vertex_fn(
    join_style=@Geometry.JoinStyle::Bevel,
    start_cap=@Geometry.CapStyle::Butt,
    end_cap=@Geometry.CapStyle::Square,
  )
  let (bx, by, bw) = extract_seg_out(
    @TypeGpu.simulate(poly_miter, [
      cp(0.0, 0.0, 1.0),
      cp(0.0, 0.0, 1.0),
      cp(4.0, 0.0, 1.0),
      cp(4.0, 4.0, 1.0),
      @TypeGpu.SimValue::UInt(0U),
      @TypeGpu.SimValue::UInt(2U),
    ]),
  )
  assert_true(approx(bx, 0.0) && approx(by, 0.0) && approx(bw, 1.0))

  // Outside corner join triangle (core=2 at C, join_vertex_index=2 -> vi = 2 + 4*2 + 2 = 12)
  let (mx, my, _) = extract_seg_out(
    @TypeGpu.simulate(poly_miter, [
      cp(0.0, 0.0, 1.0),
      cp(0.0, 0.0, 1.0),
      cp(4.0, 0.0, 1.0),
      cp(4.0, 4.0, 1.0),
      @TypeGpu.SimValue::UInt(12U),
      @TypeGpu.SimValue::UInt(2U),
    ]),
  )
  let (vx, vy, _) = extract_seg_out(
    @TypeGpu.simulate(poly_bevel, [
      cp(0.0, 0.0, 1.0),
      cp(0.0, 0.0, 1.0),
      cp(4.0, 0.0, 1.0),
      cp(4.0, 4.0, 1.0),
      @TypeGpu.SimValue::UInt(12U),
      @TypeGpu.SimValue::UInt(2U),
    ]),
  )
  // Miter tip extends further outside corner (x > 4, y < 0) than Bevel chord midpoint.
  assert_true(mx > 4.0 && my < 0.0)
  assert_true(
    (mx - 4.0) * (mx - 4.0) + my * my > (vx - 4.0) * (vx - 4.0) + vy * vy,
  )

  // Butt start cap, Arrow end cap, and Wedge cap simulation sanity.
  let arrow_fn = @Geometry.line_vertex_fn(
    start_cap=@Geometry.CapStyle::Butt,
    end_cap=@Geometry.CapStyle::Arrow,
  )
  let (ax, ay, _) = extract_seg_out(
    @TypeGpu.simulate(arrow_fn, [
      cp(0.0, 0.0, 1.0),
      cp(10.0, 0.0, 1.0),
      @TypeGpu.SimValue::UInt(4U),
      @TypeGpu.SimValue::UInt(2U),
    ]),
  )
  assert_true(!ax.is_nan() && !ay.is_nan())

  // Additional coverage: Round join, Square/Wedge caps, A == B cap case, bisect_ccw, intersect_lines.
  let sq_fn = @Geometry.line_vertex_fn(
    start_cap=@Geometry.CapStyle::Square,
    end_cap=@Geometry.CapStyle::Wedge,
  )
  let (sx, _, _) = extract_seg_out(
    @TypeGpu.simulate(sq_fn, [
      cp(0.0, 0.0, 1.0),
      cp(4.0, 0.0, 1.0),
      @TypeGpu.SimValue::UInt(6U),
      @TypeGpu.SimValue::UInt(2U),
    ]),
  )
  assert_true(!sx.is_nan())

  let round_poly = @Geometry.polyline_vertex_fn(
    join_style=@Geometry.JoinStyle::Round,
    start_cap=@Geometry.CapStyle::Round,
    end_cap=@Geometry.CapStyle::Round,
  )
  let (rx, ry, _) = extract_seg_out(
    @TypeGpu.simulate(round_poly, [
      cp(0.0, 0.0, 1.0),
      cp(0.0, 0.0, 1.0),
      cp(4.0, 0.0, 1.0),
      cp(4.0, 4.0, 1.0),
      @TypeGpu.SimValue::UInt(12U),
      @TypeGpu.SimValue::UInt(4U),
    ]),
  )
  assert_true(((rx - 4.0) * (rx - 4.0) + ry * ry - 1.0).abs() < 0.2)

  match
    @TypeGpu.simulate(@Geometry.intersect_lines_fn(), [
      @TypeGpu.SimValue::VecF([0.0, 0.0]),
      @TypeGpu.SimValue::VecF([2.0, 2.0]),
      @TypeGpu.SimValue::VecF([0.0, 2.0]),
      @TypeGpu.SimValue::VecF([2.0, 0.0]),
    ]) {
    @TypeGpu.SimValue::Struct(fields) => {
      assert_eq(fields.get("valid"), Some(@TypeGpu.SimValue::Bool(true)))
      match fields.get("point") {
        Some(@TypeGpu.SimValue::VecF(pt)) =>
          assert_true(approx(pt[0], 1.0) && approx(pt[1], 1.0))
        _ => abort("expected point")
      }
    }
    _ => abort("expected LineIntersection")
  }
}
