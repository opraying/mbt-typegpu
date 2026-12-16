///|
/// Tinyest extension-field serialization (entry/storage/param
/// attrs/ret_attr): emitted only when non-default, so plain
/// fragment registrations keep their historical byte shape.

///|
test "tinyest compute entry + storage fields" {
  let f = @TypeGpu.GpuFn::new(
    "step",
    params=[{ name: "x", ty: @TypeGpu.WgslType::I32, }],
    entry=@TypeGpu.EntryKind::Compute(2, 3, 1),
    body=@TypeGpu.Stmt::Block([]),
    storage=[("cells", @TypeGpu.WgslType::U32)],
  )
  assert_tinyest(
    f,
    "{v:2,name:\"step\",ast:{params:[{type:\"i\",name:\"x\"}],body:[0,[]]},externals:{},entry:\"compute(2,3,1)\",storage:{\"cells\":\"u32\"}}",
  )
}

///|
test "tinyest vertex param_attrs + ret_attr fields" {
  let f = @TypeGpu.GpuFn::new(
    "vs",
    params=[
      { name: "pos", ty: @TypeGpu.WgslType::Vec3f, },
      { name: "vi", ty: @TypeGpu.WgslType::U32, },
    ],
    param_attrs=[
      { location: Some(0), builtin: None, interpolate: None, },
      { location: None, builtin: Some("vertex_index"), interpolate: None, },
    ],
    ret=Some(@TypeGpu.WgslType::Vec4f),
    ret_attr=Some("builtin(position)"),
    entry=@TypeGpu.EntryKind::Vertex,
    body=@TypeGpu.Stmt::Block([
      @TypeGpu.Stmt::Return(Some(@TypeGpu.Expr::Var("pos"))),
    ]),
  )
  assert_tinyest(
    f,
    "{v:2,name:\"vs\",ast:{params:[{type:\"i\",name:\"pos\"},{type:\"i\",name:\"vi\"}],body:[0,[[10,\"pos\"]]]},externals:{},entry:\"vertex\",param_attrs:[{location:0},{builtin:\"vertex_index\"}],ret_attr:\"builtin(position)\"}",
  )
}
