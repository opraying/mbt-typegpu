///|
test "serial: leaf + composite wire shapes match TS format" {
  assert_eq(
    @TypeGpu.serialize_schema(@TypeGpu.Layout::Vec3f),
    "{\"type\":\"d\",\"key\":\"vec3f\"}",
  )
  assert_eq(
    @TypeGpu.serialize_schema(@TypeGpu.Layout::Mat4f),
    "{\"type\":\"d\",\"key\":\"mat4x4f\"}",
  )
  assert_eq(
    @TypeGpu.serialize_schema(
      @TypeGpu.Layout::ArrayOf(@TypeGpu.Layout::Vec4f, 3),
    ),
    "{\"type\":\"array\",\"element\":{\"type\":\"d\",\"key\":\"vec4f\"},\"count\":3}",
  )
  assert_eq(
    @TypeGpu.serialize_schema(
      @TypeGpu.StructOf("Params", [
        ("t", @TypeGpu.Layout::F32),
        ("mode", @TypeGpu.Layout::U32),
      ]),
    ),
    "{\"type\":\"struct\",\"props\":[[\"t\",{\"type\":\"d\",\"key\":\"f32\"}],[\"mode\",{\"type\":\"d\",\"key\":\"u32\"}]]}",
  )
  assert_eq(
    @TypeGpu.serialize_schema(@TypeGpu.Aligned(16, @TypeGpu.Layout::F32)),
    "{\"type\":\"decorated\",\"inner\":{\"type\":\"d\",\"key\":\"f32\"},\"attribs\":[{\"type\":\"align\",\"value\":16}]}",
  )
  assert_eq(
    @TypeGpu.serialize_schema(@TypeGpu.Sized(32, @TypeGpu.Layout::Vec2f)),
    "{\"type\":\"decorated\",\"inner\":{\"type\":\"d\",\"key\":\"vec2f\"},\"attribs\":[{\"type\":\"size\",\"value\":32}]}",
  )
}

///|
test "serial: round-trip preserves layout (struct name dropped, TS parity)" {
  let cases : Array[@TypeGpu.Layout] = [
    @TypeGpu.Layout::F32,
    @TypeGpu.Layout::Vec4u,
    @TypeGpu.Layout::Mat3f,
    @TypeGpu.Layout::ArrayOf(@TypeGpu.Layout::I32, 7),
    @TypeGpu.Layout::DisarrayOf(@TypeGpu.Layout::Vec2h, 2),
    @TypeGpu.Layout::UnstructOf([
      ("a", @TypeGpu.Layout::F32),
      ("b", @TypeGpu.Layout::Vec3f),
    ]),
    @TypeGpu.Layout::StructOf("", [
      ("x", @TypeGpu.Layout::F32),
      ("arr", @TypeGpu.Layout::ArrayOf(@TypeGpu.Layout::U32, 4)),
    ]),
    @TypeGpu.Layout::Aligned(
      16,
      @TypeGpu.Layout::Sized(8, @TypeGpu.Layout::Vec2f),
    ),
  ]
  for layout in cases {
    assert_eq(
      @TypeGpu.deserialize_schema(@TypeGpu.serialize_schema(layout)),
      layout,
    )
  }
  // Hand-written TS-shaped payloads deserialize too.
  assert_eq(
    @TypeGpu.deserialize_schema(
      " { \"type\" : \"struct\" , \"props\" : [ [ \"t\" , { \"type\" : \"d\" , \"key\" : \"f32\" } ] ] } ",
    ),
    @TypeGpu.Layout::StructOf("", [("t", @TypeGpu.Layout::F32)]),
  )
  assert_eq(
    @TypeGpu.deserialize_schema(
      "{\"type\":\"decorated\",\"inner\":{\"type\":\"d\",\"key\":\"vec4f\"},\"attribs\":[{\"type\":\"align\",\"value\":16}]}",
    ),
    @TypeGpu.Layout::Aligned(16, @TypeGpu.Layout::Vec4f),
  )
}
