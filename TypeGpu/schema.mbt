///|
/// Data schemas: algebraic layouts mirroring TypeGPU's `d.*` schema
/// objects. One declaration drives three things — the WGSL type, the
/// byte layout (uniform/storage rules), and CPU-side packing — so
/// offsets are never hand-computed at call sites.

///|
#derive(Eq, Debug)
pub(all) enum Layout {
  F32
  I32
  U32
  Bool
  Vec2f
  Vec3f
  Vec4f
  Mat4f
  ArrayOf(Layout, Int32)
  StructOf(String, Array[(String, Layout)])
}

///|
#derive(Eq, Debug)
pub(all) enum AddressSpace {
  Uniform
  Storage
}

///|
fn round_up(v : Int32, align : Int32) -> Int32 {
  let a = if align <= 0 { 1 } else { align }
  (v + a - 1) / a * a
}

///|
fn align_of(layout : Layout, space : AddressSpace) -> Int32 {
  match layout {
    F32 | I32 | U32 | Bool => 4
    Vec2f => 8
    Vec3f | Vec4f | Mat4f => 16
    ArrayOf(elem, _) => {
      let ea = align_of(elem, space)
      match space {
        Uniform => ea.max(16)
        Storage => ea
      }
    }
    StructOf(_, fields) => {
      let mut m = 4
      for (_, f) in fields {
        m = m.max(align_of(f, space))
      }
      m
    }
  }
}

///|
fn stride_of(layout : Layout, space : AddressSpace) -> Int32 {
  // Array element stride / struct member footprint in this space.
  match layout {
    ArrayOf(elem, _) => round_up(size_of(elem, space), align_of(layout, space))
    StructOf(_, fields) => {
      let (size, _) = struct_layout(fields, space)
      round_up(size, align_of(layout, space))
    }
    _ => size_of(layout, space)
  }
}

///|
/// Byte size of a value of this layout (for structs: rounded up to the
/// struct alignment, as WGSL requires).
pub fn size_of(layout : Layout, space : AddressSpace) -> Int32 {
  match layout {
    F32 | I32 | U32 | Bool => 4
    Vec2f => 8
    Vec3f => 12
    Vec4f => 16
    Mat4f => 64
    ArrayOf(_, count) => stride_of(layout, space) * count.max(0)
    StructOf(_, fields) => {
      let (size, _) = struct_layout(fields, space)
      round_up(size, align_of(layout, space))
    }
  }
}

///|
fn struct_layout(
  fields : Array[(String, Layout)],
  space : AddressSpace,
) -> (Int32, Array[Int32]) {
  let offsets : Array[Int32] = []
  let mut cursor = 0
  for (_, fty) in fields {
    let a = align_of(fty, space)
    cursor = round_up(cursor, a)
    offsets.push(cursor)
    cursor += stride_of(fty, space)
  }
  (cursor, offsets)
}

///|
/// Field offsets of a struct layout, in declaration order.
pub fn field_offsets(
  fields : Array[(String, Layout)],
  space : AddressSpace,
) -> Array[Int32] {
  let (_, offsets) = struct_layout(fields, space)
  offsets
}

///|
/// WGSL type expression for a layout.
pub fn wgsl_type(layout : Layout) -> String {
  match layout {
    F32 => "f32"
    I32 => "i32"
    U32 => "u32"
    Bool => "bool"
    Vec2f => "vec2f"
    Vec3f => "vec3f"
    Vec4f => "vec4f"
    Mat4f => "mat4x4f"
    ArrayOf(elem, count) => "array<\{wgsl_type(elem)}, \{count}>"
    StructOf(name, _) => name
  }
}

///|
/// WGSL struct definition for a `StructOf` layout (other layouts
/// produce the empty string).
pub fn wgsl_struct(layout : Layout) -> String {
  match layout {
    StructOf(name, fields) => {
      let b = StringBuilder()
      b.write_string("struct \{name} {\n")
      for (fname, fty) in fields {
        b.write_string("  \{fname}: \{wgsl_type(fty)},\n")
      }
      b.write_string("}")
      b.to_string()
    }
    _ => ""
  }
}

///|
/// A schema value to pack. Field-less scalars are the leaves;
/// `Vec` carries flattened components (2/3/4, or 16 for matrices),
/// `Fields` struct members in declaration order, `Elems` array items.
#derive(Eq, Debug)
pub(all) enum Value {
  ScalarF(Double)
  ScalarI(Int64)
  ScalarU(UInt32)
  ScalarB(Bool)
  VecOf(Array[Double])
  FieldsOf(Array[Value])
  ElemsOf(Array[Value])
}

///|
fn pad_to(writer : @gpu.ByteWriter, offset : Int32) -> Unit {
  let mut cur = writer.length()
  while cur < offset {
    writer.put_u8(b'\x00')
    cur += 1
  }
}

///|
fn pack_into(
  writer : @gpu.ByteWriter,
  layout : Layout,
  value : Value,
  space : AddressSpace,
) -> Unit {
  match (layout, value) {
    (F32, ScalarF(v)) => writer.put_f32_double(v)
    (I32, ScalarI(v)) => writer.put_i32(v.to_int())
    (U32, ScalarU(v)) => writer.put_u32(v)
    (Bool, ScalarB(b)) => writer.put_u32(if b { 1U } else { 0U })
    (Vec2f, VecOf(xs)) => {
      writer.put_f32_double(xs[0])
      writer.put_f32_double(xs[1])
    }
    (Vec3f, VecOf(xs)) => {
      writer.put_f32_double(xs[0])
      writer.put_f32_double(xs[1])
      writer.put_f32_double(xs[2])
      writer.put_f32_double(0.0) // vec3 tail padding to 16B alignment footprint
    }
    (Vec4f, VecOf(xs)) =>
      for x in xs {
        writer.put_f32_double(x)
      }
    (Mat4f, VecOf(xs)) =>
      for x in xs {
        writer.put_f32_double(x)
      }
    (ArrayOf(elem, count), ElemsOf(items)) => {
      let stride = stride_of(layout, space)
      for i in 0..<count {
        // Items are packed sequentially with stride padding.
        match items.get(i) {
          Some(item) => {
            let start = writer.length()
            pack_into(writer, elem, item, space)
            pad_to(writer, start + stride)
          }
          None => pad_to(writer, writer.length() + stride)
        }
      }
    }
    (StructOf(_, fields), FieldsOf(values)) => {
      let base = writer.length()
      let (_, offsets) = struct_layout(fields, space)
      for i in 0..<fields.length() {
        pad_to(writer, base + offsets[i])
        pack_into(writer, fields[i].1, values[i], space)
      }
    }
    _ => abort("TypeGpu schema pack: value/layout mismatch")
  }
}

///|
/// Pack `value` according to `layout` into bytes, zero-padded to the
/// layout's WGSL size in the given address space.
pub fn pack(
  layout : Layout,
  value : Value,
  space~ : AddressSpace = Uniform,
) -> Bytes {
  let writer = @gpu.ByteWriter::new(capacity=size_of(layout, space).max(16))
  pack_into(writer, layout, value, space)
  pad_to(writer, size_of(layout, space))
  let view = writer.bytes_view()
  Bytes::makei(view.length(), i => view[i])
}
