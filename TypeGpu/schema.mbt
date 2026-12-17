///|
/// Data schemas: algebraic layouts mirroring TypeGPU's `d.*` schema
/// objects. One declaration drives three things — the WGSL type, the
/// byte layout (uniform/storage rules), and CPU-side packing — so
/// offsets are never hand-computed at call sites.
///
/// Extended wave: signed/unsigned integer vectors, square f32
/// matrices (`mat2x2f`/`mat3x3f`; WGSL has no non-square host
/// matrices in this schema set), f16 scalars/vectors, alignment and
/// size overrides (`Aligned`/`Sized`, mirroring `d.align`/`d.size`),
/// and the packed vertex-only forms (`UnstructOf`/`DisarrayOf`,
/// mirroring `d.unstruct`/`d.disarrayOf`).
///
/// Layout semantics notes:
/// - Matrices are arrays of column vectors: `Mat2f` = 2 columns of
///   `vec2f` (stride 8, total 16, align 8), `Mat3f` = 3 columns of
///   `vec3f` (stride 16, total 48, align 16), `Mat4f` = 64/16.
///   `pack` writes matrices column-major (flattened `VecOf`
///   components in column-major order), padding each `Mat3f` column
///   to its 16-byte stride.
/// - `vec3*` sizes exclude tail padding (`Vec3f`/`Vec3i`/`Vec3u`
///   size 12, `Vec3h` size 6); alignment (16 / 8) supplies the tail
///   pad through struct offsets and array strides in containers.
///   `pack` therefore writes only the real components for `vec3*`
///   (no per-element tail pad) so a following struct field lands at
///   its `field_offsets` position; `buffer_bytes` still pads a
///   standalone vec3 buffer to the space minimum.
/// - `Aligned(n, inner)` (upstream `d.align(n, x)`): effective
///   alignment is `max(n, align_of(inner))` — `n` below the inner
///   alignment is clamped up, never down into an invalid layout.
///   `size_of` is unchanged; the pad lives before the member.
/// - `Sized(n, inner)` (upstream `d.size(n, x)`): total size is
///   `max(n, size_of(inner))` — requesting fewer bytes than the
///   inner layout needs is clamped up to the inner size (no error
///   channel exists in this pure layer) and documented here; the
///   surplus is trailing padding after the member.
/// - `UnstructOf`/`DisarrayOf` are packed (fields/elements
///   back-to-back at their raw sizes, no inter-field or inter-
///   element padding beyond what the element type itself contains).
///   They are vertex-buffer forms only: not host-shareable in
///   uniform/storage (see `is_host_shareable`).
/// - `ArrayOf` stride = element size rounded up to the array
///   alignment; the array alignment is `max(elem_align, 16)` in
///   uniform and `elem_align` in storage (WGSL uniform addressing
///   rules), so uniform and storage strides can differ.
/// - `RuntimeArrayOf(elem)` is a WGSL runtime-sized array
///   (`array<T>`, no count — mirroring upstream `d.arrayOf` with no
///   length / TypeGPU runtime-size arrays). It is only legal in
///   WGSL as the last member of a storage-buffer struct (runtime
///   arrays do not exist in uniform address space) and is
///   host-shareable only in `Storage` (when its element is).
///   `size_of` reports 0: the FIXED size of the layout, with no
///   contribution from the (runtime-determined) elements — buffer
///   sizing uses `stride_of(runtime_array) * element_count` at
///   declaration time instead (see `field_offsets` note below).
///   `align_of` is the element alignment in both spaces (no
///   uniform bump: uniform runtime arrays are not WGSL-legal, so
///   there is no uniform alignment rule to mirror) and
///   `stride_of` is the element size rounded up to that alignment
///   (the counted-array stride rule), so `pack` of `ElemsOf`
///   writes elements at stride offsets from the field offset —
///   exactly what `declare.unpack` reads back (element count
///   inferred from the remaining byte length there).
///   `field_offsets` computes a runtime-array member's footprint
///   as 0 fixed bytes: a following member (WGSL-invalid, but kept
///   deterministic here) sits right after it at its own alignment,
///   and the enclosing struct's fixed size likewise excludes the
///   elements. `pack` still writes the elements at stride offsets
///   from the member offset, so a non-trailing runtime array's
///   packed elements overlap the following-field offsets.

///|
/// Packed (loose) vertex-only formats: normalized / 8-bit / 16-bit / 10-10-10-2 / BGRA.
#derive(Eq, Debug)
pub(all) enum VertexPackedFormat {
  Unorm8x2
  Unorm8x4
  Snorm8x2
  Snorm8x4
  Uint8x2
  Uint8x4
  Sint8x2
  Sint8x4
  Unorm16x2
  Unorm16x4
  Snorm16x2
  Snorm16x4
  Uint16x2
  Uint16x4
  Sint16x2
  Sint16x4
  Unorm10_10_10_2
  Unorm8x4Bgra
}

///|
/// Byte size of one packed vertex element.
pub fn VertexPackedFormat::byte_size(self : VertexPackedFormat) -> Int32 {
  match self {
    Unorm8x2 | Snorm8x2 | Uint8x2 | Sint8x2 => 2
    Unorm8x4
    | Snorm8x4
    | Uint8x4
    | Sint8x4
    | Unorm16x2
    | Snorm16x2
    | Uint16x2
    | Sint16x2
    | Unorm10_10_10_2
    | Unorm8x4Bgra => 4
    Unorm16x4 | Snorm16x4 | Uint16x4 | Sint16x4 => 8
  }
}

///|
/// Number of scalar components per vertex attribute (`2` or `4`).
pub fn VertexPackedFormat::component_count(self : VertexPackedFormat) -> Int32 {
  match self {
    Unorm8x2
    | Snorm8x2
    | Uint8x2
    | Sint8x2
    | Unorm16x2
    | Snorm16x2
    | Uint16x2
    | Sint16x2 => 2
    Unorm8x4
    | Snorm8x4
    | Uint8x4
    | Sint8x4
    | Unorm16x4
    | Snorm16x4
    | Uint16x4
    | Sint16x4
    | Unorm10_10_10_2
    | Unorm8x4Bgra => 4
  }
}

///|
/// Canonical WebGPU format spelling for a `VertexPackedFormat`.
pub fn VertexPackedFormat::name(self : VertexPackedFormat) -> String {
  match self {
    Unorm8x2 => "unorm8x2"
    Unorm8x4 => "unorm8x4"
    Snorm8x2 => "snorm8x2"
    Snorm8x4 => "snorm8x4"
    Uint8x2 => "uint8x2"
    Uint8x4 => "uint8x4"
    Sint8x2 => "sint8x2"
    Sint8x4 => "sint8x4"
    Unorm16x2 => "unorm16x2"
    Unorm16x4 => "unorm16x4"
    Snorm16x2 => "snorm16x2"
    Snorm16x4 => "snorm16x4"
    Uint16x2 => "uint16x2"
    Uint16x4 => "uint16x4"
    Sint16x2 => "sint16x2"
    Sint16x4 => "sint16x4"
    Unorm10_10_10_2 => "unorm10-10-10-2"
    Unorm8x4Bgra => "unorm8x4-bgra"
  }
}

///|
/// Parse a canonical WebGPU packed vertex format string back into `VertexPackedFormat`.
fn vertex_packed_from_name(s : String) -> VertexPackedFormat? {
  match s {
    "unorm8x2" => Some(Unorm8x2)
    "unorm8x4" => Some(Unorm8x4)
    "snorm8x2" => Some(Snorm8x2)
    "snorm8x4" => Some(Snorm8x4)
    "uint8x2" => Some(Uint8x2)
    "uint8x4" => Some(Uint8x4)
    "sint8x2" => Some(Sint8x2)
    "sint8x4" => Some(Sint8x4)
    "unorm16x2" => Some(Unorm16x2)
    "unorm16x4" => Some(Unorm16x4)
    "snorm16x2" => Some(Snorm16x2)
    "snorm16x4" => Some(Snorm16x4)
    "uint16x2" => Some(Uint16x2)
    "uint16x4" => Some(Uint16x4)
    "sint16x2" => Some(Sint16x2)
    "sint16x4" => Some(Sint16x4)
    "unorm10-10-10-2" => Some(Unorm10_10_10_2)
    "unorm8x4-bgra" => Some(Unorm8x4Bgra)
    _ => None
  }
}

///|
/// Map to `@gpu.VertexFormat` when supported by `opraying/webgpu` (`None` for
/// host-pack-only `Unorm10_10_10_2` and `Unorm8x4Bgra`).
pub fn VertexPackedFormat::to_vertex_format(
  self : VertexPackedFormat,
) -> @gpu.VertexFormat? {
  match self {
    Unorm8x2 => Some(@gpu.VertexFormat::Unorm8x2)
    Unorm8x4 => Some(@gpu.VertexFormat::Unorm8x4)
    Snorm8x2 => Some(@gpu.VertexFormat::Snorm8x2)
    Snorm8x4 => Some(@gpu.VertexFormat::Snorm8x4)
    Uint8x2 => Some(@gpu.VertexFormat::Uint8x2)
    Uint8x4 => Some(@gpu.VertexFormat::Uint8x4)
    Sint8x2 => Some(@gpu.VertexFormat::Sint8x2)
    Sint8x4 => Some(@gpu.VertexFormat::Sint8x4)
    Unorm16x2 => Some(@gpu.VertexFormat::Unorm16x2)
    Unorm16x4 => Some(@gpu.VertexFormat::Unorm16x4)
    Snorm16x2 => Some(@gpu.VertexFormat::Snorm16x2)
    Snorm16x4 => Some(@gpu.VertexFormat::Snorm16x4)
    Uint16x2 => Some(@gpu.VertexFormat::Uint16x2)
    Uint16x4 => Some(@gpu.VertexFormat::Uint16x4)
    Sint16x2 => Some(@gpu.VertexFormat::Sint16x2)
    Sint16x4 => Some(@gpu.VertexFormat::Sint16x4)
    Unorm10_10_10_2 | Unorm8x4Bgra => None
  }
}

///|
/// WGSL vertex-shader input type produced by reading this packed format.
pub fn VertexPackedFormat::wgsl_vertex_type(
  self : VertexPackedFormat,
) -> String {
  match self {
    Unorm8x2 | Snorm8x2 | Unorm16x2 | Snorm16x2 => "vec2f"
    Unorm8x4
    | Snorm8x4
    | Unorm16x4
    | Snorm16x4
    | Unorm10_10_10_2
    | Unorm8x4Bgra => "vec4f"
    Uint8x2 | Uint16x2 => "vec2<u32>"
    Uint8x4 | Uint16x4 => "vec4<u32>"
    Sint8x2 | Sint16x2 => "vec2<i32>"
    Sint8x4 | Sint16x4 => "vec4<i32>"
  }
}

///|
#derive(Eq, Debug)
pub(all) enum Layout {
  F32
  I32
  U32
  Bool
  F16
  Vec2f
  Vec3f
  Vec4f
  Vec2i
  Vec3i
  Vec4i
  Vec2u
  Vec3u
  Vec4u
  Vec2h
  Vec3h
  Vec4h
  Mat2f
  Mat3f
  Mat4f
  ArrayOf(Layout, Int32)
  DisarrayOf(Layout, Int32)
  StructOf(String, Array[(String, Layout)])
  UnstructOf(Array[(String, Layout)])
  Aligned(Int32, Layout)
  Sized(Int32, Layout)
  RuntimeArrayOf(Layout)
  U16
  AtomicU32
  AtomicI32
  AtomicVec2u
  Vec2b
  Vec3b
  Vec4b
  RawBuffer(Int32)
  VertexPacked(VertexPackedFormat)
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
/// Custom alignment override of a layout (upstream
/// `customAlignmentOf`), returning `n` when decorated via `Aligned`
/// (recursing through `StructOf`/`UnstructOf` first field) and `1`
/// for undecorated types.
fn custom_align_of(layout : Layout) -> Int32 {
  match layout {
    Aligned(n, inner) => n.max(custom_align_of(inner))
    Sized(_, inner) => custom_align_of(inner)
    StructOf(_, fields) | UnstructOf(fields) =>
      match fields {
        [(_, f), ..] => custom_align_of(f)
        [] => 1
      }
    _ => 1
  }
}

///|
fn has_layout_decorator(layout : Layout) -> Bool {
  match layout {
    Aligned(_, _) | Sized(_, _) => true
    _ => false
  }
}

///|
/// WGSL alignment of a layout in an address space. `Aligned(n, x)`
/// reports `max(n, align_of(x))`. Empty `StructOf` has alignment
/// `1`. `UnstructOf` reports the first field's custom alignment (`1` when
/// undecorated or empty); `ArrayOf` and `DisarrayOf` report
/// `align_of(elem, space)`.
pub fn align_of(layout : Layout, space : AddressSpace) -> Int32 {
  match layout {
    F32 | I32 | U32 | Bool | AtomicU32 | AtomicI32 | RawBuffer(_) => 4
    F16 | U16 => 2
    Vec2f | Vec2i | Vec2u | Vec2b | AtomicVec2u => 8
    Vec3f | Vec4f | Vec3i | Vec4i | Vec3u | Vec4u | Vec3b | Vec4b => 16
    // WGSL half-float vectors: vec2<f16> align 4, vec3<f16>/vec4<f16> align 8.
    Vec2h => 4
    Vec3h | Vec4h => 8
    Mat2f => 8
    Mat3f | Mat4f => 16
    VertexPacked(fmt) =>
      match fmt {
        Unorm8x2
        | Unorm8x4
        | Snorm8x2
        | Snorm8x4
        | Uint8x2
        | Uint8x4
        | Sint8x2
        | Sint8x4 => 1
        Unorm16x2
        | Unorm16x4
        | Snorm16x2
        | Snorm16x4
        | Uint16x2
        | Uint16x4
        | Sint16x2
        | Sint16x4 => 2
        Unorm10_10_10_2 | Unorm8x4Bgra => 4
      }
    ArrayOf(elem, _) => align_of(elem, space)
    DisarrayOf(elem, _) => align_of(elem, space)
    RuntimeArrayOf(elem) => align_of(elem, space)
    StructOf(_, fields) => {
      let mut m = 1
      for (_, f) in fields {
        let base_a = align_of(f, space)
        let nested_a = if space == Uniform && is_struct_layout(f) {
          base_a.max(16)
        } else {
          base_a
        }
        m = m.max(nested_a)
      }
      m
    }
    UnstructOf(fields) =>
      match fields {
        [(_, f), ..] => custom_align_of(f)
        [] => 1
      }
    Aligned(n, inner) => n.max(align_of(inner, space))
    Sized(_, inner) => align_of(inner, space)
  }
}

///|
/// Size of a layout's values packed back-to-back with no container
/// padding (the `UnstructOf`/`DisarrayOf` element footprint).
/// Regular structs contribute their unrounded end offset; regular
/// arrays keep their strided size (packing applies between the
/// packed containers' own members/elements, not inside an
/// `ArrayOf`).
fn packed_size_of(layout : Layout, space : AddressSpace) -> Int32 {
  match layout {
    StructOf(_, fields) => struct_end_offset(fields, space)
    UnstructOf(fields) => {
      let mut total = 0
      for (_, f) in fields {
        total += packed_size_of(f, space)
      }
      total
    }
    DisarrayOf(elem, count) => packed_size_of(elem, space) * count.max(0)
    // Fixed packed footprint is 0 (elements are runtime-sized);
    // matches `size_of`. Used only via container sums here.
    RuntimeArrayOf(_) => 0
    Aligned(_, inner) => packed_size_of(inner, space)
    Sized(n, inner) => n.max(packed_size_of(inner, space))
    _ => size_of(layout, space)
  }
}

///|
/// Element stride of an array-like layout in an address space:
/// `ArrayOf` rounds the element size up to the array alignment
/// (which differs between uniform and storage), `DisarrayOf` is
/// packed (`stride = packed element size`). For non-array layouts
/// this is the member footprint (`size_of`), except that
/// `Aligned`/`Sized` delegating to an array report the array stride.
pub fn stride_of(layout : Layout, space : AddressSpace) -> Int32 {
  match layout {
    ArrayOf(elem, _) => round_up(size_of(elem, space), align_of(layout, space))
    // Same rule as `ArrayOf` without a count: element size rounded
    // up to the array alignment (= element alignment here). For an
    // element whose size is already alignment-rounded (scalars,
    // vec2/vec4, matrices, structs) this equals
    // `stride_of(elem, space)`; for `vec3*`-style elements it is
    // the WGSL array stride (e.g. vec3f: 12 -> 16), not the bare
    // element size.
    RuntimeArrayOf(elem) =>
      round_up(size_of(elem, space), align_of(layout, space))
    DisarrayOf(elem, _) => packed_size_of(elem, space)
    Aligned(_, inner) => stride_of(inner, space)
    Sized(_, inner) =>
      match inner {
        ArrayOf(_, _) | DisarrayOf(_, _) | RuntimeArrayOf(_) =>
          stride_of(inner, space)
        _ => size_of(layout, space)
      }
    StructOf(_, fields) =>
      round_up(struct_end_offset(fields, space), align_of(layout, space))
    _ => size_of(layout, space)
  }
}

///|
/// Byte size of a value of this layout (for structs: rounded up to the
/// struct alignment, as WGSL requires; for `Sized(n, x)`:
/// `max(n, size_of(x))`; for `Aligned`: the inner size).
pub fn size_of(layout : Layout, space : AddressSpace) -> Int32 {
  match layout {
    F32 | I32 | U32 | Bool | AtomicU32 | AtomicI32 => 4
    F16 | U16 => 2
    Vec2f | Vec2i | Vec2u | Vec2b | AtomicVec2u => 8
    Vec3f | Vec3i | Vec3u | Vec3b => 12
    Vec4f | Vec4i | Vec4u | Vec4b => 16
    Vec2h => 4
    Vec3h => 6
    Vec4h => 8
    Mat2f => 16
    Mat3f => 48
    Mat4f => 64
    RawBuffer(n) => n.max(0)
    VertexPacked(fmt) => fmt.byte_size()
    ArrayOf(_, count) => stride_of(layout, space) * count.max(0)
    // Fixed size only: runtime elements are sized at buffer
    // creation (`stride_of * count`), not here.
    RuntimeArrayOf(_) => 0
    DisarrayOf(elem, count) => packed_size_of(elem, space) * count.max(0)
    StructOf(_, fields) =>
      round_up(struct_end_offset(fields, space), align_of(layout, space))
    UnstructOf(_) => packed_size_of(layout, space)
    Aligned(_, inner) => size_of(inner, space)
    Sized(n, inner) => n.max(size_of(inner, space))
  }
}

///|
fn struct_end_offset(
  fields : Array[(String, Layout)],
  space : AddressSpace,
) -> Int32 {
  let mut cursor = 0
  for (_, fty) in fields {
    // WGSL uniform address-space rule (SS14.4.2): a struct-typed
    // member is aligned to at least 16 bytes and occupies a
    // multiple-of-16 footprint. (naga-verified.)
    let nested_struct = space == Uniform && is_struct_layout(fty)
    let base_a = align_of(fty, space)
    let a = if nested_struct { base_a.max(16) } else { base_a }
    cursor = round_up(cursor, a)
    let footprint = size_of(fty, space)
    cursor += if nested_struct { round_up(footprint, 16) } else { footprint }
  }
  cursor
}

///|
fn struct_layout(
  fields : Array[(String, Layout)],
  space : AddressSpace,
) -> (Int32, Array[Int32]) {
  let offsets : Array[Int32] = Array(capacity=fields.length())
  let mut cursor = 0
  for (_, fty) in fields {
    // WGSL uniform address-space rule (SS14.4.2): a struct-typed
    // member is aligned to at least 16 bytes and occupies a
    // multiple-of-16 footprint. (naga-verified.)
    let nested_struct = space == Uniform && is_struct_layout(fty)
    let base_a = align_of(fty, space)
    let a = if nested_struct { base_a.max(16) } else { base_a }
    cursor = round_up(cursor, a)
    offsets.push(cursor)
    // Member footprint is the field's full WGSL size (an `ArrayOf`
    // member occupies stride * count, a `Sized` member its forced
    // size); alignment padding before the next member comes from
    // rounding `cursor` up to that member's alignment above.
    let footprint = size_of(fty, space)
    cursor += if nested_struct { round_up(footprint, 16) } else { footprint }
  }
  (cursor, offsets)
}

///|

///|
/// Field offsets of a struct layout, in declaration order. A
/// `RuntimeArrayOf` member occupies 0 fixed bytes here (its
/// elements are runtime-sized and live at `stride_of` offsets
/// from the member offset in `pack`/`unpack`), so a following
/// member's offset is computed as if the array were empty —
/// deterministic, but WGSL only allows runtime arrays last.
pub fn field_offsets(
  fields : Array[(String, Layout)],
  space : AddressSpace,
) -> Array[Int32] {
  let (_, offsets) = struct_layout(fields, space)
  offsets
}

///|
/// WGSL type expression for a layout. `Aligned`/`Sized` are
/// layout-only overrides and report the inner type. `UnstructOf`
/// has no name of its own in this schema layer; it reports the
/// placeholder struct name `Unstruct` used by `wgsl_struct`.
/// `DisarrayOf` shares `ArrayOf`'s WGSL spelling (its packing
/// differs, its declaration does not).
pub fn wgsl_type(layout : Layout) -> String {
  match layout {
    F32 => "f32"
    I32 => "i32"
    U32 => "u32"
    Bool => "bool"
    F16 => "f16"
    Vec2f => "vec2f"
    Vec3f => "vec3f"
    Vec4f => "vec4f"
    Vec2i => "vec2<i32>"
    Vec3i => "vec3<i32>"
    Vec4i => "vec4<i32>"
    Vec2u => "vec2<u32>"
    Vec3u => "vec3<u32>"
    Vec4u => "vec4<u32>"
    Vec2h => "vec2<f16>"
    Vec3h => "vec3<f16>"
    Vec4h => "vec4<f16>"
    Mat2f => "mat2x2<f32>"
    Mat3f => "mat3x3<f32>"
    Mat4f => "mat4x4f"
    ArrayOf(elem, count) => "array<\{wgsl_type(elem)}, \{count}>"
    RuntimeArrayOf(elem) => "array<\{wgsl_type(elem)}>"
    DisarrayOf(elem, count) => "array<\{wgsl_type(elem)}, \{count}>"
    StructOf(name, _) => name
    UnstructOf(_) => "Unstruct"
    U16 => "u16"
    AtomicU32 => "atomic<u32>"
    AtomicI32 => "atomic<i32>"
    AtomicVec2u => "atomic<vec2u>"
    Vec2b => "vec2<bool>"
    Vec3b => "vec3<bool>"
    Vec4b => "vec4<bool>"
    RawBuffer(n) => "array<u32, \{(n.max(0) + 3) / 4}>"
    VertexPacked(fmt) => fmt.wgsl_vertex_type()
    Aligned(_, inner) => wgsl_type(inner)
    Sized(_, inner) => wgsl_type(inner)
  }
}

///|
/// Whether a layout is a loose/packed vertex-only form (`VertexPacked`,
/// `DisarrayOf`, `UnstructOf`, through `Aligned`/`Sized`).
pub fn is_loose(layout : Layout) -> Bool {
  match layout {
    VertexPacked(_) | DisarrayOf(_, _) | UnstructOf(_) => true
    Aligned(_, inner) | Sized(_, inner) => is_loose(inner)
    _ => false
  }
}

///|
/// WGSL struct body shared by `StructOf` and `UnstructOf` (the
/// declaration syntax is identical; packing is a size/offset
/// property). Normal members rely on WGSL's automatic struct
/// padding. `Aligned`/`Sized` wrappers lower to native WGSL
/// `@align(n)` / `@size(n)` member attributes (synthetic padding
/// members would be invalid WGSL: there is no `u8` type and
/// uniform array strides are always 16 bytes); WGSL's own layout
/// engine then reproduces the offsets `field_offsets` computes
/// host-side. Struct and field names pass through the WGSL
/// emit-name guard (reserved words gain a trailing underscore).
fn emit_struct_decl(
  name : String,
  fields : Array[(String, Layout)],
  uniform_space~ : Bool = false,
) -> String {
  let b = StringBuilder()
  b.write_string("struct \{wgsl_emit_name(name)} {\n")
  for i in 0..<fields.length() {
    let (fname, fty) = fields[i]
    // Unwrap Aligned/Sized wrappers into native WGSL member
    // attributes (spelling the padding as synthetic members would
    // be invalid WGSL: there is no `u8` type, and uniform arrays
    // require 16-byte strides). WGSL's own layout engine then
    // reproduces the offsets `field_offsets` computed host-side.
    let (attrs, inner) = member_attrs(fty, uniform_space~)
    b.write_string("  \{attrs}\{wgsl_emit_name(fname)}: \{wgsl_type(inner)},\n")
  }
  b.write_string("}")
  b.to_string()
}

///|
/// Extract `@align(n)` / `@size(n)` member-attribute text from
/// `Aligned`/`Sized` wrappers around a field layout, returning the
/// attribute prefix (with trailing space, empty when unwrapped)
/// and the inner layout. Nested wrappers merge into a single
/// attribute each: the emitted align is the max over every
/// nested `Aligned` bound and the inner layout's alignment, the
/// emitted size the max over every nested `Sized` bound and the
/// inner layout's size (clamped here in `Storage`, the space
/// with no uniform-only bumps — a bound that is legal in
/// `Uniform` is already >= the uniform natural align/size via
/// `is_host_shareable`, and a `Storage`-only layout must emit
/// its storage-natural values to match host packing).
fn member_attrs_collect(
  layout : Layout,
  max_align : Int32,
  max_size : Int32,
) -> (Int32, Int32, Layout) {
  match layout {
    Aligned(n, inner) => member_attrs_collect(inner, max_align.max(n), max_size)
    Sized(n, inner) => member_attrs_collect(inner, max_align, max_size.max(n))
    other => (max_align, max_size, other)
  }
}

///|
fn member_attrs(
  layout : Layout,
  uniform_space~ : Bool = false,
) -> (String, Layout) {
  let (bound_align, bound_size, innermost) = member_attrs_collect(layout, 0, 0)
  let space : AddressSpace = if uniform_space { Uniform } else { Storage }
  let nat_align = align_of(innermost, space)
  let need_uniform_struct_align = uniform_space &&
    is_struct_layout(innermost) &&
    nat_align < 16
  let attrs = StringBuilder()
  if bound_align > 0 || need_uniform_struct_align {
    let min_al = if uniform_space && is_struct_layout(innermost) {
      16
    } else {
      nat_align
    }
    let emitted = bound_align.max(nat_align).max(min_al)
    attrs.write_string("@align(\{emitted}) ")
  }
  let need_uniform_struct_size = uniform_space &&
    is_struct_layout(innermost) &&
    size_of(innermost, Uniform) % 16 != 0
  if bound_size > 0 || need_uniform_struct_size {
    let nat = size_of(innermost, space)
    let min_sz = if need_uniform_struct_size { round_up(nat, 16) } else { nat }
    let emitted = bound_size.max(min_sz)
    attrs.write_string("@size(\{emitted}) ")
  }
  (attrs.to_string(), innermost)
}

///|
/// WGSL struct definition for a `StructOf` layout (other layouts
/// produce the empty string). `UnstructOf` emits the same syntax
/// under the placeholder name `Unstruct` (it carries no name in
/// this layer); its packed offsets are a `pack`/`size_of` property,
/// not something WGSL struct layout would reproduce.
pub fn wgsl_struct(layout : Layout) -> String {
  match layout {
    StructOf(name, fields) => emit_struct_decl(name, fields)
    UnstructOf(fields) => emit_struct_decl("Unstruct", fields)
    _ => ""
  }
}

///|
/// Whether WGSL allows this layout in a host-shareable buffer in
/// the given space. `Bool` is not host-shareable (and there are no
/// bool-vector layouts in this layer). `UnstructOf`/`DisarrayOf`
/// are packed vertex-only forms, so they are not shareable in
/// either uniform or storage; the space parameter is part of the
/// signature for symmetry with `size_of`/`align_of` and future
/// vertex-space modeling. `Aligned`/`Sized` defer to their inner
/// layout (with their bounds validated against the inner
/// alignment/size and, for `Aligned`, any runtime-array
/// allowance passed through). In `Uniform`, a struct-typed field
/// must be wrapped in `Aligned(n, ...)` with `n >= 16` (see
/// `uniform_nested_struct_ok`). `f16` layouts report shareable
/// (using them in WGSL additionally requires the `shader-f16`
/// feature).
pub fn is_host_shareable(layout : Layout, space : AddressSpace) -> Bool {
  match layout {
    // Top-level runtime array: storage only (WGSL SS11.3).
    RuntimeArrayOf(elem) =>
      match space {
        Uniform => false
        Storage => host_shareable_inner(elem, space, false)
      }
    StructOf(_, fields) => {
      if fields.length() == 0 {
        return false
      }
      let mut ok = true
      for i in 0..<fields.length() {
        let allow_rt = space == Storage && i == fields.length() - 1
        if space == Uniform && !uniform_nested_struct_ok(fields[i].1) {
          ok = false
        }
        if !host_shareable_inner(fields[i].1, space, allow_rt) {
          ok = false
        }
      }
      ok
    }
    _ => host_shareable_inner(layout, space, false)
  }
}

///|
/// Whether `layout` may appear nested inside another layout in
/// `space`. `allow_runtime` permits a trailing `RuntimeArrayOf`
/// (top-level struct's last member, storage only); every other
/// nesting of runtime arrays is WGSL-illegal.
fn host_shareable_inner(
  layout : Layout,
  space : AddressSpace,
  allow_runtime : Bool,
) -> Bool {
  match layout {
    Bool | U16 | Vec2b | Vec3b | Vec4b | VertexPacked(_) => false
    AtomicU32 | AtomicI32 | AtomicVec2u => space == Storage
    RawBuffer(n) => n > 0 && n % 4 == 0
    RuntimeArrayOf(elem) =>
      allow_runtime &&
      !has_layout_decorator(elem) &&
      host_shareable_inner(elem, space, false)
    ArrayOf(elem, count) =>
      count >= 1 &&
      !has_layout_decorator(elem) &&
      host_shareable_inner(elem, space, false) &&
      (match space {
        // WGSL uniform arrays require a 16-byte-multiple stride,
        // computed with uniform-space stride/alignment rules
        // (the `%16` rule), not storage strides.
        Uniform => stride_of(ArrayOf(elem, count), Uniform) % 16 == 0
        Storage => true
      })
    DisarrayOf(_, _) => false
    StructOf(_, fields) => {
      if fields.length() == 0 {
        return false
      }
      let mut ok = true
      for (_, f) in fields {
        if space == Uniform && !uniform_nested_struct_ok(f) {
          ok = false
        }
        if !host_shareable_inner(f, space, false) {
          ok = false
        }
      }
      ok
    }
    UnstructOf(_) => false
    Aligned(n, inner) =>
      n > 0 &&
      (n & (n - 1)) == 0 &&
      n >= align_of(inner, space) &&
      host_shareable_inner(inner, space, allow_runtime)
    Sized(n, inner) =>
      n >= size_of(inner, space) && host_shareable_inner(inner, space, false)
    _ => true
  }
}

///|
fn is_struct_layout(layout : Layout) -> Bool {
  match layout {
    StructOf(_, _) => true
    Aligned(_, inner) => is_struct_layout(inner)
    Sized(_, inner) => is_struct_layout(inner)
    _ => false
  }
}

///|
/// Uniform-space nested-struct gate: in `Uniform`, a struct-typed
/// field must be wrapped in `Aligned(n, StructOf)` with
/// `n >= 16`. `struct_layout` pads uniform nested-struct offsets
/// to 16 bytes host-side, but `wgsl_struct` can only reproduce
/// that padding via the member's `@align(n)` attribute — a bare
/// (or `Sized`-only) nested struct would pack differently in
/// WGSL (and violate uniform layout rules). Non-struct fields
/// always pass. Storage imposes no such rule.
fn uniform_nested_struct_ok(field : Layout) -> Bool {
  if !is_struct_layout(field) {
    return true
  }
  let (bound_align, _, innermost) = member_attrs_collect(field, 0, 0)
  is_struct_layout(innermost) && bound_align >= 16
}

///|
/// A schema value to pack. Field-less scalars are the leaves;
/// `VecOf` carries flattened components (2/3/4, or 4/9/16 for
/// matrices, column-major), `FieldsOf` struct members in
/// declaration order, `ElemsOf` array items. Integer-vector
/// components travel in `VecOf` as `Double`s and are truncated to
/// i32/u32 on pack (exact for all i32/u32 values well within f64
/// integer precision); `ScalarH` carries raw f16 bits, while
/// `ScalarF`/`VecOf` doubles pack into f16 layouts via conversion.
#derive(Eq, Debug)
pub(all) enum Value {
  ScalarF(Double)
  ScalarI(Int64)
  ScalarU(UInt32)
  ScalarB(Bool)
  ScalarH(UInt16)
  VecOf(Array[Double])
  FieldsOf(Array[Value])
  ElemsOf(Array[Value])
}

///|
fn put_u16_le(writer : @gpu.ByteWriter, v : UInt16) -> Unit {
  writer.put_u8(v.to_byte())
  writer.put_u8((v >> 8).to_byte())
}

///|
fn double_to_f16_bits(v : Double) -> UInt16 {
  let bits = v.reinterpret_as_uint64()
  let sign = ((bits >> 63) & 1UL).to_uint() << 15
  let exp = ((bits >> 52) & 0x7FFUL).to_int()
  let frac = bits & 0x000F_FFFF_FFFF_FFFFUL
  if exp == 0x7FF {
    if frac == 0UL {
      return (sign | 0x7C00U).to_uint16()
    }
    let payload = ((frac >> 42) & 0x3FFUL).to_uint()
    return (sign | 0x7E00U | payload).to_uint16()
  }
  if exp == 0 {
    return sign.to_uint16()
  }
  let unbiased = exp - 1023
  if unbiased > 15 {
    return (sign | 0x7C00U).to_uint16()
  }
  if unbiased < -25 {
    return sign.to_uint16()
  }
  if unbiased >= -14 {
    let shift = 42
    let mant = (frac >> shift).to_uint()
    let rem = frac & ((1UL << shift) - 1UL)
    let half = 1UL << (shift - 1)
    let round_up = rem > half || (rem == half && (mant & 1U) != 0U)
    let mut out_mant = mant + (if round_up { 1U } else { 0U })
    let mut out_exp = unbiased + 15
    if out_mant >= 1024U {
      out_mant = 0U
      out_exp += 1
      if out_exp >= 31 {
        return (sign | 0x7C00U).to_uint16()
      }
    }
    return (sign | (out_exp.reinterpret_as_uint() << 10) | out_mant).to_uint16()
  }
  // Subnormal f16: unbiased in [-25, -15].
  let sig = (1UL << 52) | frac
  let shift = 28 - unbiased
  let mant = (sig >> shift).to_uint()
  let rem = sig & ((1UL << shift) - 1UL)
  let half = 1UL << (shift - 1)
  let round_up = rem > half || (rem == half && (mant & 1U) != 0U)
  let out_mant = mant + (if round_up { 1U } else { 0U })
  (sign | out_mant).to_uint16()
}

///|
fn pad_to(writer : @gpu.ByteWriter, offset : Int32) -> Unit {
  let mut cur = writer.length()
  if offset <= cur {
    return
  }
  writer.reserve(offset - cur)
  while cur + 4 <= offset {
    writer.put_u32(0U)
    cur += 4
  }
  while cur < offset {
    writer.put_u8(b'\x00')
    cur += 1
  }
}

///|
fn require_len(xs_len : Int32, expected : Int32, label : String) -> Unit {
  if xs_len != expected {
    abort(
      "TypeGpu schema pack: expected " +
      expected.to_string() +
      " components for " +
      label +
      ", got " +
      xs_len.to_string(),
    )
  }
}

///|

///|
fn pack_round_symmetric(x : Double) -> Int32 {
  if x >= 0.0 {
    (x + 0.5).floor().to_int()
  } else {
    -(0.5 - x).floor().to_int()
  }
}

///|
fn pack_clamp(x : Double, lo : Double, hi : Double) -> Double {
  if x < lo {
    lo
  } else if x > hi {
    hi
  } else {
    x
  }
}

///|
fn pack_vertex_packed(
  writer : @gpu.ByteWriter,
  fmt : VertexPackedFormat,
  xs : Array[Double],
) -> Unit {
  require_len(xs.length(), fmt.component_count(), fmt.name())
  match fmt {
    Unorm8x2 | Unorm8x4 =>
      for x in xs {
        let q = pack_round_symmetric(pack_clamp(x, 0.0, 1.0) * 255.0)
        writer.put_u8(q.max(0).min(255).to_byte())
      }
    Snorm8x2 | Snorm8x4 =>
      for x in xs {
        let q = pack_round_symmetric(pack_clamp(x, -1.0, 1.0) * 127.0)
        writer.put_u8((q.max(-127).min(127) & 0xFF).to_byte())
      }
    Uint8x2 | Uint8x4 =>
      for x in xs {
        let q = pack_clamp(x.trunc(), 0.0, 255.0).to_int()
        writer.put_u8((q.max(0).min(255) & 0xFF).to_byte())
      }
    Sint8x2 | Sint8x4 =>
      for x in xs {
        let q = pack_clamp(x.trunc(), -128.0, 127.0).to_int()
        writer.put_u8((q.max(-128).min(127) & 0xFF).to_byte())
      }
    Unorm16x2 | Unorm16x4 =>
      for x in xs {
        let q = pack_round_symmetric(pack_clamp(x, 0.0, 1.0) * 65535.0)
        put_u16_le(writer, q.max(0).min(65535).to_uint16())
      }
    Snorm16x2 | Snorm16x4 =>
      for x in xs {
        let q = pack_round_symmetric(pack_clamp(x, -1.0, 1.0) * 32767.0)
        put_u16_le(writer, (q.max(-32767).min(32767) & 0xFFFF).to_uint16())
      }
    Uint16x2 | Uint16x4 =>
      for x in xs {
        let q = pack_clamp(x.trunc(), 0.0, 65535.0).to_int()
        put_u16_le(writer, (q.max(0).min(65535) & 0xFFFF).to_uint16())
      }
    Sint16x2 | Sint16x4 =>
      for x in xs {
        let q = pack_clamp(x.trunc(), -32768.0, 32767.0).to_int()
        put_u16_le(writer, (q.max(-32768).min(32767) & 0xFFFF).to_uint16())
      }
    Unorm10_10_10_2 => {
      let r = pack_round_symmetric(pack_clamp(xs[0], 0.0, 1.0) * 1023.0)
        .max(0)
        .min(1023)
        .reinterpret_as_uint()
      let g = pack_round_symmetric(pack_clamp(xs[1], 0.0, 1.0) * 1023.0)
        .max(0)
        .min(1023)
        .reinterpret_as_uint()
      let b = pack_round_symmetric(pack_clamp(xs[2], 0.0, 1.0) * 1023.0)
        .max(0)
        .min(1023)
        .reinterpret_as_uint()
      let a = pack_round_symmetric(pack_clamp(xs[3], 0.0, 1.0) * 3.0)
        .max(0)
        .min(3)
        .reinterpret_as_uint()
      writer.put_u32(r | (g << 10) | (b << 20) | (a << 30))
    }
    Unorm8x4Bgra => {
      let r = pack_round_symmetric(pack_clamp(xs[0], 0.0, 1.0) * 255.0)
        .max(0)
        .min(255)
        .to_byte()
      let g = pack_round_symmetric(pack_clamp(xs[1], 0.0, 1.0) * 255.0)
        .max(0)
        .min(255)
        .to_byte()
      let b = pack_round_symmetric(pack_clamp(xs[2], 0.0, 1.0) * 255.0)
        .max(0)
        .min(255)
        .to_byte()
      let a = pack_round_symmetric(pack_clamp(xs[3], 0.0, 1.0) * 255.0)
        .max(0)
        .min(255)
        .to_byte()
      writer.put_u8(b)
      writer.put_u8(g)
      writer.put_u8(r)
      writer.put_u8(a)
    }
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
    (I32, ScalarI(v)) | (AtomicI32, ScalarI(v)) => writer.put_i32(v.to_int())
    (U32, ScalarU(v)) | (AtomicU32, ScalarU(v)) => writer.put_u32(v)
    (U16, ScalarU(v)) => put_u16_le(writer, (v & 0xFFFFU).to_uint16())
    (Bool, ScalarB(b)) => writer.put_u32(if b { 1U } else { 0U })
    (Vec2b, VecOf(xs)) => {
      require_len(xs.length(), 2, "vec2<bool>")
      for x in xs {
        writer.put_u32(if x != 0.0 { 1U } else { 0U })
      }
    }
    (Vec3b, VecOf(xs)) => {
      require_len(xs.length(), 3, "vec3<bool>")
      for x in xs {
        writer.put_u32(if x != 0.0 { 1U } else { 0U })
      }
    }
    (Vec4b, VecOf(xs)) => {
      require_len(xs.length(), 4, "vec4<bool>")
      for x in xs {
        writer.put_u32(if x != 0.0 { 1U } else { 0U })
      }
    }
    (RawBuffer(n), ElemsOf(items)) => {
      let sz = n.max(0)
      if items.length() > sz {
        abort(
          "TypeGpu schema pack: raw buffer size \{sz} exceeded by \{items.length()} items",
        )
      }
      for item in items {
        match item {
          ScalarU(b) => writer.put_u8((b & 0xFFU).to_byte())
          _ => abort("TypeGpu schema pack: RawBuffer expects ScalarU bytes")
        }
      }
      for _ in items.length()..<sz {
        writer.put_u8(b'\x00')
      }
    }
    (RawBuffer(n), ScalarU(b)) => {
      let byte_val = (b & 0xFFU).to_byte()
      for _ in 0..<n.max(0) {
        writer.put_u8(byte_val)
      }
    }
    (VertexPacked(fmt), VecOf(xs)) => pack_vertex_packed(writer, fmt, xs)
    (F16, ScalarF(v)) => put_u16_le(writer, double_to_f16_bits(v))
    (F16, ScalarH(bits)) => put_u16_le(writer, bits)
    (Vec2f, VecOf(xs)) => {
      require_len(xs.length(), 2, "vec2f")
      writer.put_f32_double(xs[0])
      writer.put_f32_double(xs[1])
    }
    // No tail pad here: container offsets/strides supply it, so a
    // following struct field lands at its computed offset.
    (Vec3f, VecOf(xs)) => {
      require_len(xs.length(), 3, "vec3f")
      writer.put_f32_double(xs[0])
      writer.put_f32_double(xs[1])
      writer.put_f32_double(xs[2])
    }
    (Vec4f, VecOf(xs)) => {
      require_len(xs.length(), 4, "vec4f")
      for x in xs {
        writer.put_f32_double(x)
      }
    }
    (Vec2i, VecOf(xs)) => {
      require_len(xs.length(), 2, "vec2i")
      writer.put_i32(xs[0].to_int64().to_int())
      writer.put_i32(xs[1].to_int64().to_int())
    }
    (Vec3i, VecOf(xs)) => {
      require_len(xs.length(), 3, "vec3i")
      writer.put_i32(xs[0].to_int64().to_int())
      writer.put_i32(xs[1].to_int64().to_int())
      writer.put_i32(xs[2].to_int64().to_int())
    }
    (Vec4i, VecOf(xs)) => {
      require_len(xs.length(), 4, "vec4i")
      for x in xs {
        writer.put_i32(x.to_int64().to_int())
      }
    }
    (Vec2u, VecOf(xs)) | (AtomicVec2u, VecOf(xs)) => {
      require_len(xs.length(), 2, "vec2u")
      writer.put_u32(xs[0].to_int64().to_uint())
      writer.put_u32(xs[1].to_int64().to_uint())
    }
    (Vec3u, VecOf(xs)) => {
      require_len(xs.length(), 3, "vec3u")
      writer.put_u32(xs[0].to_int64().to_uint())
      writer.put_u32(xs[1].to_int64().to_uint())
      writer.put_u32(xs[2].to_int64().to_uint())
    }
    (Vec4u, VecOf(xs)) => {
      require_len(xs.length(), 4, "vec4u")
      for x in xs {
        writer.put_u32(x.to_int64().to_uint())
      }
    }
    (Vec2h, VecOf(xs)) => {
      require_len(xs.length(), 2, "vec2h")
      put_u16_le(writer, double_to_f16_bits(xs[0]))
      put_u16_le(writer, double_to_f16_bits(xs[1]))
    }
    (Vec3h, VecOf(xs)) => {
      require_len(xs.length(), 3, "vec3h")
      put_u16_le(writer, double_to_f16_bits(xs[0]))
      put_u16_le(writer, double_to_f16_bits(xs[1]))
      put_u16_le(writer, double_to_f16_bits(xs[2]))
    }
    (Vec4h, VecOf(xs)) => {
      require_len(xs.length(), 4, "vec4h")
      for x in xs {
        put_u16_le(writer, double_to_f16_bits(x))
      }
    }
    (Mat2f, VecOf(xs)) => {
      require_len(xs.length(), 4, "mat2x2f")
      for x in xs {
        writer.put_f32_double(x)
      }
    }
    (Mat3f, VecOf(xs)) => {
      require_len(xs.length(), 9, "mat3x3f")
      // Column-major with each vec3f column padded to its 16B stride.
      for c in 0..<3 {
        writer.put_f32_double(xs[c * 3])
        writer.put_f32_double(xs[c * 3 + 1])
        writer.put_f32_double(xs[c * 3 + 2])
        writer.put_f32_double(0.0)
      }
    }
    (Mat4f, VecOf(xs)) => {
      require_len(xs.length(), 16, "mat4x4f")
      for x in xs {
        writer.put_f32_double(x)
      }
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
    (RuntimeArrayOf(elem), ElemsOf(items)) => {
      // Same stride layout as `ArrayOf` (elements at
      // `stride_of(runtime, space)` from the field offset), but
      // the element count is the value's own length: `size_of`
      // is 0, so `pack`'s final pad-to-size is a no-op and the
      // result is exactly `items.length() * stride` bytes.
      // `declare.unpack` mirrors this by inferring the count
      // from the remaining buffer length.
      let stride = stride_of(layout, space)
      for item in items {
        let start = writer.length()
        pack_into(writer, elem, item, space)
        pad_to(writer, start + stride)
      }
    }
    (DisarrayOf(elem, count), ElemsOf(items)) =>
      // Packed: elements back-to-back at their raw sizes.
      for i in 0..<count {
        match items.get(i) {
          Some(item) => pack_into(writer, elem, item, space)
          None => pad_to(writer, writer.length() + packed_size_of(elem, space))
        }
      }
    (StructOf(sname, fields), FieldsOf(values)) => {
      require_len(values.length(), fields.length(), "struct " + sname)
      let base = writer.length()
      let mut cursor = 0
      for i in 0..<fields.length() {
        let fty = fields[i].1
        let nested_struct = space == Uniform && is_struct_layout(fty)
        let base_a = align_of(fty, space)
        let a = if nested_struct { base_a.max(16) } else { base_a }
        cursor = round_up(cursor, a)
        pad_to(writer, base + cursor)
        pack_into(writer, fty, values[i], space)
        let footprint = size_of(fty, space)
        cursor += if nested_struct {
          round_up(footprint, 16)
        } else {
          footprint
        }
      }
    }
    (UnstructOf(fields), FieldsOf(values)) => {
      require_len(values.length(), fields.length(), "unstruct")
      let base = writer.length()
      let mut cursor = 0
      for i in 0..<fields.length() {
        let fty = fields[i].1
        pad_to(writer, base + cursor)
        pack_into(writer, fty, values[i], space)
        cursor += packed_size_of(fty, space)
      }
    }
    (Aligned(_, inner), value) => pack_into(writer, inner, value, space)
    (Sized(n, inner), value) => {
      let start = writer.length()
      pack_into(writer, inner, value, space)
      pad_to(writer, start + n.max(size_of(inner, space)))
    }
    _ => abort("TypeGpu schema pack: value/layout mismatch")
  }
}

///|
fn runtime_stride_if_runtime(layout : Layout, space : AddressSpace) -> Int32? {
  let mut cur = layout
  for ;; {
    match cur {
      RuntimeArrayOf(_) => return Some(stride_of(cur, space))
      Aligned(_, inner) | Sized(_, inner) => cur = inner
      _ => return None
    }
  }
}

///|
fn pack_capacity_hint(
  layout : Layout,
  value : Value,
  space : AddressSpace,
) -> Int32 {
  match (layout, value) {
    (RuntimeArrayOf(_), ElemsOf(items)) =>
      stride_of(layout, space) * items.length()
    (StructOf(_, fields), FieldsOf(values)) => {
      let base = size_of(layout, space)
      if fields.length() > 0 && values.length() == fields.length() {
        let last_idx = fields.length() - 1
        match
          (
            runtime_stride_if_runtime(fields[last_idx].1, space),
            values[last_idx],
          ) {
          (Some(stride), ElemsOf(items)) => base + stride * items.length()
          _ => base
        }
      } else {
        base
      }
    }
    _ => size_of(layout, space)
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
  let writer = @gpu.ByteWriter::new(
    capacity=pack_capacity_hint(layout, value, space).max(16),
  )
  pack_into(writer, layout, value, space)
  pad_to(writer, size_of(layout, space))
  writer.bytes_view().to_owned()
}
