///|
/// Schema serialization compatible with TS TypeGPU's
/// `serial/serializeDataSchema` wire format
/// (`SerializedDataSchema`): leaf types as
/// `{"type":"d","key":<d-namespaced name>}`, composites as
/// `array`/`disarray`/`struct`/`unstruct`, wrappers as
/// `decorated` with `align`/`size` attribs. Struct names are not
/// part of the TS wire format (dropped on serialize; restored
/// structs carry an empty name — layout/size semantics are
/// unaffected). Location/interpolate/builtin/invariant data
/// attribs and texture/atomic schemas belong to the `WgslType`
/// domain in this port (attribs live on `ParamAttr`/`RetField`,
/// textures/atomics on `WgslType`); deserializing them here
/// aborts loudly instead of silently dropping information.

///|
fn leaf_key_of(layout : Layout) -> String? {
  match layout {
    F32 => Some("f32")
    I32 => Some("i32")
    U32 => Some("u32")
    Bool => Some("bool")
    F16 => Some("f16")
    Vec2f => Some("vec2f")
    Vec3f => Some("vec3f")
    Vec4f => Some("vec4f")
    Vec2i => Some("vec2i")
    Vec3i => Some("vec3i")
    Vec4i => Some("vec4i")
    Vec2u => Some("vec2u")
    Vec3u => Some("vec3u")
    Vec4u => Some("vec4u")
    Vec2h => Some("vec2h")
    Vec3h => Some("vec3h")
    Vec4h => Some("vec4h")
    Mat2f => Some("mat2x2f")
    Mat3f => Some("mat3x3f")
    Mat4f => Some("mat4x4f")
    AtomicU32 => Some("atomic<u32>")
    AtomicI32 => Some("atomic<i32>")
    AtomicVec2u => Some("atomic<vec2u>")
    U16 => Some("u16")
    Vec2b => Some("vec2<bool>")
    Vec3b => Some("vec3<bool>")
    Vec4b => Some("vec4<bool>")
    VertexPacked(fmt) => Some(fmt.name())
    _ => None
  }
}

///|
fn layout_of_key(key : String) -> Layout {
  match key {
    "f32" => F32
    "i32" => I32
    "u32" => U32
    "u16" => U16
    "bool" => Bool
    "f16" => F16
    "atomic<u32>" => AtomicU32
    "atomic<i32>" => AtomicI32
    "atomic<vec2u>" => AtomicVec2u
    "vec2<bool>" => Vec2b
    "vec3<bool>" => Vec3b
    "vec4<bool>" => Vec4b
    "vec2f" => Vec2f
    "vec3f" => Vec3f
    "vec4f" => Vec4f
    "vec2i" => Vec2i
    "vec3i" => Vec3i
    "vec4i" => Vec4i
    "vec2u" => Vec2u
    "vec3u" => Vec3u
    "vec4u" => Vec4u
    "vec2h" => Vec2h
    "vec3h" => Vec3h
    "vec4h" => Vec4h
    "mat2x2f" => Mat2f
    "mat3x3f" => Mat3f
    "mat4x4f" => Mat4f
    _ =>
      match vertex_packed_from_name(key) {
        Some(fmt) => VertexPacked(fmt)
        None =>
          abort(
            "TypeGpu serial: unknown data schema key '" +
            key +
            "' (texture/atomic keys live in the WgslType domain)",
          )
      }
  }
}

///|
fn write_json_escaped(s : String, out : StringBuilder) -> Unit {
  let len = s.length()
  let mut seg_start = 0
  for i = 0; i < len; i = i + 1 {
    let cu = s.code_unit_at(i).to_int()
    if cu < 0x20 || cu == 0x22 || cu == 0x5C {
      if i > seg_start {
        out.write_view(s.clamped_view(start=seg_start, end=i))
      }
      match cu {
        0x22 => out.write_string("\\\"")
        0x5C => out.write_string("\\\\")
        0x08 => out.write_string("\\b")
        0x0C => out.write_string("\\f")
        0x0A => out.write_string("\\n")
        0x0D => out.write_string("\\r")
        0x09 => out.write_string("\\t")
        _ => {
          let hex = "0123456789abcdef"
          out.write_string("\\u00")
          out.write_char(hex.code_unit_at((cu >> 4) & 0xF).unsafe_to_char())
          out.write_char(hex.code_unit_at(cu & 0xF).unsafe_to_char())
        }
      }
      seg_start = i + 1
    }
  }
  if seg_start == 0 {
    out.write_string(s)
  } else if seg_start < len {
    out.write_view(s.clamped_view(start=seg_start, end=len))
  }
}

///|
fn write_schema_props(
  fields : Array[(String, Layout)],
  out : StringBuilder,
) -> Unit {
  for i in 0..<fields.length() {
    if i > 0 {
      out.write_char(',')
    }
    out.write_string("[\"")
    write_json_escaped(fields[i].0, out)
    out.write_string("\",")
    write_schema_json(fields[i].1, out)
    out.write_char(']')
  }
}

///|
fn write_schema_json(layout : Layout, out : StringBuilder) -> Unit {
  match leaf_key_of(layout) {
    Some(key) => {
      out.write_string("{\"type\":\"d\",\"key\":\"")
      out.write_string(key)
      out.write_string("\"}")
    }
    None =>
      match layout {
        ArrayOf(elem, count) => {
          out.write_string("{\"type\":\"array\",\"element\":")
          write_schema_json(elem, out)
          out.write_string(",\"count\":")
          out.write_object(count)
          out.write_char('}')
        }
        DisarrayOf(elem, count) => {
          out.write_string("{\"type\":\"disarray\",\"element\":")
          write_schema_json(elem, out)
          out.write_string(",\"count\":")
          out.write_object(count)
          out.write_char('}')
        }
        StructOf(_, fields) => {
          out.write_string("{\"type\":\"struct\",\"props\":[")
          write_schema_props(fields, out)
          out.write_string("]}")
        }
        UnstructOf(fields) => {
          out.write_string("{\"type\":\"unstruct\",\"props\":[")
          write_schema_props(fields, out)
          out.write_string("]}")
        }
        Aligned(n, inner) => {
          out.write_string("{\"type\":\"decorated\",\"inner\":")
          write_schema_json(inner, out)
          out.write_string(",\"attribs\":[{\"type\":\"align\",\"value\":")
          out.write_object(n)
          out.write_string("}]}")
        }
        Sized(n, inner) => {
          out.write_string("{\"type\":\"decorated\",\"inner\":")
          write_schema_json(inner, out)
          out.write_string(",\"attribs\":[{\"type\":\"size\",\"value\":")
          out.write_object(n)
          out.write_string("}]}")
        }
        RawBuffer(n) => {
          out.write_string("{\"type\":\"buffer\",\"size\":")
          out.write_object(n)
          out.write_char('}')
        }
        RuntimeArrayOf(_) =>
          abort("TypeGpu serial: runtime-sized arrays have no serialized form")
        _ => abort("TypeGpu serial: unsupported layout")
      }
  }
}

///|
/// Serialize a `Layout` to the TS `SerializedDataSchema` JSON
/// wire format. Runtime-sized arrays have no serialized form in
/// TS either and abort.
pub fn serialize_schema(layout : Layout) -> String {
  let out = StringBuilder(capacity=256)
  write_schema_json(layout, out)
  out.to_string()
}

// ---------------------------------------------------------------------------
// Minimal JSON reader (subset grammar needed for schema payloads)
// ---------------------------------------------------------------------------

///|
priv struct JParser {
  text : String
  len : Int32
  mut pos : Int32
}

///|
fn JParser::skip_ws(self : JParser) -> Unit {
  while self.pos < self.len {
    let cu = self.text.code_unit_at(self.pos)
    if cu == 0x20 || cu == 0x09 || cu == 0x0A || cu == 0x0D {
      self.pos += 1
    } else {
      break
    }
  }
}

///|
fn JParser::expect(self : JParser, want : Int32) -> Unit {
  self.skip_ws()
  if self.pos < self.len {
    if self.text.code_unit_at(self.pos).to_int() == want {
      self.pos += 1
    } else {
      abort(
        "TypeGpu serial: expected '" +
        want.unsafe_to_char().to_string() +
        "' in JSON",
      )
    }
  } else {
    abort("TypeGpu serial: unexpected end of JSON")
  }
}

///|
fn JParser::string(self : JParser) -> String {
  self.expect(0x22)
  let seg_start = self.pos
  while self.pos < self.len {
    let cu = self.text.code_unit_at(self.pos).to_int()
    if cu == 0x22 {
      let s = self.text.clamped_view(start=seg_start, end=self.pos).to_owned()
      self.pos += 1
      return s
    } else if cu == 0x5C {
      break
    }
    self.pos += 1
  }
  if self.pos >= self.len {
    abort("TypeGpu serial: unterminated JSON string")
  }
  let b = StringBuilder()
  if self.pos > seg_start {
    b.write_view(self.text.clamped_view(start=seg_start, end=self.pos))
  }
  for ;; {
    if self.pos >= self.len {
      abort("TypeGpu serial: unterminated JSON string")
    }
    let cu = self.text.code_unit_at(self.pos).to_int()
    if cu == 0x22 {
      self.pos += 1
      return b.to_string()
    } else if cu == 0x5C {
      self.pos += 1
      if self.pos >= self.len {
        abort("TypeGpu serial: unterminated JSON string")
      }
      let esc = self.text.code_unit_at(self.pos).to_int()
      self.pos += 1
      match esc {
        0x22 => b.write_char('"')
        0x5C => b.write_char('\\')
        0x2F => b.write_char('/')
        0x6E => b.write_char('\n')
        0x74 => b.write_char('\t')
        0x72 => b.write_char('\r')
        0x62 => b.write_char('\b')
        0x66 => b.write_char('\u{000C}')
        0x75 => {
          if self.pos + 3 >= self.len {
            abort("TypeGpu serial: truncated \\u escape in JSON string")
          }
          let h3 = hex_val_cu(self.text.code_unit_at(self.pos).to_int())
          let h2 = hex_val_cu(self.text.code_unit_at(self.pos + 1).to_int())
          let h1 = hex_val_cu(self.text.code_unit_at(self.pos + 2).to_int())
          let h0 = hex_val_cu(self.text.code_unit_at(self.pos + 3).to_int())
          let code = (h3 << 12) | (h2 << 8) | (h1 << 4) | h0
          if code >= 0xD800 && code <= 0xDFFF {
            abort("TypeGpu serial: lone UTF-16 surrogate in JSON string")
          }
          b.write_char(Int32::unsafe_to_char(code))
          self.pos += 4
        }
        _ => abort("TypeGpu serial: invalid escape in JSON string")
      }
    } else {
      let run_start = self.pos
      while self.pos < self.len {
        let ch = self.text.code_unit_at(self.pos).to_int()
        if ch == 0x22 || ch == 0x5C {
          break
        }
        self.pos += 1
      }
      b.write_view(self.text.clamped_view(start=run_start, end=self.pos))
    }
  }
}

///|
fn JParser::skip_string(self : JParser) -> Unit {
  self.expect(0x22)
  while self.pos < self.len {
    let cu = self.text.code_unit_at(self.pos).to_int()
    if cu == 0x22 {
      self.pos += 1
      return
    } else if cu == 0x5C {
      self.pos += 1
      if self.pos >= self.len {
        abort("TypeGpu serial: unterminated JSON string")
      }
      let esc = self.text.code_unit_at(self.pos).to_int()
      self.pos += 1
      match esc {
        0x22 | 0x5C | 0x2F | 0x6E | 0x74 | 0x72 | 0x62 | 0x66 => ()
        0x75 => {
          if self.pos + 3 >= self.len {
            abort("TypeGpu serial: truncated \\u escape in JSON string")
          }
          let h3 = hex_val_cu(self.text.code_unit_at(self.pos).to_int())
          let h2 = hex_val_cu(self.text.code_unit_at(self.pos + 1).to_int())
          let h1 = hex_val_cu(self.text.code_unit_at(self.pos + 2).to_int())
          let h0 = hex_val_cu(self.text.code_unit_at(self.pos + 3).to_int())
          let code = (h3 << 12) | (h2 << 8) | (h1 << 4) | h0
          if code >= 0xD800 && code <= 0xDFFF {
            abort("TypeGpu serial: lone UTF-16 surrogate in JSON string")
          }
          self.pos += 4
        }
        _ => abort("TypeGpu serial: invalid escape in JSON string")
      }
    } else {
      self.pos += 1
    }
  }
  abort("TypeGpu serial: unterminated JSON string")
}

///|
fn hex_val_cu(cu : Int32) -> Int32 {
  if cu >= 0x30 && cu <= 0x39 {
    cu - 0x30
  } else if cu >= 0x61 && cu <= 0x66 {
    cu - 0x61 + 10
  } else if cu >= 0x41 && cu <= 0x46 {
    cu - 0x41 + 10
  } else {
    abort("TypeGpu serial: invalid hex digit in JSON string")
  }
}

///|
fn JParser::parse_int64(self : JParser) -> Int64 {
  self.skip_ws()
  let neg = if self.pos < self.len && self.text.code_unit_at(self.pos) == 0x2D {
    self.pos += 1
    true
  } else {
    false
  }
  let start = self.pos
  let mut v : Int64 = 0L
  let mut any = false
  let mut digits = 0
  while self.pos < self.len {
    let cu = self.text.code_unit_at(self.pos).to_int()
    if cu >= 0x30 && cu <= 0x39 {
      if self.pos == start + 1 && self.text.code_unit_at(start) == 0x30 {
        abort("TypeGpu serial: invalid leading zero in JSON number")
      }
      let d = (cu - 0x30).to_int64()
      if digits >= 18 || v > (9223372036854775807L - d) / 10L {
        abort("TypeGpu serial: JSON integer overflow")
      }
      v = v * 10L + d
      digits += 1
      any = true
      self.pos += 1
    } else {
      break
    }
  }
  if !any {
    abort("TypeGpu serial: invalid number in JSON")
  }
  // Schema payloads carry only integer counts/alignments; a
  // fractional or exponent part is a hard error, not a rounding.
  if self.pos < self.len {
    let next = self.text.code_unit_at(self.pos)
    if next == 0x2E || next == 0x65 || next == 0x45 {
      abort("TypeGpu serial: non-integer numbers are not supported")
    }
  }
  if neg {
    -v
  } else {
    v
  }
}

///|
fn JParser::skip_lit(self : JParser, lit : String) -> Unit {
  let n = lit.length()
  if self.pos + n > self.len {
    abort("TypeGpu serial: invalid literal in JSON")
  }
  for i in 0..<n {
    if self.text.code_unit_at(self.pos) != lit.code_unit_at(i) {
      abort("TypeGpu serial: invalid literal in JSON")
    }
    self.pos += 1
  }
}

///|
fn JParser::skip_value(self : JParser) -> Unit {
  self.skip_ws()
  if self.pos >= self.len {
    abort("TypeGpu serial: invalid number in JSON")
  }
  let cu = self.text.code_unit_at(self.pos).to_int()
  match cu {
    0x7B => {
      self.pos += 1
      self.skip_ws()
      if self.pos < self.len && self.text.code_unit_at(self.pos) == 0x7D {
        self.pos += 1
        return
      }
      for ;; {
        self.skip_string()
        self.expect(0x3A)
        self.skip_value()
        self.skip_ws()
        if self.pos < self.len {
          let sep = self.text.code_unit_at(self.pos)
          if sep == 0x2C {
            self.pos += 1
          } else if sep == 0x7D {
            self.pos += 1
            return
          } else {
            abort("TypeGpu serial: expected ',' or '}' in JSON object")
          }
        } else {
          abort("TypeGpu serial: expected ',' or '}' in JSON object")
        }
      }
    }
    0x5B => {
      self.pos += 1
      self.skip_ws()
      if self.pos < self.len && self.text.code_unit_at(self.pos) == 0x5D {
        self.pos += 1
        return
      }
      for ;; {
        self.skip_value()
        self.skip_ws()
        if self.pos < self.len {
          let sep = self.text.code_unit_at(self.pos)
          if sep == 0x2C {
            self.pos += 1
          } else if sep == 0x5D {
            self.pos += 1
            return
          } else {
            abort("TypeGpu serial: expected ',' or ']' in JSON array")
          }
        } else {
          abort("TypeGpu serial: expected ',' or ']' in JSON array")
        }
      }
    }
    0x22 => self.skip_string()
    0x74 => self.skip_lit("true")
    0x66 => self.skip_lit("false")
    0x6E => self.skip_lit("null")
    _ => ignore(self.parse_int64())
  }
}

///|
fn JParser::read_str(self : JParser) -> String {
  self.skip_ws()
  if self.pos >= self.len || self.text.code_unit_at(self.pos) != 0x22 {
    abort("TypeGpu serial: expected JSON string")
  }
  self.string()
}

///|
fn JParser::read_int32(self : JParser) -> Int32 {
  self.skip_ws()
  if self.pos >= self.len {
    abort("TypeGpu serial: expected JSON number")
  }
  let cu = self.text.code_unit_at(self.pos).to_int()
  if cu != 0x2D && (cu < 0x30 || cu > 0x39) {
    abort("TypeGpu serial: expected JSON number")
  }
  let n = self.parse_int64()
  if n < -2147483648L || n > 2147483647L {
    abort("TypeGpu serial: JSON integer out of Int32 range")
  }
  n.to_int()
}

///|
fn require_key_pos(pos : Int32, key : String) -> Int32 {
  if pos < 0 {
    abort("TypeGpu serial: missing key '" + key + "' in JSON object")
  }
  pos
}

///|
fn JParser::parse_attrib_at(self : JParser) -> (String, Int32) {
  self.skip_ws()
  if self.pos >= self.len || self.text.code_unit_at(self.pos) != 0x7B {
    abort("TypeGpu serial: malformed attrib entry")
  }
  self.pos += 1
  self.skip_ws()
  let mut atype_pos = -1
  let mut aval_pos = -1
  if self.pos < self.len && self.text.code_unit_at(self.pos) == 0x7D {
    self.pos += 1
  } else {
    for ;; {
      let k = self.string()
      self.expect(0x3A)
      self.skip_ws()
      let val_pos = self.pos
      match k {
        "type" => if atype_pos < 0 { atype_pos = val_pos }
        "value" => if aval_pos < 0 { aval_pos = val_pos }
        _ => ()
      }
      self.skip_value()
      self.skip_ws()
      if self.text.code_unit_at(self.pos) == 0x2C {
        self.pos += 1
      } else {
        self.pos += 1
        break
      }
    }
  }
  let end_pos = self.pos
  self.pos = require_key_pos(atype_pos, "type")
  let aty = self.read_str()
  let res = match aty {
    "align" | "size" => {
      self.pos = require_key_pos(aval_pos, "value")
      (aty, self.read_int32())
    }
    _ =>
      abort(
        "TypeGpu serial: data attrib '" +
        aty +
        "' is not representable in Layout (location/" +
        "interpolate/builtin live on ParamAttr)",
      )
  }
  self.pos = end_pos
  res
}

///|
fn JParser::parse_schema_at(self : JParser) -> Layout {
  self.skip_ws()
  if self.pos >= self.len || self.text.code_unit_at(self.pos) != 0x7B {
    abort("TypeGpu serial: schema must be a JSON object")
  }
  self.pos += 1
  self.skip_ws()
  let mut type_pos = -1
  let mut key_pos = -1
  let mut elem_pos = -1
  let mut count_pos = -1
  let mut props_pos = -1
  let mut inner_pos = -1
  let mut attribs_pos = -1
  let mut size_pos = -1
  if self.pos < self.len && self.text.code_unit_at(self.pos) == 0x7D {
    self.pos += 1
  } else {
    for ;; {
      let k = self.string()
      self.expect(0x3A)
      self.skip_ws()
      let val_pos = self.pos
      match k {
        "type" => if type_pos < 0 { type_pos = val_pos }
        "key" => if key_pos < 0 { key_pos = val_pos }
        "element" => if elem_pos < 0 { elem_pos = val_pos }
        "count" => if count_pos < 0 { count_pos = val_pos }
        "props" => if props_pos < 0 { props_pos = val_pos }
        "inner" => if inner_pos < 0 { inner_pos = val_pos }
        "attribs" => if attribs_pos < 0 { attribs_pos = val_pos }
        "size" => if size_pos < 0 { size_pos = val_pos }
        _ => ()
      }
      self.skip_value()
      self.skip_ws()
      if self.text.code_unit_at(self.pos) == 0x2C {
        self.pos += 1
      } else {
        self.pos += 1
        break
      }
    }
  }
  self.pos = require_key_pos(type_pos, "type")
  let ty = self.read_str()
  match ty {
    "d" => {
      self.pos = require_key_pos(key_pos, "key")
      layout_of_key(self.read_str())
    }
    "buffer" => {
      self.pos = require_key_pos(size_pos, "size")
      RawBuffer(self.read_int32())
    }
    "array" => {
      self.pos = require_key_pos(elem_pos, "element")
      let elem = self.parse_schema_at()
      self.pos = require_key_pos(count_pos, "count")
      let count = self.read_int32()
      ArrayOf(elem, count)
    }
    "disarray" => {
      self.pos = require_key_pos(elem_pos, "element")
      let elem = self.parse_schema_at()
      self.pos = require_key_pos(count_pos, "count")
      let count = self.read_int32()
      DisarrayOf(elem, count)
    }
    "struct" | "unstruct" => {
      self.pos = require_key_pos(props_pos, "props")
      self.skip_ws()
      if self.pos >= self.len || self.text.code_unit_at(self.pos) != 0x5B {
        abort("TypeGpu serial: props must be an array")
      }
      self.pos += 1
      self.skip_ws()
      let props : Array[(String, Layout)] = []
      if self.pos < self.len && self.text.code_unit_at(self.pos) == 0x5D {
        self.pos += 1
      } else {
        for ;; {
          self.skip_ws()
          if self.pos >= self.len || self.text.code_unit_at(self.pos) != 0x5B {
            abort("TypeGpu serial: malformed props entry")
          }
          self.pos += 1
          self.skip_ws()
          if self.pos < self.len && self.text.code_unit_at(self.pos) == 0x5D {
            abort("TypeGpu serial: malformed props entry")
          }
          let p0 = self.pos
          self.skip_value()
          self.skip_ws()
          if self.pos >= self.len || self.text.code_unit_at(self.pos) != 0x2C {
            abort("TypeGpu serial: malformed props entry")
          }
          self.pos += 1
          self.skip_ws()
          let p1 = self.pos
          self.skip_value()
          self.skip_ws()
          if self.pos >= self.len || self.text.code_unit_at(self.pos) != 0x5D {
            abort("TypeGpu serial: malformed props entry")
          }
          self.pos += 1
          let after_item = self.pos
          self.pos = p0
          let pname = self.read_str()
          self.pos = p1
          let playout = self.parse_schema_at()
          props.push((pname, playout))
          self.pos = after_item
          self.skip_ws()
          if self.text.code_unit_at(self.pos) == 0x2C {
            self.pos += 1
          } else {
            self.pos += 1
            break
          }
        }
      }
      if ty == "struct" {
        StructOf("", props)
      } else {
        UnstructOf(props)
      }
    }
    "decorated" => {
      self.pos = require_key_pos(inner_pos, "inner")
      let mut cur = self.parse_schema_at()
      self.pos = require_key_pos(attribs_pos, "attribs")
      self.skip_ws()
      if self.pos >= self.len || self.text.code_unit_at(self.pos) != 0x5B {
        abort("TypeGpu serial: attribs must be an array")
      }
      self.pos += 1
      self.skip_ws()
      if self.pos < self.len && self.text.code_unit_at(self.pos) == 0x5D {
        self.pos += 1
      } else {
        for ;; {
          let (aty, aval) = self.parse_attrib_at()
          if aty == "align" {
            cur = Aligned(aval, cur)
          } else {
            cur = Sized(aval, cur)
          }
          self.skip_ws()
          if self.text.code_unit_at(self.pos) == 0x2C {
            self.pos += 1
          } else {
            self.pos += 1
            break
          }
        }
      }
      cur
    }
    "atomic" | "sampled-texture" | "storage-texture" | "external-texture" =>
      abort(
        "TypeGpu serial: '" +
        ty +
        "' schemas live in the WgslType domain, not Layout",
      )
    _ => abort("TypeGpu serial: unknown schema type '" + ty + "'")
  }
}

///|
/// Deserialize a TS `SerializedDataSchema` JSON payload back to a
/// `Layout`. Struct names are not part of the wire format and
/// restore as `""`.
pub fn deserialize_schema(json : String) -> Layout {
  let parser = JParser::{ text: json, len: json.length(), pos: 0, }
  parser.skip_value()
  parser.skip_ws()
  if parser.pos != parser.len {
    abort("TypeGpu serial: trailing characters after JSON value")
  }
  parser.pos = 0
  parser.parse_schema_at()
}
