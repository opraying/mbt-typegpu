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
    _ => None
  }
}

///|
fn layout_of_key(key : String) -> Layout {
  match key {
    "f32" => F32
    "i32" => I32
    "u32" => U32
    "bool" => Bool
    "f16" => F16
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
      abort(
        "TypeGpu serial: unknown data schema key '" +
        key +
        "' (texture/atomic keys live in the WgslType domain)",
      )
  }
}

///|
fn json_escape(s : String) -> String {
  let b = StringBuilder()
  let hex = "0123456789abcdef"
  for c in s.iter() {
    match c {
      '"' => b.write_string("\\\"")
      '\\' => b.write_string("\\\\")
      '\b' => b.write_string("\\b")
      '\u{000C}' => b.write_string("\\f")
      '\n' => b.write_string("\\n")
      '\r' => b.write_string("\\r")
      '\t' => b.write_string("\\t")
      _ => {
        let cp = c.to_int()
        if cp < 0x20 {
          b.write_string("\\u00")
          b.write_char(hex.code_unit_at((cp >> 4) & 0xF).unsafe_to_char())
          b.write_char(hex.code_unit_at(cp & 0xF).unsafe_to_char())
        } else {
          b.write_char(c)
        }
      }
    }
  }
  b.to_string()
}

///|
fn serialize_props(fields : Array[(String, Layout)]) -> String {
  let parts : Array[String] = []
  for (name, field) in fields {
    parts.push(
      "[\"" + json_escape(name) + "\"," + serialize_schema(field) + "]",
    )
  }
  parts.join(",")
}

///|
/// Serialize a `Layout` to the TS `SerializedDataSchema` JSON
/// wire format. Runtime-sized arrays have no serialized form in
/// TS either and abort.
pub fn serialize_schema(layout : Layout) -> String {
  match leaf_key_of(layout) {
    Some(key) => "{\"type\":\"d\",\"key\":\"" + key + "\"}"
    None =>
      match layout {
        ArrayOf(elem, count) =>
          "{\"type\":\"array\",\"element\":" +
          serialize_schema(elem) +
          ",\"count\":" +
          count.to_string() +
          "}"
        DisarrayOf(elem, count) =>
          "{\"type\":\"disarray\",\"element\":" +
          serialize_schema(elem) +
          ",\"count\":" +
          count.to_string() +
          "}"
        StructOf(_, fields) =>
          "{\"type\":\"struct\",\"props\":[" + serialize_props(fields) + "]}"
        UnstructOf(fields) =>
          "{\"type\":\"unstruct\",\"props\":[" + serialize_props(fields) + "]}"
        Aligned(n, inner) =>
          "{\"type\":\"decorated\",\"inner\":" +
          serialize_schema(inner) +
          ",\"attribs\":[{\"type\":\"align\",\"value\":" +
          n.to_string() +
          "}]}"
        Sized(n, inner) =>
          "{\"type\":\"decorated\",\"inner\":" +
          serialize_schema(inner) +
          ",\"attribs\":[{\"type\":\"size\",\"value\":" +
          n.to_string() +
          "}]}"
        RuntimeArrayOf(_) =>
          abort("TypeGpu serial: runtime-sized arrays have no serialized form")
        _ => abort("TypeGpu serial: unsupported layout")
      }
  }
}

// ---------------------------------------------------------------------------
// Minimal JSON reader (subset grammar needed for schema payloads)
// ---------------------------------------------------------------------------

///|
priv enum JVal {
  JObj(Array[(String, JVal)])
  JArr(Array[JVal])
  JStr(String)
  JNum(Int64)
  JBool
  JNull
}

///|
priv struct JParser {
  chars : Array[Char]
  mut pos : Int32
}

///|
fn JParser::peek(self : JParser) -> Char? {
  if self.pos < self.chars.length() {
    Some(self.chars[self.pos])
  } else {
    None
  }
}

///|
fn JParser::skip_ws(self : JParser) -> Unit {
  while self.pos < self.chars.length() {
    let c = self.chars[self.pos]
    if c == ' ' || c == '\t' || c == '\n' || c == '\r' {
      self.pos += 1
    } else {
      break
    }
  }
}

///|
fn JParser::expect(self : JParser, want : Char) -> Unit {
  self.skip_ws()
  match self.peek() {
    Some(c) =>
      if c == want {
        self.pos += 1
      } else {
        abort("TypeGpu serial: expected '" + want.to_string() + "' in JSON")
      }
    None => abort("TypeGpu serial: unexpected end of JSON")
  }
}

///|
fn JParser::string(self : JParser) -> String {
  self.expect('"')
  let b = StringBuilder()
  for ;; {
    match self.peek() {
      Some('"') => {
        self.pos += 1
        return b.to_string()
      }
      Some('\\') => {
        self.pos += 1
        match self.peek() {
          Some('"') => {
            b.write_char('"')
            self.pos += 1
          }
          Some('\\') => {
            b.write_char('\\')
            self.pos += 1
          }
          Some('/') => {
            b.write_char('/')
            self.pos += 1
          }
          Some('n') => {
            b.write_char('\n')
            self.pos += 1
          }
          Some('t') => {
            b.write_char('\t')
            self.pos += 1
          }
          Some('r') => {
            b.write_char('\r')
            self.pos += 1
          }
          Some('b') => {
            b.write_char('\b')
            self.pos += 1
          }
          Some('f') => {
            b.write_char('\u{000C}')
            self.pos += 1
          }
          Some('u') => {
            self.pos += 1
            if self.pos + 3 >= self.chars.length() {
              abort("TypeGpu serial: truncated \\u escape in JSON string")
            }
            let h3 = hex_val(self.chars[self.pos])
            let h2 = hex_val(self.chars[self.pos + 1])
            let h1 = hex_val(self.chars[self.pos + 2])
            let h0 = hex_val(self.chars[self.pos + 3])
            let code = (h3 << 12) | (h2 << 8) | (h1 << 4) | h0
            if code >= 0xD800 && code <= 0xDFFF {
              abort("TypeGpu serial: lone UTF-16 surrogate in JSON string")
            }
            b.write_char(Int32::unsafe_to_char(code))
            self.pos += 4
          }
          _ => abort("TypeGpu serial: invalid escape in JSON string")
        }
      }
      Some(c) => {
        b.write_char(c)
        self.pos += 1
      }
      None => abort("TypeGpu serial: unterminated JSON string")
    }
  }
}

///|
fn hex_val(c : Char) -> Int32 {
  match c {
    '0' => 0
    '1' => 1
    '2' => 2
    '3' => 3
    '4' => 4
    '5' => 5
    '6' => 6
    '7' => 7
    '8' => 8
    '9' => 9
    'a' | 'A' => 10
    'b' | 'B' => 11
    'c' | 'C' => 12
    'd' | 'D' => 13
    'e' | 'E' => 14
    'f' | 'F' => 15
    _ => abort("TypeGpu serial: invalid hex digit in JSON string")
  }
}

///|
fn JParser::number(self : JParser) -> JVal {
  self.skip_ws()
  let neg = if self.peek() == Some('-') {
    self.pos += 1
    true
  } else {
    false
  }
  let start = self.pos
  let mut v : Int64 = 0L
  let mut any = false
  let mut digits = 0
  while self.pos < self.chars.length() {
    let c = self.chars[self.pos]
    if c >= '0' && c <= '9' {
      if self.pos == start + 1 && self.chars[start] == '0' {
        abort("TypeGpu serial: invalid leading zero in JSON number")
      }
      let d = (c.to_int() - '0'.to_int()).to_int64()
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
  match self.peek() {
    Some('.') | Some('e') | Some('E') =>
      abort("TypeGpu serial: non-integer numbers are not supported")
    _ => ()
  }
  JNum(if neg { -v } else { v })
}

///|
fn JParser::value(self : JParser) -> JVal {
  self.skip_ws()
  match self.peek() {
    Some('{') => {
      self.pos += 1
      let obj : Array[(String, JVal)] = []
      self.skip_ws()
      if self.peek() == Some('}') {
        self.pos += 1
        return JObj(obj)
      }
      for ;; {
        let key = self.string()
        self.expect(':')
        let val = self.value()
        obj.push((key, val))
        self.skip_ws()
        match self.peek() {
          Some(',') => self.pos += 1
          Some('}') => {
            self.pos += 1
            return JObj(obj)
          }
          _ => abort("TypeGpu serial: expected ',' or '}' in JSON object")
        }
      }
    }
    Some('[') => {
      self.pos += 1
      let arr : Array[JVal] = []
      self.skip_ws()
      if self.peek() == Some(']') {
        self.pos += 1
        return JArr(arr)
      }
      for ;; {
        arr.push(self.value())
        self.skip_ws()
        match self.peek() {
          Some(',') => self.pos += 1
          Some(']') => {
            self.pos += 1
            return JArr(arr)
          }
          _ => abort("TypeGpu serial: expected ',' or ']' in JSON array")
        }
      }
    }
    Some('"') => JStr(self.string())
    Some('t') => {
      self.skip_lit("true")
      JBool
    }
    Some('f') => {
      self.skip_lit("false")
      JBool
    }
    Some('n') => {
      self.skip_lit("null")
      JNull
    }
    _ => self.number()
  }
}

///|
fn JParser::skip_lit(self : JParser, lit : String) -> Unit {
  for c in lit.iter() {
    if self.peek() != Some(c) {
      abort("TypeGpu serial: invalid literal in JSON")
    }
    self.pos += 1
  }
}

///|
fn parse_json(text : String) -> JVal {
  let parser = JParser::{ chars: text.iter().collect(), pos: 0, }
  let v = parser.value()
  parser.skip_ws()
  if parser.pos != parser.chars.length() {
    abort("TypeGpu serial: trailing characters after JSON value")
  }
  v
}

///|
fn jget(obj : Array[(String, JVal)], key : String) -> JVal {
  for (k, v) in obj {
    if k == key {
      return v
    }
  }
  abort("TypeGpu serial: missing key '" + key + "' in JSON object")
}

///|
fn jstr(v : JVal) -> String {
  match v {
    JStr(s) => s
    _ => abort("TypeGpu serial: expected JSON string")
  }
}

///|
fn jint(v : JVal) -> Int32 {
  match v {
    JNum(n) => {
      if n < -2147483648L || n > 2147483647L {
        abort("TypeGpu serial: JSON integer out of Int32 range")
      }
      n.to_int()
    }
    _ => abort("TypeGpu serial: expected JSON number")
  }
}

///|
fn schema_of(v : JVal) -> Layout {
  match v {
    JObj(fields) => {
      let ty = jstr(jget(fields, "type"))
      match ty {
        "d" => layout_of_key(jstr(jget(fields, "key")))
        "array" =>
          ArrayOf(
            schema_of(jget(fields, "element")),
            jint(jget(fields, "count")),
          )
        "disarray" =>
          DisarrayOf(
            schema_of(jget(fields, "element")),
            jint(jget(fields, "count")),
          )
        "struct" | "unstruct" => {
          let props : Array[(String, Layout)] = []
          match jget(fields, "props") {
            JArr(items) =>
              for item in items {
                match item {
                  JArr(pair) =>
                    if pair.length() == 2 {
                      props.push((jstr(pair[0]), schema_of(pair[1])))
                    } else {
                      abort("TypeGpu serial: malformed props entry")
                    }
                  _ => abort("TypeGpu serial: malformed props entry")
                }
              }
            _ => abort("TypeGpu serial: props must be an array")
          }
          if ty == "struct" {
            StructOf("", props)
          } else {
            UnstructOf(props)
          }
        }
        "decorated" => {
          let mut cur = schema_of(jget(fields, "inner"))
          match jget(fields, "attribs") {
            JArr(attribs) =>
              for attr in attribs {
                match attr {
                  JObj(afields) => {
                    let aty = jstr(jget(afields, "type"))
                    match aty {
                      "align" =>
                        cur = Aligned(jint(jget(afields, "value")), cur)
                      "size" => cur = Sized(jint(jget(afields, "value")), cur)
                      _ =>
                        abort(
                          "TypeGpu serial: data attrib '" +
                          aty +
                          "' is not representable in Layout (location/" +
                          "interpolate/builtin live on ParamAttr)",
                        )
                    }
                  }
                  _ => abort("TypeGpu serial: malformed attrib entry")
                }
              }
            _ => abort("TypeGpu serial: attribs must be an array")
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
    JBool | JNull => abort("TypeGpu serial: schema must be a JSON object")
    _ => abort("TypeGpu serial: schema must be a JSON object")
  }
}

///|
/// Deserialize a TS `SerializedDataSchema` JSON payload back to a
/// `Layout`. Struct names are not part of the wire format and
/// restore as `""`.
pub fn deserialize_schema(json : String) -> Layout {
  schema_of(parse_json(json))
}
