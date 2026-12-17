///|
/// Serialization of `GpuFn` metadata to the `tinyest` AST encoding
/// emitted by the TypeScript TypeGPU build plugin (kind codes:
/// 0 block, 1 binary, 2 compound-assign, 3 logical, 4 unary,
/// 5 number, 6 call, 7 member, 8 index, 10 return, 11 if,
/// 12 let-mut, 13 let-const, 14 for, 16 continue, 17 break,
/// 18 for-of, 19 switch, 100 array, 102 postfix, 103 string,
/// 104 object, 105 ternary, 106 null). Snapshot parity with the
/// TSRS `ts_ext_typegpu` cases is checked whitespace-insensitively
/// in `typegpu_test.mbt`.

///|
fn write_esc(s : String, out : StringBuilder) -> Unit {
  let len = s.length()
  out.write_char('"')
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
  out.write_char('"')
}

///|
fn is_ident(s : String) -> Bool {
  let len = s.length()
  if len == 0 {
    return false
  }
  for i = 0; i < len; i = i + 1 {
    let c = s.code_unit_at(i)
    let ok = (c >= 0x41 && c <= 0x5A) ||
      (c >= 0x61 && c <= 0x7A) ||
      c == 0x5F ||
      (i > 0 && c >= 0x30 && c <= 0x39)
    if !ok {
      return false
    }
  }
  true
}

///|
fn write_key(s : String, out : StringBuilder) -> Unit {
  if is_ident(s) {
    out.write_string(s)
  } else {
    write_esc(s, out)
  }
}

///|
/// Normalize a numeric literal the way JS `Number#toString` would:
/// hex → decimal, exponents expanded, integral floats lose `.0`.
pub fn normalize_number(text : String) -> String {
  // Strip `_` separators first (valid in both decimal and hex
  // literals), then one trailing suffix char. For decimal literals
  // the suffix may be `u`/`U`/`f`/`F`; for hex literals only
  // `u`/`U` can be a suffix, because `f`/`F` are hex digits there
  // (e.g. `0xFF` and `0xFF_FF` must not lose their last digit).
  let t = if text.contains("_") {
    let no_us = StringBuilder()
    for c in text {
      if c != '_' {
        no_us.write_char(c)
      }
    }
    no_us.to_string()
  } else {
    text
  }
  let len = t.length()
  if len == 0 {
    return text
  }
  let mut start = 0
  let mut neg = false
  let c0 = t.code_unit_at(0)
  if c0 == 0x2D {
    neg = true
    start = 1
  } else if c0 == 0x2B {
    start = 1
  }
  if start >= len {
    return text
  }
  let is_hex = len > start + 2 &&
    t.code_unit_at(start) == 0x30 &&
    (t.code_unit_at(start + 1) == 0x78 || t.code_unit_at(start + 1) == 0x58)
  let is_bin = len > start + 2 &&
    t.code_unit_at(start) == 0x30 &&
    (t.code_unit_at(start + 1) == 0x62 || t.code_unit_at(start + 1) == 0x42)
  let is_oct = len > start + 2 &&
    t.code_unit_at(start) == 0x30 &&
    (t.code_unit_at(start + 1) == 0x6F || t.code_unit_at(start + 1) == 0x4F)
  let mut end = len
  if end > start + 1 {
    let last = t.code_unit_at(end - 1)
    let is_suffix = if is_hex || is_bin || is_oct {
      last == 0x75 || last == 0x55 || last == 0x69 || last == 0x49
    } else {
      last == 0x75 ||
      last == 0x55 ||
      last == 0x69 ||
      last == 0x49 ||
      last == 0x66 ||
      last == 0x46 ||
      last == 0x68 ||
      last == 0x48
    }
    if is_suffix {
      end -= 1
    }
  }
  if is_hex {
    if end <= start + 2 || end - (start + 2) > 16 {
      return text
    }
    let mut v : UInt64 = 0UL
    for i = start + 2; i < end; i = i + 1 {
      let c = t.code_unit_at(i).to_int()
      let d : UInt64 = if c >= 0x30 && c <= 0x39 {
        (c - 0x30).to_uint64()
      } else if c >= 0x61 && c <= 0x66 {
        (c - 0x61 + 10).to_uint64()
      } else if c >= 0x41 && c <= 0x46 {
        (c - 0x41 + 10).to_uint64()
      } else {
        return text
      }
      v = v * 16UL + d
    }
    if neg {
      return "-" + v.to_string()
    } else {
      return v.to_string()
    }
  }
  if is_bin {
    if end <= start + 2 || end - (start + 2) > 64 {
      return text
    }
    let mut v : UInt64 = 0UL
    for i = start + 2; i < end; i = i + 1 {
      let c = t.code_unit_at(i)
      let d : UInt64 = if c == 0x30 {
        0UL
      } else if c == 0x31 {
        1UL
      } else {
        return text
      }
      v = (v << 1) | d
    }
    return if neg { "-" + v.to_string() } else { v.to_string() }
  }
  if is_oct {
    if end <= start + 2 || end - (start + 2) > 21 {
      return text
    }
    let mut v : UInt64 = 0UL
    for i = start + 2; i < end; i = i + 1 {
      let c = t.code_unit_at(i).to_int()
      if c < 0x30 || c > 0x37 {
        return text
      }
      v = (v << 3) | (c - 0x30).to_uint64()
    }
    return if neg { "-" + v.to_string() } else { v.to_string() }
  }
  let cleaned = if end == len {
    t
  } else {
    t.clamped_view(start=0, end~).to_owned()
  }
  let ok = Ref(true)
  let v = @string.parse_double(cleaned) catch {
    _ => {
      ok.val = false
      0.0
    }
  }
  if ok.val {
    format_number(v)
  } else {
    text
  }
}

///|
fn format_number(v : Double) -> String {
  if v == v.floor() && v.abs() < 1.0e15 {
    v.to_int64().to_string()
  } else {
    v.to_string()
  }
}

///|
fn bin_op_text(op : BinOp) -> String {
  match op {
    Add => "+"
    Sub => "-"
    Mul => "*"
    Div => "/"
    Mod => "%"
    Eq => "==="
    NotEq => "!=="
    Lt => "<"
    LtEq => "<="
    Gt => ">"
    GtEq => ">="
    BitAnd => "&"
    BitOr => "|"
    BitXor => "^"
    Shl => "<<"
    Shr => ">>"
  }
}

///|
fn log_op_text(op : LogOp) -> String {
  match op {
    And => "&&"
    Or => "||"
    Coalesce => "??"
  }
}

///|
fn un_op_text(op : UnOp) -> String {
  match op {
    Neg => "-"
    Not => "!"
    BitNot => "~"
    Plus => "+"
  }
}

///|
fn write_expr(expr : Expr, out : StringBuilder) -> Unit {
  match expr {
    Num(text) => {
      out.write_string("[5,")
      write_esc(normalize_number(text), out)
      out.write_char(']')
    }
    Bool(b) => out.write_string(if b { "true" } else { "false" })
    Null => out.write_string("[106]")
    Str(s) => {
      out.write_string("[103,")
      write_esc(s, out)
      out.write_char(']')
    }
    Var(name) => write_esc(name, out)
    Bin(op, l, r) => {
      out.write_string("[1,")
      write_expr(l, out)
      out.write_char(',')
      write_esc(bin_op_text(op), out)
      out.write_char(',')
      write_expr(r, out)
      out.write_char(']')
    }
    Log(op, l, r) => {
      out.write_string("[3,")
      write_expr(l, out)
      out.write_char(',')
      write_esc(log_op_text(op), out)
      out.write_char(',')
      write_expr(r, out)
      out.write_char(']')
    }
    Un(op, e) => {
      out.write_string("[4,")
      write_esc(un_op_text(op), out)
      out.write_char(',')
      write_expr(e, out)
      out.write_char(']')
    }
    Ternary(c, a, b) => {
      out.write_string("[105,")
      write_expr(c, out)
      out.write_char(',')
      write_expr(a, out)
      out.write_char(',')
      write_expr(b, out)
      out.write_char(']')
    }
    Index(obj, idx) => {
      out.write_string("[8,")
      write_expr(obj, out)
      out.write_char(',')
      write_expr(idx, out)
      out.write_char(']')
    }
    Member(obj, prop) =>
      // `this.x.y` flattens the head: inner member becomes the bare
      // string "this.x", outer stays [7, base, prop] (upstream encoding).
      match obj {
        Var("this") => write_esc("this." + prop, out)
        _ => {
          out.write_string("[7,")
          write_expr(obj, out)
          out.write_char(',')
          write_esc(prop, out)
          out.write_char(']')
        }
      }
    Call(callee, args) => {
      out.write_string("[6,")
      write_esc(callee, out)
      out.write_string(",[")
      for i in 0..<args.length() {
        if i > 0 {
          out.write_char(',')
        }
        write_expr(args[i], out)
      }
      out.write_string("]]")
    }
    ArrayLit(elems) => {
      out.write_string("[100,[")
      for i in 0..<elems.length() {
        if i > 0 {
          out.write_char(',')
        }
        write_expr(elems[i], out)
      }
      out.write_string("]]")
    }
    ObjectLit(fields) => {
      out.write_string("[104,{")
      for i in 0..<fields.length() {
        if i > 0 {
          out.write_char(',')
        }
        write_key(fields[i].0, out)
        out.write_char(':')
        write_expr(fields[i].1, out)
      }
      out.write_string("}]")
    }
  }
}

///|
fn write_stmt_list(stmts : Array[Stmt], out : StringBuilder) -> Unit {
  for i in 0..<stmts.length() {
    if i > 0 {
      out.write_char(',')
    }
    write_stmt(stmts[i], out)
  }
}

///|
fn write_block(block : Stmt, out : StringBuilder) -> Unit {
  out.write_string("[0,[")
  match block {
    Block(stmts) => write_stmt_list(stmts, out)
    other => write_stmt(other, out)
  }
  out.write_string("]]")
}

///|
fn write_stmt(stmt : Stmt, out : StringBuilder) -> Unit {
  match stmt {
    Block(stmts) => {
      out.write_string("[0,[")
      write_stmt_list(stmts, out)
      out.write_string("]]")
    }
    Let(name, mutable, init) => {
      out.write_string(if mutable { "[12," } else { "[13," })
      write_esc(name, out)
      out.write_char(',')
      write_expr(init, out)
      out.write_char(']')
    }
    Assign(target, op, value) => {
      out.write_string("[2,")
      write_target(target, out)
      out.write_char(',')
      write_esc(op, out)
      out.write_char(',')
      write_expr(value, out)
      out.write_char(']')
    }
    ExprStmt(e) => write_expr(e, out)
    Return(Some(e)) => {
      out.write_string("[10,")
      write_expr(e, out)
      out.write_char(']')
    }
    Return(None) => out.write_string("[10]")
    If(cond, then_block, else_block) => {
      out.write_string("[11,")
      write_expr(cond, out)
      out.write_char(',')
      write_block(then_block, out)
      match else_block {
        Some(b) => {
          out.write_char(',')
          write_block(b, out)
          out.write_char(']')
        }
        None => out.write_char(']')
      }
    }
    For(init, cond, update, body) => {
      out.write_string("[14,")
      write_stmt(init, out)
      out.write_char(',')
      write_expr(cond, out)
      out.write_char(',')
      write_stmt(update, out)
      out.write_char(',')
      write_block(body, out)
      out.write_char(']')
    }
    ForOf(name, mutable, iter, body) => {
      out.write_string(if mutable { "[18,[12," } else { "[18,[13," })
      write_esc(name, out)
      out.write_string("],")
      write_expr(iter, out)
      out.write_char(',')
      write_block(body, out)
      out.write_char(']')
    }
    Break => out.write_string("[17]")
    Continue => out.write_string("[16]")
    Switch(disc, cases) => {
      out.write_string("[19,")
      write_expr(disc, out)
      out.write_string(",[")
      for i in 0..<cases.length() {
        if i > 0 {
          out.write_char(',')
        }
        let (case_expr, case_body) = cases[i]
        out.write_char('[')
        match case_expr {
          Some(e) => write_expr(e, out)
          None => out.write_string("null")
        }
        out.write_string(",[")
        match case_body {
          Block(ss) => write_stmt_list(ss, out)
          other => write_stmt(other, out)
        }
        out.write_string("]]")
      }
      out.write_string("]]")
    }
    Postfix(op, target) => {
      out.write_string("[102,")
      write_esc(op, out)
      out.write_char(',')
      write_target(target, out)
      out.write_char(']')
    }
    While(cond, body) => {
      out.write_string("[15,")
      write_expr(cond, out)
      out.write_char(',')
      write_block(body, out)
      out.write_char(']')
    }
  }
}

///|
fn write_target(target : Expr, out : StringBuilder) -> Unit {
  match target {
    Var(name) => write_esc(name, out)
    _ => write_expr(target, out)
  }
}

///|
fn write_external(ext : External, out : StringBuilder) -> Unit {
  out.write_string("() => ")
  match ext {
    F64(v) => out.write_string(v.to_string())
    I64(v) => out.write_string(v.to_string())
    Bool(b) => out.write_string(if b { "true" } else { "false" })
    Vec2F(x, y) => {
      out.write_char('[')
      out.write_string(x.to_string())
      out.write_char(',')
      out.write_string(y.to_string())
      out.write_char(']')
    }
    Vec3F(x, y, z) => {
      out.write_char('[')
      out.write_string(x.to_string())
      out.write_char(',')
      out.write_string(y.to_string())
      out.write_char(',')
      out.write_string(z.to_string())
      out.write_char(']')
    }
    Vec4F(x, y, z, w) => {
      out.write_char('[')
      out.write_string(x.to_string())
      out.write_char(',')
      out.write_string(y.to_string())
      out.write_char(',')
      out.write_string(z.to_string())
      out.write_char(',')
      out.write_string(w.to_string())
      out.write_char(']')
    }
    FnRef(name) => out.write_string(name)
  }
}

///|
/// Serialize a `GpuFn` to the plugin's metadata object form:
/// `{v:2,name:"f",ast:{params:[...],body:[...]},externals:{...}}`.
pub fn GpuFn::to_tinyest(self : GpuFn) -> String {
  let out = StringBuilder(capacity=512)
  out.write_string("{v:2,name:")
  write_esc(self.name, out)
  out.write_string(",ast:{params:[")
  for i in 0..<self.params.length() {
    if i > 0 {
      out.write_char(',')
    }
    out.write_string("{type:\"i\",name:")
    write_esc(self.params[i].name, out)
    out.write_char('}')
  }
  out.write_string("],body:")
  write_block(self.body, out)
  out.write_string("},externals:{")
  let mut first_ext = true
  for k, v in self.externals {
    if !first_ext {
      out.write_char(',')
    }
    first_ext = false
    write_esc(k, out)
    out.write_char(':')
    write_external(v, out)
  }
  out.write_char('}')
  // Entry kind, storage bindings, param attributes, and the return
  // attribute are extension fields (no upstream precedent in the
  // `{v:2}` format): each is emitted only when non-default, so
  // plain fragment registrations serialize byte-identically to
  // before these fields existed.
  match self.entry {
    Vertex => out.write_string(",entry:\"vertex\"")
    Fragment => ()
    Compute(x, y, z) => {
      out.write_string(",entry:\"compute(")
      out.write_object(x)
      out.write_char(',')
      out.write_object(y)
      out.write_char(',')
      out.write_object(z)
      out.write_string(")\"")
    }
  }
  if self.storage.length() > 0 {
    out.write_string(",storage:{")
    for i in 0..<self.storage.length() {
      if i > 0 {
        out.write_char(',')
      }
      let (name, elem) = self.storage[i]
      write_esc(name, out)
      out.write_string(":\"")
      out.write_string(type_name(elem))
      out.write_char('"')
    }
    out.write_char('}')
  }
  let mut any_attr = false
  for i in 0..<self.params.length() {
    match param_attr_for(self.param_attrs, i) {
      Some(a) =>
        if a.location is Some(_) ||
          a.builtin is Some(_) ||
          a.interpolate is Some(_) {
          any_attr = true
          break
        }
      None => ()
    }
  }
  if any_attr {
    out.write_string(",param_attrs:[")
    for i in 0..<self.params.length() {
      if i > 0 {
        out.write_char(',')
      }
      out.write_char('{')
      match param_attr_for(self.param_attrs, i) {
        Some(a) => {
          let mut first_f = true
          match a.location {
            Some(n) => {
              out.write_string("location:")
              out.write_object(n)
              first_f = false
            }
            None => ()
          }
          match a.builtin {
            Some(b) => {
              if !first_f {
                out.write_char(',')
              }
              out.write_string("builtin:")
              write_esc(b, out)
              first_f = false
            }
            None => ()
          }
          match a.interpolate {
            Some(t) => {
              if !first_f {
                out.write_char(',')
              }
              out.write_string("interpolate:")
              write_esc(t, out)
            }
            None => ()
          }
        }
        None => ()
      }
      out.write_char('}')
    }
    out.write_char(']')
  }
  match self.ret_attr {
    Some(a) => {
      out.write_string(",ret_attr:")
      write_esc(a, out)
    }
    None => ()
  }
  out.write_char('}')
  out.to_string()
}
