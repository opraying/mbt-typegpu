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
fn esc(s : String) -> String {
  let b = StringBuilder()
  let hex = "0123456789abcdef"
  b.write_char('"')
  for c in s {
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
  b.write_char('"')
  b.to_string()
}

///|
fn is_ident(s : String) -> Bool {
  if s.is_empty() {
    return false
  }
  let chars : Array[Char] = s.iter().collect()
  for i in 0..<chars.length() {
    let c = chars[i]
    let ok = c.is_ascii_alphabetic() ||
      c == '_' ||
      (i > 0 && c.is_ascii_digit())
    if !ok {
      return false
    }
  }
  true
}

///|
fn key_of(s : String) -> String {
  if is_ident(s) {
    s
  } else {
    esc(s)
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
  let no_us = StringBuilder()
  for c in text {
    if c != '_' {
      no_us.write_char(c)
    }
  }
  let t = no_us.to_string()
  let chars : Array[Char] = t.iter().collect()
  if chars.is_empty() {
    return text
  }
  let mut start = 0
  let mut neg = false
  if chars[0] == '-' {
    neg = true
    start = 1
  } else if chars[0] == '+' {
    start = 1
  }
  if start >= chars.length() {
    return text
  }
  let is_hex = chars.length() > start + 2 &&
    chars[start] == '0' &&
    (chars[start + 1] == 'x' || chars[start + 1] == 'X')
  let is_bin = chars.length() > start + 2 &&
    chars[start] == '0' &&
    (chars[start + 1] == 'b' || chars[start + 1] == 'B')
  let is_oct = chars.length() > start + 2 &&
    chars[start] == '0' &&
    (chars[start + 1] == 'o' || chars[start + 1] == 'O')
  let mut end = chars.length()
  if end > start + 1 {
    let last = chars[end - 1]
    let is_suffix = if is_hex || is_bin || is_oct {
      last == 'u' || last == 'U' || last == 'i' || last == 'I'
    } else {
      last == 'u' ||
      last == 'U' ||
      last == 'i' ||
      last == 'I' ||
      last == 'f' ||
      last == 'F' ||
      last == 'h' ||
      last == 'H'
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
    for i in (start + 2)..<end {
      let c = chars[i]
      let d : UInt64 = match c {
        '0'..<='9' => (c.to_int() - '0'.to_int()).to_uint64()
        'a'..<='f' => (c.to_int() - 'a'.to_int() + 10).to_uint64()
        'A'..<='F' => (c.to_int() - 'A'.to_int() + 10).to_uint64()
        _ => return text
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
    for i in (start + 2)..<end {
      let c = chars[i]
      let d : UInt64 = match c {
        '0' => 0UL
        '1' => 1UL
        _ => return text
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
    for i in (start + 2)..<end {
      let c = chars[i]
      if c < '0' || c > '7' {
        return text
      }
      v = (v << 3) | (c.to_int() - '0'.to_int()).to_uint64()
    }
    return if neg { "-" + v.to_string() } else { v.to_string() }
  }
  let cleaned_b = StringBuilder()
  for i in 0..<end {
    cleaned_b.write_char(chars[i])
  }
  let cleaned = cleaned_b.to_string()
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
fn ser_expr(expr : Expr) -> String {
  match expr {
    Num(text) => "[5,\{esc(normalize_number(text))}]"
    Bool(b) => if b { "true" } else { "false" }
    Null => "[106]"
    Str(s) => "[103,\{esc(s)}]"
    Var(name) => esc(name)
    Bin(op, l, r) => "[1,\{ser_expr(l)},\{esc(bin_op_text(op))},\{ser_expr(r)}]"
    Log(op, l, r) => "[3,\{ser_expr(l)},\{esc(log_op_text(op))},\{ser_expr(r)}]"
    Un(op, e) => "[4,\{esc(un_op_text(op))},\{ser_expr(e)}]"
    Ternary(c, a, b) => "[105,\{ser_expr(c)},\{ser_expr(a)},\{ser_expr(b)}]"
    Index(obj, idx) => "[8,\{ser_expr(obj)},\{ser_expr(idx)}]"
    Member(obj, prop) =>
      // `this.x.y` flattens the head: inner member becomes the bare
      // string "this.x", outer stays [7, base, prop] (upstream encoding).
      match obj {
        Var("this") => esc("this." + prop)
        _ => "[7,\{ser_expr(obj)},\{esc(prop)}]"
      }
    Call(callee, args) => {
      let arg_list = args.map(a => ser_expr(a)).join(",")
      "[6,\{esc(callee)},[\{arg_list}]]"
    }
    ArrayLit(elems) => "[100,[\{elems.map(e => ser_expr(e)).join(",")}]]"
    ObjectLit(fields) => {
      let parts = fields.map(pair => "\{key_of(pair.0)}:\{ser_expr(pair.1)}")
      "[104,{\{parts.join(",")}}]"
    }
  }
}

///|
fn ser_block(block : Stmt) -> String {
  match block {
    Block(stmts) => "[0,[\{stmts.map(s => ser_stmt(s)).join(",")}]]"
    other => "[0,[\{ser_stmt(other)}]]"
  }
}

///|
fn ser_stmt(stmt : Stmt) -> String {
  match stmt {
    Block(stmts) => "[0,[\{stmts.map(s => ser_stmt(s)).join(",")}]]"
    Let(name, mutable, init) =>
      if mutable {
        "[12,\{esc(name)},\{ser_expr(init)}]"
      } else {
        "[13,\{esc(name)},\{ser_expr(init)}]"
      }
    Assign(target, op, value) =>
      "[2,\{ser_target(target)},\{esc(op)},\{ser_expr(value)}]"
    ExprStmt(e) => ser_expr(e)
    Return(Some(e)) => "[10,\{ser_expr(e)}]"
    Return(None) => "[10]"
    If(cond, then_block, else_block) => {
      let base = "[11,\{ser_expr(cond)},\{ser_block(then_block)}"
      match else_block {
        Some(b) => base + ",\{ser_block(b)}]"
        None => base + "]"
      }
    }
    For(init, cond, update, body) =>
      "[14,\{ser_stmt(init)},\{ser_expr(cond)},\{ser_stmt(update)},\{ser_block(body)}]"
    ForOf(name, mutable, iter, body) => {
      let decl = if mutable { "[12,\{esc(name)}]" } else { "[13,\{esc(name)}]" }
      "[18,\{decl},\{ser_expr(iter)},\{ser_block(body)}]"
    }
    Break => "[17]"
    Continue => "[16]"
    Switch(disc, cases) => {
      let case_strs = cases.map(fn(pair) {
        let (case_expr, case_body) = pair
        let stmts = match case_body {
          Block(ss) => ss
          other => [other]
        }
        let body_str = stmts.map(s => ser_stmt(s)).join(",")
        match case_expr {
          Some(e) => "[\{ser_expr(e)},[\{body_str}]]"
          None => "[null,[\{body_str}]]"
        }
      })
      "[19,\{ser_expr(disc)},[\{case_strs.join(",")}]]"
    }
    Postfix(op, target) => "[102,\{esc(op)},\{ser_target(target)}]"
  }
}

///|
fn ser_target(target : Expr) -> String {
  match target {
    Var(name) => esc(name)
    _ => ser_expr(target)
  }
}

///|
fn ser_external(ext : External) -> String {
  match ext {
    F64(v) => "() => \{v.to_string()}"
    I64(v) => "() => \{v.to_string()}"
    Bool(b) => "() => \{if b { "true" } else { "false" }}"
    Vec2F(x, y) => "() => [\{x.to_string()},\{y.to_string()}]"
    Vec3F(x, y, z) =>
      "() => [\{x.to_string()},\{y.to_string()},\{z.to_string()}]"
    Vec4F(x, y, z, w) =>
      "() => [\{x.to_string()},\{y.to_string()},\{z.to_string()},\{w.to_string()}]"
    FnRef(name) => "() => \{name}"
  }
}

///|
/// Serialize a `GpuFn` to the plugin's metadata object form:
/// `{v:2,name:"f",ast:{params:[...],body:[...]},externals:{...}}`.
pub fn GpuFn::to_tinyest(self : GpuFn) -> String {
  let params = self.params
    .map(p => "{type:\"i\",name:\{esc(p.name)}}")
    .join(",")
  let ext_parts : Array[String] = []
  for k, v in self.externals {
    ext_parts.push("\{esc(k)}:\{ser_external(v)}")
  }
  let exts = ext_parts.join(",")
  // Entry kind, storage bindings, param attributes, and the return
  // attribute are extension fields (no upstream precedent in the
  // `{v:2}` format): each is emitted only when non-default, so
  // plain fragment registrations serialize byte-identically to
  // before these fields existed.
  let mut extra = ""
  match self.entry {
    Vertex => extra = extra + ",entry:\"vertex\""
    Fragment => ()
    Compute(x, y, z) => extra = extra + ",entry:\"compute(\{x},\{y},\{z})\""
  }
  if self.storage.length() > 0 {
    let parts : Array[String] = []
    for (name, elem) in self.storage {
      parts.push("\{esc(name)}:\"\{type_name(elem)}\"")
    }
    extra = extra + ",storage:{\{parts.join(",")}}"
  }
  let mut any_attr = false
  let attr_parts : Array[String] = []
  for i in 0..<self.params.length() {
    match param_attr_for(self.param_attrs, i) {
      Some(a) => {
        let fields : Array[String] = []
        match a.location {
          Some(n) => fields.push("location:\{n}")
          None => ()
        }
        match a.builtin {
          Some(b) => fields.push("builtin:\{esc(b)}")
          None => ()
        }
        match a.interpolate {
          Some(t) => fields.push("interpolate:\{esc(t)}")
          None => ()
        }
        if fields.length() > 0 {
          any_attr = true
        }
        attr_parts.push("{\{fields.join(",")}}")
      }
      None => attr_parts.push("{}")
    }
  }
  if any_attr {
    extra = extra + ",param_attrs:[\{attr_parts.join(",")}]"
  }
  match self.ret_attr {
    Some(a) => extra = extra + ",ret_attr:\{esc(a)}"
    None => ()
  }
  "{v:2,name:\{esc(self.name)},ast:{params:[\{params}],body:\{ser_block(self.body)}},externals:{\{exts}}\{extra}}"
}
