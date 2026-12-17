///|
/// Packed uniform schema builder, WGSL identifier sanitization, and dirty-tracked
/// `UniformStore` backed by `@TypeGpu.TypedBuffer::patch`.

///|
/// Replace characters outside `[a-zA-Z0-9_]` with `'_'` so identifiers are
/// safe in WGSL struct member and binding names.
pub fn sanitize_id(id : String) -> String {
  let out = StringBuilder()
  for ch in id {
    let code = ch.to_int()
    let ok = (code >= 0x30 && code <= 0x39) ||
      (code >= 0x41 && code <= 0x5A) ||
      (code >= 0x61 && code <= 0x7A) ||
      code == 0x5F
    if ok {
      out.write_char(ch)
    } else {
      out.write_char('_')
    }
  }
  out.to_string()
}

///|
fn is_wgsl_reserved_field(name : String) -> Bool {
  match name {
    "alias"
    | "break"
    | "case"
    | "const"
    | "const_assert"
    | "continue"
    | "continuing"
    | "default"
    | "diagnostic"
    | "discard"
    | "else"
    | "enable"
    | "false"
    | "fn"
    | "for"
    | "if"
    | "let"
    | "loop"
    | "override"
    | "requires"
    | "return"
    | "struct"
    | "switch"
    | "true"
    | "var"
    | "while"
    | "NULL"
    | "Self"
    | "abstract"
    | "active"
    | "alignas"
    | "alignof"
    | "as"
    | "asm"
    | "asm_fragment"
    | "async"
    | "attribute"
    | "auto"
    | "await"
    | "become"
    | "cast"
    | "catch"
    | "class"
    | "co_await"
    | "co_return"
    | "co_yield"
    | "coherent"
    | "column_major"
    | "common"
    | "compile"
    | "compile_fragment"
    | "concept"
    | "const_cast"
    | "consteval"
    | "constexpr"
    | "constinit"
    | "crate"
    | "debugger"
    | "decltype"
    | "delete"
    | "demote"
    | "demote_to_helper"
    | "do"
    | "dynamic_cast"
    | "enum"
    | "explicit"
    | "export"
    | "extends"
    | "extern"
    | "external"
    | "fallthrough"
    | "filter"
    | "final"
    | "finally"
    | "friend"
    | "from"
    | "fxgroup"
    | "get"
    | "goto"
    | "groupshared"
    | "highp"
    | "impl"
    | "implements"
    | "import"
    | "inline"
    | "instanceof"
    | "interface"
    | "layout"
    | "lowp"
    | "macro"
    | "macro_rules"
    | "match"
    | "mediump"
    | "meta"
    | "mod"
    | "module"
    | "move"
    | "mut"
    | "mutable"
    | "namespace"
    | "new"
    | "nil"
    | "noexcept"
    | "noinline"
    | "nointerpolation"
    | "non_coherent"
    | "noncoherent"
    | "noperspective"
    | "null"
    | "nullptr"
    | "of"
    | "operator"
    | "package"
    | "packoffset"
    | "partition"
    | "pass"
    | "patch"
    | "pixelfragment"
    | "precise"
    | "precision"
    | "premerge"
    | "priv"
    | "protected"
    | "pub"
    | "public"
    | "readonly"
    | "ref"
    | "regardless"
    | "register"
    | "reinterpret_cast"
    | "require"
    | "resource"
    | "restrict"
    | "self"
    | "set"
    | "shared"
    | "sizeof"
    | "smooth"
    | "snorm"
    | "static"
    | "static_assert"
    | "static_cast"
    | "std"
    | "subroutine"
    | "super"
    | "target"
    | "template"
    | "this"
    | "thread_local"
    | "throw"
    | "trait"
    | "try"
    | "type"
    | "typedef"
    | "typeid"
    | "typename"
    | "typeof"
    | "union"
    | "unless"
    | "unorm"
    | "unsafe"
    | "unsized"
    | "use"
    | "using"
    | "varying"
    | "virtual"
    | "volatile"
    | "wgsl"
    | "where"
    | "with"
    | "writeonly"
    | "yield"
    | "sampler"
    | "uniform"
    | "storage" => true
    _ => false
  }
}

///|
/// Sanitize a WGSL struct member name, prefixing reserved WGSL keywords,
/// leading digits, or double-underscore names so struct fields never collide.
pub fn sanitize_field_name(name : String) -> String {
  let s = sanitize_id(name)
  if s.is_empty() || s == "_" {
    return "f_field"
  }
  let first = s.code_unit_at(0)
  if (first >= 0x30 && first <= 0x39) ||
    s.has_prefix("__") ||
    is_wgsl_reserved_field(s) {
    "f_" + s
  } else {
    s
  }
}

///|
/// Compute the per-node uniform struct member key (`n_<sanitized_id>`).
pub fn node_struct_key(node_id : String) -> String {
  "n_" + sanitize_id(node_id)
}

///|
/// Supported WGSL scalar/vector types for per-node uniform fields.
#derive(Eq, Debug)
pub(all) enum UniformFieldType {
  F32
  Vec2f
  Vec3f
  Vec4f
}

///|
/// Convert a `UniformFieldType` into its `@TypeGpu.Layout`.
pub fn UniformFieldType::to_layout(self : UniformFieldType) -> @TypeGpu.Layout {
  match self {
    F32 => @TypeGpu.Layout::F32
    Vec2f => @TypeGpu.Layout::Vec2f
    Vec3f => @TypeGpu.Layout::Vec3f
    Vec4f => @TypeGpu.Layout::Vec4f
  }
}

///|
/// Convert a `UniformFieldType` into its `@TypeGpu.WgslType`.
pub fn UniformFieldType::to_wgsl(self : UniformFieldType) -> @TypeGpu.WgslType {
  match self {
    F32 => @TypeGpu.WgslType::F32
    Vec2f => @TypeGpu.WgslType::Vec2f
    Vec3f => @TypeGpu.WgslType::Vec3f
    Vec4f => @TypeGpu.WgslType::Vec4f
  }
}

///|
/// Return the zero-initialized `@TypeGpu.Value` for `self`.
pub fn UniformFieldType::default_value(
  self : UniformFieldType,
) -> @TypeGpu.Value {
  match self {
    F32 => @TypeGpu.Value::ScalarF(0.0)
    Vec2f => @TypeGpu.Value::VecOf([0.0, 0.0])
    Vec3f => @TypeGpu.Value::VecOf([0.0, 0.0, 0.0])
    Vec4f => @TypeGpu.Value::VecOf([0.0, 0.0, 0.0, 0.0])
  }
}

///|
/// Declaration of a single per-node uniform field.
pub(all) struct UniformFieldSpec {
  name : String
  ty : UniformFieldType
  default_value : @TypeGpu.Value
}

///|
/// Declaration of all uniform fields belonging to one graph node.
pub(all) struct NodeUniformSpec {
  node_id : String
  struct_key : String
  fields : Array[UniformFieldSpec]
}

///|
/// CPU mirror for the `_sys` system uniform block (`time`, viewport sizes,
/// `aspect`, and `pointer` state).
pub(all) struct SystemUniformValues {
  mut time : Double
  mut viewport_w : Double
  mut viewport_h : Double
  mut logical_w : Double
  mut logical_h : Double
  mut aspect : Double
  mut pointer_x : Double
  mut pointer_y : Double
  mut pointer_active : Double
}

///|
/// Default `SystemUniformValues` (`1x1` viewport, centered pointer, `time = 0.0`).
pub fn default_system_uniforms() -> SystemUniformValues {
  {
    time: 0.0,
    viewport_w: 1.0,
    viewport_h: 1.0,
    logical_w: 1.0,
    logical_h: 1.0,
    aspect: 1.0,
    pointer_x: 0.5,
    pointer_y: 0.5,
    pointer_active: 0.0,
  }
}

///|
/// Pack `self` into a `@TypeGpu.Value::FieldsOf` matching `system_uniform_layout()`.
pub fn SystemUniformValues::to_value(
  self : SystemUniformValues,
) -> @TypeGpu.Value {
  @TypeGpu.Value::FieldsOf([
    @TypeGpu.Value::ScalarF(self.time),
    @TypeGpu.Value::VecOf([self.viewport_w, self.viewport_h]),
    @TypeGpu.Value::VecOf([self.logical_w, self.logical_h]),
    @TypeGpu.Value::ScalarF(self.aspect),
    @TypeGpu.Value::VecOf([self.pointer_x, self.pointer_y]),
    @TypeGpu.Value::ScalarF(self.pointer_active),
  ])
}

///|
/// `@TypeGpu.Layout` for `SystemUniforms` (`48` bytes total, a multiple of `16`
/// under WGSL uniform alignment rules).
pub fn system_uniform_layout() -> @TypeGpu.Layout {
  @TypeGpu.Layout::StructOf("SystemUniforms", [
    ("time", @TypeGpu.Layout::F32),
    ("viewport_size", @TypeGpu.Layout::Vec2f),
    ("logical_viewport_size", @TypeGpu.Layout::Vec2f),
    ("aspect", @TypeGpu.Layout::F32),
    ("pointer", @TypeGpu.Layout::Vec2f),
    ("pointer_active", @TypeGpu.Layout::F32),
  ])
}

///|
/// `@TypeGpu.WgslType` for `SystemUniforms` matching `system_uniform_layout()`.
pub fn system_uniform_wgsl_ty() -> @TypeGpu.WgslType {
  @TypeGpu.WgslType::Struct("SystemUniforms", [
    ("time", @TypeGpu.WgslType::F32),
    ("viewport_size", @TypeGpu.WgslType::Vec2f),
    ("logical_viewport_size", @TypeGpu.WgslType::Vec2f),
    ("aspect", @TypeGpu.WgslType::F32),
    ("pointer", @TypeGpu.WgslType::Vec2f),
    ("pointer_active", @TypeGpu.WgslType::F32),
  ])
}

///|
fn build_padded_node_struct(
  spec : NodeUniformSpec,
) -> (@TypeGpu.Layout, @TypeGpu.WgslType, @TypeGpu.Value) {
  let layout_fields : Array[(String, @TypeGpu.Layout)] = []
  let wgsl_fields : Array[(String, @TypeGpu.WgslType)] = []
  let init_vals : Array[@TypeGpu.Value] = []
  let used : Map[String, Bool] = Map([])
  for f in spec.fields {
    let fname = sanitize_field_name(f.name)
    used[fname] = true
    layout_fields.push((fname, f.ty.to_layout()))
    wgsl_fields.push((fname, f.ty.to_wgsl()))
    init_vals.push(f.default_value)
  }
  let sname = "Node_" + spec.struct_key
  // Pad each nested uniform struct to a 16-byte multiple so `schema.pack`,
  // `patch_ranges`, and WGSL `struct_decl_block` produce identical offsets.
  let mut pad_idx = 0
  while @TypeGpu.size_of(
          @TypeGpu.Layout::StructOf(sname, layout_fields),
          Uniform,
        ) %
        16 !=
        0 {
    let mut pad_name = "_pad\{pad_idx}"
    while used.contains(pad_name) {
      pad_name = "_" + pad_name
    }
    used[pad_name] = true
    pad_idx += 1
    layout_fields.push((pad_name, @TypeGpu.Layout::F32))
    wgsl_fields.push((pad_name, @TypeGpu.WgslType::F32))
    init_vals.push(@TypeGpu.Value::ScalarF(0.0))
  }
  (
    @TypeGpu.Layout::StructOf(sname, layout_fields),
    @TypeGpu.WgslType::Struct(sname, wgsl_fields),
    @TypeGpu.Value::FieldsOf(init_vals),
  )
}

///|
/// Build the combined `ShaderUniforms` `@TypeGpu.Layout` and `@TypeGpu.WgslType`
/// for `_sys` plus all non-empty `NodeUniformSpec` entries.
pub fn build_combined_uniform_schema(
  specs : ArrayView[NodeUniformSpec],
  system~ : SystemUniformValues = default_system_uniforms(),
) -> (@TypeGpu.Layout, @TypeGpu.WgslType, @TypeGpu.Value) {
  let layout_members : Array[(String, @TypeGpu.Layout)] = [
    ("_sys", @TypeGpu.Layout::Aligned(16, system_uniform_layout())),
  ]
  let wgsl_members : Array[(String, @TypeGpu.WgslType)] = [
    ("_sys", system_uniform_wgsl_ty()),
  ]
  let init_members : Array[@TypeGpu.Value] = [system.to_value()]
  for spec in specs {
    if spec.fields.is_empty() {
      continue
    }
    let (nl, nw, nv) = build_padded_node_struct(spec)
    layout_members.push((spec.struct_key, @TypeGpu.Layout::Aligned(16, nl)))
    wgsl_members.push((spec.struct_key, nw))
    init_members.push(nv)
  }
  (
    @TypeGpu.Layout::StructOf("ShaderUniforms", layout_members),
    @TypeGpu.WgslType::Struct("ShaderUniforms", wgsl_members),
    @TypeGpu.Value::FieldsOf(init_members),
  )
}

///|
/// Combined `ShaderUniforms` `@TypeGpu.Layout` for `specs` (empty node structs omitted).
pub fn combined_uniform_layout(
  specs : ArrayView[NodeUniformSpec],
) -> @TypeGpu.Layout {
  build_combined_uniform_schema(specs).0
}

///|
/// Combined `ShaderUniforms` `@TypeGpu.WgslType` for `specs` (empty node structs omitted).
pub fn combined_uniform_wgsl_ty(
  specs : ArrayView[NodeUniformSpec],
) -> @TypeGpu.WgslType {
  build_combined_uniform_schema(specs).1
}

///|
/// Dirty-tracked uniform buffer store holding `_sys` and all per-node uniform
/// structs, flushing sparse updates via `@TypeGpu.TypedBuffer::patch`.
pub struct UniformStore {
  layout : @TypeGpu.Layout
  wgsl_ty : @TypeGpu.WgslType
  buffer : @TypeGpu.TypedBuffer
  priv mut system_vals : SystemUniformValues
  priv mut system_dirty : Bool
  priv known_fields : Map[String, Bool]
  priv dirty_patches : Map[String, @TypeGpu.Value]
}

///|
/// Allocate and seed a `UniformStore` on `root` for `specs`.
pub fn UniformStore::new(
  root : @TypeGpu.Root,
  specs : ArrayView[NodeUniformSpec],
  initial_system~ : SystemUniformValues = default_system_uniforms(),
  label~ : String = "shader_uniforms",
) -> UniformStore raise @gpu.GpuError {
  let (layout, wgsl_ty, init_val) = build_combined_uniform_schema(
    specs,
    system=initial_system,
  )
  let buffer = root.typed_uniform(layout, initial=Some(init_val), label~)
  let known_fields : Map[String, Bool] = Map([])
  for spec in specs {
    for f in spec.fields {
      let path = "\{spec.struct_key}.\{sanitize_field_name(f.name)}"
      known_fields[path] = true
    }
  }
  {
    layout,
    wgsl_ty,
    buffer,
    system_vals: initial_system,
    system_dirty: false,
    known_fields,
    dirty_patches: Map([]),
  }
}

///|
/// Update the `_sys` system uniform values and mark `_sys` dirty for the next `flush()`.
pub fn UniformStore::set_system(
  self : UniformStore,
  sys : SystemUniformValues,
) -> Unit {
  self.system_vals = sys
  self.system_dirty = true
}

///|
/// Read the current CPU mirror of `_sys`.
pub fn UniformStore::system(self : UniformStore) -> SystemUniformValues {
  self.system_vals
}

///|
/// Stage a sparse update to `node_id`'s `field`, flushed on the next `flush()`.
pub fn UniformStore::set_field(
  self : UniformStore,
  node_id : String,
  field : String,
  value : @TypeGpu.Value,
) -> Unit {
  let path = "\{node_struct_key(node_id)}.\{sanitize_field_name(field)}"
  if self.known_fields.contains(path) {
    self.dirty_patches[path] = value
  }
}

///|
/// Return `true` when any `_sys` or per-node field has pending unflushed writes.
pub fn UniformStore::is_dirty(self : UniformStore) -> Bool {
  self.system_dirty || !self.dirty_patches.is_empty()
}

///|
/// Return the `@gpu.BindingResource` for binding `self.buffer` at `@group(0) @binding(0)`.
pub fn UniformStore::as_binding(self : UniformStore) -> @gpu.BindingResource {
  self.buffer.as_binding()
}

///|
/// Coalesce and upload all pending dirty uniform patches via `TypedBuffer::patch`.
pub fn UniformStore::flush(self : UniformStore) -> Unit raise @gpu.GpuError {
  if !self.is_dirty() {
    return
  }
  let patches : Array[(String, @TypeGpu.Value)] = []
  if self.system_dirty {
    let s = self.system_vals
    patches.push(("_sys.time", @TypeGpu.Value::ScalarF(s.time)))
    patches.push(
      (
        "_sys.viewport_size",
        @TypeGpu.Value::VecOf([s.viewport_w, s.viewport_h]),
      ),
    )
    patches.push(
      (
        "_sys.logical_viewport_size",
        @TypeGpu.Value::VecOf([s.logical_w, s.logical_h]),
      ),
    )
    patches.push(("_sys.aspect", @TypeGpu.Value::ScalarF(s.aspect)))
    patches.push(
      ("_sys.pointer", @TypeGpu.Value::VecOf([s.pointer_x, s.pointer_y])),
    )
    patches.push(
      ("_sys.pointer_active", @TypeGpu.Value::ScalarF(s.pointer_active)),
    )
  }
  for path, val in self.dirty_patches {
    patches.push((path, val))
  }
  self.buffer.patch(patches[:])
  self.dirty_patches.clear()
  self.system_dirty = false
}
