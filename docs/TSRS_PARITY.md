# TSRS parity status (opraying/typegpu vs TSRS `ts_ext_typegpu`, 68 cases)

Census performed 2026-12-16 against
`tsrs/crates/ts_ext_typegpu/cases/` (68 case directories; several
auto-naming cases duplicate the same input, so distinct semantics
are fewer). Status meanings: **COVERED** = MoonBit fixture +
snapshot (tinyest and/or WGSL) pinning the same semantics ·
**PARTIAL** = fixture exists but a facet is unpinned or only partly
exercised · **GAP-A** = expressible today, fixture added ·
**GAP-B** = blocked by a named generator construct (exact abort
recorded) · **GAP-C** = TS-source-transform surface with no
MoonBit analog (idiom given instead).

## Counts after the 2026-12-16 alignment round

| status | then | now |
|---|---|---|
| COVERED | 10 | 14 |
| PARTIAL | 13 | 9 |
| GAP-A | 1 | 0 |
| GAP-B | 11 | 11 |
| GAP-C | 33 | 33 |

Per category: tinyest-ast **9/9 COVERED** (index-access and logical
upgraded this round — co-located `a[i]` + `o["k"]` fixture and
nested `(a && b) || (c ?? a)` fixture, tinyest bodies byte-identical
to TSRS `theirs.ts`); externals 3 COVERED / 1 GAP-B (`$` deref) /
1 GAP-C (private props); shells 2 PARTIAL / 1 GAP-B / 2 GAP-C;
use-gpu-directive 2 COVERED / 3 PARTIAL / 9 GAP-B / 6 GAP-C;
aliasing 3 GAP-C; auto-naming 20 GAP-C + 4 PARTIAL;
typescript-syntax-as-type 1 GAP-C; embedded-metadata 1 PARTIAL.

## GAP-B (11) — blocked constructs and the MoonBit idioms that replace them

All GAP-B rows reduce to four constructs. Each aborts loudly in the
generator (verified by probes); none silently miscompiles.

1. **Nested marked fns** (`/// @gpu fn` inside a fn/if/match body,
   5 rows incl. hoisting/shadowing/in-switch variants).
   Idiom: lift helpers to top-level `/// @gpu fn`s and call them —
   probe-verified (`tsrs_sibling` fixture). Registration is
   order-independent because fixtures are scanned, not compiled, so
   TS hoisting semantics have no output analog.
2. **Inline fn/arrow expressions as call arguments or object
   values** (3 shell-arg rows + object-methods row).
   Idiom: named top-level `/// @gpu fn` (or arrow-let) referenced by
   name; the callee becomes an `FnRef` external / sibling.
3. **`$` deref member** (`counter.$.x`, `buffer.$`, 2 rows).
   Tokenizer abort on `$`. Idiom: bare external name
   (`count_mutable += 3.0` in numeric_ops) — storage/comptime lets
   are already globals.
4. **Named record construction** `Point { x: 1 }` — now a hard
   abort with guidance (previously a silent misparse). Idiom:
   object literals `{ x: value }` for entry returns
   (`ret_fields`), or a plain constructor call.

Also GAP-B-class (kept as loud aborts, documented idioms):
call-rooted method chains `x.abs().ceil()` — bind the receiver
with `let` first (`let t = x.abs(); t.ceil()`), which is also the
natural MoonBit style; `@`-prefixed calls (`@sin(x)`) — MoonBit
has no `@name` call syntax, use bare/`@pkg.`-free names per the
generator subset.

## GAP-C (33) — TS transform surface, intentionally not implemented

Import aliasing (`tgpu as ...`, default/namespace imports),
AUTONAME wrapping (`.$name(...)`), class-field shells and
`this.*` access, export-list/default-export forms, comment
carry-over and emission reordering (hoisting), `typescript-syntax-
as-type`. MoonBit equivalents: package imports are explicit in
`moon.pkg`; names come from the MoonBit binding; struct/layout
names are given at declaration (`StructOf("Params", ...)`,
`label~`); marked fns are found by scanning top-level items —
source order and nesting do not affect registration.

## Known approximations (by design)

- `??` (coalesce) lowers to its left operand in WGSL (typed WGSL
  values are never null); the AST/tinyest shape is fully pinned.
- Fixtures referencing host externals (`ext`, `cfg`, sibling
  `FnRef`s) are snapshot-only by design: standalone WGSL cannot
  naga-validate without host declarations (5 of 57 swept modules).
- Unsized `array<T>` value parameters are pinned at AST level;
  WGSL forbids them as parameters (4 swept modules).
