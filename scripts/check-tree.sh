#!/usr/bin/env bash
# Verify repository tree invariants for opraying/typegpu:
#   (a) Every @Pkg. reference in compiled non-test *.mbt has a matching moon.pkg import.
#   (b) Zero raw `extern` declarations in native+js packages (`TypeGpu`, `examples`).
#   (c) Zero stray .ts/.js/.mts/.cjs sources tracked/unignored in the repo.
#   (d) Consumer neutrality inside core packages (`TypeGpu/`, `GpuLiveTest/`) and zero hardcoded /Users/... paths.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

python3 - <<'PY'
import glob
import os
import re
import subprocess
import sys

root = os.path.abspath(".")
errors = []

def parse_moon_pkg_non_test_imports(pkg_file):
    aliases = set()
    with open(pkg_file, "r", encoding="utf-8") as f:
        text = f.read()
    for m in re.finditer(r'import\s*\{(.*?)\}(\s*for\s*"[^"]+")?', text, re.S):
        if m.group(2):
            continue
        for line in m.group(1).splitlines():
            line = re.sub(r"//.*", "", line).strip()
            if not line:
                continue
            am = re.match(r'"([^"]+)"(?:\s+as)?\s+@([A-Za-z_][A-Za-z0-9_]*)', line)
            if am:
                aliases.add(am.group(2))
                continue
            am_as = re.match(r'"([^"]+)"\s+as\s+([A-Za-z_][A-Za-z0-9_]*)', line)
            if am_as:
                aliases.add(am_as.group(2))
                continue
            pm = re.match(r'"([^"]+)"', line)
            if pm:
                aliases.add(pm.group(1).rsplit("/", 1)[-1])
    return aliases, text

pkg_files = sorted(
    p for p in glob.glob("**/moon.pkg", recursive=True)
    if not any(seg in p.split(os.sep) for seg in ("_build", "_cache", "_release", ".mooncakes", "node_modules", "vendor", "scratchpad"))
)

mbt_count = 0
for pkg_file in pkg_files:
    pkg_dir = os.path.dirname(pkg_file)
    aliases, pkg_text = parse_moon_pkg_non_test_imports(pkg_file)
    is_pure_dual = 'supported_targets = "native+js"' in pkg_text
    in_examples = pkg_dir == "examples" or pkg_dir.startswith("examples/")
    for mbt in sorted(glob.glob(os.path.join(pkg_dir, "*.mbt"))):
        base = os.path.basename(mbt)
        if base.endswith("_test.mbt") or base.endswith("_wbtest.mbt"):
            continue
        # Generator input shaders in examples/ are parsed by prebuild.mbtx and do not use @Pkg. aliases
        if in_examples and not base.endswith(".gpu.mbt") and base != "support.mbt":
            continue
        mbt_count += 1
        src = open(mbt, encoding="utf-8").read()
        if not in_examples and re.search(r"\b(holt|frame-host|cocos-app)\b", src, re.I):
            errors.append(f"{mbt}: consumer-specific internal name forbidden in core package")
        for raw_line in src.splitlines():
            line = raw_line.split("//", 1)[0]
            if is_pure_dual and re.search(r'\bextern\s+"', line):
                errors.append(f"{mbt}: raw extern declaration forbidden in pure native+js package")
            for m in re.finditer(r'(?<![A-Za-z0-9_])@([A-Za-z_][A-Za-z0-9_]*)\.', line):
                alias = m.group(1)
                if alias not in aliases and alias not in ("builtin", "json", "debug", "string"):
                    errors.append(f"{mbt}: @{alias}. referenced without import in {pkg_file}")

if os.path.isdir(os.path.join(root, ".git")):
    tracked_all = subprocess.check_output(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
        cwd=root,
        text=True,
    ).splitlines()
    for f in tracked_all:
        if f.startswith("scratchpad/") or not os.path.isfile(f):
            continue
        if re.search(r'\.(ts|js|mts|cjs)$', f) and not f.startswith("scripts/"):
            errors.append(f"{f}: unexpected TS/JS source file in MoonBit repo")
        try:
            txt = open(f, encoding="utf-8").read()
        except UnicodeDecodeError:
            continue
        if re.search(r"/" + r"Users/[A-Za-z0-9_-]+", txt):
            errors.append(f"{f}: hardcoded concrete user path forbidden")

if errors:
    for e in errors:
        print(f"FAIL: {e}", file=sys.stderr)
    sys.exit(1)

print(f"check-tree: ok ({mbt_count} compiled non-test .mbt files across {len(pkg_files)} packages, 0 FFI leaks, 0 stray TS/JS files)")
PY
