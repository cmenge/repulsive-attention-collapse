#!/bin/bash
# Phase 3 (no network, no /Users): own statement and axiom print; then a negative control of the audit.
set -u
. LEAN_BUILD_DIR/scripts/env.sh
cd "$W/repo" || exit 9
SB="sandbox-exec -f $W/scripts/offline.sb"
echo "== own check file"
$SB lake env lean "$W/scripts/Check.lean" 2>&1
echo "== own check rc=$?"
echo "== control 1: replace the proof of f_zero by sorry; the build must fail in Audit"
cp Attention/Basic.lean "$W/logs/Basic.lean.orig"
python3 -I - Attention/Basic.lean <<'PY'
import sys
p = sys.argv[1]; s = open(p, encoding="utf-8").read()
old = "theorem f_zero (β : ℝ) : f β 0 = 0 := by simp [f]"
assert s.count(old) == 1
open(p, "w", encoding="utf-8").write(s.replace(old, "theorem f_zero (β : ℝ) : f β 0 = 0 := by sorry"))
PY
$SB lake build 2>&1 | grep -vE "^✔" | cut -c1-200 | head -40
echo "== control 1 build rc=${PIPESTATUS[0]} (must not be 0)"
cp "$W/logs/Basic.lean.orig" Attention/Basic.lean
echo "== control 2: change one expected axiom list in Audit.lean; the build must fail"
cp Audit.lean "$W/logs/Audit.lean.orig"
python3 -I - Audit.lean <<'PY'
import sys
p = sys.argv[1]; s = open(p, encoding="utf-8").read()
old = "/-- info: 'Attention.three_cluster' depends on axioms: [propext, Classical.choice, Quot.sound] -/"
assert s.count(old) == 1
open(p, "w", encoding="utf-8").write(s.replace(old, "/-- info: 'Attention.three_cluster' depends on axioms: [propext, Quot.sound] -/"))
PY
$SB lake build 2>&1 | grep -vE "^✔" | cut -c1-200 | head -20
echo "== control 2 build rc=${PIPESTATUS[0]} (must not be 0)"
cp "$W/logs/Audit.lean.orig" Audit.lean
echo "== restore and build again"
$SB lake build 2>&1 | tail -4
echo "== final build rc=${PIPESTATUS[0]}"
shasum -a 256 lake-manifest.json lakefile.toml lean-toolchain Attention.lean Audit.lean Attention/*.lean | awk '{print $1}' | sort | cmp - "$W/logs/b.txt" && echo "all nine files are equal to the download again"
