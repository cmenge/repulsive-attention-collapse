#!/bin/bash
# Phase 1 (network): official toolchain, official dependencies at the pinned revisions, official Mathlib cache.
# It does not elaborate any file of the repository.
set -u
. LEAN_BUILD_DIR/scripts/env.sh
cd "$W/repo" || exit 9
echo "== start $(date -u +%H:%M:%S)"
elan toolchain install "$(cat lean-toolchain)" 2>&1 | tail -5
echo "== toolchain rc=$? $(date -u +%H:%M:%S)"
elan toolchain list
lean --version
lake --version
echo "== cache get"
lake exe cache get 2>&1 | tail -40
echo "== cache rc=${PIPESTATUS[0]} $(date -u +%H:%M:%S)"
