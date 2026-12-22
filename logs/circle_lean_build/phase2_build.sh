#!/bin/bash
# Phase 2 (no network, no access to /Users): elaborate the repository's Lean files.
set -u
. LEAN_BUILD_DIR/scripts/env.sh
cd "$W/repo" || exit 9
echo "== start $(date -u +%H:%M:%S)"
if sandbox-exec -f "$W/scripts/offline.sb" /usr/bin/true 2>/dev/null; then
  echo "== sandbox profile active (no network, no /Users)"
  sandbox-exec -f "$W/scripts/offline.sb" /bin/bash -c 'curl -sS -m 5 -o /dev/null https://example.com && echo "NETWORK OPEN (bad)" || echo "network closed (good)"; ls /Users >/dev/null 2>&1 && echo "/Users readable (bad)" || echo "/Users closed (good)"'
  sandbox-exec -f "$W/scripts/offline.sb" lake build 2>&1 | tail -80
  echo "== build rc=${PIPESTATUS[0]} $(date -u +%H:%M:%S)"
else
  echo "== sandbox-exec is not available here; build with the isolated environment only"
  lake build 2>&1 | tail -80
  echo "== build rc=${PIPESTATUS[0]} $(date -u +%H:%M:%S)"
fi
