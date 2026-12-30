#!/usr/bin/env bash
# Independent proof replay; no trainer, runtime, graph compiler or data.
set -euo pipefail
cd "$(dirname "$0")"
: "${LEAN:?provide exact pinned Lean 4.32.2 executable}"
"$LEAN" --version | tee /dev/stderr | grep -q 'version 4.32.2'
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
export LEAN_PATH="$work"
for module in Model11Finite Model11Algebra Model11Mask; do
  "$LEAN" -o "$work/$module.olean" "$module.lean"
done
"$LEAN" Model11Audit.lean
echo 'Pinned Model11 Lean kernel + transitive axiom audit: PASS'
