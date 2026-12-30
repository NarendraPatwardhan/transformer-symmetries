#!/usr/bin/env bash
# Independent certificate replay. Requires pinned Rust only to regenerate
# the *public* graph/registry transcription; Lean checks the proofs.
set -euo pipefail
cd "$(dirname "$0")"
: "${LEAN:?provide exact pinned Lean 4.32.2 executable}"
: "${RUSTC:?provide exact pinned Rust 1.95.0 executable}"
"$LEAN" --version | tee /dev/stderr | grep -q 'version 4.32.2'
"$RUSTC" --version | tee /dev/stderr | grep -q 'rustc 1.95.0'
temp=$(mktemp -d)
trap 'rm -rf "$temp"' EXIT
sha256sum -c SOURCE_LINKS.sha256
# The exact upstream registry retains its include_str paths; these two
# copies must match the reviewed, public graph files byte-for-byte.
for graph in graph-model9-paired-response.admg graph-model9-crosschange-off.admg; do
  cmp "../$graph" "vendor/research/revision-009-candidate/$graph"
done
"$RUSTC" --edition=2024 -Awarnings DumpQueries.rs -o "$temp/dump-queries"
"$temp/dump-queries" "$temp/exported"
for file in exported/*.admg exported/registry.tsv exported/Model9RegistryData.lean; do
  cmp "$file" "$temp/exported/$(basename "$file")"
done
cmp Model9RegistryData.lean exported/Model9RegistryData.lean
./generate_graph_witness.sh > "$temp/Model9GraphData.lean"
./generate_graph_witness.sh --compiled > "$temp/Model9CompiledGraphData.lean"
cmp Model9GraphData.lean "$temp/Model9GraphData.lean"
cmp Model9CompiledGraphData.lean "$temp/Model9CompiledGraphData.lean"
echo 'Exact public graph and registry transcript regeneration: PASS'
export LEAN_PATH="$temp"
for module in Model9Controlled Model9GraphData Model9Graph Model9RegistryData Model9Registry Model9CompiledGraphData Model9CompiledGraph; do
  "$LEAN" -o "$temp/$module.olean" "$module.lean"
done
"$LEAN" Model9Audit.lean
echo 'Pinned Lean kernel + transitive axiom audit: PASS'
