#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 3 ]]; then echo 'Usage: verify.sh RUSTC LEAN EMPTY_OUTPUT_PARENT' >&2; exit 2; fi
rustc=$(realpath "$1"); lean=$(realpath "$2"); work=$(realpath "$3"); root=$(cd "$(dirname "$0")" && pwd)
[[ -d "$work" && -z "$(ls -A "$work")" ]] || { echo 'Output parent must exist and be empty' >&2; exit 2; }
cd "$root"
sha256sum -c SHA256SUMS
# Independently verify the registry's own graph identity pins.
tail -n +2 CONTEXT_REGISTRY.tsv | while IFS=$'\t' read -r name graph role vertices arrows digest; do
  [[ $(sha256sum "$graph" | cut -d' ' -f1) == "$digest" ]]
done
"$rustc" --edition=2024 -O verify_registry.rs -o "$work/verify-registry"
"$work/verify-registry" "$root" > "$work/REGISTRY_CHECK.log"
cmp REGISTRY_CHECK.log "$work/REGISTRY_CHECK.log"
node sign-evidence-14.mjs "$work/SIGN_EVIDENCE.tsv"
cmp SIGN_EVIDENCE.tsv "$work/SIGN_EVIDENCE.tsv"
for proof in proofs/*.lean; do
  name=$(basename "${proof%.lean}")
  "$lean" "$proof" > "$work/$name.check.log" 2>&1
  if grep -Eq "sorryAx|error:|declaration uses 'sorry'" "$work/$name.check.log"; then cat "$work/$name.check.log"; exit 1; fi
  echo "PASS actual proof $name"
done
echo 'PASS actual directed graphs, contextual definitions, scoped sign evidence and checked finite proofs. No training or protected evaluations.'
