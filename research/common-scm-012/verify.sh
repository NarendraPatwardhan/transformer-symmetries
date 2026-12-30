#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 4 ]]; then
  echo "Usage: verify.sh /path/to/rustc /path/to/compatible/causal /path/to/lean EMPTY_OUTPUT_PARENT" >&2
  exit 2
fi
rustc=$(realpath "$1"); causal=$(realpath "$2"); lean=$(realpath "$3"); work=$(realpath "$4")
root=$(cd "$(dirname "$0")" && pwd)
[[ -d "$work" && -z "$(ls -A "$work")" ]] || { echo 'Output parent must already exist and be empty' >&2; exit 2; }
cd "$root"
sha256sum -c SHA256SUMS
"$rustc" --edition=2024 -O common.rs -o "$work/common-compiler"
"$work/common-compiler" "$root/sources/model11-native.admg" "$causal" "$work/generated"
"$rustc" --edition=2024 -O sign_evidence.rs -o "$work/sign-evidence"
"$work/sign-evidence" > "$work/sign-evidence.tsv"
cmp "$work/sign-evidence.tsv" sign-evidence.tsv
"$lean" "$work/generated/GraphObligations.lean" > "$work/generated/GraphObligations.check.log" 2>&1
[[ ! -s "$work/generated/GraphObligations.check.log" ]] || { cat "$work/generated/GraphObligations.check.log"; exit 1; }
for file in graphs/*; do
  name=${file#graphs/}
  cmp "$file" "$work/generated/$name"
done
(cd "$work/generated" && sha256sum -c "$root/COMPILED_SHA256SUMS")
echo 'PASS: context graphs and registries regenerated; actual native graph compiler receipts and Lean graph obligations verified.'
