#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 5 ]]; then echo 'Usage: verify.sh MODEL12_DIR RUSTC CAUSAL_CLI LEAN EMPTY_OUTPUT_PARENT' >&2; exit 2; fi
base=$(realpath "$1"); rustc=$(realpath "$2"); causal=$(realpath "$3"); lean=$(realpath "$4"); work=$(realpath "$5")
root=$(cd "$(dirname "$0")" && pwd)
[[ -d "$work" && -z "$(ls -A "$work")" ]] || { echo 'Output parent must exist and be empty' >&2; exit 2; }
cd "$root"; sha256sum -c SHA256SUMS; (cd "$base"; sha256sum -c "$root/MODEL12_INPUT_SHA256SUMS")
"$rustc" --edition=2024 -O amend.rs -o "$work/amend"
"$work/amend" "$base" "$causal" "$work/generated"
"$lean" "$work/generated/AmendmentObligations.lean" > "$work/generated/AmendmentObligations.check.log" 2>&1
"$lean" LocalModeResponse.lean > "$work/LocalModeResponse.check.log" 2>&1
cmp LocalModeResponse.check.log "$work/LocalModeResponse.check.log"
for path in graphs/*; do cmp "$path" "$work/generated/${path#graphs/}"; done
(cd "$work/generated"; sha256sum -c "$root/COMPILED_SHA256SUMS")
"$work/amend" normalization "$base" "$causal" "$work/normalization-generated"
"$lean" "$work/normalization-generated/NormalizationObligations.lean" > "$work/normalization-generated/NormalizationObligations.check.log" 2>&1
"$lean" NormalizationSiteCommutation.lean > "$work/NormalizationSiteCommutation.check.log" 2>&1
cmp NormalizationSiteCommutation.check.log "$work/NormalizationSiteCommutation.check.log"
for path in normalization/*; do cmp "$path" "$work/normalization-generated/${path#normalization/}"; done
(cd "$work/normalization-generated"; sha256sum -c "$root/NORMALIZATION_COMPILED_SHA256SUMS")
echo 'PASS: unchanged Q3/Q12 and new Q4 normalization scopes, structural/row commutation and local symbolic algebra verified; no acquisition.'
