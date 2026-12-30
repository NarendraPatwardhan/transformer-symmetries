# Actual proof verification

Standalone proof source, no empirical execution, graph/registry binding,
source-state acquisition or authority. The proof uses exact rational and
finite natural arithmetic; the native f32/f64 behavior is a separate
implementation obligation. All modules are self-contained in this directory.

- **PASS — clean direct replay:** `LEAN=/path/to/lean ./verify_pinned.sh`
  from a fresh standalone copy with no repository/runtime dependency,
  exit 0. All **133** explicitly listed definitions and theorems pass
  the transitive axiom audit; allowlist only `propext`,
  `Classical.choice`, `Quot.sound`. No `sorryAx`, native decision trust,
  or custom axioms are permitted.
- **PASS — fresh pinned Bazel proof build:**
  `bazel build //:certificate --spawn_strategy=local --nouse_action_cache`;
  all 133 audits printed and Lean elaboration completed, exit 0.
- **PASS — actual pinned Bazel test:**
  `bazel test //:certificate --spawn_strategy=local --test_strategy=standalone --nouse_action_cache`;
  all 133 audits printed by the proof build, test runner completed 1/1,
  exit 0, 15.547 s. The actual proof is the elaboration action before
  the generic wrapper, not merely a trivial shell test result.
- **Resolved operational attempts:** initial sandbox strategy failed to
  open `/dev/urandom` (permission denied); local test-context option
  was not a supported test context. The separate supported standalone
  test runner with local build strategy succeeded. No mathematical
  error was hidden by these operational retries.

The offline build reused content-hash-checked Bazel registry metadata
and the exact existing pinned Lean distribution. No network download or
new toolchain extraction occurred. The local cache/registry paths,
generated lock, output paths and operational logs do not belong in the
portable source package. Standard MODULE.bazel declares exact
rules_lean 0.7.0 archive digest and dependency versions.

- Lean 4.32.2, commit f3b06c705e6c85f5314019d5d3baab0fec5b580c,
  SHA256 e8baaa71855a616dc351028f3ad2200051b0671f423a1696a100e809302d5550.
- Bazel 9.3.2 SHA256
  2e14c55c298752d71e8a0bbd762665ffce5966c9ad00ec5d1a8b82a58e7bfa06.

This certificate is an independently checked mathematical source slice.
Actual assigned query graph/registry/measurement identity links must be
bound by a subsequent reviewed integration; a test of these modules is
not a test of a scientific result.
