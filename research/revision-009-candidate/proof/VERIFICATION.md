# Verification disposition

Observed public inquiry source: 221a5e58d995bb3d9f7c91aad22144b8d42660d3,
tree dfb16303ba6df187b1f3dc3af90d451773c3a8a8. Only the isolated proof
directory was added; no commit or push, and no new acquisition.

- **Direct replay PASS (exit 0):** `verify_pinned.sh` checked six exact
  source hashes, regenerated the public pure query registry and all
  five refined graph contracts, byte-compared every transcript and
  graph witness, checked all Lean modules, and fail-closed audited
  121 transitive theorem/definition dependencies. No sorryAx,
  Lean.ofReduceBool or custom axiom was accepted. Standard foundations
  used: propext, Classical.choice, Quot.sound.
- **Fresh Bazel proof build PASS (exit 0):** Bazel 9.3.2,
  rules_lean 0.7.0 and Lean 4.32.2, offline pinned dependency cache.
  `bazel build //:certificate --nouse_action_cache` performed the
  fresh sandboxed Lean proof elaboration and all 121 axiom checks,
  completed successfully in 43.827 s (35.18 s critical path).
- **Bazel test runner NOT passed:** the earlier `bazel test` successfully
  finished the kernel proof action and printed all 121 checks, but the
  generic Bazel test-wrapper then failed to exec its sandbox's
  test-setup.sh (No such file or directory), followed by XML generation
  failure. Standalone runner retry also failed at the generic runner.
  The source target is runnable under a working Bazel environment; no
  claim of a successful test-wrapper invocation is made. Proof
  elaboration itself is executed by the successful build, not only
  by the final trivial wrapper.

Pinned tool versions and executable SHA-256:
- Lean 4.32.2, commit f3b06c705e6c85f5314019d5d3baab0fec5b580c:
  e8baaa71855a616dc351028f3ad2200051b0671f423a1696a100e809302d5550
- rustc 1.95.0 (59807616e): bff349e72704ff70bc08a234a3847338e797065bbedde5e556808bc87b7bf7c6
- Bazel 9.3.2: 2e14c55c298752d71e8a0bbd762665ffce5966c9ad00ec5d1a8b82a58e7bfa06

The offline build reused the existing exact cached Lean distribution,
without a network fetch. The machine-local registry lock and Bazel
output/runfiles paths are intentionally excluded from this portable
source package. The standalone MODULE.bazel declares the exact
rules_lean archive digest and dependency versions. The mathematical
proof can be independently rerun without Bazel using the pinned
Lean executable and the public registry exporter.

## Research-only packaging

The subsequently vendored exact registry preserves source bytes and its
original relative graph includes. The proof and Bazel target are unchanged.
The direct replay is rerun on the standalone archive without an upstream
runtime or Git checkout; the vendored graph copies must match the original
public graphs in this replay. The prior successful Bazel proof build
applies to the byte-identical Lean modules and target; no claim is made of
an additional Bazel wrapper or fresh build in this packaging-only step.
