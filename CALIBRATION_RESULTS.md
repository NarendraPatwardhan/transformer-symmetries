# Observed public CPU calibration, 29 December 2026

> **Public research mirror.** This historical snapshot includes transparent redactions of non-public framework identities and owner-only provenance. The private causal research framework and raw owner evidence are not part of this release. Historical owner acquisition and integration are intentionally disabled or unavailable. The observed scientific measurements, hypotheses and public numerical fixtures are preserved. Historical execution/validation claims describe the original scope, not an independent replay of the public mirror.

**Outcome:** the bounded calibration completed successfully. The
charter candidate (width 32, four heads, two blocks, FFN 64,
4096 fresh base examples in 128 updates) is feasible on the
measured native CPU profile. This is a systems feasibility
result, not a finding about causal effects of symmetry or
sample efficiency. It changes no primary estimand and is not
eligible as independent scientific confirmation.

## Exact provenance and prospective chronology

The operational envelope was reviewed before execution in
[CALIBRATION.md](CALIBRATION.md). The actual runtime source is
independent child commit [owner provenance withheld],
tree [owner provenance withheld]. The reviewed
shared framework is local commit
[owner provenance withheld], exact source tree
[owner provenance withheld]. All 16 framework
scientific checks passed on that exact source, including the
new four quantitative domain tests; all four standalone child
gates passed (27 native tests and formatting).

The actual locked Bazel CPU optimization profile built separate
trainer and evaluator executables (Rust 1.95.0, rules_rust 0.70.0,
Bazel 9.3.2). The native scalar f32 computations ran on the
available x86_64 cloud Intel Xeon Platinum 8573C machine,
which reported nine logical CPU slots; the worker did not
parallelize training across them. CPU quota, process CPU time
and peak memory were not measured by the child receipt. No
GPU, rental, external data, or sealed evaluator was used.

Plain SHA-256 of the exact native executable bytes:

| pinned artifact | SHA-256 |
|---|---|
| training worker | [owner provenance withheld] |
| public development evaluator | [owner provenance withheld] |
| correctness orchestrator | [owner provenance withheld] |
| calibration orchestrator | [owner provenance withheld] |
| shared framework causal CLI | [owner provenance withheld] |

A separate tiny native correctness fixture first created a
prospective record in the actual shared framework, independently
reopened that journal, ran the pinned worker/evaluator and
archived the typed continuous terminal result. Reopening the
actual ledger confirmed complete capture. Its two records:

- Plan: [owner provenance withheld]
- Outcome: [owner provenance withheld]
- Child actual receipt: [owner provenance withheld]

Only after this check did the calibration orchestrator publish
**all four** exact plans in a separate common shared ledger.
The actual journal was reopened, verifying precisely those
four planned assignments without any outcome. The bounded
owner-reviewed calibration epoch was durably frozen with ID

[owner provenance withheld]

before the first live grant. Four nonrefundable reservation
records correspond to four attempted assignments, one per spec.
All four produced actual native worker and evaluator captures;
no retries, failures, canceled runs or additional calibrations.

The final shared calibration journal has exactly eight immutable
entries: prospective plans at positions 0–3, terminal outcomes
at positions 4–7, and all four statuses reopened as Completed.
Its final canonical journal entry plain SHA-256 is
[owner provenance withheld].
The separate correctness journal tip is
[owner provenance withheld].

## Observed resources

All runs completed 128 updates, each of 32 unique fresh base
orbits within that run, giving 4096 processed examples and
32768 processed tokens per run. Both widths in each seed block
use the same assigned data stream and public development panel;
these are paired conditions, not four independent data
populations. Across all four runs there are 512 completed
updates and 16384 processed examples (131072 tokens); these
totals deliberately do not claim independent-orbit replication
across the paired arms.

| width | block | actual worker wall (s) | evaluator wall (s) | forward MACs | backward MACs |
|---|---|---:|---:|---:|---:|
| 16 | A | 0.605903627 | 0.023287489 | 152567808 | 305135616 |
| 32 | A | 1.867623383 | 0.046439501 | 573571072 | 1147142144 |
| 16 | B | 0.587189324 | 0.023446373 | 152567808 | 305135616 |
| 32 | B | 1.889414312 | 0.042368110 | 573571072 | 1147142144 |

The four-worker sum is 4.950130646 s and the four-evaluator sum
is 0.135541473 s. Full measured four-run orchestration wall
time was **9.78 s**, including parent plan/import/reopen
operations, host validation and source/output handling. The
worker elapsed is monotonic process-stage time and includes
launch/reap; it is not an isolated kernel throughput benchmark.
The count of matrix/attention MACs follows the actual validated
checkpoint's arithmetic contract and excludes the explicitly
listed nonlinear/scalar/host operations. Actual output and
diagnostic bytes are captured in the raw receipts. CPU time,
memory and other uninstrumented resources remain unknown at
the per-stage boundary; the orchestration shell reported
aggregate user 9.04 s and system 0.57 s.

The width-32 worker times average approximately 1.879 s for
4096 fresh examples (about 2180 examples/s, 17400 tokens/s
in this tiny regression-training workload). These timings do
not represent language-model generation TPS or portable
cross-hardware performance. No scheduling guarantee follows
from two local runs. Forty-eight width-32 run-equivalents at
the observed training-worker duration would imply about
90 s of worker-only time; the actual comparative study also
needs evaluation, artifact recording/reanalysis, theory
work and more configurations. The 108-run envelope is
therefore computationally plausible, rather than a promise
of actual total wall time.

## Observed development loss, not a scientific comparison

The independently implemented public scorer evaluated the
fixed checkpoint schedule of the calibration on 64
development orbits per seed block. Below are the actual
empirical token-MSE readouts; all exact f64 metrics, full
mode readouts/Gram, checkpoints and traces are preserved in
the raw archive.

| width | block | 0 steps | 8 steps | 32 steps | 128 steps |
|---|---|---:|---:|---:|---:|
| 16 | A | 3.672124 | 1.086590 | 0.937392 | 0.821940 |
| 32 | A | 7.057226 | 1.172857 | 0.998423 | 0.864317 |
| 16 | B | 2.664818 | 1.121155 | 0.966111 | 0.860003 |
| 32 | B | 2.418694 | 1.151003 | 0.959210 | 0.848276 |

All four runs had finite completed updates and losses. At this
short horizon, a substantial residual remains. The four
observations are **not** a randomized causal symmetry
contrast, calibrated likelihood over model hypotheses or
evidence that one size is statistically preferable. Do not
fit the eventual held-out prediction models to them as new
independent evidence. If later used to define a tuning/scale
prior or horizon, document their identity and retrospective
role.

The predeclared feasibility decision rule selects keeping the
width-32, 4096-fresh-example profile for consideration in the
scientific registration. That registration remains separate:
it must freeze actual comparisons, conditions, response models,
held-out protection, discovery budget and independent
confirmation before relevant data are acquired.

## Actual retained source identities

The following full artifact IDs identify the four immutable
plan/outcome records. Row order is actual acquisition order.

| run | plan artifact | terminal outcome artifact |
|---|---|---|
| A, width 16 | [owner provenance withheld] | [owner provenance withheld] |
| A, width 32 | [owner provenance withheld] | [owner provenance withheld] |
| B, width 16 | [owner provenance withheld] | [owner provenance withheld] |
| B, width 32 | [owner provenance withheld] | [owner provenance withheld] |

The complete owner-only evidence archive, exact private locator and integrity metadata are retained privately. The public mirror contains only the scoped scientific readouts and disclosed source/graph material.

[owner provenance withheld]

It contains both complete actual parent journals/CAS, raw plan
and outcome packets, actual native ledgers, checkpoints, all
raw stage files/diagnostics and public calibration execution
logs. It is intentionally not committed as a large binary
into the small independent source Git history. It can be
inspected and reopened with the pinned framework CLI, and
its captured source and receipt dependencies are exact.

## Later clarification of review scope

The phrase "owner-reviewed" in the calibration epoch denotes
the trusted root host's operational review of the exact four-run
bounded public-development configuration under Narendra's broad
CPU-only approval. Narendra did not separately approve those
exact calibration numerical settings. This clarification does
not change any plan, assignment, captured measurement, resource
record, or scientific eligibility. The independently synchronized
framework main commit [owner provenance withheld]
has the identical source tree [owner provenance withheld]
used by the actual calibration.
