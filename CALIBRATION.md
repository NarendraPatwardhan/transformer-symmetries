# Public CPU timing calibration envelope

The research charter reserves at most four run-equivalents for an initial public development calibration. This document freezes a finite owner-reviewed operational envelope, not an outcome or scientific result. On 29 December 2026 the trusted host reviewer approved this bounded public-development calibration after shared-ledger correctness is proven. This is not user approval of scientific study settings. The actual shared scientific ledger must first contain the exact immutable plan for every permitted assignment; the owner control plane must freeze the authority epoch and tool identities.

## Question

Can the native f32 reference comfortably complete the proposed
4096-fresh-example horizon on the available CPU, and what resource
schedule is defensible for a subsequent prospective study? This is
a systems calibration, not evidence for the symmetry-dependent
sample-efficiency hypotheses.

Measure actual worker and evaluator elapsed time separately,
actual successful updates/orbits/tokens and contraction counts,
checkpoint/output/diagnostic bytes, and completion/failure. CPU,
memory, failed partial arithmetic and scalar operations not metered
by the current host are explicitly unknown. Capture actual public
development learning curves and optimizer stability as calibration
information only; do not score architectural hypotheses or use
these observations as fresh confirmation.

## Candidate envelope

| configuration | reference-small | charter candidate |
|---|---:|---:|
| sequence sites | 8 | 8 |
| content channels | 2 | 2 |
| width | 16 | 32 |
| heads | 4 | 4 |
| blocks | 2 | 2 |
| FFN inner | 32 | 64 |
| position package | aligned ring + absolute values | aligned ring + absolute values |
| teacher | lag one, power (1/4, 1/4, 1/2) | identical |
| optimizer | AdamW rate 0.003, beta1 0.9, beta2 0.99, eps 1e-8, decay 0.01 | identical |
| batch | 32 fresh independent base orbits | 32 fresh independent base orbits |
| maximum updates | 128 | 128 |
| checkpoint steps | 0, 8, 32, 128 | identical |
| public development panel | 64 independently generated orbits | identical |

One paired seed-block repeats both shapes; two independent blocks
make four permitted assignments. Suggested explicitly public
numbers (not chosen after scores):

| block | matrix initialization | train orbit stream | development panel |
|---|---:|---:|---:|
| A | 2601 | 2602 | 2603 |
| B | 2611 | 2612 | 2613 |

Shapes differ in width, parameter count and compute. They are
not a controlled symmetry treatment. Within-block matched named
tensor seeds preserve reproducible protocol, not identical shapes.
No verification seed or data is generated. The intended locked
build profile is CPU-only Bazel optimization mode, pinned
compiler/toolchain and exact executable bytes. All four assignments
must be jointly frozen before any execution, with stable distinct
assignment IDs and shared seed-block IDs. Any launch failure,
timeout or unknown effect consumes its reservation; no replacement
or retry is silently allowed.

A conservative candidate per-run upper bound is the existing
reference 120 s worker wall time, 30 s evaluator wall time,
16 MiB retained output per stage and 64 KiB diagnostics per stage.
Cumulative stage ceilings for four attempted assignments are
480 s worker, 120 s evaluator and 128 MiB of retained output
across both stages. This is a declared cap, not a measured
duration, hard OS resource confinement or prediction of speed.
An authority epoch must bind exact plan identities and the total
cap before any live credential issues. All four plans must be
archived through the shared framework before the first actual
worker runs. Archive disjoint correctness fixtures outside the
calibration epoch; do not recycle their run IDs or data.

## Decision rule before discovery registration

- If the charter candidate finishes both blocks within wall/output
  limits and finite-state checks, retain its 4096-example horizon
  as feasible **on the measured execution profile**. Budget for
  actual per-run and host evaluation overhead, not only matrix MACs.
- If the charter candidate fails while reference-small succeeds,
  propose reference-small as the pilot operating point or a
  prospectively reviewed common reduced horizon. Keep failure
  receipt and unknown work; do not extend/retry the failed cell.
- If both fail, record numerical or resource failure precisely;
  profile/repair in an independent correctness setting, then seek
  a newly reviewed calibration epoch if appropriate.
- This is not a statistical test, causal effect estimate or
  held-out result. Retrospective calibration choices must be
  explicitly referenced in the later prospective registration.
  No calibration example or observation enters subsequent
  independent confirmation or is counted twice as a prior and
  likelihood contribution.

The runtime implements a distinct one-use cumulative CalibrationEpoch, with hard prospective assignment and resource ceilings. The fixed calibration orchestrator publishes all actual parent plans, reopens and checks the exact four-plan journal, then publishes the immutable epoch manifest and checks/charges a reservation before each live host grant. The capture identities and results of that actual execution belong in a separate record; this file is the predeclared common envelope.
