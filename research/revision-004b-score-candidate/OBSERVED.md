# Revision 004b: frozen layer-one late score dependence, observed

**All eight prospectively approved evaluator-only assignments completed.
No worker, retraining, retry, replacement, extra trial, or held-out
confirmation.** The independent unit is still the four original 003
training seed blocks, with two cue signs per block and a fresh shared
evaluation panel. The eight frozen operators per model are correlated
counterfactual computational evaluations, not new independent models.
The parent report explicitly declares zero new independent experimental
units. The prior 003 evidence and forecasts remain immutable.

The user approved this exact bounded diagnostic, following the atomic
model revision and 003 off-route discrepancy. The verified source,
offline plans, fresh panel commitments, admitted all-plan forecast
prefix, and each completed paired-block receipt set were privately
backed up in order. Parent evaluator-only protocol and exact source
lineage were independently verified; child six pinned gates passed
(60 Rust tests and formatter) before execution. The parent journal
advanced from 68 prior entries to 79 zero-outcome admitted entries and
87 after eight actual terminal captures, prior prefix unchanged.
Private provenance identifiers, source checkpoint bytes, training cursor,
panel data/seeds and native archive access are retained separately in
owner custody; this report is scoped scientific evidence, not an
artifact access grant. All results below derive from actual owner
evaluator measurements and selected parent report, not rerun or
simulated source measurements.

## What was intervened on

004b instantiates the 004 staged graph without rewriting historical
nodes. The new inquiry variable is the assigned **ScoreOperator** E
in the frozen execution graph, not scalar R or a training update.
The old and new parameter states are captured upstream. Specifically:

- EarlyBias and EarlyQK are the checkpoint32 relative-bias and Q/K
  matrices. LateBias and LateQK are their checkpoint128 counterparts.
  The final embedding/position, normalization, V/O, FFN, layer2 and
  readout parameters remain fixed; layer1 input and local V are
  bitwise common across seven final-state regimes.
- EarlyContentScore computes early Q/K on **final** normalized
  layer1 input. BiasDelta and ContentDelta are row-centered
  differences to late scores. ScoreOperator selects zero, bias
  restoration, content restoration, their sum, or the predeclared
  query-relative lag permutation control of each displacement.
  BaseLogits + AppliedDelta enters actual layer1 softmax, then value
  contraction, output projection, residual and FFN. Layer2 activations
  recompute; no claim its local V or content scores are fixed.
- The ordinary early checkpoint identity is a descriptive reference,
  not an intervention on the final state. The independent panel
  scorer measures raw M,N, empirical Gram and its supported
  coefficient projection, along/off-route signed coordinates and
  token-MSE. No hidden old panel was reused.

The actual graph-only query
P(OffRouteCoeff | do(ScoreOperator)) was archived as an unchecked
finite-symbolic estimand. It has no Lean certificate or numerical
continuous causal proof. Numerical controlled differences are computed
directly within the same captured context and fresh panel, with actual
downstream recomputation. They identify finite-portfolio *execution*
effects under this operator, not the natural mediation or training
necessity of updated bias, Q/K, probability selectivity or a single
head. No architectural, task, input-law or optimization effect was
varied here; their distinct atomic nodes stay available for future
science.

## Actual scoped results

Four fresh private Development panels of 512 whole orbits per block
passed exact mutual uniqueness and structural partition exclusion
(Train, previous protected Discovery, Sealed). All 128 audited public
calibration orbits were excluded. No redraw. All eight common Gram
gates pass (eigenvalue range .921565–1.032546). Exact ordinary identity,
zero displacement, independent f64 local score/probability/contraction
oracle, layer1 common hidden/value and matched permutation witnesses
passed inside each captured evaluator. All eight reproduce positive
descriptive late off-route growth on the new panel (.11629–.21023),
above .05, and along competence (.43973–.61759), above .25.
The earlier specialized direction remains learned at this budget.

D is final identity minus restoration for off-route coordinate; S
subtracts the same direction's permuted control effect; A is along
coordinate drop; L is MSE increase. Thus positive D means off-route
prediction is reduced by the intervention, not improved; positive S
means a stronger reduction than the equal-logit-norm control.
Values below are rounded display of actual f64 readouts.

| Block | Cue | Growth G_o | Along baseline | D_B | D_S | D_BS | S_B | S_S | S_BS | A_B | A_S | A_BS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | plus | 0.13681 | 0.55317 | 0.01971 | 0.01829 | 0.03891 | 0.03135 | 0.01580 | 0.04830 | 0.01331 | 0.05194 | 0.06911 |
| 0 | minus | 0.15205 | 0.60865 | 0.02151 | 0.02293 | 0.04386 | 0.03314 | 0.01092 | 0.04335 | 0.01246 | 0.00832 | 0.02191 |
| 1 | plus | 0.11629 | 0.47781 | 0.02255 | 0.05144 | 0.06830 | 0.03645 | -0.00582 | 0.02417 | 0.02055 | 0.17900 | 0.19521 |
| 1 | minus | 0.13191 | 0.57960 | 0.02263 | 0.06059 | 0.08052 | 0.03694 | -0.00124 | 0.03209 | 0.01892 | 0.12422 | 0.14274 |
| 2 | plus | 0.21023 | 0.43973 | 0.01439 | 0.08431 | 0.10232 | 0.02297 | 0.03612 | 0.06216 | 0.01129 | 0.05693 | 0.06994 |
| 2 | minus | 0.19394 | 0.53436 | 0.01722 | 0.04394 | 0.06652 | 0.02683 | 0.01142 | 0.04466 | 0.01455 | 0.05410 | 0.07367 |
| 3 | plus | 0.16994 | 0.51236 | 0.01911 | 0.03274 | 0.05214 | 0.02824 | 0.01398 | 0.04279 | 0.01618 | 0.04878 | 0.06579 |
| 3 | minus | 0.14883 | 0.61759 | 0.01786 | 0.01572 | 0.03351 | 0.02897 | 0.00428 | 0.03243 | 0.01251 | 0.01941 | 0.03173 |

### Loss under all eight regimes

| Block | Cue | identity | b_back | s_back | bs_back | b_control | s_control | bs_control | early_identity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | plus | 0.53957 | 0.56311 | 0.61464 | 0.64865 | 0.52822 | 0.55630 | 0.54448 | 0.78231 |
| 0 | minus | 0.45493 | 0.47834 | 0.48891 | 0.51400 | 0.44598 | 0.46823 | 0.45904 | 0.69342 |
| 1 | plus | 0.59487 | 0.62296 | 0.76244 | 0.79463 | 0.58210 | 0.76209 | 0.74373 | 0.90791 |
| 1 | minus | 0.47010 | 0.49670 | 0.65256 | 0.68660 | 0.45843 | 0.65086 | 0.63837 | 0.84877 |
| 2 | plus | 0.52451 | 0.53837 | 0.76280 | 0.79298 | 0.51741 | 0.63564 | 0.62993 | 0.87559 |
| 2 | minus | 0.40988 | 0.42740 | 0.52528 | 0.55332 | 0.40438 | 0.48388 | 0.47881 | 0.79646 |
| 3 | plus | 0.53894 | 0.56568 | 0.63261 | 0.66442 | 0.53086 | 0.57965 | 0.56956 | 0.85374 |
| 3 | minus | 0.45693 | 0.47765 | 0.48830 | 0.50899 | 0.44604 | 0.48197 | 0.47179 | 0.78418 |

In every state, B-back increases MSE only .01386–.02810, while
B-control improves MSE (negative control loss). Q/K-back increases
MSE .03138–.23829; joint restoration increases .05206–.26848.
MSE is an actual effect on frozen execution, not a component-specific
route proof.

### Paired original-unit summaries

These are descriptive arithmetic summaries, not pooling the eight
states as independent draws. Each sign mean contains four original
blocks; the block average gives each sign equal weight. No power
claim or new confidence interval is inferred from four existing
training units.

| Cue | G_o | D_B | D_S | D_BS | S_B | S_S | S_BS | A_B | A_S | A_BS | L_B | L_S | L_BS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| plus | 0.15831 | 0.01894 | 0.04670 | 0.06542 | 0.02976 | 0.01502 | 0.04436 | 0.01534 | 0.08416 | 0.10001 | 0.02306 | 0.14365 | 0.17570 |
| minus | 0.15668 | 0.01981 | 0.03580 | 0.05610 | 0.03147 | 0.00634 | 0.03813 | 0.01461 | 0.05151 | 0.06751 | 0.02207 | 0.09080 | 0.11777 |

| Original block | mean D_B | mean D_S | mean D_BS | plus-minus D_B | plus-minus D_S | plus-minus D_BS |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.02061 | 0.02061 | 0.04138 | -0.00180 | -0.00463 | -0.00494 |
| 1 | 0.02259 | 0.05602 | 0.07441 | -0.00008 | -0.00915 | -0.01222 |
| 2 | 0.01580 | 0.06413 | 0.08442 | -0.00283 | 0.04037 | 0.03580 |
| 3 | 0.01849 | 0.02423 | 0.04283 | 0.00125 | 0.01702 | 0.01862 |

Across the four block averages, mean D_B=.019374, D_S=.041247,
D_BS=.060760. The measured mean off-coordinate effect grows when
both late score pathways are restored, but it does not license
an additive causal decomposition. J = D_BS − D_B − D_S is small
(−.005696 to +.005361) in this registered coordinate, not evidence
of large synergy or of independent mechanisms.

## Exact manipulation checks and prospective rival discrepancies

All 24 restoration operators are meaningful by the preregistered
logit RMS and TV thresholds; all 24 corresponding true/control
probability-TV checks are within the proposed factor two.
The stronger contraction-comparability gate passes 19/24. It fails
for S and BS in both signs of block0, and B in block2 plus.
These failures restrict directional-specific interpretations; raw
effects are retained, not conditioned away. The exact matched
row-centered logit displacement norm witness passed for all controls,
but this is not equivalence in P or transmitted value effect.

| Block | Cue | B | S | BS | joint interaction J | Late residual growth |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | plus | pass | unresolved | unresolved | 0.00091 | 0.09789 |
| 0 | minus | pass | unresolved | unresolved | -0.00058 | 0.10819 |
| 1 | plus | pass | pass | pass | -0.00570 | 0.04799 |
| 1 | minus | pass | pass | pass | -0.00271 | 0.05139 |
| 2 | plus | unresolved | pass | pass | 0.00362 | 0.10790 |
| 2 | minus | pass | pass | pass | 0.00536 | 0.12742 |
| 3 | plus | pass | pass | pass | 0.00028 | 0.11780 |
| 3 | minus | pass | pass | pass | -0.00007 | 0.11532 |

The six rivals' parent forecasts contain 128 qualitative marginal
coordinate comparisons and 1168 explicit unsupported coordinates.
The generic parent comparer reports these before the domain-specific
interpretation gates, as declared prospectively:

| Rival | Marginal consistent | Marginal discrepant | Unsupported |
|---|---:|---:|---:|
| bias-specific | 16 | 24 | 176 |
| qk-specific | 19 | 21 | 176 |
| coadapted | 8 | 16 | 192 |
| late-layer1-unnecessary | 11 | 13 | 192 |
| broad-fragility | 0 | 0 | 216 |
| open | 0 | 0 | 216 |

Broad-fragility is a compound condition, not a marginal region that
the generic comparer can score. Marginal counts are neither
independent evidence nor final conditional outcomes, and no
Bayesian weight or likelihood is assigned. Apply the predeclared
conditional practical regions:

- **Late bias-specific:** none of the eight has D_B ≥ .05.
  All eight D_B lie inside the negligible band |D|≤.025
  (range .01439–.02263). No S_B reaches .05. A_B is <.05 in
  every state. Seven of the eight stronger B comparability gates
  pass. B-control actually improves off-coordinate in every state
  (negative D_control), so the small structured bias effect is
  real in this controlled computation, not a null bias result.
  Its size and limits fail the predicted specific late-bias
  explanation for the bulk of secondary learning.
- **Late Q/K-specific:** three D_S reach .05 (block1 both signs
  and block2 plus); five A_S exceed .05. No S_S reaches .05;
  equal-strength control effects can be close to or larger than
  true restoration (block1 both signs). The six valid stronger
  comparison gates provide no secondary-specific Q/K witness.
  Thus Q/K state matters to execution, but its effect is broadly
  on the learned prediction, not proved to carry only the
  newly learned secondary component.
- **Late coadapted score pathway:** five D_BS reach .05, all eight
  D_BS exceed .025. Six A_BS exceed .05. Only block2 plus
  reaches S_BS≥.05 (.06216), but its along loss .06994 fails the
  prospective specificity criterion. No validated joint selective
  region occurs. The larger total joint effect is genuine, while
  the asserted specifically secondary mechanism remains unresolved.
- **Late score changes unnecessary in tested layer:** the strict
  proposed negligible band for all three restorations misses the
  joint D_BS in every state. This is not a categorical absence
  of late layer1 score function. However, the whole observed
  growth is not removed by joint restoration either (below).
- **Broad fragility/incompatibility:** with the stronger
  manipulation gates valid, broad S effects occur in block1 and
  block2 both signs; broad BS effects occur in those four states
  and block3 plus. These observations support broad impact in
  particular states, but do not reach the predeclared repeated
  rule of at least three blocks for *each* cue sign. Gates failed
  in block0 for these operators, so no stronger directional
  claim there. Broad effects are a substantive limitation of
  selective-mechanism interpretation, not a new factual graph edge.
- **Open:** unknown routes and untested factors remain available;
  no one simple prospective rival completely characterizes both
  signs. No posthoc threshold tuning or automatic next run.

### New discrepancy: substantial secondary growth survives early layer1 score restoration

For each state, compare o(late identity) − o(early identity) = G_o
with the joint-restored final execution. The remaining excess over
ordinary early identity, G_o−D_BS, stays **positive in all eight**
(.04799–.12742; mean .09674). The joint-restored final model retains
approximately 39.0–77.5% of this descriptive off-route growth
(mean 60.85% across equally weighted original block-sign pairs).
It loses 22.5–61.0%, mean 39.15%; neither fraction should be read
as a causal path decomposition of *learning*, since the hybrid
model uses final normalization, position, V/O, layer2, FFN and
readout parameters, earlier Q/K only on final layer1 input, and
recomputed downstream states. The alternatives include early
score routes combined with later value/other routes, second-layer
score adaptation and their interactions. These are concrete
unresolved mechanisms, not observed new causal edges.

This is why the atomic model matters: late relative-bias drift is
small in this intervention, content score changes show broad
functional dependence, and a substantial residual function
persists with both earlier layer1 score tensors. The next causal
question should be formulated against those alternatives, rather
than interpreting Q/K norm change as specific circuit evidence.
No new model or acquisition selected here. The separate historical
training-update-freeze hypothesis, data/optimizer variation, and
input-law/task transfer queries remain untested.

## Resource and integrity scope

All eight evaluator processes returned success and captured complete
scored rows; no Gram-unresolved measurement or process failure.
Measured evaluator wall time sum 10.77888s (range 1.18247–1.48257s)
under individual 60s caps (aggregate authorized ≤480s); process and
ledger/provenance work timing are distinct. Completed evaluator
profile implies 8×8×512=32,768 prediction sequence forwards and
262,144 token rows; prespecified leading dense forward count
4,588,568,576 MACs, excluding independent trace validation,
auxiliary Q/K projections, scalar operations and ledger work.
The count is a deterministic workload accounting implication,
not a hardware performance counter or speed measurement.
No new optimizer steps, tokens trained, GPU, external data or
held-out task/length evaluation. All actual numerical readouts and
receipt identities are archived in the private owner evidence;
the public scientific report preserves controlled observations and
interpretation without hidden provenance or raw captured state.
