# Revision 004b candidate: separate late score adaptation from the rest of the circuit

**Proposal only. No acquisition, implementation, proof query, private
checkpoint inspection or fresh measurement has occurred.** Revision004's
atomic model stays intact. This is a focused question instantiated from
its execution and measurement stages, not a new experiment grid.

## Why this acquisition

003 found useful off-route function in every primed endpoint despite
strong directional preference. Its forward and reverse residual
coefficients changed over training, while the mean oriented probability
summary stayed specialized. An attention probability summary is not the
content score, the relative-bias score, or transmitted value. The
discrepancy gives no license to pick one tensor as the mechanism.

Rather than retraining or changing the teacher, ask whether the *late
changes to the first layer's learned bias and Q/K score tensors* are
needed to execute the late emerging off-direction function. 002's pure-C
first-layer swap effect is a rational reason to start at layer 1, but
not evidence that the mixed-task circuit must have the same location.
This restricted query has a cheap answer using already captured states.
A negative answer leaves layer 2, the early score circuit and the
coadapted non-score routes open. It is not a global null result.

## Unit, scope, and budget proposal

Use all eight primed 003 assignments (four existing seed blocks, plus
and minus within each block); no selection on observed efficacy. For each,
the opaque exact checkpoint32 and checkpoint128 artifacts (1024 and 4096
fresh examples) must resolve to the same registered assignment, teacher,
model and data cursor, verified by owner custody. No optimizer step,
no new training, no seed replacement, no private old panel reuse. The
evaluator uses one new fixed independent developmental panel of 512
whole input orbits per old block, disjoint from training and prior
development/heldout orbit claims through owner validation; shared
between both signs and every regime in that block. It is not a
confirmatory heldout task. If exact disjointness/lineage or gate cannot
be established, stop unresolved; no redraw. Independent training units
remain n=4, not n=8, and new panel sampling does not create four new
training replicates. This is prospective evaluation of existing states,
conditional on the acquired state portfolio, and also a reanalysis of
existing training evidence. Do not count it twice in a model likelihood.

One owner-authorized measurement assignment per captured training
assignment, with one typed evaluation packet containing all eight
regimes below and exact source checkpoint identities. At most 8
evaluators × 8 forward prediction regimes × 512 examples = 32768
sequence forwards (262144 token rows) plus auxiliary early Q/K
projections and declared independent replay/trace checks.
At n=8,d=32,L=2,m=64, the current leading forward MAC formula gives
140032 per sequence and thus 4,588,568,576 leading forward MACs for
the eight prediction regimes; actual auxiliary projections, validation,
scalar operations and owner replay charged separately. Proposed hard
cap: 8 local evaluator processes, ≤60s each and ≤480s aggregate,
no workers or retraining, no extra regime, no retry/replacement.
Finite bounded rows and trace size; record actual resource counters,
failure/partial/ambiguous effect and scope. No external compute.

The owner may only use raw checkpoint bytes inside the approved
isolated evaluator. Researcher sees scoped numerical readouts and
receipt IDs, not owner states, panel seeds, raw inputs/labels or
private paths. Exact prospective intervention spec, executable/source
identity, panel commitment and forecast archive committed before
outcomes. Need an honest reviewed measurement packet binding both
checkpoints to earlier admitted receipts, not an ordinary new worker
receipt falsely claiming training happened. If existing domain transport
cannot represent this without inventing training, add a narrowly
generalized prospective derived-measurement transport in a separate
framework version or stop; do not smuggle a new measurement in an
old row or duplicate old evidence identities.

## Mechanism replacement, not scalar do(R)

All arms use the exact same teacher/input law, architecture/mask,
optimizer-trained final W128, and local layer-1 input H from W128.
In particular layer1 normalization, V/O, embedding/position, FFN,
layer2 and readout parameters are final. Only the operator on layer1
pre-softmax logits changes. At each head and token row:

S_t(H)=Q_t(Norm128(H)) K_t(Norm128(H))^T/sqrt(d_head),

B_t=slot_map(ThetaBias_t, registered relation), t in {32,128}.
The early Q/K matrices are evaluated on the *final* normalized layer
input, not the old activation tape. No old V, norm, optimizer or
residual state is substituted. Define row-center C(v)=v-mean(v),
d_B=C(B_32-B_128), d_S=C(S_32(H)-S_128(H)).
With base logits L=S_128(H)+B_128, compare row-softmax(L+delta)
under the following deterministic operators:

| Regime | delta at layer 1 | Meaning |
|---|---|---|
| identity | 0 | final W128, unchanged inference |
| B-back | d_B | exact relative-bias restoration up to softmax row shift |
| S-back | d_S | exact early Q/K restoration on final local H |
| BS-back | d_B+d_S | both score terms restored, their actual sum |
| B-control | Pi d_B | magnitude-matched lag-scrambled bias displacement |
| S-control | Pi d_S | same for content displacement |
| BS-control | Pi(d_B+d_S) | preserve the joint displacement including cancellation |
| early identity | ordinary W32 inference | temporal reference, not an intervention arm |

Pi acts on each query's **signed-relative lag coordinate**:
swap +1↔+2 and -1↔-2; fix lag0 and all other lag slots. This is
well-defined for registered n8, identical for both cue directions,
fixed before readout, not chosen for maximal loss. It preserves row
mean, multiset, L1 and L2 centered logit displacement exactly in real
arithmetic and leaves self displacement fixed. The same Pi on joint
delta preserves joint L2 including interaction of d_B,d_S. It need
not preserve directional contrast or probabilities: that contrast is
the experimental control, not a claim of equal semantic effect. If a
delta happens to be Pi invariant, this control cannot discriminate.
Use independent f64 row-softmax and matrix oracle to check restoration
and permutation, zero-displacement no-op and centered-shift invariance;
ordinary W128 identity must agree with the unchanged evaluator.
No arbitrary data-dependent normalization or scale selection.

This is single-layer support on purpose: all genuine and control
operators see exactly the same H and local final V. At layer 2 the
input H' **must be recomputed** after changed layer1 attention,
projection, residual and FFN. Layer2 local V and Q/K activations can
change despite unchanged layer2 parameters. Centered score readouts at
layer2 under identity can be useful descriptive new measurements;
they are not controlled layer2 interventions. Equal-strength controls
in layer1 would not automatically hold at layer2 if both were perturbed.

Record the actual per-row centered deltas and their checked summaries,
S/B true±1 versus other nonself lag scores (same declared centering
within each head/layer), P_before/P_after, mean row total variation
(half L1), per-query V contraction squared difference, orientation
probabilities and component readouts. Logit L2 equality is exact
manipulation, not an assertion of equal probability or value change.
Report actual probability and contraction differences; if amplitude
differs materially, a directional-specific causal interpretation
is unresolved, not evidence against a generic perturbation law.

## Readouts, estimands, and discrimination

Owner-independent evaluator computes raw M,N and Gram G for every
regime, all on the same panel and original mixed teacher. Verify common
G and gate eigenvalues [.5,1.5]; retain raw values if unresolved, no
imputation. Coefficients c=G^-1(M,N) are finite-panel projections,
not individual attention paths or proof of a floor. Same h+ and
h_perp basis as 003, rho=-1/6 and s=sqrt(1-rho²).
For plus, a=c_forward, o=c_perp. For minus,
a=rho*c_forward+s*c_perp, o=s*c_forward-rho*c_perp.
These are signed population-basis directional coordinates of the
finite-panel coefficient vector, not mutually independent evidence.
The reference assignment cue only defines which coordinates are called
along/off; teacher never enters inference.

Temporal discrepancy readout G_o=o(identity128)-o(identity32)
is descriptive and correlated with prior trajectory; it is not a
treatment effect. For each E∈{B,S,BS}, define controlled total frozen
effect D_E=o(identity128)-o(E-back), A_E=a(identity128)-a(E-back),
L_E=Y(E-back)-Y(identity128). Define corresponding C_E under the
permuted control and specificity S_E=D_E-C_E (same units; analogous
along and loss contrasts). These are within-state paired intervention
differences with all ordinary downstream recomputation. Interaction
J=D_BS-D_B-D_S is an additive-coordinate interaction at fixed context,
not a decomposition of learning or independent paths. Report all four
paired training block values separately for each direction, plus the
blockwise average over directions and difference (plus-minus).
Do not pool eight as independent, or choose the more favorable sign.

Actual query is P(OffRouteCoeff,AlongCoeff,Y | do(ScoreOperator=e))
under fixed captured-state portfolio and independent developmental law,
not do(B_t) in the training SCM. Add ScoreOperator into revision004's
layer1 execution and measurement projection; its only assigned
mechanism replacement is logit delta. Historical checkpoints and local
H are upstream; panel determines H and Gram. Since every operator
is evaluated on every state/panel (not observational selection),
conditional finite-portfolio effects are directly computed. A later
graph-only ID receipt may confirm the declared symbolic projection,
but neither it nor this proposal identifies a population training
effect, a continuous SCM from four points, natural mediation, or
an effect of intervening on measured R. The separate Stage E
training-update-freeze query stays unresolved.

### Proposed thresholds, frozen before readout

For each state restrict scientific interpretation to valid common Gram,
identity reproducibility and safe complete capture. Predeclare
qualitative gates independent of treatment outcome: G_o≥.05 confirms
the off-route trajectory generalizes to this new panel, and |a128|≥.25
checks along competence. A centered restoration displacement RMS
≥.01 logits and mean probability TV≥.01 are minimum meaningful
manipulations (per intervention, pooled fixed head/token panels;
retain head-level values). For directional specificity compare true vs
control only if actual average TV is within a factor two (and both
≥.01), and record contraction ratio as a separate generic-effect
diagnostic; do not rescale or discard observed raw effects. If either
operator's contraction mean square is <1e-8, report unavailable
ratio; otherwise require ratio within factor two for the stronger
specificity label. These permissive magnitude gates are not equality
or proof against all generic fragility, and failed gates mean no such
claim. Do not condition a treatment estimate on a post-treatment
check; these label interpretation, all measured differences retained.
A practical effect is ≥.05 in signed off-route coordinate, negligible
is |D|≤.025, and component specificity also needs |A_E|≤.05.
Intermediate values explicitly unresolved. No p-value or power claim.

Prospective response-law regions (conditional on valid gates, not
estimated distribution):

| Rival | distinguishing pattern |
|---|---|
| late bias-specific | D_B≥.05, S_B≥.05, |A_B|≤.05, |D_S|≤.025; BS loss of off-route at least .05, not necessarily additive |
| late Q/K-specific | D_S≥.05, S_S≥.05, |A_S|≤.05, |D_B|≤.025; BS≥.05 |
| late coadapted score pathway | D_BS≥.05 and S_BS≥.05; at least one individual effect ≥.05, or both ≤.025 with joint loss (synergy); report A and J, specificity requires |A_BS|≤.05 |
| late score changes unnecessary in tested layer | |D_B|,|D_S|,|D_BS|≤.025 despite substantial manipulation; off-route survives under earlier layer1 score tensors |
| broad fragility or incompatibility | material along loss as well, or restoration and equal-strength control similarly harmful (|S_E|≤.025); cannot attribute specifically to secondary route |
| open / mixed | not covered or failed gates; unresolved |

These labels overlap: e.g. a bias-dependent result also satisfies a
general joint-path law. They are explicit bounded forecasts, not
exclusive exhaustive models with arbitrary posterior masses. Record
coordinate-wise consistency/discrepancy within complete blocks; no
multiplying correlated signs/metrics as likelihoods. Call a pattern
repeated if it holds in ≥3 of the 4 blocks *for each cue sign* with
all corresponding gates valid; otherwise report direction-dependent
or inconsistent outcomes separately. No significance or generalization
claim from this rule. This is prospective region setting informed by
003 magnitude, not an independent fitted prior; no numerical posterior.

## How outcomes would change the next question

A selective B-back effect supports dependence on the late B tensor at
inference and would make the prospective update-freeze question
particularly informative. It does not show B updates caused learning:
early training may already have taught V/O and FFN or changed Q/K
through joint gradients. A selective S-back effect implicates the
content score computation (Q/K product, not Q versus K individual
importance) and may motivate future Q/K update-control or more
specific content-score probes. Joint effects point toward coadaptation.
If all restorations ineffective with nontrivial perturbations, the
late score changes are not demonstrably necessary in this layer under
this intervention; earlier routing, layer2, value/output, position,
residual and FFN still live. The actual data/optimization hypotheses
remain free: this frozen diagnostic keeps input law, target, samples,
batch, steps, LR, optimizer and model context fixed; it cannot estimate
their effects or close them. Large nonspecific damage to both modes
is a meaningful failure to discriminate, not evidence bias is the
sole mechanism. No automatic expansion, no tuning threshold and no
next run. Review actual receipt and update model before any acquisition.

A different *training* question would freeze further updates in the
learned relative bias at checkpoint32 while holding initial state,
ordered data, objective and optimizer semantics fixed prospectively.
It changes future gradients of other modules even with their updates
enabled, unlike the present inference operator. A different original
cue question would remove a known separate exogenous offset in a
prospectively defined parameterization; it is not B-back. These
distinctions are core to the time-indexed atomic model.

**Decision:** propose this one bounded frozen-state diagnostic for
review before any implementation or owner acquisition. This document
and exact graph are prospective, not frozen granted protocol or
evidence. Historical 000–003 forecasts and revision004 remain unchanged.
