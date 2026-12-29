# Revision candidate 003: explain learning and test transfer

**Discussion candidates only. Neither design selected nor authorized;
no new private panels, workers, training, or numerical outcomes.**
Revision002 source/evidence backups are durable; see its OBSERVED.md.
The four independent blocks showed actual frozen routing dependence:
mean D_Y=1.945, D_M=.947, O_Y=.025. More discriminating, swapping true
forward/reverse softmax addresses caused a large reverse-residual inner
product (.797–.888) while the forward inner collapsed, and algebraic
compensation exactly restored the prediction. Perturbation L1 and
contraction magnitude were not matched to off-target swaps, so generic
disruption scaled by magnitude remains possible. Crucially this reflects
an effect of actual post-softmax routing in a *trained* model; it does
not establish continued reliance on the original initialization cue,
or determine how an initially biased route is used or replaced while
training. The previous all-capable model's learned path is not a hard
architectural symmetry floor.

Two prospective next questions are distinct. One is transfer of a
directional response law to novel target components, the other is
transient versus continued offset dependence during training.

## A. Novel target mixture: a mechanism model makes predictions

Let h+ and h− be the normalized centered neighbor-minus-nonself-average
teachers in forward and reverse directions, with the same independent
standardized input channels as previous inquiry. Population overlap
rho=<h+,h−>=−1/(n−2) (for n=8, −1/6). This follows by covariance of the
indicator of the selected neighbor after removing its uniform nonself
projection. Define the orthogonal unit reverse residual
h_perp=(h−−rho h+)/sqrt(1−rho²). The exact existing diagnostic in revision002
used this residual, not the raw reverse target.

Novel teacher y=(3/5)h+ +(4/5)h_perp. The coefficients are fixed and
normalize population power to 1. This mixture has not been trained.
Its finite-panel Gram/variance must be independently measured, not
assumed exact after orbit partition. All models use the same unrestricted
Absolute value route, two blocks, width32, heads4, inner64, n8, 4096
fresh base orbits and optimizer. Candidate treatment is fixed cue
direction d=+1 or d=−1 at equal norm beta1.5, or zero cue. The target
is exactly the same in all arms. Neither nonzero cue tailored to the
joint target mixture; the cue merely directs one route. No additional
features/parameter/compute differences. Four fresh independent paired
blocks × three arms is one possible bounded acquisition (12 workers,
a distinct future approval); shared private orbit panel per block,
independent fresh seeds and complete readouts at 0/256/1024/4096
fresh examples. No held-out verification until later.

### Competing laws and ontology

Introduce K (cue presence/strength), D (cue direction), T (vector target
coefficient), B (budget), P0 (actual initial routing, R0 is the measured
two-direction summary), W (trained state), X, P,V,H,F from prior graph,
R final routing measurement, M=<F,h+>, N=<F,h_perp>, Y loss. The
directional candidate connects K,D→P0→W, retains K→W, T,B→W and
possible latent P0↔W; final actual routing and other W/X paths compose
into F, with M/N/Y as co-readouts. Generic warm-start candidate
retains K→W, D→P0 and shared P0↔W but removes the directed P0→W
path in this coarse ideal model: cue presence can help optimization but direction itself does
not systematically change learned response. More flexible multi-route
learning can share the directional graph but have a different nonlinear
law, including compensation over time. Unknowns unrestricted.
These diagrams are asserted candidates; past evidence does not
identify omitted edges. Real graph-only P(M/N/Y|do(D,K,T,B)) is
archived as exact unchecked finite-symbolic output; the generic graph
eliminates D under its structural assumptions. This is not a numerical
continuous effect or Lean certificate. The randomized regime contrast
can be computed directly over the four independent seed blocks.

A useful deliberately approximate directional single-circuit law:
let a=(.6,.8) and unit accessible template vector dplus=(1,0),
dminus=(rho,sqrt(1−rho²)). If only that template is effectively
learnt before later route redistribution, the population component
prediction is m(t)=g(t)(d·a)d, with shrinkage gain g(t) and leakage
vector not assumed zero in an actual finite net. Hence plus predicts
m=(.6g,0), minus predicts m≈(−.11480g,.67918g). At g=1 the
ideal one-dimensional approximation losses are .64 and approximately
.52554, respectively. **Not floors of the unrestricted Transformer**;
alternative routes may achieve lower loss. These are non-tautological
prospective numerical component predictions because both neural models
are free to learn both modes. Initial pure C forward learning previously
gave M~.515–.678 at 1024 examples (two blocks under a different teacher).
A broad g∈[.35,.85] at 1024 is an elicited transfer envelope only:
plus forward [.21,.51], reverse near zero; minus forward
[−.098,−.040], reverse [.238,.577], before unknown leakage/panel
variation. These are not empirical confidence/credible intervals.
Independent primary oracle must compute exact new target & Gram and
verify deterministic coefficient identities, shape, partition and
reflective direction semantics before any worker acquisition.

Prospective practical discrimination at 1024 examples can use
C_plus=M(plus)−M(minus), C_perp=N(minus)−N(plus), with candidate
thresholds >.10 on both for directional specialization; generic
warm-start expects both practically small ≤.10 absolute while both
primed arms might learn better than zero. A versatile multi-route
law predicts early directional difference may disappear and both
components become jointly competent by endpoint; declare final
component tolerance and empirical Gram handling explicitly in
any actual prospective review. A pure single-route law predicts
limited off-route component learning, which may be contradicted
even if early specialization is supported. Histories and R at both
actual directions retained. No subtracting observed M as inferred
causal mediator; measurement of actual P and F under separately
controlled regimes is necessary. A zero arm that fails to learn is
not itself evidence of symmetry limitation. New target performance
does not demonstrate domain transfer beyond this task family.
The proposed acquisition asks whether a learned mechanistic theory
predicts new component trajectories, not whether target-informed
routing gets easier examples.

## B. Explicit temporal offset intervention (alternative)

Represent known external cue offset c_t separately from the learned
trainable residual b_t, with effective theta_t=b_t+c_t in the
orthonormal relative-bias coordinate. Prior experiments initialized
the trainable bias at beta1.5; its subsequent learned value is not
the same as an identifiable fixed remaining cue. Simply deleting
the learned parameter would remove both initial and acquired signal,
and is not withdrawal of the original cue.

Define optimizer state on the effective coordinate theta with unchanged
AdamW moment arithmetic and decay. In a constant-offset arm compute
forward using theta, evolve theta by the old optimizer, then store
b=theta−c. Independent constant-c replay must match previous path
exactly or within a predeclared floating arithmetic tolerance, including
effective weight decay and named parameters. Prefer storing effective
theta exactly and computing a residual only on the explicit switch to
avoid needless subtract-add rounding; the c bookkeeping is then exact
declared protocol, not an asserted natural decomposition. At a fixed
common checkpoint (candidate step32/1024 examples from previously
observed substantial learning), randomized retain vs withdraw switches
c to zero, shifting effective theta by the *known original offset*
while preserving learned residual and optimizer moments. Resume both
at the same horizon/budget. Shared checkpoint histories count one
training seed block; charge shared computation and both continuations
explicitly. No optimizer state reset, no posthoc selection among
checkpoints. Immediate frozen post-switch prediction and routing
diagnostics and later actual training outcomes are distinct.
Need replay and independent exact parameter-shift/checkpoint tests,
plus explicit protocol/receipt support; not performed or approved.

The time graph introduces C0,W0,P0,R0,W32, randomized S (retain or
withdraw), C1, immediate P1,V1,H1,F1, post-switch gradient dynamics G,
W128,P128,V128,H128,F128,R128,M,Y. There is a time-respecting path
S→C1→P1→H1→F1 (immediate evaluation), S→C1→G→W128, and
C1→P128→H128→F128. W32 affects both
intermediate compute and learning; V recomputes when downstream hidden
state changes. Actual graph-only P(Y|do(S)) archived, unchecked finite
symbolic. The scientific total effect is randomized at common
checkpoint; do not condition on post-treatment route or performance.
Basin/transient hypothesis: immediate degradation possible, but final
withdraw-minus-retain loss returns within practical threshold at same
budget; routing may recover or alternative routes compensate. Continued
explicit-offset dependence: persisting degradation and reduced relevant
routing after withdrawal. Optimization-shock model allows transient or
persistent impairment due to abrupt bias/gradient distribution change;
an equal-norm nonoriginal slot shift may be a later specified control,
but not equated with measuring or removing a natural mediator. A
failed manipulation or initially unlearned checkpoint leaves hole.
The frozen revision002 strongly suggests actual routing dependence
at execution but is compatible with either transient or persistent
offset dependence while training. This candidate directly separates
that distinction; it is still within the original pure C task.

## C. Recommendation and statistical scope

I recommend discussing the novel mixed-task acquisition first: it
tests whether the learned directional model transports to a new
combination of target components in equally expressive models,
instead of only perturbing the already successful h+ circuit.
Temporal offset is a useful separate next question if the new
directional law generalizes or leaves continued dependence unresolved.
No decision or grant is issued by this document.

A genuinely quantitative Bayesian comparison could ultimately model
a correlated per-seed block vector z=(C_plus,C_perp,other derived
and raw metrics), or a nonredundant subset with exact derived
relationships, not independent per-arm or checkpoint likelihoods.
For directional single-circuit candidate, mean function
mu(t)=g(t)(d·a)d with shared/arm-specific gain, leakage, empirical
Gram and seed-level variation. Generic warm start and multi-route
laws have different mean constraints and explicit nuisance parameters.
A robust multivariate Student-t or hierarchical model with shared
block covariance could specify p(z_s|H,lambda), conditional on
shared context. Predeclare proper prior distributions on gain,
leakage and positive-definite covariance with independent motivation,
prior predictive checks and sensitivity; record source evidence IDs
and no double use of earlier pure-task results. The g envelope above
is not itself a likelihood or model mass. The present finite CIR
and scalar numerical GP profile do not automatically implement this
joint continuous likelihood; an independently checked generalized
adapter and prospective calibration would be needed. No invented
posterior or EIG, nor edge inclusion from arbitrary prior scores.
Qualitative expected regions and conditional numerical projection
predictions are appropriate until a reviewed prior-predictive law
exists. Model portfolio and open alternatives keep their historical
identities; unquantified uncertainty remains unquantified.

## D. Exact candidate refinement for review (still no acquisition)

The proposed treatment regimes are (K=1,D=+1), (K=1,D=−1), and
(K=0,D=neutral). D is undefined at K=0; the graph's joint intervention
does not authorize unsupported Cartesian combinations. Both primed
models have identical ring orbit basis and beta1.5 initial norm;
signed lag is slot1 or slot7 in n8. Same content, absolute-value weight,
teacher and optimizer seeds within each block. Proposed fresh train
init/data seeds 3301/3302, 3311/3312, 3321/3322 and 3331/3332;
distinct panel commitments per block, shared across the three arms,
512 independent fresh development/discovery orbits chosen by owner
after review. Model receives only input token vectors during training
and inference; target enters supervised loss, never hidden input,
position encoding, cue assignment, head conditioning or eval decoder.
Independent scorer generates its labels from the specified teacher
and token content only. Holdout verification remains sealed, not used
as discovery training. Exact teacher formula and cue orientation fixed
across seeds before outcomes. The shift from a previous pure C teacher
requires a new typed teacher packet and independent oracle, not mutating
prior data/metric meanings.

For finite panel, report historical raw M=<f,h+>, new N=<f,h_perp>,
their (positive definite) 2×2 empirical Gram G and least-squares
coefficient vector c=G^−1 (M,N). The exact target coefficient is a=(.6,.8)
even if finite-panel inner products G a differ from a. A numerical
condition gate (candidate lambda_min(G)≥.5, lambda_max(G)≤1.5)
protects the coefficient readout; unresolved if failed, no panel
redraw. Do not equate G with population identity. Use c for the new
component contrast and retain raw M,N for ontology correspondence.
The conditional one-direction law is
c_d(t)=g_t [d^T G a/(d^T G d)] d + leakage_t, independent of actual
target-label leakage, and its exact finite-panel projection error is
a^T G a−(d^T G a)^2/(d^T G d). Population numbers in section A are
special case G=I. These are one-dimensional model predictions, not
Transformer expressibility/error floors. No empirical G is known to
proposer before evaluation, so a conditional formula is a prior
theoretical relation and forecasts are registered before outcomes.

At early checkpoint 1024 fresh examples, primary signed contrasts
C_plus=c_forward(plus-cue)−c_forward(minus-cue) and
C_perp=c_reverse_residual(minus-cue)−c_reverse_residual(plus-cue).
Meaningful direction-specific response: both >.10. Near-null: each
in [−.10,+.10]. At endpoint 4096, define off-direction coefficient
L_plus=|c_perp(plus)| and
L_minus=|sqrt(1−rho²)c_forward(minus)−rho c_perp(minus)|,
along-direction coefficients Q_plus=c_forward(plus) and
Q_minus=rho c_forward(minus)+sqrt(1−rho²)c_perp(minus).
Prospective persistent single-route condition L_plus,L_minus≤.20,
Q_plus,Q_minus≥.30, and C_plus,C_perp>.10 at endpoint. This is
deliberately falsifiable and not a hard statement that nonlinear
models must obey a single route. Joint near-target competence:
each coefficient within .15 of its corresponding target coefficient
(.6,.8), and MSE≤.35 on that actual panel. For direction-dependent
versatile candidate, early C_plus,C_perp>.10 but endpoint each
within ±.10 and both cue arms jointly competent. For generic
warm-start candidate, early and endpoint C near-null and simple
positive loss improvement >.05 relative to zero cue in both primed
arms at endpoint (otherwise generic warm-start gain is unresolved).
Add a no-material-learning or open rival for absent competence,
sign reversal, unexpected mixture, or heterogeneous effects. These
are heuristic practical regions, not a calibrated probabilistic prior;
one hypothesis can be consistent on some and discrepant on others.
Separate learning from manipulation: verify fixed cue initial
direction mapping and measured oriented selectivity (plus relative
toward forward, minus toward reverse) before interpreting null;
candidate directional R0 cue-minus-zero >.10 each. Also verify equal
weight norm and exact zero-unprimed content initialization. Endpoint
R trajectories measured same actual profile, not conditioned on for
treatment effect. No posthoc head, target or checkpoint selection.

Three arms × four blocks = 12 workers, maximum 120s each and 30s
evaluator each, 16MiB per worker/evaluator stage, ≤64KiB diagnostics;
proposed aggregate 1440s worker, 360s evaluator, 384MiB output. This
exceeds current eight-plan native cap deliberately; an exact reviewed
native epoch scope amendment and tests would be necessary before
admission, not an implicit change in authority. Candidate only until
root review and no heavy competing CPU tests. No observed results.

The generic graph allows latent shared initialization P0↔W without
a direct P0→W route; no need to assert no shared seed variation.
In the temporal graph Xe is independently held evaluation input
and Xt the training stream. The immediate evaluation F1 never
feeds gradient dynamics G. Only W32,C1,T,Xt may drive training
gradients after the switch; this is intentionally a coarse aggregate
of subsequent update steps, not an attempt to infer private labels.
