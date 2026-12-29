# The independent mathematical witness

This chapter covers **TS-SYM-01**, **TS-SYM-02**, and the mathematical and
finite-panel parts of **TS-SYM-07** in [the inquiry charter](../INQUIRY.md).
The oracle is not a training implementation, and it has no dependency on
the trainer. It cannot grant an experiment, inspect a held-out seed, or
assert that an execution boundary protects a sealed panel.

## 1. One convention, two implementations

In `exact.rs`, the permutation array maps the old site to the new site:
`g.0[i]` is $g(i)$ and `g.act(x)` is $P_g x$. The vector function

$$f_C(x)_i=u_i\sum_j C_{ij}v_j$$

is equivariant exactly when $P_g C P_g^{-1}=C$. The test
`ts_sym_01_groups_are_generated_with_the_declared_row_action` enumerates
all 720 permutations at n=6 and independently generates the groups from
rotation, reflection and a transposition. It verifies the nested subgroup
chain and the action/composition convention.

`teachers` starts with **one** rational coefficient, $C_{0,1}=1$, then
`project` averages its conjugates over the explicitly enumerated groups.
Its raw anchor is the charter's $r/\sqrt n$. The three primary components
are the symmetric projection, the **cyclic minus symmetric** projection,
and a separate dense absolute coefficient matrix whose forward-edge
coefficients are $2i-(n-1)$. The dihedral differences and the single-anchor
residual are diagnostic only. This distinction matters: neither of them
substitutes for the registered primary dense absolute teacher.

Separately, `reference_modes` in `lib.rs` computes the registered
normalized formulas directly in f64. It accepts actual standardized
content tokens, not raw integer codes. It does not import the rational
oracle or a trainer target generator.

## 2. A negative result is an actual witness

For every pure mode, diagnostic mode, and two explicitly chosen rational
mixtures, `stabilizer` tests all 720 permutations against the coefficient
matrix. For each permutation outside the expected stabilizer,
`check_non_equivariance_witness` computes $D=CP_g-P_g C$, chooses a nonzero
row, sets every $u_i=+1$, and chooses $v_j$ to be the sign of that row's
$j$th coefficient (one at a zero). It then evaluates both sides of the
equivariance equation and checks that the difference in the chosen output
row is the nonzero exact rational sum of absolute coefficients.

That is a constructive counterexample, not a random numerical probe.
Positive results characterize these specified teachers and the specified
mixtures at n=6, not every possible real mixture or a finite Transformer's
functions.

## 3. Exact risk before learning

`ts_sym_02_reynolds_identities_and_nested_raw_norms` verifies idempotence,
self-adjointness, fixed-point properties, and both nested compositions on
separate non-target coefficient matrices. It checks the closed-form
coefficient shapes independently of the group average.

`exact_population_gram` expresses every rational coefficient under a
common integer denominator, enumerates all $2^{12}=4096$ independent
Rademacher contents, and accumulates the actual per-site cross-products
with integer arithmetic. It does **not** substitute a closed-form moment
formula for this enumeration. The anchor increments recover the charter's
exact scaled squared norms $(1/30,1/20,1/12,5/6)$ and zero off-diagonal
products.

For the three registered primary **unscaled** coefficient matrices the
enumerated powers are $(1/180,1/45,35/3)$. The first two powers include the
removed factor $\sqrt n$; the last uses the unnormalized dense integer
profile. The positive powers and exact zero cross-terms give unit,
mutually orthogonal modes after mathematical square-root normalization.
The group-projected dense absolute component is exactly zero for cyclic
rotations.

`ts_sym_02_primary_dense_modes_exact_population_floor` computes the
retained and omitted coefficients by group average. For the normalized
mixtures, each omitted mode's exact rational variance ratio is multiplied
by its registered power. Zero cross-terms justify eliminating the
algebraic square roots from the squared-risk calculation: this checks the
exact floors $a_C+a_A$, $a_A$, and 0, not just numerical approximations.
It also exhaustively evaluates an independent rational mixed target and
an admissible but deliberately nonoptimal predictor, checking the
Pythagorean risk decomposition.

The law in these exact fixtures is the **uniform iid Rademacher
population**. These tests are neither a train/test split nor evidence
that our eventual finite model can attain the mathematical lower bound.
The rational helper has fixed n=6 fixture bounds and i128 coefficients;
it is not a general arbitrary-precision inference engine.

## 4. A separate numerical evaluator

`ts_sym_02_07_algebraic_normalization_and_independent_f64_evaluator` then
constructs normalized expected outputs directly from the rational
projection matrices and their exact powers. It compares all 4096 inputs
and all three modes with the independent closed-form f64 evaluator and
checks the captured-prediction score for the target itself and for each
optimal projection. This is a finite floating-point regression at
absolute tolerance $2\cdot10^{-12}$, not an asserted checked Lean theorem.

`score_panel` accepts only input contents and the corresponding captured
predictions. It reconstructs labels, checks same-length output shape and
finite values, and computes per-token MSE, target and prediction mean,
power and variance, empirical Gram and template readouts. It measures the
residual directly under the actual panel rather than claiming that a
nonidentity empirical Gram behaves like a population orthonormal basis.
Missing/nonfinite outputs reject the panel. A zero predictor is valid
data, and its normalized equivariance defect is undefined at zero
prediction power.

The `equivariance_pair_mse` function checks a single transformed prediction
using the old-to-new permutation. The absolute population defect requires
an admitted input/group law and aggregation; a finite Monte Carlo ratio is
not an architectural proof.

## 5. Content identity and augmentation

`canonical_orbit_key` sorts the **paired** raw integer code rows. All full
$S_n$ permutations therefore have the same exact content key. Sorting
individual channels would collapse different pairings and is prohibited.
`verify_disjoint_orbits` rejects any such shared key across training,
validation and test panels; repeated views within one panel are allowed.

This is an independent content audit for already assigned panels, not the
registered digest partition generator. Actual split ownership, seed
isolation, process permissions, receipt binding and absent test-label
access require separate execution checks.

`ts_sym_07_augmentation_requires_true_teacher_not_permuted_incompatible_labels`
uses homogeneous content whose dense absolute labels vary by fixed site.
Moving the content leaves the target unchanged but permuting the labels
changes it. A correct augmentation regenerates the charter target. A
nonhomogeneous cyclic-compatible example provides the contrasting positive
transformation witness.

The finite panel's Gram can differ from identity, even when its content
law is invariant under the group. In particular, a held-out selection of
full orbits is not automatically the uniform iid population. The exact
population floors above must not be imposed as empirical sample minima.

## Reproduce

From the checkout root with the pinned Bazel toolchain:

```sh
bazel test //oracle:unit_test --test_output=errors
```

The crate also requires only Rust's standard library. With the pinned
Rust compiler available, the independent reference tests can be run
without the trainer or external packages:

```sh
rustc --edition=2024 --test -D warnings oracle/lib.rs -o /tmp/symmetry_oracle_tests
/tmp/symmetry_oracle_tests
```

No scientific training is performed by either test entry point.

## 6. Revision 003: fixed directional mixture and an observed Gram

Revision 003 does not extend the historical power simplex. It introduces
the separately typed fixed target

$$y=\tfrac35 h_+ + \tfrac45 h_\perp,\qquad
h_\perp=(h_- - \rho h_+)/\sqrt{1-\rho^2},\quad
\rho=-1/(n-2).$$

Here $h_+$ is the existing normalized centered forward-neighbor mode;
$h_-$ reverses only the neighbor. The independent
`reference_mixed_modes` uses explicit ordered-pair coefficient sums.
`reference_mixed_target` uses the fixed coefficients; it receives content
only, no cue, architecture, trainer labels, or predictions.

`revision003_exact_reverse_residual_and_population_reflection` computes
the raw rational centered forward and reverse matrices, exhaustively
enumerates all 4096 Rademacher inputs at n=6, and checks their population
overlap and residual orthogonality using actual outputs. It then
independently normalizes these exact matrices and compares their
components with the f64 reference for every input. Under reflection,
the two-mode coordinate action is

$$ (h_+,h_\perp)\mapsto
(\rho h_+ + \sqrt{1-\rho^2}h_\perp,\
 \sqrt{1-\rho^2}h_+ -\rho h_\perp) $$

together with the spatial row permutation. This is a transform of the
**basis**, not permission to reflect labels of an incompatible fixed
mixture.

A captured prediction on an actual finite panel supplies inner products
$z=(M,N)$ and the symmetric empirical Gram $G$. In
`score_mixed_panel` the eigenvalues use the closed 2x2 expression
$(G_{00}+G_{11})/2 \pm \mathrm{hypot}((G_{00}-G_{11})/2,G_{01})$.
Only when both eigenvalues lie in the closed interval [0.5, 1.5] is
$c=G^{-1}z$ evaluated. No ridge/pseudoinverse, renormalized label or panel
redraw silently changes the task. A finite failed gate retains loss,
means, powers, variances, raw inners and Gram, with coefficients and
projection metrics explicitly absent.

Let $H$ be the two already evaluated template columns. The implementation
measures the two squared terms directly,

$$\|f-y\|^2=\|f-Hc\|^2+\|H(c-a)\|^2,\quad a=(.6,.8),$$

where equality holds for least-squares coordinates on the actual panel.
The reweighted public finite fixture in
`revision003_finite_nonidentity_gram_recovers_coordinates_and_projection_residual`
has a nonzero Gram cross-term and a known off-template constant residual.
It recovers the known coefficients, distinguishes raw inner products
from coordinates, and checks both squared terms. It also checks the
one-direction candidate projection formula against direct scored
predictions. This is a conditional mathematical relation, not evidence
that the trained Transformer is restricted to that circuit.
`revision003_gram_gate_reports_finite_raw_data_without_invalid_coordinates`
checks inclusive spectrum boundaries, out-of-range and singular Gram,
and malformed/nonfinite prediction rejection. These are public numeric
and exact finite witnesses, not scientific outcomes.

## Revision 004b: independent local score intervention reference

`reference_score_layer` accepts actual incoming hidden rows and explicit
weight slices, not trainer-generated attention probabilities or scores.
It independently computes f64 row LayerNorm, both Q/K products on the
*same* late normalized input, effective ring biases (including the
orthonormal slot scale), centered score differences, registered signed-lag
permutation, stable row softmax and per-head value contraction. The
reference uses the late V tensor for both contractions. The trainer checks
every local trace against this reference, including recomputed second-layer
inputs and all probabilities. The reference does not independently model
the entire two-block network or prove empirical effects.

For each query the control uses the same permutation on the **sum** of
the selected terms, preserving cancellation and the entire multiset of
centered displacements. The public fixture compares joint restoration
to direct early score replacement (up to row shift), checks norm/self
preservation for the control, and checks invariance of the probability
to a uniform bias shift. The paired trainer fixture independently
substitutes just the designated first-layer tensors in otherwise late
weights and compares final predictions; it also checks bit-exact ordinary
and zero-displacement inference. These are deterministic public correctness
tests and not scientific acquisitions. The evaluator's numerical f64
tolerance is distinct from the bit-exact no-op and permutation checks.

## Revision 005: two fixed normalized coefficient charts

The original 003 oracle entry points remain exact wrappers for
`MixedTargetProfile::Original`: a=(3/5,4/5). The new, explicitly
typed `Novel` profile at n=8 uses a*=(1/5,sqrt(24)/5).
Both use the same basis (h+, h_perp), input law and independent labels.
The named profile selects only label-dependent fields of the mixed
panel (MSE, target moments, template error). Prediction moments, raw
inner products, empirical Gram and its supported projection for
identical predictions on identical content are unchanged. Population
unit power does not imply finite-panel target power exactly one.

For f_i=u_i sum_j A_ij v_j, independent standardized channels imply
E[f_i²]=sum_j A_ij². Let rho=-1/6, r=b/sqrt(1-rho²),
p=a-rho*r, s=sqrt(6/7). The ordered-pair weights at n=8 are
0 on diagonal, -(p+r)/(7s) off both neighbors,
p/s-(p+r)/(7s) at +1, and r/s-(p+r)/(7s) at -1.
Both chart points have positive unequal marked neighbor weights
and negative unmarked weights. A permutation preserving A must
preserve the directed +1 cycle, so g(i+1)=g(i)+1 modulo 8: exactly
the eight rotations. The public oracle reconstructs A independently
with impulse probes, checks the row-square norm, and enumerates
all 40320 permutations for both charts. A separate complete finite
Rademacher quadrature checks normalized power, shared Gram and
chart-dependent error, including singular-Gram unresolved logic.
These are mathematical correctness witnesses; not scientific training
or evidence of finite Transformer learnability.

## Model6: independent structural and information oracle

The eight-position ring and radius-one local mask are fixed here.
The receiver is the matrix row, the source is the matrix column.
Writing J for all ones and W for the circular local support, the
two mixed schedules have integer attention-path counts WJ=JW=3J.
Adding each residual identity edge as a distinct color gives
(I+W)(I+J)=(I+J)(I+W)=4J+W+I, not an extra attention-score cost.
Boolean reach is full in both cases, but first arrival is different:
GL reaches every foreign site after layer one, LG reaches only its two
neighbors then and all remaining sites after layer two. LL reaches
{0,±1,±2}; GG reaches every site after layer one. Pair counts per
head are respectively GG=128, GL=88, LG=88, LL=48. These counts do
not establish actual nonzero dependence, learned communication,
physical FLOPs or equal runtime.

Let k_s be the lag coefficient of the mixed target established in
revision005. Because the input coordinates are independent, centered,
and unit variance, the conditional expectation given the accessible
sites is u_i times the sum over their k_s v_(i+s); the population
conditional variance averaged over inputs is the sum of k_s² for
inaccessible lags. This relies on self being accessible, pointwise
processing outside attention, tokenwise readout, and no global input
side channel. The LL floor for the original chart is approximately
.170849, and for the novel chart .131980; both hybrid and dense floors
are zero. Note the five background lags of this centered teacher have
equal *nonzero* weights. The uncentered raw lag probe has a different
floor (zero or one depending on reach). The tests reconstruct the
coefficient vector from the preexisting target oracle and enumerate
the conditional Rademacher completions of the missing coordinates,
holding reachable values fixed. This is a population-information
statement, not an assertion about a trained model's empirical MSE
or the attainable risk of a finite network.

For flat content logits and a +1 relative bias increment beta, the
probability of that key is exp(beta)/(exp(beta)+K-1). At beta=1.5
the dense K=8 and local K=3 masks give different probabilities, even
before training. Their odds ratio is 7/2. Tests independently compute
stable masked softmax, exactly zero excluded contributions, and
invariance to adding a common row shift. Equalizing the cue mass
would require a different bias intervention; actual content logits
are not assumed flat. Translation preserves the circular support and
teacher, but fixed nonconstant absolute position inputs can violate
rotation equivariance at the embedding itself. Jointly translating
the absolute-position tensor would be a different relabeling control.

### Candidate local response-law discriminator (not executed)

For fixed evaluator content, matrix H of the two target modes,
N evaluated scalar positions, G=H^T H/N, and supported finite Gram,
c_k=(G^-1 H^T f/N)_k. Define w_k=H G^-1 e_k. At fixed parameters,
the derivative of this coefficient is J_E^T w_k/N, where J_E is
the prediction Jacobian. This can be obtained from the handwritten
mean-square-loss gradient by using two fixed artificial labels
+w_k and -w_k: (g(-w_k)-g(+w_k))/4, with appropriate weighting
if individual sequences are averaged. It needs no autodiff graph.
If labels are cast to f32, the actual cast vectors and tolerance
must be accounted for. The labels here are derivative probes,
not a new training task.

A frozen exploratory local predictor for a proposed actual AdamW
update delta is this derivative dotted with delta. Compare to the
actual one-step coefficient change and retain the finite-step
remainder. At initialization the old-versus-novel training-gradient
difference is exactly affine in their label coefficients
(-2 J_T^T H_T (a_new-a_old)/N_T), with the same model and batch.
The optimizer update itself is not affine: Adam's moments,
denominator and epsilon change with the gradient. For matched GL/LG
states, a nonzero predicted off-coordinate contrast of the two local
updates is a discrimination against an exactly zero reach-only
one-step predictor; near-zero forecasts do not discriminate. Such
a prediction must be frozen before its observed paired outcome and
scored across every planned block, not selected for sign. It cannot
determine a 128-update endpoint without a further validated
trajectory law. No numerical sign or scientific acquisition is
asserted by this oracle.

## Model6 radial triangle (distinct prospective chart)

The additional `MixedTargetProfile::Radial` fixes
F=(sqrt(2/3)*(1/5),4/5). It is deliberately **not normalized**.
In exact arithmetic F=sqrt(2/3)N, where N=(1/5,sqrt(24)/5);
its second coordinate also exactly equals O=(3/5,4/5).
In the canonical floating profile use the fixed expression for
the first coordinate and exact 4/5 bits for the second, rather
than computing the second by floating multiplication. The oracle
does not accept an arbitrary caller-supplied coefficient vector.

For F, population power is 2/3, the same basis and both directed
neighbor weights remain positive and unequal; the off-neighbor
weight is negative. The directed colored-cycle stabilizer is
still exactly the eight circular rotations. This is verified by
independent basis probes and all 8! token permutations. F and N
have the same normalized direction, but different target power.
F and O share their off-coordinate demand but differ in their
forward-coordinate demand. This triangle provides two distinct
finite interventions, not a local partial derivative or a complete
response-surface identification. AdamW does not make rescaling
the teacher exactly equivalent to rescaling the learned model.

On identical model predictions and input content, all three
charts retain the same raw inner vector, Gram and supported
fitted coefficient vector. MSE, target power and projected
target error use the corresponding actual labels. The finite
test checks a^T G a and (c-a)^T G(c-a) geometry without replacing
the empirical Gram by the population identity; the unsupported
spectrum remains unresolved. Complete public Rademacher
quadrature independently verifies F's 2/3 power, no rescaling.
No training response or scientific observation is claimed.

## Model7: finite cyclic Reynolds witness

The registered rotation action is (P_g x)_i=x_(i-g mod 8).
Given exactly eight predictions f(P_g x) on a *public fixture*,
the independent `cyclic_reynolds` aligns each prediction with
P_g^-1 and computes their average Rf(x). For any teacher with
y(P_g x)=P_g y(x), the uniform finite-orbit MSE decomposes exactly:

  mean_g ||P_g^-1 f(P_g x)-y(x)||²
  = ||Rf(x)-y(x)||² + mean_g ||P_g^-1 f(P_g x)-Rf(x)||².

The mean pairwise squared discrepancy of aligned rows equals
twice the last term (ordered pairs including self-pairs).
The projection commutes with changing the representative and is
idempotent on equivariant output orbits. These identities follow
from the variance decomposition and group closure, not any
training response law. The synthetic integer/half-integer fixture
checks the decomposition, exact projection and changed representative
as well as rejection of nonfinite predictions. On an arbitrary
finite panel containing only one representative, the risk reduction
identity does not apply to a single unaveraged original prediction.
The witness does not authorize or acquire extra rotations of a
scientific panel, and no scientific rotation metric is invented.

## Model8 candidate: two radius-two circular layers

The independent fixed-eight-site oracle now supports
`LayerSupport::LocalRadiusTwo` and `Schedule::LLRadiusTwo`.
The historical r=1 masks and reports are unchanged. Both Dense GG
and LL radius two reach every output/input pair in two layers.
LL has 80 admitted pairs per head versus GG's 128, and its
attention-only two-hop count by signed lag is (5,4,3,2,2,2,3,4).
Counting the parallel residual identity wires separately gives
(8,6,5,2,2,2,5,6). First arrival at offsets 3,4,5 takes two
layers under LL but one under GG. Equal final reach does not
imply equivalent computations, path multiplicity or learnability.

Both original and novel mixed teachers have zero *two-hop*
information floor under both schedules. Their *one-hop* r=2
missing-power floors are .170849094 and .131980290 respectively.
This follows from the existing lag coefficient law's nonzero
background modes; the one-hop restriction is not a full-network
risk lower bound. On a given allowed receiver row, the flat-logit
cue probability is exp(beta)/(exp(beta)+4) locally versus
exp(beta)/(exp(beta)+7) densely. At t=0 when common content logits
are not flat, the exact identity is that the local softmax is the
dense row restricted to its admitted keys and renormalized:
p_LL(j)=p_GG(j)/sum_{k admitted} p_GG(k) for admitted j.
Therefore the +1 cue probability strictly increases if the removed
keys have positive dense mass. This is a mechanism-level
normalization consequence, not evidence for a learning endpoint.
The independent oracle emits exact predicate bytes (layer/query/key)
for comparison with the native mask commitment; no training or
protected acquisition is performed by this module.
