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
