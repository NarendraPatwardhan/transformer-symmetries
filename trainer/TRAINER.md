# The computational witness: a real, small Transformer

This chapter is executable accompaniment to sections 3–6 and the
TS-SYM-03–07 checks in [the inquiry charter](../INQUIRY.md). It documents
a **reference implementation**, not the registered discovery experiment.
The [independent mathematical witness](../oracle/ORACLE.md) checks the
teacher and exact projection laws separately. The research framework,
statistical discovery, protected evaluation and experimental registration
are distinct obligations; no evidence is yet admitted to a scientific
ledger by this package.

## 1. Numerical profile and tensor ownership

The reference uses contiguous row-major f32 slices, scalar Rust
contractions, full bidirectional visibility, no dropout, two independent
real input channels and one scalar regression output per token. Shapes
are validated before allocation: sequence length 5–64, width 2–128,
positive head count dividing width, 1–8 blocks, and hidden FFN width
1–256. The actual configured dimensions are not determined by the
limits. The primary numerical profile is CPU f32 (the scalar f64
implementation in the tests is an independent numerical oracle).
No claim is made of bit identity between processors/libm versions,
different compilation modes or optimized kernels. Bazel 9.3.2,
rules_rust 0.70.0 and Rust 1.95.0 are pinned separately from the parent
framework. SHA-256 0.10.9 is the sole direct non-toolchain third-party
library, reused from the framework's reviewed version.

A Model has a flat immutable-layout parameter buffer. Every Tensor
contains a stable semantic name, row/column shape, exact parameter
range and weight-decay policy. Blocks own the named index ranges, not
duplicated weights. Only checked replacement permits a caller to
supply new finite parameters of the identical length. Weight matrix
initialization uses a uniform Xavier limit; each matrix consumes a
domain-separated SplitMix64 stream. The stream seed is obtained from
SHA-256 of an explicit version tag, little-endian seed, and length-
prefixed name. Position values/biases start at zero, LayerNorm scales
at one and offsets at zero. Thus shape-matched relation packages begin
with the same matrix weights and actual forward function. This is
not an assertion that the optimization geometry is identical across
different constraint families.

## 2. Learned position routes and exact group obligations

The primary baseline has a shared linear embedding to width $d$,
with an optional position-value tensor, and full all-to-all attention.

For each head, a trainable slot represents an entire orbit $O$ of
ordered pairs. The effective logit bias is

$$B_{ij}= \theta_{O(i,j)}/\sqrt{|O(i,j)|}.$$

This is the orthonormal pair-orbit basis, not an arbitrary unscaled
repeat or a post-update average. Its derivative sums the score
derivatives with the same factor. A shared position-value row uses
$1/\sqrt n$ in the identical way. The absolute position route has one
parameter row per site; the absent route has none.

The relation slot choices are none, diagonal/off-diagonal, signed ring
lag, conjugate ring lag, full pair matrix, and unsigned ring lag.
Conjugate-ring permutations are validated as bijections and rejected
if affine modulo n (the cyclic regular action's normalizer). This is
an explicit label-fixed graph intervention, not permuting the target.
Both ring variants have n slots of multiplicity n at every head/layer.
The raw ambient count expands present tied routes, while active count
counts actually optimized coordinates. Absent routes are not counted
as fictitious parameters.

The group argument in INQUIRY.md applies in exact real arithmetic:
row-wise softmax commutes with simultaneous row/column permutations,
attention projections are shared, position-value rows and bias
matrix must respect the same action, and every residual, normalization
and pointwise MLP commutes. An unrestricted position route breaks the
hard subgroup constraint in the aligned and conjugate ring contrast.
For the bias-only route, identical value rows produce identical
weighted combinations regardless of logit rows; this obstruction
persists across layers. These are enforced-group statements, not
a claim of the exact stabilizer of every learned function.

The independent checks in tests.rs exercise a nonzero bias under
set, ring, dihedral reflection and actual conjugate-ring rotation,
and compare forward **and all parameter gradients** under matching
label/site transformation. They also check same slot multiplicities,
active and ambient count, bit-identical initialization/forward for
paired ring packages, and rejection of the normalizer/invalid
permutations. The homogeneous input witness demonstrates the
bias-only obstruction and a nonconstant output once actual position
values are admitted. An independent one-example overfit witness
for each pure teacher component establishes limited expressibility
in a finite two-block model; it does not prove universal fit,
optimization equivalence or population generalization.

## 3. Forward, explicit tape and analytical backward

For a single sequence, each block first normalizes each token row
independently (learned scale/offset, epsilon 1e-5), then applies Q, K,
V matrices. Each head sees its own contiguous width-$d_h$ slice:

$$S_h=Q_hK_h^\top/\sqrt{d_h}+B_h,\qquad
A_h=\operatorname{rowsoftmax}(S_h),\qquad H_h=A_h V_h.$$

Softmax subtracts its row maximum before exponentiation. The heads
are concatenated and linearly projected, then added to the residual.
A second row LayerNorm, shared bias-free linear up projection,
tanh-approximate GELU and linear down projection form the FFN
residual. The final row LayerNorm precedes the shared scalar head.
The two matrices of the FFN, final norm and embedding are actual
trainable weights. This is not a kernel regression or frozen feature
surrogate.

A forward pass stores values in a fixed typed BlockTape and Tape;
there is no graph of differentiation operations. Backward starts
from per-site mean squared loss:

$$L=\frac1n\sum_i(\hat y_i-y_i)^2,\quad
\bar y_i=2(\hat y_i-y_i)/n.$$

A dense linear transform $Z=XW$ yields $\bar W=X^\top\bar Z$,
$\bar X=\bar Z W^\top$. Each reverse residual contributes the
direct incoming gradient plus the differentiated branch.

For normalized $z=(x-\mathrm{mean}(x))/\sigma$ and
$q=\bar y\odot\gamma$, the row LayerNorm derivative is

$$\bar x=\sigma^{-1}
[q-\operatorname{mean}(q)-z\operatorname{mean}(qz)].$$

Scale and offset derivatives are sums over sites, not per-site
parameters. For GELU $g(x)=x(1+\tanh(a(x+b x^3)))/2$,
$a=\sqrt{2/\pi}$ and $b=0.044715$, the derivative is evaluated
analytically with $1-\tanh^2$ and $a(1+3bx^2)$.

The head derivative is

$$\bar A=\bar H V^\top,\quad
\bar S_{ij}=A_{ij}(\bar A_{ij}-\sum_k A_{ik}\bar A_{ik}),$$
$$\bar Q=\bar S K/\sqrt{d_h},\qquad
\bar K=\bar S^\top Q/\sqrt{d_h},\qquad
\bar V=A^\top\bar H.$$

No part of this derivative runs an autodiff engine. The f64 oracle
in tests.rs independently computes dense matrix products,
normalization, positional slot categories/multiplicities, softmax,
GELU and readout. It compares all f32 predictions against a separate
f64 forward expression and every parameter derivative against centered
finite differences with epsilon 1e-5. Tests use two heads and two
blocks, all nonzero position and bias routes including tied shared
position rows and different pair orbits. The tolerances are absolute
2e-5 for prediction, and 3e-4 + 2e-4 times derivative magnitude for
gradient comparisons. Equivariance checks use separate 1e-5 and
5e-5 tolerances. These numerical witnesses are regression tests, not
formally checked real or floating-point theorems.

## 4. Data generation, orbit identity and evaluator

A Content holds paired raw integer grid codes 0–15, mapped to
$(2k-15)/\sqrt{85}$. The exact mean and variance calculation is
independently tested by the mathematical oracle. The canonical
orbit key sorts *pairs* lexicographically, preserving their
channel correspondence; it does not sort each channel separately.
Partition uses the first byte of SHA-256 of a versioned domain,
sequence length and the canonical paired raw codes: 192 buckets
training, 32 public development and 32 future verification. This
assignment is deterministic, not evidence that the hash gives
precisely balanced finite populations. No actual verification
data or private verification seed has been generated.

Dataset rejects wrong partitions and repeat orbit keys using an
ordered set, with a per-accepted-example rejection bound of 4096.
A fresh example is a fresh base orbit in this profile. It does not
perform augmentation; a permutation creates a new content view,
and the teacher is evaluated on actual transformed input, not
given a desired symmetry by transforming its old labels.
The production teacher implements the three components algebraically
from global average, signed lag neighbor, and the dense centered
scale. The independent f64 oracle target shares no implementation.
Cross-tests compare the actual production target with the oracle on
independently generated examples, match canonical keys, and verify
the absolute-mode label regeneration on rotations.

The public development evaluator calls the separately implemented
oracle scorer on the raw-code reconstructed f64 tokens and actual
finite f32 predictions. For now it admits only lag one, refuses
empty, duplicate, wrong partition and shape-mismatched panels, and
does not silently skip failed predictions. Its panel metrics include
MSE, target/prediction power and variance, inner products, Gram
matrix and direct template residual. It does not pretend the
conditional empirical Gram is the population identity or equate
empirical mode-error sum with the actual MSE. The f32 model input
and f64 oracle labels use their declared respective numerical
profiles; any tiny representational discrepancy is not a new
scientific effect.

This library is **not** a protected evaluator. It has a public
development partition and independent target/scoring code, but
same-process callers can inspect source and generated data. The
next controlled worker obligation separates scorer authority and
seed ownership, binds exact implementation and checkpoint identity,
and exposes only admitted measurements. Merely naming a partition
verification does not make it protected.

## 5. Optimizer, resource semantics and checkpoint

AdamW maintains f32 moments, evaluates scalar bias-correction
powers in f64 rounded to f32, places epsilon outside the corrected
square root, and decays matrix parameters separately from the
adaptive update. No decay is applied to normalized bias or position
coordinates. Step and all moments are committed together only
after finite checks. Batch reduction is in fixed sample order,
with one mean-per-example gradient accumulated per example.
A failed train batch does not advance its committed model or
data cursor. The actual failed compute cost remains the runtime
host's obligation; in-memory counters are not an authorization
mechanism.

Work counts successful updates, unique base orbits, processed
examples and tokens. The leading forward matrix/attention MAC count
is

$$F=B n [3d+K(4d^2+2dm)] +2BK n^2 d.$$

The leading backward MAC count is $2F$ for the explicitly computed
matrix derivatives, including the unused input gradient. These
are deterministic contraction counts, not hardware FLOP counters;
one MAC is two conventional FLOPs. Scalar normalization, softmax,
GELU, residual adds, loss, optimizer, data generation, checkpoint
work and evaluator are excluded. Wall time, CPU time, memory,
attempted/failed work, and evaluation work must be separately
metered by the controlled host. No sample-efficiency/throughput
comparison is authorized from these counters alone.

The versioned TSCP1 byte wire stores the frozen model shape,
relation/permutation, positional route, initial parameter and
seed identity, optimizer and teacher settings, step cap, exact f32
parameter/moment bit patterns, successful-work counters and
ordered accepted raw orbit keys plus RNG state. Serialization is
canonical little endian, with SHA-256 domain separation. Resume
requires a frozen initial specification and independently expected
artifact digest; validates checksum, schema, shapes, bounds,
finiteness, second moments and exact counters; replays the
deterministic data stream to validate the claimed accepted orbits
and cursor. No ignored bytes or accidental host hash ordering.
A modified and correctly rehashed cursor is independently
rejected because the seed replay cannot have produced it. Two
resumed runs match every loss bit and final checkpoint digest.
This is content integrity and data-cursor replay, **not** attestation
that a correctly hashed arbitrary parameter vector was obtained by
the declared optimizer. Such evidence requires an actual trusted
execution/capture or an independent full computation replay.

## 6. Run the independent gates

From the independent inquiry Git root, use the pinned Bazel
executable and repository cache appropriate to the local machine.

    bazel test //:scientific_checks --lockfile_mode=error
    bazel run //trainer:development_smoke --lockfile_mode=error

The smoke executable contains fixed public development fixtures,
a small two-layer four-head width-16 network and exactly eight
four-example training updates. It tests actual gradient training,
public metric computation and serialized checkpoint/resume without
accessing private data or a scientific ledger. It performs an
extra replay of four updates solely as a correctness comparison.
The printed Work belongs to one run, not the combined process.
Neither this fixture, one-example fit witnesses nor numerical
checks constitute a scientific calibration, factorial discovery
table, prospective forecast or confirmation result.

The child gate covers TS-SYM-01/02's independent mathematics,
TS-SYM-03/04/05/06's present full-mask primary profile, and
TS-SYM-07's oracle, partition and public development parts.
Remaining obligations are secondary causal/common-final-access masks,
rank diagnostics, other normalizer and FFN/depth interventions,
soft equivariance penalties, independently owned protected scoring
and resource/authority receipts, real CPU timing calibration,
prospective registration, and the comparative research loop.
These are explicit scientific obligations, not implied by passing
this reference gate.

## Controlled signed-lag initialization

For the ring pair-orbit parameterization with n positions, the
orthonormal coordinate for each lag is initialized with sqrt(n)
times the effective centered bias beta*(indicator(lag=1)-1/n).
The conjugate arm uses an exact position permutation of the
same matrix. Shapes, trainable parameter counts and compute are
unchanged; Q/K/V and the other initial parameters are matched.
Independent tests check the slot map, norm, centered bias and
actual forward attention probabilities with zero content scores.
The directional measurement is the probability on true forward
neighbor minus the mean probability of the remaining nonself
neighbors, averaged across examples, queries, heads and layers.
This describes selectivity of actual attention, not necessarily
transmission of useful value information or a causal mediator.

## Frozen routing revision 002: intervene on execution, not learning

The fixed `RoutingRegime::ALL` order is Identity, TrueLayer1, TrueLayer2,
TrueBoth, OffBoth, CompensatedBoth. These operations have no access to the
optimizer and do not modify model parameters or the input/label order.
`Model::routing_prediction` requests the evaluation-only path through
`forward_inner`; `loss_gradient` uses that same Transformer with no routing
operation. The scope of the operator call is admitted by the separate
controlled execution boundary, not by the model's Rust visibility.

At each operated layer/head/query, `route_local_attention` transposes the
two selected probability entries **after** ordinary softmax. For the true
operation, the selected sites are ±1 modulo n; for the off-target operation
they are ±2. No row renormalization is performed. The weighted value sum
changed by this operation is the input to the actual output projection,
residual and subsequent layers. Hence the second layer computes new Q, K,
V and probabilities from the regime's own upstream state, when applicable.
The local V tensor is not globally changed, even for the compensated
operator. Compensation uses both the query-relative value permutation and
the corresponding probability permutation, with traversal in original-key
order. It must preserve every local contraction and the final output
bit-for-bit under this numeric profile.

The independent `routing_layer_readout` validates shapes, probabilities,
the exact permitted row transpositions and actual value/loop addresses,
then recomputes both local contractions in their declared f32 summation
order. Its selectivity is a mean over heads and queries; the L1 perturbation
is a mean of each row's L1 norm (not a mean of individual entries); local
contraction MSE is averaged over joined query/feature coordinates before
W_O. The independent reduction uses sorted alternative probabilities for
selectivity, so an off-target permutation cannot perturb its sum through
rounding order alone. These are local effects in each regime's own
recomputed layer state, not the baseline's second-layer activations.

`routing_panel` uses the independent f64 primary teacher and score for
each of the six captured prediction vectors on the same panel. It reports
the finite-panel Gram of the primary cyclic template and the separately
normalized reverse residual template, rather than assuming exact
orthogonality of finite draws. The relative compensation error normalizes
each absolute discrepancy by max(|identity|, 1e-12); this profile rejects
any bit-pattern discrepancy rather than interpreting it as an outcome.

Public tests named `routing_revision_002_*` verify the analytic first-layer
softmax and actual value contraction, compare every regime to the separate
f64 full-Transformer reference, check unchanged local values, confirm
changed second-layer inputs where expected, verify exact identity and
compensation, reject corrupted operator traces, and check the independent
panel-specific reverse template and existing identity score. They use
fixed public development content and do not train a scientific model or
read a protected outcome. This validates the operator implementation in
the tested configurations, not the causal hypothesis that learned
directional routing is necessary for performance.
