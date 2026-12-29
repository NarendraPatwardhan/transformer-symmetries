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

## Revision 003: typed supervised target and actual directional readouts

`Target::MixedForwardReverse` is a distinct, fixed n=8 profile from the
historical `Teacher` power simplex. The target is .6 times the normalized
forward centered neighbor mode plus .8 times the independently
residualized unit reverse mode. `Target::targets` computes those labels
from content alone, using the training-side historical ±1 teacher
components. The model input, positional route, hidden states and head
never receive a target or cue-direction argument. The only use of labels
is the existing supervised loss and gradient. The independent f64 oracle
constructs the ordered-pair coefficient sums separately.

`Training::new` remains the historical primary constructor and maps
directly to `Training::new_target(..., Target::Primary(teacher), ...)`.
For primary profiles, the TSCP1 specification, target bytes, state
bytes and digest domain are unchanged. The new mixed profile has a
TSCP2 prefix and an explicit fixed target tag plus both coefficient
bit patterns. Resuming requires the same independently frozen typed
initial state; a mixed checkpoint cannot resume as primary or vice
versa, and a rehashed coefficient change does not match that state.
The public zero-update legacy fingerprint was captured before the
change and checked afterward. A single tiny public supervised optimizer
fixture compares the actual mixed update to an explicit manual update
and checks its typed checkpoint replay. This is correctness work, not
a scientific learning curve.

The two primed arms alter only the existing normalized ring lag
coordinates, at slot 1 or slot n-1; the third starts with the original
zero biases. Reflection permutes these coordinates and preserves the
squared coefficient norm $n\beta^2(1-1/n)$ with $\beta=1.5$. The public
equal-norm fixture checks the reflected bit patterns, equal total norm,
zero initialization of the unprimed bias, and bit-identical nonbias
parameters. In a separate zero-Q/K analytic witness, positive forward
and reverse selectivity follow the expected directions without changing
the supervision.

`mixed_panel` emits a **different** typed report rather than relabeling
historical S/C/A scores. Each frozen input is evaluated once through
`predict_with_attention`, with prediction and actual forward and reverse
attention probabilities from that pass. The previous R(+1) implementation
is retained unchanged; R(-1) uses the reverse neighbor and the same mean
of remaining nonself neighbors, with per-layer/head and pooled results.
The independent oracle supplies raw $M,N$, actual finite $2\times2$ Gram,
its spectrum, and only when the [.5,1.5] gate passes, the least-squares
coefficients and both template projection error and residual. A finite
bad Gram is a typed unresolved report retaining all raw observations,
never a substituted identity Gram or hidden retry.

The mixed-task public tests named `revision003_*` verify the registered
teacher against the independent reference, checkpoint type and replay,
the two actual cue directions and common nonbias initialization, the
independent frozen mixed-panel score, both directional readouts, and
wrong-scope/duplicate-panel rejection. Runtime capture, reviewed resource
admission, owner-held panel generation, comparative seed-block evidence
and prospective prediction evaluation are separate obligations.

### Revision 005 target composition

The only new target identity is `Target::MixedForwardReverseNovel`,
fixed to sequence length eight and coefficients (1/5,sqrt(24)/5).
The original `MixedForwardReverse` remains (.6,.8), and legacy
three-mode targets are unchanged. The typed chart is consumed only
by label generation and independent target scoring. Model inference,
initialization, content stream, forward/backward work and optimizer
remain target-independent until supervision is applied.

`mixed_panel_target` explicitly maps the trainer target identity to
the independent oracle profile; old `mixed_panel` remains the original
chart. Same captured model and content imply identical predictions
and basis inner products, Gram and supported coordinate vector, not
identical label-dependent MSE. Zero-step historical TSCP2 bytes
were recorded independently before the change and checked alongside
the TSCP1 witness. TSCP3 has a distinct fixed directional-mixture-005
tag with the exact two coefficient bits; resume requires an independently
fixed matching spec and rejects cross-chart or valid-rehashed coefficient
substitution. These tests use only public synthetic states and panels.

## Model6 static support correctness profile

A model's score relation is not its attention support. `AttentionSupport`
specifies the admissible query/key pairs; `AttentionSchedule` assigns the
per-layer support. Current public support variants are all-global and
ordered two-layer global/circular windows. A circular radius is measured
in sites, includes self, and wraps; label symmetry and absolute-position
values remain separate mechanisms. The same tensor shapes, named draws,
and ring-relative score category scaling are preserved. No new parameter
or learned route is silently added by a mask.

For a permitted set S_i, the actual probability is exp(logit_ij−max_S)
divided by the sum over S_i. Keys outside S_i have exact +0 probability
and their dot product/value contraction is skipped. Backward propagation
uses the same support; forbidden score derivatives and contributions to
Q/K/V and relative score coordinates vanish. The implementation retains a
dense probability trace layout even when some operations are skipped, so
the number of allowed pairs is not a measured memory or latency result.
Explicit all-global support retains the historical computation order.

The independent oracle verifies Boolean reach, first arrival and ordinary
versus residual-colored path counts. A separate scalar f64 expression and
finite-difference checks verify masked model forward and backward.
Changing an unreachable source or a forbidden lag-bias coordinate is a
public invariance witness, not a learned causal effect.

At this checkpoint, masked models are intentionally rejected by
`Training::new_target`. The current checkpoint/worker formats account
only for the historical all-global workload. A future admitted mask
training profile must version both the schedule and work accounting,
validate exact input/target identity, and retain scientific provenance
before actual training. The public frozen first-step derivative
diagnostic constructs no Training object or optimizer update, and
measures no learning trajectory. It serves the global causal model's
query selection, not a new experiment or a new inquiry.

### Model6 radial triangle profile

`Target::MixedForwardReverseRadial` is the fixed off-sphere F chart
at n=8: `[(2.0_f64 / 3.0).sqrt() * (1.0 / 5.0), 4.0 / 5.0]`.
The second coefficient is fixed to 4/5 rather than a floating
product of the old novel coefficient. No automatic normalization
of the label vector is applied. The existing model, optimizer and
input streams remain unchanged. Paired zero-step predictions
and basis projections are exact across O, N, and F, but their
label-dependent loss and target power need not agree.

TSCP4 uses a separate fixed `directional-mixture-006\0` tag
and both exact f64 coefficient bits. TSCP1/2/3 encodings remain
unchanged; the TSCP3 digest was recorded independently before
this change. Cross-profile resume and valid-rehashed coefficient
substitution are rejected. Only the registered dense training
profile is admitted; optional masked model fixtures are not
serialized or promoted into this target acquisition.

### Model7: native Shared positional subspace

With the existing ring relative-bias operator and tokenwise
normalization, FFN, residual and readout, Shared position values
preserve the cyclic action: the same nonzero vector p/sqrt(n)
is added to each position. The embedding operation commutes with
every rotation; a ring bias depends only on signed circular lag,
and row softmax and attention contraction commute with common
row/key permutation. Induction over both blocks establishes
equivariance in exact arithmetic. Floating summation order may
cause small numerical differences; the public fixture checks
native f32 against an independent f64 implementation over all
eight rotations and both O/N teacher charts.

The map p -> (p,...,p)/sqrt(n) is an isometry into the tied
Absolute subspace. The public fixture verifies bit-identical
predictions at that nonzero tied parameter state, and the
ordinary gradient pullback sums Absolute gradient rows with
1/sqrt(n). A free nonconstant Absolute position vector can
violate cyclic equivariance; a concrete untied fixture verifies
this, not that every Absolute model is non-equivariant.
Restricting to Shared also changes active parameter count and
the optimizer's coordinate space. AdamW on Shared is not
generally a projection of the unconstrained Absolute trajectory.

Zero-step named initial tensors outside the position tensor
match bitwise across Shared and Absolute for the same seed
and signed cue. The positions are both zero, so the four
architecture/target combinations have identical initial
predictions; label-dependent MSE can differ. The existing
TSCP2 and TSCP3 position/target tags already isolate all four
byte specifications; independently compiled pre-edit golden
digests are checked for each without a format change. There
is no private panel access, optimizer update, or new acquisition
in these fixtures.

### Model8 candidate: public scheduled-mask training correctness

The only newly admitted non-Dense training schedule is
`TwoLayer([CircularWindow { radius: 2 }; 2])` at sequence eight,
two layers, Ring relation, Shared position values and O/N mixed
targets. Dense is the exact historical GG default; explicit
global/global aliases, GL/LG, radius one, different relation or
position parameters, and primary/radial target training remain
unsupported in the new scheduled profile. Public forward-only
mask witnesses remain available as before. This restriction is
not an owner acquisition authorization. The native runtime also
pins the +1 cue with beta=1.5 and permits only public-development
mixed correctness evaluation for scheduled packets.

Ordinary Q/K/V and optimizer parameter shapes remain identical,
but forbidden score/value pairs and their backward vector
contractions are actually skipped. Forbidden bias slots have
zero derivative and unchanged AdamW parameters (bias is not
decayed). The mask digest commits to the explicit admitted
predicate, including sequence/layer/head cardinality, rather
than an unchecked text radius. TSCP5 adds the fixed schedule
tag and this digest; existing Dense TSCP1–4 bytes are unchanged.
Resume checks the entire frozen independent specification, so
rehashed mask substitutions and cross-schedule/target bytes fail.

At width 32, depth two, FFN width 64, batch 32, 128 updates,
4096 fresh base examples and 32768 tokens, leading forward MACs
are 573571072 for GG and 560988160 for LL; backward counters are
twice these. For n,d,m,L, batch b and total admitted pair count
P across layers per head, per-update forward is
b*n*(3*d+L*(4*d*d+2*d*m))+2*b*P*d. Scalar nonlinearities,
normalization, optimizer, masking iteration and evaluation are
not counted. Dense-shaped probability storage remains; no
latency, memory or throughput advantage is asserted.
Under all trainer limits (n<=64,d<=128,m<=256,L<=8,b<=64,
updates<=4096) the dense forward upper bound is
19797651750912, backward twice; under the tighter RunSpec
limits it is 36557553664, backward twice. These fit u64.
Replay recomputes counters from the bound schedule.

Public synthetic fixtures separately check exact path structure,
full finite-difference f64 gradients on the radius-two model,
native row mass and exact forbidden zero probabilities/derivatives,
first-layer original common raw logits and strict +1 probability
restriction, cyclic equivariance with Shared positions, independent
mask digest, checkpoint replay and optimizer resume. They check
public correctness, not a directional scientific prediction.
