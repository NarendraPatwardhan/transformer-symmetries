# Model 5 candidate: causal transport of a teacher-component learning law

**Prospective proposal for one bounded acquisition, not an authorized
or observed experiment.** Model4's atomic ontology remains in force.
This proposal uses only the already released scientific aggregates
from 003 and 004b. No actual historical checkpoint or private panel
was loaded; no new model training, evaluation, or graph-ID execution
occurred. The complementary frozen missing-corner diagnostic is
retained as an unselected candidate, not an automatic next step.

## 1. Why intervene on the teacher now?

003 showed directional initialization affects specialization under a
teacher mixture. 004b refined that result: joint restoration of
early layer-one score tensors retains substantial late off-route
growth; bias-only restoration is small, Q/K restoration has broad
effects, and no repeated secondary-specific layer-one response
law survived. Further dissecting a frozen circuit could clarify
execution dependence, but it does not yet predict what a layer
will learn on another task. The atomic ontology explicitly split
teacher coefficients, input law, data order, optimizer and
budget rather than overrefining architecture alone. We should
use that split.

Two explanations of observed secondary coefficient growth:
(i) independent response gains in two task directions, or (ii)
late secondary learning enabled by formation/progress in the
initially accessible direction. They can fit the exact same
developmental trajectory at one teacher mixture and predict
*opposite* changes in off-route learning when along-direction
target demand is reduced and off-direction demand increases.
This is a test of a learned response law under an intervention
on the teacher, not a heldout frozen-state computation or an
estimate of a specific tensor path. A separate missing-corner
candidate resolves a different question about state-transfer
invariance; we retain it rather than discard it or predefine a
schedule.

## 2. Assigned intervention and immutable mathematical semantics

Use precisely the mixed two-direction teacher basis from 003,
at n=8, with independent standardized two-channel input law.
For position i, let h+ and h− be the exact normalized centered
directed-neighbor teacher modes; their population inner product
rho=-1/6 and each unit variance have independent mathematical
witnesses. The orthogonal reverse residual
h_perp=(h−−rho h+)/sqrt(1−rho²) gives a population-orthonormal
coordinate chart. Target labels for y_a(x)
are a_parallel h+ + a_off h_perp.

Assign the joint normalized coefficient chart

  T=0: a=(3/5,4/5)=(.6,.8), the original 003 mixed teacher;
  T=1: a*=(1/5,√24/5)=(.2,√.96), novel mixture.

Both coordinates are positive, both have population power
a·a=1 and retain the same basis, domain, input distribution,
label-noise law (zero), position action and target family.
This is **one joint coefficient intervention**, not independently
setting two constrained coefficients while holding the other
one fixed. The new mixture increases secondary demand while
weakening initial preferred-direction demand. Both teachers
remain exactly cyclic-equivariant; in the h+, h− expression the
respective pairs of weights are approximately (.735225,.811348)
and (.365616,.993694), positive and unequal. Since each direction's
nonself lag coefficient is distinguished and different from
the common off-neighbor coefficients, the exact coefficient
matrix stabilizer is C_n, not D_n or S_n. Independent witness:
test generator rotation and all other coefficient matrix
permutations at n=8, or a direct directed colored-cycle support
argument. Verify this mathematically/numerically in the
implementation before any acquisition. This does not claim
hard architectural expressivity constraints; we keep the
unrestricted Absolute-position model, with the usual finite
network representability/optimization caveats. Comparing the
two tasks is not an architectural symmetry intervention.

Other assigned atoms are fixed at the actual 003 plus-cue
profile: full visibility, sequence length8,width32, heads4,
layers2, inner64, ring relative bias, Absolute positional values,
the same norm/residual/FFN and scalar readout, plus signed lag1
initial relative bias beta1.5 all heads/layers; same data
generator, S_n whole-orbit partition, input law, zero label
noise, AdamW (.003,.9,.99,1e-8,.01), matrix-decay mask, batch32,
128 updates/4096 fresh base orbits, checkpoints 0,256,1024,4096
fresh examples. No hyperparameter search, data resampling for
outcomes, LR changes or selected extension. Assignment-level
initialization and minibatch content/order are common within
each paired original-vs-novel arm; only the training labels
generated from a change. New seed blocks must be independently
drawn, not the existing 003 seed blocks. Target coefficients
are never model inputs, so at t=0 outputs and component
projections on a paired same panel are exactly identical,
while MSE to different labels need not be equal.

## 3. Physical and candidate response graphs

The physical time-unrolled graph keeps coefficient chart,
individual coefficient coordinates, immutable basis, target map,
teacher label, input law (and derived covariance), ordered
data/seed and label noise separate. Target chart determines both
component coefficients and label map; it is assigned, not inferred
from model output. At each training step, teacher label and
ordinary predicted output determine gradient with actual forward
tape and optimizer moments. Named parameter groups (Q/K/V/O,
relative bias, position/embedding, normalization, FFN, readout)
are the same atomic tuple as Model4; the joint learning state
has a deterministic update rule, separate optimizer/control
nodes and time index. Target coefficient intervention changes
the subsequent trajectory, not initial weights or training
input stream. Independent evaluator sees captured model and
fixed new panel only; raw inner products m, common Gram G and
valid coefficient vector c=G⁻¹m do not feed learning. No
historical new coefficient measurement is invented.
The graph files make these staged semantics explicit.

There are two distinct *candidate response-model* graphs over
mean summary predictions, not claims that a scalar measured
coefficient is a cause:

- Linear component gain: initial predicted mean coordinate and
  respective teacher demand → predicted coordinate response,
  shared developmental gain parameters at each budget. No
  assigned along-progression mechanism in its off response.
- Along-formation-gated gain: same predicted along response;
  its predicted change defines a **model-derived formation
  progress factor** which modulates the off-coordinate
  response to its own teacher demand. This is a deterministic
  hypothetical dependence of a response law across tasks,
  not an observed along-formation mediator, post-treatment
  adjustment, an intervention do(measured along), or proof
  that one parameter group has that learning mechanism.
  Individual training coadaptation, distinct late layer scores,
  other learned parameter pathways and optimizer dynamics
  remain candidate physical explanations.

The underlying physical Transformer graph is identical between
the two laws. The prediction graph's edge from predicted
along-progress factor to predicted off gain is a **declared
response-law difference**, not an empirical discovery of a
physical arrow's presence/absence. General cross-coordinate
coupling and other signed/nonmonotone response laws remain open.

## 4. Fitted development model and out-of-support predictions

Let z=(c_parallel,c_off)=(c_forward,c_perp) for the plus cue.
This basis is orthonormal in the population law; finite panel
coefficients always use the actual measured empirical Gram.
Here z(t) denotes the *mean response coordinate*, not a
realization or an exact population estimate. Using only the
published rounded plus-cue means in 003's **OBSERVED.md,
Mean learning trajectories**, the frozen development table is

| Fresh examples | z_parallel | z_off |
|---:|---:|---:|
| 0 | -.04308 | .01163 |
| 256 | .06825 | .00288 |
| 1024 | .19284 | .00677 |
| 4096 | .50275 | .16344 |

Treat those displayed decimal values as the actual fixed input
to this exploratory fit, not undisclosed higher-precision data or
a likelihood. They summarize four old independent seed blocks.
No other target coefficient setting at this exact plus-cue
profile has been measured. Initial mean z0=(-.04308,.01163)
is a developmental estimate, not the initialization of every
new training seed. The two competing deterministic mean
response laws are

  g_k(t) = (z_dev,k(t) - z0,k) / (a_dev,k - z0,k),

  z_lin,k(t,a) = z0,k + g_k(t) (a_k - z0,k),

  r(a) = abs(a_parallel - z0,parallel) /
         abs(a_dev,parallel - z0,parallel),

  z_gate,parallel(t,a) = z_lin,parallel(t,a),
  z_gate,off(t,a) = z0,off + g_off(t) (a_off-z0,off) r(a).

These are fixed, dimensionless signed empirical progress gains.
They are **not** SGD identities, eigenvalues, posterior means
from a calibrated statistical model or bounded learning
probabilities. The gate is one hypothesized proportional
reduction of off-gain with along-formation demand: r is the
ratio of predicted along-progress magnitudes in the two tasks
when the same nonzero g_parallel(t) applies. At t=0 both
models return z0, not an undefined 0/0. Negative early off
gains are retained, not clamped; this is a trajectory fit
with an endpoint emphasis, not universally monotone learning.
Both laws fit the entire old mean table by construction
(r(a_dev)=1); their agreement in-sample cannot discriminate them.
They are not a claim of truth outside the one new normalized
mixture. The computed ratio r(a*)=.3779934.

The following numbers were computed from the fixed rounded
inputs; display is rounded to five decimal places, while any
future exact source forecast uses the specified decimal input
bits and declared sqrt expression, not a refit on new outcomes.

| Fresh examples | g_along | g_off | predicted new along (both) | linear new off | gated new off | linear Δoff | gated Δoff |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.00000 | 0.00000 | -0.04308 | 0.01163 | 0.01163 | 0.00000 | 0.00000 |
| 256 | 0.17312 | -0.01110 | -0.00100 | 0.00088 | 0.00757 | -0.00200 | 0.00469 |
| 1024 | 0.36686 | -0.00616 | 0.04610 | 0.00566 | 0.00937 | -0.00111 | 0.00260 |
| 4096 | 0.84877 | 0.19256 | 0.16324 | 0.19806 | 0.08210 | 0.03462 | -0.08134 |

At primary endpoint 4096:

- Linear independent-gain response predicts z(a*) ≈ (.16324,.19806).
  The off-coordinate intervention contrast new minus old is
  **+.03462**.
- Along-progress-gated response predicts z(a*) ≈ (.16324,.08210).
  The same intervention contrast is **−.08134**.
- Both predict a substantial reduction of the along coordinate
  (−.33951); the endpoint off contrast differs by .11596
  normalized-target coordinate units, opposite sign.
  Early off changes are tiny and opposite in this fit, but
  256/1024 are exploratory trajectory checks, not primary
  discrimination tests. Do not select the best-looking checkpoint.

This is a numerical causal prediction for a previously unmeasured
teacher intervention in the same model family and input law, *new
training seeds*. It is not a forecast of eventual language quality
or learning at arbitrary teacher coefficients. No point MSE
forecast is supplied because the two-dimensional projection
does not determine the learned function outside the two modes.
For a supported finite Gram G, exact least-squares orthogonality
gives token MSE

  ||f-y_a||²_panel = (c-a)^T G (c-a) + ||f-Hc||²_panel,

and the first term is a conditional projection lower bound,
not the actual MSE or a hard network floor. If G=I and the
predicted novel mean vectors were exact population vectors,
the illustrative squared-coordinate errors are .61246 (linear)
and .80721 (gated) versus .41467 for the old developmental
mean. These are conditional algebraic error lower bounds for
the stated coefficient vectors, not extrapolated empirical
risk or measured error for the future seed portfolio. The
actual G and residual term are measured; a new finite panel
G is not assumed identity, and a poor gate gives no coefficient
or fabricated lower bound. Keep raw M,N and unsupported status
without imputation.

## 5. Identification and lack of prior target support

Primary query for training budget t=128 updates is

  Delta_off = E_U,X [c_off(W_t(do(T=1)), X)
                     -c_off(W_t(do(T=0)), X)],

where U denotes independently drawn original-unit named training
seed streams and X the independent evaluation panel sampling
law, restricted to the registered supported Gram response. In
implementation retain every planned unit and all raw data on
measurement failure; only complete paired supported coefficients
are numerical readouts and the incomplete contrast remains
explicitly unresolved. Do not treat this as identification of
a selected population conditioned on good outcome.

The assigned normalized chart T precedes labels and subsequent
training state. Its values are assigned in a paired design
with identical seed/input stream within block; no incoming
confounding edge to assigned T. Under specified stable
training/evaluation semantics, no interference and both
supported intervention arms within the target population, the
interventional means are the direct assigned-arm means
with the same block distribution (g-formula via known assigned
support, paired estimate). One can later derive a graph-only
symbolic estimand for do(T) on the declared scoped projection;
that result is not mathematical identification of a continuous
numerical effect without the actual measurements. We never
condition on learned along mode or attention to get a total
teacher effect.

At development time T=1 has **zero measured support**
for this exact plus-cue profile. Two distinct response
laws above imply identical observed T=0 means and different
T=1 means, even with no latent assignment confounding.
This is the constructive missing-support obstruction, not
a graph hedge. Adjustment or do-calculus by itself cannot
supply the new numerical response; the explicit cross-target
response-law restriction supplies the forecast. The novel
randomized paired acquisition is an actual intervention
covering both target values and can estimate the total
effect, while testing the two extrapolations independently
of their development fit. This is not a causal demonstration
that measured c_parallel mediates target effects on c_off.
The same input and optimizer mechanism may induce a latent
shared representation/optimization bottleneck; a causal
mediation claim would require separately meaningful
interventions and assumptions.

## 6. One bounded fresh training acquisition (proposal only)

Four independently drawn fresh seed blocks, matched original
and novel teacher arms, 8 actual CPU training runs total.
Within each block share the exact model initialization,
plus cue, data seed/content order, update schedule, and new
evaluation panel. Randomize paired run order prospectively on
owner-assigned independent order stream; no model-driven
selection or retuning. Initial predictions at t=0 and the
finite empirical Gram agree exactly between arms on the common
panel by deterministic input/initialization and task-independent
basis. Teacher inputs and evaluation labels are separate
from training initialization. Verify both mathematical
teacher coefficient identities, independent generator/scorer
parity and actual same-data/init/work accounting. Both targets
have the same normalized population power; changes in
finite-panel target power may be measured, not normalized
away, because empirical G need not be identity. Preserve
exact TSCP historical teacher encoding; introduce a distinct
typed new-target representation with independently tested
oracle and no silent reinterpretation of old TSCP2.

Use one fresh independently generated private owner panel of
512 whole input orbits per fresh seed block, shared by its
two arms and all checkpoints, no redraw. Whole input orbit
split structurally separates Training bucket. Old protected
Discovery and Sealed ranges must remain untouched. Propose
protected owner evaluation in the independent Development
bucket 192–223, typed separately from public development and
previous protected Discovery, with audited public calibration
exclusion keys and exact prior 004b owner-committed Development
panel keys excluded in trusted custody. This avoids
reconstructing hidden earlier Discovery or Sealed panels.
New panels mutually orbit-disjoint. If complete exclusion
witness cannot be established, stop for review rather than
weakening the scope, reconstructing hidden old panel data or
silently using sealed data. A protected Development profile
requires explicit runtime/measurement scope implementation,
not misuse of the existing PublicDevelopment label. Parent
normal quantitative acquisition is appropriate for genuinely
fresh training units here, unlike the derived 004b measurement.
Both new model trajectory and raw f64 evaluation receipts are
actual new evidence. No actual authority is implied by
writing a candidate; prospective plans, exact forecasts,
review and source pin must be durably committed first.

Fixed cap: 8 local CPU training runs, each 128 full updates
×32 fresh examples=4096 base orbits, 32,768 training tokens,
573,571,072 leading forward and 1,147,142,144 leading backward
MACs at the current dense kernel accounting. Total 32,768
training examples, 262,144 training tokens and
4,588,568,576 forward / 9,177,137,152 backward leading MACs.
Each separately admitted evaluator scores 4 registered
checkpoints ×512=2048 examples; total 16,384 evaluator
sequence forwards and 131,072 evaluation tokens, plus
independent validation. Proposed 120s per worker and 30s per
evaluator, ≤960s worker and ≤240s evaluator hard aggregate
caps, no retry/replacement/extension, no extra task/seed/arm,
no GPU, paid/external compute or data. No conditional stopping
based on accuracy. Parent normal admission rejects unreviewed
plan; host consumes one exact grant per assignment. A failed
or unresolved arm remains terminal with raw capture and missing
scored contrast; no ordinary fixed-n p-value or substitute run.

## 7. Prospective quantitative forecast regions and discrepancy rule

Primary statistic: paired Delta_off(4096) for the four independent
fresh blocks, arithmetic mean over complete planned paired
blocks, with explicit missingness; no imputed failed arm.
Report each block's old/new c_forward,c_perp (actual finite Gram),
raw inner, Gram, MSE and work, signed paired along/off contrasts
and descriptive between-block spread. No treating checkpoints,
tokens or two arms as independent training replications.
All four complete blocks are required for the proposed repeated
pattern assessment; missing blocks are reported unresolved,
not dropped to claim success.

Freeze deterministic mean point forecasts and practical regions
before outcomes (rounded bounds below are exact decimal thresholds
for region comparison). The regions are developmental scientific
decision tolerances, not uncertainty intervals, support of a
sampling distribution or fitted priors:

| Law | Predicted novel endpoint off | Predicted paired mean Δoff | Primary expected region |
|---|---:|---:|---|
| independent gain | .19806 | +.03462 | [.00962,.05962] |
| along-progress-gated | .08210 | −.08134 | [−.10634,−.05634] |
| open / interaction / alternative | unsupported | unsupported | no marginal probability or artificial weight |

The regions use a .025 practical mean coefficient-contrast
tolerance, grounded in 004b's development-scale distinction
and fixed now; they do not represent confidence or predictive
probability. A practical directional change additionally
requires mean Delta_off ≥+.02 (independent gain) or ≤−.02
(gated), and at least three of the four paired block contrasts
have that predicted sign (positive or negative respectively).
Thus a small effect in the linear tolerance band but <.02
would be directional-consistent yet scientifically inconclusive,
not a strong positive result. No matching observed sign
alone makes the fitted law true. Absolute novel endpoint
mean off forecast should also be within .05 of the model point
(.14806–.24806 linear; .03210–.13210 gated); the guard checks
that a difference could not look right only because old and
new means both drifted. Early projections are recorded with
their exact table predictions and no additional primary tests.

Both laws predict the same along response; use predeclared
secondary mean tolerances: old along .50275±.05, old off
.16344±.05 (development-context replication), novel along
.16324±.05, paired Delta_along −.33951±.06. A matched t=0
identity across arms is a correctness gate rather than a
scientific fit. A changed input law, target implementation,
partition, teacher or initialization mismatch is an
invalid/unsupported acquisition, not disagreement with a law.
A scientifically valid old-control or along-response
discrepancy is recorded as **transport failure of the common
response model**; do not silently recalibrate g or z0 on
the new observed control. The primary numerical paired
effect remains reported even if those context checks disagree,
but assigning the specific fitted-law explanation becomes
unresolved. Check all complete measurement/identity gates;
valid directional mean/point/replication guards and repeated
block signs together support the corresponding bounded
law region, not statistical proof. If neither fitted region
holds, or control/context changes materially, report the actual
deviation and retain both rivals and unknown alternatives.
One law being inconsistent does not establish sole mediation
or exhaustiveness. No retrospective graph probabilities.

The two models' earlier gain fits have no calibrated noise
distribution, likelihood, cross-model prior or independently
supported parametric population generalization. Record
qualitative regions and deterministic point forecasts with
their source/rounding provenance; do not turn forecast
errors or correlated component measurements into independent
likelihood terms. A future Bayesian comparison may learn
joint seed-block variation on independent experiments with
a reviewed likelihood and prior sensitivity, but must not
retroactively label existing qualitative 000–004b evidence
as a calibrated posterior. This experiment supplies a fresh
causal target contrast and can expose a substantive miss in
the current response model.

## 8. Scientific alternatives and decision

The missing-corner alternative from 004b holds early layer1
scores fixed, combines early/late layer2 score tensors with
early/late distinct non-score tuple, and predicts the missing
state-intervention corner under a falsifiable pointwise modular
additivity law. That is a useful diagnostic of *execution
dependence* versus non-score context in already-trained
states, with explicit missing-support obstruction, but it
would not directly test the teacher-response law on new
training seeds. Keep its exact proposal separately, with no
scheduled stage advance or implicit owner grant.

A different *training-time* mechanism question would manipulate
the number of optimizer updates independently of base example
exposure (changed batch/step schedule) or freeze selected
parameter updates after an identical checkpoint. Those
interventions can isolate some optimization mechanism rather
than an execution-state transplant, but change gradient
coadaptation and may answer different questions than the
teacher-coefficient transport. No reason to multiply
interventions before seeing the current outcome. If one
response-law forecast survives, a subsequent falsifiable
mechanism question may distinguish learned score vs value
pathways; if neither survives, the discrepancy gives a
reason to invent a more general target-response model,
new atomic variables or altered training conditions.
No predetermined sequence.

**Decision:** propose one teacher-composition intervention
with four fresh paired CPU seed blocks (eight training runs),
fixed exact gain fits and two opposite prospective numerical
predictions, for root/user review. No execution, ownership
archive access, model/measurement code changes, proof query
or new posterior assigned during proposal. The existing
004b and earlier reports remain immutable scientific history.

### Graph declarations and scope check

The candidate includes the physical coarse training projection
(graph-target-training.admg, 54 nodes/79 directed edges) with the
exact typed per-step parameter/moment update semantics supplied by
Model4's graph-train-step.admg; a smaller assigned-target effect
projection (graph-target-effect.admg, 20/31); the two mean response
law DAGs (graph-independent-gain-response.admg, 16/20;
graph-formation-gated-response.admg, 21/32); and the retained
unselected missing-corner graph and standalone alternate proposal.
These are structural declarations with distinct scopes, not a
verified latent projection merely because coarse variables are
contracted. The physical query keeps chart upstream of the teacher,
seed/data/optimizer upstream of learned state, and independent
panel/Gram upstream of coefficient measurement. The response graphs
encode deterministic prediction dependencies, not learned physical
edge inclusion. Their structural declarations were checked for unique
vertices, valid endpoints, no duplicate arrows and acyclicity only.
No symbolic ID execution, numerical causal inference or Lean proof
is claimed by this document.
