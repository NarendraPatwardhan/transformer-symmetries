# Model 6 candidate: teacher-chart triangle

This is one prospective query in the
[global Transformer causal model](../GLOBAL_TRANSFORMER_CAUSAL_MODEL.md),
not a separate research inquiry or an architecture grid. No actual
owner panel, scientific plan admission, or training outcome has been
created here. The reason for this candidate is Model5's specific
[observed discrepancy](../../revision-005-candidate/OBSERVED.md),
not the availability of a new architecture operator.

## 1. Why one off-unit-sphere point is informative

In Model5, moving on the normalized teacher chart from
(a,b)=(.6,.8) to (.2,sqrt(.96)) increased secondary demand b, but
decreased learned off response by -.054846719 (4/4 paired negative
differences). The independent gain law predicted the wrong sign;
the formation-gated law predicted the right sign but missed its
precommitted numerical region by .001493281. Neither fitted law
passed. Model6 keeps this result and its failed forecasts intact.

A response surface f(a,b) is not identified off the unit circle
from normalized chart rotations. For any κ, f and
f+κ(a²+b²−1) agree on the entire observed manifold and can
have different normal derivatives. It is not possible to infer
from those observations alone that lowering a caused less
acquisition of b, because a and b varied jointly. There is also
no zero-amplitude endpoint observation; initial model output
at update 0 is not a trained endpoint with zero labels.

Choose exactly one new chart, F, with two simultaneous comparisons
to existing chart types. Let s=sqrt(2/3). Use the same n8 two-channel
input law and the historical population-orthonormal h+,h_perp basis.

| Assigned chart | Exact coefficients (a,b) | Population target power | Interpretation |
|---|---|---:|---|
| O, old | (3/5,4/5) | 1 | Original reference |
| N, normalized novel | (1/5,sqrt(24)/5) | 1 | Same novel chart as Model5 |
| F, fixed secondary / radial | (sqrt(2/3)/5,4/5) | 2/3 | Same off demand as O, same direction as N, lower amplitude |

In exact real arithmetic F=sN, but its secondary coordinate is
represented explicitly as 4/5 instead of floating-point
sqrt(.96)*sqrt(2/3). Its native f32 coefficient representations
are a bits 0x3e2737f0 (.1632993221), b bits 0x3f4ccccd
(.8000000119). The independent oracle computes the radical
and coefficient law in f64. The canonical fourth checkpoint
profile stores exact chart coefficient bits. The labels are **not**
renormalized, and the loss/optimizer scale is not rescaled. Both
F and N have exactly the same nontrivial cyclic stabilizer and
normalized target direction; all three have the same h feature
identity, input law and dependency footprint. The global dense
architecture has unchanged information access.

## 2. Causal query and identification scope

TeacherChart is an assigned categorical declaration with exact
support {O,N,F}, not independently settable arbitrary scalar
coefficients. The global task module expands that identity to
Amplitude and Angle, then to typed CoeffParallel/CoeffOff and
actual label map. TargetPower is a derived mathematical view.
The physical learning path runs through labels, loss/gradient
and the native time-unrolled optimizer/parameter state of Models
4 and 6. The actual amplitude changes gradient scale, Adam moments
and possibly learned representations; it is not an exogenous
hold-fixed nuisance. The coarse assigned-query graph
`graph-target-effect.admg` and physical projection
`graph-target-training.admg` preserve the prior atomic
identity and evaluation separation. The two candidate response
graphs are explicit forecast-law dependencies, not learned
native mediators or edge inclusion probabilities.

Let C_off(X,b,k) and C_along(X,b,k) be the actual empirical
Gram-resolved coefficient in chart X, fresh independent block b,
at the fixed fresh-example count k. Define paired total contrasts:

- Primary D_FO = C_off(F)−C_off(O). Same **target** off coefficient
  .8, lower along demand and smaller target power. This tests
  whether observed acquisition can differ at fixed off demand.
  It is not a pure partial derivative or an identified natural
  mediated effect of the measured along coefficient.
- Recurrence/context D_NO = C_off(N)−C_off(O), the prior Model5
  intervention on newly assigned matched blocks.
- Radial D_FN = C_off(F)−C_off(N). The teacher direction remains
  fixed, the entire label is scaled by s; this is the total
  assigned scale effect under the unchanged objective and
  optimizer, not a pure effect of a learned representation.

With all three support points, assigned intervention, consistency,
no interference, shared independent block law and correct
evaluation, a population pairwise contrast is identifiable from
actual randomized within-block assignments in this protocol.
The graph-only parent queries
P(OffCoeff|do(TeacherChart)), P(AlongCoeff|do(TeacherChart)),
P(Y|do(TeacherChart)) yield finite symbolic unchecked estimands;
they do not quantify unknown continuous response, transport
outside valid support, or constitute Lean proof of empirical
effects. The triangle does not identify a general (a,b) surface.
No causal claim is made for alternative architecture, mask,
optimizer, input law, width, time horizon or real language data.

## 3. Frozen point references and discriminating regions

Use the published Model5 rounded means as exact development
inputs, not new fitted outcomes. At 4096 examples:
m_O=.158981, m_N=.104134, c_init=-.000813 (pooled historical
zero-update off coefficient). The two live mean response
hypotheses both interpolate the O/N reference anchors and
differ on the new F ray:

- **Ray-invariant increment:** same learned progress at given
  target direction despite radial scale. F=c_init+(N−c_init).
- **Ray-linear increment:** learned progress scales by s when
  target direction is held fixed. F=c_init+s(N−c_init).

On each freshly matched block, the proper diagnostic residuals
use that block's shared zero-step projection c0:
R_eta=(C_F−c0)−s^eta(C_N−c0), eta∈{0,1}.
R0=C_F−C_N. R1 is a descriptive continuously weighted contrast
computed from the actual typed paired readouts, not an integer
linear contrast or additional independent observation in the
parent. Do not equate c0 with the unknown zero-amplitude
trained endpoint. These are hypotheses over off-coordinate
increments only. No F along point forecast is supplied.

| Mean-response reference | F off prediction | F−O | F−N | Epistemic status |
|---|---:|---:|---:|---|
| Ray-invariant increment | .104134 | -.054847 | .000000 | Live conditional point law |
| Ray-linear increment | .084875866679 | -.074105133321 | -.019258133321 | Live conditional point law |
| Linear endpoint zero-intercept | .085025 (approx.) | -.073956 | -.019109 | Sensitivity only, not a zero-amplitude observation |
| Historical independent gain | .16344 | 0 relative to its own historical O anchor | not refitted | Failed Model5 law, preserved |
| Historical proportional formation gate | .060349 (approx.) | reference only | reference only | Failed quantitative guard in Model5, not a validated rival |
| Illustrative two-point power interpolation | .075567507293 | -.083413492707 | -.028566492707 | Unvalidated fit, not independent evidence |
| Unknown interaction | unsupported | unsupported | unsupported | Active open-world alternative |

For the illustrative fit, p=.567227023908 from the two
developmental endpoint increments after dividing by b and
using the ratio of a. Its F prediction is
c_init+(m_N−c_init)s^(1+p). It is a fitted comparison rather
than an independently supported mechanistic law. The older
independent and proportional formation references retain their
own historical parameters; they are not silently refit to
new anchors. No likelihood, prior model mass, numeric EIG,
calibrated acceptance interval, or mandatory choice between
ray laws is justified.

The scientific main contrast is material negative D_FO:
mean below -.02 and at least 5/6 independent paired differences
negative. This threshold is a practical normalized-target
coefficient scale, not a confidence interval. A small or
heterogeneous effect remains unresolved; a positive result
is an actual discrepancy. D_NO recurrence uses mean below
-.02 and at least 5/6 negative as a scope/context guide,
not a criterion for discarding data. Report D_FN and R_eta
with all complete block values, descriptive mean and spread;
there is no forced radial winner or invented numerical
acceptance band. Parent forecast block-level signs for both
live laws concern D_FO and D_NO; only ray-linear has a negative
D_FN prediction. For ray-invariant D_FN=0 is a **mean** point,
not an assertion every block is exactly zero; individual
block magnitude/distribution is unsupported. Unsupported
coordinates remain explicitly unsupported.

## 4. Controls, gates and bounded actual candidate scope

Proposed **six fresh independent matched blocks** (eighteen
small CPU training runs), not a global factorial schedule.
Within a block O/N/F share exact named parameter draws, data
stream/order, optimizer, cue and panel. All use n8, width32,
heads4, two all-global layers, FFN64, unrestricted absolute
position values, Ring score relation, signed +1 lag 1.5 cue,
AdamW (.003,.9,.99,1e-8,.01), batch32 and 128 updates using
4096 fresh base orbits. Checkpoints 0,256,1024,4096 unique
examples (steps 0,8,32,128). Fresh fixed independent seed
blocks/order stream are selected before outcomes by the typed
candidate source, never based on measured scores. One new
protected 512-example Development panel per block is shared
across the three arms, mutually disjoint and disjoint from
previous public calibration (128 keys), Model4b (2048 keys),
and actual Model5 (2048 keys): 4224 exact prior keys. Training,
earlier protected Discovery and sealed verification partitions
are structurally disjoint. Only trusted owner code may inspect
previous exact Development input witnesses; no prior hidden
Discovery panel is regenerated, no panel/seed is disclosed to
the proposer, no panel is redrawn on collision.

Measurement correctness:
- Paired zero-step predictions, raw inners, prediction power,
  directional marker and empirical Gram identical across charts,
  not necessarily equal own-label loss.
- Spectrum of actual finite-panel Gram in [.5,1.5] for a resolved
  coefficient. Preserve raw readouts when unresolved; do not
  set coefficients to zero. Actual target power equals a^T G a
  and, when resolved, measured own-label MSE is projection error
  (c−a)^T G(c−a) plus residual power, within declared numerical
  tolerance. F labels retain power2/3 in population, not unit
  target power. No F positivity/competence guard that would
  discard a genuine reduction in off acquisition.
- Inherited Model5 context guards: mean O along [.45275,.55275],
  O off [.11344,.21344], N along [.11324,.21324], D_NO along
  [-.39951,-.27951]. Recurrence misses are retained as actual
  effect/outcomes but limit interpretation of transported
  point laws. They are not replacement/stop criteria conditioned
  on favorable data.

Every arm reports along/off Gram coordinates, raw inner/Gram
and target/prediction powers, own-label risk/decomposition,
directional selectivity and all actual work counters at the four
fixed checkpoints. Earlier trajectories diagnose changes but
do not let us select a better-looking endpoint. Parent signed
contrast vectors and descriptive summaries preserve matched
block scope; the evaluator raw capture remains independent.

Actual proposed resource ceiling: 18×128=2304 updates,
18×4096=73,728 arm-orbit exposures, 589,824 training tokens,
10,324,279,296 forward and 20,648,558,592 backward leading MACs;
18×4×512=36,864 evaluation sequences, 294,912 token rows,
plus independent receipt/replay overhead. Each worker cap120s,
evaluator cap30s; aggregate caps2160s/540s, not estimated
timing promises. No GPUs, paid compute, external data, replacement,
retry, scientific extension, mask training or held-out confirmation
in this acquisition. The exact plan/forecast, source identity,
parent reviewed registry and all admitted zero-outcome records
must be preserved and independently verified before actual launch.
Crash/unknown intent is a consumed state; no rerunning a trial
whose effects are ambiguous.

## 5. Relation to the global inquiry

The broader architecture model remains intact. This candidate
investigates one missing direction in teacher/optimizer response
support, directly prompted by Model5's joint-chart contradiction.
Architecture × task, focal support, head roles, normalization,
FFN, update law, resources and transfer remain distinct valid
causal-query families in the same model, not arms automatically
scheduled here. A result may motivate a scale-controlled
optimization mechanism, an architectural intervention, a different
task response law, or unresolved broader uncertainty. It cannot
establish a sole latent formation mechanism by regressing on
learned along. Model revision must preserve all old observations,
new failures and prospective discrepancy, with no numerical
posterior fabricated from qualitative signs.

**Status:** exact candidate source and public correctness are
prepared for operational review. No owner preparation, actual
seed draw, parent admission or scientific run is part of this
document. Public prospective disclosure and exact root-verified
source/plan backups must precede any outcomes.


### Public symbolic query witness

The actual pinned parent graph-only CLI was run against the exact
23-node/37-arrow target-effect graph for the three scoped queries.
All outputs were `UncheckedEstimand` in the finite-symbolic profile:

| Outcome under do(TeacherChart) | Reported status |
|---|---|
| OffCoeff | UncheckedEstimand |
| AlongCoeff | UncheckedEstimand |
| Y | UncheckedEstimand |

Raw machine graph outputs and hash identifiers are withheld in this public
release; the query statuses are retained, and are not computed continuous
effects. The 57-node/85-arrow training projection
and both small response-law graphs are separately scoped.
