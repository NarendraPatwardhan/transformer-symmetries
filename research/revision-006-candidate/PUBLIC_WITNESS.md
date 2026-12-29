# Model 6 public mathematical and frozen-state witnesses

## Structural and implementation gates

The independent oracle in the public source checks exact global/circular
radius-one masks, Boolean reach, first arrival and integer path counts.
The respective GG/GL/LG/LL allowed-pair counts are 128/88/88/48 per head.
GL and LG both have all 64 reachable pairs, exactly 3 ordinary paths per
pair, equal colored residual path count 4J+W+I, but different arrival
layers. Under the original iid mixed teacher law, LL's missing offsets
3,4,5 yield conditional-information floors .170849 (old) and .131980
(novel); both hybrids have floor 0. Conditional expectation and finite
Rademacher resampling verify the actual coefficient law, not a measured
training loss. The raw lag-target floor independently switches between
0 and 1 according to whether the lag is reachable. These are population
information bounds, not actual finite-network attainability.

The native trainer's new `AttentionSupport` is separate from the ring
relation used for score categories and from absolute position values.
Its mask is applied prior to softmax normalization. The handwritten
backward omits forbidden-key value, query/key and score-bias
contributions. Independent f64 forward and finite-difference gradient
witnesses check both hybrid and LL implementations. Forbidden scores
have exact +0 probability; inaccessible ring bias slots have zero data
gradient. Altering a forbidden finite bias or resampling all input
sites 3/4/5 relative to output 0 leaves the LL prediction bit-identical.
Explicit all-global support preserves the historical dense forward and
gradient bit patterns. Historical checkpoint tests remain unchanged.
The window mask is circulant; absolute site embeddings can still break
rotation equivariance, as an explicit public counterexample verifies.

Flat base scores with one signed lag bias β=1.5 give cue mass
e^β/(e^β+k−1): .6914 local k=3 and .3903 global k=8 (rounding).
Actual native QK scores need not be flat. The raw amplitude is the
same across schedules, and local/global normalized concentration is
part of the order bundle, not a nuisance to adjust away. Setting
different β to equalize flat masses would be a different intervention.

## Frozen first-step derivative discriminator

No optimizer update, Training object, actual scientific assignment or
owner data was used. The `//trainer:attention_witness` public binary
constructs four fixed public initialization/batch/development-panel
fixtures and applies the two old-teacher architecture order declarations.
It calculates an algebraic proposed AdamW first update vector without
mutating model state. This is a local mathematical predictor, not
observed learning.

For frozen predictions f and target basis H, the native squared-loss
data gradient is affine in a:
g(a*)−g(a)=−2 J^T H(a*−a)/N.
This identity is tested by subtracting gradients from independent
synthetic label differences and zero labels at the same state. The
actual AdamW proposed update Δθ is nonlinear in g, and includes the
named decoupled weight-decay mask. The Gram coordinate
c_k=e_k^T G^-1 H_E^T f_E/N_E has gradient
J_E^T H_E G^-1 e_k/N_E. We independently compute it using
(g_E(−w_k)−g_E(+w_k))/4, where w_k=H_E G^-1 e_k; this requires no
autodiff or full Jacobian. D c_k[Δθ] is the local derivative
forecast. A central perturbation θ±εΔθ at ε=1/8,1/16 confirms
the derivative, without an actual one-step optimizer transition.

| Public fixture | GL old along derivative | LG old along derivative | LG−GL along | GL old off derivative | LG old off derivative | LG−GL off |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | .146830 | .189231 | +.042402 | .053696 | .008733 | -.044963 |
| 1 | .016601 | .025090 | +.008489 | -.014784 | .062360 | +.077144 |
| 2 | .043779 | .058142 | +.014363 | .038996 | -.052211 | -.091207 |
| 3 | -.025699 | .070473 | +.096172 | .014217 | .006980 | -.007237 |

Max affine-gradient difference was 1.192e−6; max central derivative
difference at ε=1/16 was 3.023e−4. The novel-chart off derivatives
also have heterogeneous LG−GL signs (−.044031,+.080542,−.092400,
−.009363). These are public correctness/diagnostic quantities, not
a fresh scientific sample or an endpoint confidence interval.
Although along derivatives were positive on all four public fixtures,
the actual off-coordinate schedule contrast is heterogeneous in
sign and size, and a local derivative cannot be accumulated along
an unobserved trajectory. A one-step finite comparison with new
paired blocks could validate the individual pre-step predictions;
it would not establish a general endpoint learning law.

**Decision:** do not spend a training budget merely comparing old
teacher GL and LG without a meaningful discriminator. An
optional query changes whether a routing address must be locally
composed before or after a global payload retrieval. See QUERY_OPTIONS.md.
No old-teacher architecture training was performed.

## Symbolic-query status

The pinned parent graph-only command, on the declared public projection,
returned unchecked finite-symbolic estimands. Raw machine output and its
hash identifiers are withheld in this public release. The queries and their
reported conditional statuses remain available:

| Query graph | Outcome | Intervention | Status |
|---|---|---|---|
| graph-schedule-effect | OffCoeff | AssignedOrder | Unchecked estimand |
| graph-schedule-effect | AlongCoeff | AssignedOrder | Unchecked estimand |
| graph-schedule-effect | Risk | AssignedOrder | Unchecked estimand |
| graph-schedule-task-effect | RouteCoeff | AssignedOrder,AddressRule | Unchecked estimand |
| graph-schedule-task-effect | AverageCoeff | AssignedOrder,AddressRule | Unchecked estimand |
| graph-schedule-task-effect | Risk | AssignedOrder,AddressRule | Unchecked estimand |

The joint assignment query supplies a symbolic expression, not a
numerical interaction effect or Lean certificate. An
contrast requires actual support of all four schedule × task arms.
No probabilities over the competing learning explanations have
been assigned.

