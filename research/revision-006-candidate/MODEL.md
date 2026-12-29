# Model 6: architectural communication, feature preparation and learned address composition

This is a candidate revision, not an acquired result, a selected experiment
outcome or a graph learned as truth. It extends the existing atomic model,
rather than treating a family of architecture names as causal treatment
labels. Read the independent design review
[ATTENTION_PATHS_AND_CAUSAL_LEARNING.md](ATTENTION_PATHS_AND_CAUSAL_LEARNING.md)
for mathematical derivations, literature and transport limitations.
The Model 5 observed secondary-response discrepancy remains immutable.
The public-only implementation in this revision deliberately cannot
serialize or admit masked Training states yet.

## 1. Three different representations

| Representation | Type and semantics | This revision |
|---|---|---|
| Communication graph | Boolean static resource-independent admitted-token relation by layer/head; optional explicitly colored paths | Global and circular window; T_l includes residual/other cross-token dependencies; not a posterior |
| Physical learning SCM | Typed, ordered program mechanisms and exogenous draws, with state_t → state_(t+1) | Architecture order, task address rule, and exact same initialization/data/optimizer schedule for paired interventions |
| Explanatory model portfolio | Falsifiable compressed prediction laws | Reach-only, local address preparation, collect-both-then-decode, unknown; not exhaustive and no numerical posterior |

The deterministic reach and information-floor views constrain possible
functions. They do not cause the gradient of the native code. Effective
attention distance, cue mass, sign-conditioned routing and representation
rank are measured descendants, not independently assigned treatments.
A graph over actual training histories is distinct from a graph of
explanatory latent learning laws. No historical 000–005 value is copied
into an unmeasured variable.

## 2. Expanded typed registry

The following slots extend the atomic registry of Model 4. Every list
entry is a separate typed variable or contract; the new graphs are staged
projections, not a purported complete DAG flattened into a diagram.

| Module | Assigned / exogenous primitives | Deterministic mechanisms; measured views and unresolved extensions |
|---|---|---|
| Geometry | site domain, length, boundary wrap/clip/pad, input and output group action | distance, lag orientation, exact permutation stabilizer, cross-token path expansion |
| Teacher | address rule, remote payload lag, coefficient chart or target definition, label-noise law, readout locations | teacher map, task-specific orthogonal basis, dependency footprint, population power and conditional variance |
| Input law | sign/payload marginal laws, joint dependence, length mixture, augmentation, sample order and repeat policy | effective observed-input orbit identity, partition, unique-orbit count, conditional input information |
| Static support | per-layer/head recipe, ordered schedule, circular radius, dilation, block/shift, global query sites, global key sites, random-edge seed | exact admitted Boolean mask, row key count, first arrival, integer path count, colored residual count, support and admissible pair work |
| Dynamic support | selected algorithm, selection inputs, gates and budgets | input/state-dependent selected edges, selector ancestors (a rejected candidate may affect a selection), undefined in this static implementation |
| Message resolution | near-exact/far pooling assignment and bins, pooling rule, compression type, value-source map | delivered information and conditional variance after summary, not interchangeable with raw reach |
| Attention score | Q/K/V/O tensor dimensions, norm axes, parameter draw, score transform, temperature, rotary frequencies, relative bias, soft focal distance/learned span | actual content score, effective bias, permitted logits, masked softmax, transformed value delivery, not all mechanisms are implemented |
| Network | depth/width/heads/FFN, positions, residual wires, norm and readout, convolution/memory routes | hidden representations, per-layer recomputation, other cross-token paths; no attention-only reach proof if omitted |
| Initialization | named parameter streams, cue sign/amplitude/lag/head/layer scope | effective initial score mass conditional on mask, row distractor count and content scores; tied raw bias parameters may be inaccessible on local support |
| Optimizer | rate, momentum coefficients, epsilon, weight decay mask, batch, repeat policy and horizon | loss, data gradient, moments, proposed update, actual update, measured coefficient response |
| Resources | assigned example/compute/time policy | logical allowed pairs, executed score/contraction arithmetic, actual time and memory, distinct from each other |
| Evaluation | private panel and partition, independent target/basis contract, perturbation operator, measurement scope | empirical Gram, raw inners, resolved coefficients, average/route skill, risk, per-head mass, sign-conditioned routing and possible future value influence |
| Explanation | candidate law and prior/likelihood if actually justified | prospective query, predicted contrast region, discrepancy, open model/unknown; not edge marginals without whole-model support |

**Focal length** has at least five different meanings: hard radius in
tokens, soft logit distance penalty scale, adaptive span algorithm, measured
attention or perturbation influence distance, and multiscale far-message
resolution. In this revision only static hard support is implemented.
A hard radius removes candidate keys, a temperature or bias reweights
permitted keys, and pooling changes the content available through a
message. A user asking about global/SWA, dilated/SWA, focal or hybrid
attention should not receive these bundled into a single scalar.

## 3. Typed actual instance and exact views

```text
set   Geometry       : Ring(n=8)
set   Schedule       : ordered(Global, Circular(radius=1))
                     | ordered(Circular(radius=1), Global)
set   PositionValues : None or explicitly fixed Absolute (per query scope)
set   ScoreRelation  : Ring
def   M[layer,head]  : Bool[8,8] <- compile(Geometry, Schedule)
def   Reach          : Bool[8,8] <- BooleanLayerProduct(M, residual_wires, tokenwise_readout)
def   Paths          : Integer[8,8] <- integerLayerProduct(M)
def   Arrival        : Option<Layer>[8,8] <- first_nonzero_reach(M)
def   Pairs          : Count <- sum(allowed M entries) // per head
def   Floor          : Power <- conditional_variance(Teacher, InputLaw, Reach, message_resolution)
state Hidden[l]      : TokenFeature <- pointwiseFFN(residual(attention(M[l], Hidden[l-1]), Hidden[l-1]))
state S[t+1]         : TrainState <- AdamW(S[t], gradient(Forward(S[t],M,batch), Teacher(batch)))
obs   Coeff          : R^2 | Unresolved <- GramProjection(frozen_model, independent_panel, TaskBasis)
```

For n8 radius1, W is the circulant self-and-neighbors Boolean mask;
J is all ones. The ordinary integer semiring gives WJ=JW=3J. Counting
separate residual wires gives (I+W)(I+J)=(I+J)(I+W)=4J+W+I.
Both mixed schedules admit all 64 end-to-end source/target pairs,
identical ordinary and colored path multiplicities, and identical
attention work counts 88 per head (64+24). Full-first reaches remote
inputs at layer 1; full-last reaches them at layer 2. Their intermediate
feature composition and local softmax normalization differ. These are
precisely the mechanisms of interest. For two local layers, offsets
0, ±1, ±2 are accessible. Offset 3/4/5 cannot contribute to a tokenwise
output; independent hidden sample features cannot be reconstructed
from absolute positional constants. See the [public witness](PUBLIC_WITNESS.md)
for independently verified old/novel teacher information floors and
mask/gradient invariance.

## 4. Graph declarations and query semantics

- `graph-support.admg` (26 nodes/28 arrows): geometry, mask compilation,
  reach and information-floor views. In the static branch no dynamic
  selector is invoked and message resolution is exact. The general
  conditional-information operator must explicitly include selection
  inputs, pooling and other paths; the simple reach floor is unsupported
  for more general branches without that independent calculation.
- `graph-layer-operator.admg` (26/29): actual local computation, Q/K/V,
  score, permitted logits, normalization, value delivery, residual and
  FFN. RowMass and EffectiveFocus are diagnostic leaf views, not a
  stipulated cause of learning. SoftFocalLength and NearFarResolution
  are unset future mechanisms in the implemented static instance.
- `graph-schedule-effect.admg` (21/31): coarse old-teacher assigned
  schedule total effect, explicitly time-unrolled by the prior Model 4
  per-step graph. This well-formed symbolic query lacks measured schedule support and does not nominate a new
  acquisition because the public gradient diagnostic did not nominate
  a stable off-coordinate sign.
- `graph-local-response.admg` (26/41): same-state affine data gradient,
  proposed nonlinear optimizer vector, independent evaluator derivative
  and finite-step remainder. Actual coefficient change is not a parent
  of the prospective tangent prediction. The frozen public diagnostic
  computes the latter only; actual optimizer update is not executed.
- `graph-schedule-task-effect.admg` (24/42): assigned schedule and task
  address composition, teacher and basis both depend on the assigned
  rule, training and evaluation remain separate; no post-treatment
  adjustment. A possible difference-in-differences would use four paired
  assigned cell effects, not observational conditioning on markers.
  See [QUERY_OPTIONS.md](QUERY_OPTIONS.md).

The actual parent graph-only CLI returned `UncheckedEstimand` for
OffCoeff, AlongCoeff, Risk under AssignedOrder and RouteCoeff, AverageCoeff,
Risk under AssignedOrder,AddressRule. All were finite symbolic unchecked
results, conditional on the declared static graph and support, not
Lean certificates of an empirical effect or an out-of-support prediction.
A fresh randomized assignment supplies support and controlled total
effects under consistency/no interference; a graph declaration cannot
supply absent arm data or numerical transfer invariance. The same
trained state cannot be re-interpreted as a model trained with a
different order. Changing masks at inference asks a different question.

## 5. Boundaries

The current new source validates static masked forward/backward in
public fixtures, retains named tensor initialization, and tests a
frozen first-step response calculation. It has no new admitted masked
training checkpoint, protected evaluation, owner preparation, actual
scientific trial or model posterior. Future workload implementation
must bind the new input and target type, exact order and cue, actual
allowed-pair arithmetic, immutable checkpoint identity, parent execution
receipt, held-out partition and evaluator semantics. No prior history
is mutated and no next experiment sequence is predetermined.

