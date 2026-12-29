# Revision candidate 004: factor the scientific variables symmetrically

> **Public research mirror.** This historical snapshot includes transparent redactions of non-public framework identities and owner-only provenance. The private causal research framework and raw owner evidence are not part of this release. Historical owner acquisition and integration are intentionally disabled or unavailable. The observed scientific measurements, hypotheses and public numerical fixtures are preserved. Historical execution/validation claims describe the original scope, not an independent replay of the public mirror.

**Ontology and causal model proposal only. No acquisition is selected,
prepared, authorized, or executed.** This responds to the user's
observation that previous diagrams split architectural variables while
grouping task, initialization, optimization, and learned-state variables
too coarsely. Their criticism is substantive: a graph that says
Architecture→Learning while hiding the data distribution and gradient
process can explain almost anything and discriminate almost nothing.

Revision003 is immutable evidence ([owner provenance withheld];
see its OBSERVED.md). The predicted direction-dependent component
specialization survives a novel mixed teacher. But all eight primed
models beat the ideal single-direction linear approximation error;
the minus-cue forward coefficient changes from negative at 1024
examples in every block to positive at 4096, and the plus-cue secondary
coefficient grows (one L_plus=.202482 narrowly misses the .20 criterion).
Initial orientation remains strongly measured, while opposite
orientation becomes less negative. This is inconsistent with treating
the entire learned state as one fixed single-route predictor. It calls
for more granular hypotheses about what changes during training.
The prior data cannot tell us whether learned relative biases,
content scores, value projection, absolute positions, FFN, optimizer
dynamics, or a combination produce the secondary component.

## 1. What an atomic variable means

A useful atom has a typed identity, a domain, a structural equation or
assigned intervention, an evidence scope, and a reason to exist:
changing it changes a distinguishable causal query or yields a
testable alternative prediction. "Atomic" is not "one scalar per
parameter." A tensor, a set of related coefficients with a declared
constraint, or a named distribution can be an atom if its intervention
semantics are meaningful. A 32×32 Q matrix is a variable, and a change
to one head's Q can be expressed by a typed slice intervention. There
is no need to invent 1024 unmeasured independent causal nodes.

Equally important, not all nodes are manipulable independently:

- **Assigned:** explicit design control (e.g. batch size, cue direction
  given cue present, or teacher coefficients in a normalized chart).
- **Derived:** function of other variables (e.g. target stabilizer,
  covariance of assigned input law, example count under a complete
  schedule). A do() on such a property requires a feasible structural
  mechanism replacement, not simply writing a new scalar.
- **Captured:** exact owner-owned artifact identity (e.g. checkpoint
  parameters/optimizer tensors). Captured does not imply the
  researcher has measured a new scientific statistic of it.
- **Measured:** actual scoped evaluation or runtime readout recorded
  against that assignment and panel.
- **Proposed:** valid candidate measurement/intervention, no actual
  record exists yet.
- **Unresolved/latent:** omitted mechanism or variation not observed
  at current measurement scope. An ADMG bidirected edge is an explicit
  hypothesized latent dependence, not "uncertain arrow."

Our current implementation fixes many controls. Fixed is neither
unknown nor a learned effect. We must record the control value and
not estimate its causal effect until it changes under a suitable
intervention. Named deterministic seed streams describe the protocol;
they are not an empirical proof of statistical independence beyond
the declared sampling design. Paired arms share seed streams
intentionally, and each seed block is the independent unit.

## 2. Staged graph, not a single unreadable 100-node picture

The graph files here define composable views. They are declarations of
the causal/structural semantics, not an actual new empirical finding.
No new symbolic identification run is claimed for this revision;
the earlier unchecked graph-only ID receipts remain immutable.
Later a scoped actual query will instantiate the required time/factor
projection rather than expanding every tensor entry.

| Stage | File | Purpose |
|---|---|---|
| A | graph-design.admg | Assigned design, input/target construction, seeds, resource accounting |
| B | graph-execution-layer.admg | Actual one-layer computational mechanism; instantiate by layer/head/time |
| C | graph-train-step.admg | Ordered update t→t+1, optimizer state and typed learned parameter slices |
| D | graph-measurement.admg | Owner evaluation panel and measured/raw/derived response coordinates only |
| E | graph-active-bias-candidate.admg and graph-active-alternative-candidate.admg | Two competing response laws on same time-unrolled structural supergraph for a possible future query |

Stage A outputs the target map, ordered training examples, private
evaluation panel, initial tensor identities and design controls into
the appropriate stages. Stage B is the actual computation inside
Stage C's forward tape and Stage D's frozen inference. Stage C is
unrolled over the ordered minibatches. Stage D reads a checkpoint
but cannot feed training: no private evaluation label or measurement
ever enters the optimizer. Stage E is a deliberately coarser
hypothesized training-response projection at times 32, 64, 128; it
cannot be substituted for exact gradient equations. These are scoped
views of a typed compositional model, not disconnected Bayesian
networks that one can multiply without checking shared state.

### Stage A: task and input data

| Atomic node(s) | Meaning / current scope | Why split? |
|---|---|---|
| SequenceLength, ChannelCount, GroupAction | Assigned n=8 and two channels; explicit position permutation action on input and output | n changes relative geometry and cost; action defines the symmetry, not arbitrary vocabulary |
| BasisChoice, BasisFunctions | Fixed teacher-generating family; actual basis functions depend on n/action | A new basis changes the effect of route direction even with unchanged coefficients |
| CoefficientChart and CoeffSymmetric, CoeffForward, CoeffReverseResidual, CoeffOrigin | Assigned normalized vector in a typed basis, not independent unconstrained scalar draws | Intervene on a specified mixture or component with variance normalization; compare learned components separately |
| TargetMap | Derived y(x), exact independent oracle, 003=.6h+ +.8h_perp | Distinguish labels from inputs, no teacher as inference input |
| TargetStabilizer | Derived subgroup under the declared action/domain; verify actual stabilizer, not simply family label | Hard architectural equivariance gives projection lower bounds only relative to the actual teacher |
| InputFamily, InputLawParams, InputLaw | Assigned distribution of token channels/sequences; present iid standardized finite code law | Test correlated inputs, shifts and support without conflating target change |
| InputCovariance | Derived property of specified population law; finite panel covariance is a separate possible measurement | A changed covariance may alter available information and empirical Gram; cannot do(covariance) by changing a report |
| GeneratorVersion, OrbitGroup, PartitionPolicy, PartitionSpec | Typed generator and independent whole-orbit split; S_n orbit partition in current inquiry not equal to target stabilizer | Prevent leakage between tasks/partitions; changes define generalization scope |
| TrainingPoolSeed, OrderPolicy, OrderedTrainingPool | Known seed, fixed generation order of unique fresh orbits; future independent shuffle/order knob possible, not currently varied | Separate which examples occur from their order; detect order/optimization hypothesis |
| EvaluationPanelSeed, EvaluationPanel | Private independent owner panel commitment; shared within block, no training feedback | Preserve independent scoring, raw seeds/results not exposed |
| LabelNoiseLaw | Assigned zero label noise now; possible future perturbation, no historical noisy teacher | Distinguish irreducible statistical noise from representation/optimization error |

In the current h+,h_perp basis, the mixed coefficient vector uses a
unit-norm chart under the standardized population law. For another
input law the old Gram need not be identity. Either preserve the
exact target function as an input-law intervention and report changed
target power, or explicitly renormalize it as a different *joint*
regime. Do not silently change both while claiming a law-only effect.
Likewise, actual target stabilizer is derived from the function and
domain; symmetry is not a knob that can be changed independently of
the target map while holding the map fixed. A hard group restriction
is separate from a statistical inductive preference of an unrestricted
architecture.

### Stage A: batch, optimizer, budget, and initialization

| Atomic node(s) | Assignment / accounting | Why split? |
|---|---|---|
| RequestedUpdates, BatchSize | Assigned full updates 128 and batch32 in 003 | At fixed fresh examples, smaller batch changes optimizer update count; at fixed updates, changes sample exposure |
| ActualUpdates, ExecutionAvailability | Observed executed steps; availability/failure can prevent requested work | Distinguish authorized budget from actual receipt or unknown effect |
| ProcessedExamples, UniqueOrbits, ProcessedTokens | Derived actual accounting; examples=batch×actual updates for full batches, unique from actual stream, tokens=n×examples | Different sample and token budgets; repeated or augment views cannot masquerade as independent data |
| LeadingMACs | Derived count under current dense kernels, not wall time | Match compute independently from examples/steps; head count does not change this leading count at fixed total width |
| OptimizerKind, LearningRateSchedule | AdamW and .003 constant now; future substitution/schedule genuinely different treatment | Separate changed update rule from data/architecture effects |
| AdamBeta1, AdamBeta2, AdamEpsilon, DecayPolicy | .9, .99, 1e-8, .01 with typed decay mask (matrices only) | Each changes effective optimization; do not lump into "capacity" |
| Moment1_t, Moment2_t, StepIndex | Typed evolving per-parameter moment vectors/counter captured in checkpoints | Bias correction, history and state reset are different interventions than changing LR |
| ModelInitSeed, NamedInitialTensors | Explicit seed and named streams/tensor identities, paired other weights | Cue-only intervention preserves common content/position/FFN draws; do not assume independent arbitrary parameter draws |
| CuePresence, CueDirection, CueMagnitude, CueLayerScope, CueHeadScope | Allowed combinations 003: ±1 beta1.5 all heads/layers, or neutral zero; scope fixed, no independent arbitrary combinations | Equal norm opposite orientation distinguishes general priming from directional effect; localized cue studies can ask formation in layer/head |
| InitialBias, ArchitectureRelation | Deterministic initialized tensor in orthonormal pair-orbit basis; architecture relation maps indices to slots | Cue parameters differ from structural tie pattern; restore initial cue does not mean learned bias has not changed |
| LayerCount, HeadCount, Width, FFNWidth, MaskPolicy, PositionValueMode, NormalizerConfig | 2,4,32,64, full context, Absolute, fixed current normalization | Each structural knob has separate capacity/information/compute effects; no one aggregate architecture variable when varied |

For a complete fixed-profile run with n sequence, width d, depth L,
inner m, batch b and u actual full steps:
examples=bu, tokens=nbu, and in the current two-channel dense trainer
forward MACs are bu[n(3d+L(4d²+2dm))+2Ln²d], backward twice this
count. For 003 this is 573571072 forward and 1147142144 backward per
assignment; unique base orbits equal processed examples only because
the generator enforces distinct orbit IDs without augmented views.
This count excludes scalar softmax/normalization, optimizer, target
construction, evaluator and exact host replay. Head count cancels
from leading dense attention MAC count at fixed total width; scalar
operations/memory and real wall time can still change. If a future
experiment changes channels, architecture or kernels, declare the
updated work contract. Do not equate equal MACs to equal optimizer
update budgets or measured runtime.

Cue initialization is a deterministic function of presence, signed
lag, beta, head/layer scope, relation mapping and n; e.g. for n=8
orthonormal ring slot theta_l=√n beta(1[l=d]−1/n) when present.
At equal beta, ±1 cue has equal parameter norm but different effective
addresses. Direction undefined at neutral; allowed intervention
regimes explicit. If layer or head scope changes, number of nonzero
cue entries and total norm may change, requiring a separate matching
rule. Initial learned relative tensor thereafter becomes state
ThetaBias_t; deleting it later does not isolate the original cue.

## 3. Stage B: actual computation, not a causal arrow named "attention"

For layer ell, head h, sequence n, feature d and head width d_h,
input H_(ell−1) is the embedding plus learned position values at
ell=1, or preceding layer output. The current model computes:

1. U=Norm1(H;ThetaNorm1), Q=U ThetaQ, K=U ThetaK, V=U ThetaV.
2. S=Q K^T/sqrt(d_h); B=slot_map(ThetaBias, relation basis);
   L=S+B+mask; P=rowsoftmax(L). Full mask is the current profile.
3. For actual E_p routing operator define P_used=E_p(P). Native no-op
   uses P_used=P. Values unchanged locally under a genuine probability
   swap; algebraic compensation changes query-specific value address
   by the same permutation, not global V. AttentionMix=P_used V_address.
4. OutProjection=AttentionMix ThetaO; Residual1=H+OutProjection.
5. U2=Norm2(Residual1;ThetaNorm2); Pre=U2 ThetaFFNUp;
   F=GELU(Pre) ThetaFFNDown; H_out=Residual1+F.
6. Final normalization/readout maps H_L to prediction. There is no
   learnable "residual tensor" of the identity addition; it is a
   meaningful computational route, not a fabricated weight.

The typed learned groups are the actual embedding, absolute position
vectors, ThetaQ, ThetaK, ThetaV, ThetaO, relative bias, norm scales,
FFN up/down and readout. Q and K are separate parameter artifacts,
but content logit depends on the product; a gauge transform may preserve
S. Similarly V and O may change representation without changing the
composed function. Do not infer separate causal importance merely
from norms/parameter differences. A meaningful intervention is
parameter/slice freeze, specific replacement, typed score/value
operation, or an activation perturbation with checked scope. The
group/slice identifies affected tensor mechanism, not independently
random coordinates. Head and layer are plate indices: we preserve
their identities when measuring or intervening, do not claim every
head independently causes the outcome.

The observed R is a probability summary after softmax; S and B
combine before softmax, so separate S/B centered-direction contrasts
do not add to R. A directionally selective P may transmit unrelated
values. Distinguish score pathways (learned bias vs content QK),
value pathway (V/O), position embedding/residual/FFN path, and the
downstream representation. The wrong-neighbor witness in 002 supports
actual route dependence for those interventions, not a direct causal
arrow from scalar R to result.

## 4. Stage C: time-indexed training

Let W_t be the typed tuple of the above learned groups at step t.
Optimizer state m_t,v_t and step counter are separate. At each t,
ordered minibatch X_t comes from the fixed training stream; labels
Y_t^train=f_T(X_t)+noise. Forward tape contains exact activations,
parameter references and mask/relation settings required for analytical
backprop. Loss_t is mean squared error, G_t the handwritten gradient
bundle using tape, prediction and labels (scalar loss alone does
not determine its derivative). AdamW per coordinate:

m_(t+1)=beta1 m_t+(1-beta1)g_t;
v_(t+1)=beta2 v_t+(1-beta2)g_t²;
hat_m=m_(t+1)/(1-beta1^(t+1)),
hat_v=v_(t+1)/(1-beta2^(t+1));
theta_(t+1)=(1-lr*lambda*mask_decay)theta_t
             -lr*hat_m/(sqrt(hat_v)+epsilon).

These are the current actual update semantics including decay mask
and epsilon placement. UpdateControl in the graph is a typed
coordinate-aligned bundle of this deterministic equation's terms,
not a latent shared intervention on arbitrary parameter groups.
Each group's successor depends on its predecessor and its aligned
gradient/moment/update coordinates. A future freeze operation must
declare whether gradients are calculated/discarded, whether moments
advance or are held, and whether weight decay is applied; those
are different treatments. A checkpoint restore preserves state
and data cursor. Time unroll resolves apparent coadaptation cycles:
W_t affects X_t forward/gradient, which affects W_(t+1); final
W128Bias and W128Content are not causes of one another at the same
time. Learning can be interactive through the ordered trajectory.

Evaluation F_eval and labels never enter G_t; root-owner scopes
separate actual training and evaluation. Prospective model revisions
may use released aggregate evidence to change a *future* intervention,
not mutate the already frozen run. Dataset generation/order, label map,
optimizer allocation, parameter initialization, and measurement are
all explicit symmetrical variables.

## 5. Stage D: measurement and ontology correspondence

| Prior variable | New identity map / status |
|---|---|
| A (relation alignment) | ArchitectureRelation and deterministic mapping relative to target geometry. Prior treatment identity not rewritten. |
| T (task) | SequenceLength + GroupAction + BasisChoice/BasisFunctions + normalized coefficient chart + target map + label-noise law, with input-law/partition context explicit. Actual prior map recoverable, new hypothetical alternate laws are not historical measurements. |
| B (budget) | Requested and ActualUpdates, BatchSize, unique/exposure/token/MAC accounting. Prior 4096 fresh base orbits is actual recorded work, not an inferred gradient-step effect. |
| I (cue) | CuePresence/Direction/Magnitude/HeadScope/LayerScope and InitialBias function. Historical scope all head/layer, unvaried; no new layer-cue evidence. |
| W (trained state) | Typed owner checkpoint tuple of embedding, position, Q/K/V/O/bias/norm/FFN/readout and optimizer state/cursor. Content identity recorded, not prior per-group measurement. |
| P0, P1/P2 or P | Actual softmax routing mechanisms in expanded layer/step graph. Historical 001 directional traces and 002 interventions are scoped actual measurements, not all historical internal tensors. |
| V, H, F | Local value vectors, layer representations, prediction computation. 002 contraction and reverse-residual witness measured for that specific frozen E only. No invented earlier feature/activation readouts. |
| R0/R | Derived measured directional probability contrasts, per-layer/head where registered; 000 absent, 001/002 forward, 003 forward and reverse. Not an intervention target. |
| M | Historical raw <prediction,h+> retained. Do not treat empirical least-squares coefficient as identical raw inner unless Gram identity actually established. |
| N | Raw <prediction,h_perp> new diagnostic in 002 and measured with mixed target 003; identities aligned by exact basis and context, no 000/001 N. |
| G, eigen gate, c | 003 scoped actual two-mode Gram/eigenvalues and c=G⁻¹(M,N) when gate; raw values remain if gate unresolved. No old mixed coefficient retroactively inferred from different basis without reviewed reanalysis. |
| Y | Same empirical token MSE definition, relative to actual registered target and panel; preserve context. |
| ContentScoreDirection, BiasScoreDirection | Proposed new measurement of centered true lag vs other nonself logits S and B, per layer/head/checkpoint; not historical measurements. |
| ValueContraction | 002 local perturbation contraction effect actual; proposed ordinary directional value-message diagnostics different measurement identities; no automatic equivalence. |
| OffRouteCoeff | Deterministic readout from c and assigned cue d, e.g. L_plus=|c_perp| and L_minus=|sqrt(1-rho²)c_forward−rho c_perp|, 003 actual. |

Exact artifact/proof semantics: the split is a typed refinement and
expansion of prior context, not a retroactive factual discovery.
A tuple projection can preserve content identity and deterministic maps
when all components are present. Contracting nodes into an informal
aggregate or hiding time stages can change d-separation or intervention
meaning; this is not automatically an equivalent SCM or a valid latent
projection. Actual causal projection requires explicit assumptions
and correct marginalization of exogenous laws, latent variables,
measurement coarsening and support. Our graph files expose assigned
structural dependencies and candidate laws; any later ADMG ID/IDC
symbolic result has the actual profile and scope, and actual continuous
effects require randomized or otherwise justified numerical data.
No forced probability mass on unrepresented mechanisms. If future
posterior model weights become justified, node/edge inclusion must
derive from whole-model posterior with reviewed ontological alignment;
new split nodes absent historically are unknown, not zero-weight edges.

## 6. Why split now: rival active explanations and next-question options

Current evidence establishes a direction-dependent treatment effect
and partial growing off-route component, not which learned tensor
group caused the off-route learning. Plausible rivals:

- **Relative-bias adaptation law:** initial preferred route facilitates
  single component. During training the learned lag bias redistributes
  enough to permit secondary signal. Off-route growth depends materially
  on subsequent updates to ThetaBias.
- **Content-score adaptation law:** directional initial route enables
  useful gradients; Q/K learn content-dependent alternative routes
  even if relative bias stops updating. Off-route learning can survive
  a frozen bias, and changes in QK centered scores may track it.
- **Value/output and position/FFN pathway law:** optimization of V/O
  and absolute positional/residual/FFN routes yields secondary
  representation even with similar probability summary. Attention
  selectivity alone does not determine transmitted value. These
  alternatives can coexist and are not an exhaustive partition.
- **Optimization/data law:** unique examples, number of updates,
  batch variability, moment accumulation or input structure limits
  secondary learning; apparent architecture/route advantage may change
  when these independent constraints change.

The two Stage E files intentionally share the same structural
supergraph: the explicit bias update policy influences both later
relative tensor and the gradient dynamics of coadapted groups.
Differences are response-law hypotheses, not a fictitious absence of
physical computation edges. Define the potential intervention
FreezeBias at a common checkpoint32 and then track actual training
state at64 and128. A prospective restricted intervention may compare
late off-route learning under freezing further bias updates versus
ordinary continuation. Exact do() acts on the update policy, not do(R),
not zeroing learned bias, and not removal of original cue. Content,
V/O, positions/FFN remain free to update; training tape and optimizer
moments/state semantics fixed before an actual grant. If off-route
growth survives freeze at fixed relative weights, subsequent relative
bias updates are not necessary for that growth under the controlled
regime. If growth substantially diminishes, it supports controlled
update dependence, not sole pathway or natural mediation; coadaptation
and optimizer disruption matter. Independent measurements of centered
directional content logits S and learned relative bias B, per
layer/head and actual probability/value readouts would distinguish
plausible mechanisms without claiming a softmax additive decomposition.
No actual thresholds, budgets or trials for this option locked yet.

Other scientifically distinguishable options, not selected:

1. **Owner-only retrospective derived checkpoint readout.** Define
   new exact learned-bias and content-score summaries, evaluate only
   already-admitted selected checkpoints with a reviewed private
   measurement adapter, preserve raw identities and report new derived
   results separately. This can rule out an absent measured variation
   but cannot identify its effect; repeated state analysis is correlated
   reanalysis, not fresh evidence. No private researcher inspection
   or old measurement invention. This may guide the next intervention.
2. **Optimization step versus data exposure.** Same mixed target,
   architecture and matched fresh examples/order, compare b=32,u=128
   to b=16,u=256 on the same base example pool/stream. Leading
   matrix MAC roughly same but optimizer steps, bias correction and
   gradient noise change. This asks whether secondary learning is
   update-limited rather than sample-limited, not merely whether
   another architecture is better. Separate per-step LR schedule,
   moment/decay, actual processed tokens and unique count. Different
   hypotheses about off-route trajectory require prospective
   forecasts; don't claim fixed-step/fixed-example effects identical.
3. **Input law or geometry transfer.** Keep teacher function fixed
   and change a predeclared input law (e.g. controlled local correlation
   with positive-definite covariance), or n with corresponding
   mathematically specified basis action. Recompute target power and
   finite/population Gram, report actual unique/example/token/MAC
   constraints. Changing n changes geometry and compute and cannot
   be unconditionally attributed to architecture; a law/target joint
   renormalization is a different regime. Substantive extension,
   requires independent oracle and prospective conditional law.
4. **Temporal original-cue withdrawal.** Separate known external
   offset c_t from learned state theta_t, preserve constant-offset
   replay, withdraw exact known c after common checkpoint while
   preserving learned residual and moments. This directly tests
   transient basin access versus continued explicit cue dependence;
   different from freezing learned relative-bias updates and from
   last epoch's frozen probability swap.

No acquisition chosen here. I would prioritize deciding which
discriminating response would most reduce the unresolved mechanism
space, taking into account the actual checkpoint/data scope and
intervention cost before the root/user review. Bias-update freeze plus
new contribution readouts directly addresses the observed off-route
discrepancy; separate optimization-exposure and input-law/geometry
tests protect against falsely assigning all learning dynamics to
architectural parameters. Candidate choice must be a consequence of
actual evidence, not a predeclared global grid. No numerical posterior
assigned to historical epochs based on these additional atoms.

### Additional explicit distinctions

GroupAction is derived from (n,ActionFamily); the teacher stabilizer is
different from declaring an ambient action family. OrbitGroup is
derived from n and an independent OrbitEquivalencePolicy; the current
S_n whole-orbit split remains the same if the teacher family changes.
Do not silently re-partition because a teacher is cyclic rather than
fully permutation equivariant. The evaluation graph also carries
the exact basis functions into raw Gram and component inner products;
Gram is not a property of the panel alone. LossObjective (MSE now)
is fixed in Stage C but distinct from the label map; changing objective
would modify the gradient rule even with the same examples and teacher.

At Stage E the measured off-route coefficient also depends on the
reference cue direction, basis functions and finite panel Gram/gate,
not just a scalar prediction. In stacked attention, earlier-layer
bias, position/FFN and value/output groups can change the input to
later-layer content score computations. The coarse projection retains
these possible dependencies; Stage B's layer-indexed expansion gives
their exact order. The two candidate response laws intentionally remain
on the same conservative graph until a real intervened contrast
can discriminate their predictions.

### Structural consistency check (not inference)

Independent declaration parsing and topological sorting of each stage
found unique node names, valid endpoints, no duplicate arrows and no
cycles. Counts: design 58 nodes / 67 arrows; layer 32 / 35; train step
45 / 62; measurement 26 / 49; each candidate response projection
32 / 65. The two response graphs have exactly the same non-comment
structural declarations. This is only a graph-shape consistency check,
not execution of ID/IDC, empirical causal discovery, Lean verification,
or a numerical estimate. No new experimental data or private readout
was generated to produce this ontology. The inquiry remains pinned to
its previous verified framework for actual epochs; later framework
changes require separate review/adoption before further acquisition.
