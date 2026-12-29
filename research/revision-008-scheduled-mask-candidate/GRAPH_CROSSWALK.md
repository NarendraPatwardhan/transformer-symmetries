# Model 8: one registry, two exact scopes

**Prospective design; no empirical acquisition.** The inherited
[global registry](../revision-006-candidate/GLOBAL_TRANSFORMER_CAUSAL_MODEL.md),
[native step](../revision-006-candidate/graph-global-native-step.admg),
[layer operator](../revision-006-candidate/graph-layer-operator.admg),
[support](../revision-006-candidate/graph-support.admg), and
[Model7 training](../revision-007-candidate/graph-tying-training.admg) remain
part of this inquiry. The independently reviewed Model8 delta is preserved
in [PROSPECTIVE_REVIEW.md](PROSPECTIVE_REVIEW.md). Its private source-binding identifier is withheld in this public release.
This file qualifies the bounded compiled projection; it is not a new
scientific model universe. In particular neither deleting a vertex nor
marking it unmeasured is evidence that its mechanism does not matter.

## Full native dependency graph

The full global model is factored and indexed. This is the native stencil
of each update t and layer l∈{1,2}; composing the stencil for all t=0…127
defines the large finite acyclic graph. All entries use the same inherited
Model6/7 identifiers. A superscript l/t is an index, not a new scientific
factor. The actual native state includes all parameters, Adam moments, data
cursor and accumulating work. `graph-native-expanded-step.admg` instantiates
one update and both layers; it is a separate detailed view, not a separate
experiment or claim of empirical mediation.

| Native identifiers and relation | Compiled macro identifier |
|---|---|
| TeacherChart→Amplitude,Angle→CoeffParallel,CoeffOff; TargetMap, InputLaw→TrainingLabels | TeacherChart→coefficients→TargetMap→TrainingLabels; exact chart bits bound |
| InputCovariance, GroupAction, BasisFunctions, TargetStabilizer | InputLaw, BasisFunctions, PopulationTargetPower and EquivarianceConstraint; explicit structural premise |
| AttentionSchedule→LayerSupport1,LayerSupport2; supports and ring geometry→Mask1,Mask2 | MaskPredicate, *ordered pair of Boolean masks*, not an unstructured yes/no |
| Mask1/2→FirstArrival, attention path multiplicity, residual colored paths, ReachableSites | FirstArrival, PathMultiplicity, Reach; structural witnesses with both forms of paths |
| Mask1,TargetMap,InputLaw→OneHopInformationFloor; ReachableSites,TargetMap,InputLaw→FinalInformationFloor | OneHopInformationFloor and FinalInformationFloor distinct from topology roots, with exact chart and input-law dependencies; no assertion of full-network one-hop floor |
| Mask1/2→MaskedBiasSupport→GradientSupport | MaskedBiasSupport and exact native state transition; denied gradients absent by construction |
| PositionParameterMap→PositionFreedom, ActiveParameterCount, PositionGradientMap, PositionAdamStateShape, PositionInitialCoordinates→Native state | PositionalTying and PositionParameterMap, fixed Shared; native exact tensor identity |
| Cue direction/presence/magnitude/head/layer scope, named tensors | CueDirection, CueMagnitude, NamedInitialTensors; exact native fixed cue/profile |
| OrderedBatch, State_t, PositionParameterMap→LayerInput1; LayerInput_l, state, Mask_l→ForwardTape_l→AttentionProbability_l→AttentionContraction_l→LayerOutput_l; LayerOutput1→LayerInput2 | The native ordered update interface between State checkpoints, with actual mask and architecture parent arrows |
| LayerOutput2→TrainingPrediction; predictions, labels and objective→LossGradient; ForwardTape2, Mask2, Gradient→BackwardGradient2→BackwardGradient1; both layer gradients, embedding/readout gradients and support→ParameterGradient | Exact manually implemented complete state transition, not observed mediator |
| ParameterGradient, optimizer, State_t→State_(t+1) including new moments, cursor and counters | State0, State8, State32, State128 with the complete recurrence composed between checkpoints |
| AllowedPairCount, batch, width, FFN, layers, actual updates→WorkCounters | AdmittedPairs, ForwardMacs, BackwardMacs, ActualWorkReceipt |
| FrozenState, EvalPanel, ordered masks, fixed native forward→Predictions; panel and TargetMap→EvalTarget; basis, predictions→RawInner; basis/panel→Gram; Gram/inner→signed coefficients; prediction/EvalTarget→Y | Distinct clocked Pred, EvalTarget, RawForward/Reverse, Gram00/01/11/Min/Max/Gate, Along/Off, Y |
| TargetPower, PredictionPower, TemplateResidual, TemplateError; actual evaluation and worker integrity | Distinct measured guard coordinates at every clock and external ExactWork/CheckpointBinding/CaptureStatus |
| Native init/data/eval exogenous seeds, exclusion commitments | Distinct InitSeed/TrainDataSeed/EvalPanelSeed, explicitly matched within a block |

Each transition is the deterministic composition of all internal forward
and backward operations at fixed update horizon with passed state and
exogenous data/initialization. Internal tensors have no additional
independent exogenous disturbances in this declared native system. This
equivalence applies when neither an internal operator nor a single mask is
intervened on or conditioned on: substitution of deterministic equations
under the *joint* assigned action preserves the predicted endpoint and
guard values. It is not a generic claim that arbitrary causal graph
contraction or marginalization preserves all conditional independences.
The compiled DAG is the asserted deterministic macro response interface
in exactly this context, not a latent projection theorem about arbitrary
unknown native micro-mechanisms. Observational independence, population
identification outside the four-cell support, and individual cross-world
counterfactuals are not derived from this equivalence; the prospective
paired assignment provides the estimand and matching assumptions.

A bounded compiled response interface is not a bound on the scientific
variable ontology. The complete native stencil and original global
registry remain source. The adapter scopes queries to
`do(AttentionSchedule,TeacherChart)`, fixes Shared/Ring/other native
controls, leaves all native mediators unconditioned, and retains per-clock
readout/guard and structural root dependencies. A next question intervening
on LayerSupport1 alone, gradient support, frozen probabilities or a
different cue layer/head must refine the macro interface and compile a
new query with explicit per-layer nodes, not reuse the joint-schedule
receipt. The same applies to changing positional mode or conditioning on
an intermediate tensor. These are potential global model refinements,
not implicitly acquired effects.

## Native receipt binding

The exact typed `RunSpec` action H(GG)=dense or H(LL2)=two identical
radius-two circular supports, coefficient chart, mask digest, checkpoint
profile, cue and fixed controls are validated at every allocation. Work
uses actual admitted pairs in native contractions and checkpoint counters,
not dense accounting relabelled after execution. Each compiled report
contains the original asserted macro graph and named scope, reduced
derivation and its guard/resource/validation closures. Parent replay
verifies bytes; the guarded native operator must additionally check actual
host/process/evaluator replay, exact artifact IDs and independent structural
witnesses. Existing public oracle exercises both path multiplicities,
reach, floor and mask geometry. Capture reconciliation independently
checks finite Gram eigen bounds, direct raw MSE identity, component
decomposition, matched-panel identity, exact per-clock checkpoint and
work, and within-schedule equality at zero-step. These are operationally
and mathematically testable obligations; the current source cannot grant
protected authority or misrepresent review/provenance as measurements.
