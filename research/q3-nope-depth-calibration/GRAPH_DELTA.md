# Proposed single global Model11 SCM extension: depth as a mechanistic intervention
This is a contextual patch against the literal Model11 native stencil (181 vertices, 427 edges), not an unrelated SCM or a claim that the old ring results apply to the prefix branch. The current public report's NoPE crosswalk is inherited. Apply only upon global architecture review; calibration evidence does not justify deleting any earlier graph mechanism.

**Domains.** In context NoPE, generalize `RingGeometry`'s mechanism to ordered data sites plus one terminal (keep original cyclic geometry in existing contexts; a subsequent canonical name can be SiteGeometry). `LayerCount` now admits 2 or 4 under this native profile; `Width=16, HeadCount=2, FFNWidth=32, PositionFreedom=0, ArchitectureRelation=None`. `TrainingMaskSchedule, EvaluationMaskSchedule` select repeated inclusive prefix for payload queries and all eight data keys for the terminal, with no terminal key. TargetMap and TeacherChart use the unchanged mixture of invariant and signed interior modes. NoPE-specific bias nodes have fixed absent/not-applicable mechanisms; they are not erased globally.

**Explicit proposed vertices and arrows.** For k∈{3,4}, create the following indexed instances of existing mechanism families (do not duplicate model, task, optimizer, or checkpoint ontology):
- `TrainingLayerSupport{k},TrainingMask{k},LayerInput{k},ForwardTape{k},AttentionProbability{k},AttentionContraction{k},LayerOutput{k},BackwardGradient{k}`.
- `EvaluationLayerSupport{k},EvaluationMask{k},EvalLayerInput{k},EvalForwardTape{k},EvalAttentionProbability{k},EvalAttentionContraction{k},EvalLayerOutput{k}`.
- Single `SelectedFinalTrainingState,SelectedFinalEvalState` (layer output chosen by LayerCount; historical 2-block direct arrows become context-specialized sums via these selectors). `TerminalReadoutAccess`, `SwapSites3And6`, `InteriorOrderAmplitude`, `InvariantAmplitude`, `SiteLinearCoefficients` (vector indexed by data site), `NonlinearPredictionPower`, `MaximumInteriorSwapResponse`. Each existing/new layer index is active only if <=LayerCount; otherwise the mechanism returns a typed inactive state, never a fake zero observation.

Template arrows for k∈{3,4}, p=k−1:
  LayerCount→TrainingLayerSupport{k},EvaluationLayerSupport{k},LayerInput{k},EvalLayerInput{k}
  TrainingMaskSchedule→TrainingLayerSupport{k}→TrainingMask{k}
  RingGeometry→TrainingMask{k},EvaluationMask{k}
  EvaluationLayerSupport{k}→EvaluationMask{k}
  TerminalReadoutAccess→TrainingMask{k},EvaluationMask{k}
  LayerOutput{p}→LayerInput{k}; EvalLayerOutput{p}→EvalLayerInput{k}
  LayerInput{k},State_t,NormPolicy,ArchitectureRelation,TrainingMask{k}→ForwardTape{k}
  ForwardTape{k},TrainingMask{k}→AttentionProbability{k}
  ForwardTape{k},AttentionProbability{k}→AttentionContraction{k}
  AttentionContraction{k},LayerInput{k},State_t,NormPolicy→LayerOutput{k}
  ForwardTape{k},TrainingMask{k},OutputLossGradient→BackwardGradient{k}→BackwardGradient{p},ParameterGradient
  EvalLayerInput{k},FrozenNonBiasWeights,NormPolicy,ArchitectureRelation,EvaluationMask{k}→EvalForwardTape{k}
  EvalForwardTape{k},EvaluationMask{k}→EvalAttentionProbability{k}
  EvalForwardTape{k},EvalAttentionProbability{k}→EvalAttentionContraction{k}
  EvalAttentionContraction{k},EvalLayerInput{k},FrozenNonBiasWeights,NormPolicy→EvalLayerOutput{k}
  TrainingMask{k}→TrainingAllowedPairCount,TrainingAttentionPathMultiplicity,TrainingReachableSites,TrainingGradientSupport
  EvaluationMask{k}→EvaluationAllowedPairCount,EvaluationAttentionPathMultiplicity,EvaluationReachableSites,EvaluationEquivarianceConstraint.
  In this NoPE context, EvaluationLayerSupport{k} determined by shared schedule/LayerCount; preserve original schedule-binding semantics in other contexts rather than create a directed cycle.

Selector rewires:
- LayerCount, LayerOutput2/3/4→SelectedFinalTrainingState→TrainingPrediction,ReadoutGradient (replace direct LayerOutput2→TrainingPrediction/ReadoutGradient, preserving behavior when depth=2).
- LayerCount, EvalLayerOutput2/3/4→SelectedFinalEvalState→Predictions (replace direct EvalLayerOutput2→Predictions).
- TerminalReadoutAccess→TrainingMask1/2,EvaluationMask1/2; SwapSites3And6→EvalLayerInput1; Predicted and target modes are evaluated on identically swapped payloads. Existing EvalPanel/EvalTarget remain ancestors; use context-typed action semantics instead of conditioning on the mediator.
- Predictions,EvalTarget,EvalPanel→InteriorOrderAmplitude,InvariantAmplitude,SiteLinearCoefficients,NonlinearPredictionPower,MaximumInteriorSwapResponse; SwapSites3And6→MaximumInteriorSwapResponse. These are deterministic summaries, not independent outcome trials.
- Existing LayerCount→NamedInitialTensors/WorkCounters_next/EvalForwardWork and TrainingAllowedPairCount→WorkCounters_next→ActualWorkReceipt stay present. Main intervention do(LayerCount) changes parameter/MAC count too; cannot adjust away those mediating descendants to pretend equal compute.

**Query-specific reduction.** For this assigned depth effect and fixed NoPE task, remove incoming edges into assigned LayerCount; retain depth-dependent initialization, forward/backward paths, learned/frozen weights, evaluation paths and summaries. Known zero positional/bias slots and incompatible historical dormant-overlay/cue branches are fixed or inactive. Root-level exact merged vertex/edge counts and any Lean graph proof must follow actual canonical graph compilation; this document specifies the reviewed semantic delta, not a purported compiler output.
