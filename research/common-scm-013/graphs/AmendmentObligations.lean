import Lean

-- All the edges below are indexed from the emitted candidate context graphs.
-- Closure certificates are finite graph claims only, not proofs of learned numerical effects.
def respects (edges : List (Nat × Nat)) : Bool := edges.all (fun e => e.1 < e.2)
def closed (edges : List (Nat × Nat)) (reached : List Nat) : Bool :=
  edges.all (fun e => !(reached.contains e.1) || reached.contains e.2)

-- General theorem: a closed set containing a source contains every reachable vertex.
inductive DirectedPath (edges : List (Nat × Nat)) : Nat → Nat → Prop where
  | refl (a : Nat) : DirectedPath edges a a
  | step {a b c : Nat} : DirectedPath edges a b → (b,c) ∈ edges → DirectedPath edges a c

theorem closed_sound (edges : List (Nat × Nat)) (reached : List Nat)
    (h : closed edges reached = true) :
    ∀ x y, (x,y) ∈ edges → x ∈ reached → y ∈ reached := by
  unfold closed at h
  intro x y hedge hx
  have he := List.all_eq_true.mp h (x,y) hedge
  simp at he
  exact he.resolve_left (fun hnot => hnot hx)

theorem closed_contains (edges : List (Nat × Nat)) (reached : List Nat) (a b : Nat)
    (ha : a ∈ reached)
    (hclosed : ∀ x y, (x,y) ∈ edges → x ∈ reached → y ∈ reached)
    (hp : DirectedPath edges a b) : b ∈ reached := by
  induction hp with
  | refl => exact ha
  | step _ hedge ih => exact hclosed _ _ hedge ih

theorem closed_no_path (edges : List (Nat × Nat)) (reached : List Nat) (a b : Nat)
    (ha : a ∈ reached) (hb : b ∉ reached)
    (hclosed : ∀ x y, (x,y) ∈ edges → x ∈ reached → y ∈ reached) :
    ¬ DirectedPath edges a b := by
  intro hp
  exact hb (closed_contains edges reached a b ha hclosed hp)

-- Topological order: AdamBeta1, AdamBeta2, AdamEpsilon, ArchitectureRelation, BatchSize, DecayPolicy, EvaluationAnchorMode, EvaluationMaskSchedule, FFNWidth, HeadCount, InitSeed, InputLaw, LayerCount, LearningRate, LossObjective, NormPolicy, PositionalTying, RequestedUpdates, SiteGeometry, EvalPanel, TeacherChart, BasisFunctions, TargetMap, EvalTarget, TerminalReadoutAccess, EvaluationLayerSupport, EvaluationAnchorLogitMultiplicity, EvaluationMask1, EvaluationMask2, EvaluationMask3, EvaluationMask4, TrainingAnchorMode, TrainingMaskSchedule, TrainingLayerSupport, TrainingAnchorLogitMultiplicity, TrainingPoolSeed, OrderedBatchStream, TrainingInputs, TrainingLabels, UpdateDirectionRule, Width, ArchitectureSpec, ActiveParameterCount, ForwardBackwardOperator, InitialMoments, NamedInitialTensors, InitialState, TrainingTransition, LearnedState, ActualWork, FrozenWeights, EvalLayerInput1, EvalForwardTape1, EvalAttentionProbability1, AnchorMassSpan, AnchorMassGuard, EvalAttentionContraction1, EvalLayerOutput1, EvalLayerInput2, EvalForwardTape2, EvalAttentionProbability2, EvalAttentionContraction2, EvalLayerOutput2, EvalLayerInput3, EvalForwardTape3, EvalAttentionProbability3, EvalAttentionContraction3, EvalLayerOutput3, EvalLayerInput4, EvalForwardTape4, EvalAttentionProbability4, EvalAttentionContraction4, EvalLayerOutput4, NormalizedFeatureSpread, SelectedFinalEvalState, Predictions, InteriorOrderAmplitude, InvariantAmplitude, MaximumInteriorSwapResponse, Mse, CompetenceGuard, SiteLinearCoefficients, NonlinearPredictionPower, SelectiveAddressingGuard
def q3_anchor_edges : List (Nat × Nat) := [(0, 47),(1, 47),(2, 47),(54, 55),(3, 41),(41, 42),(41, 49),(41, 52),(41, 59),(41, 64),(41, 69),(41, 51),(41, 57),(41, 62),(41, 67),(41, 72),(41, 43),(41, 44),(41, 45),(41, 75),(21, 76),(21, 77),(4, 49),(4, 36),(5, 47),(56, 57),(61, 62),(66, 67),(71, 72),(53, 55),(53, 54),(53, 56),(60, 61),(65, 66),(70, 71),(52, 56),(52, 53),(59, 61),(59, 60),(59, 73),(64, 66),(64, 65),(69, 71),(69, 70),(51, 52),(51, 57),(58, 59),(58, 62),(63, 64),(63, 67),(68, 69),(68, 72),(57, 58),(62, 63),(62, 74),(67, 68),(72, 74),(19, 54),(19, 21),(19, 51),(19, 23),(19, 78),(19, 82),(19, 73),(19, 81),(23, 79),(26, 52),(26, 59),(26, 64),(26, 69),(6, 55),(6, 26),(6, 25),(25, 26),(25, 27),(25, 28),(25, 29),(25, 30),(27, 53),(27, 52),(28, 60),(28, 59),(29, 65),(29, 64),(30, 70),(30, 69),(7, 25),(8, 41),(43, 47),(50, 52),(50, 59),(50, 64),(50, 69),(50, 51),(50, 57),(50, 62),(50, 67),(50, 72),(50, 75),(9, 41),(10, 45),(44, 46),(46, 48),(11, 19),(11, 36),(76, 80),(77, 80),(12, 41),(12, 58),(12, 63),(12, 68),(12, 25),(12, 27),(12, 28),(12, 29),(12, 30),(12, 74),(12, 33),(48, 49),(48, 50),(13, 47),(14, 43),(79, 80),(45, 46),(15, 41),(36, 37),(16, 41),(75, 76),(75, 77),(75, 78),(75, 79),(75, 82),(75, 81),(17, 49),(17, 48),(17, 36),(74, 75),(18, 54),(18, 41),(18, 21),(18, 19),(18, 26),(18, 25),(18, 78),(18, 73),(18, 22),(18, 34),(18, 37),(18, 33),(81, 82),(81, 83),(22, 23),(22, 38),(20, 21),(20, 22),(24, 25),(24, 33),(34, 43),(31, 34),(31, 33),(37, 49),(37, 48),(37, 38),(38, 48),(33, 49),(33, 43),(33, 34),(32, 33),(35, 36),(47, 48),(39, 47),(40, 41)]
theorem q3_anchor_acyclic_order : respects q3_anchor_edges = true := by native_decide
-- No directed path: EvaluationAnchorMode -> LearnedState.
def q3_anchor_reachable_0 : List Nat := [55,54,80,56,61,66,71,53,60,65,70,52,59,64,69,58,63,68,57,62,67,72,26,6,25,27,28,29,30,76,77,78,79,82,73,75,74,83,81]
theorem q3_anchor_closed_0 : closed q3_anchor_edges q3_anchor_reachable_0 = true := by native_decide
theorem q3_anchor_no_path_0 : ¬ DirectedPath q3_anchor_edges 6 48 := by
  apply closed_no_path q3_anchor_edges q3_anchor_reachable_0
  · native_decide
  · native_decide
  · exact closed_sound q3_anchor_edges q3_anchor_reachable_0 q3_anchor_closed_0
-- No directed path: EvaluationAnchorLogitMultiplicity -> TrainingTransition.
def q3_anchor_reachable_1 : List Nat := [55,54,80,56,61,66,71,53,60,65,70,52,59,64,69,58,63,68,57,62,67,72,26,76,77,78,79,82,73,75,74,83,81]
theorem q3_anchor_closed_1 : closed q3_anchor_edges q3_anchor_reachable_1 = true := by native_decide
theorem q3_anchor_no_path_1 : ¬ DirectedPath q3_anchor_edges 26 47 := by
  apply closed_no_path q3_anchor_edges q3_anchor_reachable_1
  · native_decide
  · native_decide
  · exact closed_sound q3_anchor_edges q3_anchor_reachable_1 q3_anchor_closed_1
-- No directed path: TrainingAnchorMode -> InitialState.
def q3_anchor_reachable_2 : List Nat := [49,55,54,80,56,61,66,71,53,60,65,70,52,59,64,69,51,58,63,68,57,62,67,72,43,50,76,77,48,78,79,82,73,75,74,83,81,34,31,33,47]
theorem q3_anchor_closed_2 : closed q3_anchor_edges q3_anchor_reachable_2 = true := by native_decide
theorem q3_anchor_no_path_2 : ¬ DirectedPath q3_anchor_edges 31 46 := by
  apply closed_no_path q3_anchor_edges q3_anchor_reachable_2
  · native_decide
  · native_decide
  · exact closed_sound q3_anchor_edges q3_anchor_reachable_2 q3_anchor_closed_2
-- No directed path: TrainingAnchorMode -> EvaluationLayerSupport.
def q3_anchor_reachable_3 : List Nat := [49,55,54,80,56,61,66,71,53,60,65,70,52,59,64,69,51,58,63,68,57,62,67,72,43,50,76,77,48,78,79,82,73,75,74,83,81,34,31,33,47]
theorem q3_anchor_closed_3 : closed q3_anchor_edges q3_anchor_reachable_3 = true := by native_decide
theorem q3_anchor_no_path_3 : ¬ DirectedPath q3_anchor_edges 31 25 := by
  apply closed_no_path q3_anchor_edges q3_anchor_reachable_3
  · native_decide
  · native_decide
  · exact closed_sound q3_anchor_edges q3_anchor_reachable_3 q3_anchor_closed_3
-- Topological order: AdamBeta1, AdamBeta2, AdamEpsilon, ArchitectureRelation, BatchSize, CalibrationPanelSeed, DecayPolicy, DiagnosticClock, DiagnosticTwinRule, EvalPanelSeed, EvaluationMaskSchedule, FFNWidth, FrozenOutputAuditProtocol, GroupAction, HeadCount, InitSeed, InputLaw, LayerCount, LearningRate, NormPolicy, OrbitPartition, CalibrationPanel, EvalPanel, PairedRotationSeed, PositionalTying, RequestedUpdates, SelectivePenaltyLambda, LossObjective, SiteGeometry, EvaluationLayerSupport, EvaluationMask1, EvaluationMask2, EvaluationMask3, EvaluationMask4, TargetBrokenPower, TeacherChart, TargetMap, CalibrationTarget, EvalTarget, SymmetryTargetPower, TrainingMaskSchedule, TrainingLayerSupport, TrainingPoolSeed, OrderedBatchStream, PairedTrainingRotation, TrainingInputs, PanelExclusion, TrainingLabels, UpdateDirectionRule, Width, ArchitectureSpec, ActiveParameterCount, ForwardBackwardOperator, InitialMoments, NamedInitialTensors, InitialState, TrainingTransition, DiagnosticState32, LearnedState, ActualWork, DiagnosticCheckpoint, DiagnosticAdjacentBatch, DiagnosticAdjacentLabels, DiagnosticTrainingBatch, DiagnosticPairLabels, DiagnosticPairOutputs, DiagnosticAlignedOutputDerivative, DiagnosticAlignedParameterGradient, DiagnosticNuisanceOutputDerivative, DiagnosticNuisanceParameterGradient, DiagnosticTwinGradient, DiagnosticTwinUpdatedState, DiagnosticAdjacentPredictions, DiagnosticAdjacentAlignedError, DiagnosticAdjacentMeanError, DiagnosticAdjacentU, DiagnosticWork, FrozenWeights, CalibrationRotationEnsemble, CalibrationA, CalibrationB, CalibrationPredictedRawBenefit, EvalLayerInput1, EvalForwardTape1, EvalAttentionProbability1, EvalAttentionContraction1, EvalLayerOutput1, EvalLayerInput2, EvalForwardTape2, EvalAttentionProbability2, EvalAttentionContraction2, EvalLayerOutput2, EvalLayerInput3, EvalForwardTape3, EvalAttentionProbability3, EvalAttentionContraction3, EvalLayerOutput3, EvalLayerInput4, EvalForwardTape4, EvalAttentionProbability4, EvalAttentionContraction4, EvalLayerOutput4, OutputRetentionPolicy, ParameterGradientCoupling, SelectedFinalEvalState, Predictions, OutputRotationEnsemble, InvariantComponentError, HardProjectionRisk, SymmetryBreakingPower, SymmetryTargetAlignment, CalibratedRisk, OrthogonalOutputEnergy, RawMinusProjectedMse, CalibrationPredictionAbsError, CalibrationPredictionSignConsistent, RawRisk, TargetAlignedGain, AlignedSquaredError
def q12_factorial_edges : List (Nat × Nat) := [(0, 71),(0, 56),(1, 71),(1, 56),(2, 71),(2, 56),(3, 50),(50, 51),(50, 59),(50, 78),(50, 72),(50, 67),(50, 69),(50, 65),(50, 70),(50, 83),(50, 88),(50, 93),(50, 98),(50, 82),(50, 86),(50, 91),(50, 96),(50, 101),(50, 52),(50, 53),(50, 54),(50, 105),(4, 59),(4, 61),(4, 63),(4, 43),(79, 81),(79, 102),(80, 81),(80, 102),(21, 78),(21, 37),(5, 21),(5, 46),(81, 114),(81, 115),(78, 79),(78, 80),(37, 80),(6, 71),(6, 56),(61, 62),(61, 72),(61, 76),(62, 73),(62, 74),(62, 75),(72, 73),(72, 74),(72, 75),(72, 76),(66, 67),(67, 76),(67, 103),(60, 61),(60, 67),(60, 69),(60, 65),(60, 63),(60, 70),(60, 71),(7, 60),(68, 69),(69, 76),(69, 103),(64, 66),(64, 68),(64, 70),(65, 66),(65, 67),(65, 68),(65, 69),(65, 70),(65, 76),(57, 60),(63, 64),(63, 65),(70, 71),(8, 70),(71, 72),(71, 76),(85, 86),(90, 91),(95, 96),(100, 101),(84, 85),(89, 90),(94, 95),(99, 100),(83, 85),(83, 84),(88, 90),(88, 89),(93, 95),(93, 94),(98, 100),(98, 99),(82, 83),(82, 86),(87, 88),(87, 91),(92, 93),(92, 96),(97, 98),(97, 101),(86, 87),(91, 92),(91, 104),(96, 97),(101, 104),(22, 82),(22, 38),(22, 106),(9, 22),(9, 46),(38, 107),(38, 110),(38, 39),(29, 78),(29, 30),(29, 31),(29, 32),(29, 33),(30, 84),(30, 83),(31, 89),(31, 88),(32, 94),(32, 93),(33, 99),(33, 98),(10, 29),(11, 50),(52, 56),(12, 78),(12, 22),(12, 106),(77, 78),(77, 83),(77, 88),(77, 93),(77, 98),(77, 82),(77, 86),(77, 91),(77, 96),(77, 101),(77, 105),(13, 80),(13, 78),(13, 37),(13, 61),(13, 62),(13, 72),(13, 64),(13, 65),(13, 63),(13, 22),(13, 38),(13, 52),(13, 107),(13, 106),(13, 44),(13, 110),(13, 39),(14, 50),(15, 54),(53, 55),(55, 57),(55, 58),(16, 21),(16, 61),(16, 63),(16, 22),(16, 43),(107, 111),(107, 108),(107, 116),(17, 50),(17, 87),(17, 92),(17, 97),(17, 29),(17, 30),(17, 31),(17, 32),(17, 33),(17, 104),(17, 41),(58, 59),(58, 60),(58, 77),(18, 71),(18, 56),(27, 52),(54, 55),(19, 50),(20, 21),(20, 22),(20, 46),(43, 44),(43, 45),(102, 111),(106, 107),(106, 109),(106, 110),(23, 61),(23, 63),(23, 44),(44, 45),(24, 50),(105, 106),(113, 114),(113, 115),(25, 59),(25, 58),(25, 43),(104, 105),(26, 27),(28, 50),(28, 29),(28, 36),(28, 45),(28, 41),(109, 111),(109, 112),(109, 113),(109, 116),(110, 111),(110, 112),(110, 113),(110, 116),(110, 117),(39, 118),(39, 111),(39, 108),(39, 112),(39, 116),(39, 117),(117, 118),(34, 36),(36, 37),(36, 62),(36, 64),(36, 38),(36, 47),(35, 36),(45, 59),(45, 57),(45, 58),(45, 46),(45, 47),(47, 57),(47, 58),(41, 59),(41, 72),(41, 65),(41, 52),(40, 41),(42, 61),(42, 63),(42, 43),(56, 57),(56, 58),(48, 71),(48, 56),(49, 50)]
theorem q12_factorial_acyclic_order : respects q12_factorial_edges = true := by native_decide
-- No directed path: EvalTarget -> OutputRetentionPolicy.
def q12_factorial_reachable_0 : List Nat := [118,111,114,115,38,108,107,112,113,116,110,39,117]
theorem q12_factorial_closed_0 : closed q12_factorial_edges q12_factorial_reachable_0 = true := by native_decide
theorem q12_factorial_no_path_0 : ¬ DirectedPath q12_factorial_edges 38 102 := by
  apply closed_no_path q12_factorial_edges q12_factorial_reachable_0
  · native_decide
  · native_decide
  · exact closed_sound q12_factorial_edges q12_factorial_reachable_0 q12_factorial_closed_0
-- No directed path: EvalPanel -> CalibrationPredictedRawBenefit.
def q12_factorial_reachable_1 : List Nat := [118,111,114,115,85,90,95,100,84,89,94,99,83,88,93,98,82,87,92,97,86,91,96,101,22,38,108,107,112,106,105,113,116,104,109,110,39,117]
theorem q12_factorial_closed_1 : closed q12_factorial_edges q12_factorial_reachable_1 = true := by native_decide
theorem q12_factorial_no_path_1 : ¬ DirectedPath q12_factorial_edges 22 81 := by
  apply closed_no_path q12_factorial_edges q12_factorial_reachable_1
  · native_decide
  · native_decide
  · exact closed_sound q12_factorial_edges q12_factorial_reachable_1 q12_factorial_closed_1
-- No directed path: DiagnosticTwinRule -> LearnedState.
def q12_factorial_reachable_2 : List Nat := [73,74,72,75,70,8,71,76]
theorem q12_factorial_closed_2 : closed q12_factorial_edges q12_factorial_reachable_2 = true := by native_decide
theorem q12_factorial_no_path_2 : ¬ DirectedPath q12_factorial_edges 8 58 := by
  apply closed_no_path q12_factorial_edges q12_factorial_reachable_2
  · native_decide
  · native_decide
  · exact closed_sound q12_factorial_edges q12_factorial_reachable_2 q12_factorial_closed_2
-- No directed path: DiagnosticTwinRule -> DiagnosticCheckpoint.
def q12_factorial_reachable_3 : List Nat := [73,74,72,75,70,8,71,76]
theorem q12_factorial_closed_3 : closed q12_factorial_edges q12_factorial_reachable_3 = true := by native_decide
theorem q12_factorial_no_path_3 : ¬ DirectedPath q12_factorial_edges 8 60 := by
  apply closed_no_path q12_factorial_edges q12_factorial_reachable_3
  · native_decide
  · native_decide
  · exact closed_sound q12_factorial_edges q12_factorial_reachable_3 q12_factorial_closed_3
-- No directed path: DiagnosticAdjacentBatch -> DiagnosticTwinUpdatedState.
def q12_factorial_reachable_4 : List Nat := [73,61,62,74,72,75,76]
theorem q12_factorial_closed_4 : closed q12_factorial_edges q12_factorial_reachable_4 = true := by native_decide
theorem q12_factorial_no_path_4 : ¬ DirectedPath q12_factorial_edges 61 71 := by
  apply closed_no_path q12_factorial_edges q12_factorial_reachable_4
  · native_decide
  · native_decide
  · exact closed_sound q12_factorial_edges q12_factorial_reachable_4 q12_factorial_closed_4
-- No directed path: LearnedState -> DiagnosticState32.
def q12_factorial_reachable_5 : List Nat := [59,118,111,79,80,81,114,115,78,73,61,62,74,72,75,66,67,60,68,69,64,65,63,70,71,76,85,90,95,100,84,89,94,99,83,88,93,98,82,87,92,97,86,91,96,101,77,108,107,58,112,102,106,103,105,113,116,104,109,110,117]
theorem q12_factorial_closed_5 : closed q12_factorial_edges q12_factorial_reachable_5 = true := by native_decide
theorem q12_factorial_no_path_5 : ¬ DirectedPath q12_factorial_edges 58 57 := by
  apply closed_no_path q12_factorial_edges q12_factorial_reachable_5
  · native_decide
  · native_decide
  · exact closed_sound q12_factorial_edges q12_factorial_reachable_5 q12_factorial_closed_5
-- No directed path: ParameterGradientCoupling -> CalibratedRisk.
def q12_factorial_reachable_6 : List Nat := [103]
theorem q12_factorial_closed_6 : closed q12_factorial_edges q12_factorial_reachable_6 = true := by native_decide
theorem q12_factorial_no_path_6 : ¬ DirectedPath q12_factorial_edges 103 111 := by
  apply closed_no_path q12_factorial_edges q12_factorial_reachable_6
  · native_decide
  · native_decide
  · exact closed_sound q12_factorial_edges q12_factorial_reachable_6 q12_factorial_closed_6
-- No directed path: TargetBrokenPower -> TrainingInputs.
def q12_factorial_reachable_7 : List Nat := [59,118,111,79,80,81,114,115,78,37,73,61,62,74,72,75,66,67,60,68,69,64,65,57,63,70,71,76,85,90,95,100,84,89,94,99,83,88,93,98,82,87,92,97,86,91,96,101,38,77,108,107,58,112,102,106,103,105,113,116,104,109,110,39,117,34,36,47]
theorem q12_factorial_closed_7 : closed q12_factorial_edges q12_factorial_reachable_7 = true := by native_decide
theorem q12_factorial_no_path_7 : ¬ DirectedPath q12_factorial_edges 34 45 := by
  apply closed_no_path q12_factorial_edges q12_factorial_reachable_7
  · native_decide
  · native_decide
  · exact closed_sound q12_factorial_edges q12_factorial_reachable_7 q12_factorial_closed_7
-- Topological order: AdamBeta1, AdamBeta2, AdamEpsilon, ArchitectureRelation, BatchSize, DecayPolicy, EvaluationMaskSchedule, FFNWidth, HeadCount, InputLaw, LayerCount, LearningRate, LossObjective, NormPolicy, OrderedBatch, PositionalTying, SiteGeometry, State_t, TeacherChart, TargetMap, TerminalReadoutAccess, EvaluationLayerSupport, TrainingAnchorMode, TrainingInputs, TrainingLabels, TrainingMaskSchedule, TrainingLayerSupport, TrainingAnchorLogitMultiplicity, TrainingMask1, TrainingMask2, TrainingMask3, TrainingMask4, UpdateDirectionRule, Width, ArchitectureSpec, ActiveParameterCount, LayerInput1, ForwardTape1, AttentionProbability1, AttentionContraction1, LayerOutput1, LayerInput2, ForwardTape2, AttentionProbability2, AttentionContraction2, LayerOutput2, LayerInput3, ForwardTape3, AttentionProbability3, AttentionContraction3, LayerOutput3, LayerInput4, ForwardTape4, AttentionProbability4, AttentionContraction4, LayerOutput4, SelectedFinalTrainingState, TrainingPrediction, OutputLossGradient, FinalHiddenGradient, BackwardGradient4, BackwardGradient3, BackwardGradient2, BackwardGradient1, EmbeddingGradient, ReadoutGradient, ParameterGradient, UpdatedOptimizerMoments, NativeAdaptiveVector, AdaptiveUpdateNorm, AppliedAdaptiveUpdate, State_next
def q3_anchor_step_edges : List (Nat × Nat) := [(0, 67),(1, 67),(2, 68),(69, 70),(70, 71),(3, 34),(34, 35),(34, 69),(34, 59),(34, 37),(34, 42),(34, 47),(34, 52),(34, 36),(34, 40),(34, 45),(34, 50),(34, 55),(34, 57),(39, 40),(44, 45),(49, 50),(54, 55),(38, 39),(43, 44),(48, 49),(53, 54),(63, 64),(63, 66),(62, 63),(62, 66),(61, 62),(61, 66),(60, 61),(60, 66),(5, 71),(64, 66),(6, 21),(7, 34),(59, 62),(59, 60),(37, 39),(37, 38),(37, 63),(42, 44),(42, 43),(42, 62),(47, 49),(47, 48),(47, 61),(52, 54),(52, 53),(52, 60),(8, 34),(10, 34),(10, 63),(10, 62),(10, 61),(10, 60),(10, 21),(10, 41),(10, 46),(10, 51),(10, 56),(10, 26),(10, 28),(10, 29),(10, 30),(10, 31),(36, 37),(36, 40),(41, 42),(41, 45),(46, 47),(46, 50),(51, 52),(51, 55),(40, 41),(45, 46),(45, 56),(50, 51),(55, 56),(11, 68),(11, 71),(12, 58),(68, 69),(68, 70),(13, 34),(14, 23),(58, 59),(58, 65),(66, 67),(15, 34),(65, 66),(56, 59),(56, 65),(56, 57),(16, 34),(16, 21),(16, 19),(16, 27),(16, 23),(16, 26),(17, 64),(17, 59),(17, 37),(17, 42),(17, 47),(17, 52),(17, 36),(17, 40),(17, 45),(17, 50),(17, 55),(17, 65),(17, 71),(17, 57),(17, 67),(19, 24),(18, 19),(20, 21),(20, 26),(27, 37),(27, 42),(27, 47),(27, 52),(22, 27),(22, 26),(23, 64),(23, 36),(23, 24),(24, 58),(26, 27),(26, 28),(26, 29),(26, 30),(26, 31),(28, 38),(28, 37),(29, 43),(29, 42),(30, 48),(30, 47),(31, 53),(31, 52),(25, 26),(57, 58),(32, 70),(67, 70),(67, 68),(67, 71),(33, 34)]
theorem q3_anchor_step_acyclic_order : respects q3_anchor_step_edges = true := by native_decide
-- Topological order: AdamBeta1, AdamBeta2, AdamEpsilon, ArchitectureRelation, BatchSize, DecayPolicy, EvaluationMaskSchedule, FFNWidth, GroupAction, HeadCount, InputLaw, LayerCount, LearningRate, NormPolicy, OrderedBatch, PairedRotationSeed, PairedTrainingRotation, PositionalTying, SelectivePenaltyLambda, LossObjective, SiteGeometry, EvaluationLayerSupport, State_t, TargetBrokenPower, TeacherChart, TargetMap, TrainingInputs, TrainingLabels, TrainingMaskSchedule, TrainingLayerSupport, TrainingMask1, TrainingMask2, TrainingMask3, TrainingMask4, UpdateDirectionRule, Width, ArchitectureSpec, ActiveParameterCount, LayerInput1, ForwardTape1, AttentionProbability1, AttentionContraction1, LayerOutput1, LayerInput2, ForwardTape2, AttentionProbability2, AttentionContraction2, LayerOutput2, LayerInput3, ForwardTape3, AttentionProbability3, AttentionContraction3, LayerOutput3, LayerInput4, ForwardTape4, AttentionProbability4, AttentionContraction4, LayerOutput4, SelectedFinalTrainingState, TrainingPrediction, TrainingPairResidual, OutputLossGradient, FinalHiddenGradient, BackwardGradient4, BackwardGradient3, BackwardGradient2, BackwardGradient1, EmbeddingGradient, ReadoutGradient, ParameterGradient, UpdatedOptimizerMoments, NativeAdaptiveVector, AdaptiveUpdateNorm, AppliedAdaptiveUpdate, State_next
def q12_factorial_step_edges : List (Nat × Nat) := [(0, 70),(1, 70),(2, 71),(72, 73),(73, 74),(3, 36),(36, 37),(36, 72),(36, 62),(36, 39),(36, 44),(36, 49),(36, 54),(36, 38),(36, 42),(36, 47),(36, 52),(36, 57),(36, 59),(41, 42),(46, 47),(51, 52),(56, 57),(40, 41),(45, 46),(50, 51),(55, 56),(66, 67),(66, 69),(65, 66),(65, 69),(64, 65),(64, 69),(63, 64),(63, 69),(5, 74),(67, 69),(6, 21),(7, 36),(62, 65),(62, 63),(39, 41),(39, 40),(39, 66),(44, 46),(44, 45),(44, 65),(49, 51),(49, 50),(49, 64),(54, 56),(54, 55),(54, 63),(8, 16),(9, 36),(11, 36),(11, 66),(11, 65),(11, 64),(11, 63),(11, 21),(11, 43),(11, 48),(11, 53),(11, 58),(11, 29),(11, 30),(11, 31),(11, 32),(11, 33),(38, 39),(38, 42),(43, 44),(43, 47),(48, 49),(48, 52),(53, 54),(53, 57),(42, 43),(47, 48),(47, 58),(52, 53),(57, 58),(12, 71),(12, 74),(19, 61),(71, 72),(71, 73),(13, 36),(14, 16),(14, 26),(61, 62),(61, 68),(15, 16),(16, 26),(16, 60),(69, 70),(17, 36),(68, 69),(58, 62),(58, 68),(58, 59),(18, 19),(20, 36),(20, 21),(20, 25),(20, 26),(20, 29),(22, 67),(22, 62),(22, 39),(22, 44),(22, 49),(22, 54),(22, 38),(22, 42),(22, 47),(22, 52),(22, 57),(22, 68),(22, 74),(22, 59),(22, 70),(23, 25),(25, 27),(24, 25),(26, 67),(26, 38),(26, 27),(27, 61),(27, 60),(29, 30),(29, 31),(29, 32),(29, 33),(30, 40),(30, 39),(31, 45),(31, 44),(32, 50),(32, 49),(33, 55),(33, 54),(28, 29),(60, 61),(59, 61),(59, 60),(34, 73),(70, 73),(70, 71),(70, 74),(35, 36)]
theorem q12_factorial_step_acyclic_order : respects q12_factorial_step_edges = true := by native_decide
