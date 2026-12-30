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

-- Topological order: AdamBeta1, AdamBeta2, AdamEpsilon, ArchitectureRelation, BatchSize, DecayPolicy, EvaluationMaskSchedule, FFNWidth, HeadCount, InitSeed, InputLaw, LayerCount, LearningRate, LossObjective, NormPolicy, PositionalTying, PrefixAnchorPolicy, RequestedUpdates, SiteGeometry, EvalPanel, TeacherChart, BasisFunctions, TargetMap, EvalTarget, TerminalReadoutAccess, EvaluationLayerSupport, EvaluationMask1, EvaluationMask2, EvaluationMask3, EvaluationMask4, TrainingMaskSchedule, TrainingLayerSupport, NormalizedPrefixColorClass, TrainingPoolSeed, OrderedBatchStream, TrainingInputs, TrainingLabels, UpdateDirectionRule, Width, ArchitectureSpec, ActiveParameterCount, ForwardBackwardOperator, InitialMoments, NamedInitialTensors, InitialState, TrainingTransition, LearnedState, ActualWork, FrozenWeights, EvalLayerInput1, EvalForwardTape1, EvalAttentionProbability1, EvalAttentionContraction1, EvalLayerOutput1, EvalLayerInput2, EvalForwardTape2, EvalAttentionProbability2, EvalAttentionContraction2, EvalLayerOutput2, EvalLayerInput3, EvalForwardTape3, EvalAttentionProbability3, EvalAttentionContraction3, EvalLayerOutput3, EvalLayerInput4, EvalForwardTape4, EvalAttentionProbability4, EvalAttentionContraction4, EvalLayerOutput4, SelectedFinalEvalState, Predictions, InteriorOrderAmplitude, InvariantAmplitude, MaximumInteriorSwapResponse, Mse, CompetenceGuard, SiteLinearCoefficients, NonlinearPredictionPower, SelectiveAddressingGuard
def q3_depth_edges : List (Nat × Nat) := [(0, 45),(1, 45),(2, 45),(3, 39),(39, 40),(39, 47),(39, 50),(39, 55),(39, 60),(39, 65),(39, 49),(39, 53),(39, 58),(39, 63),(39, 68),(39, 41),(39, 42),(39, 43),(39, 70),(21, 71),(21, 72),(4, 47),(4, 34),(5, 45),(52, 53),(57, 58),(62, 63),(67, 68),(51, 52),(56, 57),(61, 62),(66, 67),(50, 52),(50, 51),(55, 57),(55, 56),(60, 62),(60, 61),(65, 67),(65, 66),(49, 50),(49, 53),(54, 55),(54, 58),(59, 60),(59, 63),(64, 65),(64, 68),(53, 54),(58, 59),(58, 69),(63, 64),(68, 69),(19, 21),(19, 49),(19, 23),(19, 73),(19, 77),(19, 76),(23, 74),(25, 26),(25, 27),(25, 28),(25, 29),(26, 51),(26, 50),(27, 56),(27, 55),(28, 61),(28, 60),(29, 66),(29, 65),(6, 25),(7, 39),(41, 45),(48, 50),(48, 55),(48, 60),(48, 65),(48, 49),(48, 53),(48, 58),(48, 63),(48, 68),(48, 70),(8, 39),(9, 43),(42, 44),(44, 46),(10, 19),(10, 32),(10, 34),(71, 75),(72, 75),(11, 39),(11, 54),(11, 59),(11, 64),(11, 25),(11, 26),(11, 27),(11, 28),(11, 29),(11, 32),(11, 69),(11, 31),(46, 47),(46, 48),(12, 45),(13, 41),(74, 75),(43, 44),(14, 39),(34, 35),(15, 39),(70, 71),(70, 72),(70, 73),(70, 74),(70, 77),(70, 76),(16, 39),(16, 25),(16, 32),(16, 31),(17, 47),(17, 46),(17, 34),(69, 70),(18, 39),(18, 21),(18, 19),(18, 25),(18, 73),(18, 32),(18, 22),(18, 35),(18, 31),(76, 77),(76, 78),(22, 23),(22, 36),(20, 21),(20, 22),(24, 25),(24, 32),(24, 31),(35, 47),(35, 46),(35, 36),(36, 46),(31, 47),(31, 41),(31, 32),(30, 31),(33, 34),(45, 46),(37, 45),(38, 39)]
theorem q3_depth_acyclic_order : respects q3_depth_edges = true := by native_decide
-- Topological order: AdamBeta1, AdamBeta2, AdamEpsilon, ArchitectureRelation, BatchSize, CalibrationPanelSeed, DecayPolicy, EvalPanelSeed, EvaluationMaskSchedule, FFNWidth, FrozenOutputAuditProtocol, GroupAction, HeadCount, InitSeed, InputLaw, LayerCount, LearningRate, NormPolicy, OrbitPartition, CalibrationPanel, EvalPanel, PairedRotationSeed, PositionalTying, RequestedUpdates, SelectivePenaltyLambda, LossObjective, SiteGeometry, EvaluationLayerSupport, EvaluationMask1, EvaluationMask2, TeacherChart, TargetMap, CalibrationTarget, EvalTarget, SymmetryTargetPower, TrainingMaskSchedule, TrainingLayerSupport, TrainingPoolSeed, OrderedBatchStream, PairedTrainingRotation, TrainingInputs, PanelExclusion, TrainingLabels, UpdateDirectionRule, Width, ArchitectureSpec, ActiveParameterCount, ForwardBackwardOperator, InitialMoments, NamedInitialTensors, InitialState, TrainingTransition, LearnedState, ActualWork, FrozenWeights, CalibrationRotationEnsemble, CalibrationA, CalibrationB, EvalLayerInput1, EvalForwardTape1, EvalAttentionProbability1, EvalAttentionContraction1, EvalLayerOutput1, EvalLayerInput2, EvalForwardTape2, EvalAttentionProbability2, EvalAttentionContraction2, EvalLayerOutput2, OutputRetentionPolicy, SelectedFinalEvalState, Predictions, OutputRotationEnsemble, InvariantComponentError, HardProjectionRisk, SymmetryBreakingPower, SymmetryTargetAlignment, CalibratedRisk, OrthogonalOutputEnergy, RawMinusProjectedMse, RawRisk, TargetAlignedGain, AlignedSquaredError
def q12_selective_edges : List (Nat × Nat) := [(0, 51),(1, 51),(2, 51),(3, 45),(45, 46),(45, 53),(45, 55),(45, 59),(45, 64),(45, 58),(45, 62),(45, 67),(45, 47),(45, 48),(45, 49),(45, 70),(4, 53),(4, 38),(56, 68),(57, 68),(19, 55),(19, 32),(5, 19),(5, 41),(55, 56),(55, 57),(32, 57),(6, 51),(61, 62),(66, 67),(60, 61),(65, 66),(59, 61),(59, 60),(64, 66),(64, 65),(58, 59),(58, 62),(63, 64),(63, 67),(62, 63),(67, 69),(20, 58),(20, 33),(20, 71),(7, 20),(7, 41),(33, 72),(33, 75),(33, 34),(27, 55),(27, 28),(27, 29),(28, 60),(28, 59),(29, 65),(29, 64),(8, 27),(9, 45),(47, 51),(10, 55),(10, 20),(10, 71),(54, 55),(54, 59),(54, 64),(54, 58),(54, 62),(54, 67),(54, 70),(11, 57),(11, 55),(11, 32),(11, 20),(11, 33),(11, 47),(11, 72),(11, 71),(11, 39),(11, 75),(11, 34),(12, 45),(13, 49),(48, 50),(50, 52),(14, 19),(14, 20),(14, 38),(72, 76),(72, 73),(72, 79),(15, 45),(15, 63),(15, 27),(15, 28),(15, 29),(15, 69),(15, 36),(52, 53),(52, 54),(16, 51),(25, 47),(49, 50),(17, 45),(18, 19),(18, 20),(18, 41),(38, 39),(38, 40),(68, 76),(71, 72),(71, 74),(71, 75),(21, 39),(39, 40),(22, 45),(70, 71),(23, 53),(23, 52),(23, 38),(69, 70),(24, 25),(26, 45),(26, 27),(26, 31),(26, 40),(26, 36),(74, 76),(74, 77),(74, 78),(74, 79),(75, 76),(75, 77),(75, 78),(75, 79),(75, 80),(34, 81),(34, 76),(34, 73),(34, 77),(34, 79),(34, 80),(80, 81),(31, 32),(31, 33),(31, 42),(30, 31),(40, 53),(40, 52),(40, 41),(40, 42),(42, 52),(36, 53),(36, 47),(35, 36),(37, 38),(51, 52),(43, 51),(44, 45)]
theorem q12_selective_acyclic_order : respects q12_selective_edges = true := by native_decide
-- No directed path from EvalPanel to OutputRetentionPolicy.
def q12_selective_reachable_0 : List Nat := [81,76,61,66,60,65,59,64,58,63,62,67,20,33,73,72,77,71,70,78,79,69,74,75,34,80]
theorem q12_selective_closed_0 : closed q12_selective_edges q12_selective_reachable_0 = true := by native_decide
theorem q12_selective_excludes_0 : (q12_selective_reachable_0.contains 20 && !q12_selective_reachable_0.contains 68) = true := by native_decide
theorem q12_selective_no_path_0 : ¬ DirectedPath q12_selective_edges 20 68 := by
  apply closed_no_path q12_selective_edges q12_selective_reachable_0
  · native_decide
  · native_decide
  · exact closed_sound q12_selective_edges q12_selective_reachable_0 q12_selective_closed_0
-- No directed path from EvalTarget to OutputRetentionPolicy.
def q12_selective_reachable_1 : List Nat := [81,76,33,73,72,77,78,79,75,34,80]
theorem q12_selective_closed_1 : closed q12_selective_edges q12_selective_reachable_1 = true := by native_decide
theorem q12_selective_excludes_1 : (q12_selective_reachable_1.contains 33 && !q12_selective_reachable_1.contains 68) = true := by native_decide
theorem q12_selective_no_path_1 : ¬ DirectedPath q12_selective_edges 33 68 := by
  apply closed_no_path q12_selective_edges q12_selective_reachable_1
  · native_decide
  · native_decide
  · exact closed_sound q12_selective_edges q12_selective_reachable_1 q12_selective_closed_1
-- No directed path from SelectivePenaltyLambda to TrainingInputs.
def q12_selective_reachable_2 : List Nat := [53,81,76,56,57,55,61,66,60,65,59,64,58,63,62,67,47,54,73,72,52,25,77,68,71,70,78,79,69,24,74,75,80,51]
theorem q12_selective_closed_2 : closed q12_selective_edges q12_selective_reachable_2 = true := by native_decide
theorem q12_selective_excludes_2 : (q12_selective_reachable_2.contains 24 && !q12_selective_reachable_2.contains 40) = true := by native_decide
theorem q12_selective_no_path_2 : ¬ DirectedPath q12_selective_edges 24 40 := by
  apply closed_no_path q12_selective_edges q12_selective_reachable_2
  · native_decide
  · native_decide
  · exact closed_sound q12_selective_edges q12_selective_reachable_2 q12_selective_closed_2
-- Topological order: AdamBeta1, AdamBeta2, AdamEpsilon, ArchitectureRelation, BatchSize, CheckpointCursor, DecayPolicy, EvalPanelSeed, EvaluationMaskSchedule, FFNWidth, FrozenCheckpointClock, FrozenWeights, HeadCount, InputLaw, LayerCount, LearningRate, LossObjective, NormPolicy, OrbitPartition, EvalPanel, PositionalTying, SiteGeometry, BasisFunctions, EvaluationLayerSupport, Gram, GramGate, StoredOptimizerMoments, State_32, SourceStateGuard, TeacherChart, TargetMap, EvalTarget, TrainingMaskSchedule, TrainingLayerSupport, TrainingPoolSeed, TrajectoryHorizon, OrderedBatchStream, OrderedBatch_33, OrderedBatch_34, OrderedBatch_35, OrderedBatch_36, OrderedBatch_37, OrderedBatch_38, OrderedBatch_39, OrderedBatch_40, TrajectoryStreamGuard, UpdateDirectionRule, Width, ArchitectureSpec, ActiveParameterCount, ForwardBackwardOperator, FrozenEvaluationOperator, ParameterGradient_33, Predictions_32, AlongCoeff_32, Mse_32, OffCoeff_32, UpdatedOptimizerMoments_33, NativeAdaptiveVector_33, AdaptiveUpdateNorm_33, AppliedAdaptiveUpdate_33, State_33, ParameterGradient_34, Predictions_33, AlongCoeff_33, Mse_33, OffCoeff_33, UpdatedOptimizerMoments_34, NativeAdaptiveVector_34, AdaptiveUpdateNorm_34, AppliedAdaptiveUpdate_34, State_34, ParameterGradient_35, UpdatedOptimizerMoments_35, NativeAdaptiveVector_35, AdaptiveUpdateNorm_35, AppliedAdaptiveUpdate_35, State_35, ParameterGradient_36, UpdatedOptimizerMoments_36, NativeAdaptiveVector_36, AdaptiveUpdateNorm_36, AppliedAdaptiveUpdate_36, State_36, ParameterGradient_37, UpdatedOptimizerMoments_37, NativeAdaptiveVector_37, AdaptiveUpdateNorm_37, AppliedAdaptiveUpdate_37, State_37, ParameterGradient_38, UpdatedOptimizerMoments_38, NativeAdaptiveVector_38, AdaptiveUpdateNorm_38, AppliedAdaptiveUpdate_38, State_38, ParameterGradient_39, UpdatedOptimizerMoments_39, NativeAdaptiveVector_39, AdaptiveUpdateNorm_39, AppliedAdaptiveUpdate_39, State_39, ParameterGradient_40, UpdatedOptimizerMoments_40, NativeAdaptiveVector_40, AdaptiveUpdateNorm_40, AppliedAdaptiveUpdate_40, State_40, ActualWork, Predictions_40, AlongCoeff_40, Mse_40, OffCoeff_40, TrajectoryNormGuard
def q4_trajectory_edges : List (Nat × Nat) := [(0, 57),(0, 67),(0, 73),(0, 79),(0, 85),(0, 91),(0, 97),(0, 103),(1, 57),(1, 67),(1, 73),(1, 79),(1, 85),(1, 91),(1, 97),(1, 103),(2, 58),(2, 68),(2, 74),(2, 80),(2, 86),(2, 92),(2, 98),(2, 104),(59, 60),(59, 113),(69, 70),(69, 113),(75, 76),(75, 113),(81, 82),(81, 113),(87, 88),(87, 113),(93, 94),(93, 113),(99, 100),(99, 113),(105, 106),(105, 113),(60, 61),(60, 113),(70, 71),(70, 113),(76, 77),(76, 113),(82, 83),(82, 113),(88, 89),(88, 113),(94, 95),(94, 113),(100, 101),(100, 113),(106, 107),(106, 113),(3, 48),(48, 49),(48, 108),(48, 59),(48, 69),(48, 75),(48, 81),(48, 87),(48, 93),(48, 99),(48, 105),(48, 50),(48, 51),(22, 54),(22, 64),(22, 110),(22, 24),(22, 56),(22, 66),(22, 112),(4, 108),(4, 36),(5, 36),(5, 27),(6, 61),(6, 71),(6, 77),(6, 83),(6, 89),(6, 95),(6, 101),(6, 107),(19, 108),(19, 22),(19, 31),(19, 53),(19, 63),(19, 109),(19, 45),(7, 19),(31, 55),(31, 65),(31, 111),(23, 51),(8, 23),(9, 48),(50, 52),(50, 62),(50, 72),(50, 78),(50, 84),(50, 90),(50, 96),(50, 102),(10, 28),(10, 27),(51, 53),(51, 63),(51, 109),(11, 27),(24, 54),(24, 64),(24, 110),(24, 25),(24, 56),(24, 66),(24, 112),(12, 48),(13, 19),(13, 36),(14, 48),(14, 23),(14, 33),(15, 58),(15, 68),(15, 74),(15, 80),(15, 86),(15, 92),(15, 98),(15, 104),(15, 61),(15, 71),(15, 77),(15, 83),(15, 89),(15, 95),(15, 101),(15, 107),(16, 50),(58, 59),(58, 60),(68, 69),(68, 70),(74, 75),(74, 76),(80, 81),(80, 82),(86, 87),(86, 88),(92, 93),(92, 94),(98, 99),(98, 100),(104, 105),(104, 106),(17, 48),(18, 19),(18, 45),(36, 37),(36, 38),(36, 39),(36, 40),(36, 41),(36, 42),(36, 43),(36, 44),(36, 45),(37, 52),(38, 62),(39, 72),(40, 78),(41, 84),(42, 90),(43, 96),(44, 102),(52, 57),(62, 67),(72, 73),(78, 79),(84, 85),(90, 91),(96, 97),(102, 103),(20, 48),(53, 54),(53, 55),(53, 56),(63, 64),(63, 65),(63, 66),(109, 110),(109, 111),(109, 112),(21, 48),(21, 22),(21, 23),(21, 30),(21, 33),(27, 52),(27, 53),(27, 28),(27, 61),(27, 57),(61, 62),(61, 63),(61, 71),(61, 67),(71, 72),(71, 77),(71, 73),(77, 78),(77, 83),(77, 79),(83, 84),(83, 89),(83, 85),(89, 90),(89, 95),(89, 91),(95, 96),(95, 101),(95, 97),(101, 102),(101, 107),(101, 103),(107, 108),(107, 109),(26, 27),(30, 31),(30, 52),(30, 62),(30, 72),(30, 78),(30, 84),(30, 90),(30, 96),(30, 102),(29, 30),(33, 108),(33, 50),(32, 33),(34, 36),(35, 108),(35, 36),(46, 60),(46, 70),(46, 76),(46, 82),(46, 88),(46, 94),(46, 100),(46, 106),(57, 60),(57, 58),(57, 61),(67, 70),(67, 68),(67, 71),(73, 76),(73, 74),(73, 77),(79, 82),(79, 80),(79, 83),(85, 88),(85, 86),(85, 89),(91, 94),(91, 92),(91, 95),(97, 100),(97, 98),(97, 101),(103, 106),(103, 104),(103, 107),(47, 48)]
theorem q4_trajectory_acyclic_order : respects q4_trajectory_edges = true := by native_decide
-- No directed path from UpdateDirectionRule to State_32.
def q4_trajectory_reachable_0 : List Nat := [108,69,75,81,87,93,99,105,64,110,60,70,76,82,88,94,100,106,65,111,68,74,80,86,92,98,104,66,112,62,72,78,84,90,96,102,63,109,61,71,77,83,89,95,101,107,113,46,67,73,79,85,91,97,103]
theorem q4_trajectory_closed_0 : closed q4_trajectory_edges q4_trajectory_reachable_0 = true := by native_decide
theorem q4_trajectory_excludes_0 : (q4_trajectory_reachable_0.contains 46 && !q4_trajectory_reachable_0.contains 27) = true := by native_decide
theorem q4_trajectory_no_path_0 : ¬ DirectedPath q4_trajectory_edges 46 27 := by
  apply closed_no_path q4_trajectory_edges q4_trajectory_reachable_0
  · native_decide
  · native_decide
  · exact closed_sound q4_trajectory_edges q4_trajectory_reachable_0 q4_trajectory_closed_0
-- No directed path from UpdateDirectionRule to OrderedBatchStream.
def q4_trajectory_reachable_1 : List Nat := [108,69,75,81,87,93,99,105,64,110,60,70,76,82,88,94,100,106,65,111,68,74,80,86,92,98,104,66,112,62,72,78,84,90,96,102,63,109,61,71,77,83,89,95,101,107,113,46,67,73,79,85,91,97,103]
theorem q4_trajectory_closed_1 : closed q4_trajectory_edges q4_trajectory_reachable_1 = true := by native_decide
theorem q4_trajectory_excludes_1 : (q4_trajectory_reachable_1.contains 46 && !q4_trajectory_reachable_1.contains 36) = true := by native_decide
theorem q4_trajectory_no_path_1 : ¬ DirectedPath q4_trajectory_edges 46 36 := by
  apply closed_no_path q4_trajectory_edges q4_trajectory_reachable_1
  · native_decide
  · native_decide
  · exact closed_sound q4_trajectory_edges q4_trajectory_reachable_1 q4_trajectory_closed_1
-- No directed path from State_40 to State_33.
def q4_trajectory_reachable_2 : List Nat := [108,110,111,112,109,107]
theorem q4_trajectory_closed_2 : closed q4_trajectory_edges q4_trajectory_reachable_2 = true := by native_decide
theorem q4_trajectory_excludes_2 : (q4_trajectory_reachable_2.contains 107 && !q4_trajectory_reachable_2.contains 61) = true := by native_decide
theorem q4_trajectory_no_path_2 : ¬ DirectedPath q4_trajectory_edges 107 61 := by
  apply closed_no_path q4_trajectory_edges q4_trajectory_reachable_2
  · native_decide
  · native_decide
  · exact closed_sound q4_trajectory_edges q4_trajectory_reachable_2 q4_trajectory_closed_2
