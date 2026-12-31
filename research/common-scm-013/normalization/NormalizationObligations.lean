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

-- Topological order: AdamBeta1, AdamBeta2, AdamEpsilon, ArchitectureRelation, BatchSize, DecayPolicy, EvalPanelSeed, EvaluationMaskSchedule, FFNWidth, GroupAction, HeadCount, InitSeed, InputLaw, LayerCount, LearningRate, LossObjective, NormPolicy, ChannelMeanProjection, NormalizerDenominatorRule, OrbitPartition, EvalPanel, PositionalTying, RequestedUpdates, SiteGeometry, BasisFunctions, EvaluationLayerSupport, EvaluationMask1, EvaluationMask2, Gram, GramGate, TeacherChart, TargetChartCoefficients, TargetMap, EvalTarget, TrainingMaskSchedule, TrainingLayerSupport, SharedSpatialEquivarianceLaw, TrainingPoolSeed, OrderedBatchStream, TrainingInputs, NormalizationDataOrderWitness, PanelExclusion, TrainingLabels, UpdateDirectionRule, Width, ArchitectureSpec, ActiveParameterCount, ForwardBackwardOperator, FrozenEvaluationOperator, InitialMoments, NamedInitialTensors, InitialState, InitialEvaluationTape, NormalizationChannelEnergy_0, NormalizationFinalSiteMeanEnergyFraction_0, NormalizationFirstSiteMeanEnergyFraction_0, NormalizationMatchedInitWitness, Predictions_0, Mse_0, RawInner_0, AlongCoeff_0, OffCoeff_0, NormalizationTargetPerpendicular_0, TemplateError_0, TemplateResidual_0, TrainingTransition, LearnedState, ActualWork, FrozenWeights, EvalLayerInput1, EvalForwardTape1, EvalAttentionProbability1, EvalAttentionContraction1, EvalLayerOutput1, EvalLayerInput2, EvalForwardTape2, EvalAttentionProbability2, EvalAttentionContraction2, EvalLayerOutput2, NormalizationCheckpointWitness, NormalizationMaskWitness, SelectedFinalEvalState, EvalFinalNormalizationTape, NormalizationChannelEnergy_32, NormalizationFinalSiteMeanEnergyFraction_32, NormalizationFirstSiteMeanEnergyFraction_32, Predictions, Mse_32, RawInner_32, AlongCoeff_32, OffCoeff_32, NormalizationOffGain, NormalizationTargetPerpendicular_32, TemplateError_32, TemplateResidual_32, NormalizationRiskIdentityWitness
def q4_normalization_edges : List (Nat × Nat) := [(67, 79),(0, 65),(1, 65),(2, 65),(60, 62),(60, 63),(60, 64),(89, 92),(89, 93),(89, 94),(3, 45),(3, 36),(45, 46),(45, 67),(45, 82),(45, 70),(45, 75),(45, 69),(45, 73),(45, 78),(45, 47),(45, 48),(45, 49),(45, 50),(45, 86),(24, 28),(24, 59),(24, 88),(24, 64),(24, 94),(4, 67),(4, 38),(17, 82),(17, 70),(17, 75),(17, 47),(17, 48),(17, 36),(5, 65),(72, 73),(77, 78),(71, 72),(71, 80),(76, 77),(76, 80),(82, 83),(82, 86),(70, 72),(70, 71),(70, 83),(75, 77),(75, 76),(75, 83),(69, 70),(69, 73),(74, 75),(74, 78),(73, 74),(78, 81),(20, 24),(20, 69),(20, 33),(20, 52),(20, 79),(6, 20),(6, 41),(33, 58),(33, 87),(25, 26),(25, 27),(25, 48),(25, 80),(25, 36),(26, 71),(26, 70),(27, 76),(27, 75),(7, 25),(8, 45),(47, 65),(48, 52),(68, 82),(68, 70),(68, 75),(68, 69),(68, 73),(68, 78),(68, 86),(28, 60),(28, 89),(28, 29),(28, 95),(28, 61),(28, 90),(28, 63),(28, 93),(9, 36),(10, 45),(11, 50),(52, 53),(52, 80),(52, 57),(49, 51),(49, 56),(51, 52),(51, 66),(51, 79),(12, 20),(12, 38),(13, 45),(13, 74),(13, 25),(13, 26),(13, 27),(13, 81),(13, 35),(66, 67),(66, 68),(66, 79),(14, 65),(15, 47),(58, 95),(87, 95),(50, 51),(50, 56),(16, 17),(16, 79),(16, 18),(53, 54),(53, 55),(83, 84),(83, 85),(18, 82),(18, 70),(18, 75),(18, 47),(18, 48),(18, 36),(61, 91),(61, 62),(61, 63),(61, 64),(90, 91),(90, 92),(90, 93),(90, 94),(19, 20),(19, 41),(38, 40),(38, 39),(21, 45),(21, 36),(86, 87),(86, 88),(86, 94),(57, 58),(57, 59),(57, 64),(59, 60),(59, 61),(88, 89),(88, 90),(22, 67),(22, 66),(22, 38),(81, 82),(23, 45),(23, 24),(23, 25),(23, 36),(23, 32),(23, 39),(23, 35),(31, 62),(31, 92),(31, 63),(31, 93),(32, 33),(32, 42),(30, 31),(30, 32),(63, 95),(93, 95),(64, 95),(94, 95),(39, 67),(39, 66),(39, 40),(39, 41),(39, 42),(42, 66),(35, 67),(35, 47),(35, 36),(34, 35),(37, 38),(65, 66),(43, 65),(44, 45)]
theorem q4_normalization_acyclic_order : respects q4_normalization_edges = true := by native_decide
-- No directed path: NormPolicy -> NamedInitialTensors.
def q4_normalization_reachable_0 : List Nat := [67,60,89,17,72,77,71,76,82,70,75,69,74,73,78,47,48,68,52,66,58,87,16,53,83,79,54,84,55,85,80,91,95,62,92,18,61,90,86,57,59,88,81,36,63,93,64,94,65]
theorem q4_normalization_closed_0 : closed q4_normalization_edges q4_normalization_reachable_0 = true := by native_decide
theorem q4_normalization_no_path_0 : ¬ DirectedPath q4_normalization_edges 16 50 := by
  apply closed_no_path q4_normalization_edges q4_normalization_reachable_0
  · native_decide
  · native_decide
  · exact closed_sound q4_normalization_edges q4_normalization_reachable_0 q4_normalization_closed_0
-- No directed path: NormPolicy -> OrderedBatchStream.
def q4_normalization_reachable_1 : List Nat := [67,60,89,17,72,77,71,76,82,70,75,69,74,73,78,47,48,68,52,66,58,87,16,53,83,79,54,84,55,85,80,91,95,62,92,18,61,90,86,57,59,88,81,36,63,93,64,94,65]
theorem q4_normalization_closed_1 : closed q4_normalization_edges q4_normalization_reachable_1 = true := by native_decide
theorem q4_normalization_no_path_1 : ¬ DirectedPath q4_normalization_edges 16 38 := by
  apply closed_no_path q4_normalization_edges q4_normalization_reachable_1
  · native_decide
  · native_decide
  · exact closed_sound q4_normalization_edges q4_normalization_reachable_1 q4_normalization_closed_1
-- No directed path: NormPolicy -> EvalPanel.
def q4_normalization_reachable_2 : List Nat := [67,60,89,17,72,77,71,76,82,70,75,69,74,73,78,47,48,68,52,66,58,87,16,53,83,79,54,84,55,85,80,91,95,62,92,18,61,90,86,57,59,88,81,36,63,93,64,94,65]
theorem q4_normalization_closed_2 : closed q4_normalization_edges q4_normalization_reachable_2 = true := by native_decide
theorem q4_normalization_no_path_2 : ¬ DirectedPath q4_normalization_edges 16 20 := by
  apply closed_no_path q4_normalization_edges q4_normalization_reachable_2
  · native_decide
  · native_decide
  · exact closed_sound q4_normalization_edges q4_normalization_reachable_2 q4_normalization_closed_2
-- No directed path: TeacherChart -> NamedInitialTensors.
def q4_normalization_reachable_3 : List Nat := [67,89,72,77,71,76,82,70,75,69,74,73,78,33,68,66,58,87,83,79,84,85,80,91,95,62,92,90,86,88,81,31,32,30,63,93,94,42]
theorem q4_normalization_closed_3 : closed q4_normalization_edges q4_normalization_reachable_3 = true := by native_decide
theorem q4_normalization_no_path_3 : ¬ DirectedPath q4_normalization_edges 30 50 := by
  apply closed_no_path q4_normalization_edges q4_normalization_reachable_3
  · native_decide
  · native_decide
  · exact closed_sound q4_normalization_edges q4_normalization_reachable_3 q4_normalization_closed_3
-- No directed path: TeacherChart -> OrderedBatchStream.
def q4_normalization_reachable_4 : List Nat := [67,89,72,77,71,76,82,70,75,69,74,73,78,33,68,66,58,87,83,79,84,85,80,91,95,62,92,90,86,88,81,31,32,30,63,93,94,42]
theorem q4_normalization_closed_4 : closed q4_normalization_edges q4_normalization_reachable_4 = true := by native_decide
theorem q4_normalization_no_path_4 : ¬ DirectedPath q4_normalization_edges 30 38 := by
  apply closed_no_path q4_normalization_edges q4_normalization_reachable_4
  · native_decide
  · native_decide
  · exact closed_sound q4_normalization_edges q4_normalization_reachable_4 q4_normalization_closed_4
-- No directed path: TeacherChart -> EvalPanel.
def q4_normalization_reachable_5 : List Nat := [67,89,72,77,71,76,82,70,75,69,74,73,78,33,68,66,58,87,83,79,84,85,80,91,95,62,92,90,86,88,81,31,32,30,63,93,94,42]
theorem q4_normalization_closed_5 : closed q4_normalization_edges q4_normalization_reachable_5 = true := by native_decide
theorem q4_normalization_no_path_5 : ¬ DirectedPath q4_normalization_edges 30 20 := by
  apply closed_no_path q4_normalization_edges q4_normalization_reachable_5
  · native_decide
  · native_decide
  · exact closed_sound q4_normalization_edges q4_normalization_reachable_5 q4_normalization_closed_5
-- No directed path: LearnedState -> Predictions_0.
def q4_normalization_reachable_6 : List Nat := [67,89,72,77,71,76,82,70,75,69,74,73,78,68,66,87,83,79,84,85,80,91,95,92,90,86,88,81,93,94]
theorem q4_normalization_closed_6 : closed q4_normalization_edges q4_normalization_reachable_6 = true := by native_decide
theorem q4_normalization_no_path_6 : ¬ DirectedPath q4_normalization_edges 66 57 := by
  apply closed_no_path q4_normalization_edges q4_normalization_reachable_6
  · native_decide
  · native_decide
  · exact closed_sound q4_normalization_edges q4_normalization_reachable_6 q4_normalization_closed_6
-- No directed path: NormPolicy -> TrainingLayerSupport.
def q4_normalization_reachable_7 : List Nat := [67,60,89,17,72,77,71,76,82,70,75,69,74,73,78,47,48,68,52,66,58,87,16,53,83,79,54,84,55,85,80,91,95,62,92,18,61,90,86,57,59,88,81,36,63,93,64,94,65]
theorem q4_normalization_closed_7 : closed q4_normalization_edges q4_normalization_reachable_7 = true := by native_decide
theorem q4_normalization_no_path_7 : ¬ DirectedPath q4_normalization_edges 16 35 := by
  apply closed_no_path q4_normalization_edges q4_normalization_reachable_7
  · native_decide
  · native_decide
  · exact closed_sound q4_normalization_edges q4_normalization_reachable_7 q4_normalization_closed_7
-- No directed path: NormPolicy -> EvaluationLayerSupport.
def q4_normalization_reachable_8 : List Nat := [67,60,89,17,72,77,71,76,82,70,75,69,74,73,78,47,48,68,52,66,58,87,16,53,83,79,54,84,55,85,80,91,95,62,92,18,61,90,86,57,59,88,81,36,63,93,64,94,65]
theorem q4_normalization_closed_8 : closed q4_normalization_edges q4_normalization_reachable_8 = true := by native_decide
theorem q4_normalization_no_path_8 : ¬ DirectedPath q4_normalization_edges 16 25 := by
  apply closed_no_path q4_normalization_edges q4_normalization_reachable_8
  · native_decide
  · native_decide
  · exact closed_sound q4_normalization_edges q4_normalization_reachable_8 q4_normalization_closed_8
-- No directed path: NormalizationFinalSiteMeanEnergyFraction_32 -> Mse_32.
def q4_normalization_reachable_9 : List Nat := [84]
theorem q4_normalization_closed_9 : closed q4_normalization_edges q4_normalization_reachable_9 = true := by native_decide
theorem q4_normalization_no_path_9 : ¬ DirectedPath q4_normalization_edges 84 87 := by
  apply closed_no_path q4_normalization_edges q4_normalization_reachable_9
  · native_decide
  · native_decide
  · exact closed_sound q4_normalization_edges q4_normalization_reachable_9 q4_normalization_closed_9
-- No directed path: NormalizationFirstSiteMeanEnergyFraction_32 -> NormalizationFinalSiteMeanEnergyFraction_32.
def q4_normalization_reachable_10 : List Nat := [85]
theorem q4_normalization_closed_10 : closed q4_normalization_edges q4_normalization_reachable_10 = true := by native_decide
theorem q4_normalization_no_path_10 : ¬ DirectedPath q4_normalization_edges 85 84 := by
  apply closed_no_path q4_normalization_edges q4_normalization_reachable_10
  · native_decide
  · native_decide
  · exact closed_sound q4_normalization_edges q4_normalization_reachable_10 q4_normalization_closed_10
-- Topological order: AdamBeta1, AdamBeta2, AdamEpsilon, ArchitectureRelation, BatchSize, DecayPolicy, EvaluationMaskSchedule, FFNWidth, GroupAction, HeadCount, InputLaw, LayerCount, LearningRate, LossObjective, NormPolicy, ChannelMeanProjection, NormalizerDenominatorRule, OrderedBatch, PositionalTying, SiteGeometry, EvaluationLayerSupport, State_t, TeacherChart, TargetMap, TrainingInputs, TrainingLabels, TrainingMaskSchedule, TrainingLayerSupport, SharedSpatialEquivarianceLaw, TrainingMask1, TrainingMask2, UpdateDirectionRule, Width, ArchitectureSpec, ActiveParameterCount, LayerInput1, ForwardTape1, AttentionProbability1, AttentionContraction1, LayerOutput1, LayerInput2, ForwardTape2, AttentionProbability2, AttentionContraction2, LayerOutput2, SelectedFinalTrainingState, TrainingFinalNormalizationTape, TrainingPrediction, OutputLossGradient, FinalHiddenGradient, BackwardGradient2, BackwardGradient1, EmbeddingGradient, ReadoutGradient, ParameterGradient, UpdatedOptimizerMoments, NativeAdaptiveVector, AdaptiveUpdateNorm, AppliedAdaptiveUpdate, State_next
def q4_normalization_step_edges : List (Nat × Nat) := [(0, 55),(1, 55),(2, 56),(57, 58),(58, 59),(3, 33),(3, 28),(33, 34),(33, 57),(33, 49),(33, 36),(33, 41),(33, 35),(33, 39),(33, 44),(33, 46),(33, 47),(38, 39),(43, 44),(37, 38),(42, 43),(51, 52),(51, 54),(50, 51),(50, 54),(15, 36),(15, 41),(15, 28),(15, 46),(5, 59),(52, 54),(20, 28),(6, 20),(7, 33),(49, 50),(36, 38),(36, 37),(36, 51),(41, 43),(41, 42),(41, 50),(8, 28),(9, 33),(11, 33),(11, 51),(11, 50),(11, 20),(11, 40),(11, 45),(11, 27),(11, 29),(11, 30),(35, 36),(35, 39),(40, 41),(40, 44),(39, 40),(44, 45),(12, 56),(12, 59),(13, 48),(56, 57),(56, 58),(14, 15),(14, 16),(16, 36),(16, 41),(16, 28),(16, 46),(17, 24),(48, 49),(48, 53),(54, 55),(18, 33),(18, 28),(53, 54),(45, 46),(19, 33),(19, 20),(19, 28),(19, 23),(19, 24),(19, 27),(21, 52),(21, 49),(21, 36),(21, 41),(21, 35),(21, 39),(21, 44),(21, 53),(21, 59),(21, 46),(21, 47),(21, 55),(23, 25),(22, 23),(46, 49),(46, 53),(46, 47),(24, 52),(24, 35),(24, 25),(25, 48),(27, 28),(27, 29),(27, 30),(29, 37),(29, 36),(30, 42),(30, 41),(26, 27),(47, 48),(31, 58),(55, 58),(55, 56),(55, 59),(32, 33)]
theorem q4_normalization_step_acyclic_order : respects q4_normalization_step_edges = true := by native_decide
