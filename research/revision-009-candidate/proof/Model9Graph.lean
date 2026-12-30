import Model9GraphData

/-!
# Checked graph-surgery witness over the actual Model 9 graph literals

The complete three directed graph sources are mechanically transcribed,
not selected subgraphs. The graph generator checks vertex membership
and produces an explicit candidate closure for each surgery. This file
checks the closure property and soundness theorem in Lean. In particular,
the training source remains a parent of the analysis selector in the
two-clock graph even after both frozen states are set. No Rule 3 deletion
is claimed for that derived selector.
-/

namespace Model9Graph

set_option maxRecDepth 10000
set_option maxHeartbeats 6000000

def cutIncoming (edges : List Edge) (fixed : List String) : List Edge :=
  edges.filter (fun edge => !fixed.contains edge.2)

def closed (edges : List Edge) (seen : List String) : Bool :=
  edges.all (fun edge => !seen.contains edge.1 || seen.contains edge.2)

inductive Reach (edges : List Edge) : String → String → Prop where
  | here (a : String) : Reach edges a a
  | next {a b c} : Reach edges a b → (b,c) ∈ edges → Reach edges a c

theorem closed_step (edges : List Edge) (seen : List String)
    (hclosed : closed edges seen = true) {b c : String}
    (hb : b ∈ seen) (hEdge : (b,c) ∈ edges) : c ∈ seen := by
  have h := List.all_eq_true.mp hclosed (b,c) hEdge
  simp at h
  exact h.resolve_left (fun hn => hn hb)

theorem closed_reach {edges : List Edge} {seen : List String} {a b : String}
    (hclosed : closed edges seen = true) (ha : a ∈ seen) (path : Reach edges a b) :
    b ∈ seen := by
  induction path with
  | here => exact ha
  | next _ hEdge ih => exact closed_step edges seen hclosed ih hEdge

theorem no_reach_outside {edges : List Edge} {seen : List String} {a b : String}
    (hclosed : closed edges seen = true) (ha : a ∈ seen) (hb : b ∉ seen) :
    ¬ Reach edges a b := fun path => hb (closed_reach hclosed ha path)

def nativeSurgery := cutIncoming nativeEdges nativeFixed
def pairedSurgery := cutIncoming pairedEdges pairedFixed
def crossSurgery := cutIncoming crossEdges crossFixed

-- An exact finite certificate checked by reduction, not asserted as an axiom.
theorem native_closure_checked : closed nativeSurgery nativeClosure = true := by
  decide +kernel
theorem paired_closure_checked : closed pairedSurgery pairedClosure = true := by
  decide +kernel
theorem cross_closure_checked : closed crossSurgery crossClosure = true := by
  decide +kernel

theorem native_action_deleted_predictions :
    ¬ Reach nativeSurgery "TrainingMaskSchedule" "Predictions" :=
  no_reach_outside native_closure_checked (by decide +kernel) (by decide +kernel)
theorem native_action_deleted_off :
    ¬ Reach nativeSurgery "TrainingMaskSchedule" "OffCoeff" :=
  no_reach_outside native_closure_checked (by decide +kernel) (by decide +kernel)
theorem native_action_deleted_along :
    ¬ Reach nativeSurgery "TrainingMaskSchedule" "AlongCoeff" :=
  no_reach_outside native_closure_checked (by decide +kernel) (by decide +kernel)
theorem native_action_deleted_mse :
    ¬ Reach nativeSurgery "TrainingMaskSchedule" "Y" :=
  no_reach_outside native_closure_checked (by decide +kernel) (by decide +kernel)

theorem paired_action_deleted_off_GG :
    ¬ Reach pairedSurgery "TrainingMaskSchedule" "OffCoeffGG" :=
  no_reach_outside paired_closure_checked (by decide +kernel) (by decide +kernel)
theorem paired_action_deleted_off_LL :
    ¬ Reach pairedSurgery "TrainingMaskSchedule" "OffCoeffLL" :=
  no_reach_outside paired_closure_checked (by decide +kernel) (by decide +kernel)
theorem paired_action_deleted_along_GG :
    ¬ Reach pairedSurgery "TrainingMaskSchedule" "AlongCoeffGG" :=
  no_reach_outside paired_closure_checked (by decide +kernel) (by decide +kernel)
theorem paired_action_deleted_along_LL :
    ¬ Reach pairedSurgery "TrainingMaskSchedule" "AlongCoeffLL" :=
  no_reach_outside paired_closure_checked (by decide +kernel) (by decide +kernel)
theorem paired_action_deleted_mse_GG :
    ¬ Reach pairedSurgery "TrainingMaskSchedule" "YGG" :=
  no_reach_outside paired_closure_checked (by decide +kernel) (by decide +kernel)
theorem paired_action_deleted_mse_LL :
    ¬ Reach pairedSurgery "TrainingMaskSchedule" "YLL" :=
  no_reach_outside paired_closure_checked (by decide +kernel) (by decide +kernel)

-- The surgery is substantive: before fixing the learned-state projection,
-- the training mask does reach the physical off-coordinate.
theorem paired_before_surgery_training_path :
    Reach pairedEdges "TrainingMaskSchedule" "OffCoeffGG" := by
  apply Reach.next (b := "RawInnerGG")
  · apply Reach.next (b := "PredictionsGG")
    · apply Reach.next (b := "ForwardEvalGG")
      · apply Reach.next (b := "FrozenNonBiasWeights")
        · apply Reach.next (b := "FrozenWeights")
          · apply Reach.next (b := "TrainingTrajectory")
            · apply Reach.next (b := "TrainingMask1")
              · exact Reach.next (Reach.here "TrainingMaskSchedule") (by decide +kernel)
              · decide +kernel
            · decide +kernel
          · decide +kernel
        · decide +kernel
      · decide +kernel
    · decide +kernel
  · decide +kernel

theorem cross_action_deleted_physical_GG128 :
    ¬ Reach crossSurgery "TrainingMaskSchedule" "OffCoeffGG128" :=
  no_reach_outside cross_closure_checked (by decide +kernel) (by decide +kernel)
theorem cross_action_deleted_physical_LL128 :
    ¬ Reach crossSurgery "TrainingMaskSchedule" "OffCoeffLL128" :=
  no_reach_outside cross_closure_checked (by decide +kernel) (by decide +kernel)
theorem cross_action_deleted_physical_GG0 :
    ¬ Reach crossSurgery "TrainingMaskSchedule" "OffCoeffGG0" :=
  no_reach_outside cross_closure_checked (by decide +kernel) (by decide +kernel)
theorem cross_action_deleted_physical_LL0 :
    ¬ Reach crossSurgery "TrainingMaskSchedule" "OffCoeffLL0" :=
  no_reach_outside cross_closure_checked (by decide +kernel) (by decide +kernel)

/-- Q's branch selector genuinely depends on inherited training identity:
    deleting T from this analysis coordinate would be invalid. -/
theorem cross_selector_retains_training_path :
    Reach crossSurgery "TrainingMaskSchedule" "CrossChangeOff" := by
  apply Reach.next (b := "SelectedCrossOff128")
  · apply Reach.next (b := "OppositeEvalSelector")
    · exact Reach.next (Reach.here "TrainingMaskSchedule") (by decide +kernel)
    · decide +kernel
  · decide +kernel

end Model9Graph

#print axioms Model9Graph.native_action_deleted_off
#print axioms Model9Graph.paired_action_deleted_off_GG
#print axioms Model9Graph.paired_before_surgery_training_path
#print axioms Model9Graph.cross_selector_retains_training_path
