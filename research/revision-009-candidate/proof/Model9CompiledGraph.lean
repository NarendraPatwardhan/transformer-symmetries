import Model9Graph
import Model9CompiledGraphData

/-! Exact refined five graph contracts exported from the observed public
inquiry's registry, including clock suffixes and actual guard roots. -/
namespace Model9Graph
set_option maxRecDepth 10000
set_option maxHeartbeats 6000000

def compiled0Surgery := cutIncoming compiled0Edges compiled0Fixed
theorem compiled0_closure : closed compiled0Surgery compiled0Closure = true := by
  decide +kernel
theorem compiled0_no_PredictionsGG :
    ¬ Reach compiled0Surgery "TrainingMaskSchedule" "PredictionsGG0" :=
  no_reach_outside compiled0_closure (by decide +kernel) (by decide +kernel)
theorem compiled0_no_PredictionsLL :
    ¬ Reach compiled0Surgery "TrainingMaskSchedule" "PredictionsLL0" :=
  no_reach_outside compiled0_closure (by decide +kernel) (by decide +kernel)
theorem compiled0_no_OffCoeffGG :
    ¬ Reach compiled0Surgery "TrainingMaskSchedule" "OffCoeffGG0" :=
  no_reach_outside compiled0_closure (by decide +kernel) (by decide +kernel)
theorem compiled0_no_OffCoeffLL :
    ¬ Reach compiled0Surgery "TrainingMaskSchedule" "OffCoeffLL0" :=
  no_reach_outside compiled0_closure (by decide +kernel) (by decide +kernel)
theorem compiled0_no_AlongCoeffGG :
    ¬ Reach compiled0Surgery "TrainingMaskSchedule" "AlongCoeffGG0" :=
  no_reach_outside compiled0_closure (by decide +kernel) (by decide +kernel)
theorem compiled0_no_AlongCoeffLL :
    ¬ Reach compiled0Surgery "TrainingMaskSchedule" "AlongCoeffLL0" :=
  no_reach_outside compiled0_closure (by decide +kernel) (by decide +kernel)
theorem compiled0_no_YGG :
    ¬ Reach compiled0Surgery "TrainingMaskSchedule" "YGG0" :=
  no_reach_outside compiled0_closure (by decide +kernel) (by decide +kernel)
theorem compiled0_no_YLL :
    ¬ Reach compiled0Surgery "TrainingMaskSchedule" "YLL0" :=
  no_reach_outside compiled0_closure (by decide +kernel) (by decide +kernel)

def compiled8Surgery := cutIncoming compiled8Edges compiled8Fixed
theorem compiled8_closure : closed compiled8Surgery compiled8Closure = true := by
  decide +kernel
theorem compiled8_no_PredictionsGG :
    ¬ Reach compiled8Surgery "TrainingMaskSchedule" "PredictionsGG8" :=
  no_reach_outside compiled8_closure (by decide +kernel) (by decide +kernel)
theorem compiled8_no_PredictionsLL :
    ¬ Reach compiled8Surgery "TrainingMaskSchedule" "PredictionsLL8" :=
  no_reach_outside compiled8_closure (by decide +kernel) (by decide +kernel)
theorem compiled8_no_OffCoeffGG :
    ¬ Reach compiled8Surgery "TrainingMaskSchedule" "OffCoeffGG8" :=
  no_reach_outside compiled8_closure (by decide +kernel) (by decide +kernel)
theorem compiled8_no_OffCoeffLL :
    ¬ Reach compiled8Surgery "TrainingMaskSchedule" "OffCoeffLL8" :=
  no_reach_outside compiled8_closure (by decide +kernel) (by decide +kernel)
theorem compiled8_no_AlongCoeffGG :
    ¬ Reach compiled8Surgery "TrainingMaskSchedule" "AlongCoeffGG8" :=
  no_reach_outside compiled8_closure (by decide +kernel) (by decide +kernel)
theorem compiled8_no_AlongCoeffLL :
    ¬ Reach compiled8Surgery "TrainingMaskSchedule" "AlongCoeffLL8" :=
  no_reach_outside compiled8_closure (by decide +kernel) (by decide +kernel)
theorem compiled8_no_YGG :
    ¬ Reach compiled8Surgery "TrainingMaskSchedule" "YGG8" :=
  no_reach_outside compiled8_closure (by decide +kernel) (by decide +kernel)
theorem compiled8_no_YLL :
    ¬ Reach compiled8Surgery "TrainingMaskSchedule" "YLL8" :=
  no_reach_outside compiled8_closure (by decide +kernel) (by decide +kernel)

def compiled32Surgery := cutIncoming compiled32Edges compiled32Fixed
theorem compiled32_closure : closed compiled32Surgery compiled32Closure = true := by
  decide +kernel
theorem compiled32_no_PredictionsGG :
    ¬ Reach compiled32Surgery "TrainingMaskSchedule" "PredictionsGG32" :=
  no_reach_outside compiled32_closure (by decide +kernel) (by decide +kernel)
theorem compiled32_no_PredictionsLL :
    ¬ Reach compiled32Surgery "TrainingMaskSchedule" "PredictionsLL32" :=
  no_reach_outside compiled32_closure (by decide +kernel) (by decide +kernel)
theorem compiled32_no_OffCoeffGG :
    ¬ Reach compiled32Surgery "TrainingMaskSchedule" "OffCoeffGG32" :=
  no_reach_outside compiled32_closure (by decide +kernel) (by decide +kernel)
theorem compiled32_no_OffCoeffLL :
    ¬ Reach compiled32Surgery "TrainingMaskSchedule" "OffCoeffLL32" :=
  no_reach_outside compiled32_closure (by decide +kernel) (by decide +kernel)
theorem compiled32_no_AlongCoeffGG :
    ¬ Reach compiled32Surgery "TrainingMaskSchedule" "AlongCoeffGG32" :=
  no_reach_outside compiled32_closure (by decide +kernel) (by decide +kernel)
theorem compiled32_no_AlongCoeffLL :
    ¬ Reach compiled32Surgery "TrainingMaskSchedule" "AlongCoeffLL32" :=
  no_reach_outside compiled32_closure (by decide +kernel) (by decide +kernel)
theorem compiled32_no_YGG :
    ¬ Reach compiled32Surgery "TrainingMaskSchedule" "YGG32" :=
  no_reach_outside compiled32_closure (by decide +kernel) (by decide +kernel)
theorem compiled32_no_YLL :
    ¬ Reach compiled32Surgery "TrainingMaskSchedule" "YLL32" :=
  no_reach_outside compiled32_closure (by decide +kernel) (by decide +kernel)

def compiled128Surgery := cutIncoming compiled128Edges compiled128Fixed
theorem compiled128_closure : closed compiled128Surgery compiled128Closure = true := by
  decide +kernel
theorem compiled128_no_PredictionsGG :
    ¬ Reach compiled128Surgery "TrainingMaskSchedule" "PredictionsGG128" :=
  no_reach_outside compiled128_closure (by decide +kernel) (by decide +kernel)
theorem compiled128_no_PredictionsLL :
    ¬ Reach compiled128Surgery "TrainingMaskSchedule" "PredictionsLL128" :=
  no_reach_outside compiled128_closure (by decide +kernel) (by decide +kernel)
theorem compiled128_no_OffCoeffGG :
    ¬ Reach compiled128Surgery "TrainingMaskSchedule" "OffCoeffGG128" :=
  no_reach_outside compiled128_closure (by decide +kernel) (by decide +kernel)
theorem compiled128_no_OffCoeffLL :
    ¬ Reach compiled128Surgery "TrainingMaskSchedule" "OffCoeffLL128" :=
  no_reach_outside compiled128_closure (by decide +kernel) (by decide +kernel)
theorem compiled128_no_AlongCoeffGG :
    ¬ Reach compiled128Surgery "TrainingMaskSchedule" "AlongCoeffGG128" :=
  no_reach_outside compiled128_closure (by decide +kernel) (by decide +kernel)
theorem compiled128_no_AlongCoeffLL :
    ¬ Reach compiled128Surgery "TrainingMaskSchedule" "AlongCoeffLL128" :=
  no_reach_outside compiled128_closure (by decide +kernel) (by decide +kernel)
theorem compiled128_no_YGG :
    ¬ Reach compiled128Surgery "TrainingMaskSchedule" "YGG128" :=
  no_reach_outside compiled128_closure (by decide +kernel) (by decide +kernel)
theorem compiled128_no_YLL :
    ¬ Reach compiled128Surgery "TrainingMaskSchedule" "YLL128" :=
  no_reach_outside compiled128_closure (by decide +kernel) (by decide +kernel)

def compiledCrossSurgery := cutIncoming compiledCrossEdges compiledCrossFixed
theorem compiledCross_closure : closed compiledCrossSurgery compiledCrossClosure = true := by
  decide +kernel
theorem compiledCross_no_GG0 :
    ¬ Reach compiledCrossSurgery "TrainingMaskSchedule" "OffCoeffGG0" :=
  no_reach_outside compiledCross_closure (by decide +kernel) (by decide +kernel)
theorem compiledCross_no_LL0 :
    ¬ Reach compiledCrossSurgery "TrainingMaskSchedule" "OffCoeffLL0" :=
  no_reach_outside compiledCross_closure (by decide +kernel) (by decide +kernel)
theorem compiledCross_no_GG128 :
    ¬ Reach compiledCrossSurgery "TrainingMaskSchedule" "OffCoeffGG128" :=
  no_reach_outside compiledCross_closure (by decide +kernel) (by decide +kernel)
theorem compiledCross_no_LL128 :
    ¬ Reach compiledCrossSurgery "TrainingMaskSchedule" "OffCoeffLL128" :=
  no_reach_outside compiledCross_closure (by decide +kernel) (by decide +kernel)
theorem compiledCross_selector_path :
    Reach compiledCrossSurgery "TrainingMaskSchedule" "CrossChangeOff128" := by
  apply Reach.next (b := "SelectedCrossOff128")
  · apply Reach.next (b := "OppositeEvalSelector")
    · exact Reach.next (Reach.here "TrainingMaskSchedule") (by decide +kernel)
    · decide +kernel
  · decide +kernel
end Model9Graph
#print axioms Model9Graph.compiled128_no_OffCoeffGG
#print axioms Model9Graph.compiledCross_selector_path
