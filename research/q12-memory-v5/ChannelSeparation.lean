import Std
namespace Q12.ChannelSeparation
/-- The two axes select from already computed candidate states, not recomputed optimizers. -/
inductive Pick where | left | right

def choose {α : Type} (p : Pick) (x y : α) : α :=
  match p with | .left => x | .right => y

def adopt {W M : Type} (d m : Pick) (pcWeight guardWeight : W)
    (pcMoment selectiveMoment : M) : W × M :=
  (choose d pcWeight guardWeight, choose m pcMoment selectiveMoment)

/-- First-step weights from the same authentic state are independent of the moment selector. -/
theorem weightIndependentOfMemory {W M : Type} (d m₁ m₂ : Pick)
    (pcWeight guardWeight : W) (pcMoment selectiveMoment : M) :
    (adopt d m₁ pcWeight guardWeight pcMoment selectiveMoment).1 =
    (adopt d m₂ pcWeight guardWeight pcMoment selectiveMoment).1 := rfl

/-- First-step updated moment buffers are independent of the parameter selector. -/
theorem memoryIndependentOfWeight {W M : Type} (d₁ d₂ m : Pick)
    (pcWeight guardWeight : W) (pcMoment selectiveMoment : M) :
    (adopt d₁ m pcWeight guardWeight pcMoment selectiveMoment).2 =
    (adopt d₂ m pcWeight guardWeight pcMoment selectiveMoment).2 := rfl

/-- Any pure prediction evaluated on exactly the same chosen weights is identical. -/
theorem predictionIndependentOfMemory {W M Y : Type} (predict : W → Y)
    (d m₁ m₂ : Pick) (pcWeight guardWeight : W) (pcMoment selectiveMoment : M) :
    predict (adopt d m₁ pcWeight guardWeight pcMoment selectiveMoment).1 =
    predict (adopt d m₂ pcWeight guardWeight pcMoment selectiveMoment).1 := rfl
end Q12.ChannelSeparation
