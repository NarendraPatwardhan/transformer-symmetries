import Std

namespace FrozenNormalization

/-! Exact arithmetic of the fixed-antecedent normalization intervention.
The channel mean μ and realized inverse RMS `s` are shared by both final
branches. This proof is deliberately about exact Rat arithmetic, not about
f32 implementation rounding, learning dynamics, or future empirical signs. -/

def centered (x μ s γ β : Rat) : Rat := γ * ((x - μ) * s) + β

def uncentered (x s γ β : Rat) : Rat := γ * (x * s) + β

theorem weightedMeanDifference (x μ s γ β w : Rat) :
    w * uncentered x s γ β - w * centered x μ s γ β =
      (μ * s) * (w * γ) := by
  simp only [uncentered, centered]
  grind

-- A channel carries the frozen input, gain, bias and output weight.
structure Channel where
  x : Rat
  γ : Rat
  β : Rat
  w : Rat

def readCentered (μ s : Rat) : List Channel → Rat
  | [] => 0
  | c :: tail => c.w * centered c.x μ s c.γ c.β + readCentered μ s tail

def readUncentered (s : Rat) : List Channel → Rat
  | [] => 0
  | c :: tail => c.w * uncentered c.x s c.γ c.β + readUncentered s tail

def weightGain : List Channel → Rat
  | [] => 0
  | c :: tail => c.w * c.γ + weightGain tail

theorem sharedFinalMeanChannel (μ s : Rat) (channels : List Channel) :
    readUncentered s channels - readCentered μ s channels = (μ * s) * weightGain channels := by
  induction channels with
  | nil => simp only [readUncentered, readCentered, weightGain]; grind
  | cons c tail ih =>
    simp only [readUncentered, readCentered, weightGain]
    have head := weightedMeanDifference c.x μ s c.γ c.β c.w
    grind

structure Cells where
  bb : Rat
  bc : Rat
  cb : Rat
  cc : Rat

def finalGivenB (c : Cells) : Rat := c.bc - c.bb

def finalGivenC (c : Cells) : Rat := c.cc - c.cb

def internalGivenB (c : Cells) : Rat := c.cb - c.bb

def internalGivenC (c : Cells) : Rat := c.cc - c.bc

def halfFinal (c : Cells) : Rat := (finalGivenB c + finalGivenC c)/2

def halfInternal (c : Cells) : Rat := (internalGivenB c + internalGivenC c)/2

def interaction (c : Cells) : Rat := finalGivenC c - finalGivenB c

theorem exactPathClosure (c : Cells) :
    halfFinal c + halfInternal c = c.cc - c.bb := by
  simp only [halfFinal, halfInternal, finalGivenB, finalGivenC, internalGivenB, internalGivenC]
  grind

theorem exactInteractionSymmetry (c : Cells) :
    interaction c = internalGivenC c - internalGivenB c := by
  simp only [interaction, finalGivenC, finalGivenB, internalGivenC, internalGivenB]
  grind

#print axioms sharedFinalMeanChannel
#print axioms exactPathClosure
#print axioms exactInteractionSymmetry

end FrozenNormalization
