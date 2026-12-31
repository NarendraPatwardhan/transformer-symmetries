import Std

/-! Model 14: exact algebra for the distinction between local derivative,
finite response and cancellation of an existing prediction residual. The
statements operate in finite rational coordinates. They certify identities
used in causal contrasts, not differentiability, empirical sign, neural
network training convergence, or identification of natural mediation. -/
namespace CommonModel14

/-- The measured parameter-coordinate transfer error can be decomposed
into cross-population first-order mismatch and finite-response remainder.
Here g and h denote the calibration/assessment linear predictions for
the *same* scaled parameter displacement, and delta the measured change. -/
theorem transferError (delta g h : Rat) :
  delta - g = (h - g) + (delta - h) := by grind

/-- One coordinate of the exact effect of adding a direct mean-channel
contribution d to the pre-existing residual r. -/
theorem residualCoordinate (r d t : Rat) :
  (r + t*d)*(r + t*d) - r*r = 2*t*r*d + t*t*d*d := by grind

structure ResidualPair where
  r : Rat
  d : Rat

def residualRisk (t : Rat) : List ResidualPair → Rat
  | [] => 0
  | p :: ps => (p.r + t*p.d)*(p.r + t*p.d) + residualRisk t ps

def overlap : List ResidualPair → Rat
  | [] => 0
  | p :: ps => p.r*p.d + overlap ps

def addedPower : List ResidualPair → Rat
  | [] => 0
  | p :: ps => p.d*p.d + addedPower ps

/-- Finite population squared residual risk includes both added power
and an inner-product cross term. A positive nonzero added contribution
can lower risk only by sufficiently negative overlap. -/
theorem residualRiskChange (t : Rat) (ps : List ResidualPair) :
  residualRisk t ps - residualRisk 0 ps =
    2*t*overlap ps + t*t*addedPower ps := by
  induction ps with
  | nil => simp [residualRisk, overlap, addedPower]; grind
  | cons p tail ih =>
    simp only [residualRisk, overlap, addedPower]
    have h := residualCoordinate p.r p.d t
    grind

/-- Exact rational certificate that, at unit amplitude, a negative enough
cross term reverses the sign of the added residual power's effect. -/
theorem cancellationWitness (ps : List ResidualPair)
    (h : 2*overlap ps + addedPower ps < 0) :
    residualRisk 1 ps < residualRisk 0 ps := by
  have eq := residualRiskChange 1 ps
  grind

#print axioms transferError
#print axioms residualRiskChange
#print axioms cancellationWitness
end CommonModel14
