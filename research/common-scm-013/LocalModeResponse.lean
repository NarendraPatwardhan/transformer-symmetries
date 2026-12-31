import Std

/-! Exact finite symbolic identities for the proposed common local-response
account. Integer algebra suffices to check these polynomial identities; no
floating-point learned gradient, differentiability, or finite-horizon empirical
claim is proved here. The fixed diagonal preconditioner assumption does not
represent a generally nonlinear AdamW step. -/
namespace CommonModeResponse

/-- Frozen-operator/assigned-training telescoping decomposition. S,S and S,C
are the same frozen source under two evaluators; C,C comes from training under C.
This equality does not identify a natural path-specific mediation estimand. -/
theorem controlledTelescoping (ss sc cc : Int) :
    ss - cc = (ss - sc) + (sc - cc) := by grind

/-- For two output-mode gradients g1=(a,b), g2=(c,d), fixed diagonal local
preconditioner diag(p,q), and residual coordinates (r,s), the first mode's
linearized response equals the Gram-response matrix row applied to residuals.
The learning-rate factor and descent sign multiply both sides. -/
theorem localResponseRow (a b c d p q r s : Int) :
    a * (p * (a*r + c*s)) + b * (q * (b*r + d*s)) =
      (p*a*a + q*b*b)*r + (p*a*c + q*b*d)*s := by grind

/-- Fixed-preconditioner cross terms are symmetric. -/
theorem fixedCrossSymmetry (a b c d p q : Int) :
    p*a*c + q*b*d = p*c*a + q*d*b := by grind

/-- Fixed-preconditioner Gram quadratic equals a weighted sum of squares. -/
theorem localGramQuadratic (a b c d p q r s : Int) :
    r*((p*a*a+q*b*b)*r+(p*a*c+q*b*d)*s) +
      s*((p*c*a+q*d*b)*r+(p*c*c+q*d*d)*s) =
      p*((a*r+c*s)*(a*r+c*s)) + q*((b*r+d*s)*(b*r+d*s)) := by grind

/-- Explicit positivity for the weighted square representation. -/
theorem weightedSquaresNonnegative (x y p q : Int) (hp : 0 ≤ p) (hq : 0 ≤ q) :
    0 ≤ p*(x*x) + q*(y*y) := by
  have squareNonnegative (u : Int) : 0 ≤ u*u :=
    (Int.le_total 0 u).elim (fun h => Int.mul_nonneg h h)
      (fun h => Int.mul_nonneg_of_nonpos_of_nonpos h h)
  exact Int.add_nonneg (Int.mul_nonneg hp (squareNonnegative x))
    (Int.mul_nonneg hq (squareNonnegative y))

/-- Orthogonal output directions can pull back to opposite gradients under a
shared derivative column (1,-1). Cross-coupling is not excluded by symmetry. -/
theorem orthogonalOutputOpposingPullback :
    (1:Int)*0 + 0*1 = 0 ∧
      ((1:Int)*1+0*(-1)) * (0*1+1*(-1)) < 0 := by decide

end CommonModeResponse
