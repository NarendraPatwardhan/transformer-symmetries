import Std

/-! Exact adjugate identities for two output-mode gradients. Scaling by
an actual nonzero Gram determinant and a desired response gives equal
first-order response and exact zero cross response over real arithmetic.
These integer polynomial identities do not assert floating-point parity,
conditioning, finite displacement, optimizer response, or transfer. -/
namespace ModeDisplacement

theorem adjugateR (rr ll rl : Int) :
  rr*ll+rl*(-rl)=rr*ll-rl*rl ∧ rl*ll+ll*(-rl)=0 := by grind

theorem adjugateL (rr ll rl : Int) :
  rr*(-rl)+rl*rr=0 ∧ rl*(-rl)+ll*rr=rr*ll-rl*rl := by grind

/-- Squared unscaled correction norms obtained from the Gram quadratic.
Divide by the squared determinant: R cost² = ll/det, L cost² = rr/det. -/
theorem correctionNormR (rr ll rl : Int) :
  ll*(rr*ll+rl*(-rl))+(-rl)*(rl*ll+ll*(-rl)) = ll*(rr*ll-rl*rl) := by grind

theorem correctionNormL (rr ll rl : Int) :
  (-rl)*(rr*(-rl)+rl*rr)+rr*(rl*(-rl)+ll*rr) = rr*(rr*ll-rl*rl) := by grind

/-- Orthogonal residual correction cannot reduce the norm. This is the
scalar Gram identity for arbitrary inner products; if cross term is zero,
adding a null-mode component raises squared norm by its own squared norm. -/
theorem orthogonalAddition (normPart normResidual innerPart : Int) (h : innerPart = 0) :
  normPart + 2*innerPart + normResidual = normPart + normResidual := by grind
end ModeDisplacement
