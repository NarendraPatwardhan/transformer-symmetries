import Std

/-! Exact finite algebra behind the frozen local gradient diagnostics.
These are mechanism identities/counterexamples, not empirical training proofs. -/
namespace Q12.ParameterCoupling

/-- Twice the two-view unnormalized error sum equals the squared
sum-coordinate error plus the squared difference-coordinate error.
This yields the one-quarter coefficient of the difference error in MSE. -/
theorem pairMeanDifference (f g y z : Int) :
    2 * ((f-y)*(f-y)+(g-z)*(g-z)) =
      (f+g-y-z)*(f+g-y-z)+(f-g-y+z)*(f-g-y+z) := by grind

/-- With denominator D equal to the label-difference norm squared and
numerator N equal to its inner product with the prediction difference,
the cross-multiplied projected residual has zero target inner product.
The two-dimensional statement is symbolic, not a numerical experiment. -/
theorem projectedDifferenceOrthogonal (f1 f2 y1 y2 : Int) :
    let D := y1*y1+y2*y2
    let N := f1*y1+f2*y2
    (D*f1-N*y1)*y1 + (D*f2-N*y2)*y2 = 0 := by grind

/-- A shared parameter Jacobian need not preserve orthogonality.
Here two exactly orthogonal output derivatives (1,0), (0,1) share
one parameter with derivative column (1,-1); pulling them back gives
opposite parameter gradients. Output-space orthogonality alone cannot
prove retention of useful learning under a selective penalty. -/
theorem sharedJacobianCounterexample :
    (1:Int)*0 + 0*1 = 0 ∧
      ((1:Int)*1+0*(-1)) * (0*1+1*(-1)) < 0 := by decide

end Q12.ParameterCoupling
