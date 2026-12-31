import Std
namespace Q12.UpdateGuard
/-- Relative aligned-loss directional derivative after ideal correction. -/
theorem relativeDerivativeNonpositive (d : Int) : d - max 0 d ≤ 0 := by omega
/-- The pre-optimizer conflict projection has the reverse sign because the
actual descent direction negates the gradient. -/
theorem gradientConflictRemoved (d : Int) : d - min 0 d ≥ 0 := by omega
/-- Cross-multiplied identity for the actual-displacement correction. -/
theorem guardNumerator (normalSquared d : Int) :
  normalSquared*d - max 0 d*normalSquared = normalSquared*(d-max 0 d) := by grind
/-- With positive normal norm, the cross-multiplied corrected derivative
is nonpositive, including the inactive branch. -/
theorem guardedNumeratorNonpositive (n d : Int) (hn : 0 ≤ n) :
  n*d - max 0 d*n ≤ 0 := by
  rw [guardNumerator]
  have hd : d - max 0 d ≤ 0 := relativeDerivativeNonpositive d
  exact Int.mul_nonpos_of_nonneg_of_nonpos hn hd
end Q12.UpdateGuard
