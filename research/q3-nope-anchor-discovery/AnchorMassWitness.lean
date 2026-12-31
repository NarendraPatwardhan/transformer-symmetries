import Std

/-!
The anchor multiplicity proof is an exact algebraic check of the
homogeneous-prefix mechanism. It concerns positive unnormalized **weights**,
not the floating-point exp/log implementations or learned behavior.
-/
namespace Q3.AnchorMass

/-- Cross-multiplication identity for
    (j*a)/(j*a+j*b) = a/(a+b), whenever denominators are nonzero. -/
theorem compensatedCrossProduct (j a b : Nat) :
    (j * a) * (a + b) = a * (j * a + j * b) := by
  simp only [Nat.mul_add]
  ac_rfl

/-- Strict cross-product inequality for a/(a+j*b) > a/(a+k*b)
    with positive unnormalized anchor/payload weights and j<k.
    Denominators are positive under the stated assumptions. -/
theorem singleAnchorStrictlyDecreases {j k a b : Nat}
    (h : j < k) (ha : 0 < a) (hb : 0 < b) :
    a * (a + j * b) < a * (a + k * b) := by
  exact Nat.mul_lt_mul_of_pos_left
    (Nat.add_lt_add_left (Nat.mul_lt_mul_of_pos_right h hb) a) ha

theorem singleDenominatorPositive (j : Nat) {a b : Nat}
    (ha : 0 < a) : 0 < a + j*b := by omega

theorem compensatedDenominatorPositive {j a b : Nat}
    (hj : 0 < j) (ha : 0 < a) : 0 < j*a + j*b := by
  have hp := Nat.mul_pos hj ha
  omega

end Q3.AnchorMass
