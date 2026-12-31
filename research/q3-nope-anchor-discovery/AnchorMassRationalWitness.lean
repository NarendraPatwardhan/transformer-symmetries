import Std
/-!
Exact rational positive-weight analogue of the homogeneous prefix anchor
operator. Cross-product equalities and inequalities characterize normalized
masses with positive denominators; floating exp/log and learned expressivity
are outside this formalization.
-/
namespace Q3.AnchorMass

theorem compensatedCrossProductRat (j a b : Rat) :
    (j * a) * (a + b) = a * (j * a + j * b) := by
  simp only [Rat.mul_add]
  rw [Rat.mul_comm (j*a) a, Rat.mul_comm j a, Rat.mul_assoc a j b]

theorem singleAnchorStrictlyDecreasesRat {j k a b : Rat}
    (h : j < k) (ha : 0 < a) (hb : 0 < b) :
    a * (a + j * b) < a * (a + k * b) := by
  exact Rat.mul_lt_mul_of_pos_left
    (Rat.add_lt_add_left.mpr (Rat.mul_lt_mul_of_pos_right h hb)) ha

end Q3.AnchorMass
