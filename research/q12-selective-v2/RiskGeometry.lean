import Std

/-! Exact algebraic risk geometry, expressed in scaled integers. With common
positive denominators this also applies to rational empirical moment sums.
It neither certifies model training nor asserts empirical generalization. -/
namespace Q12.RiskGeometry

/-- Cross-multiplied decomposition of raw-minus-hard projected loss.
`A`, `B`, and `P` denote measured broken-symmetry prediction power,
its target inner product, and target power, respectively. `A*P-B*B`
is the numerator of orthogonal breaking energy. -/
theorem rawDifferenceNumerator (A B P : Int) :
    P * (A - 2 * B) = (A * P - B * B) - (2 * B * P - B * B) := by
  grind

/-- For nonzero positive target power, raw prediction is better than hard
projection exactly when orthogonal breaking is below the available
aligned-signal improvement. No division or floating-point estimator is used. -/
theorem rawImprovesIff (A B P : Int) (hp : 0 < P) :
    A - 2 * B < 0 ↔ A * P - B * B < 2 * B * P - B * B := by
  have h := rawDifferenceNumerator A B P
  constructor
  · intro hn
    have hm := Int.mul_neg_of_pos_of_neg hp hn
    omega
  · intro hu
    have hm : P * (A - 2 * B) < 0 := by omega
    have hm0 : P * (A - 2 * B) < P * 0 := by simpa using hm
    exact Int.lt_of_mul_lt_mul_left hm0 (Int.le_of_lt hp)

/-- A pure equivariant target has *no* useful broken-symmetry direction.
With B=P=0 there is no amplitude ratio; raw adds nonnegative power A. -/
theorem pureSymmetryCannotImprove (A : Int) (ha : 0 ≤ A) :
    ¬ (A - 2 * 0 < 0) := by omega

/-- The sum over the 28 unordered distinct pairs of eight orbit members. -/
def pairDifferenceSquares : List Int → Int
  | [] => 0
  | x :: xs => (xs.map (fun y => (x - y) * (x - y))).sum + pairDifferenceSquares xs

/-- Numerator of the finite C8 pair-to-orbit moment identity. Doubling the
unordered sum and dividing by 56 ordered distinct pairs yields 16/7 times
the full centered-orbit mean-square (with positive scale factors). -/
theorem c8PairMoment (a b c d e f g h : Int) :
    pairDifferenceSquares [a,b,c,d,e,f,g,h] =
      8 * (a*a+b*b+c*c+d*d+e*e+f*f+g*g+h*h) -
      (a+b+c+d+e+f+g+h)*(a+b+c+d+e+f+g+h) := by
  simp [pairDifferenceSquares]
  grind

end Q12.RiskGeometry
