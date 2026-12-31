import Std

/-! Exact finite structural/resource design for the proposed equal-dimension
rank-one position-profile experiment. These symbolic statements certify neither
native floating-point parity nor learned generalization; the latter needs the
actual matched acquisition. -/
namespace IsoProfile

def H (_ : Fin 8) : Int := 1
def A (i : Fin 8) : Int := if i.val < 4 then -1 else 1
def G (i : Fin 8) : Int := A (i + 6)
def ramp (i : Fin 8) : Int := 2 * (i.val : Int) - 7

def sumRows (q : Fin 8 → Int) : Int := (List.ofFn q).sum
def dot (q r : Fin 8 → Int) : Int := sumRows (fun i => q i * r i)

def shifted (k : Fin 8) (q : Fin 8 → Int) : Fin 8 → Int := fun i => q (i+k)
def sameProfile (q r : Fin 8 → Int) : Prop := ∀ i, q i = r i

theorem shiftedG : sameProfile G (shifted 6 A) := by intro i; rfl

theorem all_equal_magnitude : (∀ i, H i * H i = 1) ∧
    (∀ i, A i * A i = 1) ∧ (∀ i, G i * G i = 1) := by decide

theorem same_unnormalized_energy : dot H H = 8 ∧ dot A A = 8 ∧ dot G G = 8 := by decide

theorem balanced_nonconstant : sumRows A = 0 ∧ sumRows G = 0 := by decide

theorem ramp_alignment : dot ramp ramp = 168 ∧ dot H ramp = 0 ∧
    dot A ramp = 32 ∧ dot G ramp = 0 ∧
    (32:Int)*32*21 = 16*8*168 := by decide

/-- Constant profile preserves every site shift. A/G have no nonidentity
profile stabilizer. This is a fixed-profile statement, not an assertion that
all trained outputs must break symmetry. -/
theorem profile_stabilizers : (∀ k, sameProfile (shifted k H) H) ∧
    (∀ k, sameProfile (shifted k A) A → k = 0) ∧
    (∀ k, sameProfile (shifted k G) G → k = 0) := by
  unfold sameProfile
  decide

/-- The soft profiles have the same cyclic autocorrelation at every lag:
geometry and spectrum of the positional direction are not changed by the
orientation comparison. -/
theorem cyclic_autocorrelation_equal : ∀ k : Fin 8, dot A (shifted k A) = dot G (shifted k G) := by decide

def posEmbed (q x : Fin 8 → Int) (v : Int) : Fin 8 → Int := fun i => x i + q i * v

/-- Rotating the content and the profile together commutes with the rank-one
injection, before subsequent shared ring-equivariant layers. -/
theorem profile_embedding_conjugacy (q x : Fin 8 → Int) (k : Fin 8) (v : Int) :
    shifted k (posEmbed q x v) = posEmbed (shifted k q) (shifted k x) v := rfl

/-- All profiles start at the identical unperturbed function when v=0. -/
theorem zero_position_same (q x : Fin 8 → Int) : posEmbed q x 0 = x := by
  funext i; simp [posEmbed]

/-- The positional chart is injective, not an inert padded parameter array.
A scalar proof applies to each of the 32 feature coordinates. Common nonzero
normalization by sqrt(8) preserves injectivity. -/
theorem constant_injective (u v : Int) (h : ∀ i, H i*u = H i*v) : u=v := by
  simpa [H] using h 0

theorem aligned_injective (u v : Int) (h : ∀ i, A i*u = A i*v) : u=v := by
  have h0 := h 4
  have h4 : A 4 = 1 := by decide
  rw [h4] at h0; simpa using h0

theorem shifted_injective (u v : Int) (h : ∀ i, G i*u = G i*v) : u=v := by
  have h0 := h 0
  have hg : G 0 = 1 := by decide
  rw [hg] at h0; simpa using h0

/-- Frozen exact architecture tensor count, excluding no hidden positions.
Two blocks each have four d×d QKVO, two d×m FFN, four d normalization
coordinates, and h*n relative logits; embedding/readout/dense one-row
positions/final normalization are common to every arm. -/
theorem equal_resource_arithmetic :
    (2*32 + 32 + 2*(4*32*32 + 2*32*64 + 4*32 + 4*8) + 2*32 + 32 : Nat) = 16896 ∧
    (2*32 + 2*(4*32*32+2*32*64)+32 : Nat)=16480 ∧
    (8*32 : Nat)=256 := by decide

/-- Exact finite group obstruction: if aligned target-breaking coordinates
have mean zero over the eight group actions, constant (equivariant) output
error e contributes its own error plus the full breaking target energy.
This verifies algebra, not the numerical magnitudes or attainment of a soft
architecture's optimum. For every fixed base input/site one may scale
rational coordinates to integers; aggregate normalization is common. -/
theorem hard_orbit_floor (e b0 b1 b2 b3 b4 b5 b6 b7 : Int)
    (h : b0+b1+b2+b3+b4+b5+b6+b7=0) :
    (e-b0)*(e-b0)+(e-b1)*(e-b1)+(e-b2)*(e-b2)+(e-b3)*(e-b3)+
    (e-b4)*(e-b4)+(e-b5)*(e-b5)+(e-b6)*(e-b6)+(e-b7)*(e-b7) =
    8*e*e+(b0*b0+b1*b1+b2*b2+b3*b3+b4*b4+b5*b5+b6*b6+b7*b7) := by
  calc
    _ = 8*e*e-2*e*(b0+b1+b2+b3+b4+b5+b6+b7)+
        (b0*b0+b1*b1+b2*b2+b3*b3+b4*b4+b5*b5+b6*b6+b7*b7) := by grind
    _ = _ := by rw [h]; simp

end IsoProfile
