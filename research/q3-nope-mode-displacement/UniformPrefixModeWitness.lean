import Std

/-! A finite algebraic witness, not a trained or simulated model. Scalar
uniform causal prefix aggregation A has A_ij=1/i (1-based), j<=i. A
terminal query reads all 8 data keys uniformly and never acts as a key.
The integer row below is proportional to u A^(d-1), scaled by
8*840^(d-1); 840 is divisible by all 1..8. No BOS, learned tensors,
content-dependent attention, nonlinearities or residual paths occur in
this ideal operator. It cannot certify native transformer behavior. -/
namespace UniformPrefixMode

def first : List Int := List.replicate 8 1

def step (w : List Int) : List Int :=
  (List.range 8).map fun j =>
    (List.range 8).foldl (fun acc i =>
      acc + (if j ≤ i then w[i]?.getD 0 * (840 / Int.ofNat (i+1)) else 0)) 0

def dot (a b : List Int) : Int := (List.zipWith (· * ·) a b).foldl (· + ·) 0

def r : List Int := [0,-5,-3,-1,1,3,5,0]
def l : List Int := [0,15,-26,3,-3,26,-15,0]

def d2 := step first
def d3 := step d2
def d4 := step d3

theorem terminalUniform : dot first r = 0 ∧ dot first l = 0 := by decide

theorem depths :
  dot d2 r = -8274 ∧ dot d2 l = 1792 ∧
  dot d3 r = -7697942 ∧ dot d3 l = 4473336 ∧
  dot d4 r = -4903569006 ∧ dot d4 l = 5112933448 := by decide

/-- R and L unnormalized squared norms are 70 and 1820. Hence the
squared magnitude ratio of the two normalized projections is
26*(r dot)^2/(l dot)^2 when the denominator is nonzero. Integer
cross multiplication certifies the indicated open intervals. -/
theorem exactEnergyRatio : dot r r = 70 ∧ dot l l = 1820 ∧ dot r l = 0 := by decide

def ratioBetween (w : List Int) (a b : Int) : Prop :=
  a*a*(dot w l)*(dot w l) < 26*(dot w r)*(dot w r) ∧
  26*(dot w r)*(dot w r) < b*b*(dot w l)*(dot w l)

theorem depthModeRatios : ratioBetween d2 23 24 ∧ ratioBetween d3 8 9 ∧ ratioBetween d4 4 5 := by unfold ratioBetween; decide
end UniformPrefixMode
