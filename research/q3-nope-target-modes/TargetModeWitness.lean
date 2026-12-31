import Std
/-! Exact integer identities underlying the two normalized, interior-only
target modes and the grouped replacement-readout split. The square-root
normalizations are interpreted analytically from these exact finite sums. -/
namespace Q3.TargetModes

def ramp : List Int := [0,-5,-3,-1,1,3,5,0]
def residual : List Int := [0,15,-26,3,-3,26,-15,0]
def ones : List Int := List.replicate 8 1
def oldTwice : List Int := [0,0,-1,0,0,1,0,0]
def dot (a b : List Int) : Int := (List.zipWith (· * ·) a b).sum

theorem integerModeGram :
    [dot ones ones,dot ramp ramp,dot residual residual,dot ones ramp,
      dot ones residual,dot ramp residual] = [8,70,1820,0,0,0] := by decide

theorem interiorOnly :
    (ramp.head?,ramp.getLast?,residual.head?,residual.getLast?) =
      (some 0,some 0,some 0,some 0) := by decide

theorem oldContrastDecomposes :
    List.zipWith (· + ·) residual (ramp.map (fun x => 3*x)) =
      oldTwice.map (fun x => 35*x) := by decide

def bit (b i : Nat) : Nat := (b / 2^i) % 2
def sign (b i : Nat) : Int := 2 * Int.ofNat (bit b i) - 1
def signs (b : Nat) : List Int := (List.range 8).map (sign b)
def reverseInterior (b : Nat) : Nat :=
  bit b 0 + 128*bit b 7 + ((List.range 6).map (fun i =>
    (2^(6-i))*bit b (i+1))).sum
def canonical (b : Nat) : Nat :=
  min (min b (255-b)) (min (reverseInterior b) (255-reverseInterior b))
def calibration (b : Nat) : Bool :=
  let c := canonical b % 4
  c == 0 || c == 3
def population : List Nat := List.range 256
def calPanel := population.filter calibration
def heldPanel := population.filter (fun b => !(calibration b))

theorem groupedSplitCardinality :
    (calPanel.length,heldPanel.length,
      (calPanel.map canonical).eraseDups.length,
      (heldPanel.map canonical).eraseDups.length) = (128,128,36,36) := by native_decide

theorem groupedSplitNoLeak :
    population.all (fun b =>
      (calibration b == calibration (255-b)) &&
      (calibration b == calibration (reverseInterior b))) = true := by native_decide

def coordinate (b : Nat) (mode : List Int) : Int := dot (signs b) mode
def panelGram (panel : List Nat) (a b : List Int) : Int :=
  (panel.map (fun x => coordinate x a * coordinate x b)).sum
def gram (panel : List Nat) : List Int :=
  [panelGram panel ones ones,panelGram panel ramp ramp,panelGram panel residual residual,
   panelGram panel ones ramp,panelGram panel ones residual,panelGram panel ramp residual]

theorem fullCensusGram : gram population = [2048,17920,465920,0,0,0] := by native_decide

theorem calibrationGram : gram calPanel = [1152,8960,232960,0,0,0] := by native_decide

theorem assessmentGram : gram heldPanel = [896,8960,232960,0,0,0] := by native_decide

end Q3.TargetModes
