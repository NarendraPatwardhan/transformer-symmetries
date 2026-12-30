import Model9Controlled
import Model9RegistryData

/-!
# Exact public compiled query registry crosswalk

The 218-row actual literal comes from the exact observed public inquiry's
pure registry. This independently reconstructs the intended registered
names, typed metric/units/clocks and arm coefficients, then kernel-checks
literal equality. Exact rational contrast algebra is checked independently
of how the native f64 values are calculated.
-/
namespace Model9Registry

open Model9
set_option maxRecDepth 10000
set_option maxHeartbeats 6000000

def expectedMetricChart (step : Nat) (base metric unit chart ga la : String) : List Row :=
  let make := fun family pref terms =>
    let vertex := if pref = "delta" then "Delta" ++ base ++ toString step
                  else base ++ (if pref = "gg" then "GG" else "LL") ++ toString step
    ⟨family ++ "_" ++ chart ++ "_" ++ metric ++ "_" ++ toString (step*32),
     vertex, pref ++ "." ++ metric, unit, step, terms⟩
  [make "C_GG" "gg" [(ga,1)],
   make "C_GL" "ll" [(ga,1)],
   make "C_LG" "gg" [(la,1)],
   make "C_LL" "ll" [(la,1)],
   make "V_G" "delta" [(ga,1)],
   make "V_L" "delta" [(la,1)],
   make "L_G" "gg" [(la,1),(ga,-1)],
   make "L_L" "ll" [(la,1),(ga,-1)],
   make "J" "delta" [(la,1),(ga,-1)]]

def expectedClock (step : Nat) : List Row :=
  [("OffCoeff","off","normalized-target"),
   ("AlongCoeff","along","normalized-target"),
   ("Y","mse","normalized-target-squared")].flatMap fun (base,metric,unit) =>
    expectedMetricChart step base metric unit "O" "gg.original" "ll2.original" ++
    expectedMetricChart step base metric unit "N" "gg.novel" "ll2.novel"

def expected : List Row :=
  [0,8,32,128].flatMap expectedClock ++
  [⟨"Q_O_off_4096","CrossChangeOff128","cross_change.off","normalized-target",128,
    [("gg.original",1),("ll2.original",-1)]⟩,
   ⟨"Q_N_off_4096","CrossChangeOff128","cross_change.off","normalized-target",128,
    [("gg.novel",1),("ll2.novel",-1)]⟩]

theorem actual_registry_exact : actual = expected := by decide +kernel
theorem actual_registry_count : actual.length = 218 := by decide +kernel

/-- Per-source native column semantics. In particular delta is always
    LL minus GG, while cross-change is the opposite evaluator's response
    at k minus that *same source's* opposite evaluator at t0. -/
inductive Column where | gg | ll | delta | crossChange deriving DecidableEq

def sourceValue (c zero : Cells) (t : Support) (column : Column) : Rat :=
  match t,column with
  | .G,.gg => c.gg
  | .G,.ll => c.gl
  | .L,.gg => c.lg
  | .L,.ll => c.ll
  | .G,.delta => c.gl-c.gg
  | .L,.delta => c.ll-c.lg
  | .G,.crossChange => c.gl-zero.gl
  | .L,.crossChange => c.lg-zero.lg

def signed (c zero : Cells) (column : Column) (terms : List (Support × Rat)) : Rat :=
  sumOver terms (fun (t,w) => w * sourceValue c zero t column)

theorem registry_C_GG (c zero : Cells) : signed c zero .gg [(.G,1)] = c.gg := by
  simp [signed,sourceValue,Rat.one_mul,Rat.add_zero]
theorem registry_C_GL (c zero : Cells) : signed c zero .ll [(.G,1)] = c.gl := by
  simp [signed,sourceValue,Rat.one_mul,Rat.add_zero]
theorem registry_C_LG (c zero : Cells) : signed c zero .gg [(.L,1)] = c.lg := by
  simp [signed,sourceValue,Rat.one_mul,Rat.add_zero]
theorem registry_C_LL (c zero : Cells) : signed c zero .ll [(.L,1)] = c.ll := by
  simp [signed,sourceValue,Rat.one_mul,Rat.add_zero]
theorem registry_VG (c zero : Cells) : signed c zero .delta [(.G,1)] = vG c := by
  simp [signed,sourceValue,vG,Rat.one_mul,Rat.add_zero]
theorem registry_VL (c zero : Cells) : signed c zero .delta [(.L,1)] = vL c := by
  simp [signed,sourceValue,vL,Rat.one_mul,Rat.add_zero]
theorem registry_LG (c zero : Cells) : signed c zero .gg [(.L,1),(.G,-1)] = lG c := by
  simp [signed,sourceValue,lG]; grind
theorem registry_LL (c zero : Cells) : signed c zero .ll [(.L,1),(.G,-1)] = lL c := by
  simp [signed,sourceValue,lL]; grind
theorem registry_J (c zero : Cells) : signed c zero .delta [(.L,1),(.G,-1)] = j c := by
  simp [signed,sourceValue,j,vL,vG]; grind
theorem registry_Q (c zero : Cells) (h : ZeroParity zero) :
    signed c zero .crossChange [(.G,1),(.L,-1)] = q c zero := by
  rw [(dominance_cross_change c zero h).1]
  simp [signed,sourceValue,crossChange]; grind

end Model9Registry

#print axioms Model9Registry.actual_registry_exact
#print axioms Model9Registry.registry_J
#print axioms Model9Registry.registry_Q
