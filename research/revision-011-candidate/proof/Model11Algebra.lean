import Model11Finite

namespace Model11

/-! A cell table indexes **evaluation** masks, not training/evaluation
    source pairs. All operations are exact Rat. Source G/L are the original
    training regimes GG/LL. -/
structure Cells where
  gg : Rat
  gl : Rat
  lg : Rat
  ll : Rat
  deriving DecidableEq, Repr

def cell (c : Cells) : Schedule → Rat
  | .GG => c.gg | .GL => c.gl | .LG => c.lg | .LL => c.ll

def layer1_G (c : Cells) : Rat := c.lg - c.gg
def layer1_L (c : Cells) : Rat := c.ll - c.gl
def layer2_G (c : Cells) : Rat := c.gl - c.gg
def layer2_L (c : Cells) : Rat := c.ll - c.lg
def A1 (c : Cells) : Rat := (layer1_G c + layer1_L c) / 2
def A2 (c : Cells) : Rat := (layer2_G c + layer2_L c) / 2
def V (c : Cells) : Rat := c.ll - c.gg
def D (c : Cells) : Rat := c.lg - c.gl
def K (c : Cells) : Rat := layer2_L c - layer2_G c

def J (g l : Cells) : Rat := V l - V g
def J1 (g l : Cells) : Rat := A1 l - A1 g
def J2 (g l : Cells) : Rat := A2 l - A2 g
def DJ (g l : Cells) : Rat := D l - D g
def MK (g l : Cells) : Rat := K l - K g

def H (n a : Cells) (e : Schedule) : Rat := cell a e - cell n e

theorem allocation_sum (c : Cells) : A1 c + A2 c = V c := by
  simp only [A1,A2,layer1_G,layer1_L,layer2_G,layer2_L,V]; grind

theorem allocation_difference (c : Cells) : A1 c - A2 c = D c := by
  simp only [A1,A2,layer1_G,layer1_L,layer2_G,layer2_L,D]; grind

theorem conditional_difference (c : Cells) : K c = layer1_L c - layer1_G c := by
  simp only [K,layer1_G,layer1_L,layer2_G,layer2_L]; grind

theorem layer_reconstruction (c : Cells) :
    layer1_G c = A1 c - K c/2 ∧ layer1_L c = A1 c + K c/2 ∧
    layer2_G c = A2 c - K c/2 ∧ layer2_L c = A2 c + K c/2 := by
  simp only [A1,A2,K,layer1_G,layer1_L,layer2_G,layer2_L]; grind

theorem moderation_sum (g l : Cells) : J1 g l + J2 g l = J g l := by
  simp only [J1,J2,J]; grind [allocation_sum g,allocation_sum l]

theorem moderation_difference (g l : Cells) : J1 g l - J2 g l = DJ g l := by
  simp only [J1,J2,DJ]; grind [allocation_difference g,allocation_difference l]

theorem moderation_conditional (g l : Cells) :
    MK g l = (layer1_L l - layer1_L g) - (layer1_G l - layer1_G g) ∧
    MK g l = (layer2_L l - layer2_L g) - (layer2_G l - layer2_G g) := by
  simp only [MK,K,layer1_G,layer1_L,layer2_G,layer2_L]; grind

theorem moderation_reconstruction (g l : Cells) :
    J1 g l = (J g l + DJ g l)/2 ∧ J2 g l = (J g l - DJ g l)/2 := by
  grind [moderation_sum g l,moderation_difference g l]

/-- The anchor has no effect on a closed LL evaluator. GG-source anchor
    is native by policy, so only the LL source changes here. -/
theorem anchor_sensitivity (g n a : Cells) (closed : a.ll = n.ll) :
    J g a-J g n = -H n a .GG ∧
    DJ g a-DJ g n = H n a .LG-H n a .GL ∧
    MK g a-MK g n = H n a .GG-H n a .LG-H n a .GL ∧
    J1 g a-J1 g n = (H n a .LG-H n a .GL-H n a .GG)/2 ∧
    J2 g a-J2 g n = (H n a .GL-H n a .LG-H n a .GG)/2 := by
  simp only [J,V,DJ,D,MK,K,J1,J2,A1,A2,layer1_G,layer1_L,layer2_G,layer2_L,H,cell]; grind

theorem closed_anchor_zero (n a : Cells) (closed : a.ll = n.ll) : H n a .LL = 0 := by
  simp [H,cell,closed,Rat.sub_self]

/-- All four fixed-evaluator comparisons at t0. In particular no premise
    says a GL evaluator agrees with LG on the same initial state. -/
theorem initial_moderation_zero (g n a : Cells) (ng : n = g) (an : a = n) :
    J g a = 0 ∧ J1 g a = 0 ∧ J2 g a = 0 ∧ DJ g a = 0 ∧ MK g a = 0 ∧
    (∀ e : Schedule, H n a e = 0) := by
  subst n; subst a; simp [J,J1,J2,DJ,MK,H,Rat.sub_self]

/-- Generic diagonal-preserving independent variation of D and K. -/
def varyOrder (c : Cells) (u : Rat) : Cells := { c with gl := c.gl-u, lg := c.lg+u }
def varyClosure (c : Cells) (v : Rat) : Cells := { c with gl := c.gl+v, lg := c.lg+v }

theorem independent_order_variation (c : Cells) (u : Rat) :
    (varyOrder c u).gg = c.gg ∧ (varyOrder c u).ll = c.ll ∧
    V (varyOrder c u) = V c ∧ D (varyOrder c u) = D c+2*u ∧ K (varyOrder c u) = K c := by
  simp only [varyOrder,V,D,K,layer2_L,layer2_G]; grind

theorem independent_closure_variation (c : Cells) (v : Rat) :
    (varyClosure c v).gg = c.gg ∧ (varyClosure c v).ll = c.ll ∧
    V (varyClosure c v) = V c ∧ D (varyClosure c v) = D c ∧ K (varyClosure c v) = K c-2*v := by
  simp only [varyClosure,V,D,K,layer2_L,layer2_G]; grind

/-- Keeping the entire Model9 native cell table and Model10 full-opening
    H fixed still leaves independently variable new anchored responses. -/
theorem full_anchor_not_constraint_order (g n a : Cells) (u : Rat) :
    H n (varyOrder a u) .GG = H n a .GG ∧ H n (varyOrder a u) .LL = H n a .LL ∧
    J g (varyOrder a u) = J g a ∧ DJ g (varyOrder a u) = DJ g a+2*u ∧
    MK g (varyOrder a u) = MK g a := by
  simp only [H,cell,J,DJ,MK]; grind [independent_order_variation a u]

theorem full_anchor_not_constraint_closure (g n a : Cells) (v : Rat) :
    H n (varyClosure a v) .GG = H n a .GG ∧ H n (varyClosure a v) .LL = H n a .LL ∧
    J g (varyClosure a v) = J g a ∧ DJ g (varyClosure a v) = DJ g a ∧
    MK g (varyClosure a v) = MK g a-2*v := by
  simp only [H,cell,J,DJ,MK]; grind [independent_closure_variation a v]

/-- A finite bounded witness: same GG/LL endpoints, same native table,
    same full anchor H, but distinct independent D/K. Values are synthetic,
    not model observations. -/
def toyG : Cells := ⟨0,1/8,1/8,1/4⟩
def toyNative : Cells := ⟨1/8,1/4,1/4,3/4⟩
def toyAnchor : Cells := ⟨1/4,1/4,1/4,3/4⟩
def toyOrder : Cells := varyOrder toyAnchor (1/8)
def toyClosure : Cells := varyClosure toyAnchor (1/8)

theorem witness_same_history : H toyNative toyOrder .GG = H toyNative toyClosure .GG ∧
    H toyNative toyOrder .LL = 0 ∧ H toyNative toyClosure .LL = 0 ∧
    J toyG toyOrder = J toyG toyAnchor ∧ J toyG toyClosure = J toyG toyAnchor := by decide +kernel

theorem witness_distinct_queries : DJ toyG toyOrder ≠ DJ toyG toyAnchor ∧
    MK toyG toyOrder = MK toyG toyAnchor ∧ DJ toyG toyClosure = DJ toyG toyAnchor ∧
    MK toyG toyClosure ≠ MK toyG toyAnchor := by decide +kernel

def history (g n a : Cells) : Rat × Rat × Rat × Rat × Rat × Rat :=
  (g.gg,g.ll,n.gg,n.ll,a.gg,a.ll)

theorem no_diagonal_DJ (infer : (Rat × Rat × Rat × Rat × Rat × Rat) → Rat) :
    ¬ ∀ g n a : Cells, infer (history g n a) = DJ g a := by
  intro h
  have p := h toyG toyNative toyAnchor
  have q := h toyG toyNative toyOrder
  have same : history toyG toyNative toyAnchor = history toyG toyNative toyOrder := by decide +kernel
  rw [same,q] at p
  exact witness_distinct_queries.1 p

theorem no_diagonal_MK (infer : (Rat × Rat × Rat × Rat × Rat × Rat) → Rat) :
    ¬ ∀ g n a : Cells, infer (history g n a) = MK g a := by
  intro h
  have p := h toyG toyNative toyAnchor
  have q := h toyG toyNative toyClosure
  have same : history toyG toyNative toyAnchor = history toyG toyNative toyClosure := by decide +kernel
  rw [same,q] at p
  exact witness_distinct_queries.2.2.2 p

/-- Realize the table witnesses as deterministic finite SCMs sharing all
    old data and clock-zero parity, not merely arbitrary arrays. State
    captures the historical formation family after training. -/
inductive ToyState where | initial | trainedG | trainedL deriving DecidableEq

def toyInitial : Cells := ⟨0,1/8,1/4,3/8⟩

def toySCM (anchor : Cells) : SCM Unit Unit ToyState Unit Rat where
  context := ()
  learn := fun _ _ t _ k => match k with
    | .t0 => .initial
    | _ => match t with | .G => .trainedG | .L => .trainedL
  panel := fun _ _ => ()
  readout := fun _ state e _ _ => cell (match state with
    | .initial => toyInitial
    | .trainedG => toyG
    | .trainedL => match e.policy with | .native => toyNative | .anchor => anchor) e.schedule

def readCells (m : SCM B Γ S P Rat) (b : B) (t : Support) (z : Chart) (p : Policy) (k : Clock) : Cells :=
  ⟨(solve m b t z ⟨.GG,p⟩ k).readout,
   (solve m b t z ⟨.GL,p⟩ k).readout,
   (solve m b t z ⟨.LG,p⟩ k).readout,
   (solve m b t z ⟨.LL,p⟩ k).readout⟩

theorem toy_scm_initial (a : Cells) (t : Support) (z : Chart) (p : Policy) :
    readCells (toySCM a) () t z p .t0 = toyInitial := rfl

theorem toy_scm_native (a : Cells) (z : Chart) :
    readCells (toySCM a) () .G z .native .t128 = toyG ∧
    readCells (toySCM a) () .G z .anchor .t128 = toyG ∧
    readCells (toySCM a) () .L z .native .t128 = toyNative := ⟨rfl,rfl,rfl⟩

theorem toy_scm_anchor (a : Cells) (z : Chart) :
    readCells (toySCM a) () .L z .anchor .t128 = a := by cases a; rfl

theorem toy_initial_operators_differ : toyInitial.gl ≠ toyInitial.lg := by decide +kernel

/-- The modeled finite fixed-evaluation initial readouts are identical
    under the two training assignments whenever the complete state is
    equal; policy equality is additional, not presumed. -/
theorem model_initial_same_operator (m : SCM B Γ S P Rat) (b : B) (z : Chart) (p : Policy)
    (h : m.learn m.context b .G z .t0 = m.learn m.context b .L z .t0) :
    readCells m b .G z p .t0 = readCells m b .L z p .t0 := by
  simp [readCells,solve,h]

/-- Matched finite expectation respects the signed affine contrasts. -/
theorem expectation_sub (law : BlockLaw B) (eligible : B → Bool) (f g : B → Rat) :
    expectation law eligible (fun b => f b-g b) = expectation law eligible f - expectation law eligible g := by
  unfold expectation
  rw [← sumOver_sub]
  apply sumOver_congr
  intro b hb
  by_cases he : eligible b
  · simp [he]; grind
  · simp [he,Rat.sub_self]

theorem expectation_add (law : BlockLaw B) (eligible : B → Bool) (f g : B → Rat) :
    expectation law eligible (fun b => f b+g b) = expectation law eligible f + expectation law eligible g := by
  unfold expectation
  rw [← sumOver_add]
  apply sumOver_congr
  intro b hb
  by_cases he : eligible b
  · simp only [he,if_true]; exact Rat.mul_add ..
  · simp [he,Rat.add_zero]

theorem expected_moderation_sum (law : BlockLaw B) (eligible : B → Bool) (g l : B → Cells) :
    expectation law eligible (fun b => J1 (g b) (l b)) + expectation law eligible (fun b => J2 (g b) (l b)) =
    expectation law eligible (fun b => J (g b) (l b)) := by
  rw [← expectation_add]
  simp [moderation_sum]

theorem expected_moderation_difference (law : BlockLaw B) (eligible : B → Bool) (g l : B → Cells) :
    expectation law eligible (fun b => J1 (g b) (l b)) - expectation law eligible (fun b => J2 (g b) (l b)) =
    expectation law eligible (fun b => DJ (g b) (l b)) := by
  rw [← expectation_sub]
  simp [moderation_difference]


/-- The nonidentification persists even if the old native table is known
    completely, and the prospective anchored GG/LL endpoints are known. -/
def strongerHistory (g n a : Cells) : Cells × Cells × Rat × Rat := (g,n,a.gg,a.ll)

theorem no_full_native_history_DJ (infer : (Cells × Cells × Rat × Rat) → Rat) :
    ¬ ∀ g n a : Cells, infer (strongerHistory g n a) = DJ g a := by
  intro h
  have p := h toyG toyNative toyAnchor
  have q := h toyG toyNative toyOrder
  have same : strongerHistory toyG toyNative toyAnchor = strongerHistory toyG toyNative toyOrder := by decide +kernel
  rw [same,q] at p
  exact witness_distinct_queries.1 p

theorem no_full_native_history_MK (infer : (Cells × Cells × Rat × Rat) → Rat) :
    ¬ ∀ g n a : Cells, infer (strongerHistory g n a) = MK g a := by
  intro h
  have p := h toyG toyNative toyAnchor
  have q := h toyG toyNative toyClosure
  have same : strongerHistory toyG toyNative toyAnchor = strongerHistory toyG toyNative toyClosure := by decide +kernel
  rw [same,q] at p
  exact witness_distinct_queries.2.2.2 p

/-- Even one additional mixed cell leaves a free coordinate. -/
def varyLG (c : Cells) (u : Rat) : Cells := { c with lg := c.lg+u }
def varyGL (c : Cells) (u : Rat) : Cells := { c with gl := c.gl+u }

theorem fixed_GL_free_LG (c : Cells) (u : Rat) :
    (varyLG c u).gg = c.gg ∧ (varyLG c u).ll = c.ll ∧ (varyLG c u).gl = c.gl ∧
    D (varyLG c u) = D c+u ∧ K (varyLG c u) = K c-u := by
  simp only [varyLG,D,K,layer2_L,layer2_G]; grind

theorem fixed_LG_free_GL (c : Cells) (u : Rat) :
    (varyGL c u).gg = c.gg ∧ (varyGL c u).ll = c.ll ∧ (varyGL c u).lg = c.lg ∧
    D (varyGL c u) = D c-u ∧ K (varyGL c u) = K c-u := by
  simp only [varyGL,D,K,layer2_L,layer2_G]; grind


end Model11
