import Std

/-!
# Model 9: finite controlled interventions

The law is over a finite matched exogenous block, not over independently
sampled evaluator cells. All arithmetic here is exact rational arithmetic.
The readout function has no training-label argument after the frozen state
and fixed context have been supplied. That is a structural premise, not
an observational conditional-independence assertion.
-/

namespace Model9

inductive Support where | G | L deriving DecidableEq, Repr
inductive Chart where | O | N deriving DecidableEq, Repr
inductive Clock where | t0 | t8 | t32 | t128 deriving DecidableEq, Repr

def sumOver (xs : List α) (f : α → Rat) : Rat :=
  match xs with
  | [] => 0
  | x :: rest => f x + sumOver rest f

@[simp] theorem sumOver_nil (f : α → Rat) : sumOver [] f = 0 := rfl
@[simp] theorem sumOver_cons (x : α) (xs : List α) (f : α → Rat) :
    sumOver (x :: xs) f = f x + sumOver xs f := rfl

theorem sumOver_congr (xs : List α) (f g : α → Rat)
    (h : ∀ a ∈ xs, f a = g a) : sumOver xs f = sumOver xs g := by
  induction xs with
  | nil => rfl
  | cons x rest ih =>
    simp only [sumOver_cons]
    rw [h x (by simp), ih (fun a ha => h a (by simp [ha]))]

theorem sumOver_zero (xs : List α) : sumOver xs (fun _ => 0) = 0 := by
  induction xs with
  | nil => rfl
  | cons x rest ih => simp [ih, Rat.zero_add]

theorem sumOver_sub (xs : List α) (f g : α → Rat) :
    sumOver xs (fun a => f a - g a) = sumOver xs f - sumOver xs g := by
  induction xs with
  | nil => simp only [sumOver_nil]; grind
  | cons x rest ih =>
    simp only [sumOver_cons, ih]
    grind

theorem sumOver_add (xs : List α) (f g : α → Rat) :
    sumOver xs (fun a => f a + g a) = sumOver xs f + sumOver xs g := by
  induction xs with
  | nil => simp only [sumOver_nil]; grind
  | cons x rest ih =>
    simp only [sumOver_cons, ih]
    grind

theorem sumOver_mul_left (xs : List α) (r : Rat) (f : α → Rat) :
    sumOver xs (fun a => r * f a) = r * sumOver xs f := by
  induction xs with
  | nil => simp
  | cons x rest ih =>
    simp only [sumOver_cons, ih]
    exact (Rat.mul_add ..).symm

/-- A deterministic kernel sums to one at its actual supported value.
    A duplicate or missing support value is explicitly ruled out. -/
theorem sum_delta [DecidableEq α] (xs : List α) (x : α) (f : α → Rat)
    (unique : xs.Nodup) (in_support : x ∈ xs) :
    sumOver xs (fun a => if a = x then f a else 0) = f x := by
  induction xs with
  | nil => simp at in_support
  | cons a rest ih =>
    have split := List.nodup_cons.mp unique
    by_cases same : a = x
    · subst a
      have vanish : sumOver rest (fun a => if a = x then f a else 0) = 0 := by
        calc
          _ = sumOver rest (fun _ => 0) := by
            apply sumOver_congr
            intro b hb
            have ne : b ≠ x := fun eq => split.1 (eq ▸ hb)
            simp [ne]
          _ = 0 := sumOver_zero rest
      simp [vanish, Rat.add_zero]
    · have hx : x ∈ rest := (List.mem_cons.mp in_support).resolve_left (Ne.symm same)
      simp [same, ih split.2 hx, Rat.zero_add]

structure BlockLaw (B : Type) where
  blocks : List B
  weight : B → Rat
  unique : blocks.Nodup
  nonnegative : ∀ b ∈ blocks, 0 ≤ weight b
  normalized : sumOver blocks weight = 1

/-- The actual finite scientific unit accounting: six matched blocks;
    four cells per block do not create 24 independent units. -/
def sixBlockLaw : BlockLaw (Fin 6) where
  blocks := List.finRange 6
  weight := fun _ => 1/6
  unique := by decide +kernel
  nonnegative := by intro b hb; grind
  normalized := by
    change sumOver (List.finRange 6) (fun _ => 1/6) = 1
    decide +kernel

theorem six_block_count : sixBlockLaw.blocks.length = 6 := by decide +kernel

/-- The finite structural model. Γ is a fixed architecture, basis and
    numerical context. Matching retains arbitrary dependence between
    state formation and panel through the *same* exogenous block B. -/
structure SCM (B Γ S P C : Type) where
  context : Γ
  learn : Γ → B → Support → Chart → Clock → S
  panel : Γ → B → P
  readout : Γ → S → Support → P → Chart → C

structure World (S P C : Type) where
  state : S
  panel : P
  readout : C

/-- Joint hard interventions on training T, chart Z and evaluation E.
    E is downstream: it cannot alter learned state or fixed panel. -/
def solve (m : SCM B Γ S P C) (b : B) (t : Support) (z : Chart)
    (e : Support) (k : Clock) : World S P C :=
  let s := m.learn m.context b t z k
  let p := m.panel m.context b
  ⟨s, p, m.readout m.context s e p z⟩

/-- Hard surgery on frozen state as well. Not a claim that arbitrary
    observational conditioning on trained weights has this meaning. -/
def solveFixed (m : SCM B Γ S P C) (b : B) (_t : Support) (z : Chart)
    (e : Support) (s : S) : World S P C :=
  let p := m.panel m.context b
  ⟨s, p, m.readout m.context s e p z⟩

theorem downstream_state_panel_invariance (m : SCM B Γ S P C) (b : B)
    (t : Support) (z : Chart) (k : Clock) (e e' : Support) :
    (solve m b t z e k).state = (solve m b t z e' k).state ∧
    (solve m b t z e k).panel = (solve m b t z e' k).panel := ⟨rfl,rfl⟩

/-- Rule-3 style action deletion in the explicit structural profile,
    after hard intervention on the complete frozen state. -/
theorem fixed_state_action_deletion (m : SCM B Γ S P C) (b : B)
    (t t' : Support) (z : Chart) (e : Support) (s : S) :
    solveFixed m b t z e s = solveFixed m b t' z e s := rfl

theorem frozen_evaluation_is_surgery_at_actual_state (m : SCM B Γ S P C) (b : B)
    (t : Support) (z : Chart) (e : Support) (k : Clock) :
    solve m b t z e k = solveFixed m b t z e (m.learn m.context b t z k) := rfl

/-- Exact finite exogenous expectation, allowing a fixed eligibility
    event on the block rather than selecting on post-treatment response. -/
def expectation (law : BlockLaw B) (eligible : B → Bool) (f : B → Rat) : Rat :=
  sumOver law.blocks (fun b => if eligible b then law.weight b * f b else 0)

def response (m : SCM B Γ S P C) (law : BlockLaw B) (eligible : B → Bool)
    (t : Support) (z : Chart) (e : Support) (k : Clock) (stat : C → Rat) : Rat :=
  expectation law eligible (fun b => stat (solve m b t z e k).readout)

theorem fixed_state_expected_action_deletion (m : SCM B Γ S P C)
    (law : BlockLaw B) (eligible : B → Bool) (t t' : Support) (z : Chart)
    (e : Support) (s : S) (stat : C → Rat) :
    expectation law eligible (fun b => stat (solveFixed m b t z e s).readout) =
      expectation law eligible (fun b => stat (solveFixed m b t' z e s).readout) := by
  unfold expectation
  apply sumOver_congr
  intro b _
  simp only
  rw [fixed_state_action_deletion m b t t' z e s]

/-- Finite truncated factorization in the structural graph: B retains its
    law; T,Z,E are assigned; S and P have deterministic kernels; C is
    evaluated from frozen S,E,P,Z and fixed Γ. No observational positivity
    at the cross-cells is assumed or asserted. -/
def gFormula [DecidableEq S] [DecidableEq P]
    (m : SCM B Γ S P C) (law : BlockLaw B) (eligible : B → Bool)
    (states : List S) (panels : List P)
    (t : Support) (z : Chart) (e : Support) (k : Clock) (stat : C → Rat) : Rat :=
  expectation law eligible (fun b =>
    sumOver states (fun s =>
      if s = m.learn m.context b t z k then
        sumOver panels (fun p =>
          if p = m.panel m.context b then stat (m.readout m.context s e p z) else 0)
      else 0))

theorem finite_g_formula [DecidableEq S] [DecidableEq P]
    (m : SCM B Γ S P C) (law : BlockLaw B) (eligible : B → Bool)
    (states : List S) (panels : List P)
    (t : Support) (z : Chart) (e : Support) (k : Clock) (stat : C → Rat)
    (state_unique : states.Nodup) (panel_unique : panels.Nodup)
    (state_support : ∀ b ∈ law.blocks, m.learn m.context b t z k ∈ states)
    (panel_support : ∀ b ∈ law.blocks, m.panel m.context b ∈ panels) :
    response m law eligible t z e k stat =
      gFormula m law eligible states panels t z e k stat := by
  unfold response gFormula expectation
  apply sumOver_congr
  intro b hb
  by_cases he : eligible b
  · simp only [he, if_true]
    congr 1
    rw [sum_delta states (m.learn m.context b t z k) _ state_unique (state_support b hb)]
    rw [sum_delta panels (m.panel m.context b) _ panel_unique (panel_support b hb)]
    rfl
  · simp [he]

/-- Probability of a readout event under the controlled intervention. -/
def probability (m : SCM B Γ S P C) (law : BlockLaw B) (eligible : B → Bool)
    (t : Support) (z : Chart) (e : Support) (k : Clock) (event : C → Bool) : Rat :=
  response m law eligible t z e k (fun c => if event c then 1 else 0)

def evidenceMass (law : BlockLaw B) (eligible : B → Bool) : Rat :=
  expectation law eligible (fun _ => 1)

/-- The evidence denominator is fixed once on B, independently of
    assigned T,Z,E. Zero-mass evidence is refused rather than divided. -/
def conditionalProbability (m : SCM B Γ S P C) (law : BlockLaw B)
    (eligible : B → Bool) (event : C → Bool)
    (t : Support) (z : Chart) (e : Support) (k : Clock) : Option Rat :=
  if evidenceMass law eligible = 0 then none
  else some (probability m law eligible t z e k event / evidenceMass law eligible)

theorem conditional_finite_g_formula [DecidableEq S] [DecidableEq P]
    (m : SCM B Γ S P C) (law : BlockLaw B) (eligible : B → Bool)
    (states : List S) (panels : List P) (event : C → Bool)
    (t : Support) (z : Chart) (e : Support) (k : Clock)
    (state_unique : states.Nodup) (panel_unique : panels.Nodup)
    (state_support : ∀ b ∈ law.blocks, m.learn m.context b t z k ∈ states)
    (panel_support : ∀ b ∈ law.blocks, m.panel m.context b ∈ panels)
    (mass_nonzero : evidenceMass law eligible ≠ 0) :
    conditionalProbability m law eligible event t z e k =
    some (gFormula m law eligible states panels t z e k
      (fun c => if event c then 1 else 0) / evidenceMass law eligible) := by
  simp only [conditionalProbability, mass_nonzero, if_false, probability]
  rw [finite_g_formula m law eligible states panels t z e k _ state_unique
    panel_unique state_support panel_support]

theorem zero_evidence_refused (m : SCM B Γ S P C) (law : BlockLaw B)
    (eligible : B → Bool) (event : C → Bool) (t : Support) (z : Chart)
    (e : Support) (k : Clock) (h : evidenceMass law eligible = 0) :
    conditionalProbability m law eligible event t z e k = none := by
  simp [conditionalProbability,h]

theorem unconditioned_evidence_mass (law : BlockLaw B) :
    evidenceMass law (fun _ => true) = 1 := by
  unfold evidenceMass expectation
  calc
    _ = sumOver law.blocks law.weight := by
      apply sumOver_congr
      intro b _
      simp [Rat.mul_one]
    _ = 1 := law.normalized

/-! ## Controlled cell algebra and the two-clock query -/

structure Cells where
  gg : Rat
  gl : Rat
  lg : Rat
  ll : Rat
  deriving DecidableEq

def cells (m : SCM B Γ S P Rat) (b : B) (z : Chart) (k : Clock) : Cells :=
  ⟨(solve m b .G z .G k).readout, (solve m b .G z .L k).readout,
   (solve m b .L z .G k).readout, (solve m b .L z .L k).readout⟩

def vG (c : Cells) : Rat := c.gl - c.gg
def vL (c : Cells) : Rat := c.ll - c.lg
def lG (c : Cells) : Rat := c.lg - c.gg
def lL (c : Cells) : Rat := c.ll - c.gl
def j (c : Cells) : Rat := vL c - vG c
def eDiag (c : Cells) : Rat := c.ll - c.gg
def vBar (c : Cells) : Rat := (vG c + vL c) / 2
def lBar (c : Cells) : Rat := (lG c + lL c) / 2
def vGrowth (c zero : Cells) : Rat := vBar c - vBar zero
def q (c zero : Cells) : Rat := vGrowth c zero - lBar c
def crossChange (c zero : Cells) : Rat := (c.gl-zero.gl) - (c.lg-zero.lg)

theorem factorial_interaction (c : Cells) :
    j c = lL c - lG c ∧ j c = c.ll - c.lg - c.gl + c.gg := by
  simp only [j,vL,vG,lL,lG]
  grind

theorem two_joint_paths (c : Cells) :
    eDiag c = vG c + lL c ∧ eDiag c = lG c + vL c := by
  simp only [eDiag,vG,vL,lG,lL]
  grind

theorem symmetric_bookkeeping (c : Cells) : eDiag c = vBar c + lBar c := by
  simp only [eDiag,vBar,lBar,vG,vL,lG,lL]
  grind

/-- Named actual state parity is an explicit premise; fixed evaluator
    responses then agree across training at t0. Different operators are
    not asserted equal. -/
def ZeroParity (zero : Cells) : Prop := zero.gg = zero.lg ∧ zero.gl = zero.ll

theorem model_zero_parity (m : SCM B Γ S P Rat) (b : B) (z : Chart)
    (h : m.learn m.context b .G z .t0 = m.learn m.context b .L z .t0) :
    ZeroParity (cells m b z .t0) := by
  unfold ZeroParity cells solve
  simp [h]

theorem zero_equalities (zero : Cells) (h : ZeroParity zero) :
    lG zero = 0 ∧ lL zero = 0 ∧ j zero = 0 ∧
    vG zero = vL zero ∧ vG zero = eDiag zero ∧ vBar zero = eDiag zero ∧ lBar zero = 0 := by
  rcases h with ⟨hG,hL⟩
  simp only [lG,lL,j,vG,vL,eDiag,vBar,lBar]
  grind

theorem dominance_cross_change (c zero : Cells) (h : ZeroParity zero) :
    q c zero = crossChange c zero ∧ q c zero = c.gl-c.lg-eDiag zero := by
  rcases h with ⟨hG,hL⟩
  simp only [q,vGrowth,vBar,lBar,vG,vL,lG,lL,crossChange,eDiag]
  grind

theorem growth_decomposition (c zero : Cells) (h : ZeroParity zero) :
    eDiag c - eDiag zero = vGrowth c zero + lBar c := by
  have hz := zero_equalities zero h
  have hc := symmetric_bookkeeping c
  simp only [vGrowth]
  grind

theorem fixed_G_state_effect (m : SCM B Γ S P Rat) (b : B) (z : Chart) (k : Clock) :
    vG (cells m b z k) =
      (solveFixed m b .G z .L (m.learn m.context b .G z k)).readout -
      (solveFixed m b .G z .G (m.learn m.context b .G z k)).readout := rfl

theorem fixed_L_state_effect (m : SCM B Γ S P Rat) (b : B) (z : Chart) (k : Clock) :
    vL (cells m b z k) =
      (solveFixed m b .L z .L (m.learn m.context b .L z k)).readout -
      (solveFixed m b .L z .G (m.learn m.context b .L z k)).readout := rfl

/-- Linear contrasts commute with a finite matched block expectation.
    This does not turn four cells into independent statistical units. -/
theorem expectation_sub (law : BlockLaw B) (eligible : B → Bool) (f g : B → Rat) :
    expectation law eligible (fun b => f b - g b) =
      expectation law eligible f - expectation law eligible g := by
  unfold expectation
  rw [← sumOver_sub]
  apply sumOver_congr
  intro b _
  by_cases he : eligible b
  · simp [he]
    grind
  · simp [he]; grind

def expectedCells (law : BlockLaw B) (eligible : B → Bool) (f : B → Cells) : Cells :=
  ⟨expectation law eligible (fun b => (f b).gg),
   expectation law eligible (fun b => (f b).gl),
   expectation law eligible (fun b => (f b).lg),
   expectation law eligible (fun b => (f b).ll)⟩

theorem expected_VG (law : BlockLaw B) (eligible : B → Bool) (f : B → Cells) :
    expectation law eligible (fun b => vG (f b)) = vG (expectedCells law eligible f) := by
  exact expectation_sub law eligible _ _
theorem expected_VL (law : BlockLaw B) (eligible : B → Bool) (f : B → Cells) :
    expectation law eligible (fun b => vL (f b)) = vL (expectedCells law eligible f) := by
  exact expectation_sub law eligible _ _
theorem expected_LG (law : BlockLaw B) (eligible : B → Bool) (f : B → Cells) :
    expectation law eligible (fun b => lG (f b)) = lG (expectedCells law eligible f) := by
  exact expectation_sub law eligible _ _
theorem expected_LL (law : BlockLaw B) (eligible : B → Bool) (f : B → Cells) :
    expectation law eligible (fun b => lL (f b)) = lL (expectedCells law eligible f) := by
  exact expectation_sub law eligible _ _
theorem expected_J (law : BlockLaw B) (eligible : B → Bool) (f : B → Cells) :
    expectation law eligible (fun b => j (f b)) = j (expectedCells law eligible f) := by
  unfold j
  rw [expectation_sub, expected_VL, expected_VG]
theorem expected_E (law : BlockLaw B) (eligible : B → Bool) (f : B → Cells) :
    expectation law eligible (fun b => eDiag (f b)) = eDiag (expectedCells law eligible f) := by
  exact expectation_sub law eligible _ _

theorem expected_zero_parity (law : BlockLaw B) (eligible : B → Bool)
    (zero : B → Cells) (h : ∀ b, ZeroParity (zero b)) :
    ZeroParity (expectedCells law eligible zero) := by
  constructor
  · unfold expectedCells expectation
    apply sumOver_congr
    intro b _
    simp only
    rw [(h b).1]
  · unfold expectedCells expectation
    apply sumOver_congr
    intro b _
    simp only
    rw [(h b).2]

theorem expected_Q (law : BlockLaw B) (eligible : B → Bool)
    (f zero : B → Cells) (h : ∀ b, ZeroParity (zero b)) :
    expectation law eligible (fun b => q (f b) (zero b)) =
      q (expectedCells law eligible f) (expectedCells law eligible zero) := by
  have hp := expected_zero_parity law eligible zero h
  rw [(dominance_cross_change _ _ hp).1]
  calc
    _ = expectation law eligible (fun b => crossChange (f b) (zero b)) := by
      unfold expectation
      apply sumOver_congr
      intro b _
      simp only
      rw [(dominance_cross_change _ _ (h b)).1]
    _ = _ := by
      unfold crossChange
      rw [expectation_sub, expectation_sub, expectation_sub]
      rfl

/-! ## Concrete diagonal-only nonidentification witness -/

abbrev ToyModel := SCM Unit Unit (Support × Clock) Unit Rat

def toyLearn (_ : Unit) (_ : Unit) (t : Support) (_ : Chart) (k : Clock) : Support × Clock :=
  if k = .t0 then (.G,k) else (t,k)

/-- Both models have the same diagonal at every chart and clock, but
    differ in off-diagonal responses at the endpoint. -/
def toyReadout (a : Bool) (_ : Unit) (s : Support × Clock) (e : Support)
    (_ : Unit) (_ : Chart) : Rat :=
  if s.2 = .t128 then
    match s.1, e with
    | .G,.G => 0
    | .L,.L => 1/2
    | .G,.L => if a then 1/4 else 0
    | .L,.G => if a then 0 else 3/4
  else 0

def toyModel (a : Bool) : ToyModel :=
  ⟨(),toyLearn,fun _ _ => (),toyReadout a⟩

def diagonal (m : ToyModel) (t : Support) (z : Chart) (k : Clock) : Rat :=
  (solve m () t z t k).readout

theorem toy_same_diagonal : diagonal (toyModel true) = diagonal (toyModel false) := by
  funext t z k
  cases t <;> cases k <;> rfl

theorem toy_zero_parity (a : Bool) (z : Chart) : ZeroParity (cells (toyModel a) () z .t0) := by
  apply model_zero_parity
  rfl

theorem toy_interaction_q_distinct :
    j (cells (toyModel true) () .O .t128) = 1/4 ∧
    j (cells (toyModel false) () .O .t128) = -1/4 ∧
    q (cells (toyModel true) () .O .t128) (cells (toyModel true) () .O .t0) = 1/4 ∧
    q (cells (toyModel false) () .O .t128) (cells (toyModel false) () .O .t0) = -3/4 := by
  simp [j,q,vGrowth,vBar,lBar,vG,vL,lG,lL,cells,solve,toyModel,toyLearn,toyReadout]
  grind

def targetJQ (m : ToyModel) : Rat × Rat :=
  (j (cells m () .O .t128),q (cells m () .O .t128) (cells m () .O .t0))

/-- No function of *only* the complete diagonal scalar record can identify
    J and Q over this finite SCM class. Known full state/program and new
    controlled cross-evaluation are additional information, not assumed. -/
theorem diagonal_only_not_identified :
    ¬ ∃ estimator : (Support → Chart → Clock → Rat) → Rat × Rat,
      ∀ a : Bool, estimator (diagonal (toyModel a)) = targetJQ (toyModel a) := by
  rintro ⟨f,h⟩
  have same := h true
  rw [toy_same_diagonal, h false] at same
  have ne : targetJQ (toyModel false) ≠ targetJQ (toyModel true) := by
    intro eq
    have hj := congrArg Prod.fst eq
    change j (cells (toyModel false) () .O .t128) = j (cells (toyModel true) () .O .t128) at hj
    rw [toy_interaction_q_distinct.2.1, toy_interaction_q_distinct.1] at hj
    grind
  exact ne same

theorem diagonal_only_J_not_identified :
    ¬ ∃ estimator : (Support → Chart → Clock → Rat) → Rat,
      ∀ a : Bool, estimator (diagonal (toyModel a)) = (targetJQ (toyModel a)).1 := by
  rintro ⟨f,h⟩
  have same := h true
  rw [toy_same_diagonal,h false] at same
  change j (cells (toyModel false) () .O .t128) =
      j (cells (toyModel true) () .O .t128) at same
  rw [toy_interaction_q_distinct.2.1,toy_interaction_q_distinct.1] at same
  grind

theorem diagonal_only_Q_not_identified :
    ¬ ∃ estimator : (Support → Chart → Clock → Rat) → Rat,
      ∀ a : Bool, estimator (diagonal (toyModel a)) = (targetJQ (toyModel a)).2 := by
  rintro ⟨f,h⟩
  have same := h true
  rw [toy_same_diagonal,h false] at same
  change q (cells (toyModel false) () .O .t128) (cells (toyModel false) () .O .t0) =
      q (cells (toyModel true) () .O .t128) (cells (toyModel true) () .O .t0) at same
  rw [toy_interaction_q_distinct.2.2.2,toy_interaction_q_distinct.2.2.1] at same
  grind

/-! ## Dormant support and optional completion algebra

No exponential or native f32 equality is assumed. The structural support
statement is exact for an isolated mask; actual numerical softmax and
bitwise witnesses are separate native obligations.
-/

def admitted (i : Fin 8) : Bool := i.val ≤ 2 || i.val ≥ 6
def masked (w : Fin 8 → Rat) (i : Fin 8) : Rat := if admitted i then w i else 0

theorem dormant_support_invariance (w w' : Fin 8 → Rat)
    (h : ∀ i, admitted i = true → w i = w' i) : masked w = masked w' := by
  funext i
  by_cases hi : admitted i
  · simp [masked,hi,h i hi]
  · simp [masked,hi]

def admittedMass (w : Fin 8 → Rat) : Rat := sumOver (List.finRange 8) (masked w)
def restrictedProb (w : Fin 8 → Rat) (i : Fin 8) : Rat := masked w i / admittedMass w

theorem dormant_normalized_invariance (w w' : Fin 8 → Rat)
    (h : ∀ i, admitted i = true → w i = w' i) :
    restrictedProb w = restrictedProb w' := by
  have hm := dormant_support_invariance w w' h
  unfold restrictedProb admittedMass
  rw [hm]

def anchoredDormant (d0 a0 ak : Rat) : Rat := d0 + (ak-a0)
theorem anchored_at_zero (d0 a0 : Rat) : anchoredDormant d0 a0 a0 = d0 := by
  unfold anchoredDormant
  grind
theorem anchored_preserves_separation (d0 a0 ak : Rat) :
    ak-anchoredDormant d0 a0 ak = a0-d0 := by
  unfold anchoredDormant
  grind

/-- H changes only the reopened LL-trained/GG-evaluated cell. Zero anchor
    remains unchanged. This is a sensitivity identity for a future
    separately reviewed operator, not an executed completion. -/
def completed (c : Cells) (H : Rat) : Cells := {c with lg := c.lg + H}

theorem completion_sensitivity (c zero : Cells) (H : Rat) :
    j (completed c H) = j c - H ∧ q (completed c H) zero = q c zero - H ∧
    eDiag (completed c H) = eDiag c ∧ lL (completed c H) = lL c := by
  simp only [completed,j,q,vGrowth,vBar,lBar,vG,vL,lG,lL,eDiag]
  grind

end Model9

#print axioms Model9.finite_g_formula
#print axioms Model9.conditional_finite_g_formula
#print axioms Model9.fixed_state_action_deletion
#print axioms Model9.dominance_cross_change
#print axioms Model9.expected_Q
#print axioms Model9.diagonal_only_not_identified
#print axioms Model9.diagonal_only_J_not_identified
#print axioms Model9.diagonal_only_Q_not_identified
#print axioms Model9.sixBlockLaw
#print axioms Model9.fixed_state_expected_action_deletion
#print axioms Model9.dormant_normalized_invariance
#print axioms Model9.completion_sensitivity
