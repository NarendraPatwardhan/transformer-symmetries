import Std

/-!
# Model 11: finite controlled interventions

The law is over a finite matched exogenous block, not over independently
sampled evaluator cells. All arithmetic here is exact rational arithmetic.
The readout function has no training-label argument after the frozen state
and fixed context have been supplied. That is a structural premise, not
an observational conditional-independence assertion.
-/

namespace Model11

inductive Support where | G | L deriving DecidableEq, Repr
inductive Schedule where | GG | GL | LG | LL deriving DecidableEq, Repr
inductive Policy where | native | anchor deriving DecidableEq, Repr
structure Evaluation where
  schedule : Schedule
  policy : Policy
  deriving DecidableEq, Repr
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
    paired evaluator cells do not create additional independent units. -/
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
  readout : Γ → S → Evaluation → P → Chart → C

structure World (S P C : Type) where
  state : S
  panel : P
  readout : C

/-- Joint hard interventions on training T, chart Z and evaluation E.
    E is downstream: it cannot alter learned state or fixed panel. -/
def solve (m : SCM B Γ S P C) (b : B) (t : Support) (z : Chart)
    (e : Evaluation) (k : Clock) : World S P C :=
  let s := m.learn m.context b t z k
  let p := m.panel m.context b
  ⟨s, p, m.readout m.context s e p z⟩

/-- Hard surgery on frozen state as well. Not a claim that arbitrary
    observational conditioning on trained weights has this meaning. -/
def solveFixed (m : SCM B Γ S P C) (b : B) (_t : Support) (z : Chart)
    (e : Evaluation) (s : S) : World S P C :=
  let p := m.panel m.context b
  ⟨s, p, m.readout m.context s e p z⟩

theorem downstream_state_panel_invariance (m : SCM B Γ S P C) (b : B)
    (t : Support) (z : Chart) (k : Clock) (e e' : Evaluation) :
    (solve m b t z e k).state = (solve m b t z e' k).state ∧
    (solve m b t z e k).panel = (solve m b t z e' k).panel := ⟨rfl,rfl⟩

/-- Rule-3 style action deletion in the explicit structural profile,
    after hard intervention on the complete frozen state. -/
theorem fixed_state_action_deletion (m : SCM B Γ S P C) (b : B)
    (t t' : Support) (z : Chart) (e : Evaluation) (s : S) :
    solveFixed m b t z e s = solveFixed m b t' z e s := rfl

theorem frozen_evaluation_is_surgery_at_actual_state (m : SCM B Γ S P C) (b : B)
    (t : Support) (z : Chart) (e : Evaluation) (k : Clock) :
    solve m b t z e k = solveFixed m b t z e (m.learn m.context b t z k) := rfl

/-- Exact finite exogenous expectation, allowing a fixed eligibility
    event on the block rather than selecting on post-treatment response. -/
def expectation (law : BlockLaw B) (eligible : B → Bool) (f : B → Rat) : Rat :=
  sumOver law.blocks (fun b => if eligible b then law.weight b * f b else 0)

def response (m : SCM B Γ S P C) (law : BlockLaw B) (eligible : B → Bool)
    (t : Support) (z : Chart) (e : Evaluation) (k : Clock) (stat : C → Rat) : Rat :=
  expectation law eligible (fun b => stat (solve m b t z e k).readout)

theorem fixed_state_expected_action_deletion (m : SCM B Γ S P C)
    (law : BlockLaw B) (eligible : B → Bool) (t t' : Support) (z : Chart)
    (e : Evaluation) (s : S) (stat : C → Rat) :
    expectation law eligible (fun b => stat (solveFixed m b t z e s).readout) =
      expectation law eligible (fun b => stat (solveFixed m b t' z e s).readout) := by
  unfold expectation
  apply sumOver_congr
  intro b _
  simp only
  rw [fixed_state_action_deletion m b t t' z e s]

/-- Finite truncated factorization in the structural graph: B retains its
    law; T,Z,E and policy are assigned; S and P have deterministic kernels; C is
    evaluated from frozen S,E,P,Z and fixed Γ. No observational positivity
    at the cross-cells is assumed or asserted. -/
def gFormula [DecidableEq S] [DecidableEq P]
    (m : SCM B Γ S P C) (law : BlockLaw B) (eligible : B → Bool)
    (states : List S) (panels : List P)
    (t : Support) (z : Chart) (e : Evaluation) (k : Clock) (stat : C → Rat) : Rat :=
  expectation law eligible (fun b =>
    sumOver states (fun s =>
      if s = m.learn m.context b t z k then
        sumOver panels (fun p =>
          if p = m.panel m.context b then stat (m.readout m.context s e p z) else 0)
      else 0))

theorem finite_g_formula [DecidableEq S] [DecidableEq P]
    (m : SCM B Γ S P C) (law : BlockLaw B) (eligible : B → Bool)
    (states : List S) (panels : List P)
    (t : Support) (z : Chart) (e : Evaluation) (k : Clock) (stat : C → Rat)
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
    (t : Support) (z : Chart) (e : Evaluation) (k : Clock) (event : C → Bool) : Rat :=
  response m law eligible t z e k (fun c => if event c then 1 else 0)

def evidenceMass (law : BlockLaw B) (eligible : B → Bool) : Rat :=
  expectation law eligible (fun _ => 1)

/-- The evidence denominator is fixed once on B, independently of
    assigned T,Z,E. Zero-mass evidence is refused rather than divided. -/
def conditionalProbability (m : SCM B Γ S P C) (law : BlockLaw B)
    (eligible : B → Bool) (event : C → Bool)
    (t : Support) (z : Chart) (e : Evaluation) (k : Clock) : Option Rat :=
  if evidenceMass law eligible = 0 then none
  else some (probability m law eligible t z e k event / evidenceMass law eligible)

theorem conditional_finite_g_formula [DecidableEq S] [DecidableEq P]
    (m : SCM B Γ S P C) (law : BlockLaw B) (eligible : B → Bool)
    (states : List S) (panels : List P) (event : C → Bool)
    (t : Support) (z : Chart) (e : Evaluation) (k : Clock)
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
    (e : Evaluation) (k : Clock) (h : evidenceMass law eligible = 0) :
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


/-- The state and policy determine a single representative independently of
    the layer masks. The evaluator is a downstream function of that field. -/
structure FixedRepresentative (Γ S F P C : Type) where
  representative : Γ → S → Policy → F
  forward : Γ → F → Schedule → P → Chart → C

def FixedRepresentative.readout (f : FixedRepresentative Γ S F P C)
    (context : Γ) (state : S) (e : Evaluation) (panel : P) (chart : Chart) : C :=
  f.forward context (f.representative context state e.policy) e.schedule panel chart

theorem fixed_field_across_support (f : FixedRepresentative Γ S F P C)
    (context : Γ) (state : S) (policy : Policy) (left right : Schedule) (panel : P) (chart : Chart) :
    f.readout context state ⟨left, policy⟩ panel chart =
      f.forward context (f.representative context state policy) left panel chart ∧
    f.readout context state ⟨right, policy⟩ panel chart =
      f.forward context (f.representative context state policy) right panel chart := ⟨rfl, rfl⟩

/-- Initial parity follows from equal complete relevant fields, not from
    equality of checkpoint metadata or from interchanging two operators. -/
theorem fixed_schedule_equal_field (f : FixedRepresentative Γ S F P C)
    (context : Γ) (left right : S) (pl pr : Policy) (e : Schedule) (panel : P) (chart : Chart)
    (h : f.representative context left pl = f.representative context right pr) :
    f.readout context left ⟨e,pl⟩ panel chart = f.readout context right ⟨e,pr⟩ panel chart := by
  simp [FixedRepresentative.readout, h]

end Model11
