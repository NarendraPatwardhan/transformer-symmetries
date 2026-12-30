import Model11Finite

namespace Model11

abbrev Site := Fin 8
inductive Layer where | first | second deriving DecidableEq, Repr

def support (schedule : Schedule) (layer : Layer) : Support :=
  match schedule, layer with
  | .GG, _ => .G | .LL, _ => .L
  | .GL, .first => .G | .GL, .second => .L
  | .LG, .first => .L | .LG, .second => .G

def lag (query key : Site) : Site := ⟨(key.val+8-query.val)%8, Nat.mod_lt _ (by decide)⟩
def activeLag (j : Site) : Bool := j.val ≤ 2 || j.val ≥ 6
def allowedLag (m : Support) (j : Site) : Bool := match m with
  | .G => true | .L => activeLag j

def allowed (m : Support) (i j : Site) : Bool := allowedLag m (lag i j)
def adjacency (m : Support) (i j : Site) : Nat := if allowed m i j then 1 else 0
def colored (m : Support) (i j : Site) : Nat := adjacency m i j + if i=j then 1 else 0
def degree (m : Support) (i : Site) : Nat := ((List.finRange 8).map (adjacency m i)).sum
def pairCount (s : Schedule) : Nat := ((List.finRange 8).map (fun i => degree (support s .first) i + degree (support s .second) i)).sum

def paths (s : Schedule) (i j : Site) : Nat :=
  ((List.finRange 8).map (fun k => adjacency (support s .second) i k * adjacency (support s .first) k j)).sum

def coloredPaths (s : Schedule) (i j : Site) : Nat :=
  ((List.finRange 8).map (fun k => colored (support s .second) i k * colored (support s .first) k j)).sum

def firstArrival (s : Schedule) (i j : Site) : Nat :=
  if i=j then 0 else if allowed (support s .first) i j then 1 else if paths s i j > 0 then 2 else 3

theorem degrees : ∀ i : Site, degree .G i = 8 ∧ degree .L i = 5 := by decide +kernel

theorem exact_pair_counts : pairCount .GG = 128 ∧ pairCount .GL = 104 ∧ pairCount .LG = 104 ∧ pairCount .LL = 80 := by decide +kernel

theorem hybrid_attention_paths : ∀ i j : Site, paths .GL i j = 5 ∧ paths .LG i j = 5 := by decide +kernel

theorem global_attention_paths : ∀ i j : Site, paths .GG i j = 8 := by decide +kernel

def localPathByOffset : Site → Nat := fun j => #[5,4,3,2,2,2,3,4][j.val]!

theorem local_attention_paths : ∀ i j : Site, paths .LL i j = localPathByOffset (lag i j) := by decide +kernel

theorem all_final_reach : ∀ i j : Site,
  0 < paths .GG i j ∧ 0 < paths .GL i j ∧ 0 < paths .LG i j ∧ 0 < paths .LL i j := by decide +kernel

def hybridColoredByOffset : Site → Nat := fun j => #[8,7,7,6,6,6,7,7][j.val]!
def localColoredByOffset : Site → Nat := fun j => #[8,6,5,2,2,2,5,6][j.val]!

theorem hybrid_colored_paths : ∀ i j : Site,
    coloredPaths .GL i j = hybridColoredByOffset (lag i j) ∧ coloredPaths .LG i j = coloredPaths .GL i j := by decide +kernel

theorem local_colored_paths : ∀ i j : Site, coloredPaths .LL i j = localColoredByOffset (lag i j) := by decide +kernel

theorem global_colored_paths : ∀ i j : Site, coloredPaths .GG i j = 10 + (if i=j then 1 else 0) := by decide +kernel

theorem first_arrival_global : ∀ i j : Site, firstArrival .GG i j = (if i=j then 0 else 1) ∧ firstArrival .GL i j = firstArrival .GG i j := by decide +kernel

theorem first_arrival_local : ∀ i j : Site, firstArrival .LG i j = (if i=j then 0 else if activeLag (lag i j) then 1 else 2) ∧ firstArrival .LL i j = firstArrival .LG i j := by decide +kernel

theorem different_first_arrival : firstArrival .GL 0 3 = 1 ∧ firstArrival .LG 0 3 = 2 := by decide +kernel

/-! A finite lag-field restriction. The Option is an explicit absent
    coordinate, not a numerical zero substituted as a learned bias. -/
abbrev Field := Layer → Site → Rat
abbrev Restricted := Site → Option Rat

def restrict (mask : Support) (field : Site → Rat) : Restricted := fun j =>
  if allowedLag mask j then some (field j) else none

theorem mask_extensionality (mask : Support) (v w : Site → Rat)
    (h : ∀ j, allowedLag mask j = true → v j = w j) : restrict mask v = restrict mask w := by
  funext j
  by_cases a : allowedLag mask j = true
  · simp [restrict,a,h j a]
  · simp [restrict,a]

/-- The independent anchor adds the trained-admitted mean drift only to
    dormant coordinates. Actual effective native fields and their initial
    reference are inputs, not learned from outcomes. -/
def admittedMean (field : Site → Rat) : Rat := (field 0+field 1+field 2+field 6+field 7)/5

def shift (initial current : Field) (layer : Layer) : Rat := admittedMean (current layer) - admittedMean (initial layer)

def fullField (train : Support) (policy : Policy) (initial current : Field) : Field := fun l j =>
  match train, policy with
  | .L, .anchor => if activeLag j then current l j else current l j + shift initial current l
  | _, _ => current l j

/-- One complete field per source/policy. The implementation may skip
    overlay on a closed layer, as no admitted coordinate is changed. -/
def selectiveField (train : Support) (policy : Policy) (initial current : Field) (e : Schedule) : Field := fun l j =>
  match support e l with
  | .G => fullField train policy initial current l j
  | .L => current l j

theorem active_unchanged (train : Support) (policy : Policy) (initial current : Field) (l : Layer) (j : Site)
    (h : activeLag j = true) : fullField train policy initial current l j = current l j := by
  cases train <;> cases policy <;> simp [fullField,h]

theorem gg_field_identity (p : Policy) (initial current : Field) : fullField .G p initial current = current := by
  funext l j; cases p <;> rfl

theorem native_field_identity (train : Support) (initial current : Field) : fullField train .native initial current = current := by
  funext l j; cases train <;> rfl

theorem initial_field_identity (train : Support) (p : Policy) (initial : Field) : fullField train p initial initial = initial := by
  funext l j; cases train <;> cases p <;> simp [fullField,shift,Rat.sub_self,Rat.add_zero]

theorem selectively_reopened_extensionality (train : Support) (p : Policy) (initial current : Field) (e : Schedule) (l : Layer) :
    restrict (support e l) (selectiveField train p initial current e l) =
      restrict (support e l) (fullField train p initial current l) := by
  apply mask_extensionality
  intro j hj
  cases hmask : support e l with
  | G => simp [selectiveField,hmask]
  | L => simp [allowedLag,hmask] at hj; simp [selectiveField,hmask,active_unchanged train p initial current l j hj]

/-- An abstract deterministic two-layer evaluation whose only bias input
    is the admitted field. This explicitly states the extensionality
    premise; it is not a native f32 or softmax-library correctness proof. -/
def forward (first : X → Restricted → Y) (second : Y → Restricted → Z)
    (input : X) (e : Schedule) (f : Field) : Z :=
  second (first input (restrict (support e .first) (f .first)))
    (restrict (support e .second) (f .second))

theorem selective_forward_equal (first : X → Restricted → Y) (second : Y → Restricted → Z)
    (input : X) (train : Support) (p : Policy) (initial current : Field) (e : Schedule) :
    forward first second input e (selectiveField train p initial current e) =
    forward first second input e (fullField train p initial current) := by
  simp only [forward,selectively_reopened_extensionality]

theorem closed_anchor_equal (first : X → Restricted → Y) (second : Y → Restricted → Z)
    (input : X) (initial current : Field) :
    forward first second input .LL (fullField .L .anchor initial current) = forward first second input .LL current := by
  rw [← selective_forward_equal first second input .L .anchor initial current .LL]
  rfl

end Model11
