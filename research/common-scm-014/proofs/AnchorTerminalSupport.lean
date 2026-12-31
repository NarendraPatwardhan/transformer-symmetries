import Std

/-! Declared support witness for the same-key S/C anchor compensation
operator, ten sites: anchor=0, payload=1..8, terminal=9. Each Transformer
block is synchronous: output q depends on its own prior state (residual,
query) and visible keys/values at the prior layer. A changed S/C logit
bias acts directly only at a payload query, never on anchor or terminal.
This reachability proof is not a theorem that any admitted effect must be
nonzero, nor about arbitrary attention implementations. -/
namespace AnchorTerminalSupport

def dataSite (q : Nat) : Bool := decide (0 < q ∧ q < 9)

def visible (q k : Nat) : Bool :=
  if q = 0 then decide (k = 0)
  else if q = 9 then dataSite k
  else decide (k ≤ q)

def step (changed : Bool) (prior : List Bool) : List Bool :=
  (List.range 10).map fun q =>
    (changed && dataSite q) || prior[q]?.getD false ||
    (List.range 10).any (fun k => visible q k && prior[k]?.getD false)

def terminalAffected (changes : List Bool) : Bool :=
  ((changes.foldl (fun prior changed => step changed prior) (List.replicate 10 false))[9]?).getD false

/-- The only changed later block at depth 2 is the final synchronous block.
There is no later-policy-to-terminal dependency path, regardless of which
first-layer S/C operator is held fixed. -/
theorem depthTwoOnlyLast : terminalAffected [false,true] = false := by decide

/-- First-block change can reach the terminal at the subsequent block. -/
theorem depthTwoFirstAdmitted : terminalAffected [true,false] = true := by decide

/-- At depth 4 both first-block and later-stack changes have an admitted
structural route; toggling only the last block still has no route. -/
theorem depthFourRoutes :
  terminalAffected [true,false,false,false] = true ∧
  terminalAffected [false,true,true,true] = true ∧
  terminalAffected [false,false,false,true] = false := by decide
end AnchorTerminalSupport
