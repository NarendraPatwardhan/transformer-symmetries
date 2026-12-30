import Std

/-!
Finite combinatorial witness for the actual eight-port sign task.
The model's shared content-only attention maps an equal normalized multiset
of equal predecessor states, with equal query states, to equal contractions.
This file certifies the enumerated colors, not representability of every
finite function by the learned width-16 model.
-/

namespace Q3.PrefixColors

def payloadBit (payload site : Nat) : Nat := (payload / 2^site) % 2

def prefixPositiveCount (payload lastSite : Nat) : Nat :=
  ((List.range (lastSite + 1)).map (payloadBit payload)).sum

def payloadPositiveCount (payload : Nat) : Nat := prefixPositiveCount payload 7

/-- Injective encoding of (query sign, normalized proportion of positives).
The base 10 fields accommodate both numerator and denominator ≤ 9. -/
def prefixColor (payload site : Nat) (anchor : Bool) : Nat :=
  let positives := prefixPositiveCount payload site
  let denominator := site + 1
  let divisor := if anchor then 1 else Nat.gcd positives denominator
  -- With a separately typed anchor in every prefix, equality of normalized
  -- anchor proportion identifies its cardinality. The unanchored version
  -- retains only the reduced sign proportions and the query sign.
  100 * payloadBit payload site + 10 * (positives / divisor) + denominator / divisor

/-- Terminal receives the whole payload bag under both support policies. -/
def terminalColorOne (payload : Nat) : Nat := payloadPositiveCount payload

/-- Equal first-block terminal state and equal multiset of first-block
payload colors are a necessary condition for architecture-imposed equality
under the normalized-multiset color-refinement rule. A fixed anchor is present
once under the anchored regime and therefore does not alter this signature. -/
def terminalColorTwo (payload : Nat) (anchor : Bool) : List Nat :=
  terminalColorOne payload ::
    (((List.range 8).map (fun site => prefixColor payload site anchor)).mergeSort (· ≤ ·))

def allPayloads : List Nat := List.range 256

theorem depthOneColorCount :
    ((allPayloads.map terminalColorOne).eraseDups).length = 9 := by native_decide

theorem depthTwoUnanchoredColorCount :
    ((allPayloads.map (fun p => terminalColorTwo p false)).eraseDups).length = 256 := by
  native_decide

theorem depthTwoAnchoredColorCount :
    ((allPayloads.map (fun p => terminalColorTwo p true)).eraseDups).length = 256 := by
  native_decide

/-- The order component multiplied by 4, using 1-indexed sites 6 and 3. -/
def orderScaled (payload : Nat) : Int :=
  4 * (Int.ofNat (payloadBit payload 5) - Int.ofNat (payloadBit payload 2))

/-- The signed interior component has zero mean within each bag class. -/
theorem bagConditionalOrderSumZero :
    ((List.range 9).all (fun n =>
      (((allPayloads.filter (fun p => terminalColorOne p == n)).map orderScaled).sum) == 0)) = true := by
  native_decide

/-- With squared scaling by 16 and uniform 256-payload mass,
    2048/(16*256) = 1/2 is the exact order-blind risk floor. -/
theorem totalSquaredOrderResidual :
    ((allPayloads.map (fun p => orderScaled p * orderScaled p)).sum) = 2048 := by
  native_decide

end Q3.PrefixColors
