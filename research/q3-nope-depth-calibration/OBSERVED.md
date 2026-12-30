# More layers improve ordering, but did not yet identify the requested positions

**Question.** Does greater depth make a no-position Transformer learn a particular interior contrast, rather than a broad preference for later inputs?

Using one fresh matched public-development seed, we trained the same 16-wide, 2-head causal-prefix network at two and four layers. The terminal query always read all eight data tokens and never appeared as a key. The target, input distribution, initial values of shared named tensors, optimizer and 4,096 sample draws were frozen before training. The complete finite population of 256 inputs was evaluated. This is a fixed-exposure comparison, not equal-FLOP or equal-parameter training.

| Metric at 256 updates | 2 layers | 4 layers |
|---|---:|---:|
| MSE | .45248 | .38802 |
| Invariant amplitude | 1.06950 | 1.01986 |
| Signed interior-order amplitude | .10022 | .21456 |
| Max absolute swap response | .59441 | .62842 |
| Active parameters | 4,304 | 8,528 |
| Training forward leading MACs | 164,298,752 | 326,828,032 |
| Training backward leading MACs | 328,597,504 | 653,656,064 |

Both arms failed the unchanged competence gate (order amplitude below .40). Four layers reduced risk by .06447 but increased order amplitude by .11434, short of the preregistered .15 increment. This is a genuine observed improvement without meeting the locked incremental claim.

The precise effect is clearer when decomposing the predicted scalar into an orthogonal projection on each of the eight independent sign-valued data inputs. The target's additive coefficients at sites 3 and 6 are −.25 and +.75; all other sites should have +.25.

| Site | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Required | .250 | .250 | −.250 | .250 | .250 | .750 | .250 | .250 |
| 2 layers | .258 | .152 | .210 | .257 | .289 | .311 | .326 | .337 |
| 4 layers | .235 | .095 | .118 | .200 | .274 | .333 | .376 | .409 |

The four-layer fit still increases monotonically from site 2 onward (site 1 remains an exception) and does not peak at site 6 or become negative at site 3. Its nonlinear prediction power also dropped from .00957 to .00467. In this block, additional depth sharpened a broad recency-shaped additive behavior. It did not establish the targeted positional discrimination. This observation is not a measurement of attention weights or evidence that a specific internal mechanism caused the slope.

## Separate structural question: architecture-imposed indistinguishability

Without explicit positions, a first-layer data token's query state depends only on its own sign. Denote the multiplicity of predecessor color c by m_c, score s(q,c) and value v(c). The exact real-arithmetic attention contraction for each head is
`sum_c m_c exp(s(q,c)) v(c) / sum_c m_c exp(s(q,c))`.
Rescaling every multiplicity equally leaves this expression unchanged. Equal query states and equal normalized predecessor-color histograms therefore remain indistinguishable after the shared attention and pointwise transformations. This is an upper bound on the distinctions a network could learn, not a proof of sufficient finite-width representation or a statement about floating-point rounding.

At depth 1 the terminal sees only the bag of eight signs: 9 possible classes. At depth 2 its predecessors can carry their own sign and normalized positive/negative prefix proportions. We independently enumerate the sorted multiset of those color pairs alongside the terminal's own first-layer bag. The Lean finite witness gives 256 distinct classes out of all 256 payload sequences, already at depth 2, **with or without** a hypothetical distinct anchor. Thus this normalized-color equivalence alone cannot establish a positive collision-derived lower bound at depth 2. That does not prove that the implemented 16-wide/two-head model, or any finite trained network, can decode all such distinctions.

[PrefixColorWitness.lean](PrefixColorWitness.lean) checks five finite combinatorial statements using Lean 4.32.2's `native_decide`: the nine depth-one colors, the two 256-class depth-two witnesses, zero signed-order sum conditional on bag count, and total squared residual 2048 when targets are scaled by four. The latter is exactly 2048/(256×16)=.5 MSE for the best bag-only predictor. This proof method relies on Lean's native computation/compiler trust, rather than a fully kernel-reduced proof of the general real-arithmetic network. Neither that algebraic model argument nor learned floating-point performance is certified by these finite theorems.

## Model revision and next question

Retain `LayerCount` as a causal intervention in the common model, and distinguish an architecture's forced equivalence classes from the learned order amplitude, correct local coefficient sign/peak, invariant amplitude, and actual computational cost. The [contextual graph delta](GRAPH_DELTA.md) is a proposal for the same global SCM; its expanded candidate arrow list is checked acyclic but not admitted or globally merged. Existing ring evidence remains unchanged.

A larger next inquiry should test whether an explicit anchor makes prefix cardinality available to a model for actual positional discrimination, rather than simply making training easier. Compare a withheld anchor, a single visible anchor and a visible anchor with matched multiplicity, at matched depths and seed blocks. A fixed terminal query sees the same payload keys in all arms. The matched-multiplicity variant keeps the anchor's unnormalized count proportional to the prefix's data count, removing the first-layer homogeneous-prefix cardinality cue from the anchor/data count ratio while maintaining an anchor channel. Actual diverse-state attention may retain other count cues. This is a proposed reviewed design, not an experiment already performed.

No new discovery or held-out units were opened for this calibration. Both measured arms and their derived metrics were independently verified through the owner's durable journal. The earlier calibrated public result and the common scientific journal remain distinct historical records.

The owner measured **246.97 seconds end to end**, from admission preparation through the independently verified external final readback, while the separate symmetry branch was concurrently executing. This exceeded the two-minute performance target. The two native fits are very small; the actual bottleneck to investigate is end-to-end admission, shared-ledger verification and external durability orchestration, not a purported advantage based on inner model timings.
