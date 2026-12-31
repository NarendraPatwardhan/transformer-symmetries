# The prefix-count cue is learned and causally used, but does not solve interior addressing

## What we changed

The earlier two-layer and four-layer NoPE fits preferred later token positions and missed the desired nonmonotone contrast. We therefore crossed depth (2 or 4) with three exact prefix-anchor mechanisms at fixed training exposure. The same separately typed anchor was present in the input tensor in every arm; the terminal query always read only the eight actual data tokens. Withheld (W) prevented payload queries from seeing the anchor; single (S) exposed one anchor; compensated (C) exposed the same key with virtual multiplicity equal to prefix length. The mathematical distinction is that a homogeneous-prefix attention head assigns the single anchor mass a/(a+j*b), but the compensated anchor mass a/(a+b). C retains an anchor content channel without that particular normalized count-ratio cue.

The 24 actual native fits occupy four independent matched training blocks, six arms per block. All arms in a block used the exact same named common initialization and payload sample stream. Each completed fit was evaluated under all three frozen anchor operators. Thus 72 frozen panel evaluations **do not** create new independent training units. We enumerated the complete finite population of 256 sign-valued examples, not an unseen held-out test. The analyses and gates were registered prospectively; the public publication was assembled after the independently retained records.

## Actual native order and risk

Mean over the four matched blocks:

| Depth | Anchor | MSE | Invariant amplitude | Interior-order amplitude | Site 3 weight | Site 6 peak margin | Competent blocks |
|---|---|---:|---:|---:|---:|---:|---:|
| 2 | W | .48560 | 1.01284 | .11859 | +.18016 | −.02450 | 0/4 |
| 2 | S | .45452 | .99053 | .17493 | +.13444 | −.02548 | 0/4 |
| 2 | C | .49012 | .99817 | .08380 | +.20729 | −.01890 | 0/4 |
| 4 | W | .44851 | 1.03429 | .21681 | +.10863 | −.04178 | 0/4 |
| 4 | S | .47706 | 1.00908 | .18493 | +.14544 | −.02122 | 0/4 |
| 4 | C | .48185 | .96394 | .13561 | +.15347 | −.03449 | 0/4 |

The competence gate requires risk≤.40, invariant amplitude≥.60 and signed order amplitude≥.40. **None** of the 24 native fits met it. No native fit achieved both the negative site-3 coefficient and the positive local site-6 peak. The target's coefficients are −.25 at site 3 and +.75 at site 6; each remaining site should be +.25. The measured coefficients here are best additive behavioral projections, not attention heads' learned weights. The exact [four-block aggregate](VERIFIED_AGGREGATE.json) retains all the per-site values and ranges.

Single-anchor training improved native order over compensated training in all four blocks at **each** depth: +.09112 at depth 2 (block values +.06829,+.04191,+.23762,+.01668) and +.04932 at depth 4 (+.01310,+.10571,+.07062,+.00786). Both mean effects missed the preregistered material .15 threshold. Compensated versus withheld was −.03479 at depth 2 and −.08120 at depth 4, with all four depth-4 differences negative. Single versus withheld was not consistently favorable: +.05634 at depth 2, −.03188 at depth 4. In these blocks, the deeper withheld model had the best mean native risk and order response. More depth or any added anchor is therefore not a sufficient remedy.

## A controlled operator experiment explains more than these native scores

On a given frozen checkpoint, changing S to C preserves the exact visible anchor, every tensor and all terminal keys; it changes the anchor's score multiplicity only. After **single-anchor training**, this controlled forward intervention reduced signed order amplitude in all four blocks at both depths, by .11880 (depth 2) and .11780 (depth 4) on average. After compensated training, the same difference was −.00361 and +.00626. The source-training × evaluation-operator interaction was +.12240 and +.11154, positive in all four matched blocks at both depths.

To separate assigned learning from forward expression, let F(A,B) denote signed order amplitude of the state trained under A and evaluated under B, at the same depth and seed-block context. The native difference telescopes exactly:

F(S,S) − F(C,C) = [F(S,S) − F(S,C)] + [F(S,C) − F(C,C)].

The first component changes only the forward operator. The second compares the assigned training regimes under compensated evaluation. The alternative fixes single evaluation for the assigned training comparison and evaluates the forward change at the compensated-trained source:

| Depth | Native S−C | Forward S−C after S train | Training S−C under C eval | Forward S−C after C train | Training S−C under S eval | Source×eval interaction |
|---|---:|---:|---:|---:|---:|---:|
| 2 | +.09112 | +.11880 | −.02767 | −.00361 | +.09473 | +.12240 |
| 4 | +.04932 | +.11780 | −.06848 | +.00626 | +.04306 | +.11154 |

At depth 4, the common-compensated-evaluator training difference was negative in all four blocks. The relatively modest native S−C benefit therefore combines a positive controlled forward interaction with a disadvantage when both learned networks are evaluated under the same compensated operator. The two references differ because learned states adapt to their training operator. This is a genuine controlled response decomposition; it is **not** a natural direct/indirect effect, a unique mediation identification, or a claim that component effects are independent. Off-training-distribution operator changes also affect risk substantially and do not estimate ordinary deployment performance.

The homogeneous first-layer attention check directly confirms the intended numerical manipulation. Single anchor native mass span across prefix sites (head/sign-averaged) was .36228/.30367 at depths 2/4; compensated span was ~1.33e−7/~1.23e−7; withheld exact zero. Normalized homogeneous data features entering layer 2 spread by .21309/.14935 in the single case versus ~1.2e−7 under compensation. The [exact rational Lean witness](AnchorMassRationalWitness.lean) certifies the positive-weight cross-product identity and strict inequality in the idealized mechanism. The native float guard separately verifies that the applied compensation actually collapses that homogeneous count-ratio signature. It does not erase every possible source of order/count information on diverse inputs.

**What we learned.** Single-anchor training makes the learned limited order response depend on the count-sensitive operator, compared with the matched anchor-channel control. That is not equivalent to learning the correct positions. The compensation response depends strongly on the learned source even when the visible anchor and parameter state remain fixed. A generic extra anchor is not supported as a sufficient improvement; the deeper withheld control can outperform both native anchors. A hidden internal rank mechanism has not been recovered.

## Forecast accounting and scope

The locked hypotheses predicted qualitative regions rather than invented probabilities. Within the 72 registered block/contrast coordinates per hypothesis (not independent trials), CardinalityCueUse matched 7, fell outside 17, and left 48 unsupported; GenericAnchorChannel 4/12/56; DepthRecencyOnly 15/13/44; Open 0/0/72. No one coarse prospective hypothesis fully explains the joint learned response. In particular the forward effect is consistent across the acquired matched blocks while the locked native materiality gate was not attained. Report the precise paired values rather than retroactively relabeling a failed threshold. No sealed held-out units or architecture-population generalization are claimed.

The actual owner measured **460.17 seconds end to end**, from typed admission preparation through the independently verified external compact terminal record. The two research branches overlapped. This exceeded the two-minute timing target; compact source commitments reduced duplicated plan bytes, but actual orchestration/verification/custody time still requires improvement. No inner timing is substituted for that system-level result.

The [common SCM crosswalk](COMMON_SCM.md) maps this result into the single Model12 mechanism grammar. The next proposed research action is to distinguish low-frequency interior order from the residual specific contrast at equal target energy, while using frozen learned-feature readout and selective first-versus-later anchor expression comparisons where exact source custody is available. These are future separately reviewed questions, not additional outcomes of this acquisition.
