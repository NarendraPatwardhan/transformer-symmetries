# The optimizer's memory can change what is learned even when the immediate prediction is unchanged

**Result in this instrument.** Starting from the same authentic native-selective clock-128 checkpoint, adopting the **projected-gradient AdamW moment buffers** instead of the native-selective buffers repeatedly over the next 32 ordered updates increased useful symmetry-breaking gain by 0.104–0.109 at both tested depths and under either assigned parameter-displacement rule. Every one of the six matched blocks exceeded the preregistered +0.02 gain threshold in each of these four contexts. Calibrated risk fell by 0.031–0.045 on average; in each context five blocks achieved the −0.01 material benefit and one had a small increase. The displacement rule and its interaction with the moment rule had much smaller mean effects. Crucially, changing the moment selector at the first adoption did not change the first adopted weights or its predictions: all 24 fixed-displacement first-step pair comparisons were exactly equal, as the mechanism requires. The later benefit is an actual effect of the repeatedly selected memory rule on learned state, not an instantaneous prediction effect or a generic preference for PCGrad.

## What was intervened on

This continues the [actual-step guard experiment](https://github.com/NarendraPatwardhan/transformer-symmetries/blob/9b50123c7c24e3db9347342f3a94ecd75b14aba5/research/q12-guard-v4/OBSERVED.md). In that study a guard on the actual adaptive displacement almost matched the gradient projection's adjacent-batch finite aligned-error improvement, but was materially worse at the full training endpoint. The two assigned policies also selected different AdamW moments. Simply comparing them could not separate these channels.

For each of six original matched blocks and each depth 2/4, the four branches start from exactly the previously captured **native-selective** parameter vector, first/second AdamW moments, step count and data/rotation cursor at update 128. No new initialization or independent training unit was generated. Each branch then executes the same 32 ordered updates through clock 160, 32 unique base training orbits per step. The architecture and task remain fixed at eight ring sites, width 32, four heads, dense circular-relation attention and absolute position values, FFN width 64, high target broken-power .75 and the original AdamW parameters.

From the actual common state and two-view gradient computation at each step, the native sham, selective and projected-gradient AdamW candidate states are computed; the step-guard candidate weights are made from the native sham and selective candidate displacements. The two declared selectors are crossed:

| Arm | Chosen actual candidate weights (D) | Chosen actual candidate moments (M) |
|---|---|---|
| pc-pc | Projected gradient | Projected gradient |
| pc-sel | Projected gradient | Native selective |
| guard-pc | Actual-step guard | Projected gradient |
| guard-sel | Actual-step guard | Native selective |

All four adopt one parameter state and one optimizer memory state per step. This makes the moment intervention experimentally independent of the current displacement-choice intervention. It does **not** make their subsequent effects independent: after the initial adoption both candidate families are recomputed from their own evolving parameter/memory states. The diagonal replicates the two specified continuation policies from the common SELECTIVE starting state, not either separate full 128-step training history.

The exact same-source, ordered-stream, first selected weight/prediction and moment parity and equal actual candidate work gates all passed. From the first common source, selected weight and adjacent-batch prediction are identical across M at fixed D; selected moment buffers are identical across D at fixed M. The independent evaluator checks the actual first candidate and adopted fingerprints and evaluates the same distinct adjacent training-only pair batch. There is no fabricated protected-panel readout at clock129.

At final160, each branch is evaluated on actual full C8 views with fresh calibration Development64 and independent Discovery128 orbits, shared across the eight arms per original block. The independent verifier reconstructs target, aligned orbit coordinates, actual work and risk. The selected retention t is a calibration decision frozen for the assessment.

## Main contrasts

Let f(D,M) denote a measured response in one block/depth. Conditional memory effects are f(pc,pc)−f(pc,sel) and f(guard,pc)−f(guard,sel). Conditional displacement effects are f(pc,pc)−f(guard,pc) and f(pc,sel)−f(guard,sel). Their difference of differences is the interaction and f(pc,pc)−f(guard,sel) is the diagonal. Each row below is based on the **six paired original independent blocks**, not 48 independent endpoints; the depths and contrasts share those blocks. Intervals are descriptive two-sided paired 95% t intervals, df=5, conditional on approximately Gaussian independent block contrasts. No multiplicity-adjusted inference or calibrated equivalence claim is implied.

| Depth | Effect, holding other selector fixed where applicable | Δ aligned gain α, mean (SD) | Positive | Δ calibrated risk, mean (SD) | Improved |
|---:|:---|---:|---:|---:|---:|
| 2 | Memory, PC displacement | +.105722 (.029781) | 6/6 | −.031283 (.020038) | 5/6 |
| 2 | Memory, guard displacement | +.108801 (.031916) | 6/6 | −.031909 (.022306) | 5/6 |
| 2 | Displacement, PC memory | −.006382 (.006126) | 1/6 | +.001730 (.006068) | 2/6 |
| 2 | Displacement, selective memory | −.003302 (.002970) | 1/6 | +.001103 (.003476) | 3/6 |
| 2 | Interaction | −.003079 (.005584) | 2/6 | +.000627 (.004129) | 3/6 |
| 2 | Diagonal PC-PC minus guard-selective | +.102419 (.031491) | 6/6 | −.030179 (.018792) | 6/6 |
| 4 | Memory, PC displacement | +.104347 (.023780) | 6/6 | −.042607 (.026272) | 5/6 |
| 4 | Memory, guard displacement | +.106378 (.022539) | 6/6 | −.044858 (.028454) | 5/6 |
| 4 | Displacement, PC memory | −.005371 (.010882) | 1/6 | +.004495 (.005870) | 2/6 |
| 4 | Displacement, selective memory | −.003339 (.003858) | 1/6 | +.002244 (.002333) | 1/6 |
| 4 | Interaction | −.002031 (.008720) | 2/6 | +.002250 (.003878) | 2/6 |
| 4 | Diagonal PC-PC minus guard-selective | +.101008 (.026139) | 6/6 | −.040363 (.024474) | 5/6 |

For memory at fixed PC and guard displacement respectively, the gain intervals are [.074469,.136975] and [.075307,.142295] at depth2, [.079391,.129302] and [.082726,.130031] at depth4. Risk intervals are [−.052311,−.010254], [−.055317,−.008501], [−.070178,−.015036], and [−.074718,−.014997] in the same order. All 24 nested memory gain contrasts exceed +.02; five of six risk contrasts exceed the desired improvement .01 in each context. The same 24 count is **not** 24 independent replications.

Mean first-step adjacent aligned-error memory and interaction contrasts and the corresponding nuisance contrasts are all exactly zero; actual first-state prediction equality was independently checked at the byte level. The first-step D effect (PC−guard) on aligned error is −.000163 at depth2 and +.000154 at depth4, independent of the selected memory for the first adoption. These are local adjacent-batch losses at authentic first copied state, not an immediate generalization test.

The registered memory-rule prediction is supported in both source-depth contexts and both displacement choices. The displacement-rule explanation proposing larger benefit at fixed M with small memory effects is inconsistent with these data. Neither material mean interaction threshold is met, and the no-material-separation rival fails because memory gain and risk meet the mean thresholds. This does not establish exact additive separability: the individual D/interaction values and their uncertainty are retained in the tables. The policy that happened to have the lowest mean risk (guard-PC) is not established as universally superior to PC-PC, nor is either compared anew to a sham continuation.

## How risk changed

For the common full-orbit group projection R and Q=I−R, use P=||Qy||², A=||Qf||², B=⟨Qf,Qy⟩, α=B/P, U=A−B²/P, C=||Rf−Ry||². The exact risk identity at retention t is

    R(t) = C + P(1−tα)² + t²U.

In all 48 arms t=1 was selected on calibration, raw beat hard projection in independent assessment, and the predicted sign agreed in all 48. The observed mean target power .745974 does not equal the nominal .75 by definition. Every risk identity in this release is reconstructed to absolute discrepancy below 1.6×10⁻¹⁴. Here is the full mean risk decomposition of the four conditional memory effects:

| Depth | Fixed D | Δ C | Δ aligned squared error | Δ retained nuisance | Δ total risk |
|---:|:---|---:|---:|---:|---:|
| 2 | PC | +.008189 | −.064359 | +.024888 | −.031283 |
| 2 | Guard | +.008515 | −.065886 | +.025462 | −.031909 |
| 4 | PC | +.012374 | −.092904 | +.037922 | −.042607 |
| 4 | Guard | +.010566 | −.093352 | +.037929 | −.044858 |

Projected-gradient memory improved useful target recovery despite increasing both the invariant component error and orthogonal breaking nuisance. It did not improve every component independently. Its alignment improvement is what outweighed the other losses in observed mean risk, by algebraic identity. This is a risk accounting decomposition, not identification of a neural mechanism mediating gain.

## Scientific and operational scope

The shared SCM needs the actual state vector S=(θ,m,v, step, input/rotation cursor) and the repeated candidate/update selection, not just the instantaneous gradient or weights. An assignment of M initially changes memory while preserving weights conditional on D; that memory can causally affect later actual candidate transitions, with final predictions depending on the resulting weights. The first-step independence is exactly the finite selection identity checked in [ChannelSeparation.lean](ChannelSeparation.lean), witnessed by actual numerical captures. The 32-step factorial identifies conditional total continuation effects from the recorded native-selective source, not a pure indirect effect of the original 128-step policy or evidence that old Adam memory alone was a mediator in the earlier assignment. The new data concern high target symmetry-breaking power and two modest widths/depths; transporting this rule to other tasks or larger pretrained networks remains open.

The original 48 native training/evaluation slots ran to completion (exit 0) before a postcapture interruption of group packaging. All original individual captures and summary identities were independently recovered and rechecked without new acquisition or grant. The reconstructed, anonymously aggregated original evidence is exact (SHA-256 b88d865d8931c6b67452d7c9abd14807f2b3d4986ad5f0422c271436bd0eaa33), matching the independently reviewed overnight reconstruction. The scientific data and recovered evidence seal are independently verified (the latter SHA-256 2ee4f1a441d6353b30d1f02103cc62bfc6fa6d47b85dd538909c6652c72ba106); the canonical terminal append remained pending after the environment interruption. No synthetic replacement output, new seed, repeated training or additional unit is asserted. The interrupted run does not have a clean, recovered complete end-to-end monotonic timing; no two-minute success is claimed. Preserved original worker and group timing evidence is separate from the lost full campaign span; later verification-only recovery is not new native compute.

Actual main work summed across the 48 continuations was 20,610,809,856 leading forward MACs and 123,664,859,136 leading backward MACs, 4,608 candidate optimizer updates and 1,536 adopted updates. The independent first-candidate recomputation occurred once per branch, 48 total, in addition to the registered branch training and final assessments; these main-work counts exclude evaluation and recompute MACs. Both projection candidate fallback totals were zero. There is no cost claim beyond matched work within the factorial.

## Reproduction and uncertainty

The immutable [protocol](PROTOCOL.md), source-safe structural graphs and query-scope declarations, and exact [anonymous aggregate](evidence-summary.json) are retained here. The underlying private protected seeds, raw predictions, parent checkpoints, input keys, access references and private framework implementation are not published. [analyze.mjs](analyze.mjs) verifies aggregate identity, six-block census, all 432 registered per-block contrast values reconstructed from actual arm outputs, all 72 aggregate summaries, exact first-step effects, risk/projection identities and actual work counts, and derives the publicly readable [paired contrasts](paired-contrasts.tsv), [summary and descriptive intervals](contrast-summary.tsv), and [risk term breakdown](risk-decomposition.tsv). Run `node analyze.mjs --verify` to verify these precise public artifacts, not to rerun physical training.

The common revision's sign table uses the stipulated Beta(1,1) independent-block sign model **within each comparable context**, not an edge-existence probability. The resulting material aligned-gain sign event in each D/depth context is 6/6, Beta(7,1), posterior mean .875, 95% equal-tailed interval [.590,.996]. Material risk improvement is 5/6, Beta(6,2), mean .750, [.421,.963]. These adjacent contexts share the six source units and are not multiplied into an aggregate posterior. The structural immediate separation is exact conditional on same candidate/selected weights; the statistical endpoint signs are distinct.
