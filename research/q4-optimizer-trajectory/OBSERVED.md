# Does changing the update direction have a durable effect once the optimizer trajectories diverge?

This follows the one-step [Q4 inquiry](../q4-optimizer-from-model11/OBSERVED.md), which found small, heterogeneous differences when removing coordinate-wise AdamW scaling while matching update length. Here we start again from the same twelve historical two-layer LL2 source checkpoints at clock 32, representing six original matched O/N independent seeds. We let both trajectories train through the identical next eight 32-example minibatches.

After their common first gradient, ordinary AdamW and the norm-matched first-moment trajectory have different parameters and may accumulate different gradients and moments. At each subsequent update the matched trajectory preserves the norm of the counterfactual AdamW update computed from **its own** current state, not the other arm’s norm. This is a trajectory-level intervention on the update rule with feedback, not a pure direct effect that holds every downstream state fixed.

## Signed response through time

The primary outcome is the independent reverse-neighbor coefficient on the novel teacher at clock 40, native AdamW minus the alternative. The novel teacher’s target also has a forward-neighbor component, so a change in this coefficient alone is not a prediction-error advantage. Clock 33 is observed on the SAME genuinely fresh panel as clock 40, not copied from the preceding study.

| Independent seed | Novel Δoff at clock 33 | Novel Δoff at clock 40 | Novel change in Δoff | Original Δoff at clock 33 | Original Δoff at clock 40 |
|---|---:|---:|---:|---:|---:|
| 1 | -0.0003658 | +0.0009046 | +0.0012704 | -0.0001693 | -0.0021913 |
| 2 | +0.0005146 | +0.0006505 | +0.0001359 | +0.0006634 | +0.0010502 |
| 3 | -0.0000772 | -0.0012801 | -0.0012029 | -0.0002067 | +0.0008912 |
| 4 | -0.0000743 | +0.0000162 | +0.0000905 | +0.0003332 | -0.0017580 |
| 5 | -0.0002232 | -0.0001430 | +0.0000802 | -0.0004379 | +0.0034288 |
| 6 | +0.0000912 | -0.0013268 | -0.0014180 | -0.0001201 | -0.0006844 |

Primary mean difference at clock 40: **-0.0001964** (sample SD 0.0009412; 3/6 positive, 3/6 negative; observed range -0.0013268 to +0.0009046).
Mean off-signal gain from the original checkpoint at clock 40: native +0.0056718; matched +0.0058682.

## Comparing the early and final contrasts

| Teacher | Mean Δoff at clock 33 | Mean Δoff at clock 40 | Mean change in Δoff | Mean absolute difference at clock 33 | Mean absolute difference at clock 40 | Sign reversals |
|---|---:|---:|---:|---:|---:|---:|
| Original | +0.0000105 | +0.0001227 | +0.0001123 | +0.0003218 | +0.0016673 | 3/6 |
| Novel | -0.0000225 | -0.0001964 | -0.0001740 | +0.0002244 | +0.0007202 | 3/6 |

## Other end-of-trajectory readouts

All entries below are mean native minus matched at clock 40; a negative MSE contrast favors native prediction accuracy. Target-perpendicular motion is the signed contrast a × Δoff − b × Δalong and is not another training replicate.

| Teacher | Along (forward) | Off (independent reverse) | Perpendicular to target | Prediction MSE |
|---|---:|---:|---:|---:|
| Original | -0.0007056 | +0.0001227 | +0.0006381 | -0.0042170 |
| Novel | -0.0002926 | -0.0001964 | +0.0002474 | -0.0052012 |

## Scope and actual work

The six new 512-example Development panels are independent of all 17,280 historical same-domain permutation orbits, including preceding Q4 panels and sibling studies. For each of twelve source states one first gradient is shared, then fourteen branch-specific gradients are actually calculated. Sixteen optimizer updates are retained, and seven additional temporary AdamW shadow updates verify exact arithmetic. Five 512-example forward readouts per source produce 2,560 scored sequences. Native arithmetic, each of eight × twenty-two per-tensor update norms, chronological batch content and LL attention masks are checked. None of these repeated observations enlarges the six independent seed blocks.

The contrast concerns this one local architecture, two teacher charts, the original training states, and a bounded eight-step intervention. We are not comparing full optimizer training policies from scratch. A trajectory divergence can amplify an earlier contrast, reverse it, or move against a mean across seeds. Consistent signed gain is stronger evidence of selection than increased absolute divergence alone. A finite null or mixed sign is not equivalence.

## What we learned

The trajectories diverge in the magnitude of their learned directional response, but not consistently in which way they steer the reverse-neighbor coefficient. The mean absolute novel-teacher difference grew 3.21-fold from clock 33 to clock 40, and increased in four of six blocks, with three sign reversals. In the original teacher, it grew 5.18-fold and increased in all six blocks, also with three sign reversals. The end-of-horizon novel primary contrast remains small compared with the between-seed variation and is positive in only three of six seeds. Both optimizers learned the reverse-neighbor signal on average.

The stronger secondary finding is about total prediction error. On the novel task, the mean native-minus-matched MSE contrast changed from -0.0001246 at clock 33 (four of six negative) to -0.0052012 at clock 40 (all six negative). The within-seed change in that loss contrast was negative for all six blocks. On the original task the endpoint mean MSE contrast was -0.0042170 (four of six negative). These observations support an accumulating native-update loss advantage in the selected trained states and this task environment, **without establishing a consistent selective advantage for learning the reverse-neighbor coefficient itself**. They also do not identify which representation changed or establish superiority of AdamW throughout training.

The full-precision released paired contrasts are in [paired-results.tsv](paired-results.tsv). All twelve physical captures, including the first and eighth update, passed native and independent receipt checks. Actual end-to-end acquisition and durable independent verification took 345.17 seconds including framework/owner setup and remote checks; the two-minute target was not met. The authentic nested research record remains recoverable privately.
