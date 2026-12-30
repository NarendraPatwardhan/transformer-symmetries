# Does AdamW’s update direction change what the local transformer learns in one step?

We took the twelve trained two-layer local-attention transformers from Model 8 that Model 11 had evaluated. At training step 32 we made two copies of each. Both saw the same next 32 examples, had the same parameters and optimizer memory, used the same weight decay, and changed each parameter tensor by a matched adaptive step length. The only intervention was which direction that step took: ordinary AdamW or a direction based on its first moment without coordinate-wise second-moment scaling.

## What changed on a fresh panel?

The primary outcome was the learned coefficient on the reverse-neighbor signal independent of the forward-neighbor signal, using the novel teacher. Positive means the ordinary AdamW step expressed **more** of that signal than the matched alternative. It does not by itself mean lower prediction error. These are paired contrasts, not twelve independent trials.

| Independent training seed | Novel teacher: native off gain from start | Novel teacher: matched off gain from start | Novel teacher: native minus matched | Original teacher: native minus matched |
|---|---:|---:|---:|---:|
| 1 | -0.0003091 | -0.0006136 | +0.0003045 | +0.0000980 |
| 2 | +0.0020848 | +0.0025697 | -0.0004849 | -0.0005774 |
| 3 | +0.0007441 | +0.0008207 | -0.0000766 | -0.0003847 |
| 4 | +0.0000730 | +0.0000352 | +0.0000377 | +0.0001531 |
| 5 | -0.0001688 | -0.0002428 | +0.0000740 | +0.0002234 |
| 6 | +0.0004041 | +0.0004557 | -0.0000516 | +0.0001695 |

Mean primary difference: **-0.0000328** (sample SD 0.0002595; 3/6 positive, 3/6 negative; observed range -0.0004849 to +0.0003045).
Mean off-signal gain from the original checkpoint: native +0.0004714; matched +0.0005042.

## Other readouts

All entries below are mean native minus matched after one update; a negative MSE contrast favors native prediction accuracy. Target-perpendicular motion is the signed contrast a × Δoff − b × Δalong and is not another training replicate.

| Teacher | Along (forward) | Off (independent reverse) | Perpendicular to target | Prediction MSE |
|---|---:|---:|---:|---:|
| Original | -0.0010635 | -0.0000530 | +0.0008189 | -0.0018785 |
| Novel | -0.0000536 | -0.0000328 | +0.0000459 | -0.0001691 |

## Scope

Each seed had one fresh 512-example development panel. It was common across both teachers and both updates; all 13,440 historical orbits were excluded. The observational readouts and the twelve source states do not enlarge the six independent seed blocks. The comparison identifies the response to a direction change **at these trained states**. It is not a comparison of full AdamW and SGD training runs, an assertion about other architectures, or evidence that the effect persists. Per-tensor adaptive-length matching is checked at binary32 precision; final rounded parameter displacements need not have literally identical norms.

## What we learned, and what to test next

Both update rules increased the independent reverse-neighbor coefficient on the novel task **on average**: +0.0004714 for AdamW and +0.0005042 for the matched first-moment step. Ordinary AdamW did not steer that coefficient in a consistent direction relative to the alternative: its paired advantage was positive in three blocks and negative in three, with a mean much smaller than the between-block variation. The two updates were not numerically interchangeable on any of the six observed novel panels. Conversely, six one-step responses do not justify declaring the optimizers equivalent. Native AdamW had lower mean squared error on average under both teachers, but this was a secondary outcome and favored it in only four of six blocks under each teacher.

The informative question now is whether successive small direction changes **accumulate or cancel**. A follow-up could start from these same checkpoints, keep the ordered examples matched while the two training trajectories diverge, and measure how the signed reverse-neighbor response evolves over several predeclared steps. Such a run would test a different, cumulative intervention. It has not been run as part of this study.

Full-precision released contrasts are in [paired-results.tsv](paired-results.tsv); the training update is [here](../../trainer/src/optimizer_fork.rs). The study generated no new independent training seeds. Reading these results does not require the private framework; independently regenerating them from the original checkpoints does.
