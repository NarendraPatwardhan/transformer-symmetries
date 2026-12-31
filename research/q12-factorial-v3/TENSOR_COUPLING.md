# Post hoc diagnostic: the antagonism is distributed, not only in positional embeddings

In the completed factorial study, the separately differentiated target-aligned and nuisance parameter gradients had negative inner products at clock 128 in every one of the 48 trained model histories, nested in six independently matched seed blocks. The actual same-state AdamW one-step contrast likewise increased aligned error while lowering nuisance at all 48 terminal histories on a distinct adjacent training-partition batch. This note asks a separate descriptive question about the **already acquired** tensor-wise gradient evidence: where did the negative inner-product contributions concentrate?

The original evaluator recorded exact named tensor gradient inner products and squared norms. The owner independently checked each acquired evaluator file against its existing digest, recomputed its per-clock totals and grouped tensors by their original names. No network was trained or evaluated again; no panel contents or individual raw gradients are published. Define a history's total negative mass as the sum over tensors of the magnitude of negative inner-product contributions, and a family share as that family's contribution to this sum. The table averages these shares across the selected nested histories. Positive terms, if any, are not counted as negative mass. This is a scale-weighted diagnostic, not a per-parameter or causal importance measure.

| Tensor family | All p/L/λ histories at clock128 | High power p=.75, depth 2 | High power p=.75, depth 4 |
|---|---:|---:|---:|
| Attention Q/K/V/O projections | 32.61% | 33.75% | 35.47% |
| Absolute position parameters | 23.68% | 15.86% | 10.67% |
| Feedforward weights | 18.12% | 19.32% | 24.28% |
| Content embedding | 9.76% | 11.65% | 11.12% |
| Block normalisation | 8.09% | 7.03% | 6.87% |
| Readout | 7.24% | 11.63% | 10.88% |
| Final normalisation | 0.49% | 0.75% | 0.70% |
| Relative attention bias | 0.01% | 0.01% | 0.01% |

Across all 48 histories, the aggregate signed family dot was negative for attention projections in 48/48, for feedforward weights in 48/48, and for absolute positions in 47/48. In the high-power subset that motivates the next experiment, attention plus feedforward accounts for about 53% of negative mass at depth2 and about 60% at depth4. Position parameters account for less than 16% in either high-power context. A hypothesis that the measured antagonism resides only in positional embeddings is inconsistent with this descriptive result; changing only those embeddings would leave most of the measured negative gradient mass untouched. This does **not** show that any tensor family is a necessary mediator of endpoint learning, or that removing its gradient contribution would improve the final model. Those are intervention questions.

A sensible next constructive comparison is therefore a whole-parameter optimizer-space guard versus ordinary selective training and a pre-optimizer conflict projection. Its intended guarantee concerns the local first-order aligned direction, which is not the same as a causal guarantee of final risk. Test that directly against actual finite Adam steps from the same state and moments, and measure new independently assigned training responses. The next such experiment is not yet a result of this note.

The accompanying `tensor-coupling-summary.json` reports the owner-verified aggregate by context and clock, not the private per-tensor records for individual protected captures. The 48 nested histories, and 96 repeated clock diagnostics, do not increase the six independent seed blocks. This grouping was specified **after** the original factorial acquisition and is explicitly exploratory.
