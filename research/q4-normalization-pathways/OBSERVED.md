# The mean channel learns to cancel errors

The preceding [normalization study](../q4-normalization/OBSERVED.md) separated the removal of the channel mean from the normalization denominator. On the novel teacher, uncentered RMS training improved the fit of the two target modes but increased the residual power outside that target subspace. Total MSE barely changed. The new question was whether this difference was a direct consequence of expressing the mean channel at evaluation, or whether the trained network had changed the way it uses that channel.

The answer is considerably more interesting than a comparison of LayerNorm and RMSNorm: within this experiment, the directly exposed channel-mean contribution is almost entirely outside the target subspace, **but networks trained with that contribution learn to use it to cancel residual prediction error**. The same operator modification usually worsens error in networks that were trained without it. It is not simply a helpful or harmful channel in isolation.

## Controlled factorial at fixed weights

We reused all 24 actual retained clock-32 trained sources from the original normalization study: O and N teacher charts, centered-RMS (B) or uncentered-RMS (C) training, and six matched seed blocks. These are the same six independent training units, not 24 or 96 new independent units. Both B and C use the RMS denominator `sqrt(mean(x²)+ε)`; B subtracts the channel mean from the numerator, C does not. They preserve the same cyclic spatial symmetry, attention support LL2, model dimensions, training exposure and affine parameterization.

At evaluation, we independently changed the numerator rule at the four internal normalization sites and at the final readout-normalization site. Thus each frozen source produces four genuine responses: BB, BC, CB and CC, where the first letter selects the internal rule and the second the final rule. Both final readouts for one internal setting share the identical final antecedent and exactly the same computed inverse denominator; weights, affine coefficients and final readout weights remain frozen. Alternative internal rules, by contrast, may alter intermediate activations and the realized final denominator. No gradients or parameter updates were performed.

Each original block used one fresh 512-example Development panel shared by all its sources and operators; the six panels were mutually disjoint and excluded all 24,192 preceding and reserved Development orbits. All 24 physical sources completed and were independently verified, giving 96 operator responses, 24,576 full internal forward examples, 24,576 additional final-only normalization/readout operations and 49,152 actual predicted example readouts. Observed end-to-end wall time was **192.06 seconds**, above the two-minute target. See the [pre-outcome scientific protocol](PROTOCOL.md), reproduced publicly after verified completion, and the [anonymized complete readouts](paired-readouts.tsv). `node analyze.cjs` recomputes the tables below from those readouts.

## Source training reverses the effect of evaluation policy

All quantities below are blocked means over six retained matched units; the accompanying SD is the sample standard deviation over those same blocked contrasts. Plus/minus counts are the number of positive and negative block effects. Negative MSE differences indicate reduced error.

| Teacher | B-trained, CC−BB MSE | C-trained, CC−BB MSE | Source × operator: C−B difference in CC−BB |
|---|---:|---:|---:|
| Original O | +0.053893 (SD .066428; 6+/0−) | −0.035797 (SD .050160; 1+/5−) | −0.089690 (SD .086154; 0+/6−) |
| Novel N | +0.039713 (SD .036245; 5+/1−) | −0.031560 (SD .047327; 1+/5−) | −0.071273 (SD .062814; 0+/6−) |

A fixed common evaluation operator also reverses the apparent training-policy difference: on the novel teacher, under the common BB evaluation its C-trained sources have MSE higher by +.033986 (SD .057029; 4+/2−), but under the common CC evaluation their MSE is lower by −.037287 (SD .041817; 1+/5−). Comparing each trained source under its native rule, C-CC versus B-BB, yields only +.002426 (SD .014850; 3+/3−). For that native comparison, the in-template error difference is −.005595 (2+/4−) and the out-of-template residual difference +.008021 (5+/1−), broadly reproducing the earlier tradeoff on new evaluation content.

This explains why the similar native total errors do not establish that the normalizers are functionally interchangeable. The coordinated training and inference mechanisms matter. The factorial measures controlled frozen operator effects and the moderation of those effects by the originally assigned training rule; it does not identify a natural mediation effect or a universal ranking of normalization methods.

## Which pathway changes the error?

For any quantity $q$, define conditional effects of the final rule by $F_B=q(BC)-q(BB)$ and $F_C=q(CC)-q(CB)$; analogously $I_B=q(CB)-q(BB)$ and $I_C=q(CC)-q(BC)$ for the internal rule. The two symmetric controlled allocations are

$$
S_F=\tfrac12(F_B+F_C),\qquad S_I=\tfrac12(I_B+I_C),\qquad S_F+S_I=q(CC)-q(BB).
$$

These are Shapley allocations for this explicit two-operator factorial, not natural path-specific effects in a different causal graph. The source-dependent MSE allocations on the novel teacher are:

| Path | B-trained | C-trained | Source C−B moderation |
|---|---:|---:|---:|
| Final site, $S_F$ | +.021394 (SD .023285; 5+/1−) | −.029931 (SD .053262; 2+/4−) | −.051324 (SD .065404; 0+/6−) |
| Internal sites, $S_I$ | +.018319 (SD .025762; 5+/1−) | −.001630 (SD .016159; 4+/2−) | −.019949 (SD .040544; 2+/4−) |

The mean final-route moderation is larger on N and has the same sign in all six units. Internal computation is not negligible, however. The preregistered final-dominant rival restricted conditional internal component-error differences to ±.002; only 19 of its 96 block-by-coordinate predictions fell in that band. The internal-dominant rival similarly restricted final component-error differences, with 30 of 96 falling in the band. These counts describe correlated forecast coordinates, **not independent trials or probabilities**. Neither strict one-path explanation is adequate. The numerical source-dependent allocation is consistent with both routes, with a pronounced final-readout component of the learned adaptation.

## The physical cancellation mechanism

On the exact shared final antecedent $x$, let the tokenwise channel mean be $\mu$, $s=(\operatorname{mean}(x^2)+\epsilon)^{-1/2}$, the frozen affine scale $\gamma$ and linear output weight $w$. The uncentered-minus-centered output is, in exact arithmetic,

$$
d=f_C-f_B=\mu s\sum_j w_j\gamma_j.
$$

The native evaluator retained the same antecedent and inverse denominator and computed both actual predictions. The largest observed absolute discrepancy from this formula, using the actual finite-precision operands, was $1.1312\times10^{-6}$, within the declared numerical guard on every sample. The [Lean proof](FrozenNormalizationAlgebra.lean) independently establishes the exact rational-arithmetic identity for arbitrary finite channel lists, and the controlled factorial allocation closure. It does not assert exact f32 arithmetic or an empirical effect sign.

Now let $P$ be the finite-panel orthogonal projection onto the two teacher templates. The target lies in that span. Decompose the centered prediction and the *actual* final-channel increment as

$$
r_B=(1-P)f_B,\qquad r_d=(1-P)d,\qquad
\|(1-P)(f_B+d)\|^2-\|r_B\|^2=\|r_d\|^2+2\langle r_B,r_d\rangle.
$$

Here all norms and inner products are empirical means over the same panel positions; the two-template Gram spectrum was independently checked. The residual fraction $\|r_d\|^2/\|d\|^2$ over the **48 source × internal-path descriptions** is between **98.209% and 99.997%**, with unweighted descriptive mean **99.730%**. The direct mean term is overwhelmingly outside the target-template span. This does not mean that it is pure noise or cannot affect the target coefficients; its **relative alignment with the existing residual** determines whether it is useful.

We can recover the exact residual cross term from measured quantities, without another model evaluation, as the measured residual-risk difference minus the independently measured direct residual power. For the novel teacher:

| Final antecedent constructed with | B-trained cross term | C-trained cross term | Source C−B moderation |
|---|---:|---:|---:|
| Internal B | −.002394 (SD .014439; 2+/4−) | −.054032 (SD .083790; 1+/5−) | −.051638 (SD .080741; 0+/6−) |
| Internal C | +.005249 (SD .027832; 4+/2−) | −.046947 (SD .076956; 0+/6−) | −.052196 (SD .066590; 0+/6−) |

Under internal C, the direct residual energy in the C-trained sources is +.021540 on average; the cross term is −.046947, giving a residual-risk change of approximately −.025407. In the B-trained sources, the corresponding positive direct energy is +.017371 and cross term +.005249, giving +.022620. Both have real direct residual energy. One largely cancels the existing residual; the other, on average, adds to it. The negative C−B cross-term moderation appears in all six matched units for both internal operator settings on N. On O under internal C, the C-trained cross term is also negative in all six units. The magnitudes vary considerably across blocks.

This is evidence that the final-readout mean-channel mechanism has **coadapted with the learned network**, not that out-of-template features are intrinsically good or bad. The result is deliberately limited to the retained LL2 C8 models, teacher charts, training regime, and fresh evaluation population. No claim follows about an arbitrary language model or later training duration.

## Model evolution and next causal question

The shared graph must distinguish the historical assigned `NormPolicy` (training) from the independently controlled internal and final evaluation numerator policies. The frozen weights mediate the historical training-policy effect. The internal evaluation rule changes the final antecedent and its realized RMS denominator; the final rule independently gates the mean term at that exact antecedent. The physical readout term depends jointly on the antecedent mean, inverse RMS, and readout–affine inner product. The output's projection, the direct residual power and the residual cross term then determine the measured template loss and residual loss (which sum to MSE). The direct residual-power and cross-term nodes are not interchangeable, nor are they new independent observations.

The next mechanism question is how training produces this anticorrelation: does the learned internal feature state change the orientation of the mean channel relative to the existing residual, does the final affine/readout coupling learn to exploit a pre-existing orientation, or do they coadapt? Matched early and late states and precisely controlled changes to the readout coupling would distinguish formation from expression. The present study establishes the fixed-weight expression mechanism; it does not yet answer when or how that mechanism formed.
