# What coadapted: the residual geometry, or the readout gain?

This is a **posthoc algebraic diagnostic** of the already acquired [frozen normalization study](OBSERVED.md), following the actual verified result. It introduces no new model evaluations, training, data panels or independent units. All 24 original captured source packets were independently reverified, and the same actual predictions were projected onto the same finite-panel template basis. The six old matched training blocks remain the independent units. The purpose is to refine the next prospective causal question, not to retrofit a prediction to this experiment.

## Is it a larger scalar gain?

For a fixed final antecedent, the exact expression is $d=ku$, where $u=\mu s$ is the normalized channel-mean feature and $k=\sum_j w_j\gamma_j$ is a scalar from the frozen affine/readout weights. Algebraically, positive rescaling of $u$ by $a$ and $k$ by $1/a$ does not change $d$. Thus the raw feature and gain magnitudes are coordinate-dependent; the prescribed channel mean is a physical direction in this named parameterization, but a raw scalar magnitude is not itself an identified causal effect. A useful scale-normalized diagnostic is the cosine between the centered branch's residual and the direct mean term's residual, both outside the teacher-template subspace.

| Novel teacher, internal evaluation rule | B-trained actual mean cosine | C-trained actual mean cosine | Paired source C−B change |
|---|---:|---:|---:|
| B | −.01454 | −.44022 | −.42569 (SD .24301; 0+/6−) |
| C | +.10681 | −.39945 | −.50626 (SD .29059; 0+/6−) |

The readout coupling $k$ has the **same sign within each B/C training-source pair in all six blocks of both teacher charts**. Its absolute magnitude is actually smaller in every C-trained source: the paired difference $|k_C|-|k_B|$ is −.07480 on N (SD .05396; 0+/6−) and −.07349 on O (SD .04760; 0+/6−). The stronger anticorrelation therefore cannot be explained simply by increasing or flipping this scalar.

## A matched-panel residual splice

We can ask a mathematical counterfactual about predictions that already exist on the same panel, without pretending that they came from a newly executed physical network. Denote by $r_s$ the centered final prediction's orthogonal residual from training source $s$, and by $d_s^\perp$ its measured mean-term residual. For B- and C-trained sources matched on the original seed and evaluation panel, compute hypothetical cross terms $2\langle r_s,d_t^\perp\rangle$. Same-source cells are exactly the observed residual cross terms. Cross-source cells substitute an actually observed vector from the other source only in this algebra, not in the neural network. All means in the following table use the same six old novel-teacher blocks.

| Centered residual source | Mean-channel source | Internal eval B cross term | Internal eval C cross term |
|---|---|---:|---:|
| B | B (observed) | −.002394 | +.005249 |
| B | C (hypothetical) | −.001964 | +.007877 |
| C | B (hypothetical) | −.028201 | −.026758 |
| C | C (observed) | −.054032 | −.046947 |

Even when the B-trained channel is used, replacing the B-trained residual with the C-trained residual makes the cross term more negative in all six blocks under both internal evaluation rules (paired differences −.025807, SD .024739, and −.032007, SD .025337). C's own mean channel then adds a further cancellation effect relative to that hypothesis, particularly for internal B (paired cross-term difference −.025831, SD .059552; 0+/6−). Under internal C that extra difference is −.020189 (SD .048692; 2+/4−).

A further **hypothetical factorized splice**, retaining C's base residual and C's normalized mean feature while replacing only its observed scalar coupling by B's, indicates that the B coupling would make the cross term slightly *more negative* in most blocks. The difference own C minus substituted B coupling is +.003371 for internal B (SD .005329; 5+/1−), +.003225 for internal C (SD .004892; 6+/0−). At fixed C base residual and C scalar, substituting the B feature instead loses part of the cancellation: C minus B feature effects are −.027368 (SD .060973; 0+/6−) and −.021938 (SD .050190; 1+/5−). These factor splices use the named-coordinate exact-real formula and actual retained near-equality with the f32 direct response; they are not physical parameter interventions or claims of gauge-independent effect sizes.

The strong source moderation thus concerns the orientation of the direct mean contribution relative to the already learned centered prediction. Both the learned residual geometry and the mean-feature geometry appear important; simply increasing the readout coupling is not the observed mechanism. This narrows the next experiment to how that geometry is learned.

## A diagnostic optimal scalar, not a learned policy

For the already observed centered residual $r$ and direct residual $d^\perp$, the in-panel scalar minimizing squared residual power along $r+t d^\perp$ is

$$
t_*=-\frac{\langle r,d^\perp\rangle}{\langle d^\perp,d^\perp\rangle}.
$$

Its mean among the C-trained novel-teacher sources is .92769 (SD .67893) under internal B and .93013 (SD .65618) under internal C, close to the native unit coefficient on average despite appreciable block variability. Among the B-trained sources these means are −.08063 (SD .77219) and −.43761 (SD .98712). The means after clipping each block's scalar into [0,1] are respectively .72668/.70432 and .23404/.20320. This is an in-panel descriptive optimum for **residual power alone**, not total loss, an intervention performed on a model, or a proposed optimized inference policy tested on held-out examples.

The causal question now is whether exposing the mean term to the final readout during training is sufficient to create cancellation, whether it also requires internal uncentered feature formation, or whether the two training mechanisms interact. That calls for a training-time factorial of the internal and final rules with an identical RMS denominator, affine parameters and matched initial state, and a common frozen evaluation operator to measure the resulting geometry. This question was motivated by the current posthoc findings; it was not preregistered for the preceding frozen experiment.

The [anonymized complete algebraic diagnostics](posthoc-diagnostics.tsv) contain the six blocked values for each teacher/internal choice. These are functions of the already verified retained predictions, not additional observations.
