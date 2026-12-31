# The optimizer step was guarded; the learned network was not

**Question.** Does removing conflict from the actual AdamW parameter displacement preserve useful symmetry breaking better than removing it from the gradient before AdamW? The previous factorial established that selective suppression of label-orthogonal cyclic variation reduced nuisance while consistently sacrificing the target-aligned part of the prediction. It also measured the actual one-step interference from identical parameter and optimizer-moment states. This study tested whether a constructive intervention on that mechanism could resolve the tradeoff.

**Answer in this instrument.** The stronger local geometric constraint did not produce the better trained model. A pre-optimizer conflict projection recovered useful target alignment much more effectively than the actual-step guard, even though their same-state finite aligned-loss improvements over the native regularized update were almost identical. At depth two the gradient projection also improved risk over ordinary supervision in every matched block. At depth four it did not. The result distinguishes first-order protection, finite-step transfer to another batch, and the total effect of a repeatedly assigned training policy. It rules out a particular proposed explanation, not the general usefulness of optimizer-aware methods.

## Design, identity, and causal scope

All 48 assigned fits and associated four-way checkpoint interventions completed and passed independent reconstruction, mathematical and provenance checks without retries. The experiment contained **six independent matched seed blocks**, each crossing 2/4 layers with four update policies at a fixed target symmetry-breaking power of 0.75. Every policy used the same ordered 4,096 base training orbits and two genuine shifted views per orbit; both depths had the same common named initial parameters, data and rotation sequence. The actual number of active trainable scalar parameters was 17,120 (depth 2) or 33,824 (depth 4). The trained family was a width-32, four-head, dense eight-site Transformer with a circular relative relation, absolute positional values, and FFN width 64. Thus it could express useful symmetry breaking rather than enforcing a hard cyclic constraint. No inference treats the 48 endpoints or 96 repeated-clock diagnostics as independent units.

The four assigned policies were ordinary supervised AdamW (**sham**), a target-orthogonal penalty at weight 0.5 (**selective**), a one-sided projection of the additional gradient against the aligned-error gradient before AdamW (**gradient projection**, called PC in the tables), and projection of the actual difference between sham and selective AdamW parameter displacements onto its nonpositive aligned-error halfspace (**step guard**). The latter retained the selective candidate's *actual updated moments*, not the sham or projected-gradient moments. The two constructed policies therefore differ in their weights and optimizer-state transitions; they are not interchangeable implementations of the same optimizer. The exact policy, forecasts, resource scope and guard thresholds were registered before the data were acquired. This public Git copy was prepared from those immutable source/protocol records and released after the acquisition, not backdated. The full public reproduction and scoped proof accompany the report; protected rows, seeds, and private execution machinery are not public.

## Endpoint: where the risk comes from

For the cyclic group $C_8$, align each rotation's outputs back to the original sites. Let $R$ be the Reynolds projection, $Q=I-R$, $P=\|Qy\|^2$, $B=\langle Qf,Qy\rangle$, $\alpha=B/P$, $U=\|Qf\|^2-B^2/P$, and $C=\|Rf-Ry\|^2$. The prediction $Rf+tQf$ has exact full-orbit squared risk

$$R(t)=C+P(1-t\alpha)^2+t^2 U.$$

Unlike undirected equivariance error, $\alpha$ measures gain along the *actual* symmetry-breaking target component, and $U$ measures orthogonal breaking that cannot improve that component directly. Hard projection is $t=0$, raw prediction is $t=1$. The optimum coefficient in $[0,1]$ was selected exclusively using 64 new calibration orbits; it was then frozen before scoring the untouched 128-orbit assessment. These panels shared identical target power across all eight arms within each block. Mean empirical $P$ was 0.737566, not defined to equal the population target parameter 0.75 in a finite realization. The formula agreed with directly measured risk for all 48 arms, with maximum numerical discrepancy below $1.8\times10^{-14}$.

The following means are over six matched blocks. Increasing alignment and lowering nuisance are beneficial only insofar as the complete risk balance improves.

| Depth | Policy | Aligned gain $\alpha$ | Orthogonal $U$ | Invariant error $C$ | Calibrated risk |
|---:|:---|---:|---:|---:|---:|
| 2 | Sham | .556514 | .153535 | .080597 | .389787 |
| 2 | Selective | .325592 | .060604 | .076100 | .482017 |
| 2 | Gradient projection | .567624 | .113864 | .075469 | .339921 |
| 2 | Step guard | .355259 | .066060 | .075442 | .458404 |
| 4 | Sham | .374609 | .109780 | .084847 | .516294 |
| 4 | Selective | .209337 | .040877 | .083391 | .603448 |
| 4 | Gradient projection | .321794 | .067756 | .087009 | .531726 |
| 4 | Step guard | .230217 | .045595 | .079757 | .584152 |

| Depth | Paired contrast (first minus second) | Mean $\Delta\alpha$ | Mean $\Delta U$ | Mean $\Delta$ risk | Risk SD across six blocks | Risk improved in |
|---:|:---|---:|---:|---:|---:|---:|
| 2 | Selective − sham | −.230922 | −.092931 | +.092229 | .026254 | 0/6 |
| 2 | Gradient projection − selective | +.242032 | +.053260 | −.142096 | .027857 | 6/6 |
| 2 | Step guard − selective | +.029667 | +.005456 | −.023613 | .003723 | 6/6 |
| 2 | Gradient projection − sham | +.011110 | −.039671 | −.049866 | .019210 | 6/6 |
| 2 | Step guard − sham | −.201256 | −.087475 | +.068617 | .028967 | 0/6 |
| 2 | Step guard − gradient projection | −.212365 | −.047804 | +.118483 | .028761 | 0/6 |
| 4 | Selective − sham | −.165272 | −.068904 | +.087153 | .046873 | 0/6 |
| 4 | Gradient projection − selective | +.112457 | +.026880 | −.071721 | .053384 | 6/6 |
| 4 | Step guard − selective | +.020881 | +.004719 | −.019296 | .016137 | 6/6 |
| 4 | Gradient projection − sham | −.052815 | −.042024 | +.015432 | .044183 | 1/6 |
| 4 | Step guard − sham | −.144391 | −.064185 | +.067858 | .044180 | 0/6 |
| 4 | Step guard − gradient projection | −.091576 | −.022161 | +.052425 | .041420 | 0/6 |

All 12 pairs showed a higher aligned gain under gradient projection than step guard; all 12 showed lower risk. Conversely, step guard removed more nuisance in all 12. The algebra explains how these *measured* endpoint changes coexist: the guard's additional nuisance benefit was not enough to compensate for its alignment deficit. This is a risk identity and decomposition, not identification of which internal network mechanism caused the changes.

| Depth | Paired comparison | $\Delta C$ | $\Delta[P(1-t\alpha)^2]$ | $\Delta(t^2 U)$ | Total |
|---:|:---|---:|---:|---:|---:|
| 2 | Step guard − gradient projection | −.000027 | +.166314 | −.047804 | +.118483 |
| 4 | Step guard − gradient projection | −.007252 | +.081838 | −.022161 | +.052425 |
| 2 | Gradient projection − sham | −.005128 | −.005068 | −.039671 | −.049866 |
| 4 | Gradient projection − sham | +.002163 | +.054520 | −.041251 | +.015432 |

The depth contrast is itself at fixed training exposure, not at equal parameter or compute budget. The registered depth interaction for guard-minus-selective alignment was −.008786 (SD .016760); for risk +.004317 (SD .016143). Neither establishes a monotonic depth effect. The gradient policy's aggregate shallow improvement over sham should not be extrapolated to arbitrary depths, optimizers or target powers.

For post-training retention, the calibration prediction that raw prediction beats hard projection was correct for all 48 assessments, with mean absolute prediction error in that risk difference .015965. Raw beat hard projection in all 48 assessments, and the selected retention coefficient was exactly 1 in 47 arms. Thus additional global attenuation was rarely chosen for these models and this high-broken-power teacher.

## Three different causal statements, not one

The within-state diagnostic held the actual learned parameters, actual Adam moments, step count and training input sequence fixed. It computed the three authentic optimizer candidates and one guarded candidate in a common gradient chart, then evaluated all four on the same *adjacent distinct* training batch. No diagnostic candidate was adopted into its parent training history. The guard satisfies the first-order constraint on **the gradient of the first batch** relative to the sham candidate, $g_A^\top(\theta_{\rm guard}'-\theta_{\rm sham}')\leq 0$. It is a pointwise inequality at the shared current state, not an absolute loss-decrease theorem. A second-order Taylor remainder and a new batch with a different gradient are both outside that inequality.

The actual rounded projection checks passed throughout; zero fallback occurred. At clock 128 all 48 measured gradient cosine values were negative (depth-2 mean −.744655, depth-4 mean −.698617). All 48 step-guard candidate displacement dots obeyed the nonpositive bound. The gradient-projected candidates could still yield a positive actual Adam displacement dot on the same aligned normal: 8/24 depth-2 histories and 14/24 depth-4 histories at that clock. This is directly observed optimizer geometry in this instrument, not a new claim that adaptive optimizers can distort a gradient direction.

Yet both projected policies lowered the adjacent-batch finite aligned error relative to native selective in all 48 histories at clock 128. Their nuisance was also lower than sham in all 48. The independently matched six-block means below average over the four training-history contexts in each depth before computing block SD; the histories themselves are repeated measurements.

| Depth | Late local contrast in adjacent-batch aligned error | Mean | SD across six blocks | Improved blocks |
|---:|:---|---:|---:|---:|
| 2 | Step guard − selective | −.005636 | .003235 | 6/6 |
| 2 | Gradient projection − selective | −.005605 | .003350 | 6/6 |
| 2 | Step guard − gradient projection | −.000031 | .000176 | 4/6 |
| 4 | Step guard − selective | −.004030 | .003987 | 6/6 |
| 4 | Gradient projection − selective | −.003833 | .003533 | 6/6 |
| 4 | Step guard − gradient projection | −.000197 | .000512 | 4/6 |

In particular, local guard-vs-sham alignment **did not necessarily improve**. Despite the exact measured guard sign, adjacent-batch aligned error was greater than sham in 22/24 depth-2 and 23/24 depth-4 histories (45/48 descriptively). For the gradient projection the corresponding counts were 23/24 and 24/24. That is not a guard failure: the guaranteed inequality concerns the finite-precision parameter displacement and the first-batch gradient, whereas these differences concern the actual loss of two candidate networks on a distinct batch. At clock 32 the gradients were less aligned antagonistically for the depth-four histories (12/24 negative cosine) than depth two (24/24 negative). The two clocks are not independent replications.

The large reversal in **endpoint** quality with near-identical late local finite-step correction is the key scientific result. Changing the actual update policy over 128 steps changes both future parameters and optimizer memory. We have identified the total effects of the assigned policies and their controlled same-state local interventions; the aggregate differences do not identify path-specific mediation, the specific effect of optimizer moments alone, or a mechanism that transfers unchanged to every future batch. In the shared causal grammar, the local diagnostics attach to the same restored `TrainingTransition` state and its `ForwardBackwardOperator`/`UpdateDirectionRule` successors; the downstream learned parameter state is a separate repeated policy outcome. Keep that distinction rather than drawing a single causal arrow from a cosine to final risk.

## What the registered alternatives actually predicted

- **Actual-step geometry matters in the proposed constructive sense:** failed. The guard improved aligned gain by only .029667 and .020881 over selective rather than the predeclared +.05 at both depths, and risk remained worse than sham in all blocks. The required incremental improvement over PC instead reversed. The nuisance preservation and invariant-error gates passed, and local protection relative to selective passed; they were insufficient for the endpoint claim.
- **Pre-optimizer projection suffices in the hypothesized sense:** partly supported, but not as a complete rival. Gradient projection recovered aligned gain by more than +.05 vs selective, and lowered nuisance relative to sham, at both depths; the forecast of nearly indistinguishable endpoint guard and PC risk failed. PC was materially better. Only the shallow PC arm improved over ordinary supervision on mean calibrated risk.
- **Local protection insufficient:** supported in the specified high-broken-power setting. A genuine local sign guard and locally improved finite correction relative to native selective did not translate into the proposed materially recovered endpoint alignment. That does not determine why optimizer-memory and displacement channels diverged. The most direct next intervention is to assign those two channels independently from a common authenticated checkpoint, rather than tune a guard coefficient after the fact.

## Resource and proof conditions

This was fixed data exposure and width, not an iso-compute efficiency test. Both baseline policies processed two forward and two backward views per base orbit. The constructive policies reused the two forward tapes but performed six backward views. The native candidate counts per fit were 128 AdamW updates for sham, selective and gradient projection, 256 for the guard, which adopted only one state per main update. The two diagnostic clocks per fit required 6 total candidate optimizer updates and 640 forward / 384 backward example views. Leading main forward/backward multiply-accumulate counts per fit were:

| Depth | Main forward MACs | Main backward MACs, baseline | Main backward MACs, projected |
|---:|---:|---:|---:|
| 2 | 1,147,142,144 | 2,294,284,288 | 6,882,852,864 |
| 4 | 2,287,992,832 | 4,575,985,664 | 13,727,956,992 |

The full measured acquisition, including durable prospective custody and terminal independent verification, was **462.92 seconds**; all 48 native training/evaluation slots occupied 126.783 seconds of physical campaign wall time. This is still above the two-minute end-to-end preference, with heavier native work itself exceeding 120 seconds. It is not a performance result for one trained model, and the scientific data are not an answer to the inquiry's resource-matched sample-efficiency question. All artifacts were actually recovered and verified rather than estimated from a synthetic benchmark.

`UpdateGuard.lean` establishes the algebraic sign property for the ideal projection; the native assertions and independent numerical reconstruction check the realized finite sign. Neither proves neural-network learning success, cross-batch transfer, or a universal approximate-equivalence guarantee. The public context graph (124 vertices, 276 arrows; repeated step template 88 vertices, 187 arrows) and exact query-specific projected graph (19 vertices, 34 directed arrows, 91 bidirected arcs) retain actual intervention/outcome/guard/resource roles and distinguish omitted latent paths; the randomized comparison is not based on assuming hidden confounding absent in observational data. They are scoped to this branch's locked prospect, not a competing global SCM.

[The released anonymous block summaries](evidence-summary.json) retain each matched endpoint and nested four-way diagnostic; [the derived summaries](derived-summary.json) recompute the risk terms and explicitly scoped descriptive/blocked local contrasts from those data. [Protocol](PROTOCOL.md), [reproduction](REPRODUCTION.md), [related work](RELATED_WORK.md). The open issue is causal separation of memory and weight-displacement decisions, followed by selecting an architectural preference and target symmetry study at explicitly comparable active parameters and real compute. This result is neither proof of universal superiority for gradient projection nor grounds to abandon the original symmetry-efficiency question.
