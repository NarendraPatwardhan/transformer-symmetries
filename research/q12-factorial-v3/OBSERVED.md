# The cost of target-orthogonal symmetry regularization persists with depth

Our previous matched study found that training with an additional penalty on unwanted rotational symmetry breaking halved the nuisance component, yet also reduced the target-aligned response enough to worsen prediction. There are several explanations: a shallow model could face a capacity tradeoff; targets with stronger position dependence might change that tradeoff; or orthogonal output-space training components might produce conflicting parameter updates through a shared Transformer. This study directly intervened on each of the relevant experimental settings and measured the actual local optimizer effect at frozen training states.

## What was acquired

All 48 actual training assignments completed, organized as **six independent matched seed blocks**, each containing the eight cells of a 2×2×2 factorial: target broken-symmetry population power p=.25/.75, actual Transformer depth L=2/4, and target-orthogonal training penalty λ=0/.5. The common named initial parameters, ordered training examples and rotation sequence matched across all eight arms in each block. Within each depth, both treatments trained for the same number of actual forward/backward contractions. Deeper networks used more parameters and compute at fixed training exposure: depth is not an equal-compute capacity-only manipulation. Independent assessment panels matched across arms, with the finite absolute target-break power ratio of three between teacher settings. All exact control gates passed. No retry, synthetic performance campaign, or sealed-verification panel counts as evidence here.

## 1. Target-aligned learning is harmed in all four contexts

Here α is the aligned output coefficient B/P, U the orthogonal (nuisance) breaking energy, and R the prediction risk after independently calibrated output shrinkage. A change is the selective arm minus its two-view sham. The same six independent seed blocks appear in every context; the eight trained arms inside a block are related responses, not independent observations.

| Target broken power | Depth | Sham α → selective α | Δα | ΔU | Δ selected MSE | Risk worsening blocks |
|---:|---:|---|---:|---:|---:|---:|
| .25 | 2 | .602 → .455 | −.14673 | −.02265 | +.01610 | 5/6 |
| .25 | 4 | .675 → .508 | −.16731 | −.02511 | +.01195 | 3/6 |
| .75 | 2 | .573 → .385 | −.18810 | −.07251 | +.08109 | 6/6 |
| .75 | 4 | .601 → .464 | −.13734 | −.05619 | +.04365 | 6/6 |

Every context exhibits the same qualitative tradeoff: all six independently matched differences in U are negative, **and all six in α are negative**. Across the four matched contexts this is 24/24 lower nuisance and 24/24 lower aligned gain, nested within six blocks. Lower nuisance by itself was not a sufficient success rule. Calibrated error worsened in 20/24 paired context comparisons, including every high-target-power comparison.

The full-orbit raw risk identity separates what changed: (R(1)=C+P(1-\alpha)^2+U). The directly computed paired raw-risk decomposition is:

| p | L | Δ aligned error | Δ nuisance U | Δ invariant error C | Δ raw risk |
|---:|---:|---:|---:|---:|---:|
| .25 | 2 | +.03541 | −.02265 | +.00215 | +.01492 |
| .25 | 4 | +.03539 | −.02511 | +.00178 | +.01206 |
| .75 | 2 | +.15401 | −.07251 | −.00041 | +.08109 |
| .75 | 4 | +.10118 | −.05619 | −.00134 | +.04365 |

These component effects add up to the actual treatment difference, without treating any measured component as an independently randomized mediator. The harm to useful learned breaking is sufficiently large to outweigh the nuisance benefit on average in every configuration.

## 2. Depth helps somewhat at high broken power, not generally

The prospectively registered depth moderation contrast was the λ-induced difference at L=4 minus the λ-induced difference at L=2, at fixed target power. We predicted that a general capacity-mitigation explanation would preserve more useful amplitude at depth4 in **both** target contexts, while still reducing nuisance and reducing the relative risk penalty.

| p | Depth moderation of Δα (mean ± sample SD) | Depth moderation of ΔR (mean ± sample SD) |
|---:|---:|---:|
| .25 | −.02058 ± .02153 | −.00415 ± .02151 |
| .75 | +.05076 ± .05518 | −.03744 ± .04363 |

The larger-depth selective model retains more useful response relative to the sham at high p, but the improvement is partial: the alignment penalty remains material in every high-power L4 block. Four of six high-p blocks cross the registered +.05 α-mitigation threshold; five of six cross the −.005 risk-mitigation threshold. At lower p, zero of six cross the α threshold, while three of six cross the risk threshold. Both depth4 contexts reduced nuisance by more than .005 in all blocks. Consequently the simple “more layers resolves it” explanation does not hold across the sampled regimes; the observed high-power-specific moderation is real but not a pure causal mediation claim about parameter capacity.

We also registered the alternative that increased target broken power would improve retention at each depth. The actual moderation of Δα by changing p=.25→.75 is −.04137 ± .03344 at L2 and +.02996 ± .05407 at L4. No L2 block and only two L4 blocks pass the +.05 material threshold. Thus the general target-adaptive explanation is not supported as stated. Persistent material alignment loss is observed in every context; strong depth mitigation is restricted rather than general. The result is a more conditional account than selecting one all-purpose rival.

## 3. The actual optimizer-step intervention reveals local coupling

Output-space orthogonality is not parameter-space orthogonality. The network Jacobian maps both the target-aligned and nuisance derivatives to shared model parameters. We measured the separately differentiated parameter gradients and carried out a matched **actual AdamW step** with λ0 or λ.5 on two copies of the same frozen parameters *and optimizer moments*. Both copies consumed the same next training-partition batch. Their aligned and nuisance errors were measured on a separate adjacent batch of distinct base orbits; neither diagnostic copy altered the main training trajectory. The twin effect is a local causal contrast, not an observational gradient-correlate or another independent training replicate.

| Frozen state | Mean gradient cosine | Negative cosine | Twin Δ aligned error (mean) | Alignment harmed | Twin Δ nuisance (mean) | Nuisance reduced |
|---:|---:|---:|---:|---:|---:|---:|
| Clock 32 | −.29692 | 40/48 | +.000077 | 41/48 | −.000167 | 48/48 |
| Clock 128 | −.72890 | 48/48 | +.005595 | 48/48 | −.017236 | 48/48 |

All gradient norms were nonzero. The late result is especially informative: **every one of the actual 48 trained model histories** exhibited a negative aligned-versus-nuisance parameter gradient overlap, and at that same frozen training state, a selective Adam step reduced nuisance but worsened useful aligned error on the adjacent distinct batch. At clock 32 the effect is already common but much smaller. An aggregate over 48 nested histories is descriptive, not a population test with n=48. The independently matched seed count remains six. The diagnostic demonstrates a robust local conflict at these measured states and batches that cannot be explained solely by an output-space mathematical penalty being orthogonal. It does not prove that the local conflict mediates every part of the end-of-training treatment effect, or that unmeasured steps or other tasks behave identically.

The exact mathematical source check in `ParameterCoupling.lean` verifies the pair mean/difference identity, that the label-projected residual is orthogonal to the target direction, and a symbolic counterexample showing a shared Jacobian can map orthogonal output derivatives to conflicting parameter gradients. These are formal mechanism properties; the above local Adam effects are acquired measurements, not consequences automatically proved by Lean.

## 4. Independent calibration predicts output policy direction, but not every magnitude

A separate 64-base-input calibration panel selected t and predicted the sign and magnitude of raw-minus-hard loss D=A−2B before evaluating an untouched 128-base-input protected discovery panel. Raw predictions were better than hard projected predictions for all 48 model histories, and the calibration prediction correctly anticipated that sign in all 48. Mean absolute error in D prediction was .02052, with maximum .09809. The chosen t was exactly 1 (no shrinkage) in 44/48; the smallest t was .83752. Thus the calibration transfer is encouraging within these two partially broken target contexts, but it does not demonstrate classification of an actual sign reversal, nor establish generalization beyond the task family. The finite C8 risk criterion itself is algebra, not the empirical calibration result.

## 5. What follows scientifically

The finding points beyond another strength sweep. One serious candidate is to protect target-aligned learning in the *parameter or actual optimizer-step geometry*, rather than relying solely on projection in output space. Since the late conflict was measured with the true optimizer moments and a separate readout batch, a prospective intervention could compare standard paired training, the present target-orthogonal penalty, and a matched update-space alignment guard that corrects only the harmful nuisance contribution. Existing PCGrad, REMUL, and projection-based equivariance approaches are relevant prior work; see `RELATED_WORK.md`. A successful intervention would need real independently assigned training responses, preservation of nuisance reduction, useful signal and invariant error, and fresh assessment. It is not yet a measured method or a novelty claim. A competing architectural hypothesis is that position-dependent and equivariant pathways share parameters suboptimally. The actual optimizer coupling and high-power depth moderation motivate a controlled comparison rather than assuming either explanation alone.

The global common-model continuation should record the actual total factorial contrasts in the context-indexed grammar of the shared structural revision 12 (public master 1ab54b72f6482657bfa7f2fe14316f151b28d60f). Index the diagnostic snapshot to clock32/128 with its real optimizer state; the local twin is a separate fixed matched update rule, not a new independent training run or Q4 update-direction assignment. Treat gradient coupling and the local matched optimizer effect as measured mechanisms, not a directly proved causal mediator of the final risk. Calibration and assessment remain separate indexed data paths.

## Actual time and provenance

End to end was **557.39 seconds (9m 17s)** for this 48-assignment acquisition, including real prospective admission, actual model training and diagnostic/assessment scoring, independently checked durable evidence and external custody. It exceeds the two-minute goal. This larger factorial is a substantially larger scientific workload than the previous twelve-assignment study; source references and exact graph projection compacted the plan without changing the research criteria, but connector/review wait and evidence handling remained actual overhead. The attached anonymous evidence summary records all 48 outcomes, the six matched block contrasts and descriptive moment reductions. The public reproduction and graph notes are post-acquisition copies of the independently frozen original protocol; no exact private panel replay or protected content is published.
