# Selectively penalizing nuisance symmetry breaking reduced useful learning too

The first Q12 result established that imposing hard rotational equivariance after training was harmful on a partially position-dependent target. The next controlled intervention acted **during learning**: both arms trained on equally many cyclic views, but the selective arm additionally penalized the component of the aligned two-view prediction difference orthogonal to the given supervised label difference. The penalty does not directly push the target-aligned output coordinate toward zero. It nevertheless changes the learned model through its shared parameters. Could we suppress unwanted symmetry breaking without destroying useful target dependence?

Six independent matched seed blocks (twelve completed training assignments) used the same two-layer architecture, target power split, initialization/data/rotation sequence, number of actual forward/backward contractions, optimizer and update count within each block. Fresh, independent calibration and assessment inputs were kept separate from training and were common to both arms in each block. All paired input/work/initial state checks passed. The protected-discovery assessment was independently recomputed from full-orbit predictions; no sealed verification was accessed. The prospective objective, six block allocations, and forecasts were independently reviewed before any physical run. The report's public Git timestamp is not presented as the preregistration timestamp.

## Findings

| Held-out quantity (mean of six blocks) | Two-view sham λ=0 | Selective λ=0.5 | Paired mean difference |
|---|---:|---:|---:|
| Orthogonal breaking energy U | 0.04712 | 0.02292 | −0.02420 |
| Target alignment B | 0.17075 | 0.12515 | −0.04560 |
| Aligned response amplitude B/P | 0.66729 | 0.48854 | −0.17875 |
| Aligned squared error P(1−B/P)² | 0.02961 | 0.06862 | +0.03900 |
| Invariant-component error C | 0.09301 | 0.08915 | −0.00387 |
| Raw prediction MSE | 0.16975 | 0.18068 | +0.01093 |
| Calibration-selected frozen prediction MSE | 0.16978 | 0.18068 | +0.01090 |
| Hard rotational projection MSE | 0.34828 | 0.34441 | −0.00387 |
| Calibration-selected t | 0.99628 | 1.00000 | +0.00372 |

The primary U contrast met its prospective material-reduction threshold in **all six** blocks; mean reduction 51%, paired SD .00738. But each block also lost useful target alignment B, exceeding the permitted .01 loss in every block (paired SD .01241). Invariant error satisfied the preservation guard (paired mean −.00387). Calibration-selected MSE increased in five of six blocks by a mean .01090, or 6.4% relative to the sham arm, and **failed** the risk guard. Training-end auxiliary penalty fell in all six blocks (mean .10403→.04519). This did not imply better held-out predictions. Raw prediction remained better than hard symmetry projection in every arm and every block.

| Independent block | ΔU | ΔB | ΔC | Δ calibrated MSE |
|---:|---:|---:|---:|---:|
| 0 | −.03280 | −.05045 | −.00411 | +.01067 |
| 1 | −.01749 | −.04455 | −.00580 | +.00620 |
| 2 | −.02174 | −.03993 | −.00512 | +.01593 |
| 3 | −.01602 | −.03278 | −.00050 | +.00251 |
| 4 | −.02399 | −.03808 | −.01520 | −.00399 |
| 5 | −.03316 | −.06780 | +.00751 | +.03407 |

All rows count as six independent training blocks, not twelve independent samples or thousands of independent orbit evaluations. The attached aggregate contains the full per-block results, means, sample SDs, signs, predeclared guard decisions and actual equal-work counters. These six discovery blocks do not establish population generalization or compare all penalty strengths.

## Why this outcome matters

For the frozen full-orbit predictor at t=1, split its loss into invariant error C, target-aligned amplitude error P(1−B/P)², and orthogonal nuisance U. That is an exact decomposition, not an observational regression. The intervention improved U by .02420, and invariant error by .00387, but caused a .03900 increase in aligned error. This gives the actual raw-risk deterioration .01093. The selected-risk deterioration is .01090; the small difference reflects the sham calibration's occasional shrinkage.

The penalty's output derivative is orthogonal to the label-difference direction **within each minibatch**. It does not impose orthogonality in parameter space: the two output-space directions are mapped through the same learned network's Jacobian and optimized through AdamW's shared update state. A reduction in nuisance can thus impair the learning of the useful component indirectly. This result identifies the total training-policy effect at the tested configuration. It does not identify a particular gradient-coupling mechanism as the mediator, establish an optimal strength, or prove that a deeper model or alternative parameterization would preserve B. Those are causal questions for the next inquiry loop.

The promising next direction is not a scalar λ sweep. Test whether the tradeoff changes under independently assigned target broken-symmetry power and model depth, with equal exposure within matched pairs, explicit actual compute, and prospective predicted risk differences confirmed on separate held-out panels. If a stronger capacity hypothesis predicts better retention of the useful coordinate at greater depth, compare it against persistent parameter-gradient coupling. The exact risk identity and finite C8 pair relation have also been independently checked in Lean (`RiskGeometry.lean`); this formalizes the mathematical mechanism without asserting that training dynamics were proved.

## Runtime and scope

Actual externally verified end-to-end acquisition was **292.58 seconds (4m 53s)**, above the two-minute goal. This includes prospective admission, real training and scoring, independent checks and durable evidence; do not substitute inner worker timings for that measurement. No replay or synthetic performance campaign is counted as another scientific result. These are native CPU results for this controlled finite regression task, not a claim about all Transformers, real-language modeling, target-blind equivariance, or all distributions.
