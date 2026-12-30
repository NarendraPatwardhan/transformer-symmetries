# Transformer symmetry: what does the learned absolute-position channel carry?

**Finding.** Rotating a sequence does not move the coordinate system of an absolute-position task. After six independent Transformers learned a partly rotation-equivariant teacher, averaging each frozen predictor over all eight rotations raised held-out mean squared error in all six. This intervention removed useful position-dependent information, not just undesirable sensitivity to position.

## Question and intervention

The training teacher allocates three-quarters of its population target energy to a directed-neighbor operation that commutes with cyclic shifts, and one-quarter to a position-weighted neighbor operation that does not. This makes information lost to hard cyclic symmetry a known structural obstruction. The empirical question is whether a finite network actually learns to use the freedom that mathematics says it needs. Each of six two-layer Transformers (sequence length 8, width 32, four heads, dense ring-relative attention with learned absolute position vectors) trained on 4,096 examples before its weights were frozen.

For each held-out input, we applied all eight rotations, undid the output rotations and averaged the resulting predictions. This gives the invariant-under-conjugation component **Rf** of the prediction; what it throws away is **Qf = f − Rf**. Rather than retrain, we compared the outputs of the *same* learned network at two settings: raw (**t=1**) or projected (**t=0**) in **Rf+tQf**. A third policy chose its retained fraction on 64 separate calibration inputs per checkpoint and froze that fraction before assessment on 128 new base inputs per checkpoint. The six training seeds, not the rotated examples, are the independent units. Both the training teacher and the finite-orbit MSE identities were independently checked; the protected discovery assessment is not final sealed confirmation.

| Seed block | Hard projection MSE | Raw MSE | Raw − projection | Calibrated t | Calibrated MSE |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.36235 | 0.18189 | -0.18046 | 1.00000 | 0.18189 |
| 2 | 0.35181 | 0.19633 | -0.15548 | 0.98382 | 0.19628 |
| 3 | 0.31940 | 0.13240 | -0.18700 | 1.00000 | 0.13240 |
| 4 | 0.38920 | 0.24539 | -0.14381 | 0.96730 | 0.24515 |
| 5 | 0.35667 | 0.23570 | -0.12097 | 1.00000 | 0.23570 |
| 6 | 0.34429 | 0.17543 | -0.16886 | 1.00000 | 0.17543 |
| **Mean** | **0.35395** | **0.19452** | **−0.15943** | **0.99185** | **0.19448** |

The six paired differences ranged from −0.18700 to −0.12097, with across-seed sample SD 0.02462. Every difference landed in the prospective “useful breaking” region, below −0.01. Four of six calibration choices retained all of Qf. The other two retained 98.38% and 96.73%. Nothing here establishes a meaningful benefit of scalar shrinkage over raw predictions.

## What changes in the causal model?

A scalar measuring *how much* equivariance a Transformer violates is inadequate: two networks can violate it by the same amount but in different directions relative to the target. For equally weighted full orbits, let A be mean squared Qf, B its inner product with the target’s symmetry-breaking component Qy, P the energy of Qy and C the prediction error in the invariant component. Then risk at t is exactly C+P+t²A−2tB. Thus the raw-minus-projected intervention effect is A−2B, **not A alone**. In the actual data A averaged 0.14289 and B 0.15116; retaining Qf lowered risk even though its average energy orthogonal to Qy, computed separately for each seed as A−B²/P, was 0.04753. Roughly one-third of the learned non-equivariant energy was off-target. The estimated target obstruction P averaged 0.24507, close to the population 0.25, but it is not the measured risk of the projected neural network: the latter also pays invariant-component error C=0.10888.

The graph refinement is therefore **trained predictions → rotated-output ensemble → symmetry-breaking power and target alignment → paired risk difference**; the assigned output-policy protocol determines which predictions are compared. This reinforces a directional explanation of this finite-model result and does not imply the excessive component can be recognized by a deployable method without labels.

## Limits and the next discriminating intervention

These are output-policy effects under one partly symmetric teacher, one architecture and one training budget. We neither trained a hard-equivariant control nor compared training penalties or learning curves; the first charter question on sample efficiency is not answered. More useful than another sweep over output shrinkage would be a matched training intervention asking whether one can reduce the target-orthogonal residual without losing the target-aligned response, followed by new disjoint assessment. That intervention has not been run.

## Provenance and supporting files

This is the public interpretation of the independently verified six-block release, written after the original study was completed. See [the prospectively reviewable protocol](PROTOCOL.md), [per-block data in machine-readable form](evidence-summary.json), and [the public reproduction code](reproduce.rs). Public aggregate figures do not disclose the protected input panels or native authority. The registered forecast was frozen before observation, not inferred from these numbers.
