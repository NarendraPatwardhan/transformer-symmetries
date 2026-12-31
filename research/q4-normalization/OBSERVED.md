# Separating channel normalization from spatial symmetry

Ordinary AdamW’s eight-step loss advantage in the previous [Q4 study](../q4-optimizer-trajectory/OBSERVED.md) did not consistently increase the reverse-neighbor coefficient. Instead of accumulating more optimizer horizons, we changed a different physical mechanism while preserving the same spatial symmetry: which channel direction normalization removes and how it scales the remaining features.

## The intervention

- **A — centered variance:** (x−μ)/√(v+ε).
- **B — centered RMS denominator:** (x−μ)/√(v+μ²+ε).
- **C — uncentered RMS denominator:** x/√(v+μ²+ε).

Each applies the same affine parameterization and identical initial affine coordinates, including in C, through all five positionwise normalization sites. The learned scale and bias may subsequently differ between trained arms. B−A changes the denominator rule while preserving mean removal; C−B changes mean removal while preserving the denominator function. This does not hold the realized downstream denominator constant once the trained trajectories diverge. The native A branch preserves historical arithmetic. All three are shared tokenwise maps and commute with spatial permutations; see the [checked Lean structural witness](NormalizationSiteCommutation.lean).

The experiment trained all six combinations of original/novel teacher × A/B/C within each of six independently initialized matched blocks. All arms in a block started from the same named parameter coordinates and saw the same ordered 32×32 training examples, with identical two-layer circular radius-two attention, shape, positional tying, initialization cue and optimizer. We measured each model before and after the 32 updates on the same fresh 512-example Development panel for that block. This is 36 trained models, **six independent seed blocks**, not 36 independent replicas.

## Primary outcome: learning the independent reverse-neighbor signal

Off gain is the fitted signed reverse-neighbor coefficient at clock 32 minus its value at initialization (clock 0), using the finite two-template Gram matrix on the exact matched evaluation panel. Positive B−A or C−B means the second normalization policy acquired more of that independent signal.

| Seed | O: scale B−A | O: projection C−B | N: scale B−A | N: projection C−B |
|---|---:|---:|---:|---:|
| 1 | -0.0004913 | +0.0176148 | -0.0008668 | +0.0219019 |
| 2 | -0.0021040 | -0.0089671 | -0.0001913 | -0.0107609 |
| 3 | -0.0007209 | +0.0079329 | -0.0002921 | +0.0067743 |
| 4 | -0.0003883 | +0.0052135 | -0.0005782 | +0.0067028 |
| 5 | -0.0032003 | -0.0085528 | -0.0108641 | -0.0078434 |
| 6 | +0.0026992 | -0.0061873 | +0.0020388 | -0.0060400 |

| Teacher | Scale B−A | Projection C−B |
|---|---|---|
| O | -0.0007009 (SD 0.0019959; 1+/5−) | +0.0011757 (SD 0.0108069; 3+/3−) |
| N | -0.0017923 (SD 0.0045633; 1+/5−) | +0.0017891 (SD 0.0123702; 3+/3−) |

Removing the channel-mean projection caused larger absolute novel-teacher changes than the scale change in five of six blocks, by an average +0.0075320. However, its sign was mixed; only one novel-projection block exceeded the prespecified 0.02 practical band. The average novel off gain was A 0.0378793, B 0.0360870, C 0.0378761. The near cancellation of the two mean effects does not establish equivalence of A and C.

## A stronger finding: target fit vs extraneous prediction energy

For prediction f, let H contain the two observed teacher-basis functions, a be the true teacher coefficients and β the finite Gram fit. The measured total squared error decomposes into in-template error, E[(Hβ−Ha)²], and orthogonal residual power, E[(f−Hβ)²]. These terms sum to the actual total risk on this same finite panel. All columns below are paired final-clock differences; **negative loss is better**.

| Teacher / change | Total MSE | In-template error | Orthogonal residual |
|---|---|---|---|
| O B−A | -0.0004469 (SD 0.0034797; 4+/2−) | -0.0003388 (SD 0.0037674; 3+/3−) | -0.0001081 (SD 0.0028199; 3+/3−) |
| O C−B | -0.0016617 (SD 0.0107182; 3+/3−) | -0.0061816 (SD 0.0129746; 1+/5−) | +0.0045199 (SD 0.0087435; 3+/3−) |
| N B−A | +0.0016497 (SD 0.0072921; 2+/4−) | +0.0033442 (SD 0.0100075; 2+/4−) | -0.0016946 (SD 0.0033282; 2+/4−) |
| N C−B | +0.0004239 (SD 0.0102845; 3+/3−) | -0.0070627 (SD 0.0074765; 1+/5−) | +0.0074866 (SD 0.0085606; 5+/1−) |

The novel-teacher C−B intervention improved in-template fit in five of six blocks but increased off-template residual energy in five of six blocks. On average, those effects almost cancel in total MSE. The original teacher also improved in-template fit in five of six blocks, though its residual changes were less consistent. This is not a robust signed gain in the reverse-neighbor coordinate itself. It is an experimentally grounded distinction between expressing the right target subspace and allocating excess output energy outside it, despite the identical enforced spatial symmetry.

## A diagnostic at distinct physical sites

We measured the ratio of channel-mean squared energy to total per-token pre-affine channel energy from the same actual forward calculation at each of the five normalization sites. The first pre-attention site and final-readout site are distinct measured scalar graph coordinates.

| Teacher / change | First-site fraction difference | Final-site fraction difference |
|---|---|---|
| O B−A | +0.0001906 (SD 0.0005296; 3+/3−) | +0.0135332 (SD 0.0093244; 6+/0−) |
| O C−B | +0.0000325 (SD 0.0025738; 3+/3−) | -0.0011820 (SD 0.0075532; 2+/4−) |
| N B−A | -0.0001287 (SD 0.0005739; 4+/2−) | +0.0146272 (SD 0.0134473; 6+/0−) |
| N C−B | +0.0001110 (SD 0.0027005; 4+/2−) | +0.0013629 (SD 0.0088098; 3+/3−) |

Changing only the denominator rule (B−A) increased final-site mean-channel energy fraction in every block for both teachers, while first-site changes were close to zero. This demonstrates that preserving a numerator projection does not prevent an architectural scaling rule from changing the learned hidden-state distribution. The observed energy fraction is **not a proof of causal mediation** of the coefficient or residual effects.

## Controls and what comes next

All 36 assignments completed once and independent verification recomputed actual finite Gram and risk from recorded model predictions, checked source and checkpoint identity, unique fresh orbits, actual work, disallowed attention positions, and the two-term risk identity. 20,736 preceding and reserved Development orbits were excluded and the six new panels contain 3,072 mutually disjoint orbits. Full-precision anonymized block/teacher/policy/clock readouts are in [paired-readouts.tsv](paired-readouts.tsv). Actual end-to-end acquisition and independently durable terminal verification took **227.84 seconds**; the two-minute target was not met. The authentic execution record remains privately recoverable.

The more discriminating follow-up is to separate the direct final-readout pathway from learned internal computation. At a fixed final input x, B and C have the same second-moment denominator s. With identical affine and readout weights, adding the removed mean component changes a linear readout by (μ/s) · 〈w,γ〉 in exact algebra. A fixed-source cross-over of internal and final normalization policies can test the direct final-site term vs the effects of earlier hidden-state computation and training adaptation, without claiming natural mediation or randomized new training units. That follow-up is not an outcome of the present study.
