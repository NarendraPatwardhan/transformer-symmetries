# NoPE can learn smooth interior order while failing a matched orthogonal position contrast

**Causal question.** A strictly causal Transformer without position embeddings is not globally permutation equivariant: its nested prefixes differ. Does this architectural symmetry breaking furnish usable position-specific information, or does training favour particular order directions? Previous Q3 experiments showed that neither added depth nor an uncompensated anchor was sufficient to recover a signed interior position contrast. Here we manipulate the *target direction*, not the input law or visible token support, to determine whether learnability is selectively aligned with the smooth direction already evident in the earlier responses.

## Controlled target intervention and exact finite theory

The same eight independent binary payloads are interpreted by a terminal readout, with identical all-eight key access. No positional features, anchor, or endpoint signal for the order target. Assign I+R versus I+L, where I is a common bag-symmetric component and R,L are orthogonal, equal-energy order components supported only at the six interior positions; R is monotone across them, and L is the residual of the former signed site-6 minus site-3 target after its projection onto R. The exact coefficient vectors, normalized powers and decomposition, and grouped readout-only split are defined in [PLAN.md](PLAN.md) and checked in [TargetModeWitness.lean](TargetModeWitness.lean). The finite split proof uses Lean `native_decide` with the additional compiler trust; the small integer identities use ordinary kernel `decide`. The result does not formalize learning or finite-width representational sufficiency.

Four independent seed blocks, each assigned to all depth2/4 × R/L arms; 16 actual training fits, each with 256 updates × 16 examples, measurement at clocks 0,32,128,256. Same named initialization within the shared layer/shape, exact training streams per block at every matched clock, fixed width and optimizer. Depth is a total architecture intervention at equal exposure, **not** iso-parameter, iso-MAC, or iso-seconds. Actual per-slot native scoring, lead-MAC/work checks and the matched-block guards passed. No retries. Exactly four independent units, not sixteen or sixty-four; checkpoint clocks and replacement heads are repeated measurements on those units.

## Native learned behavior

The order amplitude below is the signed full-population projection on the *assigned* target component, divided by its common power 1/2. Ideal amplitude is 1. Ordinary MSE is measured against that arm's actual equal-energy target. Means across the four matched independent blocks; the full anonymous per-block vectors and all measured clocks are retained in [VERIFIED_AGGREGATE.json](VERIFIED_AGGREGATE.json).

| Depth | Target | Amplitude at 32 | Amplitude at 128 | Amplitude at 256 | Final MSE | Final I amplitude | Final competent blocks |
|---|---|---:|---:|---:|---:|---:|---:|
| 2 | R | .11116 | .57740 | .62367 | .23713 | .99926 | 4/4 |
| 2 | L | -.00161 | .00162 | .02084 | .54516 | .98041 | 0/4 |
| 4 | R | .46518 | .67816 | .72563 | .17635 | 1.01623 | 4/4 |
| 4 | L | .01188 | .06029 | .13582 | .45163 | 1.04769 | 0/4 |

| Frozen prospective contrast | Depth 2 | Depth 4 |
|---|---:|---:|
| R−L, aligned amplitude at 32 | +.11276 (4/4 positive) | +.45330 (4/4 positive) |
| R−L, aligned amplitude at 256 | +.60284 (4/4 positive) | +.58980 (4/4 positive) |
| R−L, final MSE | −.30804 (4/4 negative) | −.27528 (4/4 negative) |
| Four minus two, final R amplitude | — | +.10195 (4/4 positive) |
| Four minus two, final L amplitude | — | +.11499 (4/4 positive) |

Native selected amplitude difference exceeds the registered +.15 materiality at both depths at final clock (and depth4 at clock32, not depth2 at clock32). At both depths, each R-trained source passes the same competence criterion previously missed on the signed interior target (MSE ≤ .40, I ≥ .60, selected signed amplitude ≥ .40); no L-trained source passes. Greater depth helps both modes by about one tenth of the teacher amplitude and does not erase the large difference. Full per-block final amplitude gaps are d2 [.68669, .42868, .68065, .61533], d4 [.68016, .47767, .71197, .48942]. The invariant component is similarly recovered, so low residual-mode amplitude is not a failure to fit the shared bag target. The L-trained native predictions have only small, slightly negative mean unselected R coefficients (−.02465, −.06756); this specific data does **not** show a substantial positive cross-mode ramp in the trained native head.

## Actual local parameter sensitivity, before and during learning

A necessary finite color-separation witness already showed that two strict-prefix layers can distinguish all 256 payload patterns at the terminal under its idealized refinement algorithm. The new contrast is therefore not a collision-floor result. We probe an actual native parameter-sensitive function rather than infer the mechanism from MSE alone. On the fixed 128-payload calibration half, the analytical native backward pass captured the terminal unit VJP. Its three orthonormal mode-weighted means define actual parameter vectors g_I, g_R, g_L. Their measured Gram K_jk = g_j dot g_k is the first-order Euclidean response matrix (not the optimizer-state Adam response, an independently resampled trial, or a mediation effect).

| Mean per-block K preference (K_RR−K_LL)/(K_RR+K_LL), averaged across assigned teachers within block | Depth 2 | Depth 4 |
|---|---:|---:|
| Initialization | .73369 | .80706 |
| Clock32 | .95598 | .80403 |
| Clock256 | .85400 | .69457 |

All four block averages are positive at each of these registered clocks. At initialization, where both teachers share exactly the same state within depth, this preference already exists. The native Jacobian is directionally biased before any assigned-teacher training. The normalized R/L cross term is not a universal constant; for example, mean K_RL normalized correlation on d2 R-trained states is +.32896 initially and −.40676 at 256; for d4 L-trained states it is −.23214 initially and −.45529 at 256. We preserve the complete 3×3 matrices, and do not infer a single fixed gradient-coupling mechanism or causal explanation of Adam's trajectory from these diagnostics. A fixed mode's *local* small Euclidean displacement response is mathematically related to its Gram; evidence for successful actual finite interventions on the direction remains future work.

## Frozen feature/readout intervention

On each source checkpoint separately, fit ridge-regularized 16-dimensional heads for both teacher laws, without changing body or input, on 128 prospectively grouped calibration rows. Assess them on the untouched 128 readout-fit assessment rows; global complement and interior reversal counterparts stay within group; the three mode Gram cross terms are zero, both order modes power 1/2. This is independence for the replacement-head fit only: the native training population is the finite binary census and may include these rows. The comparison is actual fixed-state replacement, not a population test on unseen native training data.

| Source target | Depth | Original head assessment aligned amplitude at 256 | Actual replacement aligned amplitude | Replacement−native |
|---|---|---:|---:|---:|
| R | 2 | .60878 | .78297 | +.17419 |
| L | 2 | .02662 | .03891 | +.01229 |
| R | 4 | .72545 | .87369 | +.14823 |
| L | 4 | .17602 | .21233 | +.03630 |

The preregistered material L-rescue criterion (+.15) fails at both depths; the mean L gain is inside the near-zero region [−.05,+.05]. R can benefit from replacement more strongly. Moreover, before any parameter learning the same terminal representations yield mean readout R amplitudes .45008/.75531 (depth2/4), whereas L amplitudes are −.00669/.01264. Following L training, R replacement recoveries remain .26258/.72211 while L recovery is .03891/.21233. Thus a simple failure of the *native linear head* alone is inadequate as an account of this large residual-mode deficit under the registered same-family replacement. It is not proof that no nonlinear decoder can use information in those features; the replacement is a fixed ridge family and finite support, and individual block effects vary.

## What the shared causal model learns

`<LayerCount, TeacherChart[assigned mode], NamedInitialTensors and OrderedBatchStream → TrainingTransition → CheckpointState[clock] → NativePrediction → AlignedModeAmplitude>`: intervening on the normalized equal-energy interior target changes actual learnability, not accessible token support. R is much easier than L in every matched block at endpoint, and the R competence gate now passes. Greater depth gives positive total effects for either component at fixed exposure but does not homogenize their recovery.

`<NamedInitialTensors/CheckpointState[clock], architecture and calibration basis → ParameterGradient[clock,mode] → LocalModeResponse[clock,j,k]>`: the parameter geometry has much greater local sensitivity along R already at initialization. This is a measurement of a mechanism-shaped observable, not an experiment that has yet shown that K causes the later training difference.

`<CheckpointState[clock] → ReadoutCalibrationFeatures, ReadoutAssessmentFeatures; assigned calibration label → ReadoutRidgeFit; do(terminal head := ridge fit) → ReadoutAssessmentPrediction>`: the paired same-state replacement does not materially rescue the residual in the tested linear family at either depth. Distinguish the calibration and held-out assessment rows, and frozen readout replacement from training-time treatment.

This scope maps into the one common model's indexed `TargetMap`, `TrainingTransition`, `LocalModeResponse`, `ParameterGradient`, and readout measure families (common Model13, which retains the earlier exact Model12 graph from which the present prospect was authored). The context's actual 91-vertex, 198-arrow source was reduced to its 87-vertex, 186-arrow ordinary ancestor scope; the additional projected graph is a graph-only query support certificate with guards/resources, not a causal theorem asserting sufficiency or identifiability beyond the assigned design. Do not copy every diagnostic as a new global causal root; index the existing mode/clock/source coordinates and keep the replacement-head intervention distinct.

These four blocks and two interior directions support selective learnability in this controlled finite regime, **not** a global Fourier theorem, transformer nonexpressivity, population extrapolation, or universal distinct-position learning guarantee. The next precise question is whether changing the local displacement in parameter space can equalize finite mode response at the same actual source state, testing predicted cross-mode coupling and cost rather than running another depth sweep. Only weights, not optimizer moments, were retained in these packets, so an actual same-Adam-state claim would require separately retained optimizer state. A properly guarded direct parameter intervention is a distinct valid estimand.

Actual independently verified end-to-end acquisition: **330.01 seconds** including prospective typed admission, exact physical runs, independent scoring, and durable external verification. Controller after prospective readiness 125.94s; this is not substituted for the full E2E result. See the transparent public custody description in [AUTHORITY.md](AUTHORITY.md). No repeated attempts or inflated unit denominator.
