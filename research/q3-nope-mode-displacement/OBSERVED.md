# Equalizing first-order mode response does not equalize the finite behavior of causal NoPE

The preceding assigned-target experiment found that a positional ramp R was much easier to learn than an orthogonal equal-energy nonmonotone interior residual L, at the same input census, model width, depth and training exposure. At initialization, the actual native parameter gradients of the two terminal-output modes already had markedly different magnitudes. Which part of the learnability gap is a local sensitivity difference, and can a direction that mathematically equalizes that sensitivity produce the same finite response on the actual learned function? This is now tested by direct interventions, not inferred from loss, attention weights or probes alone.

## Exact source-conditioned intervention

All sixteen original source outcomes (four matched independent seed blocks × depth2/4 × R/L target) supplied their actual immutable parameter states at clocks 0,32,256. No retraining, new seed, change in optimizer or extra independent unit. The original captured analytical mode VJPs on the fixed 128-payload calibration half define a 2×n row matrix G of g_R,g_L; K=GGᵀ. Four physical parameter displacements on copies of each state implement (i) RN and LN: same Euclidean norm ε in the corresponding mode-gradient direction; (ii) RJ and LJ: the minimum-norm joint correction δGᵀK⁻¹e_j, with common prescribed calibration response δ and first-order zero alternate-mode response. The algebra of the adjugate, cost and nullspace is independently checked in Lean [ModeDisplacement.lean](ModeDisplacement.lean); actual finite computation is assessed below. The exact demand rule, condition and rounding guards, measurement definitions and forecasts were set before the new acquisition in [PLAN.md](PLAN.md).

The native evaluator must exactly reproduce all 256 original predictions at each retained state before it can modify a copy; the independent verifier checks the original raw bindings, each new f32-rounded parameter checksum, actual norms and predicted Gd from the captured gradient and parameter bytes, and then measures actual complete native forward predictions. All 16 source assignments completed once. 48 retained source-state exposures, 192 actual physical intervention panels, 12,288 bit-exact original baseline prediction replays, with only four independent original seed blocks. The clock0 R/L-labelled states and interventions at the same depth are identical; they are not independent replications. The readout assessment half comprises the other fixed 128 orbit-grouped payloads. It was never used to define these correction directions but is not an unseen native training population, since training drew from the complete same finite census.

The outputs below are actual *change* in orthonormalized mode projection divided by the common desired δ for that state, not the existing trained teacher amplitude or actual Adam response. Ideal joint selected response is 1, alternate-mode response 0. No Adam optimizer moment vectors were retained in the source checkpoint, and this experiment does not simulate or claim an Adam step.

## 1. Controlled equal-norm interventions reveal persistent directional anisotropy

Even at the same actual parameter state and actual displacement norm, direct mode-gradient motion in R produces a larger calibration selected-mode response than the corresponding L motion. Across **every** depth, original training teacher and retained clock, the per-block RN−LN selected calibration response difference is positive in all four matched blocks. That is a finite actual intervention, not a local linear prediction. The difference is also usually positive on assessment, especially by clock32 and final, although some initial/late block effects vary.

| Original source; clock | RN−LN actual calibration response (mean δ units) | RN−LN actual assessment response (mean δ units) | Positive blocks, calibration / assessment |
|---|---:|---:|---:|
| d2 shared; 0 | +.67974 | +.17879 | 4 / 2 |
| d4 shared; 0 | +.57538 | +.55435 | 4 / 3 |
| d2 R; 32 | +.86572 | +.98714 | 4 / 4 |
| d2 L; 32 | +.87469 | +.83399 | 4 / 4 |
| d4 R; 32 | +.91506 | +.75458 | 4 / 4 |
| d4 L; 32 | +.87836 | +.95129 | 4 / 4 |
| d2 R; 256 | +.78367 | +1.12796 | 4 / 4 |
| d2 L; 256 | +.80124 | +.75180 | 4 / 4 |
| d4 R; 256 | +.73410 | +.78083 | 4 / 4 |
| d4 L; 256 | +.66393 | +.41825 | 4 / 3 |

The normalization by δ is within-state only; different source states can have different δ and ε by the preregistered bounded demand rule. Joint-correction cost is deliberately not iso-norm. The local Gram predicts equal first-order response cost ratio ||d_L||/||d_R||=sqrt(K_RR/K_LL) for SPD K. That deterministic prediction was available from earlier actual K; the actual rounded direct intervention checksum and measured norm agree. Mean ratios at initialization: depth2 3.0615× and depth4 3.3803×. At final clock: depth2 R-trained 5.2119×, L-trained 9.6439×; depth4 R-trained 4.3340×, L-trained 3.4283×. These costs differ because equal predicted response is a different estimand from equal norm. The actual mean absolute L joint norms by final context are .10000, .09870, .08220, .08296 respectively, all within the prospective .100001 cap. No cost ratio is counted as a new independent observation or proof of a later training effect.

## 2. First-order correction nearly exact on R, often fails on L even within its own gradient panel

All source-specific rounded corrections satisfy the analytic prediction: the largest relative error from unit selected response is about 2.1e−6 and largest predicted alternate response magnitude about 2.5e−6 across all RJ/LJ captures. Thus the finite discrepancy is not a failure of the inverse arithmetic or a secretly unequal first-order target. The measured finite nonlinear function nevertheless distinguishes the modes sharply.

| Original source; clock | RJ calibration selected | LJ calibration selected | LJ alternate (calibration) | LJ assessment selected | LJ alternate (assessment) | Both joint calibration gates /4 | Both assessment gates /4 |
|---|---:|---:|---:|---:|---:|---:|---:|
| d2 shared; 0 | .98311 | .49154 | -.19497 | .43504 | -1.57675 | 0 | 0 |
| d4 shared; 0 | 1.00591 | .55458 | -.14189 | .27612 | .03702 | 0 | 1 |
| d2 R; 32 | .99992 | .40418 | .78235 | .35012 | -.08453 | 0 | 0 |
| d2 L; 32 | .99883 | -.07319 | 1.85093 | -1.90732 | -.74507 | 0 | 0 |
| d4 R; 32 | 1.01546 | .53755 | -.52750 | -.12111 | -.07466 | 1 | 0 |
| d4 L; 32 | .99797 | .73106 | .56032 | -.54755 | .46437 | 1 | 0 |
| d2 R; 256 | 1.00489 | .80095 | -.59029 | -.93346 | -1.18666 | 0 | 0 |
| d2 L; 256 | .97060 | .92057 | .28424 | -.49348 | -.28338 | 0 | 0 |
| d4 R; 256 | .99863 | .61621 | -.24876 | .16264 | -.77630 | 0 | 0 |
| d4 L; 256 | 1.01899 | .74647 | .05372 | .91856 | .08522 | 0 | 1 |

The registered calibration gate requires each policy's selected ratio in [.8,1.2] and absolute alternate ratio ≤.2. **Every individual RJ passes in every four-block context**, with mean selected ≈.971–1.019. By contrast at endpoint *no* individual LJ passes the same combined gate, and only one of four passes in each d4 step32 context. Because calibration rows are exactly those used to calculate G, this already establishes a finite linearization remainder, rather than only a failure to transfer across grouped rows. For example d2 L-trained step32 actual calibration selected response averages -.073δ and actual alternate response +1.851δ although the first-order prediction is +δ on L and zero on R. L demands a larger parameter displacement at the same linearized target, and the bounded displacement is not necessarily sufficiently infinitesimal for its actual nonlinear function. It would be unfounded to infer a specific curvature coefficient or a nonexistence of small directions from a single amplitude.

## 3. Grouped assessment can reveal much larger failure than calibration

The other fixed 128 payloads, grouped before any response experiments, test transfer of the calibration-derived update direction. RJ assessment selected means lie in [.654,.943] across contexts and individual gates are not always passed. LJ assessment is far less stable. Final depth2 R-source **all four** actual selected assessment changes have the opposite sign, [-.7433, -.3152, -1.2165, -1.4588] times δ; the corresponding alternate leakage ranges widely and is large in several states. Depth4 L-source endpoint is a partial counterexample: mean selected .9186, yet only one of four states passes both selected and alternate assessment gates. These are grouped finite-population observations; no novel training holdout is implied.

The registered both-mode assessment region (selected [.7,1.3], alternate absolute ≤.3) is achieved jointly by only one of four original blocks at shared depth4 initialization and d4 L-trained endpoint, and none in the other contexts. Since H=the *assessment* mode Jacobian was not measured, we cannot separate first-order group gradient mismatch from finite nonlinear remainder on that other half at present. The strong calibration failure for L establishes that cross-group mismatch is not the whole story; it does not prove which term dominates held-out response. This is the next causal question rather than an excuse for arbitrary tuning.

## Shared SCM and exact next question

`<FrozenWeights[clock], RetainedCalibrationVJP[mode] → LocalModeResponse[K], bounded displacement geometry; do(parameter copy := W+d_R or W+d_L) → ReadoutMetric[actual finite delta]>`: equal norm in the gradient directions causally changes the two selected behavioral responses differently at the same source. Correcting linear cross-talk using the actual joint Gram successfully predicts R on its own calibration panel, but fails much more often for L even after matching predicted response. Parameter displacement costs are a mechanism observable, not an intervention on the historical optimizer or a claim that K mediates historical target assignment.

A substantially more informative continuation is to measure the actual assessment Jacobian H at these same states and replay smaller prospectively scaled copies of the *existing* RJ/LJ displacements, retaining the already acquired scale1 outcomes. Then the exact algebraic comparison decomposes the assessment error (relative to its calibration linear prediction) into (H−G)d_s, a first-order domain difference, plus Δ_assess(s)−Hd_s, the actual nonlinear remainder; the analogous calibration remainder is Δ_cal(s)−Gd_s. No new training or independent units are required, and no assessment-derived direction should be tuned for the current test. A new reviewed same-panel continuation must respect existing fixed-census custody, not pretend identical data are new. No such acquisition is included here.

This interpretation is a contextual addition to the one shared structural model, not a separate inquiry. It distinguishes actual source state, fixed evaluation design, gradient measurement, assigned parameter-copy operator, and finite response. No projected graph or learned posterior alone identifies historical training mediation. The related literature includes existing BOS-position mechanisms and initial NoPE directional attention gradients; the post-acquisition [related-work note](RELATED-WORK.md) addresses those overlaps and exact narrow distinctions. The separate [uniform scalar prefix witness](UniformPrefixModeWitness.lean) is a kernel-checked mathematical idealization explaining how normalized path counts can favor R without a BOS; it is **not** a substitute for the native intervention or a claim that the actual Transformer implements those scalar weights.

The full release-safe [VERIFIED_AGGREGATE.json](VERIFIED_AGGREGATE.json) preserves exact anonymous block vectors, per-clock values, prospectively defined 156 contrast coordinates and independent-score guards, not raw owner identities or source weights. Actual end-to-end typed admission through independent external terminal verification: **224.58 seconds**, all16 first-pass source captures, no retries, zero new training. The user target of two minutes is still exceeded end-to-end; this is not reported as native compute time.
