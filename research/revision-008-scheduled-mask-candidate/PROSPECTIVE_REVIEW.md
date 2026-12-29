# Model 8: Does attention support alter coupled learning?

**Prospective scientific proposal · same Transformer-symmetries inquiry · no acquisition authorized by this document.** The previous model and its immutable observations remain the starting point. The scope below specifies one bounded discriminating query, not a preplanned architectural benchmark.

## 1. Why this question is next

Model 5 rejected the simple independent-gain response to the teacher change O→N; Model 6's radial triangle established sensitivity to both direction and amplitude, without validating either proposed radial law. Model 7 then asked whether that coupled learning response required unconstrained learned absolute positions. Its repair-completed, original-forecast result was:

| Position map | O signed off | N signed off | N − O |
|---|---:|---:|---:|
| Absolute | .160778825 | .080737755 | −.080041070 |
| Shared | .162044904 | .084097926 | −.077946978 |

Each negative chart contrast occurred in all six independent blocks. The tying interaction was +.002094093 (SD .016261743, three positive and three negative); O shared along improved by .494360963, essentially the same as Absolute. One lost capture was repaired with the original specification, not counted as another scientific unit. The first-pass five-quad interaction remains separately preserved. Thus the response survives hard cyclic tying in this setting; an independent trainable origin is not required. This is not equivalence, nor evidence that all architectures share the same response.

A stronger next causal question is whether changing the **computational routes available to the learner** modifies the interaction between the two teacher components when the hard group constraint is unchanged. Choose local radius two in each of two layers, rather than radius one: both native architectures can structurally receive every input token after two layers. The comparison therefore does not build an unavoidable missing-input error into one arm. It distinguishes a learning response under two different path structures, not merely a network that cannot possibly observe the target. No extra chart perturbation is needed.

## 2. Assigned intervention and scope

Let the ring have n=8 sites. Query i receives key j with signed cyclic displacement s=(j−i) mod 8. Define the support matrices Jᵢⱼ=1 and Wᵢⱼ=1[ min(s,8−s)≤2 ]. Compare the two assigned schedules:

| Symbol | Layer 1 | Layer 2 | Native type |
|---|---|---|---|
| GG | J, global | J, global | `AttentionSchedule::Dense` |
| LL | W, circular radius 2 | W, circular radius 2 | `TwoLayer([CircularWindow{radius:2};2])` |

LL is a symmetric **bidirectional circular support**. It is not causal decoder SWA, a soft positional bias, a learned focal aperture, or an intervention on only inference. In both layers it admits the self key and offsets ±1, ±2. Pair-scoring relation remains Ring; shared positional values are the same orthonormal constant expansion. Both native functions commute with cyclic rotations in exact arithmetic for all parameter states. Both teachers retain C8 stabilizer and unit population power. The equal symmetry constraint is a structural fact, not a claim that the learned representation is equal. Floating implementation parity requires independent numerical checks.

Keep the same n8, width32, four heads, two layers, FFN64, f32 model, loss, token generator and training stream contract. O=(3/5,4/5), N=(1/5,√24/5) are the exact registered orthonormal mixed teacher components. Fix plus signed-lag cue β=1.5 in both layers and all heads. AdamW (.003,.9,.99,1e−8,.01), batch 32, 128 updates, example clocks 0/256/1024/4096 (updates 0/8/32/128), no early stopping. The treatment changes the mask in both training and corresponding ordinary evaluation, including softmax normalization, gradient support, information routing and leading contraction work. It does not isolate a pure latency or capacity effect.

Named parameters, initial moments and input streams must be matched within each block across all four assignments, with shared stored parameter count 16,896. Each LL layer retains the eight ring-bias coordinates per head, but offsets 3,4,5 are inactive in data gradients: 3×4×2=24 stored coordinates whose direct data gradient is exactly zero and which are not decayed. Distinguish stored parameters, functionally admitted coordinates and optimizer state; do not describe both variants as identical active function classes. Initial O/N outputs, prediction power, signed coefficients and selectivity must match within each schedule; GG versus LL initial outputs and selectivity need not match despite identical parameter bytes. The changed initial function is part of the treatment.

## 3. Exact structural analysis, independent of training

For one head and a receiver row, the following offsets run from 0 to 7, with matrix multiplication in execution order. Residual identity is counted as a separately colored self wire only in the second path statistic.

| Structural quantity | GG | LL radius 2 |
|---|---|---|
| Allowed ordered pairs, both layers/head | 128 | 80 |
| First-arrival layer (self at 0) | 0,1,1,1,1,1,1,1 | 0,1,1,2,2,2,1,1 |
| Two-hop attention paths J² or W², by offset | 8,8,8,8,8,8,8,8 | 5,4,3,2,2,2,3,4 |
| Residual-colored paths (I+M₂)(I+M₁) | 11,10,10,10,10,10,10,10 | 8,6,5,2,2,2,5,6 |
| Final reachable token sites | 8/8 | 8/8 |

The hard group property additionally follows because each row mask is circulant and the fixed Ring relation and Shared positions are invariant under simultaneous query/key rotations. These integer counts do not measure feature dependence, attention weights, independent communication channels, rank or learned routes. Reachability is necessary, not sufficient, for a finite native network to realize the teacher.

For standardized independent unit-variance channels u and v, write the teacher as yᵢ=uᵢΣₛkₛvᵢ₊ₛ. Define q=√(6/7), h₊=uᵢ(vᵢ₊₁−mean_nonself(v))/q, h₋ analogously with offset −1, ρ=−1/6 and h⊥=(h₋−ρh₊)/√(1−ρ²). Then y=a h₊+b h⊥. In particular k₀=0; background coefficients at s=2,3,4,5,6 are −(a+(1−ρ)b/√(1−ρ²))/(7q). With LL first-layer support, the information-theoretic conditional expectation simply drops unseen offsets 3,4,5. The minimum population MSE of any predictor restricted to the first-hop content sigma-field is Σ_unseen kₛ².

| Exact population reference | O | N |
|---|---:|---:|
| k at each unseen offset | −.238641359 | −.209746108 |
| One-hop missing-information MSE floor | .170849094 | .131980290 |
| Conditional projection along coefficient | .489530517 | .102906419 |
| Conditional projection off coefficient | .669290745 | .864913222 |

Both two-hop floors are exactly zero for GG and LL. These are deductions under the specified independent population law, not expected trained endpoints. The one-hop off-target shortfalls (.130709255 O, .114882675 N) motivate a possible O-selective multihop burden, but do not determine the size or even the sign of a two-layer training interaction.

There is a second, opposed structural change: at matched initial admitted logits zᵢⱼ, local first-layer probability is p_LL(j|i)=p_GG(j|i)/Σ_{k:Wᵢₖ=1}p_GG(k|i) for allowed keys, zero elsewhere. Every admitted key's probability increases when excluded logits are finite; for example with only the fixed +1 cue and otherwise flat logits, p(+1)=e^1.5/(e^1.5+4)≈.5284 local versus e^1.5/(e^1.5+7)≈.3903 global. Learned first-layer content logits are not generally flat, and deeper logits may differ. The exact normalization result motivates cue concentration as a competing learning hypothesis; it does not prove a stronger −off response. The two candidate causal stories are thus not invented from differences in final support alone.

## 4. Global causal model delta, not a separate graph universe

Retain Model6's global registry and all Model7 teacher, position-map, state, optimizer, measurement and resource coordinates. In the native projection refine the old `MaskPolicy` (constant in Model7) into a typed assigned schedule and exact core mechanisms. The arrows below are **asserted definitional/native dependencies** in the existing time-indexed model, not claims that a trained outcome changes materially.

| Added or refined mechanism | Directed parent relations and outputs | Status |
|---|---|---|
| `AttentionSchedule`, `RingGeometry`, `LayerSupport1`, `LayerSupport2` | Schedule→LayerSupport1,LayerSupport2; supportℓ,geometry→Maskℓ | Assigned joint action; Boolean compilation exact |
| `Mask1`, `Mask2` | Replace MaskPolicy→TrainingTrajectory and MaskPolicy→Predictions by Mask1/Mask2→TrainingTrajectory and Mask1/Mask2→Predictions (full matched eval operator); Mask1/Mask2→EquivarianceConstraint | Native mechanisms; not free independent interventions |
| `FirstArrival`, `AttentionPathMultiplicity`, `ResidualColoredPaths`, `ReachableSites` | Mask1,Mask2→these structural views | Deterministic calculations; no direct arrows to measured response |
| `OneHopInformationFloor`, `FinalInformationFloor` | Mask1,TargetMap,InputLaw→OneHopInformationFloor; ReachableSites,TargetMap,InputLaw→FinalInformationFloor | Deterministic population bounds, validation roots not mediators |
| `AllowedPairCount`, `MaskedBiasSupport` | Mask1,Mask2,geometry→pair count and allowed ring-bias slots; MaskedBiasSupport→GradientSupport | Exact accounting and contraction support |
| `ForwardTape_l,t`, `AttentionProbability_l,t`, `BackwardGradient_l,t` | OrderedBatch,State_t,PositionParameterMap→LayerInput_1,t; LayerInput_l,t,State_t,Mask_l,ArchitectureRelation→ForwardTape_l,t; its content/relative scores,Mask_l→AttentionProbability_l,t; AttentionProbability_l,t,value projection→AttentionContraction_l,t; LayerInput_l,t,AttentionContraction_l,t,rowwise norm/FFN/state→LayerOutput_l,t; LayerOutput_1,t→LayerInput_2,t; LayerOutput_2,t,readout parameters→TrainingPrediction_t; TrainingPrediction_t,TrainingLabels,LossObjective→OutputLossGradient_t; ForwardTape_2,t,Mask2,OutputLossGradient_t→BackwardGradient_2,t; its upstream layer gradient,ForwardTape_1,t,Mask1→BackwardGradient_1,t; both plus embedding/readout gradients and exact GradientSupport→joint ParameterGradient_t | Time-indexed native recurrence; these existing global interfaces are not new independent mutable mediators |
| `TrainingTrajectory`, `LearnedState`, `WorkCounters` | Current parameter/moment state, gradients, optimizer→next state; fixed horizon→LearnedState; AllowedPairCount, batch, width, FFN width, layer count, actual update count→WorkCounters | Joint recurrence and measured resource counters, not a work-matched intervention |
| `Predictions`, `RawInner`, `Gram`, `OffCoeff`, `AlongCoeff`, `Y` | Same Model7 evaluation paths; EvalPanel/BasisFunctions→Gram; Gram/RawInner→signed component coefficients; Predictions/EvalTarget→Y | Same metric meanings and signed coordinates; no post-treatment conditioning |

The native expanded graph retains the historical PositionParameterMap→PositionFreedom/PositionGradientMap, PositionAdamStateShape→InitialMoments, TargetMap→TrainingLabels and TrainingTrajectory→LearnedState→Predictions arrows. Shared position mode is fixed in **this context**, not removed from the global model. The macro assigned-response graph can collapse the trajectory by its exact interface while remaining a projection of the native mechanism; it must not delete shared causes or turn structural reach statistics into observed mediators. TeacherChart→Amplitude/Angle→CoeffParallel/CoeffOff→TargetMap remains the same. Add SeedBlock→EvalPanel when panel identity is actually determined at block assignment; alternatively represent its matched independent panel draw as an explicit exogenous root. Preserve the actual data/seed provenance, not an invented dependence.

Requested single-world queries: P(OffCoeff|do(AttentionSchedule,TeacherChart)), P(AlongCoeff|do(AttentionSchedule,TeacherChart)), P(Y|do(AttentionSchedule,TeacherChart)). The concrete measurements are contrasting assigned means over the known four-cell support, not observational-density queries. Keep all causal and operational roots needed for Gram/power/residual validation, treatment identity, equivariance/reach witness, exact update/data/panel comparability, and work accounting. Compile each with the original graph and exact versioned scope, preserve An(Y∪Z), observational marginal and separate intervention surgery, graph witnesses, original and reduced ID/IDC derivations, and explicit guard/resource/validation closures. Bind every actual endpoint/guard to its real metric/unit/checkpoint and every physical allocation to one applicable compiled query. Distinguish each clock in the registry (a per-clock query or distinct clocked vertices) rather than silently making a single vertex stand for four readouts. The owner's native adapter must independently verify action labels, legal joint support and guard semantics against the exact specification and prospective record. A graph-only compiled expression is not an empirical or Lean certificate. Conditioning on learned selectivity would change the intended total response query; do not condition on it to prune a presumed bottleneck.

## 5. Estimands, predictions and interpretation

Let C_{s,t,b}(k) denote the **signed** Gram-resolved off coefficient `mixed.reverse.coefficient`, not absolute leakage, at example count k for schedule s∈{GG,LL}, chart t∈{O,N}, matched independent block b. Define at k=4096, within the same complete block:

- D_GG = C_GG,N − C_GG,O; D_LL = C_LL,N − C_LL,O.
- E_O = C_LL,O − C_GG,O; E_N = C_LL,N − C_GG,N.
- **Primary factorial interaction I = D_LL − D_GG = E_N − E_O.**

The estimand is the mean of I across independently drawn blocks in this declared task, architecture and training context (six-block sample estimate); identical chart/schedule contrasts for AlongCoeff and all own-target Y arm means at all four clocks are companion outputs. Along uses `mixed.forward.coefficient`. The original O and N response estimates, not newly fitted LL coefficients, anchor the recurrence. These are single-world assigned-arm means, not cross-world individual counterfactuals or natural mediation estimands. Pairing controls the input/initialization and evaluation draws, while the intervention deliberately changes the trained function. Consistency, valid matching, independent blocks, no interference and four-cell joint support are necessary assumptions; neither graph syntax nor ancestry establishes them. The 24 arms are not 24 independent units for I; the six blocks are. Checkpoints, tokens and contrast coordinates are not further replicates.

| Prospective explanation | Mean restriction | Distinguishing pattern |
|---|---|---|
| Portable coupled response | C(s,t)=g(t)+u(s), hence I=0 | D_GG and D_LL materially negative; common schedule shift permitted. Exact zero is a reference, not a claim of six zero differences. |
| O-selective multihop burden | I>0 and E_O<0 | Local routes suppress O response more than N; D_LL less negative. One-hop deficit and path scarcity motivate, not prove, this alternative. |
| Local cue concentration / selective amplification | I<0 | E_N<E_O, through relative N suppression and/or O gain. An initial normalization difference is structurally established, but the learned contribution is a hypothesis; E_N<0 or E_O>0 separately is diagnostic, not mandatory. |
| Open world | No numerical/sign prediction | Combined mechanisms may cancel, common shift, reversed or nonlinear response, failed competence. |

No numerical posterior, calibrated sampling distribution or confidence interval follows from prior blocks. Prior Model7 D_S≈−.078 supports a GG recurrence hypothesis, not a predicted LL effect size. Use the same previously registered practical decision margin: a strong positive/negative I requires mean >+.05/<−.05 **and** at least five of six corresponding signs. Use the same .05 and 5/6 rule for E_O or E_N if interpreting a material selective component. Recurrence of GG requires mean D_GG<−.02 and ≥5/6 negative; portable LL requires mean D_LL<−.02 and ≥5/6 negative. Smaller or mixed I is inconclusive about equivalence, although recurring negative D_LL would extend observed portability. Preserve all valid outcomes if the GG recurrence does not meet its gate. Interpret selective mechanism only when O GG along increment from its own zero-step baseline is positive, and O LL along increment from its own baseline is ≥half of O GG increment. Otherwise report an undercompetent comparison, not a failed-arm exclusion. Thresholds are prospective materiality/sign heuristics, not error-controlled tests. A sign disagreement or insufficient margin contradicts the corresponding strong directional expectation in this sample; it does not logically disprove every latent law.

All registered finite-panel Gram eigenvalues must lie in [.5,1.5] for component resolution; verify aᵀGa own-chart power and MSE decomposition independently, finite readouts, correct signed metrics, within-schedule pair initialization, matched independent evaluation and exact specification/clocks. Off-axis absolute leakage is not the signed result. If a Gram gate fails, retain raw measurements and mark its coefficient readout unsupported by the Gram contract; never redraw a panel or condition the estimand on favorable post-treatment metrics. Inspect per-layer/head ordinary forward/reverse probabilities as auxiliary scoped traces if already supplied by the existing evaluator; their support and denominator differ, and they are not a measured causal mediator.

## 6. Bounded acquisition and resource implications

Six fresh independent matched blocks × four arms (GG/O, GG/N, LL/O, LL/N), same four checkpoints. One 512-unique-orbit ordinary protected Development panel per block, shared across those four arms and disjoint from all previously audited panels and other new panels. No rotated panel, frozen intervention, GL/LG, extra teacher, optimizer, width or supplementary acquisition. Exact fresh unit/seed selection, validation and admission are owner-only steps. Retain all Model7 observations as developmental lineage, not extra units here. Do not retry successful assignments. If an actual infrastructure-only interruption loses a scientific measurement, preserve immutable attempted history and use only the separately reviewed exact-spec, one-use repair protocol for that assignment (no automatic outcome-based rerun or new independent unit).

Native leading forward arithmetic per batch is Bn[3d+L(4d²+2df)]+2B d P, P=Σ_l admitted ordered pairs per head. The four backward score/value contractions and other matrix gradients give 2× this contracted forward count in the native accounting. With B=32,n=8,d=32,L=2,f=64:

| Count | GG / arm | LL / arm |
|---|---:|---:|
| Forward MACs per update | 4,481,024 | 4,382,720 |
| Forward MACs, 128 updates | 573,571,072 | 560,988,160 |
| Backward MACs | 1,147,142,144 | 1,121,976,320 |
| Updates / training sequences / tokens | 128 / 4096 / 32768 | 128 / 4096 / 32768 |

Local support has 37.5% fewer allowed attention pairs and **2.194% fewer** total leading forward contractions. Twelve arms of each schedule imply 3,072 updates, 98,304 arm-orbit training exposures, 786,432 training tokens, 13,614,710,784 forward and 27,229,421,568 backward leading MACs, and 49,152 evaluator sequences (24×4×512). Train/eval clocks and exposure are matched, not leading MACs or measured time. The native implementation still allocates dense probability arrays and performs scalar row operations; these counts exclude scalar nonlinearities, optimizer, normalization, target construction and evaluation. No speedup, memory reduction or FLOP-matched claim follows. Proposed conservative existing host cap: worker ≤120s and evaluator ≤30s/assignment (24× each, total ≤3,600s), ≤16MiB per output; verify actual permitted envelope at admission. Repair overhead, if any, is distinct from completed scientific work.

## 7. Source readiness and gate to actual acquisition

Read-only inspection of the isolated scheduled-mask **candidate source** confirms: `trainer/src/model.rs` has static `AttentionSupport`/`AttentionSchedule`, actual Boolean mask digest, masked score/value and all four backward pair contractions, exact zero denied probabilities and bias gradients; `oracle/attention_graph.rs` defines radius-two independently, path matrices/first arrival, one-hop floor and commitment bytes; `trainer/src/optimizer.rs` checks the narrow Ring/Shared/O-N two-layer profile, schedule-aware work and versioned checkpoint identity. The private execution boundary distinguishes scheduled and dense specification formats and validates the assigned action against the actual Boolean mask; `trainer/src/tests.rs` contains independent f64 masked forward/gradient comparisons, rotation and normalization witnesses, work-counter checks, denied-bias invariance, exact checkpoint resume and cross-schedule/teacher rejection. No tests were run for this review. Importantly, the inspected private execution boundary **still gates non-dense plans to public mixed correctness / public Development evaluation**. That is the appropriate current restriction, not owner acquisition readiness; native adapter integration must be independently reviewed and verified before enabling the bounded protected scope. Do not silently relax the historical dense or frozen-operator profiles. Recheck exact final source commit, evaluator and worker identities, the full parent compilation/replay gates, native plan/hash/guard wiring and prospective forecast backup prior to any execution. This proposal is neither a registered plan nor a receipt, authority, proof or result.

## 8. What will actually evolve in the graph?

- Strong negative I, with competence and recurrence: reject a simple additive portable response at this scale under the stated practical gate; promote a schedule×teacher response family. Keep cue-concentration and optimization-route mechanisms distinct and unmeasured. Use E_O/E_N and the existing traces to decide which causal separation is worthwhile next, not to assert mediation.
- Strong positive I, with E_O<0 and competence: prioritize the multihop burden candidate, not an irreducible information-floor explanation (final reach is equal). A complementary intervention could separate support-path ordering from normalization or train at matched work, only if the actual residual discrepancy warrants it.
- Negative response in both schedules with small/mixed I: expand the supported portability domain to these two schedules and weaken explanations requiring global one-hop access. Retain native mask edges and open world; no structural zero, global invariance or equivalence claim.
- Missing recurrence or undercompetence: revise scope/learning-law candidates from the retained data. A strong common schedule cost is informative; do not choose a favorable subset or turn it into a selectively mediated result.

Only empirical evidence annotations and whole-model hypothesis adequacy evolve. Exact deterministic path/mask/accounting dependencies are checked independently; their existence is not voted away by near-zero response. Uncertain learning effects remain unknown, not zero. Query-specific graph pruning is legal only with an identification/abstraction witness and preserved context/guards, not because a node was unmeasured. Any further acquisition must earn its place from the discrepancy and the global query portfolio. GL/LG ordering, soft locality, new data laws, alternative optimizer/structure, and different sequence lengths remain legitimate options, not scheduled runs.

**Scoped source basis:** the same inquiry's `research/revision-005-candidate/OBSERVED.md`, `research/revision-006-candidate/teacher-chart-triangle/OBSERVED.md`, `GLOBAL_TRANSFORMER_CAUSAL_MODEL.md`, `research/revision-007-candidate/PROPOSAL.md`, `OBSERVED.md` (including signed-coordinate correction), `graph-tying-effect.admg`, `graph-tying-training.admg`; the public scheduled-mask candidate sources named above and the independently reviewed parent query-compiler contract. No protected source panels, raw scientific records, seed values, receipt identifiers or owner credentials were accessed or included.
