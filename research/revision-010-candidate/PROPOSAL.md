# Model 10 | Does the learned attention interaction survive a local-function-preserving bias completion?

**Prospective research design, same Transformer-symmetries inquiry. Source-only graph and typed query-contract implementation; no new acquisition, native protected execution, publication, or owner authority.** Grounded in the exact Model 9 observed captures and independently reconciled finite contrasts. The graph files here are unmeasured prospective revisions; the Model 9 graph and evidence remain immutable history. See [compiled query contract](COMPILED_QUERY_CONTRACT.md) for the concrete projection, field registry, and source-only checks.

## 1. Why this is the next question

Model 9 separated the schedule that forms the learned weights from the schedule that evaluates them. At 4,096 training examples, the signed reverse-template coefficient (not model accuracy or an unsigned leakage metric) gave:

| Chart | GG-trained/GG-eval | GG-trained/LL-eval | LL-trained/GG-eval | LL-trained/LL-eval | Interaction J |
|---|---:|---:|---:|---:|---:|
| O | .162679650 | .146781985 | .187782154 | .258953572 | +.087069084 |
| N | .131121131 | .119195394 | .188951463 | .253592542 | +.076566816 |

Here G is all-pairs attention in both layers; L is the circular radius-two window in both layers, over the same eight positions. `J=(C_LL−C_LG)−(C_GL−C_GG)`. Both J values exceeded the preregistered .05 margin, with all six original matched blocks positive in each teacher chart. The paired MSE interaction was negative in all blocks for both charts, demonstrating that the coupling appears in own-target loss as well as a signed projection. The initial-corrected symmetric dominance contrast Q was −.048802989 for O (gate not passed) and −.077558889 for N (material negative, six of six). This evidence is an actual controlled stored-state interaction, not a population law or a natural mediated effect.

A strong causal formation fact already survives the ambiguity addressed here: `L_L=C_LL−C_GL=+.112171587/+ .134397148` (O/N), all six positive and material in both. Both operators in `L_L` exclude the local-trained dormant offsets, so their hypothetical completion when opening to G cannot explain that same-support formation contrast away. But the numerical size of J and Q depends in part on `C_LG`, the globally opened locally trained function, and that response depends on a choice the local function itself never constrains.

The native LL source has active ring offsets `A={0,1,2,6,7}` and dormant offsets `D={3,4,5}` in every head/layer. D never participates in the ordinary local softmax, has zero gradient/moments and no decoupled bias decay. Its stored initialized raw f32 value stays `0xbf07c3b6`, with actual effective rounded f32 logit coordinate `0xbe3fffff ≈ −.1874999850988388`. The LL function is invariant to arbitrary changes of D. The GG function is not. Hence **opening full attention asks a question about a particular completion of an otherwise undetermined part of the local function.** Model 9 intentionally measured the literal stored-state completion; we must not reinterpret it as a completion-independent effect.

This is the best bounded next question because it targets a definite causal ambiguity in the newly observed mechanism, preserves the local function exactly, and requires no new training. The subsequent broader question of layer order (GL versus LG training under matched path counts and costs) remains compelling. It would be less interpretable if we first changed additional training mechanisms without addressing this explicit completion policy. Model 10 is not a request to test an arbitrary suite of dormant offsets or a static attention grid.

## 2. Intervention: complete only the unobserved effective logit coordinates

### Exact native policy

For each original LL-trained source, checkpoint k, layer ℓ and head h, define

- `b_i(k)` as the f64 promotion of the **actual native f32** effective relative-bias coordinate `raw_i(k)*scale_i`, where scale is the same native f32 `1/sqrt(8_f32)` used by production ring attention;
- `d_hℓ(k) = mean_A b_i(k) − mean_A b_i(0)`, summing `[0,1,2,6,7]` in the same fixed f64 order as `Training::frozen_support_state_witness` and dividing by 5;
- `NativeD`: use the ordinary effective coordinates exactly as stored;
- `AnchorD`: leave every effective coordinate in A and every non-bias weight unchanged; for each `i∈D` use `f32_RNE(f64(b_i(0)) + d_hℓ(k))` as the **effective bias contribution** consumed by the ordinary native `score + bias` logit addition.

The actual native intervention is on a named evaluation-only effective-logit slice after the raw×scale operation. It is not a write to the checkpoint's raw parameter tensor, not a reconstruction of a new raw coordinate via division, not an edit of Adam state, not a new training schedule, and not an extra layer. The policy is a deterministic intervention on the evaluator's bias-coordinate map: choose the mapping, not a free numeric intervention unrelated to the stored state. The conversion rounds exactly once to native f32; record and validate the actual resulting bits. All original dormant bits and zero moments must remain conserved in the source. If d=0 the effective bit pattern must remain identical. Check the same native d and initial effective bits as Model 9; reject numerical or shape drift. No clipping, fitting or tunable strength parameter.

For the ordinary LL evaluator the anchored D coordinates are never admitted; therefore this intervention must be **exactly observationally invisible in the LL forward**. In the GG evaluator it changes only those dormant effective coordinate contributions that the opened support now reads. The ordinary content score, masks, dot product, f32 summation/normalization, value contraction, subsequent layer, readout and target computation are unchanged. Implementation, if later approved, should expose a closed, evaluator-only policy at the existing `trainer/src/model.rs::attention` effective bias read under `forward_inner` with support override; the native branch remains byte-identical. Do not combine with routing or old score-displacement controllers. `effective_relative_bias`, the scoped `FrozenSupport` forward and `trainer/src/evaluation.rs::frozen_support_panel_checked` establish the relevant existing semantics. Both native and anchor policies must run under the same dedicated reviewed evaluator executable and job authority.

### Why this particular representative?

Within A the local function cares about differences of relative biases; a common active-group change may be unidentifiable as a local function and a D completion has no local effect at all. The original D values supply a fixed reference at t0. In exact real arithmetic `AnchorD` preserves the initial mean A−D logit gap as the active mean evolves. It is a single explicit gauge-completion convention, not a claim that the initial gap is physically privileged or that it uniquely recovers the true global function. All finite-native rounding is intentional and auditable. This specific convention isolates sensitivity to measured active mean displacement rather than arbitrarily choosing an enormous score offset.

Observed Model 9 d at the endpoint (LL only):

| Chart | Mean over original block/head/layer means | Paired block SD | Negative block means | Maximum absolute layer/head/block shift |
|---|---:|---:|---:|---:|
| O | −.009056179 | .003166752 | 6/6 | .029484863 |
| N | −.014266523 | .005914921 | 6/6 | .052880395 |

Some individual head shifts are positive, so even the sign of the global model's response is not a deterministic consequence of aggregate negative drift. At a *fixed layer input*, write p_D for the native GG softmax mass on D. If d is an exact common real-logit increment on D, the anchored mass is

`p'_D = exp(d) p_D / (1 − p_D + exp(d)p_D)`.

The odds ratio is `exp(d)` and the TV change for the same row is `|p'_D−p_D| ≤ tanh(|d|/4)`. For comparison, the largest observed `|d|=.052880395` gives a bound about `.013219329` under the exact-real fixed-input law. Actual rounded effective increments replace d in the arithmetic. This result is **not** a bound on the final two-layer prediction or signed coefficient: the modified first-layer attention may change the next layer's representation and logits, and later nonlinear operations/readout may amplify, attenuate or reverse the response. A first-layer synthetic oracle can verify the exact-real relation and the native approximation without an additional owner forward or a spurious final-response prediction.

## 3. Physical acquisition and exact guards (not authorized)

Use only the **12 original LL-trained Model 8 captures already evaluated in Model 9**, six original matched blocks × O/N, with the original 512-row Development panels, same checkpoints k=0,8,32,128 (0,256,1,024,4,096 exposed training examples), same shape/teacher/label semantics, and same source state bytes. Keep all four original clocks rather than changing the scope to a cherry-picked snapshot. The G-trained Model 9 cells remain already measured, immutable basis evidence; they do not need another acquisition. No new independent unit, new seed, new training stream, or new panel is requested.

For each source checkpoint run exactly three evaluator forwards over the original panel:

1. GG under NativeD, the exact old `C_LG` replay and counterpart for the primary pair;
2. GG under AnchorD, the newly requested controlled response;
3. LL under AnchorD, an actual **validation witness**, not another arm: compare its full canonical MixedReadout bytes and current pointwise predicted-bit digest against exact archived Model 9 native LL and the original Model 8 retained diagonal scoring record.

The new GG NativeD replay must also match both the canonical native MixedReadout and actual pointwise predicted-bit digest from Model 9 at every clock. These are replay checks against existing, exact prior packet bytes. Do not invent an archive of original M8 pointwise predictions; M9 supplies the actual pointwise digest. The LL AnchorD witness avoids a fourth forward while still reproducing the exact native LL semantics. It proves parity of this actual controlled computation, not a new independent LL response. At t0 additionally check the anchored GG full scoring bytes and digest equal NativeD, and that no dormant-coordinate effective bits changed; anchored/native policy order must not affect any output.

Native input and receipt bind exact historical original Model 8 Plan/receipt/TrainOutput/checkpoint sources, the completed Model 9 same-panel derived record/receipt, both actual prior operator readouts and their pointwise witness digests, the exact original evaluator panel commitment, native evaluator/policy identity and admitted new plan. Archived Model 9 derived measurements are comparison evidence, **never new trainable checkpoint sources**. The protected core remains immutable; a separate post-admission launch envelope binds fresh one-use authority, new plan digest and exact prior state/receipt references. The trusted owner must separately review source and executable, no automatic launch or retry after preparation.

Mandatory measured guards:

- exact source LL2/Ring/Shared profile, width32/head4/layer2/length8/inner64, original teacher O/N and original panel digest/ordered rows, exact selected checkpoint clocks, original plan and state fingerprints and source moment/dormant constraints;
- immutable source-state/checkpoint encoding before/after, no changed non-bias/active-coordinate bytes, completion applied only at D using exactly recomputed d and rounded effective anchor bits; typed native operator identity, no arbitrary bias array accepted;
- actual GG NativeD canonical readout + pointwise digest equals retained Model 9 GG; actual LL AnchorD canonical readout + pointwise digest equals retained M9 LL and old Model 8 original LL scorer bytes; exact t0 anchored/native parity and no unexpected change with reversed operator order in public synthetic fixtures;
- independently verified actual GG full and LL circular mask predicates; actual LL anchored denied slots +0 f32 bit witness and finite normalized admitted probability/outputs; exact same finite Gram, target moments and panel identity under all three forwards;
- Gram eigenvalue gate `[.5,1.5]`; signed off/along fit, normal equations, raw moments, own-target MSE and template-error/residual decomposition checked independently as before. Finite but poor predictions are valid, not failures to censor. All four clocks in each physical result, no extra unregistered measurements required. Completion-LL parity and t0 parity are required integrity witnesses; they are not forecast credits or empirical findings of H=0 outside their specific scope.
- actual resource counters, no training or backward work; original source work remains an historical record. Prospective per-evaluator process ceilings remain 30 seconds, 16 MiB output, 64 KiB diagnostics, with exact capture/reconciliation as in Model 9 and independently reviewed new evaluator and envelope. They are bounds, not a grant. No scientific value fabricated after an interrupted or unsupported capture; stop or exact reviewed operational repair only if allowed by the typed policy. All six original matched blocks must support a chart's reported gate; do not pool O/N into twelve independent units.

### Exact leading work

For one panel/clock the native per-sequence leading forward MACs are 140,032 (GG) or 136,960 (LL), unchanged by the evaluator-only effective slice replacement. Actual overhead for computing/validating the completion policy is recorded separately from these predefined multiply-accumulate counts. No latency guarantee is inferred from historical receipts.

| Category | Proposed exact count |
|---|---:|
| Original source assignments | 12 (six original blocks × two charts) |
| Physical evaluator captures | 12, each all four original clocks |
| Source-checkpoint coordinates | 48 |
| GG NativeD replay rows | 24,576 |
| GG AnchorD rows | 24,576 (6,144 t0 parity; 18,432 nonzero-clock planned contrasts) |
| LL AnchorD witness rows | 24,576 |
| Total sequence forwards | 73,728 |
| Total original sequence tokens forwarded | 589,824 |
| Leading GG native MACs | 3,441,426,432 |
| Leading GG anchor MACs | 3,441,426,432 |
| Leading LL anchor MACs | 3,365,928,960 |
| Total leading forward MACs | 10,248,781,824 |
| Actual LL denied +0 slots to check | 4,718,592 (`48×98,304`) |
| Training updates, backward MACs, new independent units | 0 / 0 / 0 |

Thus the only newly requested response is the anchored GG computation; deliberate native GG and LL reproduction witnesses are charged fully but not counted as new samples or successes. The t0 anchored comparison is exact verification, not new substantive empirical evidence. A public synthetic fixture may run during future readiness review (separately accounted), never substitute for the protected evidence.

## 4. Queries, forecasts and what decisions follow

Let `C_LG^a(b,z,k)` and `C_LG^n(b,z,k)` be the actual same-state/panel GG scores under AnchorD and NativeD. The primary controlled effect is

`H_z(b,k) = C_LG^a(b,z,k) − C_LG^n(b,z,k)`.

Register the three physical coordinates native, anchor and signed difference for off, along and MSE, at all four clocks, separately by chart: `2 charts × 4 clocks × 3 metrics × 3 coordinates = 72` contrast summaries, 432 block values. Each has the six original block coordinates. Register none of the LL parity/replay validation measurements as additional response contrast samples. Actual new forecast restrictions apply only to the 12 endpoint signed-off H block/chart coordinates. The along/MSE responses are companion diagnostics for meaning and competence, not extra forecast successes. At t0 exactly H=0 is a guard, not a forecast target.

The existing Model 9 finite matrix and the newly measured H can be composed by exact paired identities without estimating missing independent cells:

- `V_L^a = V_L^n − H`, `L_G^a = L_G^n + H`;
- `J^a = J^n − H`, `Q^a = Q^n − H`, since `H(0)=0`;
- `V_G, L_L, E=C_LL−C_GG` unchanged; by construction `C_LL` (LL-eval on anchor) is exactly equal to its retained value. The original same-local formation contrast therefore remains intact irrespective of H.

These are exact real-algebra identities, not a mediation decomposition or an inference about the unobserved natural state. In binary64 implement signed difference in the registered order, retain bit equality where exact arithmetic order matches, and audit alternate algebra to the established numeric tolerance rather than assume associative floating-point arithmetic. The historical matrix must be bound to exact Model 9 records before preparation. Direct H is the actual new causal response; `J^a,Q^a` are prereviewed deterministic cross-epoch functionals of actual old and new measurements, not new independent responses or fake extra rows. The exact same b,z,k, original source/panel/clock, metric semantics and original operator must join. Reconstruct them independently from raw immutable evidence and reconcile the formula. Parent's existing v2 operator-pair arithmetic covers H itself; no pretend generic cross-epoch expression support (see §6).

### Falsifiable alternatives, not calibrated beliefs

The observed negative mean drift and positive J motivate a hypothesis that the anchored opening moves the GG response toward the ordinary LL response. But a uniform bias change has nontrivial effects on Q/K/V attention and two-layer dynamics; there is no mathematically justified numerical prediction for H. Freeze a narrow set of strict per-block **regions** with exact prior basis rather than invented distributions:

| Restriction | Endpoint H forecast, each of six original blocks and each chart | Interpretation |
|---|---|---|
| `completion_relief` | `H>0` | Anchor raises the GG-open off coefficient, reducing J and Q. |
| `completion_amplification` | `H<0` | Anchor lowers GG-open off coefficient, increasing J and Q. |
| `margin_retained_blockwise` | `H < J^n_b − .05` | In that particular block, anchored J still exceeds the old practical margin. |
| `margin_eroded_blockwise` | `H > J^n_b − .05` | In that block anchored J falls below the old practical margin. |
| `open` | no asserted region | retain ability to revise the response law. |

The first two ask direction; the third/fourth ask a blockwise practical-margin threshold. They can overlap across dimensions and are not posterior competitors on one exclusive space. The threshold is *prospective from old observed J*, not a predicted new effect magnitude. For each block compute it from exact archived Model 9 binary64 J with the frozen `.05` value, not rounded Markdown tables; bind all 24 completed old Model 9 outcome packet digests and all 24 original Model 8 outcome packet digests as historical basis (only 12 LL original assignments are new physical sources) (parent already supports completed ancestor derived forecasts). Equality at a strict interval boundary is not a hit. Freeze all keys before any new evaluator outcome; four restricted families each have 12 asserted keys and 420 explicitly unsupported keys, open has all 432 unsupported (2,160 total family/key coordinates). No guessed probabilities, likelihoods, variance distributions or independently weighted graph edges.

The blockwise margin forecasts are deliberately distinct from the **original scientific gate**. They are stronger/different conditions and must not be conflated with a sign tally or aggregate result. The actual adjudication of robustness is the original preregistered practical rule on the new `J^a` separately in O/N: mean >+.05 and at least five of the six strict signs positive. For the finite mean, material retention requires mean H < `mean J^n−.05` (and the separate ≥5/6 sign test), whose known surplus is only `.037069084` O and `.026566816` N. For Q use the same original negative/positive mean and sign gates on `Q^a`; material negative dominance under N is lost on the mean criterion if mean H is ≤ roughly `−.027558889`, with the sign gate separately checked. O was already short of its negative Q gate. Report all paired values, means, sample SD and sign counts; do not change the threshold once H is observed.

A blanket `|H|<.05` rule is **not an equivalence or robustness criterion**. Even an H less than .05 can materially alter J's conclusion because the surplus margins are smaller. Report whether H itself meets the existing ±.05 and ≥5/6 criteria as secondary descriptive magnitude; a nonmaterial H says no such positive/negative gate was met, not that H is zero or negligible. A more rigorous equivalence claim would need a separate justified equivalence margin, uncertainty procedure and independent validation, none implied here.

| Result | Scope-appropriate next model revision |
|---|---|
| J^a retains positive material gate in both charts | Stored-state training/eval support interaction is also robust to **this particular anchored completion**. Register supported conditional response along `BiasCompletionPolicy` and `TrainingMaskSchedule`; keep open other completion policies. Proceed to the stronger layer/path question if desired. |
| J^a loses a gate for either chart | The original immutable stored-state result remains true; the larger claim about local learned function vs global support is completion-sensitive in that chart. Register the observed controlled completion link and preserve L_L formation effect. Distinguish genuine learning from gauge-dependent opened behavior. No general equivalence claim. |
| H opposite direction or chart/clock-dependent | Retain measured conditional law and unresolved mechanism. Use actual response and diagnostic significance, not an arbitrary additional gauge sweep, to choose the next question. |
| A guard fails or fewer than six supported original matched units in a chart | No six-block adjudication for that chart. Preserve actual supported evidence and operational distinction; repair only under an exact reviewed rule. |

### Broader follow-on worth pursuing, conditionally

If the interaction survives the above controlled sensitivity (or the causal graph incorporates any material sensitivity), test whether **where** local/global support is placed during training causes a new response beyond mere final reach or total admitted pair counts: GL versus LG. On length eight, G is the all-one adjacency and circular L has five ones per row/column, so `GL=LG=5G`, and both schedules admit `64+40=104` pairs per head summed over the two layers. They have full final reach and matched leading pairwise work yet different first-arrival and intermediate learning. Because softmax, residuals, nonlinear FFN and gradient flows are not linear adjacency multiplication, this is a genuine causal question about order and formation. It requires fresh matched original training blocks and additional native schedule validation. It is not authorized by the current prospective design; no new seeds/grid merely because the user likes attention examples. Model 10 is the focused prerequisite because completion sensitivity changes how such a later common-evaluator comparison should be interpreted.

## 5. Faithful graph refinement, within the existing global inquiry

Model 9 actual native expanded stencil is `graph-model9-native-stencil.admg` in the already-published Model 9 source, 146 vertices/295 arrows, SHA `b58fa095941300faeffa89a3a355d16211ae2f3e48088d7dfd44059de63b28c1`. The candidate accompanying file `graph-model10-native-stencil-candidate.admg` is a literal revision of that graph (160 vertices/357 arrows, SHA `373e4c733909f1b2c2fb461d2b35f31dd5411dc27a693165e43424d2d599ed39`), with exact delta in `NATIVE_GRAPH_DELTA.txt`. Topological acyclicity and vertex/edge integrity checked. No prior training mechanism or observation is removed: five obsolete short computational/diagnostic arrows are replaced by explicit deterministic maps and scoped validation edges. The companion same-source paired graph is derived from the exact Model 9 paired macro (91/181, SHA `3f25d5919b9f5107495b024ecba3143eaee8325e6676a3e9ddf85de42fe06d55`) and expands to 124/331, SHA `0eddfcf8b02bef3bc9ed4222206e514976ea0f35d78af0a8370ebc139be05ec1`. This candidate also passes acyclicity and verifies that each raw paired outcome descends precisely its own fixed policy branch, not the other, while H descends both. The exact graph macros are preserved; the source-only adapter produces bounded compiler projections and has passed graph-only public compatibility checks, not admission or empirical identification. Neither graph has been admitted into an acquisition.

The essential physical delta is not a fictional arrow from a bias diagnostic directly to loss. Use actual named variables:

| Variable / map | Physical meaning and parents | Scope |
|---|---|---|
| `DormantLagSet` | Inactive signed ring relative-bias slots from `TrainingBiasPartition` | LL source only; GG doesn't have this D definition |
| `RawToEffectiveRelativeBiasScale` | Scale from `RingGeometry, ArchitectureRelation`, actual native f32 factor | deterministic, no learnable new parameter |
| `ActiveBiasMeanShiftAtClock` | f64 diagnostic quantity computed from `InitialRelativeBias, StoredRelativeBias, TrainingBiasPartition, RawToEffectiveRelativeBiasScale`; `BiasDriftDiagnostic` is a readout child | known native map; measured value may vary by head/layer/clock |
| `BiasCompletionPolicy` | fixed evaluator-side policy intervention NativeD/AnchorD | distinct from source training schedule and physical mask |
| `EffectiveRelativeBiasAtEval1/2` | deterministic policy map consuming original stored/initial relative-bias state, scale, d and D. Replaces direct `StoredRelativeBias→EvalForwardTape1/2` arrows with refined maps | only these evaluation tensors are modified; training graph and stored state unchanged |
| `FrozenCheckpointClock` | actual selected original checkpoint, distinct from total requested training updates; parent of selected learned-state/capture bindings | 0/8/32/128 only |
| `PriorDerivedReceiptReference`, `HistoricalModel9RecordBinding`, `PanelReusePolicy`, `PanelReuseLineageWitness` | exact prior artifact/capture and same source/panel/clock lineage, consumed in admissibility | typed provenance/validation, not causes of numerical prediction |
| `CompletionOverlayWitness`, `CompletionScopeWitness`, `CompletionReplayWitness` | measured or verified exact overlay, state/source profile and branch-specific parity | guards, not new causal estimands |

The relevant causal subgraph contains the full upstream `TrainingTrajectory, FrozenWeights, FrozenNonBiasWeights, StoredRelativeBias` and `EvalLayerInput1/2, EvaluationMask1/2, EvalForwardTape1/2, EvalAttentionProbability1/2, EvalAttentionContraction1/2, EvalLayerOutput1/2`, with the effective bias maps joined into each corresponding tape. `EvalPanel, BasisFunctions, Gram, Predictions, RawInner, OffCoeff, AlongCoeff, Y, TemplateError, TemplateResidual` keep their actual meaning. `BiasDriftDiagnostic` is not promoted to causal mediator merely because d was measured; `ActiveBiasMeanShiftAtClock` is the predeclared deterministic input to the policy map. The original Model 9 native policy is the exact NativeD slice. Support and training state paths stay distinct; do not transform a provenance guard into a conditioning variable for statistical causal identification.

Paired query context: inherit `TrainingMaskSchedule=LL2` and original `TeacherChart=O/N`, with same exact original state/panel. `BiasCompletionPolicyPair→BiasCompletionPolicyNative,BiasCompletionPolicyAnchor` (fixed, unmeasured branches, not a pair of simultaneously randomized actions); both branch effective bias maps act on one fixed GG physical support. `ForwardEvalGGNative` and `ForwardEvalGGAnchor` supply separate `OffCoeffGGNative/Anchor`, `AlongCoeffGGNative/Anchor`, `YGGNative/Anchor`; `CompletionOffChange`, `CompletionAlongChange`, `CompletionMSEChange` descend both and bind actual signed arithmetic. `ForwardEvalLLAnchor` with the same anchored map but fixed LL support supplies an actual validation-only witness connected to `AnchoredLLParityWitness`; `NativeGGReplayWitness` and `AnchorT0ParityWitness` are explicit integrity guards against exact prior operator records. `EvalForwardWorkGGNative, EvalForwardWorkGGAnchor, EvalForwardWorkLLAnchor, EvalTotalForwardWork, EvalSequenceCount` are real work roots. The t0 guard is bound at actual clock 0, not relabeled as an independent measurement at every endpoint; a later compiler context can include a typed original-clock guard. No claimed new independence or edge probability from the prospective graph.

A separate cross-epoch arithmetic certificate, not a new causal edge inserted into the generative graph, binds `HistoricalJ`, `HistoricalQ` and `H` to the exact joined `J^a,Q^a` response. Historical artifact references are immutable bases, not causes of the network's numerical predictions. Model 9's old graph/scope and all its evidence stay as registered history. The graph compiler may derive a narrower required ancestor/guard/resource projection, but must preserve semantics and never mark the anchor branch as observed before a valid capture.

## 6. Parent compiler, custody and semantic extension needed

At proposal time the reviewed private research framework (source and private version identifiers withheld in this public mirror) already had compiled derived v2 paired operators, original ordinary-source ancestry/clock/checkpoint/raw evaluation bindings, fixed branch support, exact same-quantity signed differences, and ancestor forecast-basis checks. Its existing logic is suitable for the NativeD/AnchorD **GG response pair**, with the anchored LL reproduction as a measured guard and explicitly charged work. It allows forecasting from exact completed ancestor derived receipts as well as ordinary receipts. It does **not** currently permit a second derived use of the identical original panel: the review inserts `(domain,panel)→draft` and refuses already reserved panels. It also does not already score arbitrary historical cross-epoch joined functionals merely because H can be computed. Pretending the new operator is a new panel, changing commitments, generalizing v2 reuse, or using the prior derived outcome as a trainable source would break the provenance boundary.

A narrow, typed continuation profile is unavoidable for this exact same-panel query. The minimal proposed extension is a versioned compiled-derived continuation envelope/variant with an explicit `SameOriginalPanelContinuation` relation, *not* an unlocked override flag on v1/v2. Preserve all existing v1/v2 encodings/replay and their rejection of reused panels. Cache verified immutable continuation-study views only after full typed compilation validation and recheck actual prior use/receipts at fresh review/plan/capture append; a cache entry cannot confer reuse permission or authority. Keep export/replay/restore byte-compatible and fail closed across version downgrades. Do not implement generic cross-epoch functional language just for this one experiment.

For each new assignment require a complete, verified chain: immediate terminal compiled-derived predecessor Model 9 → exact prior same-unit/same-arm completed derived plan/outcome/ref + raw frozen output digest → exact original ordinary Model 8 study/plan/completed outcome + full original clock/checkpoint byte digest list + original raw evaluation digest. Match new study's original source action tuple, original unit, chart, original panel reservation and physical panel commitment to all of those. New source outcome remains the ordinary original; the prior derived outcome is an evidence/permission reference only. Require reviewed nonidentical evaluator policy semantics, exact scope and new assignment identity. Refuse missing/nonterminal/unsupported old result, ambiguous unit/arm, source/clock/label/panel mismatch, same prior operator-policy replay masquerading as a fresh query, duplicate source within scope, and unreviewed descendants or generic reuse by callers. Preserve initial reservation map immutably and append a separate typed panel-use history for the authorized new study/policy. Link every use to the prior reserved scope/outcome and record dependent reuse/zero additional independent units; do not overwrite the old reservation. This is a new reviewed question on previously observed Development evidence, not held-out validation.

Within this profile keep paired raw metric kind/unit and exact signed H difference registry as in v2. Both `NativeD`/`AnchorD` branches under GG must be fixed distinct policy declarations; same-clock raw endpoints descend only their own branch; H descends both. Anchored LL reproduction is an actual measured guard outside the primary raw pair, not a third experimental action. Parent should independently recompile query graph reports and validate exact inherited source/measurement/guard/resource bindings. Historical J/Q composition can remain a separately audited, prospective finite arithmetic certificate referencing all actual old Model 9 raw outcomes and new H, without promoting old cells to new capture rows or inventing a generic cross-epoch artifact API. If the framework later registers general historical functional joins, they need typed coordinate/clock/unit/logical-quantity, exact artifact identity, same original unit/panel/source correspondence, algebra and explicit non-new-evidence semantics. This is a separate capability decision.

Trusted native owner scope must restore prior source and exact Model 9 capture provenance, confirm same sealed (Development, not holdout) panel, then create new protected evaluator-only core and post-admission launch. Bind old visibility/exclusion/consumed-grant history and exact terminal predecessor; review prospect/plan/binary/receipt identity; one fresh consumed authority per 12 original source assignments; exact immutable raw prefix and receipt, durable local pending backup before single parent import, reconcile capture/import after interruption without resuming an already consumed grant. No worker, native mutable model or checkpoint serialization under AnchorD. Revalidate actual guard values and lineage/forecast prior to transport and reporting. Synthetic adversarial tests should verify wrong prior outcome, wrong panel, source relabel, duplicate use, wrong policy/clock/metric, malformed guard, t0 corruption, altered raw bias/nonbias bytes, bad replay digest, wrong grant, unsupported/partial receipt, and v1/v2 anti-downgrade. The terminal Model 9 ledger and its observed report must remain intact. No owner preparation or admission should occur until reviewed source-only readiness, explicit reviewed owner authority and protected route have passed their exact gates.

## 7. A useful formal certificate, rather than a proof-shaped label

The query is an actual controlled downstream functional intervention, not inference of counterfactuals from observational support. Denote the immutable source state S_k, its initial state I, original jointly generated panel P, original block U, original chart Z and source training T fixed to LL. Define the two evaluator policies `B_n(S_k,I)=stored effective bias` and `B_a(S_k,I)=anchored effective bias`; `F_e` is the deterministic native-response operator for fixed physical support E=e. The SCM under intervention on the policy map is

`C = F_E(S_k,P,Z,B_policy(S_k,I))`,

`P(C | do(T=L),do(Z=z),do(E=e),do(Policy=π)) = ∫ δ_{F_e(s,p,z,B_π(s,i))} dP(s,i,p | do(T=L),do(Z=z))`.

The truncation/action-deletion premise is structural: evaluation policy and mask act downstream of original state and panel and cannot change their joint law. Preserve the joint distribution (same block influences initialization/data/panel); no assumption of independence or population transport. On the finite original six U values with equal weight, both policies evaluated on each actual S/I/P supply the control contrast exactly. No hidden extrapolation of unevaluated inputs; no independence from same-panel reuse. Symbolic graph relevance alone is not observational do-calculus identification. Prior stored completion evidence cannot identify H without the new controlled policy measurement.

A worthwhile Lean certificate (prospective, not implemented) has narrowly falsifiable semantic obligations:

1. **Mask extensionality:** if the pair of effective-bias maps agree on every admitted coordinate, and all other deterministic layer operations agree, the LL attention forward and full network prediction agree by layer induction. Replacing D alone is therefore locally function-preserving. With native guarded bit semantics, actual LL reproduction verifies this exact scope; the theorem over the ideal real softmax cannot substitute for measured machine parity. At t0 d=0 and the policies' effective bits must agree.
2. **Policy and finite support:** typed functions `state : Block→Chart→Clock→State`, `initial`, `panel`, pure `effective_bias`, `eval`, `policy`, with immutable source/panel arguments and verified complete paired readouts. Define `H` as difference of exact two deterministic controlled maps under fixed GG; the finite-support theorem equates the six original-block response average to the mean of the six matched differences, conditional on authenticated coverage. This is the meaningful interventional identification claim under stated scope, not a population theorem.
3. **Sensitivity identities:** prove `J^a=J^n−H`, `Q^a=Q^n−H` using t0 equality and LL invariance, and preservation of `L_L`/E. Prove single-row real softmax odds/TV bound for fixed layer input. Record exact arithmetic assumptions, order and native roundoff checks; no proof that a layer bound implies small H or a universal architecture mechanism. A constructive pair of abstract SCMs can retain identical LL outputs and original diagonal observations but different cross-open D mappings, establishing that completion-robustness was not identified by the previous data alone.

No theorem fabricates an effect magnitude, validates a captured result by logical syntax, or offers a likelihood for the open mechanism family. The anticipated useful evidence certificate would read:

`⟨Model10: explicit evaluator BiasCompletionPolicy and effective per-layer relative bias maps; do(policy=AnchorD) versus NativeD on same LL source with GG physical mask; H and historical-composed J^a,Q^a; [actual completed six-block results, guards, exact metric/threshold and scope]⟩ → [statement learned about robustness or sensitivity to this specific completion].`

The bracketed evidence and conclusion are intentionally unfilled. There is no Model 10 scientific result yet. This is a scoped, exact next query in the same evolving global causal model, not a preplanned new inquiry or permission to train another family of models.
