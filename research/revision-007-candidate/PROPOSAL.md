# Model 7 candidate: hard cyclic tying and transport of task coupling

This is an intervention in the [same global Transformer causal model](../revision-006-candidate/GLOBAL_TRANSFORMER_CAUSAL_MODEL.md). No new inquiry, owner panel, actual plan admission or outcome is created by this candidate. Models 0–6 remain immutable developmental evidence.

## Why an architecture query now

The [Model 6 teacher-chart triangle](../revision-006-candidate/teacher-chart-triangle/OBSERVED.md) established a material negative off-coordinate response from O to F at the same off-target demand, and from N to F at a fixed target direction. It repeated the negative O→N response seen in [Model 5](../revision-005-candidate/OBSERVED.md). Neither the ray-invariant nor degree-one increment law quantitatively matched the newly observed F response. This supports a coupled, context-dependent response law; it does not identify a latent mediator or a general response surface.

All those learning observations came from a dense architecture with an unrestricted learned absolute-position table. The O and N teachers themselves are exactly cyclic-equivariant; the relative attention scores are ring-indexed. The unconstrained position table allows an origin-dependent internal scaffold or nuisance even when the target has no preferred origin. We now ask whether hard cyclic tying preserves, weakens or reverses the previously observed task coupling. This query connects the original symmetry question to the evolved task/optimization model rather than merely repeating a chart perturbation.

## Assigned intervention and native mathematical contract

Use the identical existing teacher basis, n=8 iid standardized two-channel content, dense all-to-all attention, ring relative logits and fixed plus cue. O=(3/5,4/5), N=(1/5,sqrt(24)/5), each with population power 1 and exact stabilizer C8. The only assigned architectural change is one existing native coordinate map:

| Mode | Position table | Effective positions |
|---|---|---|
| A, Absolute | n×d unconstrained trainable rows | p_i, i=0..7 |
| S, Shared | 1×d trainable row | p/sqrt(n) for every i |

The shared row expansion is the orthonormal constant-position embedding into the ambient table. Its gradient is the sum of row gradients divided by sqrt(n). The initialization of **both** position tensors is exactly zero; all other tensor initializations are independently named, matched by name and shape, and the relative +1 cue has identical parameters. The initial function and evaluator readouts therefore match within each block, even though future admissible updates differ. AdamW does not commute with the coordinate restriction: first/second moments, componentwise division and epsilon act in different trainable coordinates. Position parameters are not weight-decayed in either arm. Consequently, this is a total effect of native hard tying, including parameter freedom and optimization geometry, not an isolated effect of mathematical symmetry at identical capacity or training dynamics.

For this profile, common active parameters=16,864; A=17,120, S=16,896 (224 fewer, 1.308%). Both have 17,568 ambient coordinates when ring scores and tied positions are expanded. Decayed matrix coordinates=16,480; nondecayed A=640/S=416; first and second optimizer moments each shrink by 224. Dense leading contraction work is equal; actual weight update/storage cost and wall clock need not be equal.

Let P_g rotate row positions, g in C8, and let T_g act on a function by T_g f(x)=P_g^{-1}f(P_g x). With shared token projections, ring logits, dense mask, row-wise normalization/MLP, shared position value and per-token readout, native real-arithmetic S obeys f(P_g x)=P_g f(x) for **every** parameter setting. Row-softmax is equivariant under simultaneous permutation of queries/keys; all other listed operations commute with row rotation. Absolute mode allows symmetry breaking but may still learn an equivariant function. An origin-dependent absolute intermediate computation could also cancel at the output, so endpoint equivariance is not a proof of absent internal scaffolding.

The Reynolds operator R=f↦(1/8)sum_g T_g f is an orthogonal projector under the invariant input law and normalized token inner product. Since h+ and h_perp are invariant in function space,

- <Rf,h_j>=<f,h_j> for both teacher coordinates;
- for the equivariant target y, ||f−y||²=||Rf−y||²+||(I−R)f||².

Thus simply projecting a fixed predictor onto the equivariant function space cannot change its **population teacher coefficients**. A change after *training* with S is not explained by removal of nonequivariant output residual alone. This is a mathematical witness, not a proof of learning advantage. A finite ordinary panel not closed under rotations need not satisfy the exact population identity; its measured coefficient is Gram-resolved, not an invariant population oracle. The source verification uses public rotation-complete fixtures and independent f64 calculations, not extra private panel rotations or post-hoc checkpoint interventions. Actual acquisition evaluates ordinary unaugmented protected panels only.

## Actual causal graph and prospective query

The native shared-state ontology is retained. The [joint assigned effect graph](graph-tying-effect.admg) extends the actual Model6 effect graph with PositionalTying, PositionParameterMap, PositionFreedom, InitialPositionState, UpdateGeometry and EquivarianceConstraint. It keeps all 23 nodes and 37 directed edges of Model6; the new graph has 29 nodes and 46 directed edges. The following added arrows denote assignment-controlled structural relations or native dependencies, **not inferred effect magnitudes**:

- PositionalTying→PositionParameterMap;
- PositionParameterMap→PositionFreedom, InitialPositionState, UpdateGeometry, EquivarianceConstraint, Predictions;
- PositionFreedom→LearnedState;
- InitialPositionState→InitialState (zero values, distinct coordinate shape);
- UpdateGeometry→LearnedState.

The constraint is a derived leaf, not a scalar causal treatment. The [native training graph](graph-tying-training.admg) refines the old PositionMode alias into PositionalTying→PositionParameterMap with explicit PositionFreedom, PositionGradientMap, PositionInitialCoordinates, PositionAdamStateShape, ActiveParameterCount and EquivarianceConstraint; map/gradient/freedom enter TrainingTrajectory and the state shape enters InitialMoments. ArchitectureRelation and MaskPolicy enter the hard symmetry certificate. Existing teacher amplitude/angle/target map, input generator, optimizer, resource counters, observations and Gram gate are retained. The executable model supplies a time-unrolled joint parameter/moment state, not independent mutable mediator nodes. No new historical observations of internal scaffolds or nuisance were invented.

At clock k=4096 distinct training sequences, denote the empirical Gram-resolved off coefficient by C_{p,t,b}(k), with positional mode p∈{A,S}, chart t∈{O,N}, independent seed block b. Define:

D_A=C_A,N−C_A,O; D_S=C_S,N−C_S,O.
E_O=C_S,O−C_A,O; E_N=C_S,N−C_A,N.
I=D_S−D_A=E_N−E_O.

Primary I compares the teacher response under the two assigned coordinate maps; E_O,E_N distinguish mechanisms underlying attenuation. D_A repeats the historical total task effect. Each quantity is computed within a complete seed block, not across unrelated arms. All four means and contrasts are also recorded for along coefficients at every checkpoint, and all four own-target MSEs. The displayed summaries describe six independent blocks; tokens/checkpoints are not replicates.

The actual assigned joint queries P(OffCoeff|do(PositionalTying,TeacherChart)), P(AlongCoeff|do(PositionalTying,TeacherChart)) and P(Y|do(PositionalTying,TeacherChart)) are supplied to the unchanged parent's graph-only identification engine. The printed estimand is finite-symbolic unchecked; it is a structural expression conditioned on the asserted graph, not a Lean or numerical proof. The empirical target joint distribution and support are exactly the four declared cells. Assignment, matching, consistency, no interference and valid independent evaluation permit the *total* paired effects in this scope. They do not identify a natural mediated effect through a hidden origin representation, arbitrary data/architecture/optimizer transport or the effect of conditioning on a post-treatment coefficient. The response graphs below are hypotheses only, not observed causal edges.

## Prospective discriminating predictions

Record the published developmental Absolute means, not new fitted outcomes: Model5 O=.158981,N=.104134,D_A=−.054847; Model6 O=.165844,N=.061904,D_A=−.103940. No numerical Shared endpoint or calibrated posterior is identified by these references. The following models make different directional mean predictions; they remain open to failure. A portable law can have a common architecture shift without an interaction.

| Hypothesis | Primary mean prediction | Distinguishing effect |
|---|---|---|
| [Portable coupling](graph-portable-response.admg) | I=0 | D_A and D_S remain materially negative |
| [Origin scaffold](graph-origin-scaffold.admg) | I>0 | E_O<0, greater loss of O response under tying |
| [Origin nuisance](graph-origin-nuisance.admg) | I>0 | E_N>0, N rescue under tying |
| Open world | unsupported | common shift, amplification I<0, mixed or no competence |

The portable response law constrains the conditional mean to an additive chart term and position-map term, m(p,t)=g(t)+u(p); the graph includes the possible CommonShift, but the absence of an interaction is the explicit functional restriction, not a d-separation theorem. The scaffold and nuisance laws admit an additional chart-dependent response term, respectively a scaffold benefit or nuisance cost, with the total sign restrictions in the table. These terms are proposed hypotheses and not separately measured mediators.

The scaffold and nuisance mechanisms need not be mutually exclusive latent causes: both could contribute. Their sign patterns are distinct prospective discriminators. No single fitted likelihood or prior model weight is justified; parent per-block qualitative signs are directional predictions, not a calibrated sampling model. I=0 is a **mean** point, not six exact zero differences. No numerical acceptance interval is fabricated for it.

Use .05 as a practical coefficient margin. A **strong directional** primary interaction requires |mean I|>.05 and at least 5/6 independent block signs in the same direction. E_O/E_N use the same material/sign description for the specific rival interpretation. A smaller or inconsistent I is unresolved, not proof of invariance. Negative D_A recurrence and negative portable D_S require mean<−.02 and at least 5/6 negative block values. Absolute recurrence is contextual, not a selection filter; all outcomes remain. For interpreting a selective mechanism, O Shared mean along increment at the endpoint must be at least half the O Absolute mean along increment from their common initialization; if O Absolute increment is itself nonpositive or the shared guard fails, selective interpretation is undercompetent, not permission to discard or retrain. All total outcomes remain present. Report zero-step match, Gram eigenvalues in [.5,1.5], exact own-chart power and MSE decomposition. Unsupported or incomplete readouts remain explicit. No arbitrary post-hoc threshold tuning, likelihood, numerical EIG, false winner or natural mediation claim.

## Frozen bounded acquisition candidate

Six new matched independent seed blocks, each four assignments A/O, A/N, S/O, S/N; no radial arm, alternate mask, extra width or rotated evaluation. Same native f32 profile as Models5/6: n8,d32,4 heads,2 layers,FFN64,Ring, plus signed-lag cue beta1.5, AdamW (.003,.9,.99,1e−8,.01), batch32,128 updates, checkpoint steps 0/8/32/128. Initialization and data seeds 3701/3702,3711/3712,3721/3722,3731/3732,3741/3742,3751/3752; separate fixed chronology stream 3761. Six distinct protected Development panels, 512 unique canonical orbits each; one panel is shared by the four arms in its independent block. Explicit exclusion of all earlier audited Development keys (public calibration 128, 004b 2048, 005 2048, 006 3072) and current panel overlap; other partitions structurally excluded. No reconstruction of old protected Discovery panels. Owner verifies historical retained source/capture commitments and private partition witness. No owner seed or raw panel visible in this proposal.

24 native assignments only, 3072 updates,98,304 arm-orbit exposures,786,432 training tokens,13,765,705,728 forward and27,531,411,456 backward leading MACs,49,152 ordinary eval sequences across checkpoints. Host bounds 120s worker+30s evaluator each, total≤2880s worker and720s evaluator; 16 MiB per output, 768 MiB combined maximum. No retry/replacement/supplemental run, preserve missing, unsupported and interrupted states. No scientific runs until exact source review, public prospective commit, private prospective record and admitted zero-outcome backups. The parent records all 18 actual Model6 prior outcomes as developmental lineage; no new weight is inferred from old receipts. Independent prospective registry and actual scoped evaluator evidence precede any outcome analysis.

This is not a new experiment schedule for the global model. The next query will be chosen from the actual interaction/discrepancies, possibly a different architectural, task or training mechanism. The remaining global variables remain registered but unmeasured.

### Executable public identification witness

The unchanged pinned finite-symbolic engine emitted UncheckedEstimand and derivations for all three joint assigned queries. Reported joint-query statuses:

- OffCoeff: UncheckedEstimand
- AlongCoeff: UncheckedEstimand
- Y: UncheckedEstimand

Raw machine graph outputs and hash identifiers are withheld in this public release. The reported conditional statuses are retained, not private receipts or observed values. These are not Lean certificates, and the continuous model and empirical protocol retain their independent validation obligations.

### Prospective correction (no outcomes)

The initial source checkpoint added a CommonShift node to the three rival response graphs but accidentally produced the malformed four-token line `arrow CommonShift SeedBlock PredictedOff`. The joint assigned-effect graph and its three ID outputs above were valid; the original owner graph-validation code checked only that graph and allowed the other graph bytes to pass through as opaque forecast contents. Publication audit caught the syntax defect **before admission or actual execution**. The prior prepared zero-outcome records remain superseded, untouched and not eligible for execution.

The exact correction restores `arrow SeedBlock PredictedOff` in each rival and keeps the separate intended arrows PositionalTying→CommonShift and CommonShift→PredictedOff. No intervention, hypothesis sign, practical threshold, causal effect query, independent unit or resource cap changes. All five graph files now pass the native asserted ADMG parser (including exact arity, valid endpoints and acyclicity) and graph identification. The owner boundary now independently executes and archives checks for **all** graph files on both preparation and restoration; invalid graph bytes fail before any new plan can proceed. The training graph uses a compact parameter-count query for this repeated validation, not a purported proof of learned numerical effects.

The additional native graph checks passed; raw stdout and its SHA256 identifiers are withheld in this public release. The declared checks are:

| Graph | Query | Status |
|---|---|---|
| Training (64 nodes / 98 arrows) | ActiveParameterCount, do(PositionalTying) | Native graph check passed |
| Portable (7 / 6) | PredictedOff, do(PositionalTying,TeacherChart) | Native graph check passed |
| Origin scaffold (9 / 10) | PredictedOff, do(PositionalTying,TeacherChart) | Native graph check passed |
| Origin nuisance (9 / 10) | PredictedOff, do(PositionalTying,TeacherChart) | Native graph check passed |

The full training graph also returned an unchecked symbolic OffCoeff estimand under the joint assignment with its raw output hash withheld. The previous assigned-effect graph’s three unchecked query statuses are unchanged. These checks are structural and establish neither the truth of rival response functions nor any measured effect.
