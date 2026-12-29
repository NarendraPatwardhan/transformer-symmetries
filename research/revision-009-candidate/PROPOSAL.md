# Model 9 | Separate learned state from the mask used to observe it

**Prospective graph revision of the same Transformer-symmetries inquiry. No new measurement, training, owner admission or acquisition has occurred.** Source reviewed: the original Model 8 inquiry source, including the Model 6 global registry and Models 7–8 native graphs; Model 8 public observed report `66bfaf88f6422bb70246b8f7cc83b059b912601e`. The Model 8 results below were already observed and independently reconciled; nothing printed as a Model 9 result is inferred or imputed. No raw owner data was accessed in preparing this proposal.

## 1. Why the global model must change

Model 8 changed the circular attention support during training **and** during evaluation. Both parameterizations retained the same hard cyclic symmetry, had full two-hop reach at length eight, and used the same target basis, cue, Shared position map, data/optimizer policies and exposure horizon. The local support changed the observed signed off-coordinate by +.096273922 on teacher O and +.122471411 on N, positive in all six matched blocks. However, the intended negative teacher-chart recurrence failed in both supports; the interaction +.026197490 was below the .05 materiality margin. The O along-learning guard passed. The previous strong negative recurrence in Model 7 cannot be promoted to a universal transport law.

The native graph shows why the new discrepancy cannot yet be explained. `AttentionSchedule` drives the layer masks consumed in every optimization update. It also drives the ordinary forward used to measure a frozen state. The masks thus have two physically different causal paths to the measured response: one through the formation of the learned weights and one through their use by a particular evaluation operator. Both paths are plausible in the observed scope. A local mask changes probability normalization even with identical weights; it also changes the actual gradients and therefore the training trajectory. The new effect was already positive at 256 and 1,024 examples but much larger at 4,096. Neither this clock dependence nor the attention selectivity readout distinguishes those paths.

**Question:** is the larger signed off-coordinate principally a property of the learned state that local training forms, a property of evaluating a fixed state under local support, or their interaction? A direct frozen-state intervention now answers this far more economically than another retraining ablation. The same separation generalizes in the global registry to alternative inference masks, precision, position handling, quantization, caching or readout policies, but none of those other interventions is acquired or implied here.

## 2. A single global model: typed graph amendment

Maintain the original Model 6 global registry, including task/law/group action, architecture, parameter initialization, data/optimizer/objective, indexed training state, inference policy, structural views, numerical measurement and research revision. Model 9 does not replace Models 0–8 or create a separate inquiry. It refines the previously fused schedule declaration for every future context where the schedule can be changed at inference.

| Current native relation | Refined relation or mechanism | Status |
|---|---|---|
| `AttentionSchedule→LayerSupport1,LayerSupport2` | `TrainingMaskSchedule→TrainingLayerSupport1,TrainingLayerSupport2→TrainingMask1,TrainingMask2`; `EvaluationMaskSchedule→EvaluationLayerSupport1,EvaluationLayerSupport2→EvaluationMask1,EvaluationMask2` | Atomic independent interface declarations where feasible; exact masks derived from ring geometry and typed support. |
| `Mask_l→ForwardTape_l, AttentionProbability_l, BackwardGradient_l` | Train mask retains every existing tape/gradient/support dependency; `TrainingMaskedBiasSupport→TrainingGradientSupport→ParameterGradient`; schedule affects indexed `State_t→State_next` with optimizer/data/objective. | Exact native training mechanism, not fitted empirical edge. |
| Structural support products were single quantities | Separate training and evaluation `AllowedPairCount`, `ReachableSites`, `FirstArrival`, `AttentionPathMultiplicity`, `EquivarianceConstraint`, `OneHopInformationFloor` and `FinalInformationFloor`. | Exact structural constraints conditional on mask, group, task/input law. Not scalar causes of training loss merely because report computes them. |
| `LearnedState→Predictions`, `Mask1,Mask2→Predictions` | `LearnedState_k→FrozenWeights_k→(FrozenNonBiasWeights_k,StoredRelativeBias_k)`; evaluation masks feed an explicit two-layer frozen forward, including each layer's tape, probabilities, contraction and output. | Known native program. Checkpoint includes more than inference tensors; the evaluation operator consumes no Adam moments or data cursor. |
| Relative bias support part of gradient stencil | `TrainingMaskedBiasSupport,ArchitectureRelation,RingGeometry→TrainingBiasPartition`; `InitialRelativeBias,StoredRelativeBias,TrainingBiasPartition→BiasDriftDiagnostic`. Future bias-completion policy may independently change the evaluation bias view. | Derived diagnostic, not parent of predictions. Dormant coordinates are still stored; exact LL state is not a unique representative of its local function. |
| `TeacherChart→Amplitude,Angle→CoeffParallel,CoeffOff→TargetMap` | Unchanged, including target map and input law into training labels; `TargetMap,EvalPanel→EvalTarget`; prediction path never directly consumes chart or labels. | Exact existing mechanisms. Signed coefficient depends on prediction and basis/Gram; own-target MSE additionally depends on target. |
| `EvalPanelSeed→EvalPanel`; `Gram,RawInner→AlongCoeff,OffCoeff`; `Predictions, EvalTarget→Y` | Same measurement mechanisms for each clock and each selected eval operator. Evaluate the identical existing protected Development panel for both operator choices and all four source arms in a block. | New derived co-readouts not new independent panels, blocks or assignment to training. |
| `CheckpointBinding,ActualWorkReceipt,CaptureStatus` | Historical source validation remains immutable. Distinct `SourceEvidenceBinding`, `DerivedRecordBinding`, `DerivedCaptureStatus`, `EvalForwardWork`; external diagonal-replay, zero-clock parity, matching, scope/authority and no-training-work witnesses. | Validation/resource closures, never confounders or scientific mediators. |

The old Model 8 action is the constrained slice `TrainingMaskSchedule = EvaluationMaskSchedule`. Old source outcomes, forecasts, guarded query compilations and observed graph evidence retain their exact historical meaning. The new native graphs do not reinterpret a historical joint effect as an inference-only effect. For later dynamic selectors, support may be a child of input/state; the present graph uses only the exact static masks already reviewed.

### Native indexed recurrence

Let training support pair $s$, evaluation support pair $e$, chart $z$, independent matched block $b$, optimizer step $u$, and fixed checkpoint clock $k$. Separate the research revision index from the optimizer step. With existing architecture/configuration $\Gamma$, matched draws $U_b$, and target $f_z$:

$$
\begin{aligned}
W_{b,s,z,0},M_{b,s,z,0},D_{b,0} &= \operatorname{Init}(\Gamma,U_b),\\
B_{b,u},D_{b,u+1} &= \operatorname{ReplaySample}(D_{b,u},U_b^{\rm data}),\\
L_{b,u,z} &= f_z(B_{b,u}),\\
H_{b,s,z,u} &= \operatorname{TrainForward}(W_{b,s,z,u}, B_{b,u};\mathcal M(s)),\\
g_{b,s,z,u} &= \nabla_W\operatorname{Loss}(H_{b,s,z,u}, L_{b,u,z}),\\
(W_{b,s,z,u+1}, M_{b,s,z,u+1}) &= \operatorname{AdamW}(W_{b,s,z,u},M_{b,s,z,u},g_{b,s,z,u}),\\
\widehat y_{b,s,e,z,k}(x) &= \operatorname{FrozenForward}(W_{b,s,z,k},x;\mathcal M(e)),\quad x\in P_b,\\
r_{b,s,e,z,k} &= \langle\Phi(P_b),\widehat y\rangle,\qquad G_b = \langle\Phi(P_b),\Phi(P_b)\rangle,\\
(A,C)_{b,s,e,z,k} &= G_b^{-1}r_{b,s,e,z,k},\\
Y_{b,s,e,z,k} &= \langle (\widehat y-f_z(P_b))^2\rangle.
\end{aligned}
$$

Here $M$ denotes optimizer state, $D$ the data cursor, $\mathcal M$ the ordered pair of Boolean masks, $\Phi$ the same two content-defined basis functions, and $P_b$ the exact original finite panel. The historical source `LearnedState` stores more than W; in the evaluation path `FrozenWeights` is the named, immutable parameter projection only. These equations summarize the reference program, not an assumption that all training methods obey AdamW or a learned law predicting C. For a finite-panel supported Gram, C is `mixed.reverse.coefficient`, **signed**, and is not `mixed.plus.leakage` or attention probability. No parameters or optimizer state are edited by the new evaluator.

### Expanded dependency view

The following visual shows the actual branching mechanisms from the new native graph, not a workflow or invented independent edge confidence. The full graph sources and checks are included in the appendix. State and layer nodes are indexed; only the one-update stencil is drawn here.

```mermaid
flowchart LR
  InitSeed --> NamedInitialTensors --> InitialState --> State_t
  CueMagnitude --> NamedInitialTensors
  InputLaw --> OrderedBatch
  TrainingPoolSeed --> OrderedBatch
  TeacherChart --> TargetMap --> TrainingLabels
  OrderedBatch --> TrainingLabels
  OrderedBatch --> LayerInput1
  State_t --> LayerInput1
  TrainingMaskSchedule --> TrainingLayerSupport1 --> TrainingMask1
  TrainingMaskSchedule --> TrainingLayerSupport2 --> TrainingMask2
  TrainingMask1 --> ForwardTape1
  LayerInput1 --> ForwardTape1
  ForwardTape1 --> AttentionProbability1 --> AttentionContraction1 --> LayerOutput1 --> LayerInput2
  TrainingMask2 --> ForwardTape2
  LayerInput2 --> ForwardTape2 --> AttentionProbability2 --> AttentionContraction2 --> LayerOutput2 --> TrainingPrediction
  TrainingPrediction --> OutputLossGradient
  TrainingLabels --> OutputLossGradient
  OutputLossGradient --> BackwardGradient2 --> BackwardGradient1 --> ParameterGradient
  TrainingMask1 --> TrainingMaskedBiasSupport
  TrainingMask2 --> TrainingMaskedBiasSupport --> TrainingGradientSupport --> ParameterGradient
  BackwardGradient2 --> ParameterGradient
  ParameterGradient --> State_next --> LearnedState
  State_t --> State_next
  AdamBeta1 --> State_next
  LearnedState --> FrozenWeights --> FrozenNonBiasWeights
  FrozenWeights --> StoredRelativeBias
  InitialState --> InitialRelativeBias
  TrainingMaskedBiasSupport --> TrainingBiasPartition --> BiasDriftDiagnostic
  InitialRelativeBias --> BiasDriftDiagnostic
  StoredRelativeBias --> BiasDriftDiagnostic
  EvaluationMaskSchedule --> EvaluationLayerSupport1 --> EvaluationMask1
  EvaluationMaskSchedule --> EvaluationLayerSupport2 --> EvaluationMask2
  EvalPanelSeed --> EvalPanel --> EvalLayerInput1
  FrozenNonBiasWeights --> EvalLayerInput1
  EvalLayerInput1 --> EvalForwardTape1
  StoredRelativeBias --> EvalForwardTape1
  EvaluationMask1 --> EvalForwardTape1 --> EvalAttentionProbability1 --> EvalAttentionContraction1 --> EvalLayerOutput1 --> EvalLayerInput2
  EvalLayerInput2 --> EvalForwardTape2
  StoredRelativeBias --> EvalForwardTape2
  EvaluationMask2 --> EvalForwardTape2 --> EvalAttentionProbability2 --> EvalAttentionContraction2 --> EvalLayerOutput2 --> Predictions
  EvalPanel --> Gram --> OffCoeff
  BasisFunctions --> Gram
  Predictions --> RawInner --> OffCoeff
  Gram --> AlongCoeff
  RawInner --> AlongCoeff
  TargetMap --> EvalTarget --> Y
  EvalPanel --> EvalTarget
  Predictions --> Y
```

In the actual deterministic frozen evaluator there is no path from `EvaluationMaskSchedule` into the already completed `State_t`, `LearnedState` or source work. In the native stored-bias regime, holding the complete named frozen weights and evaluator context fixed cuts the training-mask paths to prediction. The new diagnostic does **not** enter the forward pass. The model ontology permits later bias completion, but its regime-dependent parent graph will need explicit amendment if selected. An observed scalar is not a mechanism just because it has a name in a graph.

## 3. Exact acquisition candidate and contrasts

This is a derived-measurement study on the existing **24** source captures and their four stored checkpoints, not a new experiment with 48 trained arms. Let G mean the two global layers (historical GG), L the two circular radius-two layers (historical LL2). The chart, system configuration, source assignments and clock definitions are inherited unchanged: Ring/Shared, length 8, width 32, heads 4, layers 2, inner 64, fixed plus cue 1.5, O/N coefficients (.6,.8)/(.2,√.96), fixed AdamW, batch 32, 128 updates. The six matched independent source blocks are the only independent units. For each existing source, restore the original state at steps 0,8,32,128 (0,256,1,024,4,096 training examples), evaluate both operators on exactly its original 512-orbit Development panel, and compare the replayed diagonal to the existing signed readout. The extra columns are deterministic measurements, not new randomized assignments to training.

Within each chart and block at each clock:

| Training source \ Evaluation operator | G | L |
|---|---|---|
| G-trained | $C_{GG}$, existing diagonal replay | $C_{GL}$, newly requested |
| L-trained | $C_{LG}$, newly requested | $C_{LL}$, existing diagonal replay |

The first subscript is training, second evaluation. Define

- $V_G=C_{GL}-C_{GG}$, $V_L=C_{LL}-C_{LG}$: changes to the evaluation operator while holding each exact stored state fixed.
- $L_G=C_{LG}-C_{GG}$, $L_L=C_{LL}-C_{GL}$: changing training support and thus the state formed, under one fixed evaluation operator and matched draws. In particular $L_L$ uses common local support and never exposes the LL dormant bias coordinates. It isolates the trained-state-family response at the common local operator more cleanly than the dense comparison does.
- $J=V_L-V_G=L_L-L_G=C_{LL}-C_{LG}-C_{GL}+C_{GG}$: dependence of the controlled evaluation response on the trained-state family. A positive interaction in C is not necessarily a positive interaction in accuracy.
- $E=C_{LL}-C_{GG}=V_G+L_L=L_G+V_L$: original Model 8 joint contrast, reconstructed as two exact path orderings. With $\bar V=(V_G+V_L)/2$ and $\bar L=(L_G+L_L)/2$, $E=\bar V+\bar L$. These symmetric finite differences are bookkeeping, not a causal mediation percentage or a unique pathway attribution.

### The strongest primary contrast removes the existing initial mask difference

The existing diagonal difference at initialization is .007802819 on each chart averaged over six blocks. The actual initial arithmetic is not the same under both evaluators; however, the initial named weights should be identical across all matched source arms. Validate that bit-for-bit before interpreting learning. Given that parity, for each chart and block, $L_G(0)=L_L(0)=J(0)=0$, and $V_G(0)=V_L(0)=E(0)$. Define at the final clock

$$
\begin{aligned}
V_s^\Delta(k)&=V_s(k)-V_s(0), \qquad \bar V^\Delta=\tfrac12(V_G^\Delta+V_L^\Delta),\\
Q(k)&=\bar V^\Delta(k)-\bar L(k)\\
&=C_{GL}(k)-C_{LG}(k)-[C_{GL}(0)-C_{LG}(0)]\\
&=C_{GL}(k)-C_{LG}(k)-E(0).
\end{aligned}
$$

This is a four-term integer linear contrast, not an assumption about a linear training law. It compares how much of the added diagonal response above the initial evaluator difference appears in the symmetric evaluation component rather than the symmetric trained-state component. The equality $E(k)-E(0)=\bar V^\Delta(k)+\bar L(k)$ follows exactly. A positive Q favors the larger evaluation component; negative Q favors the larger formed-state component in this defined attribution. Interactions can still be large and negative components can cancel. Do not divide Q or V by total E and call the result a universal fraction. Do not use absolute leakage in place of C.

For parent implementation, a single source can expose an operator-selected `cross_change.off`: G-trained source selects `OffCoeffLL128-OffCoeffLL0`; L-trained source selects `OffCoeffGG128-OffCoeffGG0`. Q is the difference of this coordinate between matched G-trained and L-trained original source arms at fixed chart. The selection is a deterministic scientific contrast construction, not a physical path from training schedule to the evaluation forward. Both selected coordinates retain their exact old clock/source bindings. The proposed two-clock graph explicitly names this selector and both states. If a compiled adapter cannot express this source lineage, it must refuse or separately report an exact verified arithmetic functional; it must not claim a one-clock causal proof for a two-clock query.

### Primary and companion query registry

| Query/readout family | Declared scope and use |
|---|---|
| `OffCoeffGG{step}`, `OffCoeffLL{step}` | Exact `mixed.reverse.coefficient` under each fixed operator; terminal signed C primary. Both co-read on one source and panel. |
| `V_G_z_off_k`, `V_L_z_off_k`; `L_G_z_off_k`, `L_L_z_off_k`; `J_z_off_k` | z=O,N; k in four clocks. V/L/J paired before averaging. E reuses original evidence and diagonal witness, no duplicate sample. |
| `Q_z_off_4096` (selected `cross_change.off`) | Primary dominance contrast at endpoint, after exact t0 parity and original diagonal parity. |
| `AlongCoeffGG/LL{step}`, `YGG/LL{step}` | Original `mixed.forward.coefficient`, `mse`; same V/L/J companions. Chart-specific targets, no artificial power or loss correction. |
| Existing chart N−O contrasts at either train/eval mask, J_N−J_O | Optional deterministic descriptive summaries, no new recurrence claim and no preassigned signs. |
| `BiasDriftDiagnostic` on L-trained sources | Signed, per layer/head logit-scale contrast and aggregate summaries specified below. Not an intervention or proposed mediator. |
| All existing per-clock native mixed metric/guard coordinates and identity/resource witnesses | Required to keep supported coefficients, measurement semantics, source eligibility and the exact derived evaluation scope. |

Use native names or versioned operator-scoped aliases, never replace the signed coordinate with an attention diagnostic. The physical derived packet should carry both operators in one record per source. Parent compiler views may use the two fixed responses `EvaluationMaskScheduleGG` and `EvaluationMaskScheduleLL` under `EvaluationMaskSchedulePair=(G,L)` (see appendix) rather than make two incompatible simultaneous assignments to one variable. On a query for one branch the other response and irrelevant ancestors can be pruned only by the checked compiler, while matching, source, resource and numerical guard closures remain. T and chart are inherited original assignments; the paired operator intervention is an exhaustive deterministic evaluation action at a fixed state, not new training randomization. Report the exact typed intervention, source lineage and effect scope for each query.

## 4. Identification, not a relabelled ablation table

The new graph permits a meaningful causal separation. In Model 8 support for `(TrainingMaskSchedule, EvaluationMaskSchedule)` was only the diagonal. Even a perfectly randomized joint action cannot identify separate effects; there is a positivity failure for the off-diagonal cells. For known diagonal x=C_GG and y=C_LL, all of the following are compatible with the same observations: C_GL=y,C_LG=x (pure evaluator difference at that clock); C_GL=x,C_LG=y (pure state-family difference); arbitrary other cross-cells (interactions). They are mathematical witnesses of nonidentification, **not inferred experimental values**. With known full state and native program the missing response can be computed by a new scoped forward application; it cannot be obtained from the two historical scalar outcomes by do-calculus.

In the native stored-bias graph, after setting the named frozen weights W, evaluation support e, common configuration and panel, training mask has no remaining directed path to predictions. In structural-equation form for the signed coefficient, $C=\mathcal H(W,e,\Gamma,P,\Phi)$. Hence in this context action deletion after fixing W is valid:

$$
P(C\mid do(T=t),do(W=w),do(E=e),\Gamma=\gamma,P_b=p,z) = P(C\mid do(W=w),do(E=e),\Gamma=\gamma,P_b=p,z).
$$

Here the named frozen-weight projection and complete context are held exactly fixed; the actual evaluation reuses it rather than editing a state. For MSE hold the chart/target fixed as well. This is a deterministic substitution result in the reviewed native graph, not a general claim of conditional independence after merely observing a trained model or selecting successful runs. If future completion policy uses a training-dependent bias partition, this deletion must be revisited; the extra direct dependency is explicit.

Comparisons $V_G,V_L$ intentionally fix the exact original stored state and change the operator; no conditioning on a post-treatment scalar, natural mediator intervention or hypothetical training rerun is involved. Comparisons $L_G,L_L$ use the already assigned original source families with matched exogenous draws and the same new fixed evaluation operator. The original source-eligibility and assignment assumptions remain necessary. The paired derived study identifies these scoped finite-block contrasts by actual computation of both potential evaluator outputs on each source, not a theorem asserting observational identification of individual counterfactuals in arbitrary SCMs.

The same panel was used to discover Model 8's discrepancy. This research revision is deliberately adaptive and conditional on that data. It is not a new independent replication, a fresh generalization estimate, a held-out test selected without outcomes, or confirmation of a population learning law; clocks, rows, heads, and both evaluations are dependent within each of the six units. Report all paired block values and spread, preserve original data, and label any future out-of-episode generalization as a separately acquired question. The native graph and proof/compiler witnesses can establish intervention meaning and preservation of a query; they do not prove an empirical mechanism from a design alone.

## 5. A necessary complication: stored relative bias is not the same as a learned local function

The native implementation exposes the exact mechanism. `trainer/src/model.rs` defines Ring slots $\delta=(j-i)\bmod8$, with scale $1/\sqrt8$ for each orbit based on full geometry, not on mask-dependent pair count. All eight bias coordinates per head/layer are stored independently of the mask. Shared positions, norm, residual, projection, embedding/FFN and readout shapes are identical for G and L. The actual f32 cue is created by `initialize_signed_lag_cue` using $\beta=1.5$ and +1 lag. Ideal real effective biases are $1.3125$ at lag +1 and $-.1875$ elsewhere; native guard equality must use the exact restored f32 bits, not these decimal idealizations.

For L, set $A=\{0,1,2,6,7\}$, $D=\{3,4,5\}$. The local backward loop explicitly skips denied pairs before accumulating the relative-bias gradient. `trainer/src/optimizer.rs` initializes moments to zero and never decays bias tensors. Thus each D coefficient is a dormant initialized coordinate: its gradient is identically zero, both moments remain zero, and its parameter remains unchanged under the recorded reference recurrence. Verify these statements against every original L checkpoint; no need to disclose coordinate contents. This is a known mask/parameter mechanism, not an inference from observed attention charts.

There is a subtle identification limit. For a local row, adding a common scalar $\kappa$ to all admitted effective biases leaves its softmax and function unchanged in exact arithmetic. Dense evaluation of that same stored state opens D. If only A shifts, the relative A-vs-D scores change, so the dense function can change even though the entire local function was invariant. For a fixed layer input let $Z_A,Z_D$ be the unnormalized exponential sums over admitted and denied keys, using the same stored scores before that shift. The dense mass on A becomes $e^{\kappa}Z_A/(e^{\kappa}Z_A+Z_D)$, while the local probability distribution remains invariant in real arithmetic. This makes the ambiguity concrete; no unique dense completion follows from the local function. AdamW updates each active coordinate using its own moments; a zero sum of ideal logit derivatives is not a guarantee of preserved active-coordinate mean under an adaptive step. Therefore the exact native L→G result is meaningful for **this stored parameter representative**, but is not a representation-independent counterfactual of the local trained function. GG→LL masks out globally trained coordinates; the reverse direction can open persistent untrained ones. The two operations need not be reciprocal explanations.

### Diagnostic retained in Model 9; no bias intervention selected

For each original LL source, layer $\ell$, head $h$ and clock, measure the drift of the admitted-versus-dormant effective bias separation relative to that exact source's t0:

$$
d_{\ell h}(k)=[\mu_A(b_{\ell h,k})-\mu_D(b_{\ell h,k})]-[\mu_A(b_{\ell h,0})-\mu_D(b_{\ell h,0})].
$$

Here $b_{\ell h,k}$ are the effective native bias coordinates, not probabilities; each mean uses its named offset set, with actual f32 scale multiplication and fixed f64 aggregation. Retain sign and per-layer/head diagnostic coordinates under controlled access; publish only scoped aggregate summaries across the original matched units. The diagnostic is dimensionless in logit units. All D bit identities and zero moments are a validity witness. Do not assign zero-valued drift to unsupported GG sources under the dormant definition; GG has no denied training slots. Do not use correlation of d and C as identification of a mediator. Exact D conservation and d=0 at t0 are structural witnesses, not forecast successes.

If the native crossed result makes gauge dependence scientifically consequential, a **later** separately reviewed completion could use the admitted mean to carry the original A–D contrast forward:

$$
b_D^{\rm ref}(k)= b_D(0) + [\mu_A(b(k))-\mu_A(b(0))].
$$

It changes only the evaluation view for reopened D offsets of a frozen L source, preserves each trained A coordinate and all other tensors, is anchored to the observed exact t0 and follows a common shift of allowed biases. In real arithmetic it therefore controls the arbitrary relative A/D gauge shift while preserving the original separation. A raw-coordinate implementation should use a deterministic named sum and explicit zero-shift identity at t0; test numerical equivariance independently without assuming arbitrary f32 bitwise invariance under additive shifts. Unlike setting dormant biases to zero, this does not introduce an absolute origin unrelated to the original cue. It is one particular completion law, not the uniquely correct dense counterfactual. Comparing stored versus completed L→G would measure sensitivity to that lawful replacement, not a universal mediation effect. **Do not run this controller, add an unreviewed variant, or patch source checkpoint bytes in the present study.**

### What mathematical renormalization proves and what it does not

For a fixed state and layer input, all admissible logits are calculated by the same QK/bias rule; local evaluation restricts the key set. In exact arithmetic if $p_G$ is the global row and $m_A=\sum_{j\in A}p_G(j)$, local probabilities on A satisfy $p_L(j)=p_G(j)/m_A$, and are zero on D. With $z_A,z_D$ the conditional value contractions, $z_G=m_Az_A+(1-m_A)z_D$ and $z_L-z_G=(1-m_A)(z_A-z_D)$. At layer 1 of a fixed state the inputs are identical across the two evaluator choices, so this identity is an appropriate independent numerical witness. At layer 2 the input already changed and scores/values must be recomputed; a dense row from a different layer-1 trajectory cannot be simply restricted as though its hidden state were the same. Neither this identity nor attention selectivity forces a sign for final signed C or MSE. The measured off-coordinate is the output function projected on a task basis; a probability mass shift is not itself that function or evidence of its cause.

## 6. Prospective rival laws and decision contract

The frozen evidence justifies a positive added diagonal difference but does not locate it in either path. For example, the observed endpoint O/N diagonal gains above initialization are +.088471102 / +.114668592 on average. These are **known** anchor values, not predictions of either cross-cell. No numerical calibrated likelihood, independent-node probabilities, posterior mass, Gaussian model-score interval or estimated cross-cell value is justified. Preserve the existing open family and attach prospective sign regions to the new query, rather than fabricating a full response law.

| Candidate response restriction | Strict per-block forecast on unknown endpoint coordinates (both O/N) | When it loses |
|---|---|---|
| `evaluation_dominant` | Q>0. The evaluation component of growth exceeds the trained-state component. | Negative Q contradicts the forecast. Repeated failure to meet materiality/consistency does not establish formation dominance. |
| `formation_dominant` | Q<0. The trained-state component of growth exceeds the evaluation component. | Positive Q contradicts the forecast. |
| `congruence` | J>0. The local-evaluator signed effect is stronger for L-formed weights than for G-formed weights. | Negative J contradicts the forecast. No claim that congruence improves competence. |
| `reverse_interaction` | J<0. The local-evaluator signed effect is stronger for G-formed weights. | Positive J contradicts the forecast. |
| `open` | No restriction. | Not a successful forecast; remain able to revise the response law. |

Each named restriction asserts twelve fresh endpoint sign coordinates (two charts × six matched blocks); no calibrated magnitudes and all other coordinates are explicitly unsupported. The first pair compares dominance; the second compares interaction. They are **not mutually exclusive as whole empirical model families**: a dominance and an interaction can coexist, so do not rank their sign counts or renormalize them as competing posterior probabilities. In an exact future model-space portfolio, represent their compatible intersections or explicitly structured hypothesis dimensions, not independent edge votes. The current finite sign witnesses are easier to audit. All known diagonals, t0 cross identities, dormant conservation, observed Model 8 signs, and arithmetic identities are guards or basis evidence and not scored as new successful forecasts. Basis must bind the exact historical 24 logical source outcomes. Missing/unsupported is not a numeric zero, successful result, or prediction.

For scientific interpretation, prospectively retain the Model 8 practical absolute margin .05 in normalized-target units and per-chart strict sign agreement in at least five of the six complete units for signed off V_G,V_L,L_G,L_L,J and Q. Report positive or negative materiality only if mean >+.05 or <−.05 respectively and the corresponding sign count ≥5. Apply the same rule to the symmetric components $\bar V^\Delta$, $\bar L$ as descriptive support for Q if that additional prereviewed summary is registered. Q is primary for dominance, J separately tests interaction. Chart-specific conclusions remain possible; a claim across O and N requires both, not pooling the twelve dependent chart values as independent. The rule is a prespecified practical threshold, not a calibrated hypothesis test or an equivalence margin. A large Q with an opposing component or substantial J must be reported with the individual V/L values, not reduced to one winner. A failed gate does not imply zero, equivalence, or absence of that mechanism. The previous chart recurrence requirement governs only its historical selective question, not eligibility of these new readouts.

The two diagonal replays must maintain the already observed competence status and measured loss. The changed evaluation can reduce competence or trade coordinates, and that outcome is scientific evidence: report full along, MSE, target/variance and selectivity companions, never exclude a cross-evaluation because it performs poorly. Keep the four clocks, including signs and block spread, but endpoint Q/J are the new sign forecasts. The earlier post-init trajectory is explanatory context, not a chosen stopping point or independent trial.

## 7. Exact implementation feasibility and admission obligations

At reviewed source, `trainer/src/model.rs::Model::new_with_schedule` builds the same names, shapes, ranges and decay flags for the two static supports and `replace_parameters` copies a finite vector. `AttentionSchedule::mask_identity` commits actual per-layer Boolean predicates. The frozen forward consumes `self.schedule.layer(layer)` and otherwise the same tensor values. `trainer/src/optimizer.rs::Training::resume_bytes` must use the **original** source specification: the checkpoint prefix includes original schedule/mask identity, exact initial spec, optimizer/data and work. A cross-mask evaluator cannot rewrite the original RunSpec, reinterpret its checkpoint as trained under another mask, or create a misleadingly re-serialized checkpoint. The private execution-boundary validation verifies exact source run/steps and state restoration. `trainer/src/evaluation.rs::mixed_panel_target` and the private mixed-measurement binding already compute independent basis/Gram, signed fields and actual directional probabilities. Their ordinary protected schedule route is bound to the reviewed Plan; an alternate protected action must enter through a distinct typed derived evaluator, not by weakening the legacy or Model 8 scope. A safe evaluator-only clone can be constructed from exact named original tensors under the reviewed operator without exposing a new training or checkpoint-write API.

A dedicated parent compiled-derived route is required. Existing private historical frozen-score adapters provide lineage/one-use/no-worker precedents for a **different** historical frozen score component study, not authorization for this intervention. Current assigned and legacy derived compiler contracts are not interchangeable. The derived plan must bind original content-addressed source outcome, exact compiled study ancestry, each original checkpoint identity/bytes, original protected evaluator spec/panel identity, exact masks and operator order, the new scope and graph/measurement/forecast schema, evaluator/host source and executable identities, source original unit, clock and resource bounds. The parent must independently replay eligibility, not trust a caller's scope label or supplied old receipt. Compiled report and derived outcome wrappers must refuse legacy routes, require actual valid receipts, and keep original source work and new evaluation work distinct. No preparation or live grant follows from this prospective report. A separate exact review and bounded owner-held authority are mandatory.

### Required guards, not optional analysis filters

1. **Exact original source selection**: all 24 previously captured logical outcomes from Model 8; six matched independent original units and four source arms each. No favorable-subset selection, source recapture, new training, new seed/panel draw, raw owner disclosure or same source counted as an extra unit. Verify actual study ancestry, source capture terminal validity, source work, assignment/order, old Plan/receipt/CAS/checkpoint binding and original matching. No import of unrelated history.
2. **Frozen projection and source immutability**: restore through original mask-bound specification, named tensor schema/name/shape/range/decay exact; compare source parameter bits to the evaluation copy before and after each operator. Original checkpoint bytes and source fingerprint remain unchanged. No optimizer step, state mutation, resume under new schedule, new training work or backward invocation. Inspect LL dormant parameter bits and zero moments as scoped witnesses.
3. **Exact operators**: G all 64 pairs per layer/head, L exactly 40 (five keys per query), same ring geometry, no alternative mask, no layer order or controller change. Bind mask predicates, receipt order and separate evaluation operator identity. Check denied L probabilities exactly zero, correct admitted normalization and finite outputs; mathematical renormalization oracle for common layer state. Do not claim previously archived per-token predictions exist if only aggregate packets were stored.
4. **Original panel and chart**: exact original `EvaluationSpec` and 512 Development orbits per unit, same original panel content/commitment, canonical ordering, partition and matched chart inputs/orbits. No redraw, protected Discovery or SealedVerification, no panel access outside the protected evaluator. Preserve original chart in target scorer. Check identical Gram and same-chart target statistics across both operators, source families and clocks.
5. **Full diagonal replay parity**: reconstruct historical `EvaluationOutput` for original schedule, with same original training/evaluator/panel/source identities, all four steps and every stored metric/guard field; require exact original-byte equality, not just approximate endpoint C. It is verification, not new training or evidence counted twice. Absence of archived raw predictions means old raw token-level parity cannot be claimed; new public fixtures and in-process newly generated trace checks separately validate the forward mechanism.
6. **Zero-step parity**: all original matched four-arm parameter vectors and schemas are exactly equal at t0; checkpoint IDs differ legitimately because their source schedule, chart and metadata are bound. For fixed e and input panel, newly computed predictions and prediction-only readouts (along/off, raw inners, selectivity/power) agree across original source arms (check pointwise or canonical in-boundary digest of newly produced predictions). Matching chart also has identical target-dependent quantities; MSE may legitimately differ across O/N despite equal predictions. Thus each t0 cross cell equals its same-chart matching-evaluator original diagonal; t0 L_G,L_L,J=0 and V_G=V_L=E(0). Native stored bias drift is zero at t0. Any mismatch is a scope/integrity blocker, not material effect or variance.
7. **Numerical measurement**: exact four clocks, full finite panel count, actual Gram eigen gate [.5,1.5], signed coefficients only when supported, independent target/prediction moments, raw MSE, template decomposition and normal equations with unchanged reference tolerances. Match all paired contrasts arithmetically. Finite but poor predictions are valid, not failures to censor. For unsupported guard status, preserve explicit unsupported coordinates and measured raw fields, never zero-impute or discard. Cross-check public known-seed fixture under both operator orders and legacy authorization refusal prior to real runs.
8. **Operational lineage**: no worker, bounded evaluator process with exact packet/executable identity, one-use reviewed per-source permit, durable capture and reconciliation before next operation. A transport or tool interruption is not a scientific outcome. A legitimate exact outcome-blind repair, if allowed by the typed derived protocol and reviewed scope, must use original source and operator/panel/clock with fresh attempt linkage and no extra unit; never rerun a successfully captured scientific result or erase an operational event. Otherwise stop and report incomplete scope. Any incomplete matched block prevents six-block materiality decision; preserve completed valid coordinates and audit trail.

### Work and timing bounds

The original design has 24 source packets × four checkpoints × 512 rows. With both fixed evaluation operators, there are exactly **98,304 evaluator row-forwards**, of which 49,152 are new crossed observations and 49,152 verification-only diagonal replays. There are zero new independent units, zero training updates, zero backward MACs, and zero new training examples. Each evaluated row has 8 tokens; count 786,432 row-token forwards total (393,216 new cross, 393,216 replay), not new training exposure.

Using the existing leading contraction convention from `trainer/src/optimizer.rs::Work::add_batch`, per row forward MACs are $n[3d+l(4d^2+2di)] + 2d \sum_l |\mathcal M_l|$, with n=8,d=32,i=64,l=2. G gives 140,032, L 136,960; each is used for 49,152 row-forwards. Totals 13,614,710,784 leading eval forward MACs, half (6,807,355,392) for newly crossed and half for replay. This is arithmetic under the declared convention, excludes validation/replay overhead, scoring, nonlinearities and process IO, and does not predict actual wall time or hardware speed. Record actual measured resource counters/elapsed separately and enforce a bounded independently reviewed evaluator envelope. Original training work remains in its source receipt only, not charged again or relabelled as equal-work training. The model family comparison remains equal-exposure, not matched training MACs. No third controller, GL/LG schedule, additional panel or additional training is included.

## 8. How the next graph revision follows from the answer

The aim is an evidence-led causal research loop, not a growing Cartesian grid. After the crossed results the global ontology will have explicit training-mask and evaluation-mask branches. Which **response mechanism law** we attach to that structure depends on evidence:

| Conditional outcome pattern (not observed) | What this would establish at the stated scope | Next discriminating acquisition if warranted |
|---|---|---|
| Material positive Q and evaluation component, especially V_G, with limited L_L | The larger added signed diagonal response is more expressed in the fixed-state evaluator contrast than in the symmetric formed-state component. | Test a narrower operator property, e.g. layer-specific mask change/first-layer normalization using those same frozen models and independent valid operator guards. No justification yet for retraining GL/LG. |
| Material negative Q and a robust L_L under common LL evaluator | The trained-state family retains a larger component when both evaluated under local support; mask choice changed learned response beyond simply restricting the ordinary evaluator. | Ask which training layer/order contributes: same-budget GL/LG comparison is now more salient than ever more teacher charts. For n=8,r=2, masks G,L have GL=LG=5G path-count matrices and equal 104 allowed pairs summed over layers/head; final reach and leading count match, but first-arrival and intermediate representations can differ. This is a new valid design, not an implied result or predetermined next step. |
| Material J positive or negative | The fixed-state evaluator effect depends on source state family in the tested sign/direction, not a separable additive response. | Identify the specific support/weight interface. If native L→G and its drift are implicated, the anchor-completion sensitivity above could be informative. A drift association alone never selects mediation. |
| Q/J differ by chart or clocks, or signs/materiality fail | Keep observed conditional response surfaces and unresolved mechanisms, no equivalence claim. The previous deterministic topology still holds but a single portable sign law is inadequate. | Choose targeted follow-up by discrimination and scope, e.g. a fresh independent panel/block replication if global law sought. No fallback to a fixed grid. |

Even if the initial expectation of an evaluator-dominant effect fails, the inquiry learns which explicit intervention changes the response. A new measured latent diagnostic only earns a mechanistic role if a prospective controlled test distinguishes explanations; deterministic native nodes cannot be voted out via unsupported empirical nulls. The core ontology, historical evidence and query-specific compiler provenance remain one graph registry across revisions. Preserve all old queries when adding new variables; avoid conditioning on outcome-derived guards as if they were pre-treatment causes. Whole hypothesis laws, not independent per-edge pseudo-posteriors, remain open to revision.

### Human-readable eventual claim certificate

> ⟨Model revision, intervention, causal query, evidence⟩ → statement learned.

| Component | Prospective definition; fill only after new evidence |
|---|---|
| Graph revision | Model 9 splits training and evaluation masks of the same global Transformer investigation; old Model 8 joint action retained as diagonal restriction. Native graph, paired query view, exact source and compile proofs bound. |
| Intervention | Apply G and L frozen evaluation policies separately to the exact matched previously trained G/L stored state projections on same original chart and Development panel; no training or controller. |
| Query | Signed off controlled operator contrasts V_G/V_L, trained-state-family L_G/L_L, J and primary Q at fixed registered clock; along and own-target loss companions. |
| Evidence | Planned six existing paired units, 24 source assignments, four named checkpoints, 49,152 newly requested cross-evaluation rows and separate diagonal verifications. Actual completion, supported coordinates, exact guard identities, forecasts and uncertainty remain to be filled from real data. |
| Statement learned | Pending. Report direction/magnitude, block spread and sign counts, native/compiled guards, conditional scope and which paths are actually assigned. No predicted numeric value has been substituted. |
| Limits | Stored-state operator response, not representation-independent local function; adaptive reuse of same Development panels, no new independent replication; no natural mediation, exchangeable module attribution, equal-training-work effect, universal attention mechanism, or calibrated model probabilities. |

## 9. Machine-readable proposed graph appendices

These are isolated **proposed** graph specifications, not compiled receipts, registration packets or source implementation changes. The first is a mechanical refinement of the actual Model 8 native stencil. Compose its indexed update recurrence at each step and use the explicit one-frozen-evaluation branch at the declared clock. The second is a physical paired response view under one source: the two fixed operators are co-read, share the exact state and panel, and have distinct response vertices. The third is the two-clock selected cross-change functional view. External matching/replay/eligibility witnesses are guard roots, not measured causal variables. All measured coordinates and actual parent guard/resource identifiers must be aligned with the eventual typed native schema before compilation. A query on one outcome may reduce irrelevant paths, but deterministic substitution of the native mechanism and source/guard replay must still preserve the declared query. No generic cross-world identification theorem is asserted.

Independent graph-only checks: native 146 vertices/295 arcs, paired macro 91/181, selected cross-change macro 85/168. All are DAGs. For the native and fixed-operator paired graphs, evaluation action has no directed path to source learned/frozen state; training-mask paths to predictions and signed responses all pass through `FrozenWeights`; `BiasDriftDiagnostic` has no path to prediction. The compact graphs fit the bounded query-compiler interface; this is not an ontology limit. The two-clock selection graph intentionally has a direct source-schedule→selector path, only to the constructed difference, not into either frozen forward. These tests establish graph shape, not numerical or owner authority.

Internal source citations: Model 6 `GLOBAL_TRANSFORMER_CAUSAL_MODEL.md` §3.3/4.3; inherited `graph-global-native-step.admg`, `graph-layer-operator.admg`, `graph-support.admg` and Model 7 `graph-tying-training.admg`; Model 8 `GRAPH_CROSSWALK.md`, `graph-native-expanded-step.admg`, `PROSPECTIVE_DECISION_CONTRACT.md`, `OBSERVED.md` at the reviewed commit above. Native code `trainer/src/model.rs` (support predicates, `new_with_schedule`, `attention`, `attention_backward`, `initialize_signed_lag_cue`, `effective_relative_bias`), `trainer/src/optimizer.rs` (AdamW, `validate_training_schedule`, `Work`, checkpoint resume), `trainer/src/evaluation.rs::mixed_panel_target`, private execution and measurement-binding implementation (not published), including plan-bound evaluation input/output, restored-source verification and exact compiled-assigned metric names. The prior global registry already references locality and sparse attention literature; this refinement is motivated specifically by the actual Model 8 discrepancy and native program, not a literature-derived claim of universal superiority.

### A. Full native indexed stencil

`graph-model9-native-stencil.admg` · SHA-256 `b58fa095941300faeffa89a3a355d16211ae2f3e48088d7dfd44059de63b28c1`

```text
# Model9 proposed native one-update + one-frozen-evaluation stencil. Index updates/layers/clock; no acquisition. Prior Model8 graph retained. Validation witnesses are external, not empirical outcomes.
vertices ActiveParameterCount ActualWorkReceipt AdamBeta1 AdamBeta2 AdamEpsilon AlongCoeff Amplitude Angle ArchitectureRelation AttentionContraction1 AttentionContraction2 AttentionProbability1 AttentionProbability2 BackwardGradient1 BackwardGradient2 BasisFunctions BatchSize BiasDriftDiagnostic CheckpointBinding CoeffOff CoeffParallel CueDirection CueHeadScope CueLayerScope CueMagnitude CuePresence DecayPolicy DerivedCaptureStatus DerivedRecordBinding DiagonalReplayWitness DirectionalSelectivity DormantBiasWitness EmbeddingGradient EvalAttentionContraction1 EvalAttentionContraction2 EvalAttentionProbability1 EvalAttentionProbability2 EvalForwardTape1 EvalForwardTape2 EvalForwardWork EvalLayerInput1 EvalLayerInput2 EvalLayerOutput1 EvalLayerOutput2 EvalPanel EvalPanelSeed EvalTarget EvaluationAllowedPairCount EvaluationAttentionPathMultiplicity EvaluationEquivarianceConstraint EvaluationFinalInformationFloor EvaluationFirstArrival EvaluationLayerSupport1 EvaluationLayerSupport2 EvaluationMask1 EvaluationMask2 EvaluationMaskSchedule EvaluationOneHopInformationFloor EvaluationReachableSites FFNWidth FiniteTargetPower ForwardTape1 ForwardTape2 FrozenNonBiasWeights FrozenWeights GeneratorVersion Gram GramGate GroupAction HeadCount InitSeed InitialMoments InitialRelativeBias InitialState InputCovariance InputLaw LabelNoise LayerCount LayerInput1 LayerInput2 LayerOutput1 LayerOutput2 LearnedState LearningRate LocalSupportWitness LossObjective MatchedUnitWitness NamedInitialTensors NoTrainingWorkWitness NormPolicy OffCoeff OrbitPartition OrderPolicy OrderedBatch OutputLossGradient PanelExclusion ParameterGradient PopulationTargetPower PositionAdamStateShape PositionFreedom PositionGradientMap PositionInitialCoordinates PositionParameterMap PositionalTying PredictionPower Predictions PriorExclusionCommitment RawInner ReadoutGradient RequestedUpdates RingGeometry SourceCaptureStatus SourceEligibilityWitness SourceEvidenceBinding State_next State_t StoredOptimizerMoments StoredRelativeBias T0ParityWitness TargetMap TargetStabilizer TeacherChart TemplateError TemplateResidual TrainingAllowedPairCount TrainingAttentionPathMultiplicity TrainingBiasPartition TrainingEquivarianceConstraint TrainingFinalInformationFloor TrainingFirstArrival TrainingGradientSupport TrainingLabels TrainingLayerSupport1 TrainingLayerSupport2 TrainingMask1 TrainingMask2 TrainingMaskSchedule TrainingMaskedBiasSupport TrainingOneHopInformationFloor TrainingPoolSeed TrainingPrediction TrainingReachableSites TrainingResidualColoredPaths Width WorkCounters_next Y
arrow ActualWorkReceipt SourceCaptureStatus
arrow AdamBeta1 State_next
arrow AdamBeta2 State_next
arrow AdamEpsilon State_next
arrow AlongCoeff TemplateError
arrow AlongCoeff TemplateResidual
arrow Amplitude CoeffOff
arrow Amplitude CoeffParallel
arrow Angle CoeffOff
arrow Angle CoeffParallel
arrow ArchitectureRelation EvalForwardTape1
arrow ArchitectureRelation EvalForwardTape2
arrow ArchitectureRelation EvaluationEquivarianceConstraint
arrow ArchitectureRelation ForwardTape1
arrow ArchitectureRelation ForwardTape2
arrow ArchitectureRelation NamedInitialTensors
arrow ArchitectureRelation TrainingBiasPartition
arrow ArchitectureRelation TrainingEquivarianceConstraint
arrow AttentionContraction1 LayerOutput1
arrow AttentionContraction2 LayerOutput2
arrow AttentionProbability1 AttentionContraction1
arrow AttentionProbability2 AttentionContraction2
arrow BackwardGradient1 EmbeddingGradient
arrow BackwardGradient1 ParameterGradient
arrow BackwardGradient2 BackwardGradient1
arrow BackwardGradient2 ParameterGradient
arrow BasisFunctions Gram
arrow BasisFunctions RawInner
arrow BasisFunctions TargetMap
arrow BasisFunctions TemplateResidual
arrow BatchSize WorkCounters_next
arrow CheckpointBinding SourceCaptureStatus
arrow CheckpointBinding SourceEvidenceBinding
arrow CoeffOff PopulationTargetPower
arrow CoeffOff TargetMap
arrow CoeffParallel PopulationTargetPower
arrow CoeffParallel TargetMap
arrow CueDirection NamedInitialTensors
arrow CueHeadScope NamedInitialTensors
arrow CueLayerScope NamedInitialTensors
arrow CueMagnitude NamedInitialTensors
arrow CuePresence NamedInitialTensors
arrow DecayPolicy State_next
arrow DerivedRecordBinding DerivedCaptureStatus
arrow DiagonalReplayWitness DerivedCaptureStatus
arrow DormantBiasWitness DerivedCaptureStatus
arrow EmbeddingGradient ParameterGradient
arrow EvalAttentionContraction1 EvalLayerOutput1
arrow EvalAttentionContraction2 EvalLayerOutput2
arrow EvalAttentionProbability1 DirectionalSelectivity
arrow EvalAttentionProbability1 EvalAttentionContraction1
arrow EvalAttentionProbability1 LocalSupportWitness
arrow EvalAttentionProbability2 DirectionalSelectivity
arrow EvalAttentionProbability2 EvalAttentionContraction2
arrow EvalAttentionProbability2 LocalSupportWitness
arrow EvalForwardTape1 EvalAttentionContraction1
arrow EvalForwardTape1 EvalAttentionProbability1
arrow EvalForwardTape2 EvalAttentionContraction2
arrow EvalForwardTape2 EvalAttentionProbability2
arrow EvalForwardWork DerivedRecordBinding
arrow EvalLayerInput1 EvalForwardTape1
arrow EvalLayerInput1 EvalLayerOutput1
arrow EvalLayerInput2 EvalForwardTape2
arrow EvalLayerInput2 EvalLayerOutput2
arrow EvalLayerOutput1 EvalLayerInput2
arrow EvalLayerOutput2 Predictions
arrow EvalPanel DerivedRecordBinding
arrow EvalPanel EvalForwardWork
arrow EvalPanel EvalLayerInput1
arrow EvalPanel EvalTarget
arrow EvalPanel Gram
arrow EvalPanel PanelExclusion
arrow EvalPanel RawInner
arrow EvalPanel SourceCaptureStatus
arrow EvalPanel TemplateResidual
arrow EvalPanelSeed EvalPanel
arrow EvalTarget FiniteTargetPower
arrow EvalTarget TemplateError
arrow EvalTarget Y
arrow EvaluationAllowedPairCount EvalForwardWork
arrow EvaluationLayerSupport1 EvaluationMask1
arrow EvaluationLayerSupport2 EvaluationMask2
arrow EvaluationMask1 DerivedRecordBinding
arrow EvaluationMask1 EvalAttentionProbability1
arrow EvaluationMask1 EvalForwardTape1
arrow EvaluationMask1 EvaluationAllowedPairCount
arrow EvaluationMask1 EvaluationAttentionPathMultiplicity
arrow EvaluationMask1 EvaluationEquivarianceConstraint
arrow EvaluationMask1 EvaluationFirstArrival
arrow EvaluationMask1 EvaluationOneHopInformationFloor
arrow EvaluationMask1 EvaluationReachableSites
arrow EvaluationMask1 LocalSupportWitness
arrow EvaluationMask2 DerivedRecordBinding
arrow EvaluationMask2 EvalAttentionProbability2
arrow EvaluationMask2 EvalForwardTape2
arrow EvaluationMask2 EvaluationAllowedPairCount
arrow EvaluationMask2 EvaluationAttentionPathMultiplicity
arrow EvaluationMask2 EvaluationEquivarianceConstraint
arrow EvaluationMask2 EvaluationFirstArrival
arrow EvaluationMask2 EvaluationReachableSites
arrow EvaluationMask2 LocalSupportWitness
arrow EvaluationMaskSchedule EvaluationLayerSupport1
arrow EvaluationMaskSchedule EvaluationLayerSupport2
arrow EvaluationReachableSites EvaluationFinalInformationFloor
arrow FFNWidth EvalForwardWork
arrow FFNWidth NamedInitialTensors
arrow FFNWidth WorkCounters_next
arrow ForwardTape1 AttentionContraction1
arrow ForwardTape1 AttentionProbability1
arrow ForwardTape1 BackwardGradient1
arrow ForwardTape2 AttentionContraction2
arrow ForwardTape2 AttentionProbability2
arrow ForwardTape2 BackwardGradient2
arrow FrozenNonBiasWeights EvalForwardTape1
arrow FrozenNonBiasWeights EvalForwardTape2
arrow FrozenNonBiasWeights EvalLayerInput1
arrow FrozenNonBiasWeights EvalLayerOutput1
arrow FrozenNonBiasWeights EvalLayerOutput2
arrow FrozenNonBiasWeights Predictions
arrow FrozenWeights DerivedRecordBinding
arrow FrozenWeights FrozenNonBiasWeights
arrow FrozenWeights StoredRelativeBias
arrow GeneratorVersion EvalPanel
arrow GeneratorVersion OrderedBatch
arrow Gram AlongCoeff
arrow Gram GramGate
arrow Gram OffCoeff
arrow Gram TemplateError
arrow GramGate AlongCoeff
arrow GramGate DerivedCaptureStatus
arrow GramGate OffCoeff
arrow GroupAction BasisFunctions
arrow GroupAction EvaluationEquivarianceConstraint
arrow GroupAction TargetStabilizer
arrow GroupAction TrainingEquivarianceConstraint
arrow HeadCount NamedInitialTensors
arrow InitSeed NamedInitialTensors
arrow InitialMoments InitialState
arrow InitialRelativeBias BiasDriftDiagnostic
arrow InitialRelativeBias DormantBiasWitness
arrow InitialState InitialRelativeBias
arrow InitialState State_t
arrow InputLaw BasisFunctions
arrow InputLaw EvalPanel
arrow InputLaw EvaluationFinalInformationFloor
arrow InputLaw EvaluationOneHopInformationFloor
arrow InputLaw InputCovariance
arrow InputLaw OrderedBatch
arrow InputLaw TrainingFinalInformationFloor
arrow InputLaw TrainingOneHopInformationFloor
arrow LabelNoise TrainingLabels
arrow LayerCount EvalForwardWork
arrow LayerCount NamedInitialTensors
arrow LayerCount WorkCounters_next
arrow LayerInput1 ForwardTape1
arrow LayerInput1 LayerOutput1
arrow LayerInput2 ForwardTape2
arrow LayerInput2 LayerOutput2
arrow LayerOutput1 LayerInput2
arrow LayerOutput2 ReadoutGradient
arrow LayerOutput2 TrainingPrediction
arrow LearnedState ActualWorkReceipt
arrow LearnedState CheckpointBinding
arrow LearnedState FrozenWeights
arrow LearnedState StoredOptimizerMoments
arrow LearningRate State_next
arrow LocalSupportWitness DerivedCaptureStatus
arrow LossObjective OutputLossGradient
arrow MatchedUnitWitness DerivedCaptureStatus
arrow NamedInitialTensors InitialState
arrow NoTrainingWorkWitness DerivedCaptureStatus
arrow NormPolicy EvalForwardTape1
arrow NormPolicy EvalForwardTape2
arrow NormPolicy EvalLayerOutput1
arrow NormPolicy EvalLayerOutput2
arrow NormPolicy EvaluationEquivarianceConstraint
arrow NormPolicy ForwardTape1
arrow NormPolicy ForwardTape2
arrow NormPolicy LayerOutput1
arrow NormPolicy LayerOutput2
arrow NormPolicy NamedInitialTensors
arrow NormPolicy Predictions
arrow NormPolicy TrainingEquivarianceConstraint
arrow OffCoeff TemplateError
arrow OffCoeff TemplateResidual
arrow OrbitPartition EvalPanel
arrow OrbitPartition OrderedBatch
arrow OrderPolicy OrderedBatch
arrow OrderedBatch EmbeddingGradient
arrow OrderedBatch LayerInput1
arrow OrderedBatch TrainingLabels
arrow OutputLossGradient BackwardGradient2
arrow OutputLossGradient ReadoutGradient
arrow PanelExclusion SourceEvidenceBinding
arrow ParameterGradient State_next
arrow PositionAdamStateShape InitialMoments
arrow PositionGradientMap ParameterGradient
arrow PositionInitialCoordinates NamedInitialTensors
arrow PositionParameterMap ActiveParameterCount
arrow PositionParameterMap EvalLayerInput1
arrow PositionParameterMap EvaluationEquivarianceConstraint
arrow PositionParameterMap LayerInput1
arrow PositionParameterMap PositionAdamStateShape
arrow PositionParameterMap PositionFreedom
arrow PositionParameterMap PositionGradientMap
arrow PositionParameterMap PositionInitialCoordinates
arrow PositionParameterMap TrainingEquivarianceConstraint
arrow PositionalTying PositionParameterMap
arrow Predictions PredictionPower
arrow Predictions RawInner
arrow Predictions TemplateResidual
arrow Predictions Y
arrow PriorExclusionCommitment PanelExclusion
arrow RawInner AlongCoeff
arrow RawInner OffCoeff
arrow ReadoutGradient ParameterGradient
arrow RequestedUpdates LearnedState
arrow RingGeometry EvaluationMask1
arrow RingGeometry EvaluationMask2
arrow RingGeometry TrainingBiasPartition
arrow RingGeometry TrainingMask1
arrow RingGeometry TrainingMask2
arrow SourceCaptureStatus SourceEvidenceBinding
arrow SourceEligibilityWitness SourceEvidenceBinding
arrow SourceEvidenceBinding DerivedRecordBinding
arrow State_next LearnedState
arrow State_t EmbeddingGradient
arrow State_t ForwardTape1
arrow State_t ForwardTape2
arrow State_t LayerInput1
arrow State_t LayerOutput1
arrow State_t LayerOutput2
arrow State_t OrderedBatch
arrow State_t ReadoutGradient
arrow State_t State_next
arrow State_t TrainingPrediction
arrow State_t WorkCounters_next
arrow StoredOptimizerMoments DormantBiasWitness
arrow StoredRelativeBias BiasDriftDiagnostic
arrow StoredRelativeBias DormantBiasWitness
arrow StoredRelativeBias EvalForwardTape1
arrow StoredRelativeBias EvalForwardTape2
arrow T0ParityWitness DerivedCaptureStatus
arrow TargetMap CheckpointBinding
arrow TargetMap EvalTarget
arrow TargetMap EvaluationFinalInformationFloor
arrow TargetMap EvaluationOneHopInformationFloor
arrow TargetMap TargetStabilizer
arrow TargetMap TrainingFinalInformationFloor
arrow TargetMap TrainingLabels
arrow TargetMap TrainingOneHopInformationFloor
arrow TeacherChart Amplitude
arrow TeacherChart Angle
arrow TrainingAllowedPairCount WorkCounters_next
arrow TrainingBiasPartition BiasDriftDiagnostic
arrow TrainingBiasPartition DormantBiasWitness
arrow TrainingGradientSupport ParameterGradient
arrow TrainingLabels OutputLossGradient
arrow TrainingLayerSupport1 TrainingMask1
arrow TrainingLayerSupport2 TrainingMask2
arrow TrainingMask1 AttentionProbability1
arrow TrainingMask1 BackwardGradient1
arrow TrainingMask1 CheckpointBinding
arrow TrainingMask1 ForwardTape1
arrow TrainingMask1 TrainingAllowedPairCount
arrow TrainingMask1 TrainingAttentionPathMultiplicity
arrow TrainingMask1 TrainingEquivarianceConstraint
arrow TrainingMask1 TrainingFirstArrival
arrow TrainingMask1 TrainingMaskedBiasSupport
arrow TrainingMask1 TrainingOneHopInformationFloor
arrow TrainingMask1 TrainingReachableSites
arrow TrainingMask1 TrainingResidualColoredPaths
arrow TrainingMask2 AttentionProbability2
arrow TrainingMask2 BackwardGradient2
arrow TrainingMask2 CheckpointBinding
arrow TrainingMask2 ForwardTape2
arrow TrainingMask2 TrainingAllowedPairCount
arrow TrainingMask2 TrainingAttentionPathMultiplicity
arrow TrainingMask2 TrainingEquivarianceConstraint
arrow TrainingMask2 TrainingFirstArrival
arrow TrainingMask2 TrainingMaskedBiasSupport
arrow TrainingMask2 TrainingReachableSites
arrow TrainingMask2 TrainingResidualColoredPaths
arrow TrainingMaskSchedule TrainingLayerSupport1
arrow TrainingMaskSchedule TrainingLayerSupport2
arrow TrainingMaskedBiasSupport TrainingBiasPartition
arrow TrainingMaskedBiasSupport TrainingGradientSupport
arrow TrainingPoolSeed OrderedBatch
arrow TrainingPrediction OutputLossGradient
arrow TrainingReachableSites TrainingFinalInformationFloor
arrow Width EvalForwardWork
arrow Width NamedInitialTensors
arrow Width WorkCounters_next
arrow WorkCounters_next ActualWorkReceipt
arrow WorkCounters_next LearnedState
```

### B. One-source paired macro response graph

`graph-model9-paired-response.admg` · SHA-256 `3f25d5919b9f5107495b024ecba3143eaee8325e6676a3e9ddf85de42fe06d55`

```text
# Model9 proposed paired finite-clock macro view. One inherited source, two deterministic frozen evaluation operators in the same record; compile each named response and witness/resource closure. Suffix all clocked nodes by step in adapter. No cross-world identification theorem.
vertices AlongCoeffGG AlongCoeffLL ArchitectureRelation BasisFunctions BiasDriftDiagnostic Clock CoeffOff CoeffParallel CueDirection CueMagnitude DerivedCaptureStatus DerivedRecordBinding DiagonalReplayWitness DirectionalSelectivityGG DirectionalSelectivityLL DormantBiasWitness EvalForwardWorkGG EvalForwardWorkLL EvalPanel EvalPanelSeed EvalTarget EvaluationMask1GG EvaluationMask1LL EvaluationMask2GG EvaluationMask2LL EvaluationMaskScheduleGG EvaluationMaskScheduleLL EvaluationMaskSchedulePair FiniteTargetPower ForwardEvalGG ForwardEvalLL FrozenNonBiasWeights FrozenWeights GeneratorVersion Gram GramGate GrammarAndScopeWitness GroupAction InitSeed InitialMoments InitialRelativeBias InitialState InputLaw LabelNoise LossObjective MatchedBlockWitness NamedInitialTensors NoTrainingWorkWitness NormPolicy OffCoeffGG OffCoeffLL OptimizerPolicy OrbitPartition OrderPolicy OrderedTrainingData PanelIdentityWitness ParentUnitBinding PositionParameterMap PredictionPowerGG PredictionPowerLL PredictionsGG PredictionsLL PriorExclusionCommitment RawInnerGG RawInnerLL RingGeometry ShapeProfile SourceCheckpointBinding SourceEligibilityWitness SourceMaskBinding SourceWorkWitness StoredOptimizerMoments StoredRelativeBias SupportWitnessGG SupportWitnessLL T0ParityWitness TargetMap TeacherChart TemplateErrorGG TemplateErrorLL TemplateResidualGG TemplateResidualLL TrainingBiasPartition TrainingLabels TrainingMask1 TrainingMask2 TrainingMaskSchedule TrainingPoolSeed TrainingTrajectory YGG YLL
arrow AlongCoeffGG TemplateErrorGG
arrow AlongCoeffGG TemplateResidualGG
arrow AlongCoeffLL TemplateErrorLL
arrow AlongCoeffLL TemplateResidualLL
arrow ArchitectureRelation ForwardEvalGG
arrow ArchitectureRelation ForwardEvalLL
arrow ArchitectureRelation NamedInitialTensors
arrow ArchitectureRelation TrainingBiasPartition
arrow ArchitectureRelation TrainingTrajectory
arrow BasisFunctions Gram
arrow BasisFunctions RawInnerGG
arrow BasisFunctions RawInnerLL
arrow BasisFunctions TargetMap
arrow BasisFunctions TemplateResidualGG
arrow BasisFunctions TemplateResidualLL
arrow Clock SourceCheckpointBinding
arrow Clock TrainingTrajectory
arrow CoeffOff TargetMap
arrow CoeffParallel TargetMap
arrow CueDirection NamedInitialTensors
arrow CueMagnitude NamedInitialTensors
arrow DerivedRecordBinding DerivedCaptureStatus
arrow DiagonalReplayWitness DerivedCaptureStatus
arrow DormantBiasWitness DerivedCaptureStatus
arrow EvalForwardWorkGG DerivedRecordBinding
arrow EvalForwardWorkLL DerivedRecordBinding
arrow EvalPanel EvalForwardWorkGG
arrow EvalPanel EvalForwardWorkLL
arrow EvalPanel EvalTarget
arrow EvalPanel ForwardEvalGG
arrow EvalPanel ForwardEvalLL
arrow EvalPanel Gram
arrow EvalPanel PanelIdentityWitness
arrow EvalPanel RawInnerGG
arrow EvalPanel RawInnerLL
arrow EvalPanel TemplateResidualGG
arrow EvalPanel TemplateResidualLL
arrow EvalPanelSeed EvalPanel
arrow EvalTarget FiniteTargetPower
arrow EvalTarget TemplateErrorGG
arrow EvalTarget TemplateErrorLL
arrow EvalTarget YGG
arrow EvalTarget YLL
arrow EvaluationMask1GG DerivedRecordBinding
arrow EvaluationMask1GG EvalForwardWorkGG
arrow EvaluationMask1GG ForwardEvalGG
arrow EvaluationMask1GG SupportWitnessGG
arrow EvaluationMask1LL DerivedRecordBinding
arrow EvaluationMask1LL EvalForwardWorkLL
arrow EvaluationMask1LL ForwardEvalLL
arrow EvaluationMask1LL SupportWitnessLL
arrow EvaluationMask2GG DerivedRecordBinding
arrow EvaluationMask2GG EvalForwardWorkGG
arrow EvaluationMask2GG ForwardEvalGG
arrow EvaluationMask2GG SupportWitnessGG
arrow EvaluationMask2LL DerivedRecordBinding
arrow EvaluationMask2LL EvalForwardWorkLL
arrow EvaluationMask2LL ForwardEvalLL
arrow EvaluationMask2LL SupportWitnessLL
arrow EvaluationMaskScheduleGG EvaluationMask1GG
arrow EvaluationMaskScheduleGG EvaluationMask2GG
arrow EvaluationMaskScheduleLL EvaluationMask1LL
arrow EvaluationMaskScheduleLL EvaluationMask2LL
arrow EvaluationMaskSchedulePair EvaluationMaskScheduleGG
arrow EvaluationMaskSchedulePair EvaluationMaskScheduleLL
arrow ForwardEvalGG DirectionalSelectivityGG
arrow ForwardEvalGG PredictionsGG
arrow ForwardEvalGG SupportWitnessGG
arrow ForwardEvalLL DirectionalSelectivityLL
arrow ForwardEvalLL PredictionsLL
arrow ForwardEvalLL SupportWitnessLL
arrow FrozenNonBiasWeights ForwardEvalGG
arrow FrozenNonBiasWeights ForwardEvalLL
arrow FrozenWeights FrozenNonBiasWeights
arrow FrozenWeights SourceCheckpointBinding
arrow FrozenWeights StoredRelativeBias
arrow GeneratorVersion EvalPanel
arrow GeneratorVersion OrderedTrainingData
arrow Gram AlongCoeffGG
arrow Gram AlongCoeffLL
arrow Gram GramGate
arrow Gram OffCoeffGG
arrow Gram OffCoeffLL
arrow Gram TemplateErrorGG
arrow Gram TemplateErrorLL
arrow GramGate AlongCoeffGG
arrow GramGate AlongCoeffLL
arrow GramGate DerivedCaptureStatus
arrow GramGate OffCoeffGG
arrow GramGate OffCoeffLL
arrow GrammarAndScopeWitness DerivedCaptureStatus
arrow GroupAction BasisFunctions
arrow InitSeed NamedInitialTensors
arrow InitialMoments InitialState
arrow InitialRelativeBias BiasDriftDiagnostic
arrow InitialRelativeBias DormantBiasWitness
arrow InitialState InitialRelativeBias
arrow InitialState TrainingTrajectory
arrow InputLaw BasisFunctions
arrow InputLaw EvalPanel
arrow InputLaw OrderedTrainingData
arrow LabelNoise TrainingLabels
arrow LossObjective TrainingTrajectory
arrow MatchedBlockWitness DerivedCaptureStatus
arrow NamedInitialTensors InitialState
arrow NoTrainingWorkWitness DerivedCaptureStatus
arrow NormPolicy ForwardEvalGG
arrow NormPolicy ForwardEvalLL
arrow NormPolicy TrainingTrajectory
arrow OffCoeffGG TemplateErrorGG
arrow OffCoeffGG TemplateResidualGG
arrow OffCoeffLL TemplateErrorLL
arrow OffCoeffLL TemplateResidualLL
arrow OptimizerPolicy TrainingTrajectory
arrow OrbitPartition EvalPanel
arrow OrbitPartition OrderedTrainingData
arrow OrderPolicy OrderedTrainingData
arrow OrderedTrainingData TrainingLabels
arrow OrderedTrainingData TrainingTrajectory
arrow PanelIdentityWitness DerivedRecordBinding
arrow ParentUnitBinding DerivedRecordBinding
arrow PositionParameterMap ForwardEvalGG
arrow PositionParameterMap ForwardEvalLL
arrow PositionParameterMap NamedInitialTensors
arrow PositionParameterMap TrainingTrajectory
arrow PredictionsGG PredictionPowerGG
arrow PredictionsGG RawInnerGG
arrow PredictionsGG TemplateResidualGG
arrow PredictionsGG YGG
arrow PredictionsLL PredictionPowerLL
arrow PredictionsLL RawInnerLL
arrow PredictionsLL TemplateResidualLL
arrow PredictionsLL YLL
arrow PriorExclusionCommitment PanelIdentityWitness
arrow RawInnerGG AlongCoeffGG
arrow RawInnerGG OffCoeffGG
arrow RawInnerLL AlongCoeffLL
arrow RawInnerLL OffCoeffLL
arrow RingGeometry EvaluationMask1GG
arrow RingGeometry EvaluationMask1LL
arrow RingGeometry EvaluationMask2GG
arrow RingGeometry EvaluationMask2LL
arrow RingGeometry TrainingMask1
arrow RingGeometry TrainingMask2
arrow ShapeProfile EvalForwardWorkGG
arrow ShapeProfile EvalForwardWorkLL
arrow ShapeProfile ForwardEvalGG
arrow ShapeProfile ForwardEvalLL
arrow ShapeProfile TrainingTrajectory
arrow SourceCheckpointBinding DerivedRecordBinding
arrow SourceEligibilityWitness DerivedRecordBinding
arrow SourceMaskBinding SourceCheckpointBinding
arrow SourceWorkWitness DerivedRecordBinding
arrow StoredOptimizerMoments DormantBiasWitness
arrow StoredRelativeBias BiasDriftDiagnostic
arrow StoredRelativeBias DormantBiasWitness
arrow StoredRelativeBias ForwardEvalGG
arrow StoredRelativeBias ForwardEvalLL
arrow SupportWitnessGG DerivedCaptureStatus
arrow SupportWitnessLL DerivedCaptureStatus
arrow T0ParityWitness DerivedCaptureStatus
arrow TargetMap EvalTarget
arrow TargetMap SourceCheckpointBinding
arrow TargetMap TrainingLabels
arrow TeacherChart CoeffOff
arrow TeacherChart CoeffParallel
arrow TrainingBiasPartition BiasDriftDiagnostic
arrow TrainingBiasPartition DormantBiasWitness
arrow TrainingLabels TrainingTrajectory
arrow TrainingMask1 SourceMaskBinding
arrow TrainingMask1 TrainingBiasPartition
arrow TrainingMask1 TrainingTrajectory
arrow TrainingMask2 SourceMaskBinding
arrow TrainingMask2 TrainingBiasPartition
arrow TrainingMask2 TrainingTrajectory
arrow TrainingMaskSchedule TrainingMask1
arrow TrainingMaskSchedule TrainingMask2
arrow TrainingPoolSeed OrderedTrainingData
arrow TrainingTrajectory FrozenWeights
arrow TrainingTrajectory SourceWorkWitness
arrow TrainingTrajectory StoredOptimizerMoments
```

### C. Two-clock selected cross-change macro graph

`graph-model9-crosschange-off.admg` · SHA-256 `0fd1396ca2613cf4196cf72742d4b0ebc64c373a0dba926632d5744009992965`

```text
# Model9 proposed two-clock cross-change query. CrossChangeOff is a design-selected measured contrast, not a physical inference operator. Parent Q contrasts this coordinate on matched original GG and LL sources. No acquisition.
vertices ArchitectureRelation BasisFunctions CoeffOff CoeffParallel CrossChangeOff CueDirection CueMagnitude DerivedCaptureStatus DerivedRecordBinding DiagonalReplayWitness DormantBiasWitness EvalForwardWorkGG EvalForwardWorkLL EvalPanel EvalPanelSeed EvalTarget EvaluationMask1GG EvaluationMask1LL EvaluationMask2GG EvaluationMask2LL EvaluationMaskScheduleGG EvaluationMaskScheduleLL EvaluationMaskSchedulePair FiniteTargetPower ForwardEvalGG0 ForwardEvalGG128 ForwardEvalLL0 ForwardEvalLL128 FrozenWeights0 FrozenWeights128 GeneratorVersion Gram GramGate GrammarAndScopeWitness GroupAction InitSeed InitialMoments InitialState InputLaw LabelNoise LossObjective MatchedBlockWitness NamedInitialTensors NoTrainingWorkWitness NormPolicy OffCoeffGG0 OffCoeffGG128 OffCoeffLL0 OffCoeffLL128 OppositeEvalSelector OptimizerPolicy OrbitPartition OrderPolicy OrderedTrainingData PanelIdentityWitness ParentUnitBinding PositionParameterMap PredictionsGG0 PredictionsGG128 PredictionsLL0 PredictionsLL128 PriorExclusionCommitment RawInnerGG0 RawInnerGG128 RawInnerLL0 RawInnerLL128 RingGeometry SelectedCrossOff0 SelectedCrossOff128 ShapeProfile SourceCheckpointBinding0 SourceCheckpointBinding128 SourceClock128 SourceEligibilityWitness SourceMaskBinding SourceWorkWitness T0ParityWitness TargetMap TeacherChart TrainingLabels TrainingMask1 TrainingMask2 TrainingMaskSchedule TrainingPoolSeed TrainingTrajectory128
arrow ArchitectureRelation ForwardEvalGG0
arrow ArchitectureRelation ForwardEvalGG128
arrow ArchitectureRelation ForwardEvalLL0
arrow ArchitectureRelation ForwardEvalLL128
arrow ArchitectureRelation NamedInitialTensors
arrow ArchitectureRelation TrainingTrajectory128
arrow BasisFunctions Gram
arrow BasisFunctions RawInnerGG0
arrow BasisFunctions RawInnerGG128
arrow BasisFunctions RawInnerLL0
arrow BasisFunctions RawInnerLL128
arrow BasisFunctions TargetMap
arrow CoeffOff TargetMap
arrow CoeffParallel TargetMap
arrow CueDirection NamedInitialTensors
arrow CueMagnitude NamedInitialTensors
arrow DerivedRecordBinding DerivedCaptureStatus
arrow DiagonalReplayWitness DerivedCaptureStatus
arrow DormantBiasWitness DerivedCaptureStatus
arrow EvalForwardWorkGG DerivedRecordBinding
arrow EvalForwardWorkLL DerivedRecordBinding
arrow EvalPanel EvalForwardWorkGG
arrow EvalPanel EvalForwardWorkLL
arrow EvalPanel EvalTarget
arrow EvalPanel ForwardEvalGG0
arrow EvalPanel ForwardEvalGG128
arrow EvalPanel ForwardEvalLL0
arrow EvalPanel ForwardEvalLL128
arrow EvalPanel Gram
arrow EvalPanel PanelIdentityWitness
arrow EvalPanel RawInnerGG0
arrow EvalPanel RawInnerGG128
arrow EvalPanel RawInnerLL0
arrow EvalPanel RawInnerLL128
arrow EvalPanelSeed EvalPanel
arrow EvalTarget FiniteTargetPower
arrow EvaluationMask1GG DerivedRecordBinding
arrow EvaluationMask1GG EvalForwardWorkGG
arrow EvaluationMask1GG ForwardEvalGG0
arrow EvaluationMask1GG ForwardEvalGG128
arrow EvaluationMask1LL DerivedRecordBinding
arrow EvaluationMask1LL EvalForwardWorkLL
arrow EvaluationMask1LL ForwardEvalLL0
arrow EvaluationMask1LL ForwardEvalLL128
arrow EvaluationMask2GG DerivedRecordBinding
arrow EvaluationMask2GG EvalForwardWorkGG
arrow EvaluationMask2GG ForwardEvalGG0
arrow EvaluationMask2GG ForwardEvalGG128
arrow EvaluationMask2LL DerivedRecordBinding
arrow EvaluationMask2LL EvalForwardWorkLL
arrow EvaluationMask2LL ForwardEvalLL0
arrow EvaluationMask2LL ForwardEvalLL128
arrow EvaluationMaskScheduleGG EvaluationMask1GG
arrow EvaluationMaskScheduleGG EvaluationMask2GG
arrow EvaluationMaskScheduleLL EvaluationMask1LL
arrow EvaluationMaskScheduleLL EvaluationMask2LL
arrow EvaluationMaskSchedulePair EvaluationMaskScheduleGG
arrow EvaluationMaskSchedulePair EvaluationMaskScheduleLL
arrow EvaluationMaskSchedulePair OppositeEvalSelector
arrow ForwardEvalGG0 PredictionsGG0
arrow ForwardEvalGG128 PredictionsGG128
arrow ForwardEvalLL0 PredictionsLL0
arrow ForwardEvalLL128 PredictionsLL128
arrow FrozenWeights0 ForwardEvalGG0
arrow FrozenWeights0 ForwardEvalLL0
arrow FrozenWeights0 SourceCheckpointBinding0
arrow FrozenWeights128 ForwardEvalGG128
arrow FrozenWeights128 ForwardEvalLL128
arrow FrozenWeights128 SourceCheckpointBinding128
arrow GeneratorVersion EvalPanel
arrow GeneratorVersion OrderedTrainingData
arrow Gram GramGate
arrow Gram OffCoeffGG0
arrow Gram OffCoeffGG128
arrow Gram OffCoeffLL0
arrow Gram OffCoeffLL128
arrow GramGate DerivedCaptureStatus
arrow GramGate OffCoeffGG0
arrow GramGate OffCoeffGG128
arrow GramGate OffCoeffLL0
arrow GramGate OffCoeffLL128
arrow GrammarAndScopeWitness DerivedCaptureStatus
arrow GroupAction BasisFunctions
arrow InitSeed NamedInitialTensors
arrow InitialMoments InitialState
arrow InitialState FrozenWeights0
arrow InitialState TrainingTrajectory128
arrow InputLaw BasisFunctions
arrow InputLaw EvalPanel
arrow InputLaw OrderedTrainingData
arrow LabelNoise TrainingLabels
arrow LossObjective TrainingTrajectory128
arrow MatchedBlockWitness DerivedCaptureStatus
arrow NamedInitialTensors InitialState
arrow NoTrainingWorkWitness DerivedCaptureStatus
arrow NormPolicy ForwardEvalGG0
arrow NormPolicy ForwardEvalGG128
arrow NormPolicy ForwardEvalLL0
arrow NormPolicy ForwardEvalLL128
arrow NormPolicy TrainingTrajectory128
arrow OffCoeffGG0 SelectedCrossOff0
arrow OffCoeffGG128 SelectedCrossOff128
arrow OffCoeffLL0 SelectedCrossOff0
arrow OffCoeffLL128 SelectedCrossOff128
arrow OppositeEvalSelector SelectedCrossOff0
arrow OppositeEvalSelector SelectedCrossOff128
arrow OptimizerPolicy TrainingTrajectory128
arrow OrbitPartition EvalPanel
arrow OrbitPartition OrderedTrainingData
arrow OrderPolicy OrderedTrainingData
arrow OrderedTrainingData TrainingLabels
arrow OrderedTrainingData TrainingTrajectory128
arrow PanelIdentityWitness DerivedRecordBinding
arrow ParentUnitBinding DerivedRecordBinding
arrow PositionParameterMap ForwardEvalGG0
arrow PositionParameterMap ForwardEvalGG128
arrow PositionParameterMap ForwardEvalLL0
arrow PositionParameterMap ForwardEvalLL128
arrow PositionParameterMap NamedInitialTensors
arrow PositionParameterMap TrainingTrajectory128
arrow PredictionsGG0 RawInnerGG0
arrow PredictionsGG128 RawInnerGG128
arrow PredictionsLL0 RawInnerLL0
arrow PredictionsLL128 RawInnerLL128
arrow PriorExclusionCommitment PanelIdentityWitness
arrow RawInnerGG0 OffCoeffGG0
arrow RawInnerGG128 OffCoeffGG128
arrow RawInnerLL0 OffCoeffLL0
arrow RawInnerLL128 OffCoeffLL128
arrow RingGeometry EvaluationMask1GG
arrow RingGeometry EvaluationMask1LL
arrow RingGeometry EvaluationMask2GG
arrow RingGeometry EvaluationMask2LL
arrow RingGeometry TrainingMask1
arrow RingGeometry TrainingMask2
arrow SelectedCrossOff0 CrossChangeOff
arrow SelectedCrossOff128 CrossChangeOff
arrow ShapeProfile EvalForwardWorkGG
arrow ShapeProfile EvalForwardWorkLL
arrow ShapeProfile ForwardEvalGG0
arrow ShapeProfile ForwardEvalGG128
arrow ShapeProfile ForwardEvalLL0
arrow ShapeProfile ForwardEvalLL128
arrow ShapeProfile NamedInitialTensors
arrow ShapeProfile TrainingTrajectory128
arrow SourceCheckpointBinding0 DerivedRecordBinding
arrow SourceCheckpointBinding128 DerivedRecordBinding
arrow SourceClock128 TrainingTrajectory128
arrow SourceEligibilityWitness DerivedRecordBinding
arrow SourceMaskBinding SourceCheckpointBinding0
arrow SourceMaskBinding SourceCheckpointBinding128
arrow SourceWorkWitness DerivedRecordBinding
arrow T0ParityWitness DerivedCaptureStatus
arrow TargetMap EvalTarget
arrow TargetMap TrainingLabels
arrow TeacherChart CoeffOff
arrow TeacherChart CoeffParallel
arrow TrainingLabels TrainingTrajectory128
arrow TrainingMask1 SourceMaskBinding
arrow TrainingMask1 TrainingTrajectory128
arrow TrainingMask2 SourceMaskBinding
arrow TrainingMask2 TrainingTrajectory128
arrow TrainingMaskSchedule OppositeEvalSelector
arrow TrainingMaskSchedule TrainingMask1
arrow TrainingMaskSchedule TrainingMask2
arrow TrainingPoolSeed OrderedTrainingData
arrow TrainingTrajectory128 FrozenWeights128
arrow TrainingTrajectory128 SourceWorkWitness
```
