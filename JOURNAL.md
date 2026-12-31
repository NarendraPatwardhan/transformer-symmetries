# Transformer symmetries — scientific journal

This is the main journal of **one inquiry** into the causal mechanisms of symmetry-dependent learning. The branch histories retain the scientific protocols, actual observations and alternatives. This journal reconciles them against a single evolving structural causal model (SCM), rather than treating separate Git branches as separate theories.

The last completed common native stencil is [Model 11](./research/revision-011-candidate/graph-model11-native-stencil-candidate.admg): 181 vertices, 427 directed arcs. Its [observed findings](./research/revision-011-candidate/OBSERVED.md) remain unchanged. The following is a synthesis of the first parallel branch findings, not a new experiment or a claim that a merged executable graph has already been compiled.

## How the global model evolves

The common structural mechanisms are a time-indexed training state, an architecture and task, and a distinct frozen execution and measurement process. In schematic notation:

- $C$ is the typed experimental context: site geometry, attention support, positional policy, layer count, model shape, target law and resource regime.
- $S_0$ is the initialized state and optimizer state. $B_k$ is the ordered batch and $T(B_k)$ its target; the training intervention changes the loss or update operator $U$.
- $S_{k+1}=U(S_k,B_k,T(B_k),C)$ is the next state; changing this operator can change later states.
- $F(S_k,X;C,E)$ is the prediction under frozen evaluator policy $E$. Changing $E$ need not change training or learned state.
- Readouts are separately defined functions of prediction, target, panel, group action and scope. They are measurements, not causal mechanisms merely because they correlate.

The declared mechanisms are context-qualified. Circular bidirectional attention, triangular prefix attention, and alternative optimizer rules are different values or implementations of the same model variables. They are not interchangeable. The global ontology must distinguish their domains and conditional support; an inactive mechanism in one context is not evidence that an edge is absent in every context. Query-specific graph reductions are necessary because the full stencil includes unrelated mechanisms, resource and evidence guards.

### Entry 12 — first parallel branches, 31 December 2026

All three branches descend from the Model 11 public revision [fc441e2](https://github.com/NarendraPatwardhan/transformer-symmetries/tree/fc441e2f8fe3473447f56ed18cabb910c21501d5). Public publication copies disclose their actual chronology; the original prospects were recorded before acquiring outcomes.

| Scientific question | Branch finding, exact revision | Scope and evidence |
|---|---|---|
| Q1–Q2: when is breaking symmetry useful? | [Frozen output projection](https://github.com/NarendraPatwardhan/transformer-symmetries/blob/ea5bf09344581f98cc927a5cd0dfb15153542a1c/research/q12-symmetry-from-model11/OBSERVED.md) | Six **fresh independent** training blocks; partly cyclic target; projection raised risk in all six; calibrated shrinkage near zero. |
| Q3: where does NoPE acquire order information? | [Interior order calibration](https://github.com/NarendraPatwardhan/transformer-symmetries/blob/a01ed0ecd68cbfa6ceb9401da6043438751a192c/research/q3-nope-interior-calibration/OBSERVED.md) | One matched public-development calibration block; two attention masks; no discovery or transfer claim. |
| Q4: does a symmetry-preserving optimizer operation affect learning? | [One-step update-direction fork](https://github.com/NarendraPatwardhan/transformer-symmetries/blob/9f81b7d686ba8a8e45dd0b025ef38ddb3ff48c51/research/q4-optimizer-from-model11/OBSERVED.md) | Six original matched Model 8/11 seed blocks, twelve source states, fresh development panels; **zero new independent training units**. |

#### What we have learned

1. **Useful asymmetry is different from the amount of asymmetry.** The Q1–Q2 intervention establishes that retaining the learned non-equivariant component improved predictions of the partly asymmetric teacher. Mean raw MSE 0.19452 versus exact C8 output averaging 0.35395; paired difference −0.15943 (all six negative). The calibration policy retains 99.2% of the component. The component also contains target-orthogonal error: mean U=0.04753 of A=0.14289. The mathematical projection identity is a structural consequence; these numerical effects are local to the trained networks. No training-time penalty was assigned.
2. **Order sensitivity is not order competence.** In Q3 the causal prefix model beat the order-blind 0.500 error floor (0.46176); the bidirectional control remained essentially order-blind (0.50725). However, it recovered only 11.34% of the requested interior-order component, missing the predeclared 40% gate. Its additive behavior places increasing positive weight on later sites, instead of giving the two specified sites opposite signs. This is a calibration discrepancy, not identification of a positional circuit.
3. **A controlled update direction is not a full optimizer.** Q4 changed the direction of a single adaptive update while matching adaptive length per parameter tensor. The novel-teacher reverse-coordinate paired mean difference is −0.0000328, with both signs represented (3/6 each). This is not a stable directional advantage, not equivalence, and not a comparison of long-run optimizers. The same six original units are retained; they are not pooled with Model 11 as new independent trials.

#### Proposed shared-model reconciliation (not an empirical edge update)

| Existing global mechanism | Context-qualified refinement to retain | What remains unresolved |
|---|---|---|
| `TeacherChart`, `BasisFunctions`, `TargetMap`, `Predictions`, `RawInner`, `Y` | On a group-averaging evaluator, define projection and complement, target-aligned B and target-orthogonal U, and assigned retention policy t; these derive from the frozen prediction, group action and target. A future training regularizer belongs upstream in `LossObjective` and the gradient/update mechanism, not in the evaluator. | Does a supervised selective penalty change the learned function to suppress nuisance while retaining useful asymmetry? |
| `RingGeometry`, `TrainingMask1/2`, `EvaluationMask1/2`, `PositionalTying`, `LayerCount`, `Predictions` | Generalize site geometry and support to a context-indexed domain (circular versus ordered prefix); an equal-access terminal readout, no position channel and an interior contrast are explicit mechanisms/targets. Retain the output per-site behavioral projection as a measurement. Sensitivity to a swap and accurate signed order recovery are separate coordinates. | At greater depth, does order recovery improve, or does the broad recency pattern strengthen without acquiring the signed contrast? |
| `State_t`, `State_next`, `ParameterGradient`, `StoredOptimizerMoments`, learning-rate/decay policy, `LearnedState` | The assigned update-direction policy and matching norm act at the time-indexed optimizer step. Retain immutable common source state, each subsequent branch's own gradients/moments, and distinct forward evaluation on fresh panels. | Do direction effects accumulate or cancel across successive matched batches? Does this depend on depth? |

These are alignments and mechanistic refinements to be reviewed in the next common model revision. They do not assign posterior edge probabilities, imply natural mediation, or make all branches share an empirical population. We preserve every qualified finding and the formal/empirical distinction.

## Scientific direction for the next parallel cycle

- **Depth and NoPE:** compare a small matched set of depths without changing the target or introducing positional encoding, with actual compute/exposure reported. Establish enough signed interior-order competence before interpreting donor-state or readout interventions.
- **Training-time symmetry regularization:** intervene on the training objective, keeping supervision and work matched, to test whether target-orthogonal variation can be reduced without removing the target-aligned learned component. Evaluate both learned predictors under the same output policies.
- **Optimizer dynamics:** extend the controlled direction intervention over a short sequence of ordered minibatches, each trajectory using its own current state and moments; test accumulation versus cancellation. Keep the underlying source-unit identity.

These are scientific directions, not a fixed execution schedule or run authorization. Each branch selects its next discriminating experiment, records the exact question, mechanisms, competing predictions and evidence eligibility before acquisition, and returns a reviewed finding to the common journal. The cross-cutting fifth charter question (comparative efficiency of causal research policies) needs a separate prospective matched comparison; it is not established by having three branches.

## Merge rule

A branch finding is integrated only after:

1. Its exact source, prospective question, intervention, measurement, allocation, receipts and independent verification are recoverable.
2. Its graph variables are mapped to shared identities with explicit contexts. Introduce a new variable only when it describes an actual distinct mechanism or readout; distinguish structural, empirical, latent and provenance edges.
3. Independent units, evidence dependencies and source-state reuse are explicit. Do not double-count observations across branches or silently transport effects to a new depth, task or geometry.
4. Supported refinements, contradicted predictions, unresolved alternatives and scope limitations remain visible. Competing hypotheses and uncertainty are not replaced by consensus prose.
5. The common graph revision is versioned and checked; query-local compilations preserve their assumptions, guards and evidence scope. The previous graph and branch histories stay immutable.

Git branches are permanent experimental histories. This journal and the reviewed common causal model are their scientific integration, not an automatic union of graph edges or a vote over hypotheses.

### Entry 13 — learning mechanisms, 31 December 2026

Two actual controlled studies completed and passed independent scientific and public-release review. The common Model 11 historical graph is unchanged; the following is evidence-led refinement of its mechanisms rather than a new set of disconnected inquiries.

#### 13a. Orthogonality in output risk does not guarantee independent learning (Q1–Q2)

[Selective symmetry regularization: protocol, observed results, reproducible code and Lean algebra](https://github.com/NarendraPatwardhan/transformer-symmetries/blob/69048dac78627710238e7282048960974bddbc12/research/q12-selective-v2/OBSERVED.md).

Both arms receive identical ordered two-view training input and supervision. The extra training penalty, assigned λ=0 versus λ=.5, acts on the prediction-difference residual orthogonal to the target-difference direction. Each of six fresh independent matched blocks trains two networks. Calibration selects a frozen output retention fraction before assessment on a separate panel.

For finite full cyclic orbits the exact held-out risk is $R(t)=C+P(1-t\alpha)^2+t^2 U$, where $\alpha=B/P$, $U=A-B^2/P$, C is invariant error, A is learned breaking power, B its inner product with target breaking, and P is nonzero target broken-symmetry power. P=0 has a separate guarded identity. The algebra and finite C8 pair relation have been checked in Lean; the learned quantities remain empirical.

| Quantity (six block means) | Sham | Selective | Paired Δ |
|---|---:|---:|---:|
| Orthogonal breaking energy U | .04712 | .02292 | −.02420 |
| Useful target alignment B | .17075 | .12515 | −.04560 |
| Useful amplitude α | .66729 | .48854 | −.17875 |
| Aligned squared error | .02961 | .06862 | +.03900 |
| Invariant error C | .09301 | .08915 | −.00387 |
| Calibrated assessment MSE | .16978 | .18068 | +.01090 |

U fell in all six blocks (paired SD .00738) and B fell in all six (paired SD .01241); calibrated risk increased in five of six. The U primary gate passed, the B preservation and risk gates failed, and C was preserved. Hard output projection still harmed both arms in all blocks.

**Causal statement.** ⟨G, two-view C8 task and fixed two-layer architecture⟩: do(λ=.5) versus do(λ=0) reduces nuisance breaking but also target-aligned learning and worsens calibrated assessment risk. These are matched total training-policy effects at the tested configuration, not identified path-specific effects. Output-space orthogonality does not imply parameter-space orthogonality: two output gradients u and v with uᵀv=0 can yield (Jᵀu)ᵀ(Jᵀv)=uᵀJJᵀv≠0, where J is the network's parameter-to-output Jacobian. Adaptive moment normalization may further alter coupling. This is a candidate learning mechanism, not a measured mediator. The next intervention jointly assigns target breaking power, depth, and the same two objective policies with early fixed-clock gradient/update diagnostics and separate calibration-to-assessment predictions. Distinguish shared-capacity competition from persistent parameter-gradient coupling rather than tune λ.

#### 13b. Architectural order sensitivity is not reliable learned addressing (Q3)

[Depth intervention: exact prospective plan, observed calibration and finite Lean color witness](https://github.com/NarendraPatwardhan/transformer-symmetries/blob/08c67f592f4bb2a1ba8ad4ee1c5c077100666ed1/research/q3-nope-depth-calibration/OBSERVED.md).

Assign two versus four layers of an inclusive causal-prefix NoPE Transformer. Keep width 16, two heads, signed interior-order target, equal-access terminal readout, task and training exposure fixed. Four layers necessarily increase parameters (4,304 to 8,528) and leading training forward MACs (164.3M to 326.8M); this is a fixed-exposure total depth contrast, not an iso-compute one.

In one fresh matched public-development calibration block, risk falls .45248→.38802 and recovered interior-order amplitude rises .10022→.21456. Neither passes the .40 competence threshold; the incremental .11434 increase also misses the .15 predeclared threshold. The four-layer per-site additive coefficients [.235,.095,.118,.200,.274,.333,.376,.409] strengthen broad later-site recency rather than the negative site-3 coefficient and positive site-6 peak required by the teacher. Nonlinear power decreases .00957→.00467.

A separate Lean finite witness on all 256 sign payloads shows that normalized predecessor-color refinement distinguishes nine terminal classes at its first step but all 256 at its second. This exact finite combinatorial fact (using native_decide, with its compiler trust assumptions) removes a coarse color-collapse obstruction; it neither proves finite-width trained representation nor turns 256 payloads into independent training units.

**Causal statement.** ⟨G, ordered-prefix NoPE and fixed exposure⟩: do(LayerCount=4) versus do(LayerCount=2) improves the single matched calibration without demonstrating selective interior addressing. The global model must distinguish structural reachability and context-dependent distinguishability from the learned position response. Next assign depth crossed with an explicit anchor-cardinality manipulation, with the same payload and terminal access, rather than repeatedly increasing depth.

#### Reconciliation

Both findings require the same distinction between what information is permitted by a structural architecture, how the objective and state-update mechanism turn that information into a learned function, and what the frozen measurement reveals. Model 11's context remains a valid special case. The next common revision will encode generalized site geometry, active layer indices and selected final states, paired input/target transformation and loss gradients, and distinct group-projection assessment/calibration. A time-indexed optimizer update belongs to the same structural state recurrence. Evidence and operational guards are not physical causal effects. No arbitrary node or edge probability is assigned; paired empirical uncertainty and competing structural explanations remain scoped to observed regimes.

These outcomes are informative constraints, but do not settle the original Q1 iso-resource statistical efficiency, Q2 optimum soft-breaking, or Q3 mechanism questions. They motivate coherent new interventions. Q5 comparative research-policy efficiency is untested.

Actual end-to-end campaign wall time was 246.97 s for Q3 and 292.58 s for Q1–Q2. The physical campaigns overlapped; the acquisition and durable evidence overhead still exceeds the target. No synthetic timing or replay is counted as a scientific result.

#### 13c. Optimizer feedback changes total risk without a stable directional advantage (Q4)

[Eight-step native optimizer trajectory: prospective protocol, observed results and source](https://github.com/NarendraPatwardhan/transformer-symmetries/blob/be941a73e322fb11e7960753c2fb031c91f7eaa4/research/q4-optimizer-trajectory/OBSERVED.md).

From each of twelve historical clock-32 source states, compare native AdamW against the alternative whose first-moment direction is rescaled to the norm of its own native adaptive shadow update per tensor. Eight ordered minibatches, identical schedule and starting state, but each arm uses its own subsequent weights, gradients and stored moments. The same fresh panel measures both states at clocks 33 and 40. These are six original matched O/N independent units, no new independent training trials.

On the novel teacher, the signed native-minus-matched off-coordinate contrast was −.00002245 at clock 33 and −.00019645 (SD .00094125, 3/6 negative) at clock 40. Mean per-block absolute contrast grew .00022439→.00072021, four of six magnitudes increased and three signs reversed. On the other teacher, absolute contrast grew .00032177→.00166730, all six magnitudes increased and three signs reversed. Thus feedback amplifies heterogeneity without establishing that native preconditioning preferentially learns the reverse component.

The novel-teacher **total MSE** contrast grew from −.00012458 (four of six negative) after the first step to −.00520116 (all six negative) at clock 40; the growth in advantage was negative in all six. On the other teacher, final MSE contrast was −.00421695, four of six negative. This secondary endpoint offers bounded evidence for a total risk benefit of native AdamW over the particular norm-matched alternative in these source states, not a population-wide optimizer comparison. It does not identify which error component was repaired. Actual complete campaign time was 345.17 seconds; the performance goal is still not satisfied.

**Causal statement.** ⟨G, historical local-attention sources and eight common ordered batches⟩: do(update-direction rule) changes the learned trajectory, with increasing heterogeneous off-coordinate divergence and a consistent bounded-horizon novel-task total-risk difference. No stable signed directional effect was established. The next architectural investigation separates mean projection from energy normalization using three pointwise normalization policies with identical affine parameterization and fixed spatial symmetry. This asks which symmetry-preserving computational mechanism changes target-aligned learning, not which optimizer wins a leaderboard. The global SCM retains a single state recurrence and treats paired readouts as evidence of its intervention, not as separate permanent worlds or new units.

### Entry 14 — common structural revision 12: context-indexed causal mechanisms

[Common structural model, source generator, actual context graphs, proof obligations and scoped evidence](research/common-scm-012/README.md).

The new candidate is independently reviewed and published as the shared structural revision. It reconciles the three completed research paths without treating their different geometry, targets, source populations or measurements as interchangeable. It is not a new experiment or blanket authorization of future profiles. Model 11 and all branch protocols retain their original bytes and scientific chronology.

The common state equation is a composition of the actual indexed forward/backward function, chosen loss, ordered batch stream and optimizer update. A frozen evaluator reads the resulting state under its assigned support and output policy. For a registerable fixed context, the training fold is an explicit function of the whole ordered stream and initial state; its detailed one-step template remains separately inspectable. For the eight-step optimizer trajectory, time is explicitly unfolded. The two measured update-policy responses are a comparison of the same original sources, not two permanent independent populations.

| Actual graph representation | Vertices | Directed arrows | Relevant query ancestors |
|---|---:|---:|---:|
| Model 11 exact compatibility projection | 181 | 427 | Original scope preserved |
| NoPE depth fold/evaluator | 79 | 159 | 68 / 128 |
| Selective objective and frozen C8 assessment | 82 | 159 | 65 / 110 |
| Update-direction trajectory (single-world) | 114 | 284 | 97 / 226 |
| NoPE indexed training step | 72 | 153 | Composed within fold |
| Two-view indexed training step | 60 | 109 | Composed within fold |

There are 333 concrete registered names mapped to 218 shared variable families including indexed and historical families. That is not the vertex count of a union graph. The original Model 11 alias projection round-trips its exact 181 vertices and 427 edges, while the actual context-specific graphs preserve the physical dependencies relevant to their different queries.

The existing causal compiler has compiled all three actual questions. The Rust generator and clean regeneration reproduce the scoped graph reports, and Lean has checked the emitted topological ranks and finite no-directed-path obligations: protected assessment cannot select the calibration policy, assigned penalty cannot select training inputs, and a future optimizer update cannot change its historical source or ordered stream. These are graph-level obligations, not proofs of learned numerical dynamics or latent-confounding absence.

To retain measured uncertainty without fabricating weights for deterministic structural arrows, the revision records scoped effect-sign evidence. Under an explicitly assumed exchangeable Bernoulli sign model with Beta(1,1) prior, six negative signs in six comparable independent matched blocks give Beta(7,1), posterior mean 7/8 and equal-tail 95% interval [.590,.996]. Five of six signs give Beta(6,2), mean 3/4, interval [.421,.963], while three of six give Beta(4,4), mean 1/2, interval [.184,.816]. The assumptions and prior sensitivity are explicit; outcomes sharing the same blocks are not independent probability estimates, and one NoPE calibration block is not assigned a seed-population sign posterior. An effect-sign parameter is not the probability that a graph edge exists.

This revision is the common structural basis for mapping subsequent reviewed mechanistic changes. New anchor-cardinality, target-power/depth–objective, and normalization interventions retain their own prospective scope and evidence. A valid shared ontology does not imply a causal transport theorem for every future context.

### Entry 15 — a learned positional cue and a measured gradient conflict, 31 December 2026

The next two independent research paths completed 24 and 48 native training assignments respectively. Their additions refine the same context-indexed structural model. The observed studies are published; the next common model amendment will reconcile their actual mechanisms without silently changing Model 12 or the still-prospective normalization study.

#### 15a. A causal NoPE network can learn dependence on a count-dependent operator without learning robust selective addressing

[Anchor cardinality: actual matched depth × anchor policy, full frozen interventions, forecast evidence and Lean witnesses](https://github.com/NarendraPatwardhan/transformer-symmetries/blob/f2cfad03065c3df98f42f521929eb3b5e134812c/research/q3-nope-anchor-discovery/OBSERVED.md).

At fixed eight-payload sign task and complete terminal access, the three data-query policies are withheld anchor W, a single visible anchor S, and compensated anchor C, which adjusts anchor mass by available prefix cardinality. The latter preserves an extra input channel but cancels ideal homogeneous-prefix mass dependence on count. Exact rational cross-product identities and strict-decrease theorems are checked in Lean; the actual homogeneous attention-mass guard verifies the intended implementation. This is not a theorem that a network will learn positional addressing.

Four independent matched blocks cross two depths and the three training policies (24 real trained states). Every native frozen network is evaluated under all three operator choices (72 panels, not 72 independent training units). Let Q(W_s,e) denote signed interior-order amplitude on weights acquired under source policy s and evaluated under e. The primary evidence of dependence is the source × evaluation interaction, not the native diagonal alone.

| Signed amplitude contrast | Depth 2 | Depth 4 |
|---|---:|---:|
| Native single minus compensated | +.0911 (4/4 positive) | +.0493 (4/4 positive) |
| Frozen S minus C on S-trained state | +.1188 (4/4 positive) | +.1178 (4/4 positive) |
| Frozen S minus C on C-trained state | −.00361 | +.00626 |
| Source × evaluator interaction | +.1224 (4/4 positive) | +.11154 (4/4 positive) |
| Native compensated minus withheld | −.0348 | −.0812 (4/4 negative) |

At depth four the total native S−C difference +.04932 decomposes exactly into the same-state expression difference +.11780 plus the source-training effect under common C evaluation −.06848 (all four negative). This is one controlled decomposition; the alternate reference is also retained. It is not a natural indirect effect.

The count-dependent operator is being used by the network that learned under it. Yet removing this evaluation cue exposes worse robust/common-operator response in the S-trained state than in the C-trained state, and the withheld depth-four arm actually has the highest mean order amplitude (.2168) and lowest risk (.4485) of the native arms at that depth. No native arm meets the original signed interior competence or site-specific sign/peak gates (0/24), and no registered material +.15 mean gate passes. The locked forecast families each miss parts of the joint observed response; their coordinate counts are not evidence units or posterior probabilities.

**Causal statement.** ⟨G, ordered-prefix NoPE, fixed terminal access and anchor mass intervention⟩: single-visible training increases reliance on the count-dependent evaluator, but it does not produce reliable selective interior location learning, and its common-operator training effect can oppose its native expression effect. The next question is whether the recency-shaped response reflects a broader mode-specific inductive preference instead of an arbitrary failure at sites 3 and 6. Equal-energy orthogonal interior ramp and residual target modes, a prospectively specified fixed-clock local mode-response diagnostic, and a frozen readout replacement directly test that explanation; any source-bound layer-specific replay must retain actual checkpoint custody and the same terminal access.

#### 15b. Nuisance suppression and useful target alignment are coupled in the shared parameter space

[Matched target-power × depth × objective factorial: actual gradient and adaptive-update diagnostic](https://github.com/NarendraPatwardhan/transformer-symmetries/blob/2154c532ad4f3334a4644b08568d278700cae97f/research/q12-factorial-v3/OBSERVED.md).

The new matched factorial assignments are target broken-symmetry power p=.25/.75, two/four blocks, and sham/selective objective λ=0/.5; six fresh matched blocks, 48 completed endpoints. Every context's selective arm reduces orthogonal energy U and also lowers useful target amplitude α, in every matched block.

| Target p | Depth | ΔU | Δα | Δ calibrated risk |
|---:|---:|---:|---:|---:|
| .25 | 2 | −.02265 | −.14673 | +.01610 |
| .25 | 4 | −.02511 | −.16731 | +.01195 |
| .75 | 2 | −.07251 | −.18810 | +.08109 |
| .75 | 4 | −.05619 | −.13734 | +.04365 |

The greater depth moderates the loss of useful alignment at high target power (+.05076), but not at low power (−.02058). Risk worsens in 20 of the 24 matched context pairs and all twelve high-power pairs. These are four contexts within six independent blocks, not independent samples for each observation.

For the first time, this branch measured the relevant shared-parameter conflict itself. At fixed clock 32 the mean cosine between aligned and nuisance parameter gradients is −.297 (40/48 negative histories); at clock 128 it is −.729 (48/48 negative). The two output directions are orthogonal by construction, but the parameter derivatives need not be. At each fixed current state and identical stored moments, the native same-state Adam twin comparison with/without the nuisance penalty reduces the nuisance on a distinct adjacent training-only batch in every history at both clocks. Its aligned error increases in 41/48 histories at clock32 and all48 at clock128 (late mean +.005595, nuisance mean −.017236). This is an actual controlled local effect of the assigned optimizer step on adjacent-batch prediction, not proof that this local response mediates the entire difference between separately learned endpoint states.

Independent calibration predicts the sign of raw-minus-hard projection correctly in all 48 outcomes, with mean absolute predicted-versus-assessment contrast error .02052; every raw condition beats hard projection and 44/48 calibration policies choose full retention. These predictions are a mathematically grounded out-of-panel test of the response identity, not a demonstration of general model transfer.

**Causal statement.** ⟨G, matched task power/depth/two-view objective, fixed-clock shared histories⟩: selective training consistently reduces nuisance but harms alignment; local same-moment adaptive updates exhibit the same conflicting effect on a distinct adjacent batch. Depth can mitigate high-power harm, but does not generally remove it. A more discriminating constructive test is not another penalty-strength sweep: compare the sham and selective objective with a known pre-optimizer conflict projection and a guard on the actual adaptive displacement relative to the sham. A first-order half-space projection can preserve the target-aligned directional derivative at the same state; actual finite updates and retrained assessment must still test whether it improves learned outcomes.

#### One theoretical direction

Let φ_j be specified orthogonal response modes and J the current parameter-to-output Jacobian. Their parameter gradients g_j=Jᵀφ_j induce a local response Gram matrix K_jk=⟨g_j,g_k⟩, or g_jᵀDg_k under a fixed positive preconditioner D. A local linear gradient step couples modal errors through these terms even when output modes are exactly orthogonal. Architectural geometry, anchor mass, layer count and pointwise normalization can alter J; the optimizer changes the actual displacement under state-dependent moments. Thus structural distinguishability, local directional learnability, and finite trained response are related but distinct causal questions. For adaptive AdamW the measured same-state twin is stronger evidence than treating D as a fixed linear map. No local derivative identity proves a finite whole-training mechanism or justifies a new inferred mediation edge. The next shared structural revision retains diagnostics as measured readouts and the local response operator as a scoped hypothesis.

Actual complete measured acquisition E2E was 460.17s for Q3 and 557.39s for Q12. Existing exact compact single-head coordination enabled overlapping physical workers but external reservation and evidence custody remain the dominant time costs. These timings do not satisfy the desired two-minute total; no synthetic replay is counted as a new scientific result.

#### 15c. Normalization can improve the relevant target fit while increasing irrelevant output energy (Q4)

[Nested normalization intervention: prospective protocol, actual reads, native source and Lean site-map commutation](https://github.com/NarendraPatwardhan/transformer-symmetries/blob/8449d77291fd9b201411cd0dc91a3f659bcdd41f/research/q4-normalization/OBSERVED.md).

At fixed circular local attention, shared spatial parameters, depth and training exposure, the three assigned pointwise channel rules are A=(x−μ)/√(σ²+ε), B=(x−μ)/√(σ²+μ²+ε) and C=x/√(σ²+μ²+ε), with the same affine parameterization. A→B changes denominator rule while leaving centering intact; B→C changes the numerator's mean projection while retaining the second-moment denominator formula. Learned states differ, so B→C does not hold the realized denominator equal during training. Six fresh matched independent blocks cross O/N and all three normalization policies, 36 actual training endpoints. A shared pointwise site map commutes with site reindexing; the checked Lean theorem is structural, not a proof of equality of learned dynamics.

The N signed reverse-amplitude gain contrast B−A is −.00179228 (sample SD .00456329; one positive/five negative) and C−B is +.00178913 (SD .01237017; three positive/three negative). A and C mean gains are essentially equal (.0378793 versus .0378761). The larger C−B absolute contrast exceeds the B−A absolute contrast in five of six blocks, but the preregistered material signed reverse-selection gate does not pass.

The actual finite target-subspace decomposition reveals a more informative trade-off:

| C−B contrast | N | O |
|---|---:|---:|
| In-template projection error | −.00706271 (5/6 negative) | −.00618159 (5/6 negative) |
| Orthogonal residual output power | +.00748662 (5/6 positive) | +.00451993 (mixed) |
| Total risk | +.00042391 (mixed) | −.00166166 (mixed) |

Thus the mean-channel operation can improve fit within the relevant target span while adding extraneous error that cancels much of the benefit in total loss. B−A increases final-site preaffine mean-energy fraction in every block for both teachers (mean +.014627 N, +.013533 O); the first-site fraction changes little. These physical readouts are distinct, and the change in energy is not an identified mediator of the risk contrast.

**Causal statement.** ⟨G, same hard spatial group and matched finite training exposure⟩: changing a channel-normalization function alters the decomposition of learned prediction error even where total risk and signed reverse-coordinate advantages do not establish material superiority. The next controlled comparison decomposes expression at a frozen source: independently toggle the mean numerator contribution at internal normalizers and the final readout normalizer under the B/C denominator formula, with source B/C training crossed with the two evaluator actions. At the final-site-only toggle, antecedent feature tensor and denominator are identical, so the direct readout effect has an exact algebraic form; internal interventions can change downstream states and denominators. That distinction can localize expression of the mean channel without treating it as natural mediation or claiming that frozen probes identify formation. It reuses the actual retained normalization source checkpoints and introduces no new independent training units.

Actual end-to-end normalization acquisition 227.84 seconds, reduced by the reviewed compact external authority path but still above the two-minute preferred limit.

#### Supplemental exploratory readout: the Q12 gradient conflict is distributed

[Post hoc grouped tensor contributions](https://github.com/NarendraPatwardhan/transformer-symmetries/blob/55245a11948e809ede10b44578b5fe2dab515df7/research/q12-factorial-v3/TENSOR_COUPLING.md).

The previously acquired parameter-gradient inner products at clock128 can be grouped by named tensor family without new training. On the high broken-power task, attention projections plus feedforward transformations account for approximately 53%/60% of the negative inner-product mass at depths two/four, while absolute position embeddings account for less than 16% in each context. This is a scale-weighted post hoc description of the same six matched blocks and repeated state histories, not proof of causal mediation by named layers. It strengthens the motivation to test an optimizer-space correction involving the actual shared parameter vector rather than only modifying the absolute-position coordinates.

### Entry 16 — common structural Model 13 and a local mode-response theory

[Integrated common revision 13, typed context amendments, evidence, query scopes and Lean obligations](research/common-scm-013/README.md).

Model 13 preserves the immutable prior Model 12 source graphs and branch scopes. Three actual experimental contexts add phase-indexed anchor policy and key mass, target broken-power/depth/penalty plus fixed-clock gradient and optimizer-step diagnostics, and normalization numerator/denominator rule with distinct initial/final measurement sites. The shared state, gradient, layer and evaluation families retain their meaning. The new structures compile for the actual assigned and frozen-source queries rather than constructing one flat supergraph or multiplying independent units.

| Actual context | Vertices | Directed arrows | Relevant query ancestors |
|---|---:|---:|---:|
| Anchor training/frozen evaluation | 84 | 172 | 73 / 142 (joint); 71 / 138 (frozen) |
| Anchor indexed training step | 72 | 152 | Within fold |
| Target power × depth × objective | 119 | 273 | 88 / 172 (total); 53 / 100 (same-state twin) |
| Factorial indexed training step | 75 | 152 | Within fold |
| Normalization rules × teacher | 96 | 199 | 77 / 142 |
| Normalization indexed training step | 60 | 118 | Within fold |

All five actual-scope compiler receipts reproduce byte-identically on a clean run. Lean checks the directed-path and chronological obligations, the ideal local response algebra and the shared-site commutation theorem; it does not prove that the measured network implements a proposed internal representation.

The distinct results now motivate a coherent local mode-response explanation. For a fixed finite panel, orthogonal target/output modes φ_j and actual current output Jacobian J define parameter-space directions g_j=Jᵀφ_j. Under the local linear approximation and a fixed symmetric nonnegative preconditioner D, the response matrix is K^D_jk=g_jᵀDg_k. The exact bilinear identities and fixed-D positivity are mathematical properties; the first-order response through that matrix is conditional on the local approximation. A learned Transformer with a causal mask, a specific normalization rule, a chosen depth and a particular parameter state need not have an isotropic or diagonal response operator in target-mode coordinates. Real AdamW updates also depend nonlinearly on the accumulated moments and gradient, so matched same-state adaptive displacement interventions are measured rather than equated with a fixed-D theory.

This distinction is scientifically useful: Q3's count-dependent operator effect and failed selective addressing constrain structural accessibility versus learned mode response; Q12's measured late negative gradient cosine and adjacent-batch adaptive twin give direct local evidence of conflicting responses; Q4's normalization mean-projection intervention changes the target-span versus residual error balance without changing hard spatial equivariance. Together they motivate a causal account of directional learnability under architecture and update policy. They do not prove one unmeasured mediator explains all three.

Scoped effect uncertainty remains attached to matched contrast evidence; conditional sign posteriors never become arbitrary edge weights. Source reuse, repeated clocks/contexts and measured validity checks remain explicit. Next actual studies distinguish orthogonal interior modes and frozen readout potential, test a constructive optimizer-space guard relative to ordinary gradient projection, and separate internal from final normalization expression on retained source states. Each requires its own prospective review and actual evidence; the public structural revision does not grant those acquisitions.

### Entry 17 — equal-energy interior modes have sharply different local learnability

[NoPE target-mode intervention: exact prospective target construction, native results, local gradient Gram, grouped feature readout and Lean witness](https://github.com/NarendraPatwardhan/transformer-symmetries/blob/335b0e3b5d7681004a9a7969c1e2225422675410/research/q3-nope-target-modes/OBSERVED.md).

We test a stronger explanation than a recency-shaped failure on two selected positions. In the fixed eight-sign prefix sequence with no anchor and equal terminal access, take a centered interior ramp R and the orthogonal residual L of the previous signed interior task. Both modes have zero endpoint coefficient, energy .5 and are orthogonal to the invariant component and each other; the exact coefficient arithmetic, prior target decomposition and finite grouped calibration/assessment split have a Lean witness. The assigned teacher is invariant I plus R or L. Matched exposure, width, heads, initial shared parameters and ordered inputs are preserved within each of four independent seed blocks, with two/four layers and both teacher modes (16 actual fits, four retained clocks).

| Depth | Learned R amplitude, R teacher | Learned L amplitude, L teacher | Paired gap | Risk R / L |
|---:|---:|---:|---:|---:|
| 2 | .62367 | .02084 | +.60284 (4/4 positive) | .23713 / .54516 |
| 4 | .72563 | .13582 | +.58980 (4/4 positive) | .17635 / .45163 |

Both R-training depths meet the component competence criterion in all four blocks; neither L-training depth does. Invariant recovery remains close to one. At fixed exposure, depth helps both modes but does not close their large gap. The early clock32 gap is .11276 at depth two (below .15 material criterion) and .45330 at depth four. These are matched target-mode effects in a finite task, not independent samples for each clock or an impossibility theorem about representation.

The actual Euclidean mode-gradient Gram adds a different kind of evidence. At initialization, relative diagonal preference (K_RR−K_LL)/(K_RR+K_LL) is .73369/.80706 for depth two/four, all four positive. At clock32 it is .95598/.80403 and at 256 .85400/.69457. The cross-mode correlation varies by clock and arm; it is not one constant coupling or the true state-dependent Adam metric. The architecture and parameterization exhibit strong local differential sensitivity before either target has been learned; this is a measured diagnostic, not yet an identified mediation path for learned endpoint failure.

An actual intervention on the frozen final readout uses a prospectively grouped split of the finite sign census, replacing the readout with a fitted linear map on the same terminal features. For L-trained depth two/four states the L-amplitude gain is only +.01229/+ .03630, below the limited linear-access threshold .05 and the predeclared .15 rescue. This narrows the simple readout-bottleneck explanation; it does not rule out nonlinear information or a different optimization. At initialization the grouped replacement recovers R amplitude .45008/.75531 but L −.00669/.01264. After L training, R remains accessible through the frozen replacement (.26258/.72211) although native R positive spillover is not established (−.025/−.068), and L remains weakly recovered (.03891/.21233). The studied split is a grouped readout calibration/assessment, not unseen training-population evidence.

**Causal statement.** ⟨G, no-anchor causal geometry, equal-exposure 2/4-layer matched assignments and orthogonal interior modes⟩: changing only the target mode from R to L sharply changes acquired task-specific response; increasing depth helps both but retains the asymmetry. Initial and later Euclidean sensitivities and the readout replacement narrow the explanation toward mode-dependent feature/sensitivity geometry, without uniquely identifying it. The next controlled displacement study uses actual retained parameters and measured VJPs rather than inventing missing Adam moments. Norm-matched mode directions and joint minimum-displacement first-order response correction $d=G^T K^{-1}\Delta$ (G's rows are the mode gradients, $K=GG^T$, nonsingular/condition guards and fixed target response) test finite changes in each mode and the parameter displacement required. This is a local causal parameter intervention from the same state, not an additional training trial or proof of a whole trajectory.

Full actual end-to-end wall time 330.01 seconds. Independent verification overlapped immutable pending archive custody; the measured controller after external prospective readiness was 125.937 seconds. The complete reported E2E still exceeds the desired two minutes. No duplicate acquisition.

### Entry 18 — a first-order optimizer-step guarantee is not a guarantee of better learning

[Guard policy comparison: exact sham, selective, gradient-projection and adaptive-displacement correction, actual six-block results](https://github.com/NarendraPatwardhan/transformer-symmetries/blob/9b50123c7c24e3db9347342f3a94ecd75b14aba5/research/q12-guard-v4/OBSERVED.md).

At target broken-symmetry power .75, two and four layers, compare four actual training policies at matched exposure: two-view sham, selective penalty, a standard pre-optimizer parameter-gradient conflict projection (PC), and a correction to the actual same-state adaptive displacement relative to the sham. The step guard projects the displacement difference onto a half-space defined by the aligned-error gradient and retains the native selective candidate moments. The PC policy instead changes the gradient passed to Adam and thus its resulting moment update. This is a distinction between computational rules, not a claim that the realized adaptive displacements or moments can be equal after different training histories. Existing gradient surgery and Adam metric-mismatch work are relevant prior art, not claimed novelty.

Six fresh independent matched blocks cross two depths and four policies (48 actual fits). The selected-risk outcomes are:

| Depth | Sham | Selective | PC | Step guard |
|---:|---:|---:|---:|---:|
| 2 | .389787 | .482017 | .339921 | .458404 |
| 4 | .516294 | .603448 | .531726 | .584152 |

Both guards improve over selective in every block at each depth. However the step guard's α recovery relative to selective is only +.02967/+ .02088 (depth2/4, below the registered .05 material recovery threshold). PC recovers +.24203/.11246 and dominates step guard in every matched depth/block comparison. PC lowers risk relative to sham at depth2 in all six; at depth4 its mean risk is higher than sham (+.01543), and worsens in five of six. PC lowers U relative to sham in all twelve context pairs. The six independently initialized blocks, not all twelve depth-specific pairs or 48 repeated diagnostic histories, are the statistical unit.

The exact geometric decomposition explains why a greater nuisance reduction did not imply better risk. For step guard minus PC at depth2, invariant error changes −.000027, aligned squared error +.166314 and retained nuisance −.047804, net risk +.118483. At depth4 these terms are −.007252, +.081838 and −.022161, net +.052425. PC minus sham reduces both aligned and residual error enough to lower risk by .049866 at depth2; its increased aligned error at depth4 overwhelms residual improvement, net +.015432. All 48 independent calibration sign predictions match the raw-versus-hard assessment direction (raw better in every history, retention t=1 in 47).

The stronger causal evidence separates three levels:

1. **Same-state infinitesimal geometry:** the actual rounded guard satisfies its registered training-batch directional dot sign in every late history, with zero fallbacks. PC's *actual Adam displacement*, after the pre-optimizer Euclidean projection, fails that sign intent in 22/48 late histories.
2. **Finite adjacent-batch transfer:** despite the step guard's exact directional sign, finite aligned error on the distinct adjacent training-only batch is worse than sham in 45/48 late histories while U falls in every one. Relative to native selective, PC and guard local late aligned improvements are very similar: −.005605 versus −.005636 at depth2; −.003833 versus −.004030 at depth4.
3. **Learned endpoint:** the two rules have divergent endpoint performance, with PC better than the step guard in all twelve depth/block pairs.

**Causal statement.** ⟨G, high target broken-power, matched depth/seed/exposure and assigned parameter-update policy⟩: a valid training-batch first-order displacement guard does not establish finite adjacent-batch safety or the expected superior retained-alignment trajectory. Here the pre-optimizer PC policy performs much better at the learned endpoint, despite weaker local sign control. This falsifies the strong constructive rival at this setting, not all possible adaptive geometry interventions. It also suggests the next *separable* mechanism question: from the same authentic retained state, independently choose actual parameter displacement from PC/step-guard candidate and retained optimizer moments from PC/native-selective candidate, preserving clock/ordered inputs. The pure diagonal and crossed choices over a fixed continuing horizon compare update direction with optimizer memory. Same displacement and different moments must give identical immediate parameters and output; later divergence is the object of the controlled memory-policy experiment. A real matched moment-state comparison requires the actual retained moment tensors and stream cursor, not reconstruction from weights, and does not by itself identify natural mediation of the original full training endpoint.

Actual full E2E was 462.92s, including verified all48 physical acquisitions and durable reference-only terminal evidence. The heavier native physical workload itself was 126.78s; the one-time controller verified exact canonical suffix reconstruction rather than copying all raw bytes again. The desired acceleration remains a system-level goal.

The Q1 charter question also remains explicit: test whether symmetry alignment improves statistical efficiency at genuinely comparable active parameter and work budgets, beyond the analytic group approximation floor. The next design uses one equal-dimensional positional embedding vector expanded via normalized constant, aligned balanced-step, or equally structured cyclic-shifted step profiles, crossing hard/allowed spatial symmetries with known target power, matched exposure and actual resource counters. This is a shared-ontology inquiry path, not a new unrelated research project.


## 19. Model 14: directional response, anchor localization, and cancellation by the normalization mean channel

**Shared revision.** [Common SCM 014](research/common-scm-014/README.md) retains Model 12 and 13 as exact historical contexts and maps the new actual mechanism identities into the same indexed state-transition ontology. The complete directed context and query graphs, physical node and edge glossary, compiler reductions, scoped effect-sign uncertainty, independently checked finite algebra, and registry parity checks are included. Its eight views contain 990 contextual vertex registrations and 2,258 contextual directed-arrow registrations, not that many unique global causal variables. The physical interventions, derived logical coordinates, and operational/validation witnesses are distinct.

**Q3, fixed-state directional control.** The previous equal-energy R/L target intervention showed the smooth interior direction substantially easier to learn in all four independent source blocks at both depths. We now tested the measured local Gram directly. A joint physical parameter-copy correction targeted equal first-order selected change with zero predicted alternate response; independent checks verified the actual rounded target to within a few parts per million. The residual L direction requires substantially larger Euclidean displacement: mean initial L/R cost ratios 3.06× and 3.38×, final R-trained 5.21× and 4.33×, final L-trained 9.64× and 3.43×. R joint fixed-state calibration responses were close to the requested change in every context and block. L failed both registered joint calibration gates in every final context; its assessment response reversed sign in all four final depth-two R-trained blocks (mean −.933 times its intended positive response). The result identifies the bounded *finite* response to a physical fixed-state intervention, not an Adam-mediated path, a universal neural tangent regime or mathematical nonexpressivity. Four original seed blocks, 48 nested retained snapshots, 192 physical evaluation conditions, no new training unit. Actual full E2E 224.58s. [Exact observed geometry](https://github.com/NarendraPatwardhan/transformer-symmetries/blob/a25b6c3b194ee5b670488f2d517aa82186ef8062/research/q3-nope-mode-displacement/OBSERVED.md).

The next controlled question follows from the actual discrepancy: comparing the original calibration derivative G with the actual assessment derivative H at the same state and smaller scaled copies of the old direction d separates the cross-group first-order mismatch (H−G)d_s from the finite remainder Δ_assess(s)−Hd_s. Reuse the already observed scale-one response, do not claim new independent evidence from re-reading it; this is a prospective next query, not measured here.

**Q3, first versus later anchor operator.** On 24 exact retained W/S/C sources crossed with four real frozen operators, all 12,288 prior all-C/all-S predictions replayed bitwise. At depth two the later-stack toggle has exactly zero terminal effect under the declared synchronous support and readout path; Lean verifies that finite structural exclusion. At depth four S-trained sources have first-at-C effect +.06952 (3/4 positive), later-at-C +.02976 (4/4 positive), interaction +.01852 (2/4 positive), total +.11780. Source training changes sensitivity to both operators; W-trained sources can also react to insertion, so evaluator sensitivity is not synonymous with acquired reliance. Four original blocks; no new independent training. Actual full E2E 269.89s. [Exact anchor pathway outcome](https://github.com/NarendraPatwardhan/transformer-symmetries/blob/9bc18ef9c393af0bd9ac570caefda55eae1f09e9/research/q3-nope-anchor-path/OBSERVED.md).

**Q4, normalization.** Restore 24 actual clock32 B/C trained O/N sources (six matched original units), assign internal and final B/C numerator independently in the evaluator, and ensure the final paired readouts share the *same* antecedent and numerical denominator. The mean-only direct channel's residual fraction outside the two-template span is 98.209%–99.997%, descriptive mean 99.730%. Yet the joint BB→CC MSE contrast reverses with source training: N B-trained +.039713, C-trained −.031560; C−B moderation −.071273 all six negative. O moderation −.089690 all six negative. Final N equal-order allocation moderator −.051324, internal −.019949 with mixed signs. The mean channel's actual error contribution is not just its residual squared energy: it also changes the inner product with the existing residual. The native direct mean term's exact algebra is checked in Lean and the actual f32 discrepancy is within the recorded bound. The N paired 2⟨r_B,r_d⟩ cross-term moderation is −.051638 and −.052196 at common internal B/C, both all six negative. A component almost entirely outside the teacher-template span can improve actual risk by cancelling part of the existing residual. No independent new training unit; actual full E2E 192.06s. [Exact frozen normalization outcome](https://github.com/NarendraPatwardhan/transformer-symmetries/blob/652d82af0b063a7de8b55301c72d546be5f6ce38/research/q4-normalization-pathways/OBSERVED.md).

The separate verified posthoc algebra from existing raw paired rows finds that the standardized residual alignment grows substantially more negative with C-training; scalar readout gain magnitude is actually smaller in all six paired sources in both charts while its sign is held. Hypothetical paired residual/feature/channel splices implicate the learned residual geometry and coadapted mean-feature orientation rather than mere gain amplification. Factor scales have a gauge and the in-panel scalar optimum is not a validated policy. These are computations on the previous actual data, not new physical interventions or independent units. [Posthoc algebra](https://github.com/NarendraPatwardhan/transformer-symmetries/blob/b91f9641e91c9a055bdcd93e44edeb5fdb4c89ba/research/q4-normalization-pathways/POSTHOC.md).

The next *formation* question is whether internal mean retention, final-loss exposure, or their interaction produces this negative overlap. The original source training jointly assigned internal and final numerator, so the present controlled evaluator study cannot identify these separate training effects. A fresh matched two-axis training factorial with common evaluator is registered prospectively; no results presumed. Likewise the Q12 direction-versus-optimizer-memory continuation is separately prospectively compiled around authentic prior source checkpoints, not a purported decomposition of the earlier total policy effect. The resource-matched Q1 symmetry-efficiency acquisition has subsequently completed all 54 original physical captures and independent replay-only verification of the preserved captures after an operational verifier defect; no additional native acquisition occurred. Its scientific contrast interpretation is a separate subsequent journal entry, not evidence incorporated retrospectively into this Model 14 revision.

The five original inquiry questions are explicitly tracked in Model 14. We now have finite controlled empirical claims for useful versus nuisance breaking, selective positional learning, and source-dependent normalization/optimization; the resource-matched Q1 estimate and comparative Q5 meta-research-policy evaluation are still not established. The shared causal model explains how these questions compose through state, local response and the finite learning transition, rather than reducing the inquiry to a model-ablation leaderboard.


## 20. Q1: matched active positional dimension reveals an orientation-specific learning effect

**Exact actual outcome.** [Report, source, graph scopes, Lean witness and actual paired evidence](research/q1-iso-profile/OBSERVED.md) answer the original Q1 in a controlled model family. This is a new empirical context of the shared Model14 lineage, not retroactively included in that previous structural revision. All six fresh independent matched blocks × nine assignments (54 actual logical fits) completed, with exact identical initial prediction bytes within each nine-arm block and all final competence gates passed. The H/A/G profiles use a single active 32-dimensional learned positional vector with equal norm-one rank-one expansion, exactly 16,896 active learned coordinates and matched training arithmetic/exposure. H is constant and enforces C8. A is the ramp-aligned balanced sign profile; G is its exact two-site cyclic shift, with identical spectrum/autocorrelation and active dimension. The teacher orientation remains fixed. Each profile is crossed with broken-power 0,.25,.75; actual four checkpoints and all eight physical cyclic views are retained.

The pure-teacher primary normalized recoverable invariant-area contrast, mean soft minus hard, is **+.0027756** (SD .0027431; 5/6 positive; paired t interval approximately [−.000103,.005654]). This is below the preregistered material .02 criterion, with all fits competent. The hard family's raw area benefit +.0038896 is modest; endpoint invariant error difference +.0158888 and nuisance difference +.0009129 show that the small endpoint difference is not exclusively a nuisance effect. Pure p0 A−G invariant-area control −.000769 lies within the prespecified ±.02 band.

The matched orientation effect is substantially larger: G−A broken-target normalized aligned-error area **+.1473876** at p=.75 (SD .0369380; all six positive; paired interval [.108624,.186152]); +.1003804 at p=.25 (SD .0515606; all six positive). At p=.75 the A/G endpoint aligned amplitudes are .419544/.035999 (H approximately zero), raw risk .514280/.821731/H .856657. A and G have normalized aligned error 1 at clock0, .998977/.999037 at update8, .994202/.996798 at update32, then .345349/.929647 at update128. Thus the major directional separation develops late under matched exposure; it is not an immediate difference in the initialized output.

**Causal statement.** ⟨equal active profile parameterization and actual work, teacher power and profile orientation assigned across matched initial tensors/data/assessment⟩: this finite family does not display the prespecified substantial hard-symmetry benefit for recovering an already compatible invariant target. It does exhibit a material orientation-specific effect on learned useful symmetry breaking between two exact shifted, equally dimensioned and spectrally identical profile families. The hard approximation obstruction remains separately accounted for. The result is not a universal efficiency or expressivity theorem.

The common model's next precise mechanism question can distinguish position-vector pullback J_v(s) from other parameter derivatives in the same source state. The profile admits a different tangent direction to the fixed asymmetric teacher, but no actual Q1 Jacobian intervention has yet shown that this explains the late learning separation; ordinary finite batches and changing representations can alter the gradient geometry. Query-context graph mapping and exact actual compiler/Lean scopes are included in [the shared family mapping](research/q1-iso-profile/GRAPH_MAPPING.md); future Model15 will incorporate these actual identities without duplicating clocks into independent global causes.

**Operational integrity.** All 54 native worker/evaluator captures succeeded at first execution. An independent post-capture wrapper failed because the sanitized path excluded Node, and the independent checkpoint checker also incorrectly used bare instead of the native domain-separated hash. Original immutable raw and failure evidence are retained. The corrected independent numerical verification replay reconciled the same existing charges and exactly original raw bytes, with no new training/evaluation acquisition, seed, or grant. Total actual measured E2E was **860.31 seconds** including the original operational failure and verification recovery. The substantive finding is now independently verified; the end-to-end target was not achieved. The real fix concerns capture/verification protocol and control-plane efficiency rather than interpreting an operational failure as scientific data.


## 21. Shared structural Model 15 — directional response and optimizer memory (31 December 2026)

[Model 15](research/common-scm-015/README.md) is an additive consolidation of the same indexed SCM. It integrates the already released equal-active-dimension Q1 study with the newly verified original Q12 memory/displacement continuation. The shared transition explicitly distinguishes the candidate computation, assigned weight and moment selectors, resulting learned state, and frozen evaluation. It also distinguishes a structural permission/obstruction from local response and repeated state formation. Previous models and research history remain unchanged.

**Actual Q12 intervention.** All 48 physical 32-update continuations start from twelve authentic native-selective clock-128 sources nested within the six previous matched blocks and two depths. In each source, the PC/guard weight candidate and PC/native-selective moment candidate are independently selected on every update. The first adopted weights and adjacent predictions are exactly equal across memory at fixed displacement, with first moments similarly equal across displacement at fixed memory. Nonetheless, at clock 160 changing only the recurring memory rule increases aligned gain by +.104347 to +.108801 across both depths and both displacement choices (all six blocks exceed the registered .02 margin in each context), and improves mean risk by .031283 to .044858 (five of six material improvements per context). Mean displacement and interaction effects are comparatively small, but not exact zero or established equivalent. The risk accounting shows increased nuisance/invariant error outweighed by improved aligned recovery. This is a conditional total effect of the assigned memory policy from authentic common sources, not a pure natural indirect effect of the earlier coupled policies or a universal optimizer theorem. [Observed report and exact paired results](research/q12-memory-v5/OBSERVED.md).

**Four-pillar reconciliation.** The immutable context and query registry retains Model 14's graph identities; new actual Q1/Q12 graph references, mathematical and compiler scope bindings, the exact 146-node/325-directed-arrow Q12 context inspector, 40 contextual effect evidence rows, and 12 context-specific Beta sign summaries are added. The Lean finite selector identity and observed first-state parity support the immediate separation while the repeated intervention measures the downstream effect. The postcapture operational interruption is recorded separately: all 48 original results and the exact recovery seal are verified, without any native rerun or new charge, but the canonical typed terminal append is deferred. No clean full campaign E2E timing is asserted.

**Pause and resume.** This is the saved scientific stopping point at the researcher's request. Q1's retained-state tangent diagnosis, Q3's derivative/finite transfer diagnostic, Q4's prepared internal/final normalization-formation factorial, and Q5's prospective equal-evidence prediction comparison are not acquired. Do not treat them as completed or reexecute existing observations. The private evidence/recovery checkpoint retains the exact original and recovered artifacts for safe later terminal reconciliation. Before commencing a subsequent inquiry on the new unified research API, verify actual end-to-end operation (including evidence preservation) against the 1–2 minute target rather than reporting a synthetic kernel or isolated phase benchmark.
