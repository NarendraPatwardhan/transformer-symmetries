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
