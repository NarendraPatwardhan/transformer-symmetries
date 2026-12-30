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
