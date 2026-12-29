# A single causal model of the Transformer

**Proposed global expansion of the transformer-symmetries inquiry**  
29 December 2026 · Scientific model design, not an experiment plan

This document extends the existing inquiry, rather than starting another one. The object of study is the **causal relationship between the structure of a task, the structure of a Transformer, the algorithm used to train it, and the functions the trained system acquires**. Model0 through Model5 are observations at particular slices of this object. Sliding-window attention, global attention, attention span, normalization, feedforward variants, objectives, optimization, and computational constraints are new coordinates of the *same* model, with the same evidence history.

There is no assertion that all these coordinates have already been implemented or varied. No new acquisition is selected. This is a proposed ontology, a specification of causal dependencies and intervention semantics, a mapping from the existing evidence, and a catalog of questions that become answerable as evidence accumulates.

## 1. What we want to know, not just what we want to compare

For a task family T and a model configuration A, trained by an algorithm O under a resource policy B, consider a vector of responses:

> Which functions is this system able to express? Which of those does training actually acquire? At what rate and cost? Which architectural mechanisms cause the acquisition or failure, and how far does that conclusion transport?

We should not simply produce a table of Transformer variants and their respective terminal losses. We want an evolving causal account that predicts the consequences of changing one *well-defined mechanism* or policy and recognizes the boundary of its evidence. For example:

- A Transformer can see a distant token but fail to learn to use it. A narrower sliding window can improve learning of a *reachable* relation by changing the competition between near and distant evidence.
- A gated FFN may accelerate a compositional function, although an ungated model with sufficient width can also express it.
- Changing pre-normalization to post-normalization may change the optimizer's stability region, not necessarily the relevant spatial symmetry.
- A teacher with more demand for a secondary component can induce *less* acquisition of it if acquiring the component depends on the evolving shared representation. This is a plausible direction suggested by Model5, not a fully confirmed response law.
- An architecture can lose at equal training tokens yet win under equal arithmetic work or wall time. Neither result contradicts the other, because the queries differ.

A genuinely general model must be able to represent those phenomena, invent new mechanisms when predictions fail, and make formal, conditional deductions about the cases already understood.

### Research precedent and novelty

Transformers with self-attention and positional information [Vaswani et al.](https://arxiv.org/abs/1706.03762), equivariant attention [Romero and Cordonnier](https://arxiv.org/abs/2010.00977), and the probabilistic analysis of symmetry-dependent learning [Lavie et al.](https://proceedings.mlr.press/v235/lavie24a.html) predate this inquiry. So do causal approaches to deciding which experiment to perform next [Elahi et al.](https://proceedings.mlr.press/v235/elahi24a.html). The intended novelty is not a categorical list of supported architectures, nor the application of Pearl's terminology to a conventional ablation. It is an experimentally discriminated, prospectively predictive causal learning theory that can evolve its vocabulary and determine which claims hold under novel interventions. The eventual paper must show something that survives tests against simpler explanations and matched-budget alternative acquisition strategies.

## 2. One model, many views: the types of its claims

A single model does **not** mean one fully instantiated DAG that every researcher tries to view at once. Think of one factored structural causal model with views indexed by context, event, layer, head, token, training step and evaluation protocol. Concretely, the model has three interlocking levels:

1. **Native dynamics.** The architecture is a typed computational program; the optimizer, initialization, input/target generation and numerical runtime turn that into an evolving state. They provide definitional equations. The token-connectivity graph follows from these equations, not from inference over edge presence.
2. **Scientific response mechanisms.** Native dynamics may be too expensive or opaque to solve over a population of hypothetical assignments. Here candidate laws compress that computation into learnability modes, route selection and use, update interference, feature formation, symmetry and signal propagation. They are hypotheses, not exact arrows simply because we gave them names.
3. **Measurement and inference.** An evaluator computes scoped quantities from actually acquired frozen states or executions. A whole-model posterior, if calibrated, compares scientific response laws, not the existence of obviously defined operations, and causal identification is checked under explicit graph and distribution assumptions.

Treat a variable's **semantic role** and **evidence status** separately:

| Role | Semantics | Allowed evidence status |
|---|---|---|
| Assigned | Directly configured control with a valid domain and intervention | assigned/fixed, varied, not instantiated |
| Derived | Deterministic mathematical/property view of specified parents | checked, unsupported, not evaluated |
| Native state | Parameter, optimizer, RNG, data cursor, intermediate tensor or resource state | captured, absent by construction, unmeasured, evaluated under protocol |
| Measurement | Observed statistic from a specified protocol, panel, units and artifact | acquired, planned, missing, invalid |
| Hypothesis / latent | Candidate mechanism or common cause not fully supplied by exact equations | proposed, confronted, contradicted, unresolved |
| Exogenous draw | Joint law for sampling, initialization, stochasticity and environment perturbation | design assumption, sampled, measured, unmodeled |

A deterministic operation may be exact in real arithmetic and only approximate under a numerical runtime; its type specifies which. An edge in the physical computation is not a learned causal effect; a bidirected edge in a causal projection means the particular graph hypothesis admits latent common causes. Neither a dashed edge nor a lack of a measurement should be mistaken for an edge probability.

### Global graph

```text
ENVIRONMENT / POPULATION                          SCOPED DESIGN
 site geometry, actions, data source, runtime  ──→ valid interventions, assignments
               │                                           │
               ▼                                           ▼
  TASK + DATA SPECIFICATION       ARCHITECTURE + INIT + NUMERICS
  target law; symmetry; inputs    typed block and operator recipes
  generator; tokenization         parameter-sharing and shape constraints
               │                        │           │
               │                  compile native     └──→ STRUCTURAL PROPERTIES
               │                  Program/State₀          reach, invariance, work
               │                        │                 information-limited risk*
               ▼                        ▼
  batches + target labels ──────→ forward tape / predictions
               ▲                        │
               │                        ▼
        data schedule       OBJECTIVE + GRADIENT CONSTRUCTION
               │                        │
               │                        ▼
              POLICY ←── resource counters, native state ──→ optimizer update
                                            │                     │
                               state_t ◀────┘           state_(t+1) ──┘
                                            │
                                            ▼
                          frozen state + evaluation intervention
                                            │
                                      measured responses
                              coefficients, risk, symmetry, costs,
                              function changes and native diagnostics
                                            │
                         ┌──────────────────┴────────────────────┐
                         ▼                                       ▼
             cumulative immutable evidence            competing explanatory SCMs
                         │                                       │
                         └────→ discrepancies and new questions ┘
                                      │
                                      ▼
                           prospective acquisition policy
```

All apparent cycles in training are resolved by event time. The acquisition loop is indexed by research revision r, distinct from training step t. Evaluation panels used to choose the next experimental design must not feed the optimizer of a completed run. Validation feedback *within* a training algorithm (early stopping, hyperparameter tuning, etc.) is possible only as an explicit control dependency from that split, with separation from the final assessment panel. `*Information-limited risk` and symmetry floors are restrictions on possible responses; the numerical number in a report is not an input into the training gradient.

## 3. Typed global registry

A useful rule for atomization is: **split a variable when two plausible interventions differ or when two scientific explanations make distinguishable predictions through its parts.** Tensor entries need not become a thousand independent scalar nodes. A typed tensor mechanism indexed by layer/head/parameter identity is an atomic intervention boundary when its internal coordinates are interchangeable under the relevant configuration. Split contextual variables and the training/data law with the same care as architectural variables.

The columns below specify one registry. Commas within an entry separate logical slots, unless a tuple is intentionally constrained (e.g. a normalized coefficient chart). Fixed historical controls remain present but are not given estimated causal effects.

### 3.1 World, task, data, and objective

| Module | Assigned declarations | Deterministic products / hypothesis and readout interfaces |
|---|---|---|
| Domain and geometry | sequence/site cardinality n, boundary conditions (ring/line/graph), modality, channel or alphabet, metric and oriented relations; train-length distribution; evaluation lengths | site set, distance matrix, directed adjacency, token mapping, legal domains for the architecture; length and distance distinct |
| Group action | input action representation, output action, domain and function space | actual group stabilizer of teacher/map/law, hard architecture group, equivariance probes; action must be defined before a symmetry statement |
| Teacher / target | latent generating process, dependency offsets/graph, interaction order, operator composition, coefficients in defined chart, absolute/relative origin, noise law | target function or conditional distribution; algebraic support and function class; target power, conditional/ANOVA or spectral components, oracle projections; no teacher is leaked to inference |
| Distribution | channel/site joint law, correlation and shift parameters, lawful support, latent variables, class mixture, sample source | exact or estimated marginal and joint statistics, task/source entropies, dependency length spectrum, conditional target informativeness; distinguish sample covariance |
| Data transformation | tokenizer/version or continuous input encoder, segmentation, packing, truncation, masking/corruption objective, augmentation group | actual token sequence, padding masks, augmentation orbit ID, causal label alignment and legality; token count depends on chosen preprocessing |
| Sampling / schedule | training split and orbit/source separation, sampling/reweighting distribution, unique pool, repeat/curriculum/order policy, batch formation and accumulation | ordered examples and token weights; repeated exposures vs unique examples; sampling independent of treatment only where design enforces it |
| Objective | per-example loss likelihood/squared error/cross-entropy, label shift, loss weighting and normalization, regularization terms and masks, auxiliary losses, distillation teacher role | batch labels and valid target outputs, loss and gradient (data vs regularizer separated); different objective values require common external evaluation |
| Evaluation | declared reference population, target-independent metric where appropriate, panel split, aggregation/unit, frozen operator recipe | risk vector, mode projections, calibration/perplexity, exact/approximate symmetry residual, uncertainty, run feasibility counts; report what is observed, not new implicit causes |

Task and objective remain separate. The same target map can be trained with a different loss, and the same loss can be applied to a different target map. “Difficulty” is not a universal scalar latent cause; define it in terms of actual quantities of the task and model class (known Bayes risk, compositional depth, sample complexity under an algorithm, predictive entropy, etc.). Symmetry of the input law does not entail symmetry of its teacher, nor does either entail symmetry of the learned weights.

### 3.2 Architecture

| Module | Independent choices where feasible | Derived/native quantities and interfaces |
|---|---|---|
| Structural skeleton | number and order of blocks, repeat/reuse schedule, hidden width, branching/residual wiring, parameter sharing, embedding/readout tying | computational DAG, named tensor schema, trainable/active/frozen parameter counts; architecture shapes restrict valid optimizer/state choices |
| Mixing family | attention, convolution, recurrent/state-space mixer, local/pooled/hybrid recipes per block | typed input/output states, cross-site paths and segment recurrence; different families are not all active siblings |
| Support topology | per-layer/head full/local/global/dilated/block/shifted/random/learned selection rules; orientation, radius, dilation, anchor/query/key sets, layer placement | static compiled Boolean masks; dynamic selected routes are descendants of data and state, selector's candidate reads matter; reach, distance, cut, path count |
| Score / position | absolute embeddings and tie maps, relative positional bias and parameterization, rotary frequencies/scaling, additive/other score map, score scale/temperature, normalization/top-k, distance decay/focal length | actual score tensor, admissible logits, softmax/gate probabilities, score rank and empirical attention entropy; do not identify value delivery from weight alone |
| Head and message schema | query heads, KV groups, head dimensions, shared/separate Q/K/V/O, near fine/far coarse resolution or pooling/landmark operator | Q/K/V and selected source states, sharing/replication maps, memory and bandwidth accounting; actual message rank and influence measured |
| Pointwise / feedforward | activation choice; dense/gated FFN; hidden size/expansion; bias; expert count; router specification/top-k/capacity/drop policy; auxiliary routing loss and load balance | active computation per example, expert assignments, router entropy/capacity, token-level activation sparsity, functional interaction order; total parameters ≠ activated compute |
| Normalization | LayerNorm/RMSNorm/etc.; pre/post/intermediate placement; normalization axes; learned gain/bias/epsilon | native means, variances, normalized features, scale and stability readouts; sequence-wide reduction adds a communication path |
| Residual / depth mixing | identity, projected or gated shortcut; init gain, residual scale; layer recurrence/shared weights; skip edges | explicit information paths, depth of unique transformations versus total visits, signal propagation; no fictional learned identity weight |
| Readout | tokenwise, pooled, causal language modeling output, tied/untied classifier, scalar or vector prediction | effective output site domain, target alignments, loss-compatible shape; global readout alters structural ancestors |
| Capacity and allocation | total/active parameter constraints, width:depth ratio, expert/group budget, training-freeze or adapter scope | compile feasibility before assignment; derive parameter counts, legal materialized tensors and support; “capacity” can mean several non-equivalent things |

This is a **dependent sum of valid typed recipes**. `Mixer=Attention` brings score, mask and head fields into existence; a different mixer may have different state and subfields. A “same width” or “equal parameter count” intervention is a constraint on the combination, not arbitrary independent assignments to dimensions and counts. We never infer nonexistent Q/K parents for a block with no Q/K.

Papers motivate these separations, not universal outcomes. [Shazeer's GLU variants](https://arxiv.org/abs/2002.05202) and [Switch Transformers](https://arxiv.org/abs/2101.03961) motivate FFN activation/gating/expert and router distinctions; [RMSNorm](https://arxiv.org/abs/1910.07467) and [Xiong et al.](https://arxiv.org/abs/2002.04745) motivate splitting normalization calculation, axes and placement. Sparse connectivity and positional designs are concrete architecture branches: [Longformer](https://arxiv.org/abs/2004.05150), [BigBird](https://arxiv.org/abs/2007.14062), [adaptive span](https://arxiv.org/abs/1905.07799), [ALiBi](https://arxiv.org/abs/2108.12409), [RoPE](https://arxiv.org/abs/2104.09864), [Transformer-XL](https://arxiv.org/abs/1901.02860). The relevant intervention is on a particular recipe, not an authoritative name.

**Focus deserves a typed family, not a single universal “focal-length” number.** Hard radius r (tokens), finite logit decay d/λ (λ in distance units), learned span or selection algorithm, actual effective mass/influence distances, and near/far message resolution are separate. [Focal self-attention](https://arxiv.org/abs/2107.00641) introduces coarse far interactions in vision; a numerical focal-distance parameter alone does not specify such an operator. [Mistral](https://arxiv.org/abs/2310.06825) and [Gemma 2](https://arxiv.org/abs/2408.00118) illustrate practical local or mixed schedules. None is a reason to reinterpret our existing trained models as having local attention.

### 3.3 Initialization, optimization, runtime and resources

| Module | Independent choices / declarations | Native state, derived accounting or evidence |
|---|---|---|
| Initial parameter law | per-group sampling family/scale, relative relation/cue initialization (presence, direction, amplitude, scope), exact checkpoint/warm start recipe, residual gains, shape alignment under matching | W₀ and parameter norm/activation statistics; effective cue distribution after actual score/mask not identical to cue amplitude |
| Trainability | objective, trainable group policy, freezing/adapters, gradient computation method, checkpoint/recomputation, dropout/data augmentation stochasticity | masks on eligible updates, actual gradient tape and deterministic or stochastic gradients |
| Optimizer | family with typed hyperparameters (SGD/momentum, AdamW, matrix-orthogonalized optimizer, or variant); named groups; moment resets/reuse; LR/decay schedule; clipping, accumulation/loss scaling | moments or family-specific buffers, step counters, effective preconditioned/orthogonalized update, norm/direction and actual loss decrease; decay convention separate |
| Numeric representation | dtype/encoding per parameter group and master copy, activations, accumulators, gradients, optimizer buffers, softmax, reductions, evaluation, storage and exported quantization | exact encoding/rounding/range policy, casts and scaling, effective arithmetic, saturation/overflow, kernel/backend choices |
| Runtime | hardware, device count, parallelization, communication, layout, kernels, cache policy, numerical determinism, start conditions | runtime traces, latency, throughput, memory movement, variability/failure, delivered numerical behavior; `FlashAttention` may preserve mathematical attention [Dao et al.](https://arxiv.org/abs/2205.14135) |
| Requested resource policy | primary clock (examples/tokens/updates/FLOPs/wall), stopping boundary, batch and accumulation, data supply; joint constrained allocation rule and failure policy | actual processed/unique examples, tokens, updates, MAC/FLOP counts with convention, measured wall time and peak memory, completion/status; preserve overruns and failures |
| Inference policy | frozen checkpoint or export, quantization & dtype choices, mask/window at evaluation, cache/recurrence, decoding policy/stopping or non-autoregressive readout | output law or deterministic predictions conditional on evaluation draws, generated length and cost; post-training interventions do not retrospectively change training |
| Native training state | not directly independent assigned knobs | named parameter tuple, optimizer buffers/counter, RNG/data/scheduler state, consumed budgets, previous decisions; a state patch specifies valid replacement and clock/context |

A family change changes mathematical update semantics. AdamW's decoupled weight decay is not just coupled L2 under adaptive gradients [Loshchilov and Hutter](https://arxiv.org/abs/1711.05101). A matrix-orthogonalized update may be applicable only to supported matrix groups; embeddings, biases and normalization can require different rules [Jordan, Muon](https://kellerjordan.github.io/posts/muon/). `do(optimizer=Muon)` alone is not scientifically complete without a named group policy and all required hyperparameters. Mixed precision likewise separates storage from arithmetic and master state [Micikevicius et al.](https://arxiv.org/abs/1710.03740); `do(dtype=BF16)` leaves ambiguous what operation changed.

**The premise is not that every declaration has a causal effect.** Hypotheses about the effects of individual factors are registered under the same known native dynamics and challenged using relevant interventions. That prevents the ontology from making an untestable “everything affects everything” claim.

## 4. Compositional equations and clock semantics

Let e denote a scientific environment, b an independent training block, a an arm (a valid joint experiment declaration), t an optimizer update and j a microbatch/event within that update. Layer ℓ, head h, and site i live inside a native forward call. Training weights vary over t, whereas the activations also vary with the particular sampled example. Reserve a different index r for the successive **research** revisions.

Use namespaced, typed declarations, for example:

```text
World[e]      = Geometry × InputLaw × TargetRecipe × NumericalEnvironment
Experiment[a] = valid(Architecture, Initialization, DataPolicy,
                      Objective, UpdatePolicy, RuntimePolicy, ResourcePolicy)
State[b,a,0]  = Initialize(Experiment[a], World[e], Draw[b].init)
Batch[b,a,t,j]= Sample(World[e], DataPolicy[a], State[b,a,t], Draw[b].data[t,j])

Program[a]    = Compile(Architecture[a], shapes, numerical policy)
Tape[t,j]     = Execute(Program[a], State[t].weights, Batch[t,j], Draw[b].stoch[t,j])
Labels[t,j]   = Generate(TargetRecipe[e], Batch[t,j], Draw[b].labels[t,j])
Loss[t,j]     = Evaluate(Objective[a], Tape[t,j].prediction, Labels[t,j])
Gradient[t,j] = Backward(Program[a], Tape[t,j], Loss[t,j], allowed_groups)
Delta[t], NewOptimizerState[t] = Update(UpdatePolicy[a], State[t], Aggregate(Gradient[t,*]))
State[t+1]   = CommitStep(State[t], Delta[t], NewOptimizerState[t], actual events)
Stop[t+1]    = StopRule(ResourcePolicy[a], State[t+1], optional registered validation)
```

These are *prospective structural contracts*, not runnable syntax or a claim that the current Rust execution layer implements every variant. Exogenous randomness is a joint law; named streams are protocol artifacts. Shared matched draws across arms induce intentional within-block dependence. A stopped/failed state is explicit, rather than silently deleting it. If mixed precision skips an update, the data exposure events can increment without incrementing actual successful updates. If teacher noise is absent, labels are entirely deterministic given the target function and batch. If a data policy adapts to training loss, the dependence is implemented in Sample using the previously available state; future evaluation data cannot affect the training step.

### 4.1 Block contracts

The program has shape-checked submechanisms. For a common pre-norm attention block, with layer input H and parameter tensors Θ specific to the state and layer, an exact real-arithmetic specialization is:

```text
U = Norm₁(H; Θnorm₁).
(Q_h,K_h,V_h) = ProjectAndPosition_h(U; ΘQ,ΘK,ΘV,position).
M_h = Support_h(geometry, state, input_if_adaptive).
S_h = Score_h(Q_h,K_h,positions; Θbias,scale).
P_h = NormalizeOnSupport(S_h, M_h).
Z_h = Deliver(P_h, V_h, resolution_and_source_maps).
X = Residual₁(H, MergeHeads(Z; ΘO)).
F = FFN(Norm₂(X; Θnorm₂); Θffn, router_if_any).
H_next = Residual₂(X,F).
```

A post-norm recipe places Norm outside residual composition. A different mixer has its own `Mix` signature with any recurrent segment state explicitly consumed and updated. Dense FFN can be (W_d φ(W_u x)). A gated variant is (W_d[φ(W_g x)⊙W_u x]). An MoE computes (∑_{k∈K(x)}g_k(x) F_k(x)), with capacity, selection and sharing rules included; an all-to-all implementation can couple resource outcomes across examples. These equations tell us where an intervention acts. They do **not** tell us whether the trained function will be better. Native backward depends on the exact operator and numerical implementation, including derivative convention for a discrete routing decision; do not assume differentiation through a static mask changes its allowed support.

The known physical paths from optimizer choice to the trained parameters go through updates; a direct `Opt→test-loss` edge in a reduced causal graph is a **total response dependency**, not a new native operator. A candidate partial response law may say (Opt×Norm×Init→) signal-scale state at t, which in turn predicts future gradient alignment and learning. It must offer a distinct operational prediction that can lose, not be elevated to an exact computational identity.

### 4.2 Policies versus counters: a constraint, not a fully crossed design

For full fixed microbatches with no skips, fixed n and no repeated data, exposure count = batch size × update count, tokens = n × exposure count. More generally:

- update attempts, successful updates, number of microbatches, example exposures, unique example/orbit identities, processed tokens and loss-bearing tokens are separate event counters;
- learned/physical work can differ when a hard sparsity mask is implemented via a dense kernel or a mixture-of-experts policy routes unevenly;
- analytical MAC/FLOP counts are machine-independent definitions conditional on a convention, not a claim about wall time;
- peak memory, actual device synchronization and wall time depend on the execution environment, numerical/kernel policy, and realized workload.

The native state records actual counters. Resource policy sets requested constraints/stopping rules. Only feasible pairs of assignments exist. For equal arithmetic budget B with architecture A and batch policy b, choose a declared stop policy (π(A,b,B)), not independent `do(B=B₀,steps=t₀,tokens=n₀)` that may be impossible. Compare the assignment effects under that policy, including failure statuses; conditioning on success can induce selection bias. For a capacity-matched architecture comparison, solve the active parameter/width constraints before assigning; do not redefine the parameter accounting after seeing outcomes.

[Compute-optimal training work](https://arxiv.org/abs/2203.15556) makes the importance of joint model-size/data allocation concrete. It does not give the allocation law for our finite orbit-sampled regression task.

### 4.3 The typed evaluation boundary

An observation is not the native state itself:

```text
Observed[b,a,t,p] =
  Measure(Freeze(State[b,a,t]), EvalOperator[p], EvalPanel[b,p], Metric[p])
```

Panel generation and metric definitions have their own population and randomness. A structure such as a learned coefficient or activation ranking is a measurement function of native outputs and a basis; the observed number is not what the network uses to compute its next prediction. For example, on an independent panel estimate m = inner products of predictions against reference functions, G = panel Gram of those functions; if G is invertible and well-conditioned, c = G⁻¹m. Both raw moments and derived coefficient have provenance. If comparisons require a common basis and input law, a changed basis cannot be treated as the same coordinate without an identity/alignment map.

An inference operation that changes attention probability rows while holding a checkpoint fixed is a different intervention from changing those operators before initialization and retraining. A weight patch must type-check the donor/recipient state, named tensors, architecture, normalization and time scope. A counterfactual optimizer change at step 32 must say what happens to incompatible optimizer buffers. Attributing a failure to “the optimizer” is impossible when the state transfer itself was undefined.

## 5. Structural theory: invariant checks before empirical interpretation

### 5.1 Symmetry, reach, and resolution

For a fixed action g, permutation matrix (P_g), input μ and tokenwise output, the transformation on functions is (T_g f(x)=P_g f(P_g^{-1}x)). When the law and output action make (T_g) unitary, the Reynolds operator (Π_G=|G|^{-1}∑_g T_g) is the orthogonal projection onto G-equivariant functions. Any model restricted to such functions has population squared error at least (||Y−Π_GY||²) for the corresponding conditional target function (plus independently justified label-noise error). This is a class property, not a claim that AdamW will attain the attainable minimum. The group for the architecture is obtained from the full program: mask, relative/absolute positions, pooling, parameter tying, boundaries, and all other operators. A symmetric mask alone does not force hard equivariance if absolute coordinates are unrestricted. A tied function family is also different from a symmetric weight distribution or a symmetric distribution of learned functions.

For a conventional pointwise residual/FFN architecture, define Boolean per-head receiver-by-source masks (M_{ℓh}) and (T_ℓ=I∨(∨_h M_{ℓh})), adding any other cross-site paths. The Boolean layer product (R=T_L⊙⋯⊙T_1) gives potential reach. If (R_{ij}=0) and there is no data-derived global side channel, i's output cannot depend on the sample-specific input at j. In a content-adaptive selector include every input that can influence the selection itself. Recurrent state needs cross-segment ancestry, not an ordinary one-slice mask. Hard causal window of w positions including self has backward reach no more than L(w−1); a circular radius-r window grows up to Lr each direction when contiguous. Dilation and irregular blocks require actual Boolean products. Neither a potential path nor asymptotic expressivity of sparse Transformers [Yun et al.](https://arxiv.org/abs/2006.04862) implies learnable, nonzero influence at fixed depth/width/optimizer.

Given accessible information ℱ_i at output i, for squared loss:

```text
E[(Y_i - f_i)^2] = E[Var(Y_i | F_i)] + E[(E[Y_i | F_i] - f_i)^2].
```

For deterministic target and independently drawn channels with (Y_i = u_i Σ_s k_s v_{i+s}), if self and selected sites are visible, the missing-coordinate floor is Σ k_s² over unreachable s when the channels are independent, centered and unit-variance. The original Model3/5 basis subtracts the mean over nonself positions. So even a nominal neighbor target has distant coefficient power. On n=8 with two bidirectional circular radius-1 layers, missing offsets 3,4,5 yield floor .170849 for (.6,.8), and .131980 for (.2,√.96). These are **analytical consequences of a hypothetical architecture**, not observations of local attention; the existing runs are full attention. For correlated inputs use true conditional information, and for pooled far messages use their actual pooled observations. Merely having raw-lag support is insufficient to know resolution.

The symmetry and information floors can overlap. **Do not add them.** Let ℱ be the closed Hilbert subspace of functions measurable from available information, and ℰ the closed subspace satisfying a hard symmetry. The correct lower bound concerns projection onto (ℱ∩ℰ) (and the independent noise term); maximum of the two individual lower bounds is safe. If both subspace projections commute, their product projects onto the intersection, giving an exact *joint* floor for that abstract class, not for the finite neural parameterization. Without commutativity, use the actual intersection or justified bounds. An empirical panel risk below a population theorem may merely reflect panel variation; use an independent exact witness or analyze sampling error.

This gives a general scientific principle: distinguish **impossibility by information**, **impossibility by function class**, and **failure to learn a feasible function**. The first two may be mathematically certified; the last requires evidence.

### 5.2 Effective information and computation

Attention pre-softmax content score rank (rank(QK^T)≤d_h) does not generally bound softmax probability rank, especially with positional terms; feature rank, covariance and local Jacobian ranks are distinct. A continuous d-dimensional state is not a d-bit channel; a bit-capacity bound needs finite precision/noise/domain assumptions. Define actual value-weighted delivery or input perturbation response, not an unsupported mediator named “attention distance.” [Kobayashi et al.](https://aclanthology.org/2020.emnlp-main.574/) explain the importance of transformed values; [Brunner et al.](https://arxiv.org/abs/1908.04211) study identifiability of attention weights.

Architecture has effect on learning through native paths even at equal reach. Example of two valid configurations in the global model: two circular layers, global J and radius-1 W. (WJ=JW=3J) at n=8. Both schedules allow 88 attention pairs per head, every pair reachable and the same aggregate path multiplicity; swapping order still changes nonlinear representation and interactions. An optional query could isolate order rather than reach. At the same initialization bias β, effective flat-score cue mass (e^β/(e^β+k−1)) changes with k admitted keys; controlling the cue amplitude does not necessarily control effective priming. An optional matched-priming intervention is a *different assignment*. This reasoning applies just as readily to FFN placement, residual paths, normalization and other block ordering. The earlier attention review's particular comparison is now one query in this global ontology, not a special inquiry.

### 5.3 Learning dynamics as an open family of response laws

Consider a finite target component chart a, with batch reference functions Φ, predictions f(θ;X) and parametric Jacobian J at the same state and input. For squared error with conventional half factor,

```text
g_data(θ,a,X) = Jᵀ (f−Φa)/batch_size
g_data(θ,a',X) − g_data(θ,a,X) = −Jᵀ Φ(a'−a)/batch_size
```

This identity is affine in the teacher chart **at the frozen state**. The optimizer update need not be affine in that difference: Adam's second moment and nonlinear normalization change. Both J and representations evolve. A measured coefficient (c_k(θ)) has one-step directional derivative (D c_k(θ)[Δθ]) and a finite-step remainder. With plain gradient descent one can derive projected tangent cross-couplings between evaluator and training Jacobians; for AdamW include actual preconditioner/history, bias correction and decay. This suggests measurable response mechanisms, not an assertion that the full learning trajectory is one constant kernel.

A global mechanism library can now distinguish:

| Candidate family | Native/measurement interface | Example prediction capable of failure |
|---|---|---|
| independent component gain | reference chart and per-mode progress | off coordinate rises in proportion to its higher demand at fixed design |
| formation gating | hypothesized shared feature/route state, progress of primary and secondary | reducing preferred demand suppresses the other component at fixed budget despite greater secondary power |
| shared-update interference | projected update, gradients, optimizer moments, evolving Jacobian | actual one-step/short-horizon response has cross-mode terms with independently predictable signs; change of optimizer or objective changes them |
| signal propagation | activation statistics by layer, residual scales, gradient propagation, saturation, normalization | an architecture × init × norm interaction changes stability and mode acquisition in ways predicted at early checkpoints |
| locality / shortcut competition | accessible information, near/distant proxy law, native route use | greater local access can teach a shortcut and delay another reachable relation |
| finite feature learning / representation change | defined task-sensitive features, projected residuals, nonlinearities and interventions | a new composition learned through gated FFN or local-then-global representation breaks the simple response law at a specified task change |

These are alternative and potentially complementary explanatory modules. Do not equate any diagnostic with a manipulable mediator merely because it predicts response. [Signal propagation and initialisation work](https://arxiv.org/abs/2505.24333) and [attention entropy collapse](https://proceedings.mlr.press/v202/zhai23a) motivate explicit context for stability mechanisms. [Zucchet et al.](https://arxiv.org/abs/2505.17863) report learning-time dependencies of sparse attention on data structure, repetition, architecture and optimizer; [Qiao et al.](https://arxiv.org/abs/2606.15378) report a counterintuitive delay of retrieval-head formation with wider local windows in their hybrids. These are reasons to preserve competition and training dynamics in the global model, not to assume the same empirical law holds here.

## 6. The existing inquiry is a registered slice, not legacy data to discard

**Current environment and shared controls.** In the existing public inquiry, n=8 ring, iid standardized two-channel content, tokenwise scalar prediction, orbit-disjoint generator/evaluation design and zero label noise. The base trainer uses two layers, four heads, width32, FFN64, unrestricted absolute position values, dense full visibility, pre-LayerNorm residual blocks, GELU FFN, and AdamW in a finite f32 CPU reference. Current known training setups use batch32, 128 full updates = 4096 fresh base orbits at constant rate .003, β₁=.9, β₂=.99, ε=10⁻⁸, decoupled decay .01 with named matrix-only mask. A fixed recipe is not a posterior estimate of those choices. Old observations describe their respective exact versions and protocols, not every future program implementing the same abstract family.

| Historical coordinate | Identity in global ontology | Scope and mapping obligation |
|---|---|---|
| A, ArchitectureRelation, aligned/conjugate ring | `Arch.position.relation.map` | maps site pairs to shared bias slots; not the support mask, not task stabilizer, not positional initialization. The first architecture pair held actual parameter count/compute and absolute positional route common. |
| T, teacher mixture, coefficient chart | `Task.target.basis[version]`, `Task.target.chart`, `Task.target.map` | keep initial symmetric/cyclic/origin basis and later orthogonalized forward/reverse chart versioned; only transform if known compatible function space/measure and exact mapping |
| B, requested horizon | `ResourcePolicy.primary_clock`, `Train.batch`, `Counters.actual` | retain whether budget means fixed fresh examples, updates, or actual exposures; do not identify compute or wall policy with historical B |
| U, seed block | `Exogenous.joint[block]` | preserves matched arms, shared panel and independent blocks; does not assert independent latent mechanisms |
| Y, MSE | `Measurement.risk(panel, metric, reference law, time)` | preserve native unit and scope, valid evaluation status and exact aggregation; never replace by qualitative “performance” |
| R, attention routing and cue | `Arch.support` (fixed full here), `Init.cue.recipe`, `State.bias/Q/K`, `Forward.P`, `Eval.operator`, `Measure.route` | disambiguate wiring, initialization amplitude, learned weights, probabilities, intervention and measured coefficient; no historical learned effective span invented |
| W, learned checkpoint | `Native.S_t` named tensors + optimizer buffers/cursor | captured artifact ≠ newly exposed feature or measurement; preserve owner evidence boundary |
| coefficients along and orthogonalized reversed direction | `Measurement.component[c,basis,panel,t]` | frozen projection from predictions and valid Gram; the off-direction coordinate is NOT automatically far attention/dependence |
| frozen probability swaps and score-state restoration | `Evaluation.intervention.target` and typed operation/protocol | evaluation-only study, no change to originally assigned training trajectory and no extra independent training blocks |
| model discrepancies and forecast | `Hypotheses[revision]`, `Prediction[query,context,scope]`, `Evidence[revision]` | keep forecast regions frozen and contradiction status; new law does not rewrite provenance |

### Evidence coverage

| Revision | Actual learned scientific dependency | What remains unknown in the enlarged graph |
|---|---|---|
| [0: initial alignment](../initial/OBSERVED.md) | Two matched blocks; near-null aligned/conjugate MSE contrast at neutral cue, with poor uptake of cyclic mode. | Whether the task is learned without directional cue at another horizon/initialization, and why. |
| [1: cue × alignment](../revision-001-candidate/OBSERVED.md) | Four-arm, two-seed-block randomized interaction: directional priming at a matching relation changes learnability. | Whether cue acts via specific learned route states, general score scale, initial symmetry, or another factor. A randomized interaction does not identify natural mediation. |
| [2: frozen routes](../revision-002-candidate/OBSERVED.md) | Four fresh aligned-cue training blocks. Swapping true forward/reverse probability columns redirected task projections; compensated swap preserved predictions. | How the route formed during training and route-specific effects relative to fully strength-matched perturbations. |
| [3: teacher mixture](../revision-003-candidate/OBSERVED.md) | Four fresh three-arm blocks: directional cue changes favored component; secondary beyond single-route prediction emerged. | Source of secondary acquisition, whether additive/coupled, and transfer to other teacher charts/architectures/optimization. |
| [4: atomic model](../revision-004-candidate/ATOMIC_MODEL.md) | Refined ontology and exact computational/time contracts, not a new experiment. | Newly defined controls/diagnostics have no acquired effects simply because the variable exists. |
| [4b: score restoration](../revision-004b-score-candidate/OBSERVED.md) | Eight earlier trained states from four independent blocks, native frozen operations; restoring early first-layer score tensors left substantial secondary growth (61% mean remained after joint restoration). | Cannot assign unexplained growth uniquely to V/O, another layer, residual, optimizer or FFN by subtraction. Measurements are correlated, not new training samples. |
| [5: chart transport](../revision-005-candidate/OBSERVED.md) | Four new paired independent blocks at fixed dense architecture/plus cue, chart (.6,.8) versus (.2,√.96). Mean along .477267 → .140445; off .158981 → .104134; off decrease .054847 with all four differences negative. Independent-gain prediction +.03462 contradicted; gated prediction −.08134 captured sign but mean missed its frozen region by .00149. | Neither complete forecast passed. Evidence motivates coupled response, not a uniquely identified gate, not separate partial derivatives, not a new claim about SWA, FFN, normalization, Muon, precision, length or real-world LMs. |

The initial expressive architecture had no imposed nontrivial hard symmetry because absolute positions were unrestricted; do not turn an inductive cue effect into a theorem about fixed function class. Keep each revision's response forecast, including failures and wider/open alternatives. The Type/Control/Measure reorganization does not retroactively grant evidence.

A precise limitation of Model5 motivates a question in the global model. The observed teacher chart is unit-normalized, (a²+b²=1). If two unknown response surfaces differ by (κ(a²+b²−1)), they agree at **all** settings on that circle but their gradients normal to it differ. Even abundant chart-rotation evidence cannot isolate unrestricted partial derivatives with respect to the two target coordinates. An explicit amplitude parameter s and angle θ, with (a=s cos θ,b=s sin θ), enlarge the valid intervention chart. Varying s intentionally changes label scale, interacts with objective normalization and optimizer epsilon/clipping, and changes the scientific query. This is how an unanswered causal question can cause real ontology growth. It is not a request to execute amplitude experiments now.

## 7. A registered query catalog for the SAME inquiry

Each query records: **the causal object and intervention** (native mechanism or joint policy), population and domain, comparison regime, outcome vector/units, exact assumptions, evidence support, available identification and remaining unknowns. The following are all query families available to the global model. Their inclusion says neither that all should be run nor that all currently have an implementation.

Use (Θ(A,D,O,N,K,B)) to denote the random trained state at a declared resource policy, with architecture A, task/data D, optimizer O, numerical stack N, objective K and B. Let (Y(Θ,p,E)) be a common measured readout under evaluation protocol p and target population E. Then an architecture training effect is (E[Y(Θ(A,⋯),p,E)−Y(Θ(A',⋯),p,E)]) at the **specified** settings. Randomness is averaged over declared fresh blocks, not averaged over a convenient selection of successful runs.

| Scientific question | Causal query / appropriate comparison | Evidence requirements and present status |
|---|---|---|
| Does architectural–task symmetry alignment improve statistical efficiency? | total effect of relation/tie rule on projected learning trajectories, after accounting for *known* representational restrictions and matched resource policy | Actual evidence for specified alignment × cue; broader hard/soft symmetry contexts, other group actions and task laws untested. |
| When does extra contextual access speed learning of another function, or suppress it? | change hard window/dilation/topology at fixed train policy; contrast with soft score decay holding hard support fixed, or different order at same reachable information/structural cost | Geometry deductions possible; no acquired window or soft-span training effect. Need define focus meaning, feasible shape and new intervention support. |
| What if different attention heads/layers specialize? | intervene on head topology, Q/K/V sharing, placement or value delivery; distinguish train-time assignment vs frozen head suppression/patch | Frozen directional routing evidence only in existing dense models. Dynamic head roles not predetermined independent causes; their assignment and learned specialization differ. |
| Does positional mechanism alter length extrapolation or equivariance? | change absolute/relative/RoPE/NoPE recipe, target same function/action and evaluate independent short/long populations | Prior relation/cue intervention is narrow; standardization across n and supported domain crucial. No trained positional-family comparison yet. |
| Does FFN nonlinearity or expert selection cause one task mode to form sooner? | compare dense/gated/other typed operator, fixed parameter budget or fixed active compute as distinct regimes, measure mode acquisition plus common risk | Current GELU fixed. A mode-sensitive teacher, exact active allocation accounting and prospective mechanism forecast needed. |
| How does normalization interact with initialization or optimizer to determine stability? | (do(norm,init)) or (do(norm,opt)) interaction on signal-scale trajectory, failures and common learning outcomes; pre/post and channel/sequence axes separate | No variation. Derived native norms can support predictive model, but observational correlation with failure is not causal mediation. |
| Are depth, width and parameter allocation substitutes at fixed cost? | compare valid architecture allocation policies under same work or wall ceiling; report representational restrictions/accessible fields and actual exposure | Cannot set derived parameter count independently of width/depth. More layers can also change temporal access and optimization; need explicit joint assignment. |
| Does optimizer family change relative mode acquisition? | total assigned group-wise update law effect at fixed data/clock; compare actual projected update and moment dynamics. A compute-matched training policy is another query. | Current AdamW fixed; no comparison against SGD/matrix-orthogonalized rule. Need compatible named shapes, LR policy and counterfactual state transition constraints. |
| Is the Model5 response coupling controlled by label composition, amplitude or shared-update geometry? | chart rotation, independent amplitude/angle policy or alternate task function; distinguish finite causal contrast and pure derivatives | Rotation effect opposite independent-gain forecast; formation law misses. New amplitude/architecture or optimizer effects not identified. |
| Can data repetition substitute for unique examples, and does task covariance alter usefulness of a route? | manipulate unique supply, repeat/order policy at same exposures; or joint input law holding teacher function fixed and separately declaring target-power changes | Existing fresh-orbit protocol fixed. Need common evaluation target and controlled sampling law; population Gram changes under altered input law. |
| Does the objective induce a selected property even with the architecture fixed? | change loss weighting/regularization/distillation under common target and evaluation; group-equivariant augmentation intervention separate from hard architecture tie | MSE training fixed. Exact group projection known only under invariance assumptions; new loss cannot be compared by its own numerical value alone. |
| Which training strategy wins at equal computation? | (do(A=A_0,π=π(A_0,B))) vs analogous A₁; tokens, FLOPs and wall distinguished | Current fixed horizon results are not resource-policy comparisons. Need comparable hardware/measurement and declared failure accounting. |
| Can reduced precision change learning or only deployment speed? | assign per-group numerical training encoding/runtime at fixed train policy, separate frozen export/quantization and hardware; common metric | f32 CPU reference fixed. Numerical contract and appropriate arithmetic witnesses precede claims; frozen quantization not evidence for low-bit training. |
| What if an already trained model's inference mask/precision/operator changes? | do on the frozen evaluator recipe or typed state patch, not on training A; compare native outputs and costs on same panel | Existing probability and score-state interventions support narrow native effects; general architecture masks, quantization/export/cache untested. |
| Which mechanism mediates an effect? | intervene on a specified route/message/parameter path or on a valid controlled state, separately from a total training effect | Existing route reliance works locally on frozen states; no identification of natural indirect effect on across-training trajectories. |
| Will the causal effect transport across task families, lengths, real data or another device? | target-population interventional query with explicit invariance/selection differences and support; conditional transport formula or new evidence | Current small ring only; one novel normalized chart intervention and partial failure. No universal generalization or device claim from this. |
| What would have happened to this same trained unit if we had intervened earlier? | paired potential outcomes given named exogenous coupling and state across valid intervention; retain prediction uncertainty for unexecuted history | Matched initialization/data streams available where shape-compatible; not automatically identified at individual level from population contrast. |
| Can we identify a claimed relation at all, and with what uncertainty? | graph identification relative to explicit measurement domain; mathematical obstruction; prospective prediction interval, calibration or acquisition value | Finite symbolic identity queries preceded some experiments; no justification for general numeric causal posterior or extrapolation of unsupported settings. |

Interaction estimands deserve explicit treatment. For valid, supported settings A₀,A₁ and D₀,D₁ at a jointly designated clock, the contrast
```text
I = [E(Y | do(A₁,D₁)) − E(Y | do(A₀,D₁))]
  − [E(Y | do(A₁,D₀)) − E(Y | do(A₀,D₀))]
```
is a causal effect-modification question, not an observational association between architectural settings and task families. It requires evidence supporting the four mean responses, or an explicitly model-dependent forecast with its assumptions and uncertainty. This is how the earlier alignment × cue observation and the new architecture × teacher × optimizer questions belong to the same causal system without assuming that all factorial combinations exist. We can choose one new valid contrast when it resolves a live uncertainty.

**The catalog is deliberately non-exhaustive.** A new question can require additional variables, a more precise measurement or a mechanism family not yet in the registry. This is the intended causal auto research loop; it is not an instruction to run every cell in a 17-dimensional factorial design.

## 8. Formal causal inference: identify before calculating

Graphical identification is a question about whether an interventional distribution is determined by the available observational/interventional distributions under specified structural assumptions. It is not a synonym for estimating a number, executing a symbolic rearrangement, or simulating an extrapolation from a guessed functional law.

### Example A: randomized architecture or teacher assignment

Let S denote a registered environment/task setting, A the assigned architecture intervention, U independent block-level randomness, W the evolving trained state and Y its actual readout:

```text
S ──→ A ──→ W ──→ Y
│            ↑      ↑
└──────────→─┘      │
             U ─────┘
```

Here A may vary by setting S according to the design, but within S assignment is randomized (or each supported arm is executed within a matched block with a declared common law). The arrows from U can represent shared draw effects on formation and measurement. In the mutilated graph removing outgoing arrows from A, conditional on S there is no noncausal A–Y path under the declared independence. Pearl's Rule 2 or the backdoor criterion yields (P(Y|do(A=a),S=s)=P(Y|A=a,S=s)). This is an equality of distributions under those assumptions, with consistency/no interference and positivity for the compared s,a. Where an arm is never assigned, the equality does not give a new numeric empirical conditional. Pairing helps estimation and exposes block effects; it does not turn repeated checkpoints into independent blocks.

A similar result applies to Model5's randomized *joint* teacher chart. The frozen two-model response predictions provide distinct empirical tests in the observed chart contrast; the graph does not force either functional extrapolation. For a new setting (a^*) never observed, exact graph-only symbolic identification does not produce a justified conditional numeric value from nothing.

### Example B: learned state as an endogenous quantity

Suppose an architecture affects route formation M and downstream function Y. There is also latent representation/optimizer state U influencing M and Y. Architecture can affect Y through other paths:

```text
 A ──→ M ──→ Y
 └─────────→ Y
       ↑     ↑
       └──U──┘
```

The total randomized effect of A is identifiable in supported arms. Treating M as a covariate and regressing Y on M does not identify (do(M=m)); the route variable may also be a post-treatment descendant with incompatible state values. A genuine frozen experiment might replace P by a specified probability permutation on the same captured state, or restore a physically valid tensor block. Let E denote that explicit evaluation operator, and C the checkpoint. Randomized/complete evaluation of E within C can give the conditional computational effect of E for C. It does not generally identify a natural indirect effect of training A through M (which requires cross-world assumptions, appropriately defined mediators, and exclusion of relevant confounding). This valuable boundary has already appeared in our inquiry: frozen perturbations prove route use in observed computations, not the route's formation law.

### Example C: transport and conditional invariance

Let source population e₀ and target e₁ differ in distribution of a pre-treatment variable Z (e.g. task length/label chart) and potentially in mechanisms. A selection diagram describes where the populations differ. Under the specific assumption that selection is independent of Y given Z after intervention on A, and the intervention does not alter the pre-treatment Z distribution,

```text
P_target(Y | do(A=a)) = Integral P_source(Y | do(A=a), Z=z) dP_target(z).
```

This formula follows by standardization and the stipulated invariance in the interventional distribution. It requires compatible outcome/target definitions and supported Z for source intervention a. If the population change also changes the Y mechanism conditional on A and Z (or if Z is post-treatment), this expression is not licensed. [Pearl and Bareinboim](https://arxiv.org/abs/1503.01603) provide the selection-diagram framework. In our model, changing length modifies boundary, target basis, number of distractor logits, receptive field, work, data distribution and maybe position interpolation. We may hypothesize reusable conditional equations and test them. We may not transfer a fitted regression slope from eight positions to natural-language contexts on the strength of a path formula.

### Example D: counterfactual and constrained regimes

For the same complete exogenous realization u, a specified deterministic SCM with mechanisms f gives (Y_a(u)) and (Y_{a'}(u)). If native random draws and execution are reproducibly specified, evaluating both is an operational computational counterfactual. When tensor shapes or data-domain change, a unique meaningful coupling of the two realizations does not follow from reusing an integer seed. Define a shared base law and alignment/mapping of shared variables, independent/conditional draws for new coordinates, then specify the causal comparison. If only population marginals are identified, the joint potential-outcome distribution (including individual benefit probability) can remain unidentifiable without such assumptions.

Constrained interventions matter here: a compiled change in width produces new tensor shapes and counts; a joint normalized chart changes coefficients together; a fixed cost stopping rule changes achieved updates. Use the actual valid intervention on primitive declarations or mechanism replacements. Do not assign arbitrary incompatible values to deterministic outputs merely because they are named nodes.

### Identification certificate vocabulary

A query should return one of: identified under declared graph/available distributions, identified but not yet empirically supported, exact structural restriction or bound, partially identified with set/bounds, nonidentified with countermodel/witness where possible, or unsupported due to model class/domain/intervention or missing assumptions. Any formal proof is conditional on the encoded assumptions and scope; it cannot prove the true architecture or optimizer effects from finite outcomes. If a GP or response equation forecasts an unseen setting, store **model-dependent extrapolation** rather than presenting it as a graph-identified nonparametric estimate.

## 9. Uncertainty, ontology evolution and causal acquisition

There are at least four different forms of uncertainty:

1. Aleatoric variability of input draws, initialization, stochastic training, metric sampling and runtime.
2. Parameter uncertainty inside a scientific hypothesis, including response coefficients and noise covariance.
3. Structural/model uncertainty across distinct scientific hypotheses, including ambiguity about a causal dependency or mechanism.
4. Ontological uncertainty: the important variable or mechanism is not yet represented at all.

Express the epistemic state as a family of hypotheses (H=(ℳ,f_{hyp},θ,U_{law},ℱ)), with graph/mechanism identities, parameters, joint exogenous law and invariance/validity domain. The native equations are shared where verified; hypotheses may disagree on a *compressed* response law while agreeing on the compiled program. A probabilistic comparison needs a proper generative likelihood for entire independent training blocks.

For evidence vectors (D_b) (all arms, applicable checkpoints, outputs and interventions within block b), a conditional block-independent model uses:

```text
p(H|D) ∝ p(H) Product_b p(D_b | H, design_b, registered_history_before_b).
```

Within block, (p(D_b|H,⋯)) must model the joint law, including paired seed effects, repeated evaluations, correlated component projections and shared panels. If experimental blocks are not independent conditional on history/context, use their actual joint/sequential factorization instead. A paired difference vector is sometimes a useful chosen sufficient readout, but it does not make all other summaries independent. Factorizations must be justified, not selected for numerical convenience. A GP over response surfaces is one possible mechanism-level prior or discrepancy model; it is not automatically causal and can extrapolate poorly across operator-family changes.

Posterior inclusion for an identifiable, ontology-aligned edge E is the sum/integral of posterior mass of whole hypotheses containing E; it is not an independent Bernoulli decoration placed on every arrow. Across hypotheses in which a node is not represented, a naive unconditional edge marginal may be meaningless. Report coverage mass of the compatible ontology, conditional inclusion when appropriate, and residual unknown/unrepresented status. For deterministic architecture wiring, the support edge may be known given assignment even while its functional contribution is uncertain. Use separate colors or labels for those notions if visualizing later. No numeric edge posterior, confidence interval or acquisition value is created by this note.

### What changes in a new revision?

```text
Model r and its declared questions
           │
           ▼
   prospectively registered predictions with scope
           │
           ▼
   actual evidence or formal deduction under an approved protocol
           │
           ▼
   predicted vs observed, invariance checks, missing/invalid evidence
           │
           ├─ prediction holds at scope ──→ retain candidate provisionally
           ├─ unresolved within uncertainty ──→ improve measurement/replicate if worthwhile
           ├─ disagreement between candidates ──→ ask a separating causal question
           ├─ common systematic failure ──→ invent/refine missing variable, mechanism or domain
           └─ unsupported query ──→ obtain a valid intervention or prove a limitation
                                                    │
                                                    ▼
              revision r+1: ontology diff, identity alignment,
                candidate models, query registry and unresolved claims
```

A revision must provide a mapping from old names/types to new identities and explicitly mark what is not comparable. A split of an old “attention” quantity into support, logits, values and delivered messages does not copy an old score to each of those. A new component direction may need a new basis/Gram, so old numerical modes become versioned evidence, not silently rescaled. A fitted law that fails is preserved beside its more sophisticated successor.

**This is research, not a workflow checklist.** Questions are introduced when a discrepancy suggests an unknown dependence, or when formal reasoning reveals a consequential obstruction. Good candidate experiments make rival laws separate under a valid intervention. If probability laws and costs are calibrated, the investigator can evaluate expected information gain about queries or expected value of sample information, net of experiment cost. Broad generic information gain over every possible variable is often wasteful; use the actual scientific question. If the law is not calibrated, choose from witness/disagreement regions and feasibility, with an explicit opportunity-cost and uncertainty statement. An experiment may be worth doing because its result rules out a large class of stories, not because it fits the next cell. It may also be better to derive an oracle, prove nonidentification or improve the measurement.

For the current Model5 discrepancy, reasonable **candidate** interpretations include label-scale support limits, shared update interference, a time-dependent representation precondition, and interaction with the structure that admits computation. The expanded graph enables these to be discussed together with future attention, FFN, optimizer and data choices. This document does not select which is examined next.

### The standard for a publishable result

The strongest possible outcome is a causal scientific model that forecasts the effect of valid but previously unseen task × architecture × learning-rule regimes, quantifies (or honestly bounds) uncertainty, detects where the proposed law breaks, and improves by adding a mechanism with explanatory consequence. A mechanistic claim should survive independent prospective verification; if the same data suggested the variable and defined its effect, it remains developmental evidence. Comparisons against black-box search, fixed experimental schedules or generic autonomous experiment loops need a common budget and external scoring. The contribution may be a useful new learning law, a method showing that the causal investigator requires fewer acquisitions for calibrated conclusions, or both. The existing inquiry is not yet evidence for blanket novelty.

## 10. Integration contract for Model6 and later

The following conceptual integration changes enlarge the **existing** model; they are not a second Git inquiry, another scientific target, or a proposed experiment sequence.

- Retain the Model4 stage interfaces and the native equations through Model5. Extend design and execution contracts as typed variant families, with all previously assigned controls represented as explicit fixed values.
- Retain the existing architecture relation as one positional mechanism, separate from hard support and cue initialization. Add the other operator families under the architecture node's dependent type; mark non-native variants specified/unsupported until their operators are implemented and checked. Include the same explicit granularity for task/data/objective/optimizer/numerical and policy modules.
- Link native stage modules with exact dataflow: generated data and target → forward → loss/gradient → state transition → evaluation → immutable evidence. Link explanatory response models as separate hypotheses over appropriate native summaries and measured targets. Do not add a direct empirical dependency everywhere a variable might conceptually matter.
- Preserve all historical graphs as valid scoped projections. A canonical expanded projection can show the enlarged families and their declared links; the raw flattened acyclic query graph is instantiated only for the required time/domain and latent projection. Missing support must remain visible.
- Register the queries of §7 as a catalog with their current status, not a set of planned acquisitions. For each query record intervention signature, what is held fixed, outcome and unit, target setting, identification status, required mechanisms/evidence, and candidate hypothesis.
- Preserve the exact Model5 failure/directional support and allow it to motivate future model revision. Nothing in the expanded ontology changes previously observed numerical results or adds new data.
- Use the existing inquiry history for all future evidence on these axes, respecting the public-research/private-framework boundary. Future investigators can compare architectures, training and data in one evolving scientific model, not create unrelated branches whose measurements cannot be aligned.

**In one sentence:** the system we are trying to understand is not attention alone, nor “a Transformer” as one opaque categorical variable, but the constrained coupled dynamics of task, architecture, program, optimization, resources and learned behavior. That is one inquiry, one evolving causal model, and a growing space of genuine causal questions.

