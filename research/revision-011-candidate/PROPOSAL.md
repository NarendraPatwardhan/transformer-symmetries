# Model 11 | Where is the learned attention-support interaction expressed?

**Prospective scientific design.** This is the next refinement of the same Transformer causal inquiry, not a separate problem or a new training sweep. All graphs, queries, source allocations and forecast restrictions describe the intended bounded evaluation. An implementation, reviewed protected-study admission, and one-use acquisition authority are separate gates. There is no Model 11 experimental result here.

## 1. Why this question follows from Model 10

The [Model 9 result](../revision-009-candidate/OBSERVED.md) established a positive interaction between the training support schedule and the evaluation support schedule in the finite signed off-direction response. [Model 10](../revision-010-candidate/OBSERVED.md) asked whether that interaction survives a specific completion of the dormant relative-bias coordinates in locally trained states. Both teacher charts retained the material interaction under that completion.

| Endpoint signed off, six original blocks | O | N |
|---|---:|---:|
| Model 9 native interaction `J^n` | +.087069083670 | +.076566815751 |
| Model 10 controlled full-opening completion `H_GG` | +.001439468383 | +.001562462477 |
| Model 10 anchored interaction `J^a` | +.085629615287 | +.075004353274 |
| Model 10 anchored initial-corrected dominance `Q^a` | −.050242457132 | −.079121351054 |

The named completion changes the globally reopened response in every original block, but does not erase the material interaction in either chart. This is robustness to the particular implemented representative, not equivalence to the native representative or a universal completion theorem. The O dominance result crosses the old practical threshold by only .000242457; it should not be advertised as a strong qualitative distinction.

We have therefore learned something about a two-layer **joint** evaluation effect, but not where in the computation it is expressed. Immediate retraining with mixed-support schedules would change learned weights and optimization trajectories alongside evaluation. Instead, Model 11 first independently varies the two evaluation masks on the *same* previously captured learned state. This is a new identifiable factorization of the old interaction, and it can distinguish two ways of using the same final token reach and nominal pairwise work.

There is a subtle reason to keep both native and anchored representatives. The small simultaneous two-layer completion response from Model 10 need not bound either one-layer opening response; cancellation is possible. Model 11's mixed branches address that unresolved possibility directly. It does not sweep over new arbitrary completion values.

Revision 002's earlier directional probability-swap interventions suggested first-layer expression can matter, but the operation, source task, and perturbation strength differ. Those results do not warrant a sign or magnitude prediction for the present layer-support effects.

## 2. Intervene on the evaluator, not formation

For each original matched block `b`, teacher chart `z∈{O,N}`, source training schedule `T∈{GG,LL}`, and frozen checkpoint `k∈{0,8,32,128}` updates (respectively 0, 256, 1,024, 4,096 training-orbit exposures), write

\[
 W_T(b,z,k)=\text{original captured learned state},\qquad
 C_T^p(s_1,s_2;b,z,k)=\mathcal S_z(\mathcal F(W_T,X_b;s_1,s_2,p),X_b).
\]

`X_b` is the exact original ordered Development panel of 512 sequences. `p` is the native or named anchored effective-bias representative; `F` is the same deterministic frozen model forward with declared per-layer support; `S_z` is the original finite-panel independent Gram-resolved scorer. The response coordinates are the signed off-direction coefficient, signed along-direction coefficient, and own-target mean-squared error (MSE). Off is a signed projection, not unsigned attention leakage. Both original teacher charts have a real off-direction target: `O=(.6,.8)` and `N=(.2,√.96)`.

The original length 8, width 32, four heads, two layers, FFN width 64, Shared absolute-position map, ring relative relation, signed lag-one cue, data/optimization law, checkpoint bytes and chart remain fixed. The original source training assignment is preserved. The evaluator's mask choices never become a training schedule or a trainable/reserialized checkpoint. The six prior matched blocks are the only independent units. No new panel, training, or independent unit is introduced.

### 2.1 Support geometry and matched computational order

`G` admits all eight keys per query. `L` admits circular radius-two offsets `A={0,1,2,6,7}`; the dormant complement is `D={3,4,5}`. The schedule specifies **execution order**, so `GL` means first layer G, second layer L, and `LG` the reverse. All branches use exact Boolean predicates and separately committed mask identities, not labels alone.

| Evaluation schedule | Layer 1 pairs per head | Layer 2 | Total | Final two-layer reach |
|---|---:|---:|---:|---|
| GG | 64 | 64 | 128 | all 8 sites |
| GL | 64 | 40 | 104 | all 8 sites |
| LG | 40 | 64 | 104 | all 8 sites |
| LL | 40 | 40 | 80 | all 8 sites |

Let G and L also denote the corresponding binary adjacency matrices, row receiving query and column sending key. `G²=8G`, `GL=LG=5G`; the path counts of `L²` over circular offsets 0–7 are `[5,4,3,2,2,2,3,4]`, all positive. Therefore **all four schedules** already have complete final two-hop reach. GL and LG not only match nominal work and Boolean reach but have identical two-attention-edge path multiplicities at every offset, and identical simple residual-coloured multiplicities from `(I+G)(I+L)=(I+L)(I+G)`. They differ in first arrival: GL can reach any site in layer 1; LG initially sees only five.

Equal path counts are not equal model functions. Layer-specific Q/K/V, softmax, learned output projection, residuals, norm and GELU FFN produce different actual incoming hidden states in layer 2. A first-layer intervention may change layer 2's logits, values and output without changing layer 2's support. This is why the proposed comparison tests order-dependent computation beyond coarse reach or work summaries. It is not a theorem about universal expressivity, GPU runtime, or a claim that the two schedules learn the same or different function classes.

### 2.2 One fixed completed field per source policy

Use the already verified Model 10 completion law unchanged. For layer `l`, head `h`, `b(k,lag)` is the effective native binary32 relative-bias coordinate formed by the recorded raw binary32 parameter times the native relation scale. The fixed-order binary64 active mean shift is

\[
 d_{lh}(k)=\frac15\sum_{a\in A}\mathrm{f64}(b_{lh}(k,a))-\frac15\sum_{a\in A}\mathrm{f64}(b_{lh}(0,a)).
\]

For an originally LL-trained layer, AnchorD replaces only the dormant effective bias coordinates by

\[
 b^a_{lh}(k,d)=\operatorname{RNE}_{f32}\!\left(\mathrm{f64}(b_{lh}(0,d))+d_{lh}(k)\right),\quad d\in D.
\]

Sum order is `[0,1,2,6,7]`; exact zero shift keeps the original bits. Active entries, nonbias weights, optimizer state and raw checkpoints remain identical. The dormant raw initial bits and effective initial bits checked in the predecessor were `0xbf07c3b6` and `0xbe3fffff` respectively. The native/anchor policies define **two fixed effective fields for a given original state, independently of the selected evaluation mask**. A closed local layer never reads D. Physically enabling the overlay only for a previously trained-local layer reopened as G is extensionally equivalent to using the one completed field under the selected support, because a denied coordinate is excluded before evaluation of its bias and normalization. This is the exact selective-read contract, not a different anchor law for each mask.

A GG-trained layer has no formerly dormant LL-trained coordinates in this scope. Anchor on the GG source is the native identity **by policy definition**, with no duplicate physical anchor measurement, extra sample or inferred effect. For an LL-trained source, the LL readout under both representatives is identical by the previously verified local-function-preserving law and is an actual replay/parity witness. The new mixed `GL`/`LG` responses under each representative must be measured; the small old `H_GG` cannot identify `H_GL` or `H_LG`.

## 3. Controlled factorial response and the scientific questions

On a fixed source state/representative let `c_R=C_T^p(R)` for `R∈{GG,GL,LG,LL}`. Respect the sign convention throughout: layer closing means G → L. For one block, chart, clock and physical metric the conditional effects are

\[
\begin{array}{ll}
 a_{1|2=G}=c_{LG}-c_{GG}, & a_{1|2=L}=c_{LL}-c_{GL},\\
 a_{2|1=G}=c_{GL}-c_{GG}, & a_{2|1=L}=c_{LL}-c_{LG}.\\
 A_{1,T}^p=\tfrac12(a_{1|2=G}+a_{1|2=L}), & A_{2,T}^p=\tfrac12(a_{2|1=G}+a_{2|1=L}).
\end{array}
\]

These are symmetric-order averaged controlled effects (the two-factor Shapley allocation of this declared response difference). They satisfy `A1+A2=c_LL−c_GG`, but do not describe a random physical order or an interventional mediation decomposition. Define `J_l^p=A_l,LL^p−A_l,GG^n`, holding chart/clock/block/metric identical. The GG-source anchor policy is native identity. Then `J1+J2` recovers the historical total `J^p`.

Define per-source order and closure-interaction contrasts, with canonical subtraction order,

\[
 D_T^p=c_{LG}-c_{GL},\qquad K_T^p=(c_{LL}-c_{LG})-(c_{GL}-c_{GG}),\\
 D_J^p=D_{LL}^p-D_{GG}^n,\qquad M_K^p=K_{LL}^p-K_{GG}^n.
\]

The equal-order algebra gives `D_J=J1−J2` and `M_K` is the three-factor interaction of initial training support with the two evaluation closures. `D_J` is not a comparison of learned GL and LG training trajectories. `M_K` is not a natural indirect effect. It tells whether the effect of closing one layer depends differently on the support of the other layer after two original training regimes. The conditional effects above, and their symmetric averages, explain the signed totals without uniquely localizing a learned representation or a particular Q/K/V, head, residual or FFN pathway.

The **two primary endpoint signed-off questions** are `D_J^a` and `M_K^a`, separately in O and N. The first asks which layer's average closing effect was more moderated by initial training; the second asks whether training moderates their nonadditivity. Native `D_J^n,M_K^n`, the actual mixed completion sensitivities `H_GL,H_LG`, all four clocks, along coefficient and MSE are retained. The complete response table gives the conditional effects and J1/J2 as exact explanatory functionals. Every result remains scoped to the six original matched blocks and teacher charts. No ratio of a layer contribution to a near-zero J is used.

Let `H_R=C_LL^a(R)−C_LL^n(R)`. True old LL parity gives `H_LL=0`; old Model10 provides verified `H_GG` and exact t0. The representative sensitivities obey

\[
\begin{split}
 J^a-J^n&=-H_{GG},\\
 D_J^a-D_J^n&=H_{LG}-H_{GL},\\
 M_K^a-M_K^n&=H_{GG}-H_{LG}-H_{GL},\\
 J_1^a-J_1^n&=\tfrac12(H_{LG}-H_{GL}-H_{GG}),\\
 J_2^a-J_2^n&=\tfrac12(H_{GL}-H_{LG}-H_{GG}).
\end{split}
\]

Thus old complete-opening sensitivity constrains the sum of attribution changes, not their difference and not the closure-interaction sensitivity. This is the genuine causal reason to include the new mixed native and anchored operators in the same inquiry. Holding the historical diagonal cells fixed, varying `GL` and `LG` oppositely changes D without J or K; varying them together changes K without J or D. Both new mixed responses are needed to identify the two unconstrained degrees of freedom without a separability assumption.

### 3.1 Frozen falsifiable restrictions

We have no justified numerical magnitude or empirically preferred direction for D_J or M_K under the new support interventions. Freeze sign regions as *symmetric, nonexclusive alternatives*, not calibrated model likelihoods. Each restricted family covers the 12 original endpoint-off block/chart keys of exactly one primary contrast. All other coordinates explicitly unsupported (not zero, not missing measurement).

| Family | Active strict open region at original slot128 / 4,096 exposures |
|---|---|
| `first_layer_moderation` | `D_J_anchor > 0` |
| `second_layer_moderation` | `D_J_anchor < 0` |
| `positive_closure_interaction_moderation` | `M_K_anchor > 0` |
| `negative_closure_interaction_moderation` | `M_K_anchor < 0` |
| `open` | no restrictions |

A value exactly on zero is not a hit. Different moderation questions can both fit; no posterior probability or independent evidence factors follow from the consistency tally.

Use the existing practical **signed-off** rules separately per chart and contrast: mean >+.05 with ≥5/6 strictly positive, or mean <−.05 with ≥5/6 strictly negative. This is a preregistered inquiry-level materiality decision, not a calibrated significance or equivalence procedure. Apply the same rule descriptively to native sensitivity and explicitly note a borderline crossing if it happens. Resolve the anchored primary quantities, then report whether the native result changes the conclusion. Report all paired values, mean, sample SD and sign counts; do not threshold away actual mixed response values. MSE/along companions have different physical meanings and units and are not given an invented significance gate. A nonmaterial D is not equality between layers; a nonmaterial M_K is not proof of additivity. The earlier total J should reproduce under the unchanged endpoints, not become a new independent measurement.

At original clock0 the same initialization and ordered panel under a fixed evaluation operator give exactly the same predictions across training regimes within a chart; the LL anchor/native field is exactly equal. Hence same-chart `J_l(0)=D_J(0)=M_K(0)=0` and `H_R(0)=0` are actual guards, not forecast targets. A and K per-state may be nonzero at initialization. Different chart target and MSE are allowed despite identical initial predictions. The owner checks actual raw same-chart fixed-operator t0 identities and immutable same-panel/clock scope. Missing or unsupported guard is not an observed numerical zero, and this proposed comparison has no outcome-based exclusion rule.

## 4. Small bounded CPU acquisition using only original states

Twenty-four original states (6 blocks × 2 source T × 2 charts), four clocks, 512 rows per original panel. Canonical physical operators per clock:

| Source training profile | Physical branches in canonical order |
|---|---|
| GG | `gg.native`, `ll.native`, `gl.native`, `lg.native` |
| LL | `gg.native`, `gg.anchor`, `ll.anchor`, `gl.native`, `lg.native`, `gl.anchor`, `lg.anchor` |

The two GG-source endpoint branches and three LL-source historical endpoint branches are audited exact historical readout/pointwise replay and local parity witnesses. They are charged fully but not counted as new independent data. The newly requested physical evaluation branches are GL/LG native on GG and GL/LG native/anchor on LL. On LL source `ll.anchor` serves the native LL logical endpoint by the exact local function parity; never create a fake `ll.native` row or execute a redundant unreviewed fourth replay. Likewise GG source Anchor is typed native identity, not a virtual or new physical anchor row.

| Work (planned) | Total |
|---|---:|
| Physical captures / original independent blocks / new independent units | 24 / 6 / 0 |
| Evaluation row forwards | 270,336 |
| New mixed-operator row forwards (including t0 verification) | 147,456 |
| Historical parity/replay row forwards | 122,880 |
| New mixed t0 verification / nonzero-clock row forwards | 36,864 / 110,592 |
| Evaluation token forwards | 2,162,688 |
| Counted leading forward MACs | 37,478,203,392 |
| Mixed new-branch / replay leading MACs | 20,422,066,176 / 17,056,137,216 |
| Actual denied +0 probability slots to check (both layer totals) | 23,592,960 |
| Training updates, backward MACs, new panels/units | 0 / 0 / 0 |

The leading MAC model charges pair/linear arithmetic, not CPU/GPU speed or all overhead. Per panel GG `71,696,384`, LL `70,123,520`, GL and LG each `70,909,952`. Every branch uses the actual changed incoming state and independent canonical mixed scorer. All source/clock/operator masks are independently hashed, denied probabilities are actual +0 bit checks in precisely the closed layer, normalized actual attention rows are verified by the native evaluator, and the complete readout/Gram/target and pointwise digests are retained. Exact physical source work and no-training/backward counters must bind. The per-layer selective application counts distinguish unique computed overlay coordinates, physical applied coordinates by reopened branch, and token-level use. No repeated model forward to hide work during receipt or analysis.

The full [compiled query contract](COMPILED_QUERY_CONTRACT.md) fixes the source graph roles, physical and logical registry, exact applicability, work and forecast keys. It requires an eligible overlaid LL branch only when the original source is LL, exact original t0 and full-history replays, same state/panel, and the new mixed branch identities. Only the exact prior Model8/9/10 outcome/plan/clock lineage and all 60 historical packets form the prerequisite basis. Source-specific/mixed branch support cannot be relabeled as another source, novel training profile, new validation panel or independent sample. A source fault/transport interruption stays operational with no fabricated measurement and must fail closed under the reviewed one-use protocol; no result-dependent retries.

## 5. Faithful graph refinement and scope of formal claims

The existing [Model 10 native graph](../revision-010-candidate/graph-model10-native-stencil-candidate.admg) is immutable history. The new [Model 11 native stencil](graph-model11-native-stencil-candidate.admg) retains all 160 previous named vertices and refines the actual layer mechanisms (181 vertices, 427 arrows). The [conditional operator-family graph](graph-model11-paired-family-candidate.admg) (373 vertices, 1,279 arrows) exposes the shared source state, independent ordered eval-support choices, layer-local effective bias fields, actual layer-forward dependency and all conditional physical branches. It is a same-source family/product of real forward branches, not an observational DAG implying eight independent measurements in each source. Branch applicability is exact and source-dependent. The [literal native graph delta](NATIVE_GRAPH_DELTA.txt) and [scope registry](COMPILED_SCOPE_REGISTRY.json) record every actual node, directed edge, deterministic contraction, fixed-context substitution, logical-to-physical binding and clock.

The structural refinement is essential. `EvaluationLayerSupport1/2` are separate evaluation roots in the native factor context; ordered `EvaluationMaskSchedule` is now their deterministic tuple. Layer-local stored and initial bias vectors and their active mean-shift mechanism determine the fixed completed effective field. A per-layer applied overlay depends on the named representative, original trained-local eligibility and actual reopened mask, not the other layer's output. Actual layer 1 output is the parent of layer 2 input/forward; both layers have their own mask/probabilities/contraction and immutable source parameters. Pair count, reach, path multiplicity and first arrival are exact computed graph quantities, not independent causes replacing the actual forward. The physical response vertices descend only from their own operator branch and the common state/chart/panel. Integrity guards and external provenance witnesses are separate consequences/checks; none is a parent/ancestor of a scientific logical response endpoint. Mapped logical contrast coordinates and same-source signed arithmetic are not additional independently observed rows.

There are twelve metric×clock query-local views, 124 vertices at t0 and 127 at later clocks, all within the bounded generic compiler profile. The views preserve all actual scalar operands for their metric, physical arithmetic outputs, applicable actual guard roots, all measured resources and external validation obligations. Later-clock scopes bind the actual t0 guard to original slot0 with a separate original-zero reference and macro. A distinct actual homogeneous-row carry flag at the selected later clock is required to match the verified original guard bit for bit; it is transport, not another t0 observation. No later source state or physical readout is an ancestor of the actual zero guard. Smaller views specialize only explicitly fixed constants and contract deterministic intermediate computations with recorded ancestry. Their native evidence obligation is `FrozenNativeOutsideProfile`, not observational law availability, a population identification result or a Lean-checked empirical proof.

### Finite SCM identification

Let the finite law put weight 1/6 on each original block. The evaluation roots cannot change earlier training state or panel. Complete support for the four evaluation choices per applicable representative comes from actual controlled same-state execution, not observational correlation. The controlled finite response distribution is

\[
 \mathbb P_b(Y\mid do(T=t),do(E_1=e_1,E_2=e_2),p,z,k)
 =\frac16\sum_b\delta_{\mathcal S_z(\mathcal F(W_t(b,z,k),X_b;e_1,e_2,p),X_b)}.
\]

The original paired T assignments provide captured W_T; T has not been newly randomized or held constant while transplanting another T's learned W. Each evaluator choice on the captured W is controlled. The between-source moderation compares controlled responses at each T's own state in the original matched block. Upstream W and panel law is unchanged by `do(E1,E2)` in this scoped model; immutable source/panel identity is checked. No cross-world independence, observed-only adjustment for post-treatment support, generalization to new states, new GL/LG training, or natural mediation is established by this finite law. The paired/multi-branch macro is a typed exact response functional, not a claim that single-world ID generally identifies counterfactual differences.

### Exact finite formal companion

The separately prepared [Model 11 Lean certificate](proof/CERTIFICATE.md) proves mask/path counts, first-arrival distinction, selectively reopened field extensionality, fixed-source action-deletion/finite response law, symmetric closing attribution identities, moderation and completion-sensitivity algebra, and explicit diagonal-only nonidentification witnesses. It is a standalone mathematical certificate, not a proof of learned numerical values, receipt provenance, scheduler policy, byte-exact float execution or approved graph/registry binding. Linking its formal source to these precise compiled graphs and the eventual measured coordinates is a separate reviewed step. Real-algebra identities are checked with the named binary64 order and numerical tolerance where reassociation would change rounding; no assertion of f64 associativity. Native source and custody, exact compiled registry and actual measured guard premises still have to pass before claiming any empirical result. No Lean certificate or compiler digest authorizes executing a model.

## 6. What result would advance the model?

If anchored D_J is materially positive or negative, the first or second *evaluation closure moderation* is larger in this finite scope. It would locate where this original interaction is more expressed, not where the model learned it. If M_K is material, report both conditional closure effects explicitly: the influence of a layer support depends on the other layer's choice differently after original formation. Similar average attributions can coexist with material interaction. Do not select or prune a layer as the sole causal mechanism from average effects alone.

If the native and anchor layer attribution differ materially, retain both scope-specific causal laws; the total J robustness established in Model 10 did not guarantee insensitivity of its layer factorization. In the absence of a material mixed sensitivity, retain the exact conditional law and avoid widening a completion sweep without reason. If neither primary practical gate is met, report the actual paired values and uncertainty, not equality or absence of interaction. If any exact guard fails, no paired endpoint conclusion for an incomplete scope.

At the next scientific decision, either the observed layer-specific discrepancy can motivate a precise internal computation intervention, or the causal distinction between frozen expression and formation suggests a fresh matched **GL versus LG training** study. Those schedules have identical two-hop reach/path multiplicity and nominal pair count, yet distinct first arrival and nonlinear gradient dynamics; a fresh ordered-formation test is a genuinely different intervention. It requires its own scientific scope, source readiness, matched blocks and forecasts. It is not selected or authorized in advance by the present design.

Future readable discovery certificates will have the form `⟨graph revision, layer-support intervention and representative, exact thresholded causal query, complete same-state/panel evidence and previously authenticated source lineage⟩ → scoped statement learned`. This proposal prescribes the question and its falsifiable gates, not the answer.

## References and scope of originality

- Beltagy, Peters and Cohan (2020), [Longformer](https://arxiv.org/abs/2004.05150): local attention and receptive-field growth motivate the support graph, but all four masks already have full final reach here.
- Zaheer et al. (2020), [Big Bird](https://proceedings.neurips.cc/paper/2020/hash/c8512d142a2d849725f31a9a7a361ab9-Abstract.html), and Yun et al. (2020), [Universal Approximability of Sparse Transformers](https://proceedings.neurips.cc/paper/2020/hash/9ed27554c893b5bad850a422c3538c15-Abstract.html): sparse connectivity can have strong expressive capacity under sufficient hypotheses; these results neither equate these actual frozen functions nor predict learning order effects.
- Elhage et al. (2021), [A Mathematical Framework for Transformer Circuits](https://transformer-circuits.pub/2021/framework/index.html): sequential attention computation motivates intermediate-state mechanisms. Simple adjacency algebra or attention-only linear path expansion does not establish a decomposition of this GELU Transformer.
- Geiger et al. (2021), [Causal Abstractions of Neural Networks](https://proceedings.neurips.cc/paper_files/paper/2021/file/4f5c422f4d49a5a807eda27434231040-Paper.pdf): mechanism correspondence requires explicit intervention tests; a layer attribution alone is not a proven causal abstraction.
- Pearl (1995), [A Causal Calculus for Statistical Research](https://proceedings.mlr.press/r0/pearl95a.html): graph surgery and identification are conditional on defined interventions and support; native finite controlled-response semantics here do not imply generic observational ID completeness.
- Shapley (1953, [RAND precursor 1952](https://www.rand.org/pubs/papers/P295.html)): equal-order allocation of a two-factor response is mathematically familiar. Here it is explicit contrast accounting, not an invented attribution theorem.

The potential contribution is the evolving, typed causal inquiry linking symmetry/cue experiments to measured support moderation, named representation sensitivity and an experimentally identifiable refinement of layer expression. Sparse masks, factorial contrasts, attribution mathematics and layer interventions themselves are established ideas. No novelty or universal learning law is claimed from a finite frozen-state follow-on alone.
