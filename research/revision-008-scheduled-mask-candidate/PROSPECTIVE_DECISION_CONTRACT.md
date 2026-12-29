# Model 8: prospective aggregate decision and claim contract

This is a clarification of [the original prospective review](PROSPECTIVE_REVIEW.md), not a new experiment or a change to the four assigned arms, native code, model, measurement basis, thresholds or forecasts. It is fixed before any protected acquisition. The exact acquisition must refer to both prospective documents. The global model, native graph, query-specific reduction, validation and resource obligations, matching and failure contracts remain in force.

## Exact aggregate scope

Let `C[s,t,b]` be the **signed** Gram-resolved off coefficient `mixed.reverse.coefficient` at 4,096 examples (step 128), for schedule `s = GG or LL`, teacher chart `t = O or N`, independent matched block `b = 1,…,6`. The six blocks, not the 24 arms, are the independent units. For every complete supported quartet form these paired contrasts first:

```text
D_GG = C_GG,N − C_GG,O
D_LL = C_LL,N − C_LL,O
E_O  = C_LL,O − C_GG,O
E_N  = C_LL,N − C_GG,N
I    = D_LL − D_GG = E_N − E_O
```

All means below are equally weighted over the **six complete matched supported blocks**. Report the individual paired values, planned and observed block counts, and descriptive spread. A sign count uses strict inequalities; a zero is neither positive nor negative. No block is reweighted by loss, competence, completion time or numerical agreement.

| Prospective decision | Exact aggregate gate |
|---|---|
| GG recurrence | mean `D_GG < −.02` and at least 5/6 strictly negative |
| LL recurrence | mean `D_LL < −.02` and at least 5/6 strictly negative |
| Strong positive interaction | mean `I > .05` and at least 5/6 strictly positive |
| Strong negative interaction | mean `I < −.05` and at least 5/6 strictly negative |
| Material positive/negative selective component | apply the same strict .05 mean and 5/6 sign gate separately to `E_O` and `E_N` |
| Otherwise | report the actual contrasts and directional diagnostics without claiming a material interaction/component |

The competence guard also uses block means, not a vote over per-block signs. With `A[s,O,b](k)` the signed along coefficient `mixed.forward.coefficient` at example clock `k`, define

```text
g_s = (1/6) Σ_b [A_s,O,b(4096) − A_s,O,b(0)]
```

Each schedule uses its **own** zero-step baseline; cross-schedule initial functions may differ. The guard is `g_GG > 0` AND `g_LL ≥ 0.5g_GG`. There is no additional per-block competence sign rule. Retain every valid outcome if either recurrence or competence fails; do not make a selective mechanism interpretation from a favorable subset. State which guard failed and revise the model's scope from the retained evidence.

With recurrence and competence established, strong positive `I` together with negative `E_O` prioritizes the multihop burden alternative. Call `E_O` material only if its separate .05 and 5/6 gate passes; otherwise its direction is a diagnostic. Strong negative `I` prioritizes selective amplification; there is no mandatory sign for either individual component `E_O` or `E_N`. Small or mixed `I` with recurring LL extends the tested portability scope, but does **not** establish equivalence, a structural zero or a universal learning law.

If any quartet lacks a supported coordinate, the six-block decision is not available until legitimate exact completion under a separately reviewed operational repair protocol if applicable. Retain actual observed components, raw unsupported measurements and failure provenance. Do not assign zero, redraw, discard, reweight or silently use a complete-case denominator as though six blocks were observed. Report any incomplete-case descriptive summaries as such, separately from the frozen decision. These practical margins and sign rules are descriptive prospective criteria, not calibrated statistical tests.

## Frozen hypothesis scoring is separate

The prospective parent forecast grid contains 108 contrast coordinates × six blocks = 648 coordinates per model. The registered forecast regions are sign-only and evaluated separately for each supported block coordinate. Four models make exactly these strict sign claims at step 128:

| Model | Block forecast restrictions | Region claims |
|---|---|---:|
| `portable` | `D_GG < 0`, `D_LL < 0` | 12 |
| `multihop_burden` | `D_GG < 0`, `I > 0`, `E_O < 0` | 18 |
| `local_amplification` | `D_GG < 0`, `I < 0` | 12 |
| `open` | no restrictions | 0 |

All other 2,550 of the 2,592 model-coordinate pairs are explicitly unsupported, not predictions of zero or uninformative numerical distributions. The portable additive response's `I=0` is a mean-law reference, not a registered per-block zero region. The material aggregate gates and the parent's per-block sign comparisons have different meanings; do not turn one into the other. There is no numerical LL projection, likelihood, calibrated uncertainty, posterior mass, or density/EIG score implied by these regions.

## Human-readable claim certificate (to complete after acquisition)

This template contains no observations. A future result must bind the actual pre-outcome proposal, query compilation, plan, frozen forecasts, and exact admitted source/receipt provenance in the trusted ledger. A public certificate may disclose scoped aggregate evidence and verified identities suitable for publication, not protected panel keys, seeds, raw checkpoints or authority records.

| Field | Future recorded value |
|---|---|
| Original causal query and asserted scope | Assigned schedule × chart response at the declared clock; no post-treatment conditioning |
| Evidence coverage | Planned six blocks / 24 arms; actual complete supported blocks and unavailable coordinates: [not yet acquired] |
| Native and scientific guards | Exact mask, matching, clocks, panel disjointness, initial O/N equality within schedule, Gram/power/decomposition, work and resource checks: [not yet evaluated] |
| Six-block paired values and aggregate decisions | D_GG, D_LL, E_O, E_N, I; means, strict positive/negative counts, spread, gate status: [not yet measured] |
| O along competence | g_GG, g_LL, their prescribed guard: [not yet measured] |
| Frozen sign forecast score | Per-model 12/18/12/0 claimed region coordinates, observed consistency and unsupported/missing status by coordinate: [not yet scored] |
| Causal inference supported | Bounded assigned total contrast under stated identification assumptions: [pending evidence] |
| Causal claims not licensed | Natural mediation; equal-work effect; exact equivalence; global architectural universality; numerical posterior from sign forecasts |
| Model evolution | Actual graph dependency/response-hypothesis evidence update and unresolved alternatives: [pending evidence] |

An empty field is not a scientific estimate. The eventual certificate must distinguish mathematical invariants, graph-only identification, assigned empirical contrasts, numerical witness validity, and unmeasured mechanism hypotheses. The original prospective review and its graph remain intact for independent longitudinal inspection.
