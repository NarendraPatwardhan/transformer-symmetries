# Model 8: local support raises the signed off-coordinate, but the prior chart response does not recur

**Completed acquisition; six matched independent blocks, four assigned arms per block.** This report follows the immutable [prospective review](PROSPECTIVE_REVIEW.md), [decision and claim contract](PROSPECTIVE_DECISION_CONTRACT.md), and [native/compiled graph crosswalk](GRAPH_CROSSWALK.md). The measured evidence concerns a joint training-plus-evaluation support change in one bounded Transformer profile. It does not concern a general claim that local attention is superior, an inference-only intervention, or a separately identified mechanism.

## 1. What changed and what was measured

The intervention was the same reviewed two-layer circular support comparison: GG uses dense bidirectional support in both layers; LL uses circular radius-two support in both. Both use the same hard cyclic Shared position map, Ring relation, length eight, width 32, four heads, two layers, FFN64, fixed plus directional cue and the same AdamW/data schedule. Teacher O has coefficients (.6,.8), and teacher N has (.2,√.96), in the independently defined orthogonal target basis. Each block contains the four arms GG/O, GG/N, LL/O, LL/N with matched training streams and its own matched evaluation panel. Both supports have full two-hop reach and preserve the same cyclic symmetry. They do **not** have the same multiplicity of communication paths, first-arrival times, active score support, initial softmax normalization or contraction work.

All 24 logical assignments completed with actual captures. All six matched quartets passed the strict native evaluation contract: correct assigned support, target, panel, checkpoint and actual work, equal initialization readouts within a schedule across O/N, common finite-panel Gram and chart-appropriate target readouts, and consistent decomposition. No unit was replaced, no failed measurement was imputed, and there was no second native execution. A private backup-metadata interruption was reconciled using the already completed capture and existing committed record, not another grant or retraining. The experimental unit is the matched block, not a token, checkpoint or arm.

The three declared queries are the assigned responses of signed off coefficient, signed along coefficient and MSE to the joint intervention `do(AttentionSchedule,TeacherChart)`. The primary endpoint is the Gram-resolved signed `mixed.reverse.coefficient` at 4,096 examples (step 128), not its absolute value or an attention-probability statistic.

## 2. Main observed contrasts, at the registered endpoint

| Assigned schedule | O signed off | N signed off | N−O (paired mean) |
|---|---:|---:|---:|
| GG | .162679650 | .131121131 | −.031558520 |
| LL | .258953572 | .253592542 | −.005361030 |

For each matched independent block define D_GG = C_GG,N − C_GG,O, D_LL = C_LL,N − C_LL,O, E_O = C_LL,O − C_GG,O, E_N = C_LL,N − C_GG,N, and I = D_LL − D_GG = E_N − E_O. The following are the actual signed paired values, with block indices anonymized to the registered order. Means and sample SDs use equally weighted six complete blocks.

| Block | D_GG | D_LL | E_O | E_N | I |
|---:|---:|---:|---:|---:|---:|
| 1 | −.058962 | +.026821 | +.067390 | +.153174 | +.085783 |
| 2 | +.001340 | −.040843 | +.126849 | +.084666 | −.042183 |
| 3 | +.044850 | +.110695 | +.085732 | +.151577 | +.065845 |
| 4 | +.035951 | +.044955 | +.074248 | +.083253 | +.009004 |
| 5 | −.135436 | −.111179 | +.126843 | +.151100 | +.024257 |
| 6 | −.077094 | −.062616 | +.096581 | +.111059 | +.014478 |

| Endpoint contrast | Mean | Sample SD | Strict + / − | Frozen decision |
|---|---:|---:|---:|---|
| D_GG | −.031558520 | .070842111 | 3 / 3 | Recurrence fails sign gate (requires ≥5/6 negative and mean <−.02) |
| D_LL | −.005361030 | .080958017 | 3 / 3 | Recurrence fails both gates |
| E_O | +.096273922 | .025690022 | 6 / 0 | Material positive total component |
| E_N | +.122471411 | .033784601 | 6 / 0 | Material positive total component |
| **I** | **+.026197490** | **.045243867** | **5 / 1** | Positive directional diagnostic; below strict +.05 material-interest gate |

The main distinction is not a new material factorial interaction. Changing the joint schedule from GG to LL increased the off-coordinate in **both charts, in every independent block**. The increase was larger in N on average, but the interaction did not meet the prospective practical threshold. The negative teacher-chart contrast did not meet recurrence in either schedule. Model 7's GG/Shared negative chart response had been observed in six of six prior independent blocks; the same signed direction here occurred in only three of six GG blocks. For the fresh GG/Shared anchor, O changes from .162044904 in Model 7 to .162679650 in Model 8, N from .084097926 to .131121131, and the paired chart difference from −.077946978 to −.031558520. These are separate fresh blocks and panels, not an assigned intervention on the study episode, a causal drift estimate or an automatic pooled estimate. We retain both episodes, not an outcome-selected subset, and do not infer general portability from a failure to reproduce an earlier directional response.

### Competence gate

The predeclared O along-increment gate is a guard over the block means, with each schedule's own zero-step baseline:

```text
g_GG = mean_b [Along_GG,O,b(4096) − Along_GG,O,b(0)] = .487191900547
g_LL = mean_b [Along_LL,O,b(4096) − Along_LL,O,b(0)] = .432050032872
g_LL / g_GG = .886816945000
```

The competence criterion (g_GG positive and g_LL at least half g_GG) passes. Individual increments are not independent acceptance criteria. The negative-chart recurrence gates still fail, so the registered **selective mechanism interpretation is not licensed**. Positive E_O/E_N are retained as assigned total-effect observations under the stated scope; they do not earn a claim of mediation or a particular learned pathway.

## 3. Other registered readouts and trajectory (descriptive)

All cell means below use six blocked replicates. Clock zero is before training. The within-schedule equality of signed coefficients at zero is exact by the matched initial state and inputs; MSE may differ across teachers because the label map differs. The different GG and LL initial functions are part of the treatment.

### Signed off-coordinate

| Examples | GG/O | GG/N | LL/O | LL/N | I |
|---:|---:|---:|---:|---:|---:|
| 0 | −.015869 | −.015869 | −.008066 | −.008066 | .000000 |
| 256 | −.002517 | −.001719 | .017767 | .011356 | −.007210 |
| 1,024 | .012068 | .004636 | .041121 | .031492 | −.002196 |
| 4,096 | .162680 | .131121 | .258954 | .253593 | +.026197 |

LL's positive off-coordinate schedule differences appear in every block already at 256 and 1,024 examples (means E_O +.020285 / +.029053 and E_N +.013075 / +.026856 respectively), as well as at the endpoint. The early interaction at 256 is negative in every block but its mean is small (−.007210); the endpoint interaction is positive in five blocks. This is a trajectory description, not a registered stopping rule or a new strong-forecast result. It cautions against replacing a time-indexed learning law with a single sign.

### Signed along-coordinate

| Examples | GG/O | GG/N | LL/O | LL/N |
|---:|---:|---:|---:|---:|
| 0 | .036888 | .036888 | .045281 | .045281 |
| 256 | .098244 | .034934 | .174121 | .070024 |
| 1,024 | .255917 | .045779 | .333556 | .101158 |
| 4,096 | .524080 | .156057 | .477331 | .120522 |

At 4,096 examples the LL−GG along changes are −.046748391 (SD .051926174, four negative, two positive) for O and −.035534804 (SD .034645748, five negative, one positive) for N. This is a trade-off in the measured coordinates, not proof of an invariant representational budget or a mediated loss of one component.

### Own-target MSE

| Examples | GG/O | GG/N | LL/O | LL/N |
|---:|---:|---:|---:|---:|
| 0 | 2.555277 | 2.592770 | 2.468746 | 2.510167 |
| 256 | 1.058768 | 1.120474 | .976367 | 1.101243 |
| 1,024 | .837802 | 1.009547 | .786751 | .965462 |
| 4,096 | .586128 | .859928 | .533712 | .737030 |

At the endpoint LL−GG own-target MSE means are −.052416138 for O (SD .028775136) and −.122897500 for N (SD .031532302), each lower in all six blocks. The difference of these differences is −.070481361 (SD .031792271, also six negative). These are registered companion readouts, not the primary off-coordinate materiality decision. The corresponding arm target is used in each MSE; no artificial prior-floor subtraction or equal-MAC correction is applied. MSE cannot by itself identify why the change occurred.

All 96 finite-panel readouts passed the Gram gate; empirical eigenvalues across panels lie in [.953155816509, 1.051634825325], within [.5,1.5]. Observed target power spans [.953156898224,1.037864099572]; the population normalization does not require each finite-panel power to be exactly one. Independent arithmetic checks of aᵀGa, raw MSE, MSE as template error plus residual, projected template error, prediction residual and both Gram-coordinate normal equations have maximum absolute discrepancy below 2.0×10⁻¹⁴; including both target and prediction variance identities independently checked on the actual native readouts, the maximum is below 2.3×10⁻¹⁴. These verify the meaning of the actual measured coordinates, not a theorem about the cause of the empirical effect.

## 4. Frozen sign forecasts and discrepancy

The prospective forecast contains 648 registered block/contrast coordinates per model. The exact hypotheses make only the designated strict per-block sign restrictions, not calibrated distributions:

| Frozen hypothesis | Registered sign claims | Consistent | Unsupported coordinates |
|---|---:|---:|---:|
| Portable | 12 | 6/12 | 636 |
| Multihop burden | 18 | 8/18 | 630 |
| Local amplification | 12 | 4/12 | 636 |
| Open | 0 | none asserted | 648 |

The exact registered parent scorer and independently computed scoped and native readouts agree on all these counts. All 648 paired coordinate records and 108 complete six-block summaries were independently reconciled against the parent (maximum absolute coordinate difference 5.56×10⁻¹⁷, mean 4.45×10⁻¹⁶, sample variance 5.56×10⁻¹⁷ and SEM 2.78×10⁻¹⁷). The full 2,592 frozen score coordinates reconcile with 2,550 explicitly unsupported; no numerical likelihood, unresolved score or inferred model probabilities. Under the burden sign forecast the positive interaction occurs in five blocks, but E_O is positive in all six, opposite its required negative direction; D_GG is negative in three. The amplification forecast's required negative interaction holds in only one block. The portable forecast's two chart recurrences each have three negative signs. Thus no named selective law earns the prescribed aggregate interpretation. The open family did not make a prediction, so it cannot be scored as a successful model. Differences in the numbers of sign claims do not create comparable predictive densities or rankings.

## 5. What the causal model learned

The actual [expanded native graph](graph-native-expanded-step.admg) includes the old `AttentionSchedule→LayerSupport1,LayerSupport2`, support→mask relations, mask parent edges into forward tape, probabilities, gradients and evaluation predictions, and `LearnedState→Predictions`; `TeacherChart→Amplitude,Angle` and the target map/Gram paths remain. The deterministic native edges remain valid. The assigned-response evidence now constrains the response function rather than voting a deterministic path out of the graph.

| Claim certificate component | Evidence-bound statement |
|---|---|
| **Graph revision** | Model 8 support refinement of the same global Transformer model; full native stencil and per-clock query-scoped compiled projection retained. |
| **Intervention** | Jointly assign training **and** ordinary evaluation schedule GG or LL, crossed with O or N, exact matched clock, model, input law, Shared positions and fixed cue. |
| **Query** | Mean signed off coefficient under `do(AttentionSchedule,TeacherChart)`, plus declared along and own-target MSE companion coordinates. |
| **Evidence** | 24/24 valid captures, six independent matched supported quartets, all declared clocks, exact receipt and validation scope. |
| **Statement learned** | In this tested context LL increased the signed off-coordinate relative to GG in both teacher charts (paired means +.096273922 and +.122471411, both 6/6), passing the component materiality gates. The positive interaction +.026197490 is below the material gate, and both chart recurrences fail. The companion own-target MSE decreases under LL in both charts. |
| **Identification assumptions** | Assigned arm consistency, independent blocks, valid matching, joint four-cell support and no interference. Graph compilation and original/reduced derivations preserve the declared query and guard roles; graph-only structure does not prove an empirical effect or a mechanism. |
| **Not established** | A material schedule × chart interaction, equivalence, generalization to other window lengths/attention families/tasks/data laws, equal-work contrast, training necessity, inference-only effect, natural mediation, or a quantified posterior over response laws. |

The old portable-response hypothesis should no longer carry an assumed recurring negative chart response into this newly measured context. The simple O-selective burden law's forecast E_O<0 is contradicted by the positive assigned effects in every tested block; the selective-amplification hypothesis's negative I direction is not the observed endpoint pattern, and there is no material positive or negative I. Retain the open world and a revised common schedule-gain response family with chart-dependent and time-dependent uncertainty; its law is not yet a validated prediction. The exact information floors and equal final reach remain structural controls, not explanations fitted to the outcome. The joint support intervention changes the observed training/evaluation response despite equal final possible input reach and group constraint; the diagonal comparison does not isolate learned-state formation from the evaluation operator.

### A next question made possible by the graph (not a selected acquisition)

The existing joint schedule node controls two different interfaces. Model 8 observes only the diagonal training/evaluation schedule cells GG/GG and LL/LL. A prospective refinement would use two explicit nodes, **TrainingMaskSchedule** and **EvaluationMaskSchedule**, with this exact subgraph amendment:

| Existing model relation | Proposed scoped refinement |
|---|---|
| `AttentionSchedule→LayerSupport1,LayerSupport2` and derived masks influence the training tape/gradient and inference together | `TrainingMaskSchedule→TrainingLayerSupport1,TrainingLayerSupport2`, then their exact masks feed forward/backward operators of TrainingTrajectory and hence `TrainingTrajectory→LearnedState_k`; retain native deterministic recurrence. |
| `Mask1,Mask2→Predictions` together with `LearnedState→Predictions` | `EvaluationMaskSchedule→EvaluationLayerSupport1,EvaluationLayerSupport2`, their exact evaluation masks and `LearnedState_k` feed clocked `Predictions_k`; common evaluator panel, chart and basis remain distinct inputs. |
| Same original observation under joint schedule | Retain legacy joint action as equality constraint TrainingMaskSchedule=EvaluationMaskSchedule in Model 8; cross cells not acquired and their values unsupported. |

The revised query could compare exact frozen states under a reviewed alternate admissible evaluation support, with the other state, chart and panel inputs held fixed as appropriate. For a fixed trained-state family and chart, a controlled evaluation contrast would ask `C(S_train, LL) − C(S_train, GG)`; at a fixed evaluation schedule a trained-state-family contrast would ask `C(LL, S_eval) − C(GG, S_eval)`, and their interaction would test whether the controlled evaluation response depends on the state family. The cross cells cannot be identified from the two observed diagonal cells without additional structural assumptions. Such a future experiment would be a controlled operator intervention at frozen checkpoints, not natural mediation or a counterfactual inferred from the previous effect. Mask-dependent coordinates unused during training may be exposed by a cross-mask intervention; that off-manifold consequence must be treated as part of the exact intervention, not silently equated with ordinary training. New typed evaluator scope, prospective review, matching/guard contract and bounded authority are required. No cross-mask evaluation has been run or selected here.

## 6. Work and custody

Actual verified work matches the declared profiles: 3,072 updates, 98,304 arm-orbit training exposures (and examples), 786,432 training tokens, 13,614,710,784 leading forward MACs and 27,229,421,568 backward MACs; all 49,152 evaluator sequences were measured under the fixed four-clock design. Twelve arms of each support were captured. LL uses fewer admitted pairs and 2.194% fewer leading forward contractions, not matched work. The sum of recorded worker wall-clock elapsed time was 40.559 seconds and evaluator wall-clock elapsed time 5.391 seconds; capture-stage elapsed time including native validation was 86.629 seconds. Parent validation, durable backup, and transport reconciliation are distinct operational overhead, not learning cost or a speed comparison. No external compute, GPU, extra intervention or outcome-driven repeat was used.

The native completion guard validated all six quartets, all 24 registered outcomes are terminal and supported, parent journal replay passed, and exact private evidence is preserved for independent replay. Only anonymous matched-block aggregate measurements and public scientific context are disclosed here. Neither this completed report nor its hypothesis revision authorizes another acquisition.
