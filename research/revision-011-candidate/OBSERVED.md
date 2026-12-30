# Model 11 | Where is the learned attention-support interaction expressed?

**Observed result.** All 24 designated frozen-state captures completed, with all six original matched four-way comparisons valid. No new training, independent block or panel was introduced. The [prospective proposal](PROPOSAL.md) remains unchanged.

## 1. What we learned

Models 9 and 10 established a material interaction between the training support schedule and evaluation support schedule, robust to one specified completion of the dormant relative-bias coordinates. Model 11 asks how that interaction is expressed across the two layers, while holding each previously trained state fixed.

The interaction is distributed across both layer closures in this finite study. In both teacher charts, the second layer's mean contribution is larger, and the difference is particularly consistent in chart N. **Neither chart meets the frozen materiality rule for layer dominance. Neither meets the rule for training-dependent closure nonadditivity.** These decisions are unchanged by switching from the named anchored representation to the native representation. This is not a finding of equal layer contributions or of additivity.

The graph-level statement is:

> ⟨[Model 11 ordered evaluation-support graph](graph-model11-paired-family-candidate.admg), controlled layer masks on the original GG- and LL-trained states, native and anchored effective bias, signed off-direction response, six matched Development blocks⟩ → the previously material training/evaluation interaction is present across both equal-order averaged layer-closing contributions; no primary layer-dominance or nonadditivity-moderation contrast reaches the registered materiality gate.

## 2. Intervention and estimand

The two-layer Transformer has length 8, width 32, four heads and FFN width 64. Each of the six original matched blocks contributes a GG-trained and LL-trained state in each of two charts: O = (0.6, 0.8), N = (0.2, √0.96). Each state is evaluated at original update clocks 0, 8, 32 and 128, corresponding to 0, 256, 1,024 and 4,096 training exposures, on its exact original ordered Development panel of 512 sequences. All weights, source training assignments, panels and scoring rules remain fixed.

G admits all eight key positions; L admits circular offsets {0, 1, 2, 6, 7}. In GL the first layer is global and the second local; LG reverses that order. Both admit 104 query-key pairs per head over both layers and have identical final two-hop reach and path multiplicities. Their incoming hidden states differ, so identical connectivity counts do not imply identical frozen computation.

Write c_R = C_T^p(R) for the response under evaluation schedule R on a fixed state trained under T, with representation p. The native representation retains the original effective relative biases. The anchored representation uses the fixed Model 10 AnchorD rule for formerly dormant coordinates in LL-trained layers. A GG source has native identity by policy; LL local evaluation is invariant under the anchored completion and is checked by actual replay. Neither identity is counted as a duplicate physical observation.

The response coordinates are the signed off-direction coefficient (primary), signed along-direction coefficient, and own-target mean-squared error (MSE). Off is a signed Gram-resolved response coefficient, not unsigned attention leakage.

Closing a layer means G → L. The four controlled conditional closing effects are

- Layer 1, layer 2 global: c_LG − c_GG; layer 1, layer 2 local: c_LL − c_GL.
- Layer 2, layer 1 global: c_GL − c_GG; layer 2, layer 1 local: c_LL − c_LG.

A₁ and A₂ are the two equal-order averages of their respective conditional effects. For layer l, J_l = A_(l,LL) − A_(l,GG); J = J₁ + J₂ recovers the historical total moderation. Define D_T = c_LG − c_GL and K_T = (c_LL − c_LG) − (c_GL − c_GG). Then D_J = D_LL − D_GG = J₁ − J₂ and M_K = K_LL − K_GG. These compare controlled evaluation effects at each source training regime's own captured state, not the effects of training GL versus LG.

The two primary quantities are anchored D_J and M_K, separately by chart, at 4,096 exposures. The frozen practical gate is mean > +0.05 with at least five of six positive paired contrasts, or mean < −0.05 with at least five of six negative contrasts. This is the inquiry's materiality rule, not a significance or equivalence test. Native contrasts are sensitivity companions; along and MSE are retained without imposing this signed-off gate.

## 3. Primary measured results

All values below summarize the same six original matched blocks; sample SD describes variation across those blocks. The sign counts refer to strictly positive / negative / zero blocks.
| Chart | Contrast | Mean | Sample SD | + / − / 0 | Material? |
|---|---|---:|---:|---:|---|
| O | D_J_anchor | -0.005098705 | 0.021443263 | 2 / 4 / 0 | No |
| O | D_J_native | -0.005406404 | 0.021543989 | 2 / 4 / 0 | No |
| O | M_K_anchor | +0.001455230 | 0.009324606 | 2 / 4 / 0 | No |
| O | M_K_native | +0.000864728 | 0.009221537 | 2 / 4 / 0 | No |
| N | D_J_anchor | -0.037386953 | 0.013616372 | 0 / 6 / 0 | No |
| N | D_J_native | -0.038004006 | 0.013862761 | 0 / 6 / 0 | No |
| N | M_K_anchor | -0.001231978 | 0.010821736 | 2 / 4 / 0 | No |
| N | M_K_native | -0.001812226 | 0.010781880 | 2 / 4 / 0 | No |
 
Chart N has D_J negative in all six original blocks. The mean is about −0.0374 anchored and −0.0380 native, both short of the magnitude threshold of −0.05. Chart O has mixed signs and a mean closer to zero. The signed M_K means are small in both charts and have mixed signs.

### Historical interaction accounted for by the two layer-closing contributions

These equal-order attribution functionals account for the original total J; they do not prove where a representation was learned or uniquely identify a head, Q/K/V pathway, residual or FFN mechanism.
| Chart | Representation | Quantity | Mean | Sample SD | + / − / 0 |
|---|---|---|---:|---:|---:|
| O | anchor | J1 | +0.040265455 | 0.014648090 | 6 / 0 / 0 |
| O | anchor | J2 | +0.045364160 | 0.015062315 | 6 / 0 / 0 |
| O | anchor | J | +0.085629615 | 0.020568574 | 6 / 0 / 0 |
| O | native | J1 | +0.040831340 | 0.014662583 | 6 / 0 / 0 |
| O | native | J2 | +0.046237744 | 0.015393348 | 6 / 0 / 0 |
| O | native | J | +0.087069084 | 0.020970206 | 6 / 0 / 0 |
| N | anchor | J1 | +0.018808700 | 0.007257744 | 6 / 0 / 0 |
| N | anchor | J2 | +0.056195653 | 0.009850505 | 6 / 0 / 0 |
| N | anchor | J | +0.075004353 | 0.010677500 | 6 / 0 / 0 |
| N | native | J1 | +0.019281405 | 0.007376600 | 6 / 0 / 0 |
| N | native | J2 | +0.057285411 | 0.010481464 | 6 / 0 / 0 |
| N | native | J | +0.076566816 | 0.011677949 | 6 / 0 / 0 |

Thus the earlier positive J reproduces in both charts, all six blocks, and both layer-average contributions are positive in all six blocks. In N the anchored second-layer contribution is approximately 0.0562, versus 0.0188 for the first layer. Their difference is the primary D_J, which is not material by the frozen gate. There is no inference that the two layers are equivalent.

### Endpoint response cells and conditional closing effects

The table gives finite signed-off means of each actual applicable source/operator response. LL/native and LL/anchor under local-local evaluation coincide by the verified parity guard. GG anchor is native identity by policy.

| Chart | Source / representative | GG | GL | LG | LL | Layer 1 given G | Layer 1 given L | Layer 2 given G | Layer 2 given L |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| O | GG / native | +0.162679650 | +0.192321058 | +0.155189554 | +0.146781985 | -0.007490097 | -0.045539073 | +0.029641407 | -0.008407569 |
| O | LL / native | +0.187782154 | +0.263228941 | +0.220691034 | +0.258953572 | +0.032908880 | -0.004275369 | +0.075446787 | +0.038262538 |
| O | LL / anchor | +0.189221623 | +0.263499575 | +0.221269366 | +0.258953572 | +0.032047744 | -0.004546003 | +0.074277952 | +0.037684206 |
| N | GG / native | +0.131121131 | +0.161996584 | +0.112831187 | +0.119195394 | -0.018289943 | -0.042801190 | +0.030875453 | +0.006364206 |
| N | LL / native | +0.188951463 | +0.278018440 | +0.190849037 | +0.253592542 | +0.001897574 | -0.024425898 | +0.089066977 | +0.062743505 |
| N | LL / anchor | +0.190513925 | +0.278201020 | +0.191648671 | +0.253592542 | +0.001134746 | -0.024608479 | +0.087687095 | +0.061943871 |

## 4. Representation sensitivity

Let H_R = C_LL^a(R) − C_LL^n(R). Model 10's complete-opening measurement constrained the total J sensitivity, but could not bound the difference of the newly measured mixed sensitivities. The actual mixed-operator measurements now supply that missing information.

| Chart | Schedule | Mean H | Sample SD | + / − / 0 |
|---|---|---:|---:|---:|
| O | GG | +0.001439468 | 0.000535382 | 6 / 0 / 0 |
| O | GL | +0.000270633 | 0.000135618 | 6 / 0 / 0 |
| O | LG | +0.000578333 | 0.000472443 | 6 / 0 / 0 |
| O | LL | 0.000000000 | 0.000000000 | 0 / 0 / 6 |
| N | GG | +0.001562462 | 0.001047237 | 6 / 0 / 0 |
| N | GL | +0.000182580 | 0.000317123 | 5 / 1 / 0 |
| N | LG | +0.000799634 | 0.000697791 | 6 / 0 / 0 |
| N | LL | 0.000000000 | 0.000000000 | 0 / 0 / 6 |

The anchored-minus-native mean shift in D_J is H_LG − H_GL: +0.000307699 in O and +0.000617054 in N. For M_K it is H_GG − H_LG − H_GL: +0.000590503 and +0.000580248, respectively. Neither alters the primary materiality decisions. This is robustness to the **specified** anchored completion, not a bound over arbitrary completions.

## 5. Frozen qualitative forecast checks

| Restricted family | O: favorable / contradictory | N: favorable / contradictory | Total favorable / contradictory |
|---|---:|---:|---:|
| first_layer_moderation | 2 / 4 | 0 / 6 | 2 / 10 |
| second_layer_moderation | 4 / 2 | 6 / 0 | 10 / 2 |
| positive_closure_interaction_moderation | 2 / 4 | 2 / 4 | 4 / 8 |
| negative_closure_interaction_moderation | 4 / 2 | 4 / 2 | 8 / 4 |

There were 8,640 prospective forecast keys, of which 48 contained active strict sign restrictions and 8,592 were explicitly unsupported. The unrestricted family imposes no sign condition. Across active keys, 24 were favorable and 24 contradictory. Families are nonexclusive directional constraints, not calibrated likelihoods or independent pieces of evidence; these tallies are not posterior probabilities. The directional consistency of the second-layer family does not independently establish material dominance.

## 6. Actual work, guard and independent verification

| Measured work or verified scope | Actual count |
|---|---:|
| Completed physical captures | 24 |
| Original independent matched blocks / complete quartets | 6 / 6 |
| New independent units / new panels | 0 / 0 |
| Source-state × clock evaluations | 96 |
| Physical forward branches | 528 |
| New mixed / historical replay branches | 288 / 240 |
| Evaluation sequence-row forwards | 270,336 |
| New mixed / historical replay rows | 147,456 / 122,880 |
| Evaluation token forwards | 2,162,688 |
| Counted leading forward MACs | 37,478,203,392 |
| Mixed / replay leading MACs | 20,422,066,176 / 17,056,137,216 |
| Denied attention probability slots checked as positive zero | 23,592,960 |
| Denied slots in each layer | 11,796,480 |
| Unique computed overlay coordinates / physically applied coordinates | 1,152 / 2,304 |
| Overlay heads | 384 |
| Actual applicable cross-training same-chart t0 pair guards | 12 / 12 passed |
| Training updates / backward MACs | 0 / 0 |

GG source uses GG/native, LL/native, GL/native and LG/native. LL source uses GG/native, GG/anchor, LL/anchor, GL/native, LG/native, GL/anchor and LG/anchor. The historical endpoint replays are charged in full, but do not constitute new independent units. Identical t0 state predictions for fixed evaluation operator, immutable state/panel, local-function parity, physical branch applicability and the specified resource/mask guards all passed. The paired endpoint results therefore have complete original matched support. The counted MAC model is not a hardware latency or throughput measurement.

An independent reviewer scored the direct native captures before viewing the frozen parent scorer output, and sealed that independent score. On comparison, all 1,728 finite readouts matched bit for bit; all 288 reviewed means and sample variances also matched exactly using the same ordered online recurrence. All 8,640 forecast key/status checks agreed, including the 48 observed strict-sign verdicts and the 8,592 unsupported keys. The acquisition and parent replay check both completed successfully. The [standalone formal companion](proof/CERTIFICATE.md) addresses exact mask/path, finite response and attribution algebra, not the numerical result or its execution provenance.

## 7. Scope of the conclusion

The graph refinement is empirically informative because the two mixed response cells identify degrees of freedom left unresolved by the previous diagonal-only evaluation. The new evidence retains both sequential layer operations and their explicit source-dependent, fixed-field evaluation sensitivities. It does not justify pruning either layer, substituting nominal reach for the actual computation, or claiming the layer interactions vanish. It also does not determine the effects of mixed-support **training** schedules: GL and LG training would alter state formation and require a new prospective study.

All findings apply to these six matched synthetic blocks, exact original Development panels, two charts, fixed checkpoints and named interventions. No new held-out panel or population inference is claimed. No general theorem about Transformer training, attention-layer importance, or universal expressivity follows.

## Appendix | All finite scored readouts

The complete measured contrast registry below preserves all 288 summaries and 1,728 paired values (six blocks per summary). Anonymous B1–B6 are consistent across these tables, in the canonical block order; they are labels, not additional independent samples. The mean and sample SD are from the independently reproduced finite score (display rounded to nine decimal places); sign counts use the unrounded values. This appendix includes all primary values, all mixed response cells and both representation-sensitivity quantities at each registered clock for off, along and MSE. Initial-clock zero contrasts represent actual guarded scope, not unsupported forecasts. A sole zero sign count refers to the observed numerical value, not missing evidence.

### Chart O · off
#### 0 training exposures
| Contrast | B1 | B2 | B3 | B4 | B5 | B6 | Mean | Sample SD | + / − / 0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| C_GG_GL_native | +0.039369890 | -0.001823275 | -0.042039348 | -0.028287032 | -0.005960825 | -0.050478090 | -0.014869780 | 0.032795373 | 1 / 5 / 0 |
| C_GG_LG_native | +0.035764230 | +0.004710649 | -0.030548344 | -0.031356611 | -0.010773885 | -0.053856309 | -0.014343378 | 0.031622436 | 2 / 4 / 0 |
| C_LL_GL_anchor | +0.039369890 | -0.001823275 | -0.042039348 | -0.028287032 | -0.005960825 | -0.050478090 | -0.014869780 | 0.032795373 | 1 / 5 / 0 |
| C_LL_GL_native | +0.039369890 | -0.001823275 | -0.042039348 | -0.028287032 | -0.005960825 | -0.050478090 | -0.014869780 | 0.032795373 | 1 / 5 / 0 |
| C_LL_LG_anchor | +0.035764230 | +0.004710649 | -0.030548344 | -0.031356611 | -0.010773885 | -0.053856309 | -0.014343378 | 0.031622436 | 2 / 4 / 0 |
| C_LL_LG_native | +0.035764230 | +0.004710649 | -0.030548344 | -0.031356611 | -0.010773885 | -0.053856309 | -0.014343378 | 0.031622436 | 2 / 4 / 0 |
| D_J_anchor | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0 / 0 / 6 |
| D_J_native | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0 / 0 / 6 |
| H_GL | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0 / 0 / 6 |
| H_LG | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0 / 0 / 6 |
| M_K_anchor | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0 / 0 / 6 |
| M_K_native | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0 / 0 / 6 |

#### 256 training exposures
| Contrast | B1 | B2 | B3 | B4 | B5 | B6 | Mean | Sample SD | + / − / 0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| C_GG_GL_native | +0.015289983 | +0.000323737 | +0.011551831 | +0.005703120 | -0.010771975 | -0.007502407 | +0.002432381 | 0.010360323 | 4 / 2 / 0 |
| C_GG_LG_native | +0.002638242 | +0.008693687 | +0.019781296 | +0.006955244 | +0.000350984 | -0.014894426 | +0.003920838 | 0.011418799 | 5 / 1 / 0 |
| C_LL_GL_anchor | +0.019404965 | +0.004155231 | +0.013676189 | +0.006615090 | -0.011184727 | +0.001356728 | +0.005670579 | 0.010569978 | 5 / 1 / 0 |
| C_LL_GL_native | +0.019403286 | +0.004152949 | +0.013633380 | +0.006599412 | -0.011189160 | +0.001342813 | +0.005657113 | 0.010565402 | 5 / 1 / 0 |
| C_LL_LG_anchor | +0.010707184 | +0.015991650 | +0.026612840 | +0.021040896 | +0.003851031 | -0.000297818 | +0.012984297 | 0.010244086 | 5 / 1 / 0 |
| C_LL_LG_native | +0.010707497 | +0.015994112 | +0.026612176 | +0.021039351 | +0.003852452 | -0.000300705 | +0.012984147 | 0.010244293 | 5 / 1 / 0 |
| D_J_anchor | +0.003953960 | +0.003466468 | +0.004707186 | +0.013173683 | +0.003912799 | +0.005737473 | +0.005825262 | 0.003687283 | 6 / 0 / 0 |
| D_J_native | +0.003955952 | +0.003471214 | +0.004749332 | +0.013187816 | +0.003918653 | +0.005748501 | +0.005838578 | 0.003688921 | 6 / 0 / 0 |
| H_GL | +0.000001678 | +0.000002283 | +0.000042809 | +0.000015678 | +0.000004433 | +0.000013915 | +0.000013466 | 0.000015567 | 6 / 0 / 0 |
| H_LG | -0.000000313 | -0.000002463 | +0.000000663 | +0.000001545 | -0.000001421 | +0.000002887 | +0.000000150 | 0.000001960 | 3 / 3 / 0 |
| M_K_anchor | +0.001373819 | +0.001701588 | +0.003371591 | +0.002309536 | +0.000737902 | -0.001967407 | +0.001254505 | 0.001814214 | 5 / 1 / 0 |
| M_K_native | +0.001368902 | +0.001702070 | +0.003369574 | +0.002308892 | +0.000735762 | -0.001970760 | +0.001252407 | 0.001814941 | 5 / 1 / 0 |

#### 1,024 training exposures
| Contrast | B1 | B2 | B3 | B4 | B5 | B6 | Mean | Sample SD | + / − / 0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| C_GG_GL_native | +0.029785972 | +0.012815982 | +0.030823747 | +0.005183660 | +0.004768477 | +0.011192139 | +0.015761663 | 0.011711955 | 6 / 0 / 0 |
| C_GG_LG_native | +0.016497478 | +0.026232528 | +0.041237573 | +0.026898009 | +0.026493370 | +0.002673341 | +0.023338716 | 0.012846976 | 6 / 0 / 0 |
| C_LL_GL_anchor | +0.032617589 | +0.019367545 | +0.024296372 | +0.006789460 | +0.003755575 | +0.021761005 | +0.018097924 | 0.010934860 | 6 / 0 / 0 |
| C_LL_GL_native | +0.032594386 | +0.019306514 | +0.024145186 | +0.006736186 | +0.003756606 | +0.021701191 | +0.018040012 | 0.010916990 | 6 / 0 / 0 |
| C_LL_LG_anchor | +0.033630241 | +0.049027505 | +0.044593217 | +0.036125728 | +0.029979944 | +0.036870579 | +0.038371203 | 0.007105691 | 6 / 0 / 0 |
| C_LL_LG_native | +0.033630686 | +0.049027348 | +0.044601681 | +0.036124725 | +0.029981413 | +0.036863551 | +0.038371567 | 0.007107081 | 6 / 0 / 0 |
| D_J_anchor | +0.014301147 | +0.016243414 | +0.009883018 | +0.007621920 | +0.004499477 | +0.023628373 | +0.012696225 | 0.006863229 | 6 / 0 / 0 |
| D_J_native | +0.014324793 | +0.016304288 | +0.010042668 | +0.007674190 | +0.004499915 | +0.023681158 | +0.012754502 | 0.006866738 | 6 / 0 / 0 |
| H_GL | +0.000023202 | +0.000061031 | +0.000151186 | +0.000053273 | -0.000001031 | +0.000059814 | +0.000057913 | 0.000051796 | 5 / 1 / 0 |
| H_LG | -0.000000445 | +0.000000157 | -0.000008464 | +0.000001003 | -0.000001469 | +0.000007029 | -0.000000365 | 0.000004973 | 3 / 3 / 0 |
| M_K_anchor | +0.005040741 | +0.002507892 | +0.011238281 | +0.001275295 | +0.004402519 | -0.000145813 | +0.004053152 | 0.004011461 | 5 / 1 / 0 |
| M_K_native | +0.005028964 | +0.002502579 | +0.011177538 | +0.001266349 | +0.004399159 | -0.000163084 | +0.004035251 | 0.003994348 | 5 / 1 / 0 |

#### 4,096 training exposures
| Contrast | B1 | B2 | B3 | B4 | B5 | B6 | Mean | Sample SD | + / − / 0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| C_GG_GL_native | +0.296581958 | +0.174993393 | +0.206363532 | +0.102343950 | +0.176989799 | +0.196653714 | +0.192321058 | 0.062797251 | 6 / 0 / 0 |
| C_GG_LG_native | +0.185606184 | +0.146014574 | +0.154682490 | +0.097150124 | +0.186556464 | +0.161127487 | +0.155189554 | 0.032855217 | 6 / 0 / 0 |
| C_LL_GL_anchor | +0.336291914 | +0.240059688 | +0.325251049 | +0.159586995 | +0.216293950 | +0.303513852 | +0.263499575 | 0.069697539 | 6 / 0 / 0 |
| C_LL_GL_native | +0.336189109 | +0.239865917 | +0.325004279 | +0.159120477 | +0.216077280 | +0.303116588 | +0.263228941 | 0.069768310 | 6 / 0 / 0 |
| C_LL_LG_anchor | +0.237904211 | +0.205630318 | +0.252756846 | +0.178753205 | +0.219157899 | +0.233413719 | +0.221269366 | 0.026352711 | 6 / 0 / 0 |
| C_LL_LG_native | +0.236633109 | +0.205094734 | +0.251860694 | +0.178746565 | +0.219030568 | +0.232780532 | +0.220691034 | 0.025989204 | 6 / 0 / 0 |
| D_J_anchor | +0.012588071 | -0.005450551 | -0.020813160 | +0.024360035 | -0.006702716 | -0.034573906 | -0.005098705 | 0.021443263 | 2 / 4 / 0 |
| D_J_native | +0.011419774 | -0.005792363 | -0.021462542 | +0.024819914 | -0.006613377 | -0.034809829 | -0.005406404 | 0.021543989 | 2 / 4 / 0 |
| H_GL | +0.000102806 | +0.000193772 | +0.000246769 | +0.000466519 | +0.000216671 | +0.000397264 | +0.000270633 | 0.000135618 | 6 / 0 / 0 |
| H_LG | +0.001271102 | +0.000535584 | +0.000896152 | +0.000006640 | +0.000127331 | +0.000633187 | +0.000578333 | 0.000472443 | 6 / 0 / 0 |
| M_K_anchor | +0.011188343 | -0.004729560 | +0.014968052 | -0.005139566 | -0.007010307 | -0.000545581 | +0.001455230 | 0.009324606 | 2 / 4 / 0 |
| M_K_native | +0.010465400 | -0.005487854 | +0.014256449 | -0.005540370 | -0.007408365 | -0.001096895 | +0.000864728 | 0.009221537 | 2 / 4 / 0 |

### Chart O · along
#### 0 training exposures
| Contrast | B1 | B2 | B3 | B4 | B5 | B6 | Mean | Sample SD | + / − / 0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| C_GG_GL_native | +0.035159473 | +0.094846398 | +0.066122907 | +0.080622214 | -0.065177283 | +0.008858217 | +0.036738654 | 0.058876790 | 5 / 1 / 0 |
| C_GG_LG_native | -0.018014349 | +0.122779680 | +0.064518749 | +0.110359297 | -0.065676138 | +0.039502999 | +0.042245040 | 0.073358288 | 4 / 2 / 0 |
| C_LL_GL_anchor | +0.035159473 | +0.094846398 | +0.066122907 | +0.080622214 | -0.065177283 | +0.008858217 | +0.036738654 | 0.058876790 | 5 / 1 / 0 |
| C_LL_GL_native | +0.035159473 | +0.094846398 | +0.066122907 | +0.080622214 | -0.065177283 | +0.008858217 | +0.036738654 | 0.058876790 | 5 / 1 / 0 |
| C_LL_LG_anchor | -0.018014349 | +0.122779680 | +0.064518749 | +0.110359297 | -0.065676138 | +0.039502999 | +0.042245040 | 0.073358288 | 4 / 2 / 0 |
| C_LL_LG_native | -0.018014349 | +0.122779680 | +0.064518749 | +0.110359297 | -0.065676138 | +0.039502999 | +0.042245040 | 0.073358288 | 4 / 2 / 0 |
| D_J_anchor | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0 / 0 / 6 |
| D_J_native | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0 / 0 / 6 |
| H_GL | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0 / 0 / 6 |
| H_LG | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0 / 0 / 6 |
| M_K_anchor | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0 / 0 / 6 |
| M_K_native | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0 / 0 / 6 |

#### 256 training exposures
| Contrast | B1 | B2 | B3 | B4 | B5 | B6 | Mean | Sample SD | + / − / 0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| C_GG_GL_native | +0.138023734 | +0.105333153 | +0.112038973 | +0.058361438 | +0.131132230 | +0.094233148 | +0.106520446 | 0.028636790 | 6 / 0 / 0 |
| C_GG_LG_native | +0.123198487 | +0.120949528 | +0.135727259 | +0.070479852 | +0.160642448 | +0.123967067 | +0.122494107 | 0.029465052 | 6 / 0 / 0 |
| C_LL_GL_anchor | +0.159130747 | +0.124673878 | +0.149411581 | +0.092908715 | +0.171326755 | +0.144227958 | +0.140279939 | 0.027949288 | 6 / 0 / 0 |
| C_LL_GL_native | +0.159131913 | +0.124665197 | +0.149316424 | +0.092872870 | +0.171313301 | +0.144193890 | +0.140248933 | 0.027952417 | 6 / 0 / 0 |
| C_LL_LG_anchor | +0.147067176 | +0.152679068 | +0.190886460 | +0.129242651 | +0.212314216 | +0.183534296 | +0.169287311 | 0.031285643 | 6 / 0 / 0 |
| C_LL_LG_native | +0.147073739 | +0.152680607 | +0.190882442 | +0.129242915 | +0.212313895 | +0.183531435 | +0.169287505 | 0.031283577 | 6 / 0 / 0 |
| D_J_anchor | +0.002761675 | +0.012388814 | +0.017786593 | +0.024215522 | +0.011477242 | +0.009572419 | +0.013033711 | 0.007320608 | 6 / 0 / 0 |
| D_J_native | +0.002767073 | +0.012399034 | +0.017877732 | +0.024251630 | +0.011490376 | +0.009603627 | +0.013064912 | 0.007338316 | 6 / 0 / 0 |
| H_GL | -0.000001166 | +0.000008681 | +0.000095156 | +0.000035844 | +0.000013454 | +0.000034068 | +0.000031006 | 0.000034611 | 5 / 1 / 0 |
| H_LG | -0.000006563 | -0.000001538 | +0.000004017 | -0.000000264 | +0.000000320 | +0.000002861 | -0.000000194 | 0.000003734 | 3 / 3 / 0 |
| M_K_anchor | +0.000057031 | +0.000570336 | +0.003339002 | +0.001505540 | -0.001542464 | +0.001136734 | +0.000844363 | 0.001620974 | 5 / 1 / 0 |
| M_K_native | +0.000040721 | +0.000572570 | +0.003317833 | +0.001509344 | -0.001549989 | +0.001132141 | +0.000837103 | 0.001618356 | 5 / 1 / 0 |

#### 1,024 training exposures
| Contrast | B1 | B2 | B3 | B4 | B5 | B6 | Mean | Sample SD | + / − / 0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| C_GG_GL_native | +0.277426779 | +0.262735958 | +0.395037548 | +0.140611943 | +0.297800789 | +0.227945587 | +0.266926434 | 0.083628174 | 6 / 0 / 0 |
| C_GG_LG_native | +0.248064804 | +0.291542511 | +0.388383364 | +0.187283886 | +0.330899746 | +0.259420396 | +0.284265784 | 0.069859059 | 6 / 0 / 0 |
| C_LL_GL_anchor | +0.271475936 | +0.277518724 | +0.344389948 | +0.200007884 | +0.279307049 | +0.310503193 | +0.280533789 | 0.048068359 | 6 / 0 / 0 |
| C_LL_GL_native | +0.271445930 | +0.277369859 | +0.344056137 | +0.199879547 | +0.279317286 | +0.310345113 | +0.280402312 | 0.048006013 | 6 / 0 / 0 |
| C_LL_LG_anchor | +0.264030888 | +0.345253903 | +0.397814102 | +0.263364968 | +0.340205538 | +0.370496321 | +0.330194287 | 0.055439090 | 6 / 0 / 0 |
| C_LL_LG_native | +0.264032858 | +0.345250009 | +0.397808909 | +0.263363218 | +0.340204606 | +0.370486098 | +0.330190950 | 0.055436044 | 6 / 0 / 0 |
| D_J_anchor | +0.021916927 | +0.038928626 | +0.060078339 | +0.016685142 | +0.027799532 | +0.028518319 | +0.032321148 | 0.015503286 | 6 / 0 / 0 |
| D_J_native | +0.021948903 | +0.039073596 | +0.060406957 | +0.016811729 | +0.027788363 | +0.028666176 | +0.032449287 | 0.015597052 | 6 / 0 / 0 |
| H_GL | +0.000030006 | +0.000148865 | +0.000333811 | +0.000128337 | -0.000010236 | +0.000158079 | +0.000131477 | 0.000120281 | 5 / 1 / 0 |
| H_LG | -0.000001970 | +0.000003894 | +0.000005194 | +0.000001750 | +0.000000933 | +0.000010222 | +0.000003337 | 0.000004186 | 5 / 1 / 0 |
| M_K_anchor | +0.007028817 | +0.000631830 | +0.012966343 | +0.001243347 | -0.000497805 | -0.002104240 | +0.003211382 | 0.005696898 | 4 / 2 / 0 |
| M_K_native | +0.006994507 | +0.000623218 | +0.012838774 | +0.001228093 | -0.000506371 | -0.002149949 | +0.003171379 | 0.005660154 | 4 / 2 / 0 |

#### 4,096 training exposures
| Contrast | B1 | B2 | B3 | B4 | B5 | B6 | Mean | Sample SD | + / − / 0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| C_GG_GL_native | +0.529517360 | +0.595877384 | +0.552641540 | +0.493904103 | +0.482821719 | +0.531166842 | +0.530988158 | 0.040931427 | 6 / 0 / 0 |
| C_GG_LG_native | +0.480930382 | +0.601198794 | +0.581601408 | +0.538748835 | +0.556972652 | +0.561839159 | +0.553548538 | 0.041546112 | 6 / 0 / 0 |
| C_LL_GL_anchor | +0.465598519 | +0.486968560 | +0.426649926 | +0.443767663 | +0.455470971 | +0.467824308 | +0.457713324 | 0.020903212 | 6 / 0 / 0 |
| C_LL_GL_native | +0.465744521 | +0.486795033 | +0.426427838 | +0.442910085 | +0.455002704 | +0.467396583 | +0.457379461 | 0.021017172 | 6 / 0 / 0 |
| C_LL_LG_anchor | +0.359710293 | +0.486133237 | +0.393493175 | +0.559866560 | +0.525141368 | +0.470049926 | +0.465732427 | 0.076530639 | 6 / 0 / 0 |
| C_LL_LG_native | +0.358950862 | +0.485683860 | +0.392910917 | +0.559967018 | +0.525084194 | +0.469857399 | +0.465409042 | 0.076840761 | 6 / 0 / 0 |
| D_J_anchor | -0.057301247 | -0.006156732 | -0.062116618 | +0.071254165 | -0.004480535 | -0.028446699 | -0.014541278 | 0.048615976 | 1 / 5 / 0 |
| D_J_native | -0.058206681 | -0.006432583 | -0.062476789 | +0.072212200 | -0.004069442 | -0.028211501 | -0.014530799 | 0.049179124 | 1 / 5 / 0 |
| H_GL | -0.000146003 | +0.000173526 | +0.000222088 | +0.000857578 | +0.000468267 | +0.000427725 | +0.000333864 | 0.000337528 | 5 / 1 / 0 |
| H_LG | +0.000759431 | +0.000449377 | +0.000582258 | -0.000100458 | +0.000057174 | +0.000192527 | +0.000323385 | 0.000328835 | 5 / 1 / 0 |
| M_K_anchor | +0.029974387 | -0.004408675 | +0.021192334 | -0.027561156 | -0.008043137 | +0.001486922 | +0.002106779 | 0.020817802 | 3 / 3 / 0 |
| M_K_native | +0.029449596 | -0.005341792 | +0.020362934 | -0.028187774 | -0.008528228 | +0.000654867 | +0.001401601 | 0.020815311 | 3 / 3 / 0 |

### Chart O · mse
#### 0 training exposures
| Contrast | B1 | B2 | B3 | B4 | B5 | B6 | Mean | Sample SD | + / − / 0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| C_GG_GL_native | +2.184563424 | +1.910510761 | +3.788062866 | +2.360053585 | +2.725226525 | +2.652022381 | +2.603406590 | 0.653508837 | 6 / 0 / 0 |
| C_GG_LG_native | +2.212309972 | +1.955089074 | +3.121482246 | +2.279056027 | +2.577901611 | +2.733428660 | +2.479877932 | 0.417822476 | 6 / 0 / 0 |
| C_LL_GL_anchor | +2.184563424 | +1.910510761 | +3.788062866 | +2.360053585 | +2.725226525 | +2.652022381 | +2.603406590 | 0.653508837 | 6 / 0 / 0 |
| C_LL_GL_native | +2.184563424 | +1.910510761 | +3.788062866 | +2.360053585 | +2.725226525 | +2.652022381 | +2.603406590 | 0.653508837 | 6 / 0 / 0 |
| C_LL_LG_anchor | +2.212309972 | +1.955089074 | +3.121482246 | +2.279056027 | +2.577901611 | +2.733428660 | +2.479877932 | 0.417822476 | 6 / 0 / 0 |
| C_LL_LG_native | +2.212309972 | +1.955089074 | +3.121482246 | +2.279056027 | +2.577901611 | +2.733428660 | +2.479877932 | 0.417822476 | 6 / 0 / 0 |
| D_J_anchor | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0 / 0 / 6 |
| D_J_native | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0 / 0 / 6 |
| H_GL | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0 / 0 / 6 |
| H_LG | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0 / 0 / 6 |
| M_K_anchor | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0 / 0 / 6 |
| M_K_native | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0 / 0 / 6 |

#### 256 training exposures
| Contrast | B1 | B2 | B3 | B4 | B5 | B6 | Mean | Sample SD | + / − / 0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| C_GG_GL_native | +1.070389279 | +1.027194563 | +1.014358304 | +1.049677023 | +1.004682690 | +1.108788259 | +1.045848353 | 0.039019345 | 6 / 0 / 0 |
| C_GG_LG_native | +1.092704093 | +1.002432488 | +1.009751437 | +1.009126360 | +0.955875847 | +1.207767488 | +1.046276285 | 0.090602041 | 6 / 0 / 0 |
| C_LL_GL_anchor | +1.060105672 | +1.020590932 | +0.992602868 | +1.047819349 | +0.985037932 | +1.020612605 | +1.021128226 | 0.029490396 | 6 / 0 / 0 |
| C_LL_GL_native | +1.060126897 | +1.020605270 | +0.992768623 | +1.047880469 | +0.985060593 | +1.020674576 | +1.021186071 | 0.029469236 | 6 / 0 / 0 |
| C_LL_LG_anchor | +1.071822214 | +0.970753399 | +0.939007821 | +0.982776355 | +0.921024150 | +1.076030929 | +0.993569145 | 0.066030668 | 6 / 0 / 0 |
| C_LL_LG_native | +1.071819414 | +0.970747532 | +0.939019869 | +0.982772975 | +0.921023048 | +1.076068174 | +0.993575169 | 0.066038076 | 6 / 0 / 0 |
| D_J_anchor | -0.010598272 | -0.025075457 | -0.048988179 | -0.024492331 | -0.015206939 | -0.043560904 | -0.027987014 | 0.015296952 | 0 / 6 / 0 |
| D_J_native | -0.010622297 | -0.025095662 | -0.049141887 | -0.024556830 | -0.015230702 | -0.043585631 | -0.028038835 | 0.015331095 | 0 / 6 / 0 |
| H_GL | -0.000021225 | -0.000014338 | -0.000165756 | -0.000061119 | -0.000022660 | -0.000061971 | -0.000057845 | 0.000056823 | 0 / 6 / 0 |
| H_LG | +0.000002800 | +0.000005867 | -0.000012047 | +0.000003380 | +0.000001102 | -0.000037245 | -0.000006024 | 0.000016550 | 4 / 2 / 0 |
| M_K_anchor | -0.008076900 | -0.002496127 | -0.008805417 | +0.001245586 | -0.002396140 | -0.006234174 | -0.004460529 | 0.003893131 | 1 / 5 / 0 |
| M_K_native | -0.008060653 | -0.002500542 | -0.008807912 | +0.001247626 | -0.002385638 | -0.006262586 | -0.004461618 | 0.003894555 | 1 / 5 / 0 |

#### 1,024 training exposures
| Contrast | B1 | B2 | B3 | B4 | B5 | B6 | Mean | Sample SD | + / − / 0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| C_GG_GL_native | +0.811051665 | +0.827249223 | +0.769338802 | +0.861205818 | +0.833567233 | +0.866677309 | +0.828181675 | 0.035660349 | 6 / 0 / 0 |
| C_GG_LG_native | +0.842142884 | +0.781471481 | +0.744766451 | +0.803396472 | +0.778502367 | +0.869153676 | +0.803238888 | 0.045525919 | 6 / 0 / 0 |
| C_LL_GL_anchor | +0.873421706 | +0.842358973 | +0.836649241 | +0.866615465 | +0.885497871 | +0.857487001 | +0.860338376 | 0.018634055 | 6 / 0 / 0 |
| C_LL_GL_native | +0.873489230 | +0.842559980 | +0.837099334 | +0.866800695 | +0.885500404 | +0.857685191 | +0.860522472 | 0.018497539 | 6 / 0 / 0 |
| C_LL_LG_anchor | +0.878287528 | +0.748920364 | +0.764468502 | +0.785252983 | +0.797162478 | +0.803542499 | +0.796272392 | 0.045067191 | 6 / 0 / 0 |
| C_LL_LG_native | +0.878295867 | +0.748919951 | +0.764455417 | +0.785260963 | +0.797162361 | +0.803567007 | +0.796276928 | 0.045072561 | 6 / 0 / 0 |
| D_J_anchor | -0.026225397 | -0.047660867 | -0.047608388 | -0.023553136 | -0.033270527 | -0.056420868 | -0.039123197 | 0.013320161 | 0 / 6 / 0 |
| D_J_native | -0.026284582 | -0.047862287 | -0.048071565 | -0.023730386 | -0.033273176 | -0.056594551 | -0.039302758 | 0.013397695 | 0 / 6 / 0 |
| H_GL | -0.000067524 | -0.000201007 | -0.000450093 | -0.000185231 | -0.000002532 | -0.000198190 | -0.000184096 | 0.000153489 | 0 / 6 / 0 |
| H_LG | -0.000008338 | +0.000000413 | +0.000013084 | -0.000007980 | +0.000000117 | -0.000024508 | -0.000004535 | 0.000012504 | 3 / 3 / 0 |
| M_K_anchor | -0.004342681 | -0.007395534 | -0.022085516 | -0.000657159 | -0.004453320 | -0.000592069 | -0.006587713 | 0.008019345 | 0 / 6 / 0 |
| M_K_native | -0.004293500 | -0.007378133 | -0.021892473 | -0.000633345 | -0.004441489 | -0.000530644 | -0.006528264 | 0.007960546 | 0 / 6 / 0 |

#### 4,096 training exposures
| Contrast | B1 | B2 | B3 | B4 | B5 | B6 | Mean | Sample SD | + / − / 0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| C_GG_GL_native | +0.494267937 | +0.568140676 | +0.550393237 | +0.640894168 | +0.631361683 | +0.557535685 | +0.573765564 | 0.054744405 | 6 / 0 / 0 |
| C_GG_LG_native | +0.586114635 | +0.605910798 | +0.605609260 | +0.622957473 | +0.634427715 | +0.616932827 | +0.611992118 | 0.016705527 | 6 / 0 / 0 |
| C_LL_GL_anchor | +0.499404499 | +0.544243018 | +0.485692829 | +0.616122782 | +0.593069245 | +0.524910715 | +0.543907181 | 0.051695995 | 6 / 0 / 0 |
| C_LL_GL_native | +0.499741440 | +0.544560896 | +0.486233077 | +0.616702768 | +0.593371067 | +0.525637426 | +0.544374446 | 0.051683053 | 6 / 0 / 0 |
| C_LL_LG_anchor | +0.577349601 | +0.580530599 | +0.552184672 | +0.597373848 | +0.596001389 | +0.555106313 | +0.576424404 | 0.019400412 | 6 / 0 / 0 |
| C_LL_LG_native | +0.579485566 | +0.581276076 | +0.553715093 | +0.597411358 | +0.596115125 | +0.556067496 | +0.577345119 | 0.018900351 | 6 / 0 / 0 |
| D_J_anchor | -0.013901595 | -0.001482541 | +0.011275820 | -0.000812239 | -0.000133888 | -0.029201544 | -0.005709331 | 0.014003039 | 1 / 5 / 0 |
| D_J_native | -0.012102572 | -0.001054942 | +0.012265994 | -0.001354714 | -0.000321974 | -0.028967072 | -0.005255880 | 0.013952235 | 1 / 5 / 0 |
| H_GL | -0.000336941 | -0.000317878 | -0.000540247 | -0.000579986 | -0.000301822 | -0.000726711 | -0.000467264 | 0.000174366 | 0 / 6 / 0 |
| H_LG | -0.002135964 | -0.000745477 | -0.001530421 | -0.000037511 | -0.000113736 | -0.000961182 | -0.000920715 | 0.000813902 | 0 / 6 / 0 |
| M_K_anchor | -0.022247659 | +0.022563480 | -0.000447685 | +0.009691202 | +0.007722251 | +0.003309722 | +0.003431885 | 0.014819644 | 4 / 2 / 0 |
| M_K_native | -0.020902214 | +0.024213037 | +0.001167480 | +0.010574800 | +0.008401613 | +0.004516740 | +0.004661909 | 0.014811825 | 5 / 1 / 0 |

### Chart N · off
#### 0 training exposures
| Contrast | B1 | B2 | B3 | B4 | B5 | B6 | Mean | Sample SD | + / − / 0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| C_GG_GL_native | +0.039369890 | -0.001823275 | -0.042039348 | -0.028287032 | -0.005960825 | -0.050478090 | -0.014869780 | 0.032795373 | 1 / 5 / 0 |
| C_GG_LG_native | +0.035764230 | +0.004710649 | -0.030548344 | -0.031356611 | -0.010773885 | -0.053856309 | -0.014343378 | 0.031622436 | 2 / 4 / 0 |
| C_LL_GL_anchor | +0.039369890 | -0.001823275 | -0.042039348 | -0.028287032 | -0.005960825 | -0.050478090 | -0.014869780 | 0.032795373 | 1 / 5 / 0 |
| C_LL_GL_native | +0.039369890 | -0.001823275 | -0.042039348 | -0.028287032 | -0.005960825 | -0.050478090 | -0.014869780 | 0.032795373 | 1 / 5 / 0 |
| C_LL_LG_anchor | +0.035764230 | +0.004710649 | -0.030548344 | -0.031356611 | -0.010773885 | -0.053856309 | -0.014343378 | 0.031622436 | 2 / 4 / 0 |
| C_LL_LG_native | +0.035764230 | +0.004710649 | -0.030548344 | -0.031356611 | -0.010773885 | -0.053856309 | -0.014343378 | 0.031622436 | 2 / 4 / 0 |
| D_J_anchor | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0 / 0 / 6 |
| D_J_native | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0 / 0 / 6 |
| H_GL | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0 / 0 / 6 |
| H_LG | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0 / 0 / 6 |
| M_K_anchor | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0 / 0 / 6 |
| M_K_native | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0 / 0 / 6 |

#### 256 training exposures
| Contrast | B1 | B2 | B3 | B4 | B5 | B6 | Mean | Sample SD | + / − / 0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| C_GG_GL_native | +0.012635488 | +0.002484314 | +0.005758061 | +0.005445571 | -0.008935169 | -0.007742383 | +0.001607647 | 0.008401327 | 4 / 2 / 0 |
| C_GG_LG_native | -0.000357581 | +0.005042902 | +0.010446203 | -0.000362962 | -0.005832213 | -0.013441869 | -0.000750920 | 0.008320203 | 2 / 4 / 0 |
| C_LL_GL_anchor | +0.020717329 | +0.008725485 | +0.010934556 | +0.004824891 | -0.007220383 | -0.002554287 | +0.005904599 | 0.009976557 | 4 / 2 / 0 |
| C_LL_GL_native | +0.020717727 | +0.008724454 | +0.010909320 | +0.004822123 | -0.007216897 | -0.002555644 | +0.005900180 | 0.009973451 | 4 / 2 / 0 |
| C_LL_LG_anchor | +0.004562370 | +0.013885212 | +0.016472258 | +0.006798510 | -0.000491194 | -0.003833243 | +0.006232319 | 0.007912694 | 4 / 2 / 0 |
| C_LL_LG_native | +0.004563093 | +0.013884109 | +0.016470677 | +0.006798970 | -0.000490508 | -0.003836990 | +0.006231559 | 0.007912884 | 4 / 2 / 0 |
| D_J_anchor | -0.003161890 | +0.002601138 | +0.000849559 | +0.007782152 | +0.003626232 | +0.004420529 | +0.002686287 | 0.003672626 | 5 / 1 / 0 |
| D_J_native | -0.003161565 | +0.002601067 | +0.000873215 | +0.007785381 | +0.003623434 | +0.004418140 | +0.002689945 | 0.003670698 | 5 / 1 / 0 |
| H_GL | -0.000000398 | +0.000001031 | +0.000025236 | +0.000002768 | -0.000003485 | +0.000001357 | +0.000004418 | 0.000010417 | 4 / 2 / 0 |
| H_LG | -0.000000723 | +0.000001103 | +0.000001581 | -0.000000460 | -0.000000687 | +0.000003746 | +0.000000760 | 0.000001760 | 3 / 3 / 0 |
| M_K_anchor | +0.001541003 | +0.000769713 | +0.002265161 | +0.000330916 | +0.000910076 | -0.000051521 | +0.000960891 | 0.000836496 | 5 / 1 / 0 |
| M_K_native | +0.001539115 | +0.000770918 | +0.002263687 | +0.000329268 | +0.000909529 | -0.000050863 | +0.000960275 | 0.000835816 | 5 / 1 / 0 |

#### 1,024 training exposures
| Contrast | B1 | B2 | B3 | B4 | B5 | B6 | Mean | Sample SD | + / − / 0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| C_GG_GL_native | +0.014879908 | +0.009782037 | +0.010401582 | +0.001874036 | +0.000494209 | +0.005318295 | +0.007125011 | 0.005527000 | 6 / 0 / 0 |
| C_GG_LG_native | +0.008341109 | +0.010589144 | +0.008569369 | +0.004314911 | +0.007231004 | +0.007047679 | +0.007682203 | 0.002079249 | 6 / 0 / 0 |
| C_LL_GL_anchor | +0.017871372 | +0.026939834 | +0.015264820 | +0.007750278 | +0.007274233 | +0.008231266 | +0.013888634 | 0.007765635 | 6 / 0 / 0 |
| C_LL_GL_native | +0.017867419 | +0.026918425 | +0.015200339 | +0.007733454 | +0.007283792 | +0.008226565 | +0.013871666 | 0.007757503 | 6 / 0 / 0 |
| C_LL_LG_anchor | +0.019771142 | +0.036656795 | +0.028371551 | +0.017979275 | +0.020708230 | +0.023685984 | +0.024528829 | 0.006966975 | 6 / 0 / 0 |
| C_LL_LG_native | +0.019777285 | +0.036647034 | +0.028366670 | +0.017979934 | +0.020707489 | +0.023683729 | +0.024527024 | 0.006962211 | 6 / 0 / 0 |
| D_J_anchor | +0.008438569 | +0.008909854 | +0.014938944 | +0.007788122 | +0.006697202 | +0.013725334 | +0.010083004 | 0.003395800 | 6 / 0 / 0 |
| D_J_native | +0.008448665 | +0.008921502 | +0.014998544 | +0.007805605 | +0.006686902 | +0.013727779 | +0.010098166 | 0.003411327 | 6 / 0 / 0 |
| H_GL | +0.000003953 | +0.000021409 | +0.000064481 | +0.000016825 | -0.000009559 | +0.000004701 | +0.000016968 | 0.000025694 | 5 / 1 / 0 |
| H_LG | -0.000006143 | +0.000009761 | +0.000004881 | -0.000000658 | +0.000000740 | +0.000002255 | +0.000001806 | 0.000005354 | 4 / 2 / 0 |
| M_K_anchor | +0.002173673 | +0.001811917 | +0.000265622 | +0.000763149 | +0.002109704 | -0.000064706 | +0.001176560 | 0.000980829 | 5 / 1 / 0 |
| M_K_native | +0.002169841 | +0.001812083 | +0.000256017 | +0.000764403 | +0.002108677 | -0.000064398 | +0.001174437 | 0.000981485 | 5 / 1 / 0 |

#### 4,096 training exposures
| Contrast | B1 | B2 | B3 | B4 | B5 | B6 | Mean | Sample SD | + / − / 0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| C_GG_GL_native | +0.343284479 | +0.242056682 | +0.223277744 | +0.018519787 | +0.115008213 | +0.029832597 | +0.161996584 | 0.129066741 | 6 / 0 / 0 |
| C_GG_LG_native | +0.192884429 | +0.161371202 | +0.145751916 | +0.027977264 | +0.117241312 | +0.031761000 | +0.112831187 | 0.068761096 | 6 / 0 / 0 |
| C_LL_GL_anchor | +0.453107444 | +0.380326255 | +0.309337871 | +0.097816298 | +0.260538425 | +0.168079828 | +0.278201020 | 0.131885265 | 6 / 0 / 0 |
| C_LL_GL_native | +0.453516416 | +0.380178703 | +0.308857229 | +0.097469781 | +0.260379419 | +0.167709092 | +0.278018440 | 0.132109345 | 6 / 0 / 0 |
| C_LL_LG_anchor | +0.257623275 | +0.268689039 | +0.188555902 | +0.091347532 | +0.207526520 | +0.136149759 | +0.191648671 | 0.068833111 | 6 / 0 / 0 |
| C_LL_LG_native | +0.256262610 | +0.266897007 | +0.187527531 | +0.091235401 | +0.207200648 | +0.135971026 | +0.190849037 | 0.068227721 | 6 / 0 / 0 |
| D_J_anchor | -0.045084119 | -0.030951736 | -0.043256141 | -0.015926243 | -0.055245005 | -0.033858473 | -0.037386953 | 0.013616372 | 0 / 6 / 0 |
| D_J_native | -0.046853757 | -0.032596216 | -0.043803870 | -0.015691856 | -0.055411870 | -0.033666470 | -0.038004006 | 0.013862761 | 0 / 6 / 0 |
| H_GL | -0.000408972 | +0.000147552 | +0.000480642 | +0.000346517 | +0.000159006 | +0.000370737 | +0.000182580 | 0.000317123 | 5 / 1 / 0 |
| H_LG | +0.001360665 | +0.001792032 | +0.001028371 | +0.000112130 | +0.000325872 | +0.000178733 | +0.000799634 | 0.000697791 | 6 / 0 / 0 |
| M_K_anchor | -0.002199983 | -0.006951980 | +0.018486472 | +0.002367344 | -0.007112984 | -0.011980734 | -0.001231978 | 0.010821736 | 2 / 4 / 0 |
| M_K_native | -0.003523091 | -0.007996178 | +0.017816912 | +0.002357706 | -0.007428508 | -0.012100197 | -0.001812226 | 0.010781880 | 2 / 4 / 0 |

### Chart N · along
#### 0 training exposures
| Contrast | B1 | B2 | B3 | B4 | B5 | B6 | Mean | Sample SD | + / − / 0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| C_GG_GL_native | +0.035159473 | +0.094846398 | +0.066122907 | +0.080622214 | -0.065177283 | +0.008858217 | +0.036738654 | 0.058876790 | 5 / 1 / 0 |
| C_GG_LG_native | -0.018014349 | +0.122779680 | +0.064518749 | +0.110359297 | -0.065676138 | +0.039502999 | +0.042245040 | 0.073358288 | 4 / 2 / 0 |
| C_LL_GL_anchor | +0.035159473 | +0.094846398 | +0.066122907 | +0.080622214 | -0.065177283 | +0.008858217 | +0.036738654 | 0.058876790 | 5 / 1 / 0 |
| C_LL_GL_native | +0.035159473 | +0.094846398 | +0.066122907 | +0.080622214 | -0.065177283 | +0.008858217 | +0.036738654 | 0.058876790 | 5 / 1 / 0 |
| C_LL_LG_anchor | -0.018014349 | +0.122779680 | +0.064518749 | +0.110359297 | -0.065676138 | +0.039502999 | +0.042245040 | 0.073358288 | 4 / 2 / 0 |
| C_LL_LG_native | -0.018014349 | +0.122779680 | +0.064518749 | +0.110359297 | -0.065676138 | +0.039502999 | +0.042245040 | 0.073358288 | 4 / 2 / 0 |
| D_J_anchor | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0 / 0 / 6 |
| D_J_native | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0 / 0 / 6 |
| H_GL | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0 / 0 / 6 |
| H_LG | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0 / 0 / 6 |
| M_K_anchor | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0 / 0 / 6 |
| M_K_native | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0 / 0 / 6 |

#### 256 training exposures
| Contrast | B1 | B2 | B3 | B4 | B5 | B6 | Mean | Sample SD | + / − / 0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| C_GG_GL_native | +0.060260173 | +0.033018489 | +0.054446954 | +0.001306795 | +0.053331838 | +0.030017442 | +0.038730282 | 0.022058155 | 6 / 0 / 0 |
| C_GG_LG_native | +0.042445891 | +0.036804097 | +0.071346759 | +0.005214103 | +0.065464809 | +0.047927056 | +0.044867119 | 0.023571321 | 6 / 0 / 0 |
| C_LL_GL_anchor | +0.069385907 | +0.033508338 | +0.070237458 | +0.020891427 | +0.073303464 | +0.059794176 | +0.054520128 | 0.022004727 | 6 / 0 / 0 |
| C_LL_GL_native | +0.069384850 | +0.033505149 | +0.070181974 | +0.020880359 | +0.073311590 | +0.059791220 | +0.054509190 | 0.022001907 | 6 / 0 / 0 |
| C_LL_LG_anchor | +0.051215517 | +0.046631548 | +0.098810206 | +0.032692964 | +0.093637031 | +0.080745361 | +0.067288771 | 0.027389237 | 6 / 0 / 0 |
| C_LL_LG_native | +0.051219720 | +0.046629912 | +0.098805018 | +0.032696879 | +0.093639098 | +0.080742961 | +0.067288931 | 0.027386970 | 6 / 0 / 0 |
| D_J_anchor | -0.000356107 | +0.009337603 | +0.011672942 | +0.007894230 | +0.008200596 | +0.003041572 | +0.006631806 | 0.004438692 | 5 / 1 / 0 |
| D_J_native | -0.000350847 | +0.009339155 | +0.011723239 | +0.007909213 | +0.008194537 | +0.003042128 | +0.006642904 | 0.004449018 | 5 / 1 / 0 |
| H_GL | +0.000001057 | +0.000003189 | +0.000055484 | +0.000011068 | -0.000008127 | +0.000002956 | +0.000010938 | 0.000022668 | 5 / 1 / 0 |
| H_LG | -0.000004203 | +0.000001636 | +0.000005188 | -0.000003915 | -0.000002067 | +0.000002400 | -0.000000160 | 0.000003807 | 3 / 3 / 0 |
| M_K_anchor | +0.000246483 | -0.000697945 | +0.003690253 | +0.000843162 | +0.000042836 | +0.001152268 | +0.000879509 | 0.001520862 | 5 / 1 / 0 |
| M_K_native | +0.000239543 | -0.000697644 | +0.003673565 | +0.000847936 | +0.000038446 | +0.001152750 | +0.000875766 | 0.001515696 | 5 / 1 / 0 |

#### 1,024 training exposures
| Contrast | B1 | B2 | B3 | B4 | B5 | B6 | Mean | Sample SD | + / − / 0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| C_GG_GL_native | +0.054517255 | +0.053814870 | +0.071524992 | +0.022491187 | +0.054163031 | +0.039719730 | +0.049371844 | 0.016587141 | 6 / 0 / 0 |
| C_GG_LG_native | +0.049717527 | +0.054531122 | +0.076567234 | +0.032233602 | +0.071532173 | +0.053332200 | +0.056318976 | 0.015982709 | 6 / 0 / 0 |
| C_LL_GL_anchor | +0.055104969 | +0.078123103 | +0.095271958 | +0.048836968 | +0.094525661 | +0.081516873 | +0.075563255 | 0.019610406 | 6 / 0 / 0 |
| C_LL_GL_native | +0.055107322 | +0.078103267 | +0.095148260 | +0.048803972 | +0.094543835 | +0.081507904 | +0.075535760 | 0.019596557 | 6 / 0 / 0 |
| C_LL_LG_anchor | +0.051694489 | +0.096330035 | +0.136380696 | +0.073589657 | +0.123189387 | +0.108550299 | +0.098289094 | 0.031499982 | 6 / 0 / 0 |
| C_LL_LG_native | +0.051698910 | +0.096320849 | +0.136372002 | +0.073589828 | +0.123189966 | +0.108547464 | +0.098286503 | 0.031496566 | 6 / 0 / 0 |
| D_J_anchor | +0.001389247 | +0.017490681 | +0.036066496 | +0.015010274 | +0.011294584 | +0.013420957 | +0.015778706 | 0.011382782 | 6 / 0 / 0 |
| D_J_native | +0.001391316 | +0.017501331 | +0.036181500 | +0.015043440 | +0.011276988 | +0.013427090 | +0.015803611 | 0.011424280 | 6 / 0 / 0 |
| H_GL | -0.000002353 | +0.000019836 | +0.000123698 | +0.000032996 | -0.000018174 | +0.000008969 | +0.000027495 | 0.000050326 | 4 / 2 / 0 |
| H_LG | -0.000004422 | +0.000009186 | +0.000008694 | -0.000000171 | -0.000000579 | +0.000002835 | +0.000002591 | 0.000005434 | 3 / 3 / 0 |
| M_K_anchor | +0.002925064 | -0.001281580 | +0.002518362 | -0.000556222 | -0.001946685 | -0.000930690 | +0.000121375 | 0.002069654 | 2 / 4 / 0 |
| M_K_native | +0.002921442 | -0.001289512 | +0.002494672 | -0.000557000 | -0.001947173 | -0.000932798 | +0.000114939 | 0.002064637 | 2 / 4 / 0 |

#### 4,096 training exposures
| Contrast | B1 | B2 | B3 | B4 | B5 | B6 | Mean | Sample SD | + / − / 0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| C_GG_GL_native | +0.174437456 | +0.160596450 | +0.196746049 | +0.096675840 | +0.196383941 | +0.104223842 | +0.154843929 | 0.044371788 | 6 / 0 / 0 |
| C_GG_LG_native | +0.171272338 | +0.176029748 | +0.221538982 | +0.121815221 | +0.241024133 | +0.134982869 | +0.177777215 | 0.046741272 | 6 / 0 / 0 |
| C_LL_GL_anchor | +0.181110632 | +0.157600568 | +0.115365074 | +0.077839746 | +0.145133436 | +0.115845245 | +0.132149117 | 0.036635030 | 6 / 0 / 0 |
| C_LL_GL_native | +0.182436829 | +0.158175664 | +0.115496801 | +0.077611904 | +0.145122649 | +0.115841380 | +0.132447538 | 0.037125632 | 6 / 0 / 0 |
| C_LL_LG_anchor | +0.037721019 | +0.090781614 | +0.091879982 | +0.106945288 | +0.170515368 | +0.120494541 | +0.103056302 | 0.043391749 | 6 / 0 / 0 |
| C_LL_LG_native | +0.037085532 | +0.090162688 | +0.091624727 | +0.106975578 | +0.170742119 | +0.120490611 | +0.102846876 | 0.043702383 | 6 / 0 / 0 |
| D_J_anchor | -0.140224496 | -0.082252252 | -0.048278025 | +0.003966160 | -0.019258259 | -0.026109732 | -0.052026101 | 0.052128971 | 1 / 5 / 0 |
| D_J_native | -0.142186179 | -0.083446274 | -0.048665007 | +0.004224292 | -0.019020721 | -0.026109797 | -0.052533948 | 0.053011193 | 1 / 5 / 0 |
| H_GL | -0.001326197 | -0.000575096 | -0.000131727 | +0.000227842 | +0.000010787 | +0.000003865 | -0.000298421 | 0.000570017 | 3 / 3 / 0 |
| H_LG | +0.000635486 | +0.000618926 | +0.000255255 | -0.000030290 | -0.000226751 | +0.000003930 | +0.000209426 | 0.000358123 | 4 / 2 / 0 |
| M_K_anchor | -0.007775674 | -0.011675469 | +0.017299920 | -0.001618730 | -0.021040745 | -0.011631497 | -0.006073699 | 0.013079380 | 1 / 5 / 0 |
| M_K_native | -0.009002253 | -0.012814982 | +0.016508037 | -0.001763005 | -0.021529722 | -0.011939315 | -0.006756873 | 0.013061638 | 1 / 5 / 0 |

### Chart N · mse
#### 0 training exposures
| Contrast | B1 | B2 | B3 | B4 | B5 | B6 | Mean | Sample SD | + / − / 0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| C_GG_GL_native | +2.200614056 | +1.982065922 | +3.847902647 | +2.441624155 | +2.687908302 | +2.683283036 | +2.640566353 | 0.652454710 | 6 / 0 / 0 |
| C_GG_LG_native | +2.185033102 | +2.046912177 | +3.176021660 | +2.385273645 | +2.541938830 | +2.791101707 | +2.521046854 | 0.414367323 | 6 / 0 / 0 |
| C_LL_GL_anchor | +2.200614056 | +1.982065922 | +3.847902647 | +2.441624155 | +2.687908302 | +2.683283036 | +2.640566353 | 0.652454710 | 6 / 0 / 0 |
| C_LL_GL_native | +2.200614056 | +1.982065922 | +3.847902647 | +2.441624155 | +2.687908302 | +2.683283036 | +2.640566353 | 0.652454710 | 6 / 0 / 0 |
| C_LL_LG_anchor | +2.185033102 | +2.046912177 | +3.176021660 | +2.385273645 | +2.541938830 | +2.791101707 | +2.521046854 | 0.414367323 | 6 / 0 / 0 |
| C_LL_LG_native | +2.185033102 | +2.046912177 | +3.176021660 | +2.385273645 | +2.541938830 | +2.791101707 | +2.521046854 | 0.414367323 | 6 / 0 / 0 |
| D_J_anchor | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0 / 0 / 6 |
| D_J_native | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0 / 0 / 6 |
| H_GL | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0 / 0 / 6 |
| H_LG | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0 / 0 / 6 |
| M_K_anchor | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0 / 0 / 6 |
| M_K_native | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0 / 0 / 6 |

#### 256 training exposures
| Contrast | B1 | B2 | B3 | B4 | B5 | B6 | Mean | Sample SD | + / − / 0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| C_GG_GL_native | +1.158817720 | +1.087919212 | +1.090232855 | +1.098484892 | +1.094128673 | +1.187299969 | +1.119480553 | 0.042619169 | 6 / 0 / 0 |
| C_GG_LG_native | +1.178803164 | +1.093010436 | +1.098127862 | +1.084582488 | +1.090908983 | +1.283042162 | +1.138079183 | 0.079229959 | 6 / 0 / 0 |
| C_LL_GL_anchor | +1.157960649 | +1.070678487 | +1.079534262 | +1.107246501 | +1.094269373 | +1.140134064 | +1.108303889 | 0.034410469 | 6 / 0 / 0 |
| C_LL_GL_native | +1.157978945 | +1.070683826 | +1.079612015 | +1.107258525 | +1.094263741 | +1.140139770 | +1.108322804 | 0.034403034 | 6 / 0 / 0 |
| C_LL_LG_anchor | +1.178694390 | +1.064312425 | +1.055825176 | +1.082487774 | +1.070379549 | +1.230119888 | +1.113636534 | 0.072687453 | 6 / 0 / 0 |
| C_LL_LG_native | +1.178698405 | +1.064317388 | +1.055835192 | +1.082480331 | +1.070377535 | +1.230152571 | +1.113643570 | 0.072697258 | 6 / 0 / 0 |
| D_J_anchor | +0.000748297 | -0.011457287 | -0.031604093 | -0.010856323 | -0.020670134 | -0.005756368 | -0.013265985 | 0.011427860 | 1 / 5 / 0 |
| D_J_native | +0.000734015 | -0.011457663 | -0.031671830 | -0.010875791 | -0.020666516 | -0.005729391 | -0.013277863 | 0.011448366 | 1 / 5 / 0 |
| H_GL | -0.000018297 | -0.000005339 | -0.000077752 | -0.000012025 | +0.000005632 | -0.000005705 | -0.000018914 | 0.000029903 | 1 / 5 / 0 |
| H_LG | -0.000004015 | -0.000004962 | -0.000010016 | +0.000007443 | +0.000002014 | -0.000032682 | -0.000007036 | 0.000013940 | 2 / 4 / 0 |
| M_K_anchor | -0.012688116 | -0.009046120 | -0.001731163 | +0.008707846 | -0.007374927 | -0.008276017 | -0.005068083 | 0.007621198 | 1 / 5 / 0 |
| M_K_native | -0.012692721 | -0.009051674 | -0.001747761 | +0.008714328 | -0.007374620 | -0.008307396 | -0.005076641 | 0.007626222 | 1 / 5 / 0 |

#### 1,024 training exposures
| Contrast | B1 | B2 | B3 | B4 | B5 | B6 | Mean | Sample SD | + / − / 0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| C_GG_GL_native | +1.012226004 | +0.997391173 | +0.994113431 | +0.966152448 | +1.039023195 | +1.024169887 | +1.005512690 | 0.025539163 | 6 / 0 / 0 |
| C_GG_LG_native | +1.024934417 | +0.998047879 | +0.994924613 | +0.960515019 | +1.015321399 | +1.020451171 | +1.002365750 | 0.023789805 | 6 / 0 / 0 |
| C_LL_GL_anchor | +1.017010386 | +0.989701762 | +1.007665863 | +0.961166924 | +1.020866340 | +1.027325495 | +1.003956128 | 0.024699641 | 6 / 0 / 0 |
| C_LL_GL_native | +1.017022153 | +0.989749180 | +1.007830494 | +0.961209563 | +1.020843745 | +1.027337387 | +1.003998754 | 0.024684821 | 6 / 0 / 0 |
| C_LL_LG_anchor | +1.015492587 | +0.965524611 | +0.972581647 | +0.937920912 | +0.989626462 | +0.995302778 | +0.979408166 | 0.026906075 | 6 / 0 / 0 |
| C_LL_LG_native | +1.015477114 | +0.965545132 | +0.972586093 | +0.937920797 | +0.989628393 | +0.995310342 | +0.979411312 | 0.026900659 | 6 / 0 / 0 |
| D_J_anchor | -0.014226212 | -0.024833858 | -0.035895397 | -0.017608584 | -0.007538082 | -0.028304001 | -0.021401022 | 0.010271942 | 0 / 6 / 0 |
| D_J_native | -0.014253452 | -0.024860754 | -0.036055583 | -0.017651337 | -0.007513555 | -0.028308330 | -0.021440502 | 0.010319274 | 0 / 6 / 0 |
| H_GL | -0.000011768 | -0.000047418 | -0.000164631 | -0.000042638 | +0.000022596 | -0.000011892 | -0.000042625 | 0.000064898 | 1 / 5 / 0 |
| H_LG | +0.000015472 | -0.000020521 | -0.000004446 | +0.000000115 | -0.000001931 | -0.000007564 | -0.000003146 | 0.000011678 | 2 / 4 / 0 |
| M_K_anchor | -0.008011022 | -0.001557711 | -0.006122015 | -0.002147508 | -0.004190981 | +0.002570398 | -0.003243140 | 0.003735166 | 1 / 5 / 0 |
| M_K_native | -0.008003459 | -0.001553574 | -0.006100766 | -0.002150495 | -0.004188672 | +0.002569397 | -0.003237928 | 0.003729735 | 1 / 5 / 0 |

#### 4,096 training exposures
| Contrast | B1 | B2 | B3 | B4 | B5 | B6 | Mean | Sample SD | + / − / 0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| C_GG_GL_native | +0.634600790 | +0.750602651 | +0.752243201 | +0.957204808 | +0.879590425 | +0.975599127 | +0.824973500 | 0.134326986 | 6 / 0 / 0 |
| C_GG_LG_native | +0.816907635 | +0.816152550 | +0.844595261 | +0.934492241 | +0.898191037 | +0.968578278 | +0.879819500 | 0.063963854 | 6 / 0 / 0 |
| C_LL_GL_anchor | +0.620469033 | +0.683950127 | +0.681320292 | +0.875251038 | +0.767057908 | +0.834587025 | +0.743772571 | 0.098751034 | 6 / 0 / 0 |
| C_LL_GL_native | +0.621194962 | +0.684096432 | +0.681802518 | +0.875859843 | +0.767338474 | +0.834940488 | +0.744205453 | 0.098731620 | 6 / 0 / 0 |
| C_LL_LG_anchor | +0.804420424 | +0.795700602 | +0.834995826 | +0.888441478 | +0.813655160 | +0.901251522 | +0.839744169 | 0.044822691 | 6 / 0 / 0 |
| C_LL_LG_native | +0.807329702 | +0.799015225 | +0.837098349 | +0.888672542 | +0.814331692 | +0.901683269 | +0.841355130 | 0.043765753 | 6 / 0 / 0 |
| D_J_anchor | +0.001644546 | +0.046200576 | +0.061323474 | +0.035903007 | +0.027996639 | +0.073685346 | +0.041125598 | 0.025503903 | 6 / 0 / 0 |
| D_J_native | +0.003827895 | +0.049368895 | +0.062943771 | +0.035525266 | +0.028392605 | +0.073763630 | +0.042303677 | 0.025240880 | 6 / 0 / 0 |
| H_GL | -0.000725929 | -0.000146304 | -0.000482226 | -0.000608805 | -0.000280567 | -0.000353464 | -0.000432882 | 0.000214892 | 0 / 6 / 0 |
| H_LG | -0.002909277 | -0.003314623 | -0.002102524 | -0.000231064 | -0.000676532 | -0.000431747 | -0.001610961 | 0.001341458 | 0 / 6 / 0 |
| M_K_anchor | -0.030105154 | +0.000419649 | -0.030831302 | -0.010799150 | +0.012995196 | +0.018346586 | -0.006662362 | 0.021037287 | 3 / 3 / 0 |
| M_K_native | -0.028758478 | +0.002497416 | -0.029460723 | -0.010714740 | +0.013453186 | +0.018604268 | -0.005729845 | 0.020717854 | 3 / 3 / 0 |

