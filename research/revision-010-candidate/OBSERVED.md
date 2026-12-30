# Model 10: anchored dormant-bias completion preserves the material support interaction

**Observed, scoped frozen-state intervention.** Both teacher charts retain the positive material training-by-evaluation support interaction of Model 9 when the inactive relative-position offsets of the locally trained state are completed by the predeclared active-bias mean-shift rule. The completion itself increases the signed off-coordinate in every original block, by about .00144 (O) and .00156 (N) on average. This is small relative to the interaction's practical margin, but is not zero. The initial-corrected dominance contrast for O moves just across the old negative material threshold; N retains its already negative material gate. Neither result identifies a unique completion of a locally trained function, a general population law, or natural mediation.

> **Claim learned:** ⟨Model 10 graph refinement; NativeD → AnchorD on the same frozen L-trained state and global evaluator; signed off-coordinate H and the recomposed J and Q at 4,096 exposures; twelve supported captures, six original matched blocks and exact independent parent/native verification⟩ → H = +.001439468383 (O) / +.001562462477 (N); J remains materially positive at +.085629615287 / +.075004353274; Q is −.050242457132 / −.079121351054, with O just .000242457132 past the strict negative mean boundary. This is robustness to the particular implemented completion, not equivalence to NativeD or a universal completion law.

## 1. Intervention and causal query

The [native Model 9 result](../revision-009-candidate/OBSERVED.md) measured four responses `C_te`, with training support `t` and evaluation support `e` either global (G) or circular radius-two local (L) in both layers. The original Model 8 six matched training blocks, two teacher charts O=(.6,.8), N=(.2,√.96), checkpoints after 0, 256, 1,024 and 4,096 training-orbit exposures, and their fixed Development panels remain the only independent units. Model 10 measured the twelve existing L-trained states (one O and one N per block) at those same four clocks. No model was retrained, no new panel was drawn, and there are no new independent units. The signed off-coordinate is the reverse/secondary target-basis coefficient, `mixed.reverse.coefficient`, obtained by solving the two-basis finite-panel Gram system against prediction inner products. It is not unsigned leakage, an attention probability, or an uncorrected inner product: the completion changes globally admitted logits and normalization, which can alter the predicted function and thus its signed projection onto that basis.

The exactly implemented intervention is a frozen evaluation policy:

```text
BiasCompletionPolicy ∈ {NativeD, AnchorD}
A = {0,1,2,6,7}; D = {3,4,5}
d_lh(k) = mean_A effective_bias_lh(k) − mean_A effective_bias_lh(0)
AnchorD_lh,D(k) = effective_bias_lh,D(0) + d_lh(k)
```

The overlay uses the recorded raw binary32 positional parameter and relation scale to form effective binary32 logits, a fixed-order binary64 mean, and one binary32 rounding of the initially dormant effective offset plus the drift. Zero drift preserves the original exact effective bits. This is not a parameter-state patch: the read-only evaluation branch changes only the chosen dormant effective logits, and no new training or optimizer state is created.

For each source and clock, the three actual physical forward branches were: G with NativeD, G with AnchorD, L with AnchorD. The last is a parity witness, not a third scientific arm. In L the dormant offsets do not enter normalization; opening G admits them. The identical frozen inputs, parameter state, chart and panel are held fixed. The new response is

```text
H = C_LG^anchor − C_LG^native
J^anchor = J^native − H
Q^anchor = Q^native − H
L_G^anchor = L_G^native + H
V_L^anchor = V_L^native − H
L_L^anchor = L_L^native
```

Here `J = (C_LL − C_LG) − (C_GL − C_GG)`; `Q = (C_GL(k) − C_LG(k)) − (C_GL(0) − C_LG(0))` is the initial-corrected dominance functional. The remaining contrasts are `L_G = C_LG − C_GG`, `L_L = C_LL − C_GL`, and `V_L = C_LL − C_LG`. H at zero updates was exactly zero. The old diagonal and cross-support measures are immutable; the J/Q/L/V updates are explicit same-unit functional joins to those already captured values, not newly measured historic metrics. The signs in this algebra matter: positive H reduces J and makes Q more negative. The earlier [Model 9 Lean certificate](../revision-009-candidate/proof/CERTIFICATE.md) checks the finite controlled-response algebra, including the anchored zero-change identity J′=J−H and Q′=Q−H and invariance of the old diagonal and L_L. The exact zero-time and same-state/panel premises here are experimentally checked. These formal identities apply to the observed joins; the proof does not establish the empirical signs, numerical magnitudes or material gates, and no new universal identification theorem is asserted.

The graph and its query-local compilation are in the [native candidate graph](graph-model10-native-stencil-candidate.admg), [paired response graph](graph-model10-paired-response-candidate.admg), [graph delta](NATIVE_GRAPH_DELTA.txt) and [compiled contract](COMPILED_QUERY_CONTRACT.md). The structural addition explicitly separates `StoredRelativeBias` from `EffectiveRelativeBiasAtEval1/2`: `BiasCompletionPolicy`, `DormantLagSet`, `InitialRelativeBias`, `StoredRelativeBias`, `RawToEffectiveRelativeBiasScale` and `ActiveBiasMeanShiftAtClock` constrain the effective branch, which enters the actual evaluation tapes and downstream predictions and readouts. `CheckpointBinding`, `PanelReusePolicy` and the receipt/replay witnesses constrain which state, panel and contrast can be observed. They are integrity/provenance relations, not new mechanistic causes of learned weights. The masked support, forward normalization, and frozen-state intervention are kept distinct. The graph-only compiled scope is not a generic observational identification theorem.

## 2. Frozen endpoint decisions

The original rule is applied to the signed off-coordinate at 4,096 exposures: a positive material effect requires a mean strictly greater than +.05 and at least five of six strictly positive paired signs; negative material effect requires mean strictly less than −.05 and at least five negative signs. Sample SD describes variation among the same six blocks, not a calibrated uncertainty interval. There is no equivalence claim when a gate is missed.

| Chart | Contrast | Paired mean | Sample SD | + / − | Gate |
|---|---|---:|---:|---:|---|
| O | H | +.001439468383 | .000535381770 | 6 / 0 | No material directional gate |
| O | J native | +.087069083670 | .020970206491 | 6 / 0 | Positive |
| O | J anchor | +.085629615287 | .020568574475 | 6 / 0 | Positive |
| O | Q native | −.048802988749 | .037791371570 | 1 / 5 | No material directional gate |
| O | Q anchor | −.050242457132 | .038210947035 | 1 / 5 | Negative |
| N | H | +.001562462477 | .001047236755 | 6 / 0 | No material directional gate |
| N | J native | +.076566815751 | .011677949029 | 6 / 0 | Positive |
| N | J anchor | +.075004353274 | .010677499573 | 6 / 0 | Positive |
| N | Q native | −.077558888576 | .029392530878 | 0 / 6 | Negative |
| N | Q anchor | −.079121351054 | .030056178636 | 0 / 6 | Negative |

The interaction survives this specific completion in both charts, in all six individual blocks above the .05 practical threshold. The change in the O dominance decision is only .000242457 beyond the strict negative mean boundary; it is sensitive to that threshold and is not an increase in evidence for a qualitative mechanism beyond this controlled contrast. The originally supported common-L formation effects are invariant under the completion: signed off `L_L` means +.112171587 O and +.134397148 N, all six positive in each. Thus the original learned-state contrast at a common local evaluator cannot be attributed to the dormant biases opened by G.

The endpoint companion outcomes agree in direction with relief from this completion: signed along increases +.001362427 O / +.000594179 N (6/6 positive each); own-target MSE decreases −.002618004 O / −.002976361 N (6/6 negative each). Native and anchored GG endpoint MSE values are .643305430→.640687427 O and .880692735→.877716374 N. These are descriptive companions, not additional forecast successes or pooled independent units.

## 3. Forecast confrontation

| Frozen family | Hits | Misses | Explicitly unsupported |
|---|---:|---:|---:|
| completion_relief | 12 | 0 | 420 |
| completion_amplification | 0 | 12 | 420 |
| margin_retained_blockwise | 12 | 0 | 420 |
| margin_eroded_blockwise | 0 | 12 | 420 |
| open | 0 | 0 | 432 |

Each asserted comparison is an exact strict region at the original block and teacher coordinate. The relief and amplification families assert opposite signs of H. The retained/eroded families ask whether H is below/above the frozen per-block threshold (J^{native}_b-.05), not whether a mean or posterior passes. A hit is not a calibrated probability; the families are not mutually exclusive across the two dimensions. The 2,112 unsupported coordinates are neither predictions of zero nor missing measurements. The 72 registered summary coordinates contain 432 observed original-block values; all 2,160 family/key entries were scored exactly under the frozen rule.

## 4. Integrity, work and independent reconciliation

All twelve captured source portfolios completed and all six original matched pair guards supported. Each had all four clocks and actual three physical branches. There are 48 exact native GG replays against the original Model 9 measurement, 48 anchored LL parity replays, and 12 exact initial anchor/native GG parity witnesses. All 48 row guard vectors (eight Boolean guards per row) passed; these repeated readout flags are not independent units. Native state and original panel identities, overlay arithmetic, own-target power, Gram gate, normal equations and decomposition were checked. The local branch checked 4,718,592 excluded probability slots for exact positive zero.

| Actual work | Count |
|---|---:|
| Frozen evaluations (sequences, all branches) | 73,728 |
| Tokens | 589,824 |
| Leading forward MACs, native G | 3,441,426,432 |
| Leading forward MACs, anchored G | 3,441,426,432 |
| Leading forward MACs, anchored L | 3,365,928,960 |
| Leading forward MACs, total | 10,248,781,824 |
| Evaluated layer/head overlays | 384 |
| Dormant overlay coordinates | 1,152 |
| Training updates / backward MACs | 0 / 0 |

An independent direct read-only review of the native receipts and a separate exact parent-ledger scorer agreed on all 432 scored block values (bit-identical), all 72 summary signs/counts, all 2,160 forecast statuses and all 48 finite region boundaries (bit-identical). The two analyses independently joined the corresponding Model 9 historical effects; all 1,296 joined block values across 216 corresponding J/Q/L/V summaries were bit-identical. Direct compared 1,344 flat native/parent coordinate bits (including guards and work). The largest direct-vs-parent reported mean discrepancy was 2.22e−16 and sample SD discrepancy 4.86e−17; recomputed joined mean/SD differences did not exceed 2.78e−17. All algebraic re-expression residuals were below 2.3e−16. These are arithmetic representation checks, not scientific confidence intervals.

The archived effective-bias diagnostics (not new forecast endpoints) show endpoint block-mean active shift −.009056179 O and −.014266523 N; all six block means negative in both. Individual shifts nonetheless span [−.029484863,+.004187816] O and [−.052880395,+.002833739] N. The corresponding ideal common-shift fixed-input one-row softmax TV bound is at most .007371083 O and .013219329 N using the observed maximum absolute shift. This is an analytical bound on one fixed layer input under an ideal common-logit displacement; it is not a global network output bound or proof of the empirical sign of H. Effective-logit rounding and downstream nonlinear changes remain explicit.

## 5. Causal statement and graph evolution

**Claim certificate.** ⟨Model 10 graph refinement; frozen `do(BiasCompletionPolicy = AnchorD)` versus NativeD on actual L-trained checkpoints under G, with the original panel and chart; `H = Off(AnchorD) − Off(NativeD)` at clock 128 and same-unit `J^anchor = J^native − H`; twelve immutable paired source evaluations from six original blocks, exact replay and guard checks⟩ supports positive completion response in all six blocks of each chart, and **retention of the originally positive material support interaction under this specified completion**. The predeclared same-unit Q functional is negative and material in N and narrowly passes in O after the controlled completion. The native and anchored statements are both retained.

No observational identification claim, probabilistic edge confidence, or equivalence claim follows. The bias completion edge to the effective evaluative scores is a known implemented intervention; evidence supports a directional response only within this frozen profile, not a newly inferred causal arrow from a measured bias drift to learned-state formation. Model 9's robust common-L formation effect remains. Other completions, larger windows and architectures, other truths/data laws, and held-out populations remain untested. This inquiry's single global model should therefore retain the explicit completion policy and conditional evaluation branch without deleting the training-state pathway. The proposed next causal question is frozen layer-localization: compare GL and LG evaluation schedules on the same existing GG-trained and LL-trained checkpoints, with the original chart/panel, equal final reach and matched nominal pairwise work. This would test the location of support in expression before proposing new training interventions. It remains a candidate pending separate review, not a result, a new training grid, or an authorized run here.

## 6. Paired and companion tables

The following values give the actual measured responses and explicit historical joins at all clocks. The two chart outcomes in each original block remain correlated. The Q companion joins at earlier clocks and for along/MSE are descriptive calculations under the same algebra, not additional registered Q forecasting targets. Signs are strict; zero rows at initialization are an integrity identity rather than evidence for a later response being zero.

| Chart | Examples | H off mean / SD (+/−) | H along mean / SD (+/−) | H MSE mean / SD (+/−) |
|---|---:|---|---|---|
| O | 0 | +0.000000000 / 0.000000000 (0/0) | +0.000000000 / 0.000000000 (0/0) | +0.000000000 / 0.000000000 (0/0) |
| O | 256 | +0.000015714 / 0.000016611 (5/1) | +0.000038072 / 0.000042594 (6/0) | -0.000062780 / 0.000059864 (0/6) |
| O | 1024 | +0.000075449 / 0.000069181 (6/0) | +0.000174817 / 0.000161973 (5/1) | -0.000248080 / 0.000209231 (0/6) |
| O | 4096 | +0.001439468 / 0.000535382 (6/0) | +0.001362427 / 0.000242373 (6/0) | -0.002618004 / 0.001116607 (0/6) |
| N | 0 | +0.000000000 / 0.000000000 (0/0) | +0.000000000 / 0.000000000 (0/0) | +0.000000000 / 0.000000000 (0/0) |
| N | 256 | +0.000005794 / 0.000011393 (5/1) | +0.000014521 / 0.000031039 (5/1) | -0.000017393 / 0.000027610 (1/5) |
| N | 1024 | +0.000020897 / 0.000031327 (5/1) | +0.000036522 / 0.000062274 (4/2) | -0.000050983 / 0.000074939 (1/5) |
| N | 4096 | +0.001562462 / 0.001047237 (6/0) | +0.000594179 / 0.000373667 (6/0) | -0.002976361 / 0.002094420 (0/6) |

Endpoint signed off matched block values, in original block order (not new units):

| Block | Chart | H | J native | J anchor | Q native | Q anchor |
|---:|---|---:|---:|---:|---:|---:|
| 1 | O | +0.000742060 | +0.054994721 | +0.054252661 | +0.005384005 | +0.004641945 |
| 1 | N | +0.000800402 | +0.067701003 | +0.066900601 | -0.072581481 | -0.073381883 |
| 2 | O | +0.001854524 | +0.115009288 | +0.113154765 | -0.110288097 | -0.112142620 |
| 2 | N | +0.002178573 | +0.088617962 | +0.086439389 | -0.067567834 | -0.069746406 |
| 3 | O | +0.001487649 | +0.074433446 | +0.072945797 | -0.042319602 | -0.043807251 |
| 3 | N | +0.002983782 | +0.087885413 | +0.084901631 | -0.093661168 | -0.096644951 |
| 4 | O | +0.002096850 | +0.102145463 | +0.100048613 | -0.057924312 | -0.060021162 |
| 4 | N | +0.002274800 | +0.084388400 | +0.082113599 | -0.117907398 | -0.120182198 |
| 5 | O | +0.001581766 | +0.087231092 | +0.085649327 | -0.055008473 | -0.056590239 |
| 5 | N | +0.000668932 | +0.068529563 | +0.067860631 | -0.083718759 | -0.084387691 |
| 6 | O | +0.000873962 | +0.088600491 | +0.087726529 | -0.032661454 | -0.033535416 |
| 6 | N | +0.000468285 | +0.062278553 | +0.061810268 | -0.029916691 | -0.030384976 |

All measured coordinates and joined effects by chart, clock and metric (means; sample SD and sign counts for each coordinate are in the full tables below):

| Chart | Metric | Examples | C native | C anchor | H | J native | J anchor | Q native | Q anchor | L G native | L G anchor | V L native | V L anchor | L L invariant |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| O | off | 0 | -0.015869273 | -0.015869273 | +0.000000000 | +0.000000000 | +0.000000000 | +0.000000000 | +0.000000000 | +0.000000000 | +0.000000000 | +0.007802819 | +0.007802819 | +0.000000000 |
| O | off | 256 | -0.001492297 | -0.001476583 | +0.000015714 | +0.011490069 | +0.011474355 | -0.001058321 | -0.001074034 | +0.001025190 | +0.001040903 | +0.019259757 | +0.019244043 | +0.012515258 |
| O | off | 1024 | +0.008349109 | +0.008424558 | +0.000075449 | +0.028784160 | +0.028708710 | -0.000096674 | -0.000172123 | -0.003718855 | -0.003643405 | +0.032771450 | +0.032696001 | +0.025065305 |
| O | off | 4096 | +0.187782154 | +0.189221623 | +0.001439468 | +0.087069084 | +0.085629615 | -0.048802989 | -0.050242457 | +0.025102504 | +0.026541972 | +0.071171418 | +0.069731950 | +0.112171587 |
| O | along | 0 | +0.036887701 | +0.036887701 | +0.000000000 | +0.000000000 | +0.000000000 | +0.000000000 | +0.000000000 | +0.000000000 | +0.000000000 | +0.008393476 | +0.008393476 | +0.000000000 |
| O | along | 256 | +0.129638634 | +0.129676706 | +0.000038072 | +0.018570023 | +0.018531951 | -0.013875419 | -0.013913491 | +0.031394483 | +0.031432555 | +0.044482563 | +0.044444491 | +0.049964506 |
| O | along | 1024 | +0.263856694 | +0.264031511 | +0.000174817 | +0.046693191 | +0.046518374 | +0.006672922 | +0.006498105 | +0.007939615 | +0.008114433 | +0.069699205 | +0.069524388 | +0.054632807 |
| O | along | 4096 | +0.401780162 | +0.403142589 | +0.001362427 | +0.084252287 | +0.082889860 | +0.105204726 | +0.103842299 | -0.122299440 | -0.120937013 | +0.075551049 | +0.074188622 | -0.038047153 |
| O | mse | 0 | +2.555277498 | +2.555277498 | +0.000000000 | +0.000000000 | +0.000000000 | +0.000000000 | +0.000000000 | +0.000000000 | +0.000000000 | -0.086531632 | -0.086531632 | +0.000000000 |
| O | mse | 256 | +1.039638892 | +1.039576112 | -0.000062780 | -0.043567059 | -0.043504279 | +0.085956029 | +0.086018809 | -0.019128979 | -0.019191759 | -0.063271641 | -0.063208861 | -0.062696037 |
| O | mse | 1024 | +0.888883686 | +0.888635606 | -0.000248080 | -0.083312569 | -0.083064489 | +0.016630028 | +0.016878109 | +0.051081571 | +0.050833491 | -0.102132602 | -0.101884522 | -0.032230998 |
| O | mse | 4096 | +0.643305430 | +0.640687427 | -0.002618004 | -0.173731465 | -0.171113461 | +0.093491702 | +0.096109706 | +0.057177628 | +0.054559625 | -0.109593766 | -0.106975763 | -0.116553836 |
| N | off | 0 | -0.015869273 | -0.015869273 | +0.000000000 | +0.000000000 | +0.000000000 | +0.000000000 | +0.000000000 | +0.000000000 | +0.000000000 | +0.007802819 | +0.007802819 | +0.000000000 |
| N | off | 256 | +0.000461225 | +0.000467019 | +0.000005794 | +0.007874879 | +0.007869085 | -0.006962958 | -0.006968752 | +0.002180204 | +0.002185998 | +0.010894944 | +0.010889150 | +0.010055083 |
| N | off | 1024 | +0.005834309 | +0.005855206 | +0.000020897 | +0.022368712 | +0.022347815 | -0.005712419 | -0.005733316 | +0.001198600 | +0.001219497 | +0.025657712 | +0.025636815 | +0.023567312 |
| N | off | 4096 | +0.188951463 | +0.190513925 | +0.001562462 | +0.076566816 | +0.075004353 | -0.077558889 | -0.079121351 | +0.057830332 | +0.059392795 | +0.064641079 | +0.063078616 | +0.134397148 |
| N | along | 0 | +0.036887701 | +0.036887701 | +0.000000000 | +0.000000000 | +0.000000000 | +0.000000000 | +0.000000000 | +0.000000000 | +0.000000000 | +0.008393476 | +0.008393476 | +0.000000000 |
| N | along | 256 | +0.049478052 | +0.049492573 | +0.000014521 | +0.009989318 | +0.009974797 | -0.012380728 | -0.012395249 | +0.014543584 | +0.014558105 | +0.020545651 | +0.020531130 | +0.024532902 |
| N | along | 1024 | +0.068321474 | +0.068357995 | +0.000036522 | +0.023162255 | +0.023125733 | -0.021260915 | -0.021297437 | +0.022542063 | +0.022578585 | +0.032836879 | +0.032800357 | +0.045704318 |
| N | along | 4096 | +0.084543524 | +0.085137704 | +0.000594179 | +0.038943705 | +0.038349526 | +0.060155324 | +0.059561145 | -0.071513655 | -0.070919475 | +0.035978851 | +0.035384671 | -0.032569950 |
| N | mse | 0 | +2.592770320 | +2.592770320 | +0.000000000 | +0.000000000 | +0.000000000 | +0.000000000 | +0.000000000 | +0.000000000 | +0.000000000 | -0.082603504 | -0.082603504 | +0.000000000 |
| N | mse | 256 | +1.112478767 | +1.112461375 | -0.000017393 | -0.024679686 | -0.024662294 | +0.104043002 | +0.104060394 | -0.007995158 | -0.008012551 | -0.011235346 | -0.011217954 | -0.032674845 |
| N | mse | 1024 | +1.018933684 | +1.018882701 | -0.000050983 | -0.046479058 | -0.046428076 | +0.066224667 | +0.066275650 | +0.009386378 | +0.009335396 | -0.053471516 | -0.053420534 | -0.037092680 |
| N | mse | 4096 | +0.880692735 | +0.877716374 | -0.002976361 | -0.166491894 | -0.163515533 | +0.084668267 | +0.087644628 | +0.020764815 | +0.017788455 | -0.143662315 | -0.140685954 | -0.145727079 |

For complete descriptive variance/sign accounting the table below lists each observed or joined coordinate separately. A +/− count below six in total indicates exact zeros, not missing support. All quantities are finite means and sample SDs over the same six blocks.
| Chart | Metric | Examples | Contrast | Mean | Sample SD | +/− |
|---|---|---:|---|---:|---:|---:|
| O | off | 0 | C_native | -0.015869273 | 0.024574826 | 1/5 |
| O | off | 0 | C_anchor | -0.015869273 | 0.024574826 | 1/5 |
| O | off | 0 | H | +0.000000000 | 0.000000000 | 0/0 |
| O | off | 0 | J_native | +0.000000000 | 0.000000000 | 0/0 |
| O | off | 0 | J_anchor | +0.000000000 | 0.000000000 | 0/0 |
| O | off | 0 | Q_native | +0.000000000 | 0.000000000 | 0/0 |
| O | off | 0 | Q_anchor | +0.000000000 | 0.000000000 | 0/0 |
| O | off | 0 | L_G_native | +0.000000000 | 0.000000000 | 0/0 |
| O | off | 0 | L_G_anchor | +0.000000000 | 0.000000000 | 0/0 |
| O | off | 0 | V_L_native | +0.007802819 | 0.012512925 | 4/2 |
| O | off | 0 | V_L_anchor | +0.007802819 | 0.012512925 | 4/2 |
| O | off | 0 | L_L_invariant | +0.000000000 | 0.000000000 | 0/0 |
| O | off | 256 | C_native | -0.001492297 | 0.007464800 | 3/3 |
| O | off | 256 | C_anchor | -0.001476583 | 0.007474233 | 3/3 |
| O | off | 256 | H | +0.000015714 | 0.000016611 | 5/1 |
| O | off | 256 | J_native | +0.011490069 | 0.004579355 | 6/0 |
| O | off | 256 | J_anchor | +0.011474355 | 0.004584578 | 6/0 |
| O | off | 256 | Q_native | -0.001058321 | 0.011697461 | 3/3 |
| O | off | 256 | Q_anchor | -0.001074034 | 0.011693044 | 3/3 |
| O | off | 256 | L_G_native | +0.001025190 | 0.002983903 | 3/3 |
| O | off | 256 | L_G_anchor | +0.001040903 | 0.002991947 | 3/3 |
| O | off | 256 | V_L_native | +0.019259757 | 0.004564055 | 6/0 |
| O | off | 256 | V_L_anchor | +0.019244043 | 0.004561628 | 6/0 |
| O | off | 256 | L_L_invariant | +0.012515258 | 0.004350756 | 6/0 |
| O | off | 1024 | C_native | +0.008349109 | 0.005206848 | 6/0 |
| O | off | 1024 | C_anchor | +0.008424558 | 0.005243249 | 6/0 |
| O | off | 1024 | H | +0.000075449 | 0.000069181 | 6/0 |
| O | off | 1024 | J_native | +0.028784160 | 0.006727660 | 6/0 |
| O | off | 1024 | J_anchor | +0.028708710 | 0.006710832 | 6/0 |
| O | off | 1024 | Q_native | -0.000096674 | 0.017325428 | 3/3 |
| O | off | 1024 | Q_anchor | -0.000172123 | 0.017314960 | 3/3 |
| O | off | 1024 | L_G_native | -0.003718855 | 0.006799114 | 2/4 |
| O | off | 1024 | L_G_anchor | -0.003643405 | 0.006782517 | 2/4 |
| O | off | 1024 | V_L_native | +0.032771450 | 0.006424038 | 6/0 |
| O | off | 1024 | V_L_anchor | +0.032696001 | 0.006402177 | 6/0 |
| O | off | 1024 | L_L_invariant | +0.025065305 | 0.009495631 | 6/0 |
| O | off | 4096 | C_native | +0.187782154 | 0.045341928 | 6/0 |
| O | off | 4096 | C_anchor | +0.189221623 | 0.045803401 | 6/0 |
| O | off | 4096 | H | +0.001439468 | 0.000535382 | 6/0 |
| O | off | 4096 | J_native | +0.087069084 | 0.020970206 | 6/0 |
| O | off | 4096 | J_anchor | +0.085629615 | 0.020568574 | 6/0 |
| O | off | 4096 | Q_native | -0.048802989 | 0.037791372 | 1/5 |
| O | off | 4096 | Q_anchor | -0.050242457 | 0.038210947 | 1/5 |
| O | off | 4096 | L_G_native | +0.025102504 | 0.022537791 | 5/1 |
| O | off | 4096 | L_G_anchor | +0.026541972 | 0.022679337 | 6/0 |
| O | off | 4096 | V_L_native | +0.071171418 | 0.007333159 | 6/0 |
| O | off | 4096 | V_L_anchor | +0.069731950 | 0.007167031 | 6/0 |
| O | off | 4096 | L_L_invariant | +0.112171587 | 0.037867863 | 6/0 |
| O | along | 0 | C_native | +0.036887701 | 0.056515326 | 5/1 |
| O | along | 0 | C_anchor | +0.036887701 | 0.056515326 | 5/1 |
| O | along | 0 | H | +0.000000000 | 0.000000000 | 0/0 |
| O | along | 0 | J_native | +0.000000000 | 0.000000000 | 0/0 |
| O | along | 0 | J_anchor | +0.000000000 | 0.000000000 | 0/0 |
| O | along | 0 | Q_native | +0.000000000 | 0.000000000 | 0/0 |
| O | along | 0 | Q_anchor | +0.000000000 | 0.000000000 | 0/0 |
| O | along | 0 | L_G_native | +0.000000000 | 0.000000000 | 0/0 |
| O | along | 0 | L_G_anchor | +0.000000000 | 0.000000000 | 0/0 |
| O | along | 0 | V_L_native | +0.008393476 | 0.020345955 | 5/1 |
| O | along | 0 | V_L_anchor | +0.008393476 | 0.020345955 | 5/1 |
| O | along | 0 | L_L_invariant | +0.000000000 | 0.000000000 | 0/0 |
| O | along | 256 | C_native | +0.129638634 | 0.029216136 | 6/0 |
| O | along | 256 | C_anchor | +0.129676706 | 0.029227543 | 6/0 |
| O | along | 256 | H | +0.000038072 | 0.000042594 | 6/0 |
| O | along | 256 | J_native | +0.018570023 | 0.010191305 | 6/0 |
| O | along | 256 | J_anchor | +0.018531951 | 0.010171513 | 6/0 |
| O | along | 256 | Q_native | -0.013875419 | 0.027067720 | 2/4 |
| O | along | 256 | Q_anchor | -0.013913491 | 0.027078644 | 2/4 |
| O | along | 256 | L_G_native | +0.031394483 | 0.012814815 | 6/0 |
| O | along | 256 | L_G_anchor | +0.031432555 | 0.012831230 | 6/0 |
| O | along | 256 | V_L_native | +0.044482563 | 0.010437919 | 6/0 |
| O | along | 256 | V_L_anchor | +0.044444491 | 0.010445226 | 6/0 |
| O | along | 256 | L_L_invariant | +0.049964506 | 0.015512994 | 6/0 |
| O | along | 1024 | C_native | +0.263856694 | 0.050789424 | 6/0 |
| O | along | 1024 | C_anchor | +0.264031511 | 0.050888735 | 6/0 |
| O | along | 1024 | H | +0.000174817 | 0.000161973 | 5/1 |
| O | along | 1024 | J_native | +0.046693191 | 0.013038163 | 6/0 |
| O | along | 1024 | J_anchor | +0.046518374 | 0.012937362 | 6/0 |
| O | along | 1024 | Q_native | +0.006672922 | 0.043707401 | 3/3 |
| O | along | 1024 | Q_anchor | +0.006498105 | 0.043719375 | 3/3 |
| O | along | 1024 | L_G_native | +0.007939615 | 0.048655977 | 3/3 |
| O | along | 1024 | L_G_anchor | +0.008114433 | 0.048630232 | 3/3 |
| O | along | 1024 | V_L_native | +0.069699205 | 0.011876153 | 6/0 |
| O | along | 1024 | V_L_anchor | +0.069524388 | 0.011871338 | 6/0 |
| O | along | 1024 | L_L_invariant | +0.054632807 | 0.038602231 | 6/0 |
| O | along | 4096 | C_native | +0.401780162 | 0.036124676 | 6/0 |
| O | along | 4096 | C_anchor | +0.403142589 | 0.036034942 | 6/0 |
| O | along | 4096 | H | +0.001362427 | 0.000242373 | 6/0 |
| O | along | 4096 | J_native | +0.084252287 | 0.040567161 | 6/0 |
| O | along | 4096 | J_anchor | +0.082889860 | 0.040368611 | 6/0 |
| O | along | 4096 | Q_native | +0.105204726 | 0.042447285 | 6/0 |
| O | along | 4096 | Q_anchor | +0.103842299 | 0.042351042 | 6/0 |
| O | along | 4096 | L_G_native | -0.122299440 | 0.056420407 | 0/6 |
| O | along | 4096 | L_G_anchor | -0.120937013 | 0.056206291 | 0/6 |
| O | along | 4096 | V_L_native | +0.075551049 | 0.017255880 | 6/0 |
| O | along | 4096 | V_L_anchor | +0.074188622 | 0.017074884 | 6/0 |
| O | along | 4096 | L_L_invariant | -0.038047153 | 0.042729114 | 1/5 |
| O | mse | 0 | C_native | +2.555277498 | 0.591315245 | 6/0 |
| O | mse | 0 | C_anchor | +2.555277498 | 0.591315245 | 6/0 |
| O | mse | 0 | H | +0.000000000 | 0.000000000 | 0/0 |
| O | mse | 0 | J_native | +0.000000000 | 0.000000000 | 0/0 |
| O | mse | 0 | J_anchor | +0.000000000 | 0.000000000 | 0/0 |
| O | mse | 0 | Q_native | +0.000000000 | 0.000000000 | 0/0 |
| O | mse | 0 | Q_anchor | +0.000000000 | 0.000000000 | 0/0 |
| O | mse | 0 | L_G_native | +0.000000000 | 0.000000000 | 0/0 |
| O | mse | 0 | L_G_anchor | +0.000000000 | 0.000000000 | 0/0 |
| O | mse | 0 | V_L_native | -0.086531632 | 0.224641564 | 1/5 |
| O | mse | 0 | V_L_anchor | -0.086531632 | 0.224641564 | 1/5 |
| O | mse | 0 | L_L_invariant | +0.000000000 | 0.000000000 | 0/0 |
| O | mse | 256 | C_native | +1.039638892 | 0.045870635 | 6/0 |
| O | mse | 256 | C_anchor | +1.039576112 | 0.045889455 | 6/0 |
| O | mse | 256 | H | -0.000062780 | 0.000059864 | 0/6 |
| O | mse | 256 | J_native | -0.043567059 | 0.017625198 | 0/6 |
| O | mse | 256 | J_anchor | -0.043504279 | 0.017623212 | 0/6 |
| O | mse | 256 | Q_native | +0.085956029 | 0.237671028 | 4/2 |
| O | mse | 256 | Q_anchor | +0.086018809 | 0.237723591 | 4/2 |
| O | mse | 256 | L_G_native | -0.019128979 | 0.035357283 | 3/3 |
| O | mse | 256 | L_G_anchor | -0.019191759 | 0.035379066 | 3/3 |
| O | mse | 256 | V_L_native | -0.063271641 | 0.023964994 | 0/6 |
| O | mse | 256 | V_L_anchor | -0.063208861 | 0.023966048 | 0/6 |
| O | mse | 256 | L_L_invariant | -0.062696037 | 0.041681918 | 0/6 |
| O | mse | 1024 | C_native | +0.888883686 | 0.035302908 | 6/0 |
| O | mse | 1024 | C_anchor | +0.888635606 | 0.035383765 | 6/0 |
| O | mse | 1024 | H | -0.000248080 | 0.000209231 | 0/6 |
| O | mse | 1024 | J_native | -0.083312569 | 0.025915062 | 0/6 |
| O | mse | 1024 | J_anchor | -0.083064489 | 0.025814700 | 0/6 |
| O | mse | 1024 | Q_native | +0.016630028 | 0.230943806 | 3/3 |
| O | mse | 1024 | Q_anchor | +0.016878109 | 0.231115013 | 3/3 |
| O | mse | 1024 | L_G_native | +0.051081571 | 0.042291344 | 6/0 |
| O | mse | 1024 | L_G_anchor | +0.050833491 | 0.042269388 | 6/0 |
| O | mse | 1024 | V_L_native | -0.102132602 | 0.011983659 | 0/6 |
| O | mse | 1024 | V_L_anchor | -0.101884522 | 0.011899065 | 0/6 |
| O | mse | 1024 | L_L_invariant | -0.032230998 | 0.027068584 | 0/6 |
| O | mse | 4096 | C_native | +0.643305430 | 0.012269462 | 6/0 |
| O | mse | 4096 | C_anchor | +0.640687427 | 0.013351425 | 6/0 |
| O | mse | 4096 | H | -0.002618004 | 0.001116607 | 0/6 |
| O | mse | 4096 | J_native | -0.173731465 | 0.055041056 | 0/6 |
| O | mse | 4096 | J_anchor | -0.171113461 | 0.054050311 | 0/6 |
| O | mse | 4096 | Q_native | +0.093491702 | 0.237424303 | 5/1 |
| O | mse | 4096 | Q_anchor | +0.096109706 | 0.237570515 | 5/1 |
| O | mse | 4096 | L_G_native | +0.057177628 | 0.023247825 | 6/0 |
| O | mse | 4096 | L_G_anchor | +0.054559625 | 0.022198780 | 6/0 |
| O | mse | 4096 | V_L_native | -0.109593766 | 0.037095537 | 0/6 |
| O | mse | 4096 | V_L_anchor | -0.106975763 | 0.036228072 | 0/6 |
| O | mse | 4096 | L_L_invariant | -0.116553836 | 0.040967335 | 0/6 |
| N | off | 0 | C_native | -0.015869273 | 0.024574826 | 1/5 |
| N | off | 0 | C_anchor | -0.015869273 | 0.024574826 | 1/5 |
| N | off | 0 | H | +0.000000000 | 0.000000000 | 0/0 |
| N | off | 0 | J_native | +0.000000000 | 0.000000000 | 0/0 |
| N | off | 0 | J_anchor | +0.000000000 | 0.000000000 | 0/0 |
| N | off | 0 | Q_native | +0.000000000 | 0.000000000 | 0/0 |
| N | off | 0 | Q_anchor | +0.000000000 | 0.000000000 | 0/0 |
| N | off | 0 | L_G_native | +0.000000000 | 0.000000000 | 0/0 |
| N | off | 0 | L_G_anchor | +0.000000000 | 0.000000000 | 0/0 |
| N | off | 0 | V_L_native | +0.007802819 | 0.012512925 | 4/2 |
| N | off | 0 | V_L_anchor | +0.007802819 | 0.012512925 | 4/2 |
| N | off | 0 | L_L_invariant | +0.000000000 | 0.000000000 | 0/0 |
| N | off | 256 | C_native | +0.000461225 | 0.007222527 | 4/2 |
| N | off | 256 | C_anchor | +0.000467019 | 0.007228563 | 4/2 |
| N | off | 256 | H | +0.000005794 | 0.000011393 | 5/1 |
| N | off | 256 | J_native | +0.007874879 | 0.002257348 | 6/0 |
| N | off | 256 | J_anchor | +0.007869085 | 0.002266349 | 6/0 |
| N | off | 256 | Q_native | -0.006962958 | 0.012280459 | 2/4 |
| N | off | 256 | Q_anchor | -0.006968752 | 0.012278904 | 2/4 |
| N | off | 256 | L_G_native | +0.002180204 | 0.002237939 | 5/1 |
| N | off | 256 | L_G_anchor | +0.002185998 | 0.002244483 | 5/1 |
| N | off | 256 | V_L_native | +0.010894944 | 0.003161019 | 6/0 |
| N | off | 256 | V_L_anchor | +0.010889150 | 0.003158276 | 6/0 |
| N | off | 256 | L_L_invariant | +0.010055083 | 0.002203012 | 6/0 |
| N | off | 1024 | C_native | +0.005834309 | 0.003366518 | 6/0 |
| N | off | 1024 | C_anchor | +0.005855206 | 0.003377729 | 6/0 |
| N | off | 1024 | H | +0.000020897 | 0.000031327 | 5/1 |
| N | off | 1024 | J_native | +0.022368712 | 0.006294253 | 6/0 |
| N | off | 1024 | J_anchor | +0.022347815 | 0.006277842 | 6/0 |
| N | off | 1024 | Q_native | -0.005712419 | 0.010726373 | 2/4 |
| N | off | 1024 | Q_anchor | -0.005733316 | 0.010724047 | 2/4 |
| N | off | 1024 | L_G_native | +0.001198600 | 0.002631068 | 4/2 |
| N | off | 1024 | L_G_anchor | +0.001219497 | 0.002631991 | 4/2 |
| N | off | 1024 | V_L_native | +0.025657712 | 0.007898634 | 6/0 |
| N | off | 1024 | V_L_anchor | +0.025636815 | 0.007884049 | 6/0 |
| N | off | 1024 | L_L_invariant | +0.023567312 | 0.008118113 | 6/0 |
| N | off | 4096 | C_native | +0.188951463 | 0.095203170 | 6/0 |
| N | off | 4096 | C_anchor | +0.190513925 | 0.096105168 | 6/0 |
| N | off | 4096 | H | +0.001562462 | 0.001047237 | 6/0 |
| N | off | 4096 | J_native | +0.076566816 | 0.011677949 | 6/0 |
| N | off | 4096 | J_anchor | +0.075004353 | 0.010677500 | 6/0 |
| N | off | 4096 | Q_native | -0.077558889 | 0.029392531 | 0/6 |
| N | off | 4096 | Q_anchor | -0.079121351 | 0.030056179 | 0/6 |
| N | off | 4096 | L_G_native | +0.057830332 | 0.023040174 | 6/0 |
| N | off | 4096 | L_G_anchor | +0.059392795 | 0.022844073 | 6/0 |
| N | off | 4096 | V_L_native | +0.064641079 | 0.013839830 | 6/0 |
| N | off | 4096 | V_L_anchor | +0.063078616 | 0.014180380 | 6/0 |
| N | off | 4096 | L_L_invariant | +0.134397148 | 0.022211456 | 6/0 |
| N | along | 0 | C_native | +0.036887701 | 0.056515326 | 5/1 |
| N | along | 0 | C_anchor | +0.036887701 | 0.056515326 | 5/1 |
| N | along | 0 | H | +0.000000000 | 0.000000000 | 0/0 |
| N | along | 0 | J_native | +0.000000000 | 0.000000000 | 0/0 |
| N | along | 0 | J_anchor | +0.000000000 | 0.000000000 | 0/0 |
| N | along | 0 | Q_native | +0.000000000 | 0.000000000 | 0/0 |
| N | along | 0 | Q_anchor | +0.000000000 | 0.000000000 | 0/0 |
| N | along | 0 | L_G_native | +0.000000000 | 0.000000000 | 0/0 |
| N | along | 0 | L_G_anchor | +0.000000000 | 0.000000000 | 0/0 |
| N | along | 0 | V_L_native | +0.008393476 | 0.020345955 | 5/1 |
| N | along | 0 | V_L_anchor | +0.008393476 | 0.020345955 | 5/1 |
| N | along | 0 | L_L_invariant | +0.000000000 | 0.000000000 | 0/0 |
| N | along | 256 | C_native | +0.049478052 | 0.022050361 | 6/0 |
| N | along | 256 | C_anchor | +0.049492573 | 0.022061582 | 6/0 |
| N | along | 256 | H | +0.000014521 | 0.000031039 | 5/1 |
| N | along | 256 | J_native | +0.009989318 | 0.006145617 | 6/0 |
| N | along | 256 | J_anchor | +0.009974797 | 0.006124724 | 6/0 |
| N | along | 256 | Q_native | -0.012380728 | 0.023001096 | 2/4 |
| N | along | 256 | Q_anchor | -0.012395249 | 0.023000018 | 2/4 |
| N | along | 256 | L_G_native | +0.014543584 | 0.010175577 | 6/0 |
| N | along | 256 | L_G_anchor | +0.014558105 | 0.010174002 | 6/0 |
| N | along | 256 | V_L_native | +0.020545651 | 0.008191442 | 6/0 |
| N | along | 256 | V_L_anchor | +0.020531130 | 0.008182672 | 6/0 |
| N | along | 256 | L_L_invariant | +0.024532902 | 0.011357625 | 6/0 |
| N | along | 1024 | C_native | +0.068321474 | 0.022882317 | 6/0 |
| N | along | 1024 | C_anchor | +0.068357995 | 0.022903795 | 6/0 |
| N | along | 1024 | H | +0.000036522 | 0.000062274 | 4/2 |
| N | along | 1024 | J_native | +0.023162255 | 0.007423443 | 6/0 |
| N | along | 1024 | J_anchor | +0.023125733 | 0.007366783 | 6/0 |
| N | along | 1024 | Q_native | -0.021260915 | 0.025631285 | 1/5 |
| N | along | 1024 | Q_anchor | -0.021297437 | 0.025643219 | 1/5 |
| N | along | 1024 | L_G_native | +0.022542063 | 0.015064570 | 5/1 |
| N | along | 1024 | L_G_anchor | +0.022578585 | 0.015069174 | 5/1 |
| N | along | 1024 | V_L_native | +0.032836879 | 0.007903681 | 6/0 |
| N | along | 1024 | V_L_anchor | +0.032800357 | 0.007857111 | 6/0 |
| N | along | 1024 | L_L_invariant | +0.045704318 | 0.018764903 | 6/0 |
| N | along | 4096 | C_native | +0.084543524 | 0.022779414 | 6/0 |
| N | along | 4096 | C_anchor | +0.085137704 | 0.022655181 | 6/0 |
| N | along | 4096 | H | +0.000594179 | 0.000373667 | 6/0 |
| N | along | 4096 | J_native | +0.038943705 | 0.029960873 | 6/0 |
| N | along | 4096 | J_anchor | +0.038349526 | 0.029741334 | 6/0 |
| N | along | 4096 | Q_native | +0.060155324 | 0.049464529 | 6/0 |
| N | along | 4096 | Q_anchor | +0.059561145 | 0.049460052 | 6/0 |
| N | along | 4096 | L_G_native | -0.071513655 | 0.043323828 | 0/6 |
| N | along | 4096 | L_G_anchor | -0.070919475 | 0.043121264 | 0/6 |
| N | along | 4096 | V_L_native | +0.035978851 | 0.015045595 | 6/0 |
| N | along | 4096 | V_L_anchor | +0.035384671 | 0.014931663 | 6/0 |
| N | along | 4096 | L_L_invariant | -0.032569950 | 0.030114090 | 2/4 |
| N | mse | 0 | C_native | +2.592770320 | 0.594594789 | 6/0 |
| N | mse | 0 | C_anchor | +2.592770320 | 0.594594789 | 6/0 |
| N | mse | 0 | H | +0.000000000 | 0.000000000 | 0/0 |
| N | mse | 0 | J_native | +0.000000000 | 0.000000000 | 0/0 |
| N | mse | 0 | J_anchor | +0.000000000 | 0.000000000 | 0/0 |
| N | mse | 0 | Q_native | +0.000000000 | 0.000000000 | 0/0 |
| N | mse | 0 | Q_anchor | +0.000000000 | 0.000000000 | 0/0 |
| N | mse | 0 | L_G_native | +0.000000000 | 0.000000000 | 0/0 |
| N | mse | 0 | L_G_anchor | +0.000000000 | 0.000000000 | 0/0 |
| N | mse | 0 | V_L_native | -0.082603504 | 0.226269233 | 2/4 |
| N | mse | 0 | V_L_anchor | -0.082603504 | 0.226269233 | 2/4 |
| N | mse | 0 | L_L_invariant | +0.000000000 | 0.000000000 | 0/0 |
| N | mse | 256 | C_native | +1.112478767 | 0.039354851 | 6/0 |
| N | mse | 256 | C_anchor | +1.112461375 | 0.039359915 | 6/0 |
| N | mse | 256 | H | -0.000017393 | 0.000027610 | 1/5 |
| N | mse | 256 | J_native | -0.024679686 | 0.016269460 | 0/6 |
| N | mse | 256 | J_anchor | -0.024662294 | 0.016270025 | 0/6 |
| N | mse | 256 | Q_native | +0.104043002 | 0.222141980 | 4/2 |
| N | mse | 256 | Q_anchor | +0.104060394 | 0.222163062 | 4/2 |
| N | mse | 256 | L_G_native | -0.007995158 | 0.019151333 | 2/4 |
| N | mse | 256 | L_G_anchor | -0.008012551 | 0.019154370 | 2/4 |
| N | mse | 256 | V_L_native | -0.011235346 | 0.020019105 | 1/5 |
| N | mse | 256 | V_L_anchor | -0.011217954 | 0.020007214 | 1/5 |
| N | mse | 256 | L_L_invariant | -0.032674845 | 0.025840457 | 1/5 |
| N | mse | 1024 | C_native | +1.018933684 | 0.027420147 | 6/0 |
| N | mse | 1024 | C_anchor | +1.018882701 | 0.027430887 | 6/0 |
| N | mse | 1024 | H | -0.000050983 | 0.000074939 | 1/5 |
| N | mse | 1024 | J_native | -0.046479058 | 0.012290306 | 0/6 |
| N | mse | 1024 | J_anchor | -0.046428076 | 0.012248196 | 0/6 |
| N | mse | 1024 | Q_native | +0.066224667 | 0.224167069 | 4/2 |
| N | mse | 1024 | Q_anchor | +0.066275650 | 0.224227465 | 4/2 |
| N | mse | 1024 | L_G_native | +0.009386378 | 0.008140433 | 5/1 |
| N | mse | 1024 | L_G_anchor | +0.009335396 | 0.008084487 | 5/1 |
| N | mse | 1024 | V_L_native | -0.053471516 | 0.013826113 | 0/6 |
| N | mse | 1024 | V_L_anchor | -0.053420534 | 0.013791578 | 0/6 |
| N | mse | 1024 | L_L_invariant | -0.037092680 | 0.010818413 | 0/6 |
| N | mse | 4096 | C_native | +0.880692735 | 0.053362600 | 6/0 |
| N | mse | 4096 | C_anchor | +0.877716374 | 0.055327132 | 6/0 |
| N | mse | 4096 | H | -0.002976361 | 0.002094420 | 0/6 |
| N | mse | 4096 | J_native | -0.166491894 | 0.043571552 | 0/6 |
| N | mse | 4096 | J_anchor | -0.163515533 | 0.042103472 | 0/6 |
| N | mse | 4096 | Q_native | +0.084668267 | 0.236498832 | 4/2 |
| N | mse | 4096 | Q_anchor | +0.087644628 | 0.236222140 | 4/2 |
| N | mse | 4096 | L_G_native | +0.020764815 | 0.044785864 | 4/2 |
| N | mse | 4096 | L_G_anchor | +0.017788455 | 0.042915676 | 3/3 |
| N | mse | 4096 | V_L_native | -0.143662315 | 0.022482911 | 0/6 |
| N | mse | 4096 | V_L_anchor | -0.140685954 | 0.021265590 | 0/6 |
| N | mse | 4096 | L_L_invariant | -0.145727079 | 0.021480682 | 0/6 |
