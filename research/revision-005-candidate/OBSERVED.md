# Model 5: observed teacher-transfer response

## Decision frozen before outcomes

The acquisition in [PROPOSAL.md](PROPOSAL.md) changed the target chart
from the normalized teacher `(.6,.8)` to `(1/5,sqrt(24)/5)` in the
same orthonormal forward and secondary directional population basis.
The causal intervention is on the teacher chart, not on model inputs,
attention selectivity, or a latent formation mechanism. The two
teachers have identical exact cyclic stabilizer and population power.
Four fresh independent training seed blocks were paired across the
two charts; the same plus cue, architecture, initial parameter draws,
input law, training content schedule, optimizer, update horizon and
paired evaluation panel were held fixed. This is a new domain of
target-response support at the same architecture, not a held-out
architecture or a new generalization task family.

The fitted forecasts used only the pre-existing rounded developmental
means from Model 3; Model 4b informed the alternative formation-gated
hypothesis but did not establish its law or supply independent training
replicates. Both laws were registered before the eight runs. The
open-world alternative had no fitted predictive probability. No
coefficient, tolerance, or scope was recalibrated after the capture.

The actual graph-only identification checks on the declared assigned
target-effect projection returned the unchecked finite-symbolic
estimands for `P(OffCoeff|do(TeacherChart))`,
`P(AlongCoeff|do(TeacherChart))`, and `P(Y|do(TeacherChart))`.
They are conditional on the explicit structural and intervention
scope, not Lean certificates, continuous numerical estimates, or
evidence of the missing novel-chart support before this acquisition.
Actual randomized paired assignment now supplies the two-chart
controlled total-effect contrast in this finite CPU training protocol.
It does not identify a natural mediator or an effect of arbitrary
target coefficients.

## 1. Capture integrity and resource consumption

All eight assignments completed and were admitted as actual native
worker/evaluator captures; every scheduled checkpoint was present,
with no replacement, retry, extra intervention or confirmatory
held-out run. Each fresh paired block used one independent protected
512-example Development panel. The owner verified disjointness from
the 128 audited public calibration orbit keys, the four previously
captured 512-example Model 4b Development panels (2176 excluded keys
in total), and all other new block panels. Earlier Train, Discovery
and SealedVerification partitions were structurally disjoint; no prior
hidden Discovery panel was regenerated. The public report does not
contain private seeds, panel contents, checkpoint bytes, archive
paths, or exact owner receipt identities. Executable identities,
prospective plans, forecasts, complete parent decisions and raw
continuous readouts are preserved in the separate owner ledger.

Every actual workload receipt recorded 128 updates, 4096 unique base
training orbits and processed examples, 32,768 tokens, 573,571,072
leading forward MACs and 1,147,142,144 leading backward MACs. Across
the eight assignments: 1024 updates, 32,768 arm-exposures to base
orbits (paired blocks share the content stream), 262,144 tokens,
4,588,568,576 forward and 9,177,137,152 backward leading MACs.
Independent evaluator process captures cover 8 × 4 × 512 = 16,384
sequence forwards, or 131,072 token rows, with host receipt verification
as additional replay work. Actual worker elapsed sum was 12.704316711 s
(range 1.479150205–1.758499472 s), evaluator elapsed sum 1.641159710 s
(range .191131631–.235928729 s), separate from parent journal admission,
authority, host verification and backup overhead. These are bounded
CPU receipts, not an architecture throughput benchmark.

All 32 checkpoint Gram gates passed; eigenvalues across the four
panels span .9586709209–1.0317932553, inside [.5,1.5]. The paired
zero-step raw component inners, empirical Gram matrices, resolved
coefficients, forward-selectivity readouts and prediction powers were
identical across charts. Public independent worker/evaluator and
oracle tests also established exact same-initialization prediction
semantics and independent chart-specific label calculations. Different
initial MSE is expected for different labels. There was no missing
or unresolved score row; the parent reported four scheduled and four
observed blocks for each of the 32 registered contrast/mean coordinates.

## 2. Actual component learning and loss

Coordinates below are `c = G^-1 m`, not raw inner products. Along
is the forward template, off is the orthogonal secondary template,
and all units are normalized-target coordinates. Each row is a mean
over the four independent paired training blocks; checkpoints and
evaluation tokens do not increase that replication count.

| Fresh examples | Old along | Novel along | Δ along | Old off | Novel off | Δ off | Old MSE | Novel MSE |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | .015677 | .015677 | .000000 | -.000813 | -.000813 | .000000 | 2.925789 | 2.944564 |
| 256 | .102595 | .042532 | -.060063 | .003061 | .002517 | -.000544 | 1.003508 | 1.089306 |
| 1024 | .234854 | .034738 | -.200116 | .015034 | .003859 | -.011175 | .841145 | 1.004281 |
| 4096 | .477267 | .140445 | -.336822 | .158981 | .104134 | -.054847 | .567266 | .884525 |

Endpoint independent-block paired contrasts and actual MSE:

| Block | Old along | Novel along | Δ along | Old off | Novel off | Δ off | Old MSE | Novel MSE |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | .505703 | .235707 | -.269996 | .193926 | .163791 | -.030135 | .517487 | .813490 |
| 1 | .489492 | .165058 | -.324434 | .139139 | .076238 | -.062901 | .575593 | .893347 |
| 2 | .509562 | .110308 | -.399254 | .204190 | .156926 | -.047264 | .524807 | .817061 |
| 3 | .404312 | .050708 | -.353604 | .098669 | .019582 | -.079086 | .651177 | 1.014200 |

The parent registry independently reconstructed primary mean
`Delta_off_4096 = -0.05484671899777232`, sample variance
.00044020123458449775, descriptive sample standard deviation
.020980973156278948 and standard error .010490486578139474.
The mean `Delta_along_4096 = -.3368219838065941` has descriptive
paired SD .0541558566. These are independent-block summaries, not
calibrated 95% probabilities or a completed powered confirmation.

Both charts have unit population target power, with finite-panel
mean powers .994753 and 1.000276, respectively. Their realized endpoint
mean MSEs .567266 and .884525 differ by +.317259 under their own chart
labels. The corresponding template error means are .431010 and
.782465, and residual powers .136256 and .102059. The exact finite
Gram projection decomposition remains the appropriate interpretation;
the projection of one template is not an expressivity floor for
the unrestricted model. The observed novel MSE is reported, not
scored against an unregistered extrapolated MSE forecast.

## 3. Prospective forecasts, gates and discrepancy

Both fixed response models agree at the developmental old mean,
but make genuinely different forecasts in the new target context.
The following table compares all archived mean-coordinate trajectory
predictions with the newly measured means. The predictions are
unchanged rounded display values of the precommitted equations.

| Fresh examples | Old along fit | Actual old along | Novel along forecast (both) | Actual novel along | Old off fit | Actual old off | Novel off linear | Novel off gated | Actual novel off |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | -.04308 | .015677 | -.04308 | .015677 | .01163 | -.000813 | .01163 | .01163 | -.000813 |
| 256 | .06825 | .102595 | -.00100 | .042532 | .00288 | .003061 | .00088 | .00757 | .002517 |
| 1024 | .19284 | .234854 | .04610 | .034738 | .00677 | .015034 | .00566 | .00937 | .003859 |
| 4096 | .50275 | .477267 | .16324 | .140445 | .16344 | .158981 | .19806 | .08210 | .104134 |

| Fresh examples | Δ off linear | Δ off gated | Actual Δ off |
|---:|---:|---:|---:|
| 0 | 0 | 0 | 0 |
| 256 | -.00200 | +.00469 | -.000544 |
| 1024 | -.00111 | +.00260 | -.011175 |
| 4096 | +.03462 | -.08134 | -.054847 |

Early trajectory comparisons remain exploratory; the original
proposal explicitly did not create additional primary tests at
256/1024 examples. The developmental initial mean differs from the
new matched initial mean, but the paired initial identity gate is
satisfied. Do not silently refit either response law to the fresh
initial state or old controls. The predeclared common endpoint
context guards all pass:

| Guard | Frozen interval | Actual | Result |
|---|---:|---:|---|
| Old along | [.45275,.55275] | .477267 | Pass |
| Old off | [.11344,.21344] | .158981 | Pass |
| Novel along | [.11324,.21324] | .140445 | Pass |
| Paired Δ along | [-.39951,-.27951] | -.336822 | Pass |
| Independent-gain novel off | [.14806,.24806] | .104134 | Fail |
| Formation-gated novel off | [.03210,.13210] | .104134 | Pass |
| Independent-gain Δ off | [.00962,.05962] | -.054846719 | Fail |
| Formation-gated Δ off | [-.10634,-.05634] | -.054846719 | Fail (near boundary) |

The independent-gain response predicts positive `Delta_off=+.03462183`.
Actual off learning decreases in **all four** independent paired
blocks despite the increased target off coefficient. The observed
mean is about -.08947 away from that forecast, opposite in direction,
outside the registered aggregate region, and outside its absolute
novel-off guard. The independent gain law is discrepant in this
scoped experiment.

The formation-gated response predicts negative
`Delta_off=-.081339996`. The actual mean is negative and practically
large (magnitude >.02), all four block signs agree, and the absolute
novel-off guard and shared context pass. Nevertheless the actual
mean is **.00149328100222768 above the upper limit -.05634** of the
predeclared aggregate region, or about .026493 from its point
forecast rather than the permitted .025. Thus the formation-gated
law was much closer and got direction right, but **did not meet
the registered numerical criterion**. We do not widen the tolerance,
round this into a pass, or announce a validated fitted response law.
The result is a directional discrimination and a quantitative
discrepancy to both specific point laws, not a successful calibrated
Bayesian model selection.

The parent forecast checker recorded 8 scored block-sign comparisons:
all 4 formation-gated signs were consistent; all 4 independent-gain
signs were discrepant. The other 376 model × block × contrast
coordinates had explicitly unsupported individual-block predictions.
These do not contradict the separate prospective aggregate region
failure: a consistent sign is weaker than a matching frozen mean
prediction. All 32 measured contrast coordinates were complete.
No likelihood, posterior odds, marginal edge probability,
imputed uncertainty, or density score was assigned.

## 4. Scientific meaning and what remains open

The intervention establishes that changing the desired teacher
component balance changed learned off-coordinate response under the
fixed plus cue, width, receptive structure, input law, optimizer and
budget. In this context the secondary target coefficient grows
(.8 to .9797959) but learned off response falls (.158981 to .104134):
a monotone independent-gain extrapolation from the development
target fails. The controlled paired effect is informative because
there is no change in available input, architecture family, exact
teacher stabilizer, cue direction or nominal compute. It is not
explained by an algebraic symmetry floor. Along gain predictions
were substantially more accurate, while the novel secondary
response is weaker than the linear law predicts but stronger
than the particular proportional formation gate predicts.

The common endpoint guards support treating this as a meaningful
fitted-law discrepancy rather than merely obvious control drift.
The behavior is compatible with component interaction, a
nonlinear/threshold formation law, differing gradient composition,
or other training-time pathways. It does not show that an observed
along coefficient is itself a causal mediator. The final forward
selectivity mean is .246489 old versus .224776 novel, with paired
difference -.021713; these are downstream measured markers, not
an intervention or identified mechanism. Earlier state interventions
established some direction-sensitive routing and some residual
learning after layer1 score restoration, but do not determine the
training-time source of this teacher effect.

The scientific object therefore remains an open causal model
portfolio. A future graph can separate architectural receptive
supports, causal information access, learning dynamics and
representation pathways, while retaining the actual teacher-chart
nodes and the atomic input/optimization ontology. Future tests
should be selected from a falsifiable discrepancy and a declared
identified query or obstruction, not automatically from a
preplanned factorial grid. No next acquisition is authorized or
selected by this report. Forecasts and measured evidence remain
separate and immutable; this result does not retroactively assign
a posterior to the older epochs.

