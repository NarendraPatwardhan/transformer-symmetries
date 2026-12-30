# The causal mask learned a broad ordering, not the two requested positions

**Question.** Without positional embeddings, can an eight-token Transformer learn a task that distinguishes two *interior* positions? Two matched models trained on the same stream. A terminal query could read all eight inputs under both architectures; only the data tokens' attention masks differed. A positive payload at site 3 should **reduce** the target, while the same payload at site 6 should **increase** it. Swapping the two sites preserves both endpoints and the entire bag of tokens.

**Observed at 256 updates.** These are exact averages over all 256 payload sequences at one public development seed. They are not independent replications, and the task population overlaps the training support.

| Training and evaluation support | MSE | Invariant component recovered | Interior-order component recovered | Largest absolute output change on an interior swap |
|---|---:|---:|---:|---:|
| Bidirectional, no positional encoding | 0.50725 | 94.77% | effectively zero | 0.00000036 |
| Causal prefix, no positional encoding | 0.46176 | 75.44% | 11.34% | 0.59939 |

The bidirectional control passed every locked check. Exact MSE for any optimal predictor that knows the endpoints and interior multiset but not the interior order is **at least 0.500**. The causal model beat that bound, so its predictions used interior ordering in a way that improved risk. But its MSE missed the 0.400 gate and its signed order amplitude missed the 40% gate. A large response to *one* swap is not reliable recovery across swaps. The preregistered competence gate therefore **failed**. There is no basis to interpret a later donor-state intervention as disruption of an already mastered order behavior.

**What did it learn instead?** Because the eight independent sign-valued inputs are orthogonal, each coefficient below is the exact weight of that input in the best additive description of the model's predictions. These are behavioral coefficients, not learned attention weights or gradients. Higher-order interactions are allowed and were not thrown out of the measured MSE.

| Site | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Required coefficient | .250 | .250 | **−.250** | .250 | .250 | **.750** | .250 | .250 |
| Bidirectional | .237 | .237 | .237 | .237 | .237 | .237 | .237 | .237 |
| Causal | .172 | .084 | **.119** | .163 | .201 | **.233** | .258 | .279 |

The causal model put more weight on site 6 than on site 3, but it **kept both coefficients positive**. From site 2 onward it increased weights steadily, even beyond site 6; site 1 was an exception. The nonlinear residual contributed only 0.00910 of its 0.46176 MSE, compared with 0.44873 from wrong additive coefficients and 0.00393 from the intercept. This is a useful addition to the research model: *being sensitive to order* and *using the right spatial contrast* need separate outcome nodes. One checkpoint cannot identify whether predecessor cardinality, an anchor, a particular attention head, or the optimizer produced this pattern.

**Next discriminating intervention, proposed not run.** Freeze this causal checkpoint and change only its final linear readout. Can an alternative readout of the very same normalized terminal features recover the missing negative weight at site 3 and positive weight at site 6? Fit the readout for the *unchanged* scalar target with complete swap/complement orbits held out together under a predeclared split; score signed order and invariant components on those held-out orbits and compare to the unmodified readout on the very same inputs. A large recovery would locate usable positional information upstream of the current output head. A flat result would rule out this simple readout repair under that split, not nonlinear relational information. This is more informative than immediately doubling training or claiming that a probe identified a circuit. No follow-up slot was acquired.

**Evidence and timing.** The [prospective plan](PLAN.md) locked the two assignments and gates; the [graph crosswalk](GRAPH_CROSSWALK.md) locates this query in the Model 11 family. An independent process rescored the complete public calibration panels, reproduced the committed results byte for byte, and verified their durable receipt. Both assignments, durable archiving and independent verification took **104.47 seconds end to end** by the owner controller. No new discovery or sealed-holdout units were opened.
