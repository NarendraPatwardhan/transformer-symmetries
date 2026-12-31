# Q1: Symmetry alignment at equal active positional capacity

**Actual evidence, six fresh independent matched blocks, 54 completed logical fits.** This is a new context of the single Transformer symmetry inquiry and its shared SCM, not a separate theory or a competing causal model. The prospective design and acceptance criteria are in [PROTOCOL.md](PROTOCOL.md).

## Result in one paragraph

A hard cyclic symmetry does not provide the substantial improvement in learning the recoverable target that we preregistered. At zero symmetry-breaking target power, the soft-minus-hard normalized invariant learning-curve error was only +0.002776 (five of six matched blocks positive, threshold >0.02); hard symmetry offers a small advantage in this finite regime. By contrast, the *orientation* of the symmetry-breaking positional direction is decisive when the target itself breaks symmetry. Two rank-one positional profiles with exactly the same active dimension, norm, cyclic spectrum and autocorrelation differ only by a cyclic shift. When one is oriented towards the unchanged teacher ramp, it learns far more of the broken target than its shifted counterpart. The high-power normalized aligned-error area-under-learning-curve contrast favoring the aligned profile was +0.147388 (all six positive; preregistered material criterion met), with a substantial analogous effect at lower power. The recovery is principally visible late in the registered training trajectory.

## What was actually assigned

Each of the six independent blocks contained the same nine assignments: positional profile H, A or G crossed with teacher broken power p in {0, 0.25, 0.75}. The models share width32, four heads, two pre-LN dense Ring-attention blocks, FFN64, lag+1 directional initialization cue and ordinary AdamW. The only architecture action is the fixed rank-one direction in positional expansion P_i = s_i v, where v is one active trainable 32-vector and s_i is q_i/√8 with q_H=(++++++++), q_A=(----++++), q_G=(++----++). A and G are exactly cyclic-shift conjugates; the target orientation is held fixed. This is a family-level isomorphism under joint rotation, not a claim that the fitted functions coincide under an unchanged target.

All physical receipts show 16,896 active learned coordinates, identical named initialization and exact ordered training base stream within each block, identical actual forward/backward work across profiles, and a common separate fresh assessment panel. Each fit used 4,096 unique training orbits, with checkpoints at optimizer updates 0, 8, 32, 128 (exposures 0, 256, 1,024, 4,096). All nine actual clock-zero prediction byte sequences agreed within each block, not just initialization hashes or a correctness fixture. All four checkpoint assessments use all eight actual cyclic views of 128 fresh base orbits; hard equivariance was directly checked rather than memoizing its predicted identical views. There were 54 actual worker/evaluator captures and 216 frozen clock readouts; the independent unit remains six blocks. All 54 final invariant target coefficients satisfy the registered competence gate (≥0.40).

An independent scorer reconstructs the target and rotation alignment from captured physical outputs, verifies each finite Gram matrix, the domain-separated native checkpoint identity, work and panel gates, and checks the exact risk decomposition. For p=0, P=B=aligned error=0 exactly and alpha=B/P is not defined; public tables explicitly mark those ratios inapplicable. No missing or selectively discarded fitted trajectory appears in the analysis.

## Separate approximation, alignment and nuisance

For the fixed empirical full-C8 panel, write y=y_c+w, f=f̄+q, where projection f̄ is the aligned orbit mean and q is the broken component, with y_c invariant and w broken. Define C=||f̄−y_c||², P=||w||², A=||q||², B=⟨q,w⟩. The exact identities are

    R_raw = C + P + A − 2B = C + P(1−alpha)² + U,
    R_hard = C + P, alpha = B/P, U = A − B²/P  (P>0).

For p=0, U=A and only C+U contributes to raw risk. The invariant error C also decomposes into error parallel to y_c and orthogonal invariant residual. C/P_c (P_c=||y_c||²) and P(1−alpha)²/P are normalized by the actual finite target powers, not theoretical population values. AULCs are the precommitted 1:2:1 weighted averages of clocks 8,32,128 on log exposure. In particular, changing unavoidable approximation floor does not by itself establish faster recovery of y_c.

## Prespecified primary and orientation results

All numeric entries are means over the six paired blocks; SD is the sample SD of the six *contrasts*. The t intervals are descriptive 95% paired intervals (df=5, independent approximately normal block contrasts), not a simultaneous confidence band.

| Actual contrast | Mean | Paired SD | Positive / negative | 95% t interval | Criterion |
|---|---:|---:|---:|---:|---|
| p=0 average(A,G)−H normalized invariant AULC | +0.002776 | 0.002743 | 5 / 1 | [−0.000103, +0.005654] | **Not material**, mean >0.02 required |
| p=0 average(A,G)−H raw-risk AULC | +0.003890 | 0.002890 | 6 / 0 | [+0.000857, +0.006923] | Small hard benefit, secondary |
| p=0 A−G normalized invariant AULC | −0.000769 | 0.001071 | 1 / 5 | [−0.001893, +0.000355] | Within practical ±0.02 negative-control band |
| p=0.25 G−A normalized aligned-error AULC | +0.100380 | 0.051561 | 6 / 0 | [+0.046271, +0.154490] | Descriptive secondary, consistent orientation effect |
| p=0.75 G−A normalized aligned-error AULC | +0.147388 | 0.036938 | 6 / 0 | [+0.108624, +0.186152] | **Material**, mean >0.02 and ≥5/6 positive met |
| p=0.75 average(A,G)−H raw-risk AULC | −0.049725 | 0.011681 | 0 / 6 | [−0.061983, −0.037467] | Soft recovery improves total risk in this context |

The individual high-power orientation effects are +0.122608, +0.183796, +0.177683, +0.151970, +0.086304, +0.161965. All six exceed the material 0.02 threshold, while none of the six primary p=0 effects do. The near-zero p=0 A/G contrast is consistent with the shifted families and pure cyclic law; it is not itself a calibrated equivalence proof.

### Hard symmetry is not a robust large learning-speed advantage

At p=0 mean normalized invariant AULC H/A/G = 0.457818/0.460209/0.460978. The final raw C of H/A/G is 0.125328/0.141278/0.141155. The soft-minus-hard final C difference +0.015889 (SD 0.005086, all six positive) is mostly a larger invariant residual (+0.010028, all six positive), with some invariant template error (+0.005861, five of six positive). The final nuisance increase is only +0.000913, all six positive. Thus the strong interpretation "only nuisance changes" is too simple: some finite late invariant recovery also changes. Nevertheless the actual time-integrated **normalized** recoverable-mode advantage is small and misses the prespecified primary criterion. Neither a large general hard-symmetry effect nor exact no effect follows.

The soft−hard invariant AULC contrast at p=.25 is −0.003548, and at p=.75 +0.002695 (mixed signs). At p=.25 the difference of this contrast relative to p=0 is −0.006324, all six negative; at p=.75 it is −0.000080, three positive/three negative. These are not a monotone symmetry-dependent benefit for the invariant component.

### Orientation changes the learned useful broken component

Mean final outcomes at p=.75:

| Readout | H | A (ramp-aligned) | G (shifted) |
|---|---:|---:|---:|
| Finite broken target floor P | 0.762401 | 0.762401 | 0.762401 |
| Normalized aligned-error AULC | 1.000000 | 0.833182 | 0.980570 |
| Final alpha | ≈0 | 0.419544 | 0.035999 |
| Final aligned squared error | 0.762401 | 0.264551 | 0.708919 |
| Final orthogonal breaking nuisance U | ≈0 | 0.143854 | 0.015645 |
| Final invariant C | 0.094256 | 0.105874 | 0.097167 |
| Final total raw risk | 0.856657 | 0.514280 | 0.821731 |

Across p=.75, the mean soft-minus-hard final aligned error change was −0.275666 (all six negative), offset in part by +0.079750 nuisance (all six positive). The soft family can gain access to the noninvariant target but need not exploit it; the orientation of that access matters even at identical positional parameter count, magnitude and spectrum. At p=.25 A/G final alpha = .277506/.031186; final raw risk A/G/H = .320024/.379506/.384359. Both target mixtures show that more noninvariant freedom does not imply useful noninvariance.

| Clock (training exposure) | p=.75 A normalized aligned error | p=.75 G normalized aligned error |
|---|---:|---:|
| 0 (0) | 1.000000 | 1.000000 |
| 8 (256) | 0.998977 | 0.999037 |
| 32 (1,024) | 0.994202 | 0.996798 |
| 128 (4,096) | 0.345349 | 0.929647 |

The trajectory distinguishes free capacity from learned target alignment. The orientation advantage does not appear strongly in the first two registered positive exposures: it becomes large between updates 32 and 128. It is not justified to attribute this finite late behavior solely to the initial positional tangent map.

## Scoped uncertainty

For descriptive predictive uncertainty only, specify an exchangeable independent-block sign model theta = P(a contrast in another comparable block has the nominated sign), theta ~ Beta(1,1). The six observed block signs give Beta(k+1,7−k), without inventing structural-edge probabilities, treating repeated clocks as independent, or multiplying signs across correlated contrasts.

| Scoped event | k/6 | Posterior mean | 95% equal-tailed interval |
|---|---:|---:|---:|
| Pure-target primary contrast positive | 5/6 | 0.750 | [0.421, 0.963] |
| Pure-target primary contrast exceeds 0.02 | 0/6 | 0.125 | [0.004, 0.410] |
| High-power orientation contrast exceeds 0.02 | 6/6 | 0.875 | [0.590, 0.996] |
| Lower-power orientation contrast positive | 6/6 | 0.875 | [0.590, 0.996] |

This is a stipulated simple sign model on comparable fresh seed blocks in this exact context, not a posterior on whether any causal edge exists, not a universal population theorem, and not a guarantee of effects under larger or differently shaped networks. No calibrated prior was assigned to the prospective competing mechanism forecasts.

## Structural witnesses and what remains causal

The shared context graph is attached as [q1-context.admg](q1-context.admg) with 116 vertices/246 arrows (universal metrics) and [q1-partial-context.admg](q1-partial-context.admg) with 121 vertices/257 arrows (positive-power ratio defined). The graph compiler derives actual assigned-query scopes and prunes irrelevant paths without changing the historical global SCM; the native typed study contained 45 registered contrasts across six blocks. Its graph-only compiler receipt does not constitute a Lean proof of an empirical effect. The independent [RankOneSymmetry.lean](RankOneSymmetry.lean) checks exact finite arithmetic, cyclic stabilizers, norm/injectivity witnesses, orientation/autocorrelation, resource arithmetic and group-floor identities. Native forward/backward and numerical equivariance have separate exact checks. See [GRAPH_MAPPING.md](GRAPH_MAPPING.md) for shared physical SCM meanings.

The decisive next candidate mechanism is not another profile benchmark. At v=0 a derivative of the network with respect to parameters other than the positional vector remains equivariant under full-group input/output alignment; the positional-vector tangent J_v(s) can access broken modes. Rotating s transfers its tangent functions by the group action while the teacher ramp is not rotated. A candidate local quantity is the projection of J_v(s)^T w, compared with nonpositional J^T w and actual adaptive displacement. In population orbit averages the equivariant nonposition tangent cannot see the broken component; actual nonaugmented finite minibatches can have leakage. Once v and nonposition weights evolve, the local geometry can also change. The late empirical separation suggests measuring this at actual retained checkpoints and separating position from nonposition gradients and optimizer state. That mechanism is a scientifically meaningful hypothesis, not a mediator established by the current assigned profile study.

## Verification correction and actual timing

The native training and evaluation calls for all 54 originally charged assignments completed successfully; an original postcapture wrapper failed because the restricted execution path could not resolve Node. A separate latent verification bug used bare SHA-256 for native training checkpoints, whose actual format domain-separates the digest by the training-state prefix. These are software/custody errors, not failed scientific assignments or repeated samples.

The original failure receipts, plan bytes, externally archived original raw captures and original checkpoint bytes remained intact. A separately reviewed **verification-only** correction invoked an explicit Node executable and applied the exact original native digest in both independent verification stages. It scored the original captured bytes, not regenerated predictions or training states. All 216 captured checkpoint trailers matched the original domain-separated SHA; all original receipt/raw identities, Gram gates, resource checks, actual clock-0 cross-arm byte identity, and typed contrast coordinates were independently validated. Final terminal reconciliation accepted 54 original captures with **zero new acquisitions**, grants, seeds, or independent units. No original plan or failure history was rewritten. The numerical scorer correction diff is [source/score_capture.diff](source/score_capture.diff); executed research source and corrected independent numerical scorer are provided without private escrow ingredients.

Actual end-to-end wall time was **860.31 seconds** (14 min 20.31 sec) inclusive of the original packaging failure, independent correction review and custody/terminal reconciliation. Recovery alone took 270.86 seconds. The actual native worker/evaluator span was 39.785 seconds, *not* an end-to-end timing. The whole system missed the preferred two-minute target; it must not be reported as a successful two-minute run.

## Recoverable results

- [clock-readouts.tsv](clock-readouts.tsv): all 216 actual per-arm frozen clock readouts; block indices anonymized, no private inputs or seeds.
- [arm-aulc.tsv](arm-aulc.tsv): all 54 independent verified typed terminal AULCs.
- [paired-contrasts.tsv](paired-contrasts.tsv): 270 actual typed contrast values (45 definitions × six matched blocks), independently recomputed from per-arm readouts.
- [contrast-summary.tsv](contrast-summary.tsv): exact means, paired SDs, signs and descriptive t intervals for all registered contrasts. Names p0/p1/p2 encode target p=0/.25/.75, respectively.
- [mean-learning-curves.tsv](mean-learning-curves.tsv): mean trajectories over six blocks, with all four real optimizer clocks.
- [verification.txt](verification.txt): independent numerical public-release extraction check. Exact source and release commitments in [PROVENANCE.md](PROVENANCE.md) and SHA256SUMS.

No private seed preimages, raw input orbit keys, raw predictions, private framework source or internal access references are included in this scientific release. The evidence supports a context-specific effect of matched positional orientation on learned symmetry-breaking expressivity, not a general Transformer efficiency theorem.
