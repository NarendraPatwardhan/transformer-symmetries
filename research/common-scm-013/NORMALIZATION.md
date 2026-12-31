# Q4 normalization: same spatial symmetry, different channel geometry, competing risk components

The [verified public normalization report](https://github.com/NarendraPatwardhan/transformer-symmetries/blob/8449d77291fd9b201411cd0dc91a3f659bcdd41f/research/q4-normalization/OBSERVED.md) contains the original complete anonymized measured readouts and protocol. This is the third-cycle normalization context of the same common model, not an unrelated variant of Q4's existing short-horizon optimizer fork. The original Model12 source-conditioned eight-step recurrence and evidence stay unchanged. These are **six new independently matched seed blocks**, each with O/N teacher charts × A/B/C normalization policy, 36 actual completed fits and zero historical-state reuse. All six arms within a block share exactly the named initial parameters, ordered Train orbits, fixed LL2 masks and affine γ/β, 32 updates ×32 unique examples. Each block has one newly reserved 512-example Development panel shared both clocks and all arms, excluding 20,736 preceding/reserved same-domain orbits, with six new panels' 3,072 mutually disjoint orbits. Both real forward checkpoints 0 and 32 are retained and independently verified; no repeated panel row or fitted network inside a block is an extra independent unit. Measured full end-to-end acquisition time was **227.84 s**, still above the two-minute goal.

## Explicit physical intervention

For one token row \(x\in\mathbb R^d\), \(\mu=d^{-1}\sum_i x_i\), \(v=d^{-1}\sum_i(x_i-\mu)^2\), and \(e=d^{-1}\sum_i x_i^2=v+\mu^2\) in exact arithmetic. All policies use the same epsilon and learned affine maps:

\[
 A(x)=\gamma\odot\frac{x-\mu\mathbf1}{\sqrt{v+\epsilon}}+\beta,\quad
 B(x)=\gamma\odot\frac{x-\mu\mathbf1}{\sqrt{e+\epsilon}}+\beta,\quad
 C(x)=\gamma\odot\frac{x}{\sqrt{e+\epsilon}}+\beta.
\]

A→B changes only the denominator rule while retaining centering; B→C changes the channel numerator projection while preserving the **denominator function** (not equal realized scalars on differently evolved rows). All five sites share the same rule, and the same affine tensors are initialized identically. The C policy retains β on purpose to avoid confounding with a parameterization change. The native analytical backward pass uses centered/noncentered mean subtraction as appropriate; for B the derivative of the denominator uses x/s, not centered z. The linked step template explicitly represents these policies in block tapes and at the final readout normalization tape.

`NormPolicy` is the assigned common family. Its distinct descendants `ChannelMeanProjection` and `NormalizerDenominatorRule` are functional parts of the row map; their values are tied by the three realized policies, not independently randomized in a complete 2×2 factorial. They affect the analytical gradient/learned-state fold and the actual frozen evaluator. `ArchitectureSpec` in this context describes fixed parameter shape, relative-bias and positional-row tying, without an artificial path from normalization policy into named initialization. The `NormalizationSiteCommutation.lean` source independently proves that every shared row map commutes with site reindexing. Under the fixed circular LL2 mask and shared positional parameters, all three rules have the same C8 spatial symmetry. This is not a statement that all channels, hidden states or learned functions are equivalent. The new graph also checks that assigned norm/chart cannot reach initial parameter tensors, ordered input sequence or evaluation panel, norm cannot reach training/eval support, and learned endpoint cannot reach the initial prediction. These are assertions of the actual declared context, not observational proof of population causality.

## What the actual interventions taught us

The primary contrast is a difference of **learned off-gain** \(\beta_{off,32}-\beta_{off,0}\), not a final raw coefficient with no baseline. The same panel basis H and finite Gram G are used at both checkpoints. Original and novel charts assign different coefficient vectors a to the same basis. The six independent seed-block contrasts are reported in `EVIDENCE.tsv` with sample SD; both novel means lie inside the preregistered ±.02 practical band:

| Teacher | B−A off-gain (mean ± sample SD) | C−B off-gain (mean ± sample SD) |
|---|---:|---:|
| Novel N | −.00179228 ± .00456329 (1+/5−) | +.00178913 ± .01237017 (3+/3−) |
| Original O | −.00070092 ± .00199591 (1+/5−) | +.00117569 ± .01080687 (3+/3−) |

The actual O/N means below make the baseline issue visible: with identical named initial parameters, the different normalization functions already produce slightly different initial fitted off coefficients. They are the same across O/N at clock0 because the fitted prediction coefficient uses the same common basis, not the teacher-mixture labels as input to the frozen network.

| Clock/teacher | A off | B off | C off |
|---|---:|---:|---:|
| Clock0 O/N | −.00878331 | −.00838146 | −.00741012 |
| Clock32 N | .02909596 | .02770553 | .03046600 |
| Clock32 O | .03833900 | .03803993 | .04018695 |
| N off gain | .03787927 | .03608699 | .03787612 |
| O off gain | .04712230 | .04642138 | .04759707 |

For N, the A/C mean gains .0378793/.0378761 are almost identical. The absolute C−B response exceeds the absolute B−A response in 5/6 blocks (paired magnitude-difference mean +.00753203 ± .00798085), but only one C−B response exceeds the .02 practical band. We do not infer equivalence from these small heterogeneous signed contrasts and do not claim retaining the common-channel component robustly selects the reverse-order target coordinate. The mean numerator-projection effect can be more variable without being a reliable learned direction gain.

The finite Gram fit \(\beta=G^{-1}\langle H,f\rangle\) gives an especially informative risk identity:

\[
 \operatorname{MSE} = (\beta-a)^T G(\beta-a) + \mathbb E[(f-H\beta)^2].
\]

The first term is error **within the modeled target basis**, the second is orthogonal residual prediction energy. Both are measured from actual prediction rows and separately verified at both clocks, not separate randomized mediators. The sample mean C−B effects on novel at clock32 illustrate why additive raw risk alone can be misleading: within-template error fell −.00706271 (5/6 negative), but out-of-template residual rose +.00748662 (5/6 positive). Total MSE +.00042391 had mixed signs. Original template error −.00618159 (5/6 negative), residual +.00451993 (mixed), MSE −.00166166 (mixed). This is concrete geometry: retaining the channel mean can improve the fit in a target subspace while also creating extra prediction variation outside it. It resembles Q12's measured decomposition into useful and nuisance directions but H's basis in Q4 **is not the same projector or quantity** as the C8 symmetry-breaking measurement in Q12. The two results do not prove a shared causal mediator. They motivate measuring component response rather than optimizing an undifferentiated loss.

The other key empirical difference is B−A scaling-policy effect on the **raw input channel mean-energy fraction to the final normalization site**. In N it increased +.01462722 ± .01344727 and in O +.01353315 ± .00932435; each was positive in all six matched comparisons. First pre-attention site changes were only −.00012871 (N) and +.00019058 (O), mixed. These are actual trace diagnostics of raw row statistics \(\sum\mu^2/\sum(\mu^2+v)\), before the respective normalization's standardized output or affine transform. They do not imply that either normalization retained its mean in **output** (A/B both remove it), nor prove that the measured mean-energy fraction mediates any learned off or risk effect. Site 0 and site 4 are distinct vertices at each clock, derived from actual five-site traces in one forward, not aliased measurements or a second model pass. C−B final fraction changes were mixed as were first-site changes. For N the actual mean first-site fractions A/B/C were .02214618/.02201747/.02212843; final-site .01477220/.02939942/.03076236, so the scale-only contrast is an almost twofold increase in this specific final-input coordinate, not an increase in the first-site ratio. A scaling-only operator change can therefore alter the internal distribution of the raw common-channel coordinate at later sites without robustly changing the measured signed target coordinate. This gives a concrete rationale for a **future** fixed-source intervention that toggles the numerator projection separately at internal versus final-readout sites under common denominator function and affine parameters, while respecting actual source custody. At a fixed final input row x and identical affine/readout weights w, s=√(E[x²]+ε) is exactly the same function evaluated on the same row for B/C, so the direct readout contribution of keeping the channel mean is (μ/s)〈w,γ〉 in exact algebra. A crossed frozen internal/final numerator-policy experiment would separate that direct expression from changed internal hidden states, without natural mediation assumptions. That is not another completed experiment here.

## Common theory and uncertainty

A token-wise normalization function changes the representation/parameter derivative even when its spatial symmetry class is unchanged. For example, centered A/B remove the channel-constant coordinate, yet the derivative of their denominator differs; C retains that coordinate. The local mode-response hypothesis from the Model13 main note treats sensitivity diagonals and cross-mode coupling through the actual Jacobian and update geometry. Q4 contributes a controlled architecture/policy effect on function modes and energy diagnostics, not a directly measured Jacobian or an already identified directional response mechanism. The earlier Q4 optimizer fork remains separate evidence about changing an update rule at fixed source, while Q12 actually measured local parameter gradient and same-moment Adam effects. No correlation or algebraic identity turns these distinct results into a proof of shared cause.

Under the existing optional exchangeable matched-block Bernoulli sign model with Beta(1,1) prior, the separate N/O 6/6 positive B−A final-site sign events each give Beta(7,1) mean 7/8; N/O 5/6 negative B−A off gain, 5/6 negative C−B projection error, N 5/6 positive residual each give Beta(6,2) mean 3/4 in their own context. The 3/6 mixed C−B signs give Beta(4,4) mean 1/2. These are conditional sign descriptions, not graph-arrow confidence or proof of a seed population law. O/N and endpoints reuse the same six matched blocks, so no pooling them to n=12, or fitting n=36 independent Bernoulli trials. No near-null observed effects justify permanently removing normalization from the global mechanism.

## Exact additive implementation and scopes

`normalization.rs` is an additive child of the existing Model13 generator; `amend.rs` has only the extra module and command dispatch. Calling the previous original invocation still regenerates every earlier Q3 and Q12 graph/scope/proof byte-identically. The new `normalization/` directory emits context-specialized shared graph declarations and actual scope, separate from the unchanged `graphs/` directory. This uses the existing Model12 ordinary cyclic/fold grammar specialized to no paired training/assessment, rather than a union of two incompatible branches. Its new detailed step template is the same state/gradient recurrence with explicit final normalization tape. Removing unused cyclic penalty/calibration mechanisms here is **context specialization**, not pruning them from common history. The actual previously admitted normalization branch graph is unchanged; the new context is a checked structural model amendment and not a new experiment or retroactive admission.

| Context projection | Vertices | Directed arrows | Compiled ordinary ancestors |
|---|---:|---:|---:|
| Q4 fixed-exposure normalization fold/clock0+32 evaluation | 96 | 199 | 77/142 |
| Q4 detailed ordinary single-step template | 60 | 118 | inside same finite training fold |

The actual compiled query uses assigned NormPolicy and TeacherChart, nine measured endpoints (off-gain, end along/off/perpendicular, MSE, projection error, residual, distinct first/final energy fractions), guard roots for real matches/Gram/risk identity/mask/exclusion, and work/parameter accounting. The compiler returns `AssignedOutcomeSupport { missing_declared_measurements: {} }`; like earlier scopes this is graph-only and not a population law or proof of an empirical effect. The complete native evidence remains in the original branch. The Lean graph closure/path proof includes no paths from the measured energy diagnostics to risk, no first-fraction→final-fraction path, and the time/assignment separations stated above. These verify the declared graph, not empirical absence of latent mechanisms.
