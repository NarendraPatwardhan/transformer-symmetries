# Unselected alternate: predict a missing intervention corner

**Unselected alternate retained for future review. The active Model 5
candidate is teacher-component transport. No acquisition selected for execution,
owner checkpoints loaded, private panel read, or model evaluated.**
Revision004's atomic ontology remains the scientific language;
this candidate instantiates a more specific query rather than
replacing the prior graph or retrospectively changing forecasts.

## 1. Why this is the next question

004b established a controlled execution effect of late score tensors
in layer 1 but did not find a repeated secondary-specific pattern.
The relative-bias restoration alone dropped off-route coordinate by
only .014–.023 in all eight states. Joint early relative-bias and
Q/K restoration in layer 1 reduced the off-route coordinate by
.034–.102, with broadly changed along-coordinate prediction, yet
the hybrid still exceeded ordinary early identity off-coordinate
by .048–.127 (mean .09674). The remaining part is not proved to be
any particular path. Layer 2 score adaptation, the other acquired
parameters, their interactions, and training dynamics all remain live.
These are developmental observations on an existing portfolio:
they motivate hypotheses, not independent validation or posterior
model weights.

The strongest next question here is not simply to ablate another
tensor. Can a *structural model learned from one side of a controlled
intervention* actually predict a missing intervention on the same
captured state family? That would distinguish a late layer-2 routing
response that transfers across other parameter state, a response
stored in other trained groups, and failure of simple modular
transfer. The missing cell has a genuinely unknown numerical
response to the proposing model until independent evaluation, even
though the trusted evaluator can compute the known deterministic
Transformer if asked. This tests the scientific abstraction, not
whether a full forward pass can reproduce itself.

## 2. Atomic state identity and scope

For each of the four original seed blocks, plus and minus cue
assignments have separate exact checkpoints t=32 and t=128
(1024 and 4096 fresh base examples in the original training run).
The model, target (.6 h+ +.8 h_perp), input law, sequence length 8,
width32, 4 heads, 2 layers, FFN width64, full mask, relative-ring
relation, absolute position vectors, AdamW and ordered training
trajectory are fixed for the source state. The original seed
block remains the independent training unit; these are not eight
new independent models. No optimizer state is used to continue
training. No training step happens under these interventions.

Let E denote the early captured tensors and L denote late
captured tensors, at these exact times, of the *same* original
assignment. Define:

- Score group S1 = (Q1,K1,relative_bias1), S2 =
  (Q2,K2,relative_bias2); these mean learned parameter tensors
  with fixed shape/axis/slot map, not the observed scalar selectivity.
- N1 = (token embedding, absolute position vectors, layer1 norm1,
  V1,O1,norm2,FFN-up1,FFN-down1).
- N2 = (layer2 norm1,V2,O2,norm2,FFN-up2,FFN-down2).
- N_out = (final norm, token readout).
- N=(N1,N2,N_out) is a declared **joint coordinate replacement**
  of the above actual, separately identified tensors; it is not
  an unobserved scalar called "the rest" or a hypothesis that all
  of those nodes have a common mechanism. These are precisely the
  remaining trainable tensors in the registered trainer. The
  identity residual addition stays structural, not a purported
  learned residual weight.

All regimes below use S1_E. Other groups can be E or L as explicitly
stated. Norm vectors follow N, so the same selected Q,K matrices
can yield different content logits under different N. Even the
fixed early layer1 score tensors can use different activations and
norms in different hybrids. The intervention on N is a typed
coordinate-aligned bundle with common checkpoint origin, not a
claim that individual parameter importance is additive.
Q/K and V/O gauge redundancy persists; separately naming their
tensors is not independent identifiability of their contributions.

The model graph file explicitly separates the selected components
of N and layer2 score tensors, the panel S1/embedding/normalizer
calculation, local V, content and bias logits, probability
operator, attention mix, downstream FFN/readout and raw
measurement/Gram. The graph is a structural proposal retaining
conservative physical dependencies. Candidate laws differ in
the response of those dependencies under the selected regimes;
we have not discovered a physical arrow's absence.

## 3. The missing intervention cell, not a predeclared general grid

Fix S1_E throughout. Let n and s indicate N_L and S2_L versus
their early versions (0=E,1=L).

| Regime | S1 | S2 | N1,N2,N_out | (n,s) | Role |
|---|---|---|---|---|---|
| A | E | E | E | (0,0) | ordinary checkpoint32 identity |
| B | E | L | L | (1,1) | same computation as 004b final-state joint layer1 restore |
| C | E | E | L | (1,0) | new all-score-early hybrid, late non-score state |
| C-control | E | altered local L2 displacement | L | not a corner | exact logit-magnitude-matched control for C on B context |
| D | E | L | E | (0,1) | **withheld complementary intervention** |

A and B already have developmental results (on 004b panels), but
must be anchors on a fresh same-panel comparison for the current
question. C is the new mechanism intervention; it determines if
the residual survives restoring both layers' score tensors to E
without undoing the other late acquisitions. C-control asks whether
a C effect is specific to the restored score displacement rather
than generic disruption. D is not observed in the Stage A
acquisition and may not be evaluated or inspected when preparing
the prospective prediction. A later independent authorization
would be necessary to measure D.

At layer1 B/C/C-control retain the exact 004b joint score
restoration operation: use E Q/K evaluated on the current late
normalized input and E relative bias, express difference in row-
centered score space, preserve the current V and recompute
downstream. This defines B consistently with 004b. The independent
public oracle must additionally check the algebraic equivalence
of this restoration and direct parameter substitution up to a row
constant, with explicit floating-point tolerance; it is an
equivalence in real softmax arithmetic, not promised bit-identical
summation for changed f32 operation order. A/D use ordinary
early layer1 computation. No arbitrary actual outcome rescaling.

At layer2 in B/C/C-control, the incoming H, current normalization
and local V are exactly the same: their entire upstream E1/N_L
computation is unchanged. For each query, head and key let
S_E(H), S_L(H) be the actual QK-content scores on that normalized
H, and B_E, B_L effective relative-bias score tiles. In B, logits
are S_L+B_L. In C the applied delta is the row-centered
(S_E-S_L)+(B_E-B_L); softmax and contraction are recomputed
consuming that same local V. C-control permutes this exact
joint delta on each query's signed-relative key lag, using the
predeclared swaps +1↔+2 and -1↔-2, fixing lag0 and all other
slots. This preserves the row's multiset, mean, L1/L2 displacement
including the S/B cross term, with exact finite-implementation
witness; it need not preserve probability displacement. The two
operations use identical local H/V, with no downstream activation
copied from another state. Layer2 normalization, V/O, FFN and
readout parameters are late in both C and its control.

D changes only the layer2 score tensors in the ordinary early
model. Compute L Q/K on **D's early N-conditioned actual
normalized layer2 H**, not B's hidden activation; apply the
centered L-vs-E score+bias displacement, and retain D's early
V/O and later non-score paths. D deliberately transports S2
to a different context, so H/V are not common to B,C and D.
This is the counterfactual whose numerical response is missing.
No matched-amplitude comparison of D with B is assumed. The
hybrid may put late Q/K in an early activation coordinate/scale
regime and be off the learned parameter manifold. Record realized
score scale, routing and value contraction; failure of transport
is a result about this particular modular replacement, not a
claim that late score updates were unnecessary in training or
that the tensor was "bad."

## 4. Causal query and support obstruction

Define F_{n,s}(x;U) as the deterministic per-token prediction
under the selected checkpoint pair U, input x and fixed S1_E,
with no scrambled control. The graph has the assigned regime
(upstream of NChoice, S2Choice and ControlTransform), exact
captured tensor identities, panel/input and structural
computation. In a fully supported randomized/exhaustive
intervention design the identified finite-portfolio response is

  E_U E_{x~mu_U} [F_{n,s}(x;U)]

or its specified measured token-risk/component functional, under
do(NChoice=n,S2Choice=s,ControlTransform=identity). Here the
empirical design has a deliberate missing cell. The expressions
can be written using direct controlled assignment or g-formula
under the declared stable readout law and no unmeasured assignment
confounding; that expression requires a supported conditional
response at n=0,s=1. A graph-only ID result, even a formally
valid theorem of the graph, does **not** fill the missing support.
The interventions keep a known source and same panel pair fixed;
no cross-population transport or natural mediation is claimed.

The actual model's full deterministic code and exact captured
weights would permit execution of D. The **scientific prediction
from released A/B/C evidence and an explicit structural law**
is the subject of this test, so D execution remains withheld.
The following nonparametric obstruction makes the distinction
precise and independently checkable without a neural model.
For any scalar readout z (e.g. signed off-direction coefficient)
write a saturated binary response surface:

  z(n,s) = a + alpha n + beta s + gamma n s.

A determines a; C-A determines alpha; B-C determines beta+gamma.
D-A is beta. For any proposed beta, choose gamma=B-C-beta.
Two distinct beta values give the same three observed cells but
different D. Thus the missing-cell expectation is not determined
from these observations, even without latent confounding. This
is a missing positivity/support and response restriction issue,
not a Pearl hedge from a latent graph. The function-valued
version applies pointwise at each token/input with arbitrary
functions beta(x) and gamma(x): same A/B/C on every panel input,
different D. No choice of fit or prior alone proves the missing
counterfactual; report the structural identification assumption
and uncertainty. A later symbolic graph-only query is a scoped
unchecked derivation, if feasible, and this elementary two-model
response witness is an explicit obstruction to overreading it.

### A stronger, falsifiable structural law

The modular-additive law asserts *at the function level* that
the effect of substituting late layer2 scores is invariant across
the early and late non-score context:

  F_{1,1}(x;U) - F_{1,0}(x;U)
    = F_{0,1}(x;U) - F_{0,0}(x;U).

This is gamma(x)=0, an empirical structural response restriction
that is not entailed by the graph or by linearity of the final
readout. The actual Transformer has interacting nonlinear
softmax/FFN and evolving representations; a violation is entirely
plausible. Under this law the prospective D prediction is

  Fhat_D(x;U) = F_A(x;U) + F_B(x;U) - F_C(x;U).

The owner can compute the missing-cell prediction from three
observed functions on the committed panel without evaluating D.
This is a numerical interventional/counterfactual prediction in
the same checkpoint family and on the **same input panel** for
a genuinely unobserved intervention cell. It is not a prediction
on an unseen architecture, data distribution, sequence length,
or new training seed, nor an additional independent observation.

Let M,N be the two raw template inner products under the
original independent mixed teacher and G the actual same-panel
Gram. Since projection is linear with fixed G and valid gate,
predicted raw inner and coefficient vectors are respectively
m_A+m_B-m_C and c_A+c_B-c_C. The predicted MSE need **not** equal
Y_A+Y_B-Y_C; instead evaluate the independent teacher scoring
of Fhat_D using the actual panel and labels within the owner
boundary. This also predicts the pointwise token output and
therefore more than a scalar coefficient. A scalar additive
response law for either coefficient may survive while the
strong function-valued law fails. Keep these distinct rather
than inventing a likelihood from a passed scalar discrepancy.

## 5. One recommended Stage A acquisition and the sealed prediction

Propose a bounded four-mode evaluator-only diagnostic per existing
state: A, B, C and C-control, satisfying the original source
provenance and independent evaluator gates. No D inference.
All eight existing primed assignment states (no efficacy
selection), four original seed blocks, one new independently
sampled 512-whole-orbit Development panel per original block
shared by signs and all modes. Structurally disjoint from Train,
protected earlier Discovery and Sealed ranges; owner verifies
exact exclusion of audited public calibration orbits and all
previous actually acquired Development diagnostic panels
(including 004b's exact committed keys in owner custody, never
supplied to the proposer or reconstructed from a hidden seed).
All four new panels mutually disjoint. Fail closed if previous
exclusion completeness, exact source custody, or new overlap
cannot be established; no redraw or replacement. The 004b
measurement is developmental guidance only, not validation of
a new heldout intervention. Panel and prospective model law
fixed before any Stage A read.

Budget proposal: at most 8 evaluator assignments ×4 modes ×512
examples =16,384 sequence forwards and 131,072 token rows, with
2,294,284,288 leading dense forward MACs at the specified profile
(excludes auxiliary Q/K and trace oracle work, scalar operations
and host/ledger costs). Individual evaluator wall cap 60s;
aggregate authorized evaluator cap ≤480s. Zero training steps,
no worker, extra mode, retry, replacement, hidden holdout task or
external compute. B/C local equivalence and exact permutation
checks within actual evaluator, not second full scientific replay.
Actual process receipt, retained output/diagnostic bound,
intent/reconcile, and derived source ledger references are
immutable. No authorization yet for this candidate.

If Stage A is complete, the owner (not proposer) computes
Fhat_D pointwise using retained A/B/C scoped prediction arrays
and independently verifies the same-panel teacher/Gram scoring.
It archives opaque exact prediction bytes, input/source/score
identities and function-valued model law before launching any D
evaluation. Only numeric aggregate forecast, uncertainty/region
status and digest/receipt reference are released to researcher
under approved scope. No raw owner panel, pointwise predictions,
labels, states or hidden seeds are published. The three arrays
are private derived observation artifacts; the new predicted
vector is explicitly a forecast, **not an observed D receipt**.
Parent prospective forecast binds the exact prior derived
receipts and opaque prediction specification/commitment; no
numerical likelihood or Bayesian mass is made up. A failed Gram
gate preserves raw scores and no invented coefficient forecast.
If the existing interface cannot represent this source/forecast
distinction honestly, fix the narrow general contract before
acquisition or stop; do not smuggle the forecast into an actual
measurement or use D to tune a threshold.

The withheld D intervention is *not* presently authorized.
A separate review, after actual Stage A discrepancy and exact
forecast commitment, would approve at most 8 new evaluator-only
assignments ×1 mode ×512 (4096 forwards, 32768 token rows,
573,571,072 leading dense forward MACs; bounded 60s each).
Same exact previously committed new panel and state sources,
not a fresh confirmatory task/data panel; compare to the already
archived forecast, not an outcome-fitted model. Reusing the
panel is intentional for the paired pointwise contrast and
cannot count as a new independent observation. No A/B/C replay
is needed for that measurement; only their exact retained
private arrays/derived forecast are read and validated.
No generalization to new task, length or input law inferred.
Any future heldout task transfer would require separate evidence.
No automatic stage advance or additional mode.

## 6. Prospective quantitative predictions and practical gates

Let z_o,z_a be the signed off/along cue coordinates from the
original 003 mixed-template coefficient vector, using the
same rho=-1/6 rotation for the minus sign. They are projections
and not individual attention paths. On the new panel define

  R = z_o(B)-z_o(A),
  D2 = z_o(B)-z_o(C),
  D2_control = z_o(B)-z_o(C-control),
  S2_specific = D2-D2_control,
  A2 = z_a(B)-z_a(C).

R is the residual growth from the prior operation reproduced on
the new panel, not a new heldout source or training effect.
D2 is the additional controlled layer2 score-state effect on the
particular late-N, early-S1 hybrid. It is not the scalar measured
R of previous revisions, nor do(measured selectivity). In this
section R only denotes residual growth; keep symbol distinct
from probability trace in actual schema (ResidualGrowth).

Predeclare a valid common Gram eigen gate [.5,1.5], actual
ordinary A/B identity and common B/C/C-control local H/V witness,
ResidualGrowth ≥.04 and |z_a(B)| ≥.25 (004b residual .048–.127
and late along performance motivate these practical thresholds,
not an independent calibrated prior). The actual selected
centered displacement pooled RMS ≥.01 logit and probability TV
≥.01 is meaningful. Directional-specific interpretation also
requires both true/control TV≥.01 and within factor two, and
contraction mean square ≥1e-8 for both and within factor two;
logit norm equality is separately checked exact. Failed gate
does not delete any measured effect or change estimate, but a
conditional claim is unresolved. A2 absolute ≤.05 for
secondary-specific interpretation. Effect/practical cutoffs
use .025 and .05 coordinate units inherited from 004b
development scale; no tuning on this panel or D.

Candidate response laws, not exclusive posterior models:

| Law | Stage A discriminating region (conditional on relevant gates) | Stage B D prediction fixed before D |
|---|---|---|
| Late layer2 score-dominant transfer | D2 ≥ .025 and D2/R ≥ .65, S2_specific ≥ .025, abs(A2) ≤ .05. C retains little residual, especially if abs(z_o(C)-z_o(A)) ≤ .025. | Directional D off-coordinate within ±.025 of z_o(B) (late layer2 score state transfers into early N); this additional sufficiency restriction can fail despite a real C effect. |
| Other acquired-state dominant | abs(D2) ≤ .025 despite meaningful manipulation and C retains ≥ .75 R. No selective layer2 dependence established by this regime. | z_o(D) within ±.025 of z_o(A) (late layer2 score tensors alone do not add much). |
| Coadaptation required | C off-coordinate within ±.025 of A; substantial B residual (≥.04). Stage A alone cannot distinguish this from transferable layer2 response. | z_o(D) within ±.025 of A although B is higher. Interaction required in this controlled contrast, not proof of training necessity. |
| Modular additive law | No unique Stage A marginal region; C determines the N response conditional on early S2. | Numeric point prediction z_o(D)=z_o(A)+z_o(B)-z_o(C); same for along and both raw components; stronger pointwise Fhat_D law as above. |
| Generic instability or context interference | Material D2 but substantial abs(A2)>.05 or comparable controls produce a similar drop (abs(S2_specific)≤.025); failed strength match unresolved, not evidence against controls. | No justified point forecast of D; late scores in early representation may be incompatible. Record actual damage/scale rather than assert sole secondary route. |
| Open, signed interaction alternatives | Opposite-signed D2, partial effects, or mixed blocks not covered by above. | D can exceed or fall below additive forecast (report signed residual); no unsupported fitted region or probability. |

These forecasts are structural conditional predictions. Stage B
numerical target rows/intervals are computed from the actual
Stage A measured A/B/C under the previously fixed rules and
committed **before D**. This is legitimate sequential forecasting,
not retroactively changing old predictions. They may overlap;
none is claimed exhaustive or exclusive. Transfer-dominant
and coadapted-required examples with same Stage A observations
and different D illustrate the missing-corner obstruction.

For strong additive law validation predeclare the following
on each actual D completion: token RMS prediction error
sqrt(E_panel[(F_D−Fhat_D)^2]) ≤.05 normalized-target; both
signed along/off projected coefficient errors ≤.025; absolute
actual vs predicted MSE difference ≤.05 normalized-target-squared.
The pointwise criterion is stronger than coefficient matches
and not a consequence of two projection moments. .05 is a
practical target-scale deviation (the normalized teacher has
unit population power, and observed effects are often .05–.10),
not estimated error variance or confidence level. The MSE
forecast is the actual independent scoring of predicted vector,
not an assumption of additive loss; RMS and MSE tests are
correlated and should not be multiplied as likelihoods.
All raw discrepancies and intermediate magnitudes are retained.
Call a pattern repeated only if ≥3 of the 4 original blocks
for each sign satisfy its relevant valid gates; otherwise
report sign/block dependence or unresolved. No p-values or
fresh-training-seed generalization from this descriptive rule.
No retrospective quantitative posterior for 000–004b.
If pointwise additivity fails but coefficient forecast succeeds,
report separately that a weaker scalar response law is supported
on this panel scope, not that the full structural law holds.

## 7. Other mechanisms, task-law alternative, and scientific decision

N contains many causal atoms from revision004. If C retains
substantial residual, the result tells us that late second-layer
score tensor adaptation is not necessary for that retained
frozen response under early S1, and some other late parameter
context or early score routes remain compatible. It does not
identify V/O, FFN, positions, normalization or readout as the
cause of learning. The graph keeps N1 embedding/position, norms,
V/O and FFN; N2 norm/V/O/FFN and final norm/readout individually
named with their actual forward ordering. A future focused
subgroup intervention could be motivated by D's discrepancy,
but no pre-enumerated permutation or matrix transplant screen.
If C removes much residual with matched specificity, a layer2
route dependence becomes a useful execution finding; D then
tests actual transfer rather than assuming it. If joint
restoration harms both modes with no matched specificity, broad
coadaptation and activation incompatibility remain unresolved.

Time-indexed training variables must not disappear from the
theory. The existing optimizer states, gradient terms, data
order, sample counts, batch size and target coefficients are
upstream of early and late tensors, fixed here. This diagnostic
cannot identify which change caused the late off-route
structure to be learned. A meaningful later training question
could freeze selected **future updates** from t32 with exact
Adam moment/decay semantics and prospective predictions of
late component trajectory, distinct from replacing captured
tensors. If the learned response depends on a non-score route,
training controls may be more informative than a further
frozen tensor intervention; if score transport fails, the
induced gradient coadaptation is itself a candidate mechanism.
Those are decisions requiring observed current evidence, not
authorized experiments.

There is also a genuinely different and useful question about
**task-level prediction**, rather than captured-state execution.
Using only 003's developmental means, fit an explicit
cue-aligned/off gain law z_k(t)=z_{0k}+g_k(t)(v_k-z_{0k})
in the orthonormal cue coordinates, and compare it with a
late off-gain gate depending on along-progress magnitude.
Both can agree at the developmental mixture (.6,.8) but
predict divergent off-coordinate response on a genuinely
new normalized teacher (.2,sqrt(.96)) with plus cue held fixed.
An exploratory calculation using the rounded 003 data
illustrates the separation: unconditional linear gain predicts
off-coordinate roughly .198; the proportional along-progress
gate roughly .082; old off-coordinate roughly .163.
These are uncalibrated model extrapolations, not measured
effects or frozen forecasts; exact law, values, practical
regions, independent fresh seed blocks and teacher oracle
would need separate prospective review. A novel task transfer
could discriminate those laws via do(target coefficients)
with all architecture/input/optimizer context fixed, and is
stronger evidence of task generalization than another frozen
state intervention. Neither implies a particular tensor path,
and both unsupported priors must be retained. No such acquisition
is selected here. The present missing-corner query is cheaper,
uses a precise 004b mechanistic discrepancy and will test an
explicit structural invariant under a genuinely unseen
intervention. It does not answer every broader scientific
question or presume this is next after it.

**Decision:** retain this bounded four-mode Stage A diagnostic as
an unselected alternative with explicit missing-corner law and
prediction escrow rules. The teacher-composition transport is the
preferred Model 5 proposal, not a predetermined experimental sequence. Stage B is a separate possible validation
after real Stage A evidence and prospective D forecast. No new
measurement, symbolic proof, owner-source load, training or
acquisition was performed to create this proposal.
