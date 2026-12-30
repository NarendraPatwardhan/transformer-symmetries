# Model 9 | what the checked causal argument establishes

**Scope:** source-only mathematical certificate for the observed Model9
inquiry, independent of protected source values and numerical execution.
This proof does not make an empirical claim, authorize another trial,
provide a calibrated sampling distribution, or publish private framework
implementation. It binds to the public inquiry source at
`221a5e58d995bb3d9f7c91aad22144b8d42660d3` (tree
`dfb16303ba6df187b1f3dc3af90d451773c3a8a8`). Source links in
`SOURCE_LINKS.sha256` are checked before regeneration.

## 1. The finite controlled causal model

Let B be the exogenous matched block (initialization/data/panel draw in
the declared finite cohort), Γ the fixed architecture, basis and numerical
context, T the assigned training mask (G or L), Z the assigned teacher
chart (O or N), E the evaluation operator, k the clock, S the complete
frozen learned-state projection needed by the evaluator, P the block's
fixed panel, and C the scoped readout.

The structural equations of the declared profile are

\[
S=f_S(\Gamma,B,T,Z,k),\quad P=f_P(\Gamma,B),\quad
C=f_C(\Gamma,S,E,P,Z).
\]

This is an explicit assumption about the reviewed native program:
evaluation reads the frozen source, not a separately mutated state;
training identity is not an extra input once the entire state projection,
operator and context are supplied. MSE holds the actual chart target fixed.
The same exogenous B can affect both state formation and P: no false
independence between them is assumed. The finite cohort law uses six
matched units, with exactly normalized rational weights 1/6. These
are empirical-cohort weights, not a population law or 24 independent
observations.

`Model9.solve` implements hard assignment of T,Z,E in this semantic
profile. `downstream_state_panel_invariance` proves that changing E
doesn't change S or P. `solveFixed` represents hard surgery on the
*complete* frozen state, and `fixed_state_action_deletion` and
`fixed_state_expected_action_deletion` prove

\[
C_{do(T=t),do(S=s),do(E=e),Z=z}= C_{do(S=s),do(E=e),Z=z}
\]

pointwise and under the matched block law. The proof is deterministic
structural substitution, a restricted Rule-3 style action deletion.
It is **not** a rule that conditioning observationally on a learned
model or post-treatment success suffices. Fixing an observed scalar
coefficient is not setting the complete state.

## 2. Finite g-formula, with explicit support and evidence

For an event A on C and a pre-fixed eligibility function I(B), write
h(c)=1[c∈A]. The same argument applies to any rational statistic h.
The checked truncated factorization is

\[
\begin{aligned}
N(t,z,e,k)&=\sum_b w_b I(b)\,
\sum_s 1[s=f_S(\Gamma,b,t,z,k)]\\
&\quad\sum_p 1[p=f_P(\Gamma,b)] h(f_C(\Gamma,s,e,p,z))\\
&= \sum_b w_b I(b)\,h(C_{b,t,z,e,k}).
\end{aligned}
\]

Lean proves this using a general finite delta-kernel summation lemma
with duplicate-free enumerations of S and P containing every actual
supported state and panel. Nonnegative normalized B weights are typed
premises of the finite law. The evidence denominator is
D=Σ_b w_b I(b), fixed independently of the intervention; conditional
probability is N/D only when D≠0 and returns None otherwise. The
unconditional denominator is checked as one. This is a finite
controlled g-formula with known deterministic mechanisms. It does
**not** infer a cross-cell from observational diagonal statistics or
assert ID/IDC completeness for a latent causal model outside this scope.

## 3. Named graph surgery checked against the actual graphs

The original three complete graph sources (native stencil, paired
response, two-clock cross-change) and all five refined clock-specific
compiled graph sources are transcribed, with SHA-256 bindings. The
exporter invokes only the public pure query registry; it does not
load owner data or execute a model. A deterministic regeneration gate
compares every literal graph and registry row byte-for-byte.

Lean uses a reachability-closure certificate on each full directed graph:
remove incoming arrows to the explicit fixed training assignment,
complete frozen state(s), evaluation operator/pair, chart and fixed
panel. The proposed closure contains T and is independently checked
to be closed under every remaining arrow. The general
`closed_reach` lemma proves every directed path from T remains in
this set, so absence of a physical endpoint certifies no directed
path to it after this surgery. This is not a generic d-separation
proof for observational conditioning, and no graph-only theorem
establishes that a false structural model is true.

The check is substantive: before surgery the paired graph has a
T→TrainingMask1→TrainingTrajectory→FrozenWeights→FrozenNonBiasWeights→
ForwardEvalGG→PredictionsGG→RawInnerGG→OffCoeffGG path. After surgery
the physical off, along, Y and predictions at the four clock scopes
are unreachable from T. In the actual two-clock graph, T still reaches
OppositeEvalSelector→SelectedCrossOff128→CrossChangeOff128. The proof
therefore **refuses deletion of T from the Q analysis coordinate**:
it is a deterministic scientific contrast selector, not another
physical evaluation operator. Separate semantics are necessary.

These are checks of graph statements and exact structural program
interface assumptions. They are not a proof of native f32 evaluation,
process authenticity, checkpoint provenance or a population result.

## 4. Registered contrasts, exactly

Write four controlled cells C_GG,C_GL,C_LG,C_LL (first index training,
second evaluation). In a fixed chart and clock define

- V_G=C_GL−C_GG and V_L=C_LL−C_LG;
- L_G=C_LG−C_GG and L_L=C_LL−C_GL;
- J=V_L−V_G=L_L−L_G=C_LL−C_LG−C_GL+C_GG;
- E_diag=C_LL−C_GG=V_G+L_L=L_G+V_L=V̄+L̄.

At t0 the actual guard's fixed-operator pointwise parity is represented
by C_GG=C_LG and C_GL=C_LL. This implies L_G=L_L=J=0 and
V_G=V_L=V̄=E_diag; it does not force both evaluator operators equal.
The semantic sufficient premise is that initialized state is equal
for both training assignments at that chart and block. The actual
native evidence establishing this premise lies outside this theorem.

Define V̄^Δ=V̄(k)−V̄(0), Q=V̄^Δ−L̄(k). Under zero parity,

\[
Q=[C_{GL}(k)-C_{GL}(0)]-[C_{LG}(k)-C_{LG}(0)]
 = C_{GL}(k)-C_{LG}(k)-E_{diag}(0),
\]

and E_diag(k)−E_diag(0)=V̄^Δ+L̄(k). Lean checks all identities
and that the linear contrasts commute with a finite matched weighted
expectation. They are exact arithmetic, not estimates of a unique
natural mediation fraction. Signed coefficients are not accuracy.
No claim of a universal direction follows.

The actual exported compiled registry's 218 rows (name, vertex,
metric, unit, step, signed original source-arm terms) are checked for
exact equality against an independent Lean construction: 4 clocks ×
3 metrics × 2 charts × 9 contrast families + 2 endpoint Q rows.
Separate Lean lemmas check the meanings of gg, ll, delta and
cross_change columns. This formalizes how the registered finite
contrasts bind to the controlled algebra without recoding the
numerical evaluator as a theorem.

## 5. Constructive negative witness: why Model8 diagonals do not suffice

Two finite one-block SCMs share the same entire diagonal record on both
charts and all clocks, satisfy t0 parity, and obey the same downstream
structural shape. At the endpoint both have C_GG=0, C_LL=1/2.
Witness A has C_GL=1/4, C_LG=0; witness B has C_GL=0, C_LG=3/4.
They give different J (+1/4 vs −1/4) and Q (+1/4 vs −3/4).
Lean separately rules out a function of diagonal data alone identifying
J, another identifying Q, and one identifying the pair on this class.
These are constructed rational countermodels, not measured outcomes.
Known full source state/program or a new scoped controlled cross-evaluation
is additional information; the theorem does not deny its usefulness.

## 6. Dormant coordinates and optional completion

For the local admitted lag set A={0,1,2,6,7}, altering weights only on
denied D={3,4,5} leaves the exact masked weight vector unchanged; thus
its sum and normalized rational ratio are equal. A probability
interpretation additionally requires nonnegative unnormalized weights
and positive admitted mass. This is a formal support restriction
identity, not a proof of native f32 softmax, optimizer or bitwise parity.
It is deliberately milder than claiming arbitrary additive shifts are
bitwise invariant.

The optional reference completion d_D(k)=d_D(0)+[μ_A(k)−μ_A(0)]
is anchored at zero and algebraically preserves the original
admitted-versus-dormant mean separation. If a separate controlled
completion changes only C_LG by H with the t0 anchor unchanged, the
checked identities are J′=J−H and Q′=Q−H; E_diag and L_L stay unchanged.
No such operator was executed or selected by this certificate.
The measured stored-state comparison, not a gauge-completed model,
remains the only domain of the present study.

## 7. Exact proof gate and reproducibility

`Model9Controlled.lean` checks the semantic, finite probability,
contrast and countermodel results; `Model9Graph*.lean` checks full
graph-surgery reachability; `Model9Registry*.lean` checks exact
registration. `Model9Audit.lean` rejects any transitive dependency
outside Lean's standard foundations (propext, Classical.choice,
Quot.sound). Kernel reduction, not native_decide, checks the finite
literal equalities and closure certificates. No sorry or custom
axiom is introduced.

Run `LEAN=/path/to/lean RUSTC=/path/to/rustc ./verify_pinned.sh`
in the matching source checkout; it regenerates and compares the pure
public registry and complete graph literals before checking all modules
and transitive axioms using pinned Lean 4.32.2 and Rust 1.95.0. The
standalone Bazel workspace pins rules_lean 0.7.0 (immutable archive
digest) and Lean 4.32.2; `bazel test //:certificate` checks the same
Lean modules and fail-closed axiom audit. No dependency on private
framework implementation or actual owner data is required.

This certificate is a scoped, checkable component of the inquiry,
not a new experiment, a publication, or a claim that causal calculus
proves which empirical Transformer hypothesis wins.

## Public replay without the private runtime

The research-only mirror does not contain a runtime directory. The sole
reviewed pure query declaration file is vendored exactly in
`vendor/runtime/src/frozen_queries.rs`; see `vendor/PROVENANCE.md` for source
original path and hash. The two mirrored public graph inputs are
compared byte-for-byte to the originals before the exporter is run. All
Lean source and generated transcript files are unchanged by this packaging
adjustment. No private framework installation is needed for either replay.
