# Model 11 | A finite calculus of layer-support expression

This standalone certificate concerns **prospective controlled evaluation**
of earlier GG-trained and LL-trained frozen states. It proves exact
geometry, scoped causal semantics, and response algebra. It includes no
training or evaluation of a model, assigned data, checkpoints, receipts,
empirical estimates, authority, or model selection. Actual graph/query
registry bindings and native numerical correctness remain separately
reviewable obligations; this certificate does not claim either.

## 1. Two masks, two ordered layers, one ring

Let the token domain be the eight-site cyclic group. `Site = Fin 8` and
`lag(i,j) = (j+8−i) mod 8`. Matrix rows are receiving queries, columns are
sending keys. G admits every offset; L admits `{0,1,2,6,7}` (radius two).
`Schedule` is ordered in **execution order**, so GL means layer 1 G,
layer 2 L. `Support` used for *training source* in the finite SCM means
original homogeneous GG or LL, not any newly trained hybrid.

The proof enumerates every query/key pair in the finite group, independently
of the trainer. There are 128, 104, 104, 80 admissible pairs per head over
both layers for GG, GL, LG, LL respectively. Write G for the all-ones
8×8 support matrix, W for the circular local support matrix, and I for
the identity. Products compose right to left in source-to-target time:

| Schedule | Two attention edges: count by cyclic lag | Residual-coloured path count |
|---|---|---|
| GG | 8 everywhere | 10 everywhere, plus 1 at lag 0 |
| GL, LG | 5 everywhere | 8,7,7,6,6,6,7,7 |
| LL | 5,4,3,2,2,2,3,4 | 8,6,5,2,2,2,5,6 |

Thus WG = GW = 5G and every two-step attention pair is reachable in
**all four** schedules. The residual-coloured matrices `(I+W)(I+G)`
and `(I+G)(I+W)` are equal, as checked by exact finite enumeration.
Residual-coloured means a self-attention edge and a residual edge at the
same site are distinct routes. It does not conflate duplicate edges
under a Boolean union. These counts model the declared token graph,
not separate head paths, FFN channel maps, a flow measurement, or an
actual Jacobian. The first arrival for a nonself site is 1 under GG/GL;
under LG/LL it is 1 on local admitted offsets and 2 otherwise. The
explicit witness `i=0,j=3` has GL arrival 1 vs LG arrival 2.

The identities rule out final Boolean reach or nominal pair count as
an explanation that *distinguishes GL from LG*. They do not predict
which architecture learns better. Content-dependent QK, score
normalization, feature maps, residuals, pointwise nonlinearities,
layer-specific weights and gradient products can differ despite equal
support-path counts. No theorem equates GL and LG functions.

## 2. A fixed representative and mask extensionality

The stored effective bias field is indexed by layer and ring lag; each
head is an independent instantiation of the exact theorem. Define
`admittedMean(b) = (b0+b1+b2+b6+b7)/5` and the layerwise anchored shift
`κ = admittedMean(b_current) − admittedMean(b_initial)`. For a trained-LL
state and anchor policy, add κ to dormant offsets 3,4,5 only. All active
coordinates are unchanged. GG-source and native policies are identity.
At zero shift with the same initial field, the mathematical completed
field equals the original. Other tensors are immutable by premise.

`fullField` forms the single completed field *independently of the
subsequent mask*. `selectiveField` reads that field for each reopened
G layer and the native field for L; this is not a different anchor
parameter law for each operator. `restrict` maps admitted coordinates
to `some value`, denied ones to `none`, not an invented zero bias.
`mask_extensionality` proves exact equality of restricted fields if the
admitted entries agree. `selectively_reopened_extensionality` proves
this for every ordered schedule and layer. `selective_forward_equal`
composes two arbitrary deterministic layer functions taking their
restricted bias fields. It proves equality of full-field versus
selective application even when the first-layer output is consumed by
the second; it does not reuse an earlier layer's obsolete tape.
`closed_anchor_equal` proves LL evaluation ignores the dormant overlay.

This is an explicit extensional evaluator premise, not a proof of the
native implementation or IEEE-754 equivalence. Native correctness must
verify mask-before-bias read, denied slots, exact t0 zero-shift handling,
named parameters and moments, same complete state/panel and ordered
binary64 drift sum with no reassociation. The intended anchor modifies
only those effective coordinates already defined by the declared policy.

## 3. Finite intervention semantics and the evidence boundary

The matched block B has six equally weighted units. Weight and block
uniqueness/nonnegative/normalization are typed premises. Let Γ denote
fixed context, T the assigned original source schedule, Z the assigned
chart, k the checkpoint clock, E the ordered evaluation mask pair, p the
representative policy, S the complete frozen readout-relevant state,
and X the unchanged ordered panel. The deterministic structural profile is

\[
S=f_S(\Gamma,B,T,Z,k),\quad X=f_X(\Gamma,B),\quad
F=f_F(\Gamma,S,p),\quad C=f_C(\Gamma,F,E,X,Z).
\]

`SCM.readout` is a scoped deterministic function of Γ,S,(E,p),X,Z. The
`FixedRepresentative` factorization explicitly requires F independent of
E, so its function can instantiate that readout. The numerical source
projection must contain all necessary state/provenance; it is not the
single coefficient C. Under these assumptions the `solve` intervention
is a finite hard assignment; `downstream_state_panel_invariance` proves
changing E or p cannot change S or X. `solveFixed` does hard surgery on
the entire frozen state; `fixed_state_action_deletion` shows that after
this surgery T can be deleted from the downstream expression. This is
Rule-3-style structural substitution under the written graph semantics,
not conditioning observationally on state nor a natural mediation claim.

`finite_g_formula` integrates the deterministic state/panel delta kernels
against the shared block law. For any statistic h and fixed block
evidence eligibility I(B),

\[
\sum_b w_b I(b)\sum_s 1[s=f_S(b,t,z,k)]
\sum_x 1[x=f_X(b)] h(c(s,e,p,x,z))
=\sum_b w_b I(b)h(C_{b,t,z,e,p,k}).
\]

Enumerated S/X supports must be duplicate-free and contain each actual
supported value. No independence of S and X is assumed; both share B.
Conditional normalization requires nonzero evidence mass, otherwise the
result is explicitly absent. The unconditioned mass is 1. The proof does
not supply new source states for hybrid training T, transport to a new
population, selective dropping of failures, a calibrated uncertainty
model or observational ID/IDC completeness. All readout tables below
refer to the same declared finite units and chart/clock/metric.

## 4. Controlled response algebra, not a unique path decomposition

Each `Cells` table indexes **evaluation** GG, GL, LG, LL at fixed T,p,Z,k,b.
The two conditional support closures at fixed other layer are

\[
a_{1|2=G}=c_{LG}-c_{GG},\quad a_{1|2=L}=c_{LL}-c_{GL},\qquad
a_{2|1=G}=c_{GL}-c_{GG},\quad a_{2|1=L}=c_{LL}-c_{LG}.
\]

Let `A1,A2` be the half-sum of their two corresponding conditional
closures, `V=c_LL−c_GG`, `D=c_LG−c_GL`, and
`K=(c_LL−c_LG)−(c_GL−c_GG)`.
Lean proves A1+A2=V, A1−A2=D, K equals both conditional closure differences,
and each conditional effect reconstructs from A and ±K/2.
The equal order weights are a declared symmetric two-player allocation
(the two-factor Shapley average); they do not represent a sampled
sequence of physical interventions or uniquely identify a biological
mechanism.

Comparing trained LL (`l`) with trained GG (`g`) at their own frozen
states under a common policy (GG anchor is native identity), let
`J_l=A_l(l)−A_l(g)` for layer l, `J=V(l)−V(g)`,
`DJ=D(l)−D(g)`, `MK=K(l)−K(g)`. Lean proves

\[
J_1+J_2=J,\qquad J_1-J_2=D_J,\qquad
J_1=(J+D_J)/2,\quad J_2=(J-D_J)/2.
\]

It also proves that `M_K` is the difference of the two training
moderations of conditional closure under opposite other-layer settings.
The finite matched expectation respects these identities. The graph
registry's actual operands and native readout names must be independently
bound later; this theorem does not certify their present implementation.

For an LL-trained native table n and anchored table a, let
`H_E=a_E−n_E`. Under the closed evaluator parity premise a_LL=n_LL,
`anchor_sensitivity` checks all five identities:

\[
J^a-J^n=-H_{GG},\quad D_J^a-D_J^n=H_{LG}-H_{GL},\quad
M_K^a-M_K^n=H_{GG}-H_{LG}-H_{GL},
\]
\[
J_1^a-J_1^n=(H_{LG}-H_{GL}-H_{GG})/2,\quad
J_2^a-J_2^n=(H_{GL}-H_{LG}-H_{GG})/2.
\]

These are exact rational identities, also valid over real fields. A
binary64 recorder must use the declared order: H=anchor−native;
D=LG−GL; K=(LL−LG)−(GL−GG); DJ=D_L−D_G; MK=K_L−K_G;
A1=.5*((LG−GG)+(LL−GL)), A2=.5*((GL−GG)+(LL−LG)); then J_l=A_l,L−A_l,G.
Do not require associative reordering to agree bitwise; independently
predeclare a rounding tolerance for reconstructing rational identities
from native floats, without weakening historical bitwise parity guards.

## 5. What old evidence cannot identify

Holding `GG,LL` fixed, vary the mixed cells `(GL,LG)` by `(-u,+u)`.
`independent_order_variation` proves D increases by 2u while K and V are
unchanged. Vary them by `(+v,+v)` instead: K decreases by 2v while D,V
are unchanged. Both axes preserve the previous aggregate J. Keeping
the entire native table fixed, the same transformations on anchored
mixed cells preserve both H_GG and H_LL, yet vary DJ or MK separately.
Consequently a small full-opening anchor change does not constrain the
magnitudes or cancellation of H_GL,H_LG. An individual mixed cell
cannot generally recover both independent directions. With a fixed GL
cell, changing LG varies both D and K; the second mixed cell is needed.

The explicit bounded rational counterexample uses synthetic values in
[0,1]. It fixes the original training-source endpoints and full-anchor
H_GG, retains H_LL=0 and the same native cells, and independently changes
DJ or MK. `no_diagonal_DJ` and `no_diagonal_MK` rule out a universally
correct estimator taking only the six prior diagonal entries in this
finite table class. `toySCM` realizes these tables as deterministic
structural models with the same historical clock-zero outputs and
unchanged native branch. This is a counterexample in the declared
response-model class, not a claim that arbitrary tables can be generated
by the exact native Transformer. No empirical data are used.

At t0 the actual comparison requires same-source-state relevant field
and same ordered panel, and fixed evaluator schedule across original
training T, plus exact zero anchor shift. `fixed_schedule_equal_field`
and `model_initial_same_operator` express these assumptions and
`initial_moderation_zero` gives J,J1,J2,DJ,MK and every H=0. The toy
initial model has GL≠LG, demonstrating why t0 does not imply equality
between masks. Same-chart target-dependent readouts may be matched;
different teacher charts may have different losses even with the same
predictions. Neither A nor K is necessarily zero at t0.

## 6. Reproduction and checked scope

Run `LEAN=/path/to/lean ./verify_pinned.sh` from this directory. The
script elaborates the three independent Lean modules and a fail-closed
transitive axiom audit in a fresh temporary directory. The Bazel
`//:certificate` target is separately pinned using rules_lean 0.7.0,
Lean 4.32.2 and Bazel 9.3.2. No Rust/runtime, graph registry or model data
are required. The exact graph/compiler binding and empirical results
are outside this standalone package. See VERIFICATION.md for actual gates.
