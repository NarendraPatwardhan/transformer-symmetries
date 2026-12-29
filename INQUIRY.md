# Causal discovery of symmetry-dependent inductive biases in Transformers

> **Public research mirror.** This historical snapshot includes transparent redactions of non-public framework identities and owner-only provenance. The private causal research framework and raw owner evidence are not part of this release. Historical owner acquisition and integration are intentionally disabled or unavailable. The observed scientific measurements, hypotheses and public numerical fixtures are preserved. Historical execution/validation claims describe the original scope, not an independent replay of the public mirror.

> Active prospective amendment: see §14, **model-led adaptive inquiry**.
> The original fixed factorial grid is now an optional comparison oracle,
> not the research protocol. No scientific factorial table has been approved
> or executed.
**Inquiry:** `transformer-symmetry`
**Status:** scientific design, provisional preregistration candidate; approved
research direction, not an authorized experimental run.
**Scientific instrument:** [Causal Autoresearch](../../SYSTEMS.md).
**Domain:** self-contained computational ML research, initially CPU, Rust,
Bazel, a small real Transformer trained from scratch. No project-external
trainer, Bolt, pre-trained model dependency or Python.

## 1. The question and why it matters

A Transformer does not possess a single useful inductive bias. Its
architectural information flow, positional representation, parameterization
and optimization may prefer different functions. Some of these preferences
are hard restrictions: a tokenwise permutation-equivariant network cannot
express an arbitrary position-specific mapping. Others are soft preferences
of a trainable family: an expressive network may learn symmetric functions
before it learns equally energetic, nonsymmetric functions. The latter is
an empirical question, not a consequence of the former.

The inquiry is whether we can **discover and verify causal mechanisms of
symmetry-dependent learnability**, rather than simply find a better
Transformer configuration. We will build a controlled continuum of
sequence-to-sequence target laws under progressively weaker spatial
symmetries, train deliberately different architectures on those laws, and
ask which interventions change the rates and modes of learning. We will
then make predictions about withheld combinations of architecture and task
properties and subject them to independently controlled new experiments.

Five concrete questions define the scope.

1. Does alignment between an architecture's enforced or preferred symmetry
   and that of the target improve statistical efficiency at comparable
   active parameter and compute budgets? In particular, is there an
   advantage after accounting for the analytically known approximation
   obstruction of the wrong hard symmetry?
2. When is breaking a symmetry unnecessary or harmful, and when is it
   essential? For partially symmetric tasks, does a controlled degree of
   *soft* symmetry breaking have a useful optimum in a fixed resource
   regime? This is distinct from the discrete mathematical symmetry
   group of the function.
3. How does a causal NoPE Transformer acquire positional information? Can
   information pathways, predecessor cardinality, anchor tokens, depth,
   variance shrinkage, embedding similarity and normalization be separated
   by interventions rather than inferred from probes alone?
4. Which changes in feedforward transformation, normalization, depth or
   optimization affect relative learning of target components **without
   changing the enforced spatial symmetry**?
5. Most importantly, can a causal scientist predict the effect of an
   as-yet-untried architecture × task intervention more accurately, or
   learn the answer using fewer resources, than matched random collection,
   factorial experimentation, black-box Bayesian optimization and the
   corresponding ledger-only/autoresearch policies?

An empirical result need not favor symmetry or causal autoresearch. A
correct theorem can coexist with poor finite-network training; a simpler
policy can beat a causal model on some outcomes. The positive scientific
contribution must survive independent prospective verification.

Out of scope for this first inquiry: claims about modern frontier LLM
scaling, universal architectural superiority, optimizer selection as a
standalone benchmark, or proving a trained finite numerical Transformer
correct in Lean. There is intentionally no GPU rental, training,
dataset acquisition or provider call authorized by this document.

## 2. Research foundations and novelty boundary

The central mathematical distinction is motivated by existing work,
not an assertion that symmetry in Transformers has been overlooked.

- **Attention and group actions.** Vaswani et al. [1] introduce the
  attention architecture with positional information. Romero and
  Cordonnier [2] explicitly construct equivariant attention using
  position encodings compatible with the group action, with evidence in
  vision. Lee et al.'s Set Transformer [3] is established prior art for
  designing attention for sets; it is not evidence that a set model is
  appropriate for ordered language. These justify the structural
  invariance calculations below.
- **Hard equivariance versus statistical preference.** Elesedy and
  Zaidi [4] establish a strict expected generalization benefit under
  specified equivariant linear-model assumptions. Chen, Dobriban and
  Lee [5] analyze group-averaging and augmentation under assumptions
  about the group and distribution. Neither supplies a finite-width
  Transformer sample-complexity theorem for our experiment.
- **Closest inspiration.** Lavie, Gur-Ari and Ringel [6] analyze
  Transformer inductive bias in a simplified infinitely wide GP
  regime. Their symmetric function prior can still assign support to
  nonsymmetric functions, and different modes can have different
  learnability. Their learning curves and scaling claims depend on the
  particular block, random distribution, likelihood and training-limit
  assumptions; a symmetric kernel is not an architecture whose every
  realization is equivariant. Their observation of partial permutation
  symmetry in WikiText also makes external sequence transfer meaningful.
  Our finite trained softmax networks, explicit target projections,
  random architecture assignments and prospective intervention forecasts
  are different scientific objects. Reproducing a qualitative trend is
  useful validation, not novelty on its own.
- **Positional information without a positional embedding.** Haviv et
  al. [7] report position information in causal language-model
  representations and conjecture a predecessor-count account.
  Chi et al. [8] provide a variance-shrinkage explanation with
  random as well as trained models. Zuo et al. [9] examine similarity
  among neighboring embeddings. Kazemnejad et al. [10] compare
  positional mechanisms on length generalization and provide a
  constructive position mechanism with causal attention and a suitable
  anchor. Constructibility is not evidence that SGD uses that mechanism.
  These alternatives motivate independent perturbations.
- **Scope of exactness.** Group-equivariant positional design in one
  domain does not establish empirical advantage in another. Recent
  work on circular positional encodings [11] compares several
  positional variants; even useful approximate or nonequivariant
  encodings matter as controls. Mechanistic interventions on activations
  additionally depend on the patching metric and corruption/donor
  distribution [12]. Weight-space gauge redundancies (head permutations,
  paired invertible changes of Q/K or V/O bases) preserve the same
  function rather than transform its input/output positions [13].
  They are distinct research questions, not our intervention.

The novelty criterion is **new, experimentally discriminated,
prospectively predictive causal knowledge** about a finite training family,
and whether this instrument helps acquire it efficiently. We make no
priority claim. Reassess the literature, including causal experiment design
and autonomous science, before any manuscript or public novelty statement.

## 3. Mathematical world: spatial symmetries with known target obstruction

### 3.1 Actions and three different kinds of invariance

Let a sequence have $n$ sites, indexed by $\mathbb Z_n$. The content
at site $i$ is a vector $x_i$; the output is a scalar or vector at
the **same** site. For a permutation $g$ with permutation matrix $P_g$,
$(P_g x)_i=x_{g^{-1}i}$. The action on a sequence-to-sequence function is

$$
T_g f(x)=P_g f(P_g^{-1}x).
$$

A function is $G$-equivariant when $T_g f=f$ for every $g\in G$,
equivalently $f(P_gx)=P_g f(x)$. Spatial labels in the architecture
are held fixed while content is moved. Simultaneously moving labels,
mask, graph and content is a different relabeling statement.

Distinguish:

- **Hard architecture equivariance:** a property of all parameter choices in
  a specified family under specified actions, input domain and operations.
- **Symmetric task:** the data law and target transform compatibly. A
  sequence-to-sequence output transforms with the input; scalar pooling
  would change the target and can erase direction-sensitive components.
- **Soft statistical/optimization bias:** the learning distribution
  can favor some functions within an expressive family. A symmetric
  initialization kernel or posterior mean does not make every trained
  function equivariant.

For this inquiry the main subgroup chain is
$S_n\supset C_n\supset\{e\}$: all permutations, cyclic rotations
(no absolute origin), and no required nontrivial spatial symmetry.
The dihedral subgroup $D_n$, where $S_n\supset D_n\supset C_n$,
is a useful diagnostic refinement distinguishing unsigned circular
distance from signed lag.

### 3.2 Exact Reynolds projections

Use a group-invariant input distribution $\mu$, initially independent,
centered, standardized content channels at all sites. Define

$$
\langle f,h\rangle=\mathbb E_\mu\frac1n\sum_{i=0}^{n-1}f_i(x)h_i(x),
\qquad \|f\|^2=\langle f,f\rangle.
$$

Because $\mu$ is invariant under the selected groups and the row action
preserves the output inner product, $T_g$ is unitary. Let

$$
R_G f=\frac{1}{|G|}\sum_{g\in G}T_g f.
$$

The average is self-adjoint (inversion permutes the group) and idempotent
(multiplication permutes each summand), so it is the orthogonal projection
onto the $G$-equivariant functions. If $H\subset G$, then
$R_HR_G=R_GR_H=R_G$. Nested increments are mutually orthogonal.
This is the mathematical tool for an independently checkable
representational lower bound.

### 3.3 A concrete family with known floor and nontrivial sequence relations

Take $n\ge5$; the proposed primary computational grid uses $n=8$.
At each position take two independent centered unit-variance channels
$u_i,v_i$. All sites are iid under the population reference. The use of
two channels separates ordered bilinear features:
$\mathbb E[u_i v_j u_k v_l]=\mathbf 1_{i=k}\mathbf 1_{j=l}$.
Define a deliberately anchored raw teacher
$r_i=\sqrt n\,\mathbf 1_{i=0}\,u_i v_{i+1}$ with cyclic indexing.
Its full population squared norm is one. Averaging gives

$$
\begin{aligned}
s_i=(R_{S_n}r)_i
 &= \frac{\sqrt n}{n(n-1)}u_i\sum_{j\ne i}v_j ,\\
d_i=(R_{D_n}r)_i
 &= \frac{1}{2\sqrt n}u_i(v_{i+1}+v_{i-1}),\\
c_i=(R_{C_n}r)_i
 &= \frac1{\sqrt n}u_i v_{i+1}.
\end{aligned}
$$

Here $s$ uses unordered global content, $d$ uses unoriented local
distance, $c$ uses orientation without absolute origin, and $r$
uses a particular origin. The mutually orthogonal increments
$s,d-s,c-d,r-c$ have population squared norms

$$
q=\left(\frac1{n(n-1)},\
 \frac1{2n}-\frac1{n(n-1)},\
 \frac1{2n},\ 1-\frac1n\right).
$$

For $n=6$, the exact rational values are
$(1/30,1/20,1/12,5/6)$. An independent finite oracle can enumerate all
$2^{12}=4096$ assignments of the two Rademacher channels and the group
actions. Unscaled rational coefficient matrices, projection identities
and squared norms can be checked exactly before algebraic square-root
normalization. A theorem about the rational/algebraic teacher is not a
claim that floating-point training arithmetic is exact.

The primary three-component target uses

$$
\begin{aligned}
h_S&=\frac{s}{\sqrt{q_S}},\\
h_C&=\frac{c-s}{\sqrt{1/n-q_S}},\\
(h_A)_i&=w_i u_i v_{i+1},
\end{aligned}
$$

where $w_i$ is a predetermined centered distinct weight vector with
$\frac1n\sum_iw_i^2=1$. For example,
$w_i=\sqrt{12/(n^2-1)}(i-(n-1)/2)$. The dense absolute component avoids
concentrating nearly all target energy at one token, as the anchored
increment $r-c$ would. It has $R_{C_n}h_A=0$. Include the normalized
anchor increment as a separate task-family robustness witness, not a
hidden change to the primary target. All primary modes have quadratic
degree and unit population norm, and are orthogonal; matching energy and
degree does not mean they have identical spatial support or approximation
complexity.

For mixture weights $a=(a_S,a_C,a_A)$ on the probability simplex, set

$$
y_a(x)=\sqrt{a_S}\,h_S(x)+\sqrt{a_C}\,h_C(x)+\sqrt{a_A}\,h_A(x).
$$

Then $\|y_a\|^2=1$, controlled by mode power rather than an arbitrary
change in target scale. The full-symmetry component is nontrivial global
interaction, the cyclic residual represents ordered relative information,
and the absolute component has position-dependent weights. Check actual
stabilizers for each teacher and special mixture; accidental symmetries
are possible. The $D_n$ decomposition is available if reflection versus
oriented distance becomes a discriminating hypothesis; it does not change
the three-component registration.

There is an exact non-equivariance witness, not a probe-based guess.
Write $f_C(x)_i=u_i\sum_j C_{ij}v_j$ for coefficient matrix $C$.
The teacher is equivariant under $g$ iff
$CP_g=P_g C$. If the difference matrix has a nonzero row, set $u_i=+1$
everywhere and choose $v_j$ as the signs of that row's entries (arbitrary
at zeros). The corresponding output difference has magnitude equal to
the sum of absolute nonzero entries. Positive invariance can be checked
on generators; strict stabilizer can be independently verified by
coefficient automorphisms or finite enumeration at small $n$.

An independently constructed complementary family will use different
ring lag $\ell$ (e.g. $\ell=3$ for $n=8$, coprime to $n$), reverse
orientation, distinct centered dense absolute profiles and a
prespecified richer product $\phi(u_i)\psi(v_j)$ with checked standardized
moments. A global absolute alternative $w_i h_S(x)$, and a one-channel
quadratic teacher with symmetric global sum, antisymmetric neighbors and
centered position coefficients, are robustness controls, not extra
degrees of freedom to tune after inspecting verification outcomes. Whole
task-generator families are withheld for verification. A fresh task with
changed labels requires retraining a new model: we predict *training
outcomes under interventions*, not magically transfer a frozen regression
function to a different target.

### 3.4 What is proved before any network trains

For every $G$-equivariant predictor $f_G$,

$$
\|f_G-y\|^2=\|f_G-R_Gy\|^2+\|(I-R_G)y\|^2.
$$

The second term is the exact population approximation obstruction for the
space of all equivariant functions. Our actual finite network can have a
larger minimum. For the primary teacher the group floors are

| enforced group | population token-MSE lower bound |
|---|---:|
| $S_n$ | $a_C+a_A$ |
| $C_n$ | $a_A$ |
| $\{e\}$ | $0$ |

Independent additive label noise would add its variance to every bound.
The reference teacher is noiseless. For a different symmetry or access
constraint (e.g. conjugate cyclic subgroup or restricted input set),
compute its projection independently; do not reuse the above floor
without the required group and distribution assumptions.

Do **not** call hard-symmetry failure on a nonsymmetric task a discovered
training law. It is an expected obstruction. A nontrivial finding must
concern finite learnability, sample/compute efficiency, learning trajectories,
or a manipulable mechanism beyond this bound. Report raw risk and risk
minus a valid group floor, with its scope; do not clip a negative finite
sample estimate of excess risk or silently declare exact representability.
Use an unrestricted arm with an actual positional-value route, and test
compatible targets and matched soft architectures where no
symmetry-imposed floor distinguishes them.

### 3.5 Readouts of learned function, not just final aggregate error

For a frozen predictor define $b_j=\langle f,h_j\rangle$ under the
population reference. The error decomposes as

$$
\|f-y_a\|^2=\sum_j(b_j-\sqrt{a_j})^2+
\left\|f-\sum_j b_jh_j\right\|^2 .
$$

These are exact template-direction coefficients and residual, not a
complete decomposition of every irreducible representation. The broader
equivariant/non-equivariant split using $R_G$ is a separate quantity.
Evaluate both where feasible. At finite independent evaluation draws,
record the empirical Gram matrix and uncertainty; a Monte Carlo group
average is not an exact projector. Population normalization does not
make every finite evaluation sample perfectly orthogonal. Report
absolute equivariance defect and normalized defect when denominator is
nonzero. A constant/zero predictor can have zero defect and bad accuracy.

One nontrivial preregistration hypothesis, inspired by [6], is earlier
learning of highly symmetric components within an unrestricted family
at equal energy and before saturation. Measure the sign/rank of component
learning time and curve interactions. Null, reversed or context-dependent
ordering is admissible. Frozen-initialization empirical NNGP/NTK
Rayleigh quotients $\langle h_j,Kh_j\rangle$ can be useful diagnostics
using independent initialization and input draws; do not call these
particular modes kernel eigenfunctions, or identify their role as
causal mediators, without additional evidence.

## 4. The architecture intervention, rather than a collection of model names

### 4.1 A common actual trainable Transformer

Our proposed reference is a small stack of shared token embeddings (linear
input projection for real-valued teachers), multi-head scaled dot-product
softmax attention, residuals, tokenwise normalization, positionwise shared
MLP, and a shared per-site scalar regression head. The primary experiment
uses full bidirectional visibility, no special BOS, no token-specific
head and only the explicitly controlled positional route. Dropout is off
in the reference to avoid stochastic realization ambiguities. Learn all
weights from scratch using handwritten forward and analytic backward
passes. No pretrained source or autograd runtime is required.

For head $h$ the logits are

$$
S_h=Q_hK_h^\top/\sqrt{d_h}+B_h+M_h,\quad
A_h=\operatorname{rowsoftmax}(S_h),\quad H_h=A_hV_h.
$$

Here $M$ is the admitted visibility mask, and $B$ is the deliberately
varied positional logit mechanism. There is also a separately controlled
position-value input $E$ added to the shared content embedding.
In the exact structural argument, shared row operations commute with $P_g$,
$Q(P_gx)=P_gQ(x)$ and similarly for K,V where $P_gE=E$.
If $P_gBP_g^\top=B$ and the mask is invariant as well, then

$$
\operatorname{rowsoftmax}(P_gS_hP_g^\top)
=P_g\operatorname{rowsoftmax}(S_h)P_g^\top,
$$

so $H_h(P_gx)=P_gH_h(x)$. Shared output projections, per-token
normalization, shared positionwise FFN, and residual composition
preserve this equality. This proves an enforced subgroup of the
abstract network in real arithmetic under its stated operations; it
does not prove finite numerical execution exactly commutes, nor that
every parameter choice has exactly that stabilizer. The bias/mask
matrix stabilizer may be smaller than the accidental function
stabilizer. Distinguish tests of the structural matrix from tests of
the trained function.

### 4.2 Minimal causal intervention menu

The reproducible architecture family varies positional inductive bias
while preserving the content and output contract.

| Regime | Attention bias parameterization | Guaranteed spatial group with full mask and compatible E |
|---|---|---|
| no PE | $B=0$, $E=0$, shared tokens | $S_n$ |
| set-compatible | shared diagonal/off-diagonal values | $S_n$ |
| ring-compatible | $B_{ij}=b_{(j-i)\bmod n}$ | $C_n$ |
| conjugate ring | $B_{ij}=b_{(\pi(j)-\pi(i))\bmod n}$, fixed $\pi$ chosen outside the relevant normalizer | $\pi^{-1}C_n\pi$, not generally the task ring |
| unrestricted | general pair-bias matrix plus distinct permitted origin-position value rows | no required nontrivial group |
| diagnostic dihedral | bias depending on unsigned circular distance | $D_n$ |

The two ring arms have identical table shape, number of active learned
parameters, edge-category frequencies and dense computation. The
conjugation is **not** a generic identity group, and it is not an input
relabeling performed on the teacher or evaluator. Select and freeze an
explicit $\pi$ whose colored relation has a different stabilizer with
respect to the true spatial labels; characterize its projection floor
using the independent oracle. A generic bias matrix's actual stabilizer
can be larger if values coincide. Use the same frozen relation across
layers unless the experimental treatment explicitly changes it.

**Critical capacity control.** If the only positional route is a logit
bias, homogeneous content rows remain homogeneous throughout normalized
attention, shared FFNs and normalization, even in a completely
unrestricted logit-bias matrix: the weighted average of identical
values is the identical value. The absolute teacher can distinguish
positions on such inputs. A bias-only unrestricted arm is therefore
not an all-component-capable reference merely because its enforced
group is trivial. On a continuous content law exact homogeneity has
measure zero, but near-homogeneous cases remain informative.

Use a projected value-position table
$E^{(G)}=|G|^{-1}\sum_{g\in G}P_g E$ along with
$B^{(G)}=|G|^{-1}\sum_{g\in G}P_g BP_g^\top$ in a joint positional
restriction family. Transitive groups force constant position rows;
the unrestricted arm permits distinct origin labels. This changes
the joint positional package and its effective degrees of freedom,
not just a mathematical group name. The exact-capacity witness is an
independent small-task fit/overfit check of the actual unrestricted
architecture, and a comparison of bias-only versus bias-plus-value
route. An architecture that cannot fit a component under even the
development diagnostic cannot serve as an all-component-expressive
comparator. This still does not prove universal representability.

A hard mismatched architecture may be unable to express the target.
For a **non-tautological equal-capacity contrast**, add the same
unconstrained positional-value route to both aligned and conjugate ring
arms, so neither has an imposed nontrivial group and their target has
no symmetry-imposed obstruction. Compare the preference conferred by
the extra relation, at matched table shape, active parameter count and
dense compute; distinguish a fit witness from an expressivity theorem.

Projected raw tensors can hold nominal parameter count fixed but reduce
effective degrees of freedom. Projecting iid noise onto a large orbit
initially changes its amplitude; orbit sum versus mean changes gradient
metric, and AdamW is not invariant to parameterization. The reference
starts both positional tensors at zero, with matched content initialization,
so paired arms begin with the same forward function; only admitted
subsequent updates differ. Use a documented common ambient projection
or an orthonormal orbit basis, for example $1_O/\sqrt{|O|}$, and explicit
optimizer metric. Separate nonzero-initialization matched-scale and
optimizer-metric sensitivity if needed. Report actual raw and effective
degrees of freedom, along with matched widths/costs. We cannot keep
arbitrary function classes identical while changing a hard symmetry.
Use exact matched relations, shared unrestricted routes, active parameter
and compute sensitivity, and within-architecture perturbations.

For fixed parameterless encodings (sinusoid, relative bias, RoPE) record
the exact positions, frequencies and mask. Finite-line relative distance
is not automatically invariant under cyclic wraparound. Standard
arbitrary RoPE frequencies need not preserve a finite cyclic action;
a truly periodic rotary construction requires compatible frequencies
and a proof of the particular representation. Learned absolute
embeddings change count and active routes; they are named treatments,
not silently replaced with a supposedly equivalent bias.

### 4.3 Soft symmetry, separate from hard constraints

Within the same unrestricted architecture, a soft penalty provides an
independent causal intervention with constant parameter shapes:

$$
\mathcal L_\lambda(f)=\|f-y\|^2+
\lambda\,\mathbb E_{g\sim\mathrm{Unif}(G),x\sim\mu}
\|f(P_gx)-P_g f(x)\|^2 .
$$

By unitarity, the penalty without $\lambda$ equals
$2\|(I-R_G)f\|^2$. Over the entire Hilbert function space,

$$
\begin{aligned}
f_\lambda^*&=R_Gy+\frac{1}{1+2\lambda}(I-R_G)y,\\
\|f_\lambda^*-y\|^2&=
 \left(\frac{2\lambda}{1+2\lambda}\right)^2
 \|(I-R_G)y\|^2 .
\end{aligned}
$$

These are population risk/penalty identities, not performance predictions
for finite architecture/SGD. They supply a mechanistic control:
vary $\lambda$ while the model and supervised task stay fixed, using
the same input-orbit forwards even in the $\lambda=0$ control
(cost counted). If a transformed example is supervised, regenerate its
true target; forcing the original permuted label on a nonsymmetric
teacher changes the scientific question. For an unrestricted trained
network, a post-hoc group projection $R_G f$ at evaluation provides
a second control with the same exact group floor. Compare a hard-constrained
trained network to this projected prediction, recording the extra
evaluation cost and Monte Carlo uncertainty when the full group cannot
be enumerated.

A further distinct intervention initializes an unconstrained
$B$ with a different scale of its symmetry-breaking component,
then trains all parameters with the same optimizer. Persistent
multiplication $B=R_GB+\kappa(I-R_G)B$ changes gradient conditioning
as well as function magnitude, and for generic $\kappa>0$ the
enforced group may be unchanged. Do not confuse initialization-scale,
regularization, persistent reparameterization and hard group membership.
A staged untying schedule is a separately defined treatment at matched
total resource, not a magical extra degree of symmetry.

### 4.4 Depth, feedforward and normalization do not automatically change the group

Under the shared operations assumed above, replacing a shared pointwise
FFN (GELU, ReLU, SwiGLU), normalization (per-site LayerNorm/RMSNorm,
pre- vs post-placement) or number of layers does not change the enforced
group. These are valuable interventions on trainability and information
flow. Compare fixed-width total effects and a separate resource-matched
family; do not mistake the depth intervention for an equal-parameter or
equal-FLOP contrast. For a two-matrix GELU FFN of inner size $m$,
matrix weights are $2dm$; a three-matrix gated SwiGLU of inner size
$m'$ has $3dm'$, so choose/check nearby integer widths with
$m'\approx2m/3$, count biases and norm parameters, and disclose
the residual size/compute differences. Tokenwise operations, including
normalization's affine parameters, remain shared. Hold dropout, residual
order, optimizer and loss definition fixed within each contrast unless
one is the named treatment.

## 5. Causal NoPE: a second mechanism study with matched final access

A triangular causal mask generally has trivial permutation automorphism
group. It also **removes permitted information** from intermediate
positions. Comparing a bidirectional model solving a cyclic teacher
to a causal model solving the same per-position teacher is not a clean
symmetry test: for $y_i=u_i v_{i+1}$ with iid inputs, a predictor using
only positions $\le i$ has irreducible population conditional-variance
risk one at $i<n-1$, zero at the last wraparound site, hence
$(n-1)/n$ access floor. This is an independently computable information
obstruction, not the group obstruction. Never interpret it as an
architectural positional bias.

Use a separately registered **terminal query task**: N data tokens
and a designated final readout token; it sees all N data tokens in
every arm, and is never visible to the data tokens. Target the same
prefix-computable scalar, such as a designated first/last value or a
controlled weighted/pairwise order-dependent statistic. Invariant
statistics provide matched negative targets. Vary data-to-data visibility
(full vs causal vs reversed vs independently per-example
permutation-conjugated causal) while holding terminal input access,
loss, data, head and positional channel fixed. A per-example independent
permutation is used consistently across that example's layers and
preserves degree/path statistics of the causal graph while breaking
association with true order. A *fixed* scrambled mask is not a
position-information negative control, because it defines another
consistent ranking. A terminal query guarantees common direct access,
not identical intermediate information paths; path differences are a
mechanism of the assigned mask. A separate prefix-only seq-to-seq task
is possible with targets $u_i\sum_{j\le i}v_j/\sqrt{i+1}$,
but it is never combined with the ring experiment as an equal-information
comparison.

Hypotheses and discriminating interventions:

| Candidate explanation | Prospective intervention and necessary controls |
|---|---|
| H-count: a mask rank is recoverable from a unique reachable anchor. | Add/remove/relocate a constant BOS-like anchor (not containing label information); compare forward/reverse and per-example conjugated masks, explicit rank cue rescue. A possible uniform-attention contribution of an anchor is $1/k$ for $k$ accessible tokens; this is a constructive signal, not proof the trained network uses it. |
| H-variance: varying predecessor count changes variance of aggregate features. | In a simple independent zero-mean value average, $\operatorname{Var}[\bar V_k]=\sigma^2/k$. Measure layerwise residual/attention-output variance in frozen random as well as trained models; vary data distribution or controlled aggregation scale and normalization, match sham interventions and report if scale equalization itself conveys rank. Softmax weights, correlated activations and residuals make the simple law only a control. |
| H-adjacency: shared prefix paths induce near-neighbor representation similarity. | Measure similarity as a function of graph distance and absolute position with matched content; use reversed/permuted graphs, random initialization and depth controls. Distinguish a path-based signal from a monotonic variance or anchor signal. |
| H-null/alternative: rank is decodable yet not used, or a proposed cue is insufficient. | Homogeneous equal-token no-anchor control: normalized average of identical values cannot reveal cardinality in the shared NoPE stack; rank probe should not outperform its honest baselines. Explicit position cue rescue, and fixed-norm random subspace and identity shams. Failure of an intervention can contradict a particular mechanism without disproving all implicit position mechanisms. |

A frozen probe learns rank on disjoint content/orbits and is evaluated
on independent orbits and withheld lengths. Include random-label
and content-only baselines; fit probe parameters using no verification
labels. High probe accuracy, attention similarity and variance are
observed **proxies** of a potentially latent mechanism, not independently
randomized causal causes of task success. Frozen post-training
interventions may interchange rank-decoding components of activations
using same-token matched donors across orbits, or ablate a candidate
subspace. Include same-rank donor, identity/sham, random
equal-dimension/norm subspace, and alternative content controls. Compare
order-sensitive and invariant targets. A verified patch effect is the
effect of a named intervention on a trained computation, not a natural
indirect-effect identification or proof of sole reliance on that position
signal. Component basis choice, off-manifold donor distributions, probe
fitting and intervention failure remain explicit.

## 6. Training, measurement and resource definitions (candidate settings)

### 6.1 Native implementation contract

Prefer Rust for the first native CPU workload because the existing
Bazel toolchain, typed contracts and content-addressed runtime are in
Rust. Use contiguous simple arrays, explicit shape/stride checks and
handwritten matrix products/analytical gradients. C kernels may be
admitted later after matched correctness and actual profiling, not
because faster hardware is assumed. The reference is a fully trainable
Transformer, not a neural-network surrogate or regression-only
counterexample. No tensor framework, Python, borrowed training repo,
or generic autograd graph. An independent f64 small-shape oracle and a
deterministic f32 main execution profile are proposed; f64 reference
checks do not require training in f64. The precise numerical profile,
random generator, arithmetic flags, math library, hardware/build and
tolerances are registered and tested before any experiment. Cross-device
byte identity is not assumed.

An initial candidate operating point, to calibrate on public development
configurations before final registration, is:

| dimension | candidate |
|---|---|
| sequence | $n=8$, two channels, shared scalar head |
| model | width 32, four heads of 8, two blocks, FFN inner width 64 |
| normalization | shared pre-norm baseline (variants named separately) |
| optimizer | AdamW with explicitly defined moment, epsilon and decay conventions |
| batch | 32 sequences; separate unique examples, view count and repetitions |
| horizon | 128 updates, at most 4096 fresh base examples in reference run-equivalent; checkpoints at 0, 256, 1024, 4096 examples |
| precision | deterministic CPU f32, scalar f64 independent oracle |
| tuning | shared schedule and small prespecified LR menu on development cells only |
| losses | per-site MSE, analytic gradients; numerical nonfinite checks |

A two-layer width-32 stack has order $16{,}000$ Transformer matrix
parameters before embedding, normalization, biases, head and positional
route. Dense attention projection and MLP arithmetic is intentionally
straightforward. A rough leading multiply-add estimate for one forward is

$$
2BTK(4d^2+2dm)+4BK T^2d,
$$

where $B$ is batch size, $T$ sequence length, $K$ block count,
$d$ width, $m$ FFN width; the second term is the attention score
and value products. It excludes normalization, softmax, embedding/head,
optimizer and backward operations; the actual work accounting specifies
each operation and records the backend. Backpropagation and evaluation
add substantial work. Estimate is not measured throughput and must not
be used to promise how many runs the machine can finish. Fix dense
implementation and measured caps before comparing full/causal mask
compute; skipping masked operations is a separate execution profile.
Do not charge a theoretical sparse operation count when the kernel
actually computes the dense matrix.

Training uses stable softmax, explicit max subtraction, finite loss and
gradient validation, defined norm epsilon, optimizer state and weight
decay order, deterministic reduction order and no accidental RNG reuse.
Use seeded reproducible streams with separate domain labels for named
weight tensors, data/orbits, assignment, batch order and other
stochastic operations. Match named parameters across same-shape
treatments rather than relying on accidental order of RNG consumption.
Checkpoint identity includes exact parameters, optimizer state, step,
data cursor, configuration, numerical profile and stream identities.
The complete scalar/vector metrics and rejected/failed runs are stored,
not merely a "best loss".

### 6.2 Data laws and held-out orbits

For the primary training family, propose independent standardized
integer-grid channels $u,v$ with 16 equally likely levels
$\{-15,-13,\ldots,15\}/\sqrt{85}$. This keeps the mathematical moments
exact (centered, variance one), makes a vast combinatorial input
population even for $n=8$, and supplies stable pre-normalization
codes for dataset identity. The independent small oracle uses
Rademacher channels and exact rational second moments. It is a theorem/
implementation calibration, **not** the held-out generalization dataset.

Before sampling development data and verification panels, freeze
digest-based partitions of the full $S_n$ orbit key (sorted multiset
of paired unnormalized channel codes). Every content permutation stays
in the same partition. The independently owned evaluator keeps validation
and sealed test orbit IDs/seeds distinct from training. Record independent
base orbit counts, transformed views, unique examples, repeated batches
and processed tokens. Do not treat thousands of permuted views of one
orbit as thousands of independent training examples. Task-dependent
augmentation must transform the true target, not impose a desired
symmetry on the labels.

The population reference is iid and exactly group-invariant; hashing a
finite orbit subset yields a different conditional but still
group-invariant law, and target component powers can differ.
For an exhaustive small oracle compute the finite-law floors exactly
by enumeration; for larger panels estimate the residual projection
energy under the stated test law using independent orbit draws with
uncertainty. Rotation-balanced evaluation or independently sampled group
actions can improve precision; never declare Monte Carlo projection
exact or force an empirical lower bound by discarding finite-sample
deviations. Evaluate on new contents/orbits, withheld teacher families
and, only where the target/model positional definitions extend
consistently, withheld lengths. Calibration and final confirmation panels
must remain separate.

### 6.3 Independent evaluator and scientific metrics

The evaluator, rather than the trainer or proposing agent, computes
all scored predictions from captured frozen parameter checkpoints and
independently generated panels. It owns target formulas, group/orbit
projections, held-out data, loss aggregation, thresholds and scoring
version. No score supplied by a proposed trainer is authoritative.
The trainer may see its permitted training generator and development
metrics but cannot choose a held-out seed, modify a target formula,
inspect sealed outcomes, redefine the success criterion or grant
execution.

Per independent training run, preserve:

- immutable assigned architecture, data distribution/teacher/mixture,
  optimizer, initialization/batch protocol and resource schedule;
- raw train and independent evaluation losses, total token-MSE,
  valid group/access lower bound and signed measured excess where
  meaningful, mode coefficients/errors and residual;
- forward equivariance error under independently sampled actions,
  readout evidence, optional frozen-layer diagnostics (separate
  measurement contracts);
- actual checkpoint/timestep identity, unique base examples/orbits,
  views, tokens, updates, declared active/raw parameter counts,
  operation accounting, actual elapsed time, numerical failures,
  measured memory/resource limits when available;
- prospective predicted distributions and discrepancy, never treating
  a failed or incomplete run as a high or low measured loss without
  a preregistered composite estimand.

The primary efficiency response is seed-level risk at the registered
token/unique-example horizon, plus agreed trapezoidal area under the
learning curve over a fixed log-budget grid (omit the undefined log at
zero and report it separately). Both raw and excess-risk curves matter.
Separate component errors and symmetry-violation measurements are
secondary responses. Time to a preregistered useful risk threshold is
a censored outcome if the threshold is not reached at budget exhaustion;
do not select a convenient crossing or ignore failed/unreached runs.
Fixed processed-token, fixed unique-example, fixed update, fixed-FLOP
and fixed elapsed-time experiments answer different estimands. Do not
call lower wall time improved statistical efficiency, or condition on
realized throughput when estimating the total fixed-time effect.

## 7. A causal study of training, not a causal graph of attention weights

### 7.1 Units, assignment and training-level SCM

Our unit of analysis is an independently drawn **training seed block**
under a specified task and resource protocol. Within a block we may
train multiple named configurations with matched content batches,
evaluation panels and the same underlying named random streams.
This deliberately pairs outcomes; it does not create independent
observations for each token, head, timestep, checkpoint or treatment.
The population is a declared distribution of seeds, input laws,
generator families and implementation/hardware contexts. Inference
is conditional on which of those are fixed versus sampled.

At the training level, propose the following initial causal structure
(the richer learned mechanism graph remains an inquiry hypothesis):

    independent seed block U
        ├──> train data / batch order D ─────────┐
        ├──> named initialization I ───────────┤
        └──> independent evaluation panel V ──┼────────────────┐
    task assignment T ──> teacher and mixture ─┤                │
    architecture assignment A ──> group, routes, visibility ─┤ │
        └──> parameter shapes, computational work ─┐          │ │
    optimizer/schedule O ─────────────────────────┴──> training trajectory Θ
    fixed budget B ──────────────────────────────────> horizon / actual cost
                                                              │
                                                   frozen predictor fΘ
                                                     │        │
                                                     │        └──> probes Z
                                                     └──> independent risk Y
    hardware/order context C ──> numerical/elapsed/failure status R
    A,O,D,B,Θ ─────────────────> actual cost / R
    R ──> availability/missingness of Y

In an adaptive episode, observed history $H_t$ and independently
registered resource/authority constraints feed the policy that chooses
the next assigned configuration. Reveal of an outcome enters
$H_{t+1}$ only after actual capture and validation. The history is not
a cause of already recorded outcomes. Conditional assignment probabilities
and feasibility must be retained for adaptive estimation.

This graph is about an intervention on the **training procedure** and
its outcome. It is not the graph of token dependencies in a Transformer,
nor is a high attention weight itself a causal effect. Internals
(structural routes, activations, norm, gradient or attention variance)
are possible mediators/proxies; prior mechanism hypotheses must turn them
into explicit interventions with observable predictions before claiming
a causal explanation. A runtime failure or missing readout is an
outcome of a different operation, not a value of validation risk.

Randomize admissible configuration assignment and run order under the
registered design. Pair named random streams and data panels where
comparisons require common noise. Randomize scheduling in hardware/time
blocks, record actual hardware and software identity; freeze the
optimizer/tuning policy. Do not select only stable seeds after the fact.
For distinct blocks use independently sampled data/init/evaluation
streams (or explicitly condition the inference on a common fixed
evaluation panel and account for panel uncertainty separately).

### 7.2 Estimands

Let $Y(A,T,B,U)$ be seed-level measured population-approximating MSE
under the named actual training implementation, task information law,
fixed resource horizon and independent evaluator. Lower is better.
Write expected causal risks over the registered seed population:

$$
R(A,T,B)=\mathbb E_U[Y\mid do(A),do(T),do(B)] .
$$

Treat assignment of configuration as a jointly specified intervention,
not as independent choices among impossible component combinations.

1. **Primary alignment effect:** for hard ring or common unrestricted
   route $p$, matched task $t$ and resource horizon $b$,

   $$
   \Delta_p(t,b)=R(A_{\mathrm{conjugate},p},t,b)
        -R(A_{\mathrm{aligned},p},t,b).
   $$

   Positive means the aligned relation performs better. The primary
   confirmatory contrast is the *common unrestricted route* on a
   cyclic-compatible teacher at the registered common sample horizon,
   with matched relation size and actual compute. Test whether the
   advantage is practically meaningful rather than a mechanically
   excluded target of the wrong hard subgroup. The hard comparison
   is retained for theoretical calibration and excess-risk analysis.

2. **Symmetry × task interaction:** compare $\Delta_p$ between
   preregistered compatible and mixed absolute teacher settings,
   and between pure permutation and pure cyclic teachers. Report
   difference-of-differences and the known group obstruction for each
   arm, separately for total risk and excess over the relevant
   theoretical floor. A positive interaction beyond the floor, or its
   absence, is a scientific finding within that training family.

3. **Soft constraint intervention:** compare
   $R(A_{\mathrm{unrestricted},\lambda_1},t,b)-
    R(A_{\mathrm{unrestricted},\lambda_0},t,b)$
   at fixed supervised target and counted orbit-pair compute.
   A dose optimum is judged on the registered discrete/continuous
   search domain, not claimed universal. Predict mode-specific changes
   using the soft projection calculation as an oracle, not as the
   empirical prediction.

4. **NoPE mechanism effect:** at matched terminal information,
   estimate the randomized effect of mask topology, anchor exposure,
   rank-cue rescue and specified depth/normalization interventions on
   order-sensitive risk relative to invariant risk and rank decodability.
   A subsequent activation intervention compares the readout of a
   fixed trained checkpoint under a specified patch versus sham.
   It is a different estimand from retraining, and a learned probe is
   not a randomized treatment.

5. **Depth, FFN, normalization and optimizer interactions:** intervene on
   one named package while the enforced spatial group is unchanged;
   report a fixed-width total effect and a separate matched-resource
   contrast. The scientifically interesting outcome includes the
   relative ordering of component learning curves and predicted
   responses to new combinations, not simply minimum loss.

The same definition extends to a prespecified log-budget AULC and
mode-specific errors under the evaluator law. Use one primary
confirmatory contrast and practical-effect threshold; review and freeze
a secondary contrast family with multiplicity handling or report it
as exploratory. The proposed minimum worthwhile effect for normalized
population-risk comparison is $0.05$ MSE, to be ratified before
confirmation; do not lower it after seeing the results.

### 7.3 Identification and uncertainty

In a balanced randomized comparison on the registered support, require
consistency (same exact treatment implementation and evaluator),
assignment independent of potential outcomes within the design blocks,
positivity for compared cells, and no interference across training
units. A common seed is an explicitly designed coupling, not proof of
an unobserved physical counterfactual. Actual paired training runs may
provide two outcomes of that declared deterministic coupling. A
population causal effect is still uncertain with finitely many
independent seed blocks. With valid randomization, the difference
of interventional means is identified within this population; an
untried and excluded cell is not identified from observational data
without additional transport/model assumptions. Do not infer the
unmeasured architecture × task interaction merely from marginal trends.

Let $d_s=Y_s(A_1)-Y_s(A_0)$ within independently drawn seed block $s$.
Calculate uncertainty across the $d_s$, or an explicit joint block model
for several responses. Provide seed-level data and paired/cluster
intervals or appropriate randomization-based tests under the
registered sharp-null design. Hierarchical Student-t predictive
models can model heavy-tailed run variation; priors and sensitivity
must be declared. Thousands of test tokens and many checkpoints in a
run do not increase the number of independent training assignments.
Report evaluation-panel uncertainty separately if it is not included
in the seed-block variability.

Use a development variance estimate from independent paired blocks to
choose confirmation size before seeing the confirmation data. For an
illustration, with a paired standard deviation 0.08 and desired
detectable normalized-risk effect 0.05, approximate 80% power at
two-sided 5% requires

$$
n_{\mathrm{blocks}}\simeq
 \left(\frac{(z_{1-\alpha/2}+z_{1-\beta})\sigma_d}{\delta}\right)^2
 \approx 21.
$$

This is a planning example, not measured variance or an actual power
guarantee; small pilot estimates are uncertain, dependence and
multiple contrasts can require more blocks. Use a conservative
independent estimate and review the resulting resource demand. No
ordinary fixed-sample significance declaration after optional adaptive
stopping; exploratory model scores and fixed independent confirmation
are different stages of evidence.

Missing or failed outcomes may depend on the assigned architecture.
Record randomized assignment, actual termination, resource use and
availability, report failure probability by treatment and the
conditional risk among successful runs without confusing it with
an unconditional causal effect. A separately registered composite
risk/failure endpoint or justified partial-identification analysis
can address the missing outcomes. If no bounded/valid model of
missing outcomes is available, the target remains unresolved;
divergence, timeout and canceled/unlaunched attempts are distinct.
The runtime cost of failures is charged under the approved protocol.

## 8. Discovery protocol and honest comparisons

### 8.1 Initial CPU study reservation candidate

The numbers below set a coherent planning ceiling, not an instruction
to launch training. The owner approves the CPU-only authority and
scientific scope after the calibration benchmark verifies numerical
correctness and a feasible runtime. No GPU or rented/external compute;
if the CPU benchmark cannot fit the schedule within the installed
runtime's finite limits, reduce common model/horizon before registration
or propose a justified, separately reviewed runtime profile. Never
selectively extend a configuration because its first loss looked
promising. Report actual resource counters instead of estimated TPS.

A run-equivalent initially means one fixed max 4096 fresh base examples,
batch 32, at most 128 updates, length 8, with a prespecified checkpoint
stream (256, 1024, 4096 examples). Repeated views/augmentation and
evaluation forwards count separately. If the calibration justifies a
different common horizon, register it before collecting study evidence.
Per-run limits also bind input/output artifact size, CPU time, memory,
actual operation budget, checkpoint and evaluator costs. Count calibration,
proposal/verification, independent evaluations and failed attempts.
A numerical ceiling in run-equivalents is not a FLOP or elapsed-time
promise.

| Obligation | Candidate allocation | Purpose |
|---|---:|---|
| independent mathematical and implementation checks | bounded correctness fixtures only | oracle/proof and execution gates, not scientific trials |
| public CPU calibration | ≤4 run-equivalents, 2 cells × 2 seeds | establish viability, timing and basic learning; no scientific claim |
| protected first factorial table | 12 cells × 4 paired seed blocks = 48 | measure a genuine blocked comparison; hold outcomes from replay policies until queried |
| targeted inference | ≤8 named cells × 4 independent blocks = 32 | discriminating follow-up experiments and measured interventions, with separate accounting for cached checkpoint evaluation |
| actual sealed novel-combination verification | ≤6 cells × 4 independent blocks = 24 | prospective predictive test, not powered confirmation |
| total initial candidate ceiling | ≤108 training run-equivalents | no external compute; additional confirmation and extensions require separately registered capacity |

The protected table is proposed as two ring relations (aligned vs
conjugate) × two positional routes (hard-compatible vs common
unrestricted position-value route) × three teacher compositions,
initially pure permutation $(1,0,0)$, pure cyclic $(0,1,0)$ and
mixed $(1/4,1/4,1/2)$. These give both compatible and imperfectly
aligned targets, and a same-size soft comparison where the group floor
does not distinguish the arms. The pure permutation target is a negative
control for alignment to any particular ring, not an assertion that
every finite architecture will train identically. Exact teacher,
group and compute checks precede the table. The separate explicit
S-hard/no-PE and unrestricted references verify compatibility and
capacity, with registered scientific contrasts allocated to targeted
cells or subsequent epochs. Calibration and oracle tests are not
evidence of a statistically meaningful effect. Further mixture
points, $\lambda$ penalty doses, depth/FFN/norm and NoPE topology/anchor
interventions form the next feasible discriminating menu; at most
eight targeted cells under this initial cap can be chosen. All
unexamined hypotheses remain unresolved rather than pretending
the first table answers every question. Powered confirmation of the
primary contrast, and actual external sequence transfer, are later
separate registered resource commitments.

Predeclare fixed seed blocks, randomization schedule, allowed
mechanism/action values, target/evaluator identity, configuration
catalog, resource ceilings and actual observability. The schedule
may be randomized by a separate host-owned coordinator before
execution and conditioned on its logged assignment. The currently
implemented native execution profile accepts fixed reference protocols,
not a verified general randomized allocator: a new inquiry coordinator
must validate the actual assignment manifest, not present an arbitrary
fixed run as proof of randomization. Protect independent test
panels before collecting data. All approvals and final commitments are
append-only, with changes prospective.

### 8.2 Competing causal response models

Begin with multiple explicit candidate response explanations, not
discrete graph edges with independently assigned confidence and not
a self-certifying story selected by an LLM.

| Family | Distinguishing response claim |
|---|---|
| M-add | at matched resources, a model with additive architecture/task effects and known approximation obstruction suffices; no alignment-specific learning interaction beyond it |
| M-sym | learning-rate/curve interactions depend on relation alignment and target component power; matching or softly encouraging symmetry changes finite learning, not just the hard floor |
| M-topology | masked graph rank/anchor/variance/path and depth explain additional NoPE positional responses; specified intervention changes a corresponding order-sensitive component |
| M-opt | finite optimization, normalization or feature/gradient scaling explains component learning differences without attributing them to recovered positional rank |
| combinations/open alternatives | the mechanisms may coexist, fail, or need new measured/latent variables, interaction terms or context-specific equations; do not let the listed families exhaust the world |

Instantiate whole response models that define common measurable
outcomes under admitted interventions and provide discriminating
predictions, not merely labels for stories. A simple initial finite
hypothesis ensemble may use equal declared prior weights on four
fully specified families plus prespecified hierarchical/sensitivity
alternatives; only use weights over a proper declared model support,
not equal probabilities for vague or mutually overlapping sentences.
Use common unit scales, standardized coefficient priors centered at
zero and named within-block error/covariance models where justified.
Hyperparameters fit on calibration are explicitly derived from
recorded history and frozen before discovery; those data do not
become a second likelihood term. Assign no fake probability to
unrepresented M-open alternatives.

The causal researcher proposes new hypotheses, queries or experiments
when forecasts disagree with captures. For example, an unexpectedly
high unrestricted cyclic-component error while positional rank is
strongly decodable might motivate a representation-scale/optimization
model rather than a new rank mechanism. To make such a suggestion
scientific, specify the new variable's operational semantics, a
prospective measurable consequence, a feasible intervention that
distinguishes existing theories, and what would disconfirm it.
A post-hoc residual correlation or probe alone is not a causal
discovery. Expanded measurement needs independent host review and
future acquisition, not reinterpretation of a previous capture.

### 8.3 Compare the scientist, not just the best network

To compare acquisition policies at equal data/compute and avoid
expensive redundant CPU training, first construct the independently
protected **actual blocked factorial table** above. This is measured
real training data, not hidden SCM simulation. Policy replay sees
only results of selected admissible cell × two-new-seed-block actions;
it cannot inspect unselected table cells or evaluation scripts that
reveal them. Each policy starts from the same four prespecified
corner cell-block acquisitions (8 training run-equivalents), can
select at most eight more distinct two-run cell-blocks (16 runs),
and has a common cap of 24 run-equivalents, with matched token/work
ceilings. Disclose the table's full 48-run acquisition cost separately
from each replay budget. The complete-table estimate is a protected
reference with statistical sampling uncertainty, not the true
causal effect. Offline replay is not evidence that any policy
would outperform others live in an unrestricted domain.

Compare fixed balanced/factorial or prespecified efficient design,
uniform randomized acquisition without replacement, generic
performance-only BO, model-identity information gain, causal
query-targeted EIG/EVSI and independent witness-directed
discrimination. Match valid domains, starting information, action
menu, seed blocks, evaluation budget and stopping conditions. Add
ledger-only and ordinary autoresearch controls using the same
researcher/model version and proposal budget when that comparison
is feasible and independently registered; the current proposer is
Bot, not an external LLM, and no provider is silently substituted.
A policy may stop by declared precision/risk threshold, hard
resource ceiling, or no supported scoreable action; a myopic zero
information score is not a logical non-identifiability theorem.

Freeze a **prospective** query contrast distribution and predicted
per-run outcomes before revealing held-out cell/configuration
combination, new task-generator family, fresh seed/validation
panel, or different admitted context. Use the same predictive
reference measure, include within-seed (where modeled) and
between-hypothesis/seed uncertainty, and compare log predictive
density, MAE/RMSE, nominal interval coverage, uncertainty/error of
the causal contrast and cost-to-answer. Retain prequential
scores, unresolved outputs, stopped episodes and failure rates;
selected-training best loss is not the primary policy score.
Nominal coverage on six four-seed cells has low precision and must
be reported as such, not broad calibration.

The strongest test is a separately approved **actual** novel
architecture × mixture × task-generator combination not in the
protected table. Both the causal model and simple additive/factorial
and matched noncausal GP baselines make locked predictions before
that experiment. Use independent new seed blocks and target
reference; a causal finding must be tested where the theories
disagree. A graph change proposed from training data does not
constitute verification until it predicts that new measured result.
Do not recycle held-out outcomes into fit or redefine the held-out
criterion after inspection.

A single successful replay or one live episode demonstrates the
scientific loop, not a statistically established policy superiority.
Repeat independent task/seed episodes under an explicitly powered
comparison before claiming a general advantage. Keep the system-level
hypothesis and the domain-level scientific result separate as
[IMPLEMENTATION.md](../../IMPLEMENTATION.md) requires.

## 9. External sequence-learning transfer: a separate verification obligation

The synthetic teacher is a deliberately controlled function-learning
world. It provides exact floors, clean randomized interventions and
independent witnesses. It cannot alone justify claims about natural
language. A credible subsequent transfer candidate is the genuine
WikiText-2 raw corpus from Merity et al. [14], derived from existing
Wikipedia articles and supplied with train/validation/test splits.
This is also directly related to the prior-work question about
partial permutation symmetry in WikiText [6].

Use a small native causal next-byte (or separately preregistered
token) Transformer with authentic sequential text, an explicitly
defined common context/window schedule, and independent article/split
boundaries. Byte-level prediction avoids an unpinned tokenizer-training
dependency; score per-byte log loss/bits rather than falsely compare it
to published word-level perplexities. Do not cross official split or
article boundaries, do not tune on test, and do not claim state-of-the-art
from a small CPU run. Use the natural sequence modeling pipeline's own
held-out task and loss; the synthetic MSE projection lower bounds do
not apply to that cross-entropy objective.

Transfer hypotheses must be specified after synthetic discovery
but before the external test is opened: for example, predict
the direction/magnitude of a NoPE vs explicit relative-position
contrast given fixed visibility, matched small compute, and a
predeclared order-sensitivity diagnostic; evaluate whether rank
interventions change order-sensitive prediction on natural text.
Do not force a cyclic architecture onto finite-line causal language
and pretend its mathematical ring symmetry survives. Use a
common causal mask, valid positional definitions at held-out
lengths, and explicitly account for different output/vocabulary,
token statistics, context regime and unknown mechanisms. A failure
of transfer is meaningful and does not invalidate the synthetic
theorem. The stronger scientific claim requires actual transfer
data, not a simulated success.

Acquire no external data yet. At the time of writing, the official
Salesforce WikiText dataset page [15] advertises CC BY-SA/GFDL
metadata; the card's detailed license wording and metadata differ
in version. Resolve the specific release's attribution and license
requirements, select a reviewed immutable snapshot and hashes,
pin the original raw-data format or a minimal audited decoder,
and store it separately from project source. No copied upstream
training code, no Python preprocessing, no hidden network during
Bazel tests. A small public-domain authentic text corpus may be a
fallback if license, decoding or CPU cost makes the chosen release
unworkable, with any change registered before the verification
panel is accessed. External corpus import/storage and the new
compute budget require the appropriate authorization; CPU only
remains the default.

## 10. Scientific records and the boundary of the current framework

### 10.1 Two independent Git histories and a pinned framework

This inquiry is a separate local Git repository. The framework is
Causal Autoresearch; its parent repository tracks only the inquiries
convention, never the evolving inquiry source, checkpoints, data or
scientific results. No submodule/gitlink or remote repository is
assumed. It will consume a pinned framework checkout/commit through
a reviewed local build dependency or future immutable published
revision. No code from Bolt or any other personal project is
part of this inquiry.

Initial framework pin, the reviewed baseline before adding the
parent convention:

| identity | value |
|---|---|
| canonical framework remote main commit | [owner provenance withheld] |
| exact framework Git tree | [owner provenance withheld] |
| equivalent verified local commit | [owner provenance withheld] |
| scientific gates on that baseline | sixteen passing gates |

The canonical and local commits have the same content tree. Verify
the tree and actual build inputs, not merely a branch name. Later
generalized framework improvements are separate reviewed parent
commits. A changed pin is an explicit inquiry revision before using
the changed scientific semantics or runtime. Never rewrite historical
inquiry evidence to match a new framework build.

### 10.2 Necessary transport and independent evaluation contract

The current framework has a trusted native offline reference adapter
with finite, bounded action/read alphabets, exact input identity,
live host authorization, intent, capture/discrepancy and
actual resource receipts. It can execute a separately admitted pure
native executable, but is **not** an arbitrary-code OS sandbox.
Native registration currently does not bind a protected evaluation
target, and the reference read-work counter represents observed
coordinates, not FLOPs or completed optimizer updates. Current
input/output budgets are 1 MiB per run, work units at most 4096, and
wall duration at most 120 seconds. These are adapter limits, not
claimed CPU compute capacity. The current integer-only restricted
portable Wasm profile (fixed 256 KiB memory, no floating point,
bounded fuel, no host imports) cannot directly train this f32
Transformer. We will not squeeze a training workload through an
unrelated toy ABI and call it a verified training system.

The next implementation obligation is a reviewed inquiry-native
training adapter with typed run inputs and protected evaluation:

    Reviewed InquiryRunSpec
       | exact architecture, teacher, optimizer, resource horizon,
       | dataset/seed/assignment commitments, worker/evaluator identities
       v
    host-owned capability, bounded grant, durable intent
       |
       v
    pinned CPU training worker ---> canonical checkpoint / actual trace
       |                                     |
       | actual consumed resources           v
       |                           protected independent evaluator
       |                           (frozen objective/panel/projections)
       |                                     |
       +------------------------------------> typed measurement archive
                                              + failure/discrepancy
                                              + provenance and identity
                                              + authorized ledger append

The proposed typed run spec includes the precise treatment values and
implementation/configuration identity, numerical profile, source
manifest, immutable permitted training data and stream identities,
assignment/seed-block identity, planned resource ceiling and an evaluator-
owned measurement contract. The worker must not be able to change
its evaluator, supply an arbitrary execution path, select final test
labels or self-certify outcome. Checkpoints use independently specified
versioned tensor shapes/dtypes, canonical bit encoding, optimizer
state and cursor; nonfinite results, malformed bytes, changed source
hash, resource violation, termination, canceled or ambiguous
effect are distinct. Preserve a bounded raw trace and measured
resource record; missing counts are unknown not zero. No blind retry
after uncertain execution. Store checkpoint/epoch/readout dependencies as
immutable artifacts with exact identities, not opaque path strings in
a trusted record.

For initial known-code CPU tests, trusted native host execution is a
suitable basis once the evaluator and resource semantics are actually
bound. The trainer and evaluator compilation targets and source/inputs
are separately pinned, even if they reuse audited arithmetic for
the independent score. Use an independently implemented tiny oracle
for mathematical and numerical cross-checks, not merely the same
function called twice. Native worker access to files/environment,
possible descendant processes, CPU/memory confinement and hidden
data separation are not solved by clearing environment or choosing
a working directory. Before running any untrusted proposed native
code, require separate reviewed isolation or accept only independently
reviewed/pinned pure workers. Novel configuration proposals may use
the admitted parameterized worker; source or schema changes require
new executable/measurement review and a distinct authorized capability.
No authority tokens or sealed evaluation keys go into the proposer
view. Prepare the separate protected evaluator so the training worker
cannot inspect its private seeds/panels before the evaluation contract
requires them.

This is a new domain adaptation, not permission to change the
shared kernel to make a score look good. Any generally useful typed
numerical/archive extension belongs in separate framework history,
with independent tests and a bumped/verified inquiry pin. Build
and test actions may run bounded independent fixtures; a budgeted
scientific trial must be a separately authorized and journaled
execution, not a hidden Bazel test side effect.

### 10.3 CIR semantics and actual measured continuous outcomes

Keep the full floating-point numerical evidence in typed immutable
measurement/trace artifacts with stable variable IDs, value dimensions,
context, units, finite-value constraints and measured versus missing
state. Primary losses are real-valued nonnegative quantities; mode
coefficients and signed causal contrasts may be negative. Multiple
checkpoints and different readouts in the same seed block are not
independent acquisitions. Never round a continuous score into a string
atom and call the existing finite SCM an exact model of the raw loss.

The current exact finite CIR permits explicit finite structural tables,
joint exogenous noise, hard action and exact finite query/identification,
whole-model updates, experiments and prospective exact policies. It
can support a deliberately coarsened, independently checked observation
such as a registered paired-contrast bin below/within/above a
practical-effect tolerance. Such an observation is a **new typed finite
measurement definition** with declared interval boundaries, complete
schema and calibrated finite likelihoods. Keep and link the raw
continuous outcome. Its exact posterior and formal statement concern
the declared finite bin model and support, not all possible continuous
training outcomes. Do not assign arbitrary likelihoods to vague
candidate mechanisms.

The numerical particle profile currently retains declared finite support
and independently replayed numerical inference, not open-world coverage.
The local real mechanism GP is appropriate for a named scalar response
or actual seed-paired contrast only after its signature, contexts,
kernel/mean, likelihood units and observation extraction have been
admitted. The current GP requires an unbounded scalar output reference,
independent intact-mechanism noise units, explicit acquisition and
invariance assumptions, and aligned parent ports; bounded raw losses
or joint per-cell observations across the same seed block cannot simply
be multiplied as independent Gaussian likelihoods. A named signed
contrast per independent block may fit that local profile. A transform
such as log loss plus fixed positive offset also requires a declared
reference measure/Jacobian for comparable predictive density, not
silent conversion. General correlated block-vector likelihood, actual
training output normalization, calibrated continuous posterior
prediction and an immutable numerical archive for GP mixtures are
separate needed capabilities. Existing finite particle archives and
local GP computations are not a fully general continuous structural
solver or an independently accepted Lean empirical certificate.

Thus represent the actual training-level causal graph and hypotheses
as a declared experiment theory. Randomization under its assumptions
identifies certain measured contrasts; extrapolation across new cells
requires a stated statistical/structural model and verification.
Record forecasts before outcomes, exact measured/derived evidence links,
posterior support, discrepancy, model revisions and still-unidentified
queries through the shared scientific memory and Atlas. Initially,
scientifically honest paired estimates and predeclared coarsened finite
hypotheses may coexist with continuous local regression under an explicit
new archive. Do not use a sophisticated-looking but semantically
inapplicable query as a condition of running the first trainer.

## 11. Independent checks and preregistration gate

These are proposed identifiers for future Bazel native checks and
formal witnesses, not already implemented or passed. Tie each
explanatory chapter to its exact symbol and test target as the code is
written. An agent is not authorized to make tests pass by weakening
the expected theorem or changing the evaluator after results.

| check | independent obligation |
|---|---|
| TS-SYM-01 | finite generator actions, ordered-pair coefficient invariance and explicit exact counterexample to a forbidden symmetry |
| TS-SYM-02 | rational projector identity, nested orthogonality, exact squared norms and population risk floor by exhaustive finite oracle; nonzero target scale and distinct component witnesses |
| TS-SYM-03 | actual real-softmax model structural equivariance for valid groups under explicit assumptions; float forward/backward regression to declared tolerance, arbitrary invalid group not asserted |
| TS-SYM-04 | paired group-preserving and conjugate relation shapes, slot multiplicities, active/raw degrees, same initialization and valid metric; reject accidental normalizer permutation and unaccounted position/mask leakage |
| TS-SYM-05 | homogeneous-token unrestricted bias-only obstruction, proper positional-value rescue, independent small-fit witness for each target mode; no universal approximation claim |
| TS-SYM-06 | independent small-shape f64 scalar forward oracle, finite-difference gradient comparisons (including norm, softmax, positional parameterization, FFN and residuals), optimizer exact small reference, deterministic named RNG streams |
| TS-SYM-07 | train/eval orbit separation and no test leakage, correct target regeneration under augmentation, independent loss/Gram/variance evaluator checks, zero/nonfinite/missing-output handling |
| TS-SYM-08 | prefix access obstruction, common-final-access mask variants, homogeneous/no-anchor rank negative control, rank cue/position diagnostic and donor/sham invariants |
| TS-SYM-09 | actual typed CPU workload/receipt/capture binding, wrong checkpoint/evaluator/seed/assignment or unauthorized proposal rejection, crash/resource/failure/replay/adversarial tests, protected measurements not counted twice |
| TS-SYM-10 | independent seed-block effect calculation vs known randomized finite witness, paired rather than token-level replication, correct adaptive acquisition propensity/resource ledger and withheld verification |
| TS-SYM-11 | prospective prediction archive and live discrepancy, no retroactive forecast or heldout reuse in fitting, actual raw continuous evidence retained when finite coarsening is used |
| TS-SYM-12 | reproducible researcher/controls same-information/same-cap replay; genuinely unresolved response if no feasible supported discriminating experiment |

Proof scope: the subgroup, projection and risk identities can be
mathematical/Lean obligations where the admitted proof profile
actually supports their representation. The independent small oracle
and analytic proofs provide checkable references rather than an
asserted checked Lean theorem. The existing causal identification
proof machinery can verify logical consequences within explicitly
encoded finite-class assumptions; it does not prove that the
continuous trainer or scientific hypotheses are true. A successful
forward/backward, reproducibility or numerical test proves only its
documented finite/checkable condition.

Before any scientific training, independently review:

- mathematical target/architecture contracts, primary and secondary
  estimands, practical effect size, exact feasible intervention
  definitions and their masks/information sets;
- approved CPU resource envelope from calibration, architecture and
  optimizer settings, seed blocks, randomized assignment manifest,
  checkpoint schedule, exact numerical profiles and actual cost
  counter meanings;
- independent train/development/verification partition, synthetic
  teacher families and hidden combinations, evaluator/worker versions,
  checkpoint and measurement schema, planned uncertainty model and
  scope of any formal assertion;
- frozen comparison policies, shared starting information/action menu,
  selection/stopping rules, protected reference table and independent
  verification design; failure/missingness handling and audit/reporting
  rules;
- owner-approved preregistration record with identities and timestamp/
  journal position **before** the relevant discovery or confirmation
  observations are disclosed. Calibration previously seen is explicitly
  recorded; it cannot be laundered into prospective data.

Changes in scope, approved objective, evaluator, resource ceiling,
or confirmation eligibility require an explicit prospective amendment
and independent review. The previous registration and evidence remain
unchanged. Recording an anomaly does not authorize an extension to
real-world experiments, external data, GPU or rented compute.

### 11.1 What would count as a scientific result?

The known exact symmetry group and risk lower bound are correctness
gates, not discoveries. The inquiry succeeds scientifically if:

1. independently verified mathematical/measurement controls hold;
2. randomized interventions yield practically meaningful (or credibly
   null) effects within a declared population and resource regime,
   distinguish hard obstruction from finite induction, and retain every
   actual failure;
3. competing mechanisms issue distinguishable, prospectively registered
   predictions, and a feasible intervention supports or contradicts
   them without post-treatment adjustment masquerading as causality;
4. novel architecture × task combinations or new measurements are
   predicted and tested on independent sealed evidence, with honest
   uncertainty/calibration and comparisons against matched simple
   baselines; and
5. an independent investigator can replay the relevant proof scope,
   scientific evidence, response analysis and actual computation
   without relying on the proposing researcher's prose.

If only the known floor or known NoPE probing pattern is recovered,
that is a replication/calibration result. If meaningful effects are
unsupported, too small or imprecise at the registered cap, report
null/underpowered/unidentified with a reason; do not manufacture
a new mechanism or extrapolate to general LLM training. If unrelated
factorial or BO strategies are better at prediction or useful search,
preserve that as a result about the instrument as well.

## 12. References and source status

Primary sources below are research context, not accepted assumptions or
proof of our candidate SCM. Subsequent research notes should retain
source/version, reported results, scope and contradictory evidence.

1. Vaswani et al. (2017), [Attention Is All You Need](https://arxiv.org/abs/1706.03762).
2. Romero and Cordonnier (2021), [Group Equivariant Stand-Alone Self-Attention for Vision](https://arxiv.org/abs/2010.00977).
3. Lee et al. (2019), [Set Transformer](https://proceedings.mlr.press/v97/lee19d.html).
4. Elesedy and Zaidi (2021), [Provably Strict Generalisation Benefit for Equivariant Models](https://proceedings.mlr.press/v139/elesedy21a.html).
5. Chen, Dobriban and Lee (2020), [A Group-Theoretic Framework for Data Augmentation](https://jmlr.org/papers/v21/20-163.html).
6. Lavie, Gur-Ari and Ringel (2024), [Towards Understanding Inductive Bias in Transformers: A View From Infinity](https://proceedings.mlr.press/v235/lavie24a.html), especially the model/GP-limit assumptions in [full text §§2.1–2.2](https://arxiv.org/html/2402.05173).
7. Haviv, Ram, Press, Izsak and Levy (2022), [Transformer Language Models without Positional Encodings Still Learn Positional Information](https://aclanthology.org/2022.findings-emnlp.99/).
8. Chi, Fan, Chen, Rudnicky and Ramadge (2023), [Latent Positional Information is in the Self-Attention Variance of Transformer Language Models Without Positional Embeddings](https://aclanthology.org/2023.acl-short.102/).
9. Zuo, Guerzhoy and Guerzhoy (2025), [Position Information Emerges in Causal Transformers Without Positional Encodings via Similarity of Nearby Embeddings](https://aclanthology.org/2025.coling-main.632/).
10. Kazemnejad et al. (2023), [The Impact of Positional Encoding on Length Generalization in Transformers](https://proceedings.neurips.cc/paper_files/paper/2023/hash/4e85362c02172c0c6567ce593122d31c-Abstract.html).
11. van de Geijn, Lüddecke, Turishcheva and Ecker (2025), [A Circular Argument: Does RoPE need to be Equivariant for Vision?](https://papers.neurips.cc/paper_files/paper/2025/hash/1d6817cf271f0da4efbb5fde96ff52b3-Abstract-Conference.html).
12. Zhang and Nanda (2024), [Towards Best Practices of Activation Patching in Language Models: Metrics and Methods](https://arxiv.org/abs/2309.16042).
13. Wang and Wang (2026), [Complete Characterization of Gauge Symmetries in Transformer Architectures](https://proceedings.mlr.press/v282/wang26a.html).
14. Merity, Xiong, Bradbury and Socher (2016), [Pointer Sentinel Mixture Models](https://arxiv.org/abs/1609.07843).
15. Salesforce, [WikiText dataset documentation](https://huggingface.co/datasets/Salesforce/wikitext) and [example immutable release listing](https://huggingface.co/datasets/Salesforce/wikitext/tree/f776294184f13b8ff2337b3841cf9269a6216d1e/wikitext-2-raw-v1). Data acquisition/pin and license review not yet performed.
16. Pearl (2009), [Causality: Models, Reasoning, and Inference, 2nd edition](https://doi.org/10.1017/CBO9780511803161). See the framework constitution for related identification, experimental planning, evidence and autonomous-research references.

## 13. Open decisions and scientific ownership

The direction and CPU-only scope are approved. This document proposes
an exact controlled teacher and credible intervention menu, not a
claim that all numerical settings are already registered. Before
training, resolve the CPU calibration and independently feasible
architecture/target fit; measurement/evaluator transport extensions;
seed-block, power and cap decision; exact primary contrast and
independent proof gates; scope of probe/interchange hypotheses;
and which external corpus acquisition is lawful and workable. An
unresolved decision has a documented reason. A change to a
user-approved objective or scientific constitution is reviewed
prospectively, not inferred from a failed run.

The next deliverable is the actual independently tested worker,
evaluator and typed experimental contract, not a simulated study
result. The proposing researcher's operating instructions are in
**RESEARCHER.md**, separate from this human-owned scientific charter.

## 14. Prospective amendment: model-led adaptive inquiry

On 29 December 2026 Narendra corrected the direction of this
inquiry. A predetermined architecture × task factorial grid
would be standard experimentation, even if its later analysis
used causal terminology. The central goal is instead an actual
evolving causal model: begin with a small, deliberately
underspecified explanation; query its consequences; obtain the
most informative next evidence; revise its mechanisms or
ontology where observations warrant it; then use causal
calculus to answer meaningful questions and predict outcomes
outside the currently observed configurations.

This amendment supersedes any instruction in §§7–8, 10 and 11
that makes a fixed 12 × 4 table the required research sequence.
The original charter, mathematical teacher/group proof,
CPU calibration and actual source artifacts remain valid.
The 48-run blocked factorial is now only an **optional,
separately reviewed comparison oracle** for acquisition-policy
evaluation, never an imposed research recipe. No such table
was approved, registered or executed. The previously proposed
16,384-example common horizon was not locked. The measured
4,096-example calibration is retained as retrospective
feasibility evidence, not discovery or confirmation.

### 14.1 Freeze the scientific contract, not the ontology

The following remain fixed unless prospectively owner-reviewed:
the scientific objective, independent evaluator and its
measurement definitions, train/development/discovery/verification
separation, execution/provenance semantics, outcome missingness,
resource and authority ceiling, and the prospective statement
of each actual experimental claim. A query's target, intervention,
population and scope are frozen for that query and experiment.

Do **not** freeze the graph, hypothesis catalogue, mechanism
family, available future experiments or the order of discoveries
at the outset. All are revisable in response to evidence. A new
variable requires an operational definition, falsifiable
predictions, correspondence to historical measurements where
defensible, and prospective acquisition where new measurements
are needed. It is not permissible to pretend old runs measured
a newly introduced variable or to retrospectively invent a
likelihood. Old graphs, explanations, queries, forecasts,
authorizations and evidence stay immutable; model revisions
are new linked artifacts, not silent edits.

### 14.2 The initial causal model and first question

The first asserted structural graph is small: a manipulable
architecture package A, manipulable task-generating symmetry T,
assigned resource horizon B, and real-valued independent
evaluation loss Y. A deliberately simple candidate mechanism
has A, T and B as parents of Y; a competing model omits the
A→Y edge within the common unrestricted positional route.
An independent training randomness/context U is exogenous
to Y; by the experimental protocol, assigned A, T and B do
not depend on unobserved U within a randomized seed-block
design. This is a declared starting model, not an assertion
that these are all causes, or that unrepresented mechanisms
do not exist. A contextual interaction belongs to the
structural equation and need not be a new graph node.

[research/initial/SEED.md](research/initial/SEED.md) specifies
the initial asserted ADMGs, first exact query, candidate
witness-directed matched intervention and prospective
discriminating responses. The primary numerical query is
a real-valued expected risk contrast under actual randomized
architecture interventions. A symbolic graph planner can derive
the observational expression under the stated graph assumptions;
numeric inference additionally requires actual supported
measurement, randomization, consistency, positivity and a
stated statistical model. Lean/finite certificates cannot be
silently treated as exact numerical evidence about continuous
training outcomes.

The first intervention is deliberately small. It is chosen
because it directly measures the current query's treatment
contrast and because candidate explanations disagree about
whether that relation matters in the common unrestricted
route. It holds teacher, information access, resource
horizon, active parameter count, implementation, optimization
and seed-block distribution fixed. Its exact approved
configuration, independent seed/evaluator commitments,
resource allocation and forecast must be archived **before**
any actual training. It is exploratory evidence, not powered
confirmation. If numerical likelihoods/priors cannot be justified
yet, explicitly use a witness-oriented query criterion and
qualitative or partial forecasts; do not make up information
gain, confidence probabilities, or precision.

### 14.3 The actual adaptive scientific cycle

1. Recover the exact prior model revision(s), admitted data
   and unresolved question. State which causal query matters
   and whether it is identified relative to the current
   assumptions and available intervention laws. Perform the
   actual framework graph/query/identification operation.
2. Compare candidate explanations and interventions. Where
   a typed predictive distribution and reviewed likelihood
   exist, calculate query-targeted information gain/EVSI;
   where they do not, use a checkable identifying or
   discrimination witness and record the missing probabilistic
   support. Allocate only the next informative experiment or
   small matched set, not a predetermined sweep. A candidate
   design cannot grant itself experimental authority.
3. Before any outcome, archive the intended graph revision,
   query, concrete treatment/configuration, seed/evaluator
   commitments, scientific scope, expected discriminating
   responses/forecast, and bounded approved actual execution
   plan. A forecast may be qualitative, interval-valued
   with stated provenance, or a full calibrated distribution.
   Unsupported quantities remain explicitly unsupported.
4. Execute the actual independently admitted worker, capture
   the raw continuous measurements and resources through the
   shared framework, and compare the prior forecast with
   actual readouts. Failure, unknown effect, missing data and
   lost support are explicit results, not imputed scores.
5. Update the competing explanations and question. A
   discrepancy may identify a missing measured or latent
   mechanism, unmodeled interaction or inadequate prior;
   introduce it only with a falsifiable alternative and
   independent measurement/identity alignment. Select the
   next discriminating experiment on the actual resulting
   uncertainty, not in advance. A null result or insufficient
   evidence may warrant replication, tighter assumptions or
   an unresolved conclusion rather than gratuitous invention.
6. Freeze prospective predictions on separately reviewed
   previously unseen task/configuration combinations, with
   protected evaluator and new independent seed blocks.
   Compare the evolved theory's prediction to actual sealed
   observations and a matched simple baseline. Do not select
   verification targets from observed outcomes or fit the
   same observations twice.

An optional protected factorial table can later compare
acquisition policies under a matched budget, with separate
approval and selective disclosure. It is not needed to
initiate the live adaptive inquiry. The initial proposed
total compute envelope is a planning ceiling, not a grant
to precompute its full table or to manufacture a posterior
over a fixed arbitrary hypothesis list.

The first live experiment is not yet approved/registered at
the time of this amendment. No discovery or verification
outcome has been generated. The user's broad CPU-only
iterative inquiry direction permits bounded subsequent
host-reviewed work after the initial exact scope and
numerical/causal bridge are reviewed; it does not permit
external compute, GPU, hidden evaluator access or unreviewed
changes to the scientific objective/measurement contract.

## 15. Model uncertainty across research epochs

The instrument must retain whole model portfolios, versioned assumptions,
likelihoods, prior provenance and scope, not independently estimated arrow
probabilities. When a prospective joint likelihood and independently
supported prior are available, record the joint model/mechanism posterior
at each epoch; derive node/edge inclusion by summing mass over compatible
models with reviewed ontology correspondence. Unknown variables or unmapped
structures are not absent; display unresolved/open-world mass separately
where a justified probability model defines it, and unquantified alternatives
as unquantified rather than zero. Posterior conditional on a finite declared
family is not an exhaustive probability of scientific truth. Show prior and
posterior, uncertainty/calibration, provenance and timeline; distinguish graph
proof from statistical evidence, structural assertions from consistency
overlays and posterior inclusion. Archive revisions rather than overwriting old
graphs. For first two completed epochs only qualitative regions were
prospective; no historical numerical belief or edge probability may be
invented. Revision002 also uses qualitative regions, absent a prospectively
justified independent likelihood/prior. Correlated intra-checkpoint readouts
are one joint block, not independent evidence factors. Model extensions require
ontology/evidence alignment; missing historic measurements cannot be fabricated.
