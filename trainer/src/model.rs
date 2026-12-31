//! Shared per-token Transformer; explicit static attention support, pre-LayerNorm, GELU.
//! All trainable tensors are explicitly named and shaped; the tape below
//! records intermediate values, not an automatic differentiation graph.
use crate::data::Stream;
use std::ops::Range;

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Relation {
    None,
    Set,
    Ring,
    Conjugate(Vec<usize>),
    Unrestricted,
    Dihedral,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PositionValues {
    None,
    Shared,
    Absolute,
}
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Config {
    pub sequence: usize,
    pub width: usize,
    pub heads: usize,
    pub layers: usize,
    pub inner: usize,
    pub relation: Relation,
    pub position_values: PositionValues,
}
impl Config {
    pub fn validate(&self) -> Result<(), &'static str> {
        if !(5..=64).contains(&self.sequence)
            || !(2..=128).contains(&self.width)
            || self.heads == 0
            || !self.width.is_multiple_of(self.heads)
            || !(1..=8).contains(&self.layers)
            || !(1..=256).contains(&self.inner)
        {
            return Err("unsupported model shape");
        }
        if let Relation::Conjugate(order) = &self.relation {
            let n = self.sequence;
            let mut sorted = order.clone();
            sorted.sort_unstable();
            if sorted != (0..n).collect::<Vec<_>>() {
                return Err("not a permutation");
            }
            // Normalizer of the cyclic regular action consists of affine maps.
            let step = (order[1] + n - order[0]) % n;
            if (0..n).all(|i| order[i] == (order[0] + i * step) % n) {
                return Err("conjugation belongs to ring normalizer");
            }
        }
        Ok(())
    }
    pub fn slots(&self) -> usize {
        match self.relation {
            Relation::None => 0,
            Relation::Set => 2,
            Relation::Ring | Relation::Conjugate(_) => self.sequence,
            Relation::Unrestricted => self.sequence * self.sequence,
            Relation::Dihedral => self.sequence / 2 + 1,
        }
    }
    pub fn slot(&self, query: usize, key: usize) -> usize {
        let n = self.sequence;
        let delta = (key + n - query) % n;
        match &self.relation {
            Relation::None => 0,
            Relation::Set => usize::from(query != key),
            Relation::Ring => delta,
            Relation::Conjugate(order) => (order[key] + n - order[query]) % n,
            Relation::Unrestricted => query * n + key,
            Relation::Dihedral => delta.min(n - delta),
        }
    }
    fn position_rows(&self) -> usize {
        match self.position_values {
            PositionValues::None => 0,
            PositionValues::Shared => 1,
            PositionValues::Absolute => self.sequence,
        }
    }
    fn relation_scales(&self) -> Vec<f32> {
        let mut counts = vec![0; self.slots()];
        if self.slots() > 0 {
            for i in 0..self.sequence {
                for j in 0..self.sequence {
                    counts[self.slot(i, j)] += 1;
                }
            }
        }
        counts
            .iter()
            .map(|&count| 1.0 / (count as f32).sqrt())
            .collect()
    }
}
/// A query's exact static admissible key set. Ring radius counts positions
/// in both directions, including self. This is not a soft distance penalty.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AttentionSupport {
    Global,
    CircularWindow { radius: usize },
}
impl AttentionSupport {
    pub fn allows(self, n: usize, query: usize, key: usize) -> bool {
        match self {
            Self::Global => true,
            Self::CircularWindow { radius } => {
                let lag = (key + n - query) % n;
                lag.min(n - lag) <= radius
            }
        }
    }
    pub fn validate(self, n: usize) -> Result<(), &'static str> {
        match self {
            Self::Global => Ok(()),
            Self::CircularWindow { radius } if radius > 0 && radius < n / 2 => Ok(()),
            _ => Err("unsupported circular radius"),
        }
    }
    pub fn pairs(self, n: usize) -> usize {
        match self {
            Self::Global => n * n,
            Self::CircularWindow { radius } => n * (2 * radius + 1),
        }
    }
}
/// Layer schedule is distinct from pair-scoring relation and position values.
/// Dense is the exact historical model. TwoLayer is presently a public
/// correctness profile; only the separately validated LL radius-two
/// profile may become a serializable training workload.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AttentionSchedule {
    Dense,
    TwoLayer([AttentionSupport; 2]),
}
impl AttentionSchedule {
    pub fn validate(self, config: &Config) -> Result<(), &'static str> {
        match self {
            Self::Dense => Ok(()),
            Self::TwoLayer(supports) if config.layers == 2 => {
                for support in supports {
                    support.validate(config.sequence)?;
                }
                Ok(())
            }
            _ => Err("two-layer support schedule requires two layers"),
        }
    }
    pub fn layer(self, layer: usize) -> AttentionSupport {
        match self {
            Self::Dense => AttentionSupport::Global,
            Self::TwoLayer(supports) => supports[layer],
        }
    }
    pub fn pair_count(self, config: &Config) -> usize {
        (0..config.layers)
            .map(|layer| self.layer(layer).pairs(config.sequence))
            .sum()
    }
    /// Canonical external commitment to the actual Boolean predicate,
    /// not merely to a radius label. Masks are identical across heads.
    pub fn mask_identity(self, config: &Config) -> Result<[u8; 32], &'static str> {
        use sha2::{Digest, Sha256};
        config.validate()?;
        self.validate(config)?;
        let mut hash = Sha256::new();
        hash.update(b"transformer-symmetry:attention-mask:v1\0");
        for value in [config.sequence, config.layers, config.heads] {
            hash.update((value as u64).to_le_bytes());
        }
        for layer in 0..config.layers {
            for query in 0..config.sequence {
                for key in 0..config.sequence {
                    hash.update([u8::from(self.layer(layer).allows(
                        config.sequence,
                        query,
                        key,
                    ))]);
                }
            }
        }
        Ok(hash.finalize().into())
    }
}
/// Frozen support intervention for the two exact Model8 schedule operators.
/// This is an evaluation parameter, not a mutable model/training schedule.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FrozenSupport {
    Gg,
    Ll2,
}
impl FrozenSupport {
    pub const ALL: [Self; 2] = [Self::Gg, Self::Ll2];
    pub fn schedule(self) -> AttentionSchedule {
        match self {
            Self::Gg => AttentionSchedule::Dense,
            Self::Ll2 => {
                AttentionSchedule::TwoLayer([AttentionSupport::CircularWindow { radius: 2 }; 2])
            }
        }
    }
    pub fn from_schedule(schedule: AttentionSchedule) -> Result<Self, &'static str> {
        Self::ALL
            .into_iter()
            .find(|operator| operator.schedule() == schedule)
            .ok_or("unsupported frozen source schedule")
    }
    pub fn validate(self, config: &Config) -> Result<(), &'static str> {
        if config.sequence != 8
            || config.layers != 2
            || config.relation != Relation::Ring
            || config.position_values != PositionValues::Shared
        {
            return Err("unsupported frozen support shape");
        }
        self.schedule().validate(config)
    }
}

/// Frozen, evaluation-only operator. The order is part of the revision-002
/// result profile; none of these regimes trains or changes model parameters.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RoutingRegime {
    Identity,
    TrueLayer1,
    TrueLayer2,
    TrueBoth,
    OffBoth,
    CompensatedBoth,
}
impl RoutingRegime {
    pub const ALL: [Self; 6] = [
        Self::Identity,
        Self::TrueLayer1,
        Self::TrueLayer2,
        Self::TrueBoth,
        Self::OffBoth,
        Self::CompensatedBoth,
    ];

    fn operation(self, layer: usize) -> LocalRouting {
        match (self, layer) {
            (Self::TrueLayer1, 0) | (Self::TrueLayer2, 1) | (Self::TrueBoth, _) => {
                LocalRouting::True
            }
            (Self::OffBoth, _) => LocalRouting::Off,
            (Self::CompensatedBoth, _) => LocalRouting::Compensated,
            _ => LocalRouting::Identity,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum LocalRouting {
    Identity,
    True,
    Off,
    Compensated,
}

/// One layer's actual local computation, not a counterfactual recomputation
/// from the identity regime. Earlier operated layers can alter this layer's
/// incoming hidden state, and therefore its probabilities and raw values.
#[derive(Clone, Debug)]
pub struct RoutingLayerTrace {
    /// Head/query/key order, immediately either side of the transposition.
    pub probabilities_before: Vec<f32>,
    pub probabilities_after: Vec<f32>,
    /// Original, unmodified value tensor in token/feature order.
    pub local_values: Vec<f32>,
    /// Joined head contractions in query/feature order, before W_O.
    pub contraction_before: Vec<f32>,
    pub contraction_after: Vec<f32>,
    /// Query/key-slot -> original value key. Compensation changes addresses
    /// per query, not the global value tensor.
    pub value_addresses: Vec<usize>,
    /// Query/loop-iteration -> probability-slot key. Compensation visits
    /// slots in original-key order to preserve exact f32 accumulation.
    pub accumulation_order: Vec<usize>,
}

#[derive(Clone, Debug)]
pub struct RoutingPrediction {
    pub output: Vec<f32>,
    pub layers: [RoutingLayerTrace; 2],
}

/// Revision 004b: frozen layer-one score interventions in canonical order.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ScoreRegime {
    Identity,
    BBack,
    SBack,
    BSBack,
    BControl,
    SControl,
    BSControl,
    EarlyIdentity,
}
impl ScoreRegime {
    pub const ALL: [Self; 8] = [
        Self::Identity,
        Self::BBack,
        Self::SBack,
        Self::BSBack,
        Self::BControl,
        Self::SControl,
        Self::BSControl,
        Self::EarlyIdentity,
    ];
    pub(crate) fn components(self) -> (bool, bool, bool) {
        (
            matches!(
                self,
                Self::BBack | Self::BSBack | Self::BControl | Self::BSControl
            ),
            matches!(
                self,
                Self::SBack | Self::BSBack | Self::SControl | Self::BSControl
            ),
            matches!(self, Self::BControl | Self::SControl | Self::BSControl),
        )
    }
}

/// Actual local input, score terms, centred candidate displacements and
/// selected displacement. All scores/probabilities use head/query/key order.
#[derive(Clone, Debug)]
pub struct ScoreLayerTrace {
    pub hidden: Vec<f32>,
    pub normalized: Vec<f32>,
    pub b: Vec<f32>,
    pub s: Vec<f32>,
    pub delta_b: Vec<f32>,
    pub delta_s: Vec<f32>,
    pub delta: Vec<f32>,
    pub probabilities_before: Vec<f32>,
    pub probabilities_after: Vec<f32>,
    pub local_values: Vec<f32>,
    pub contraction_before: Vec<f32>,
    pub contraction_after: Vec<f32>,
}
#[derive(Clone, Debug)]
pub struct ScorePrediction {
    pub output: Vec<f32>,
    pub layers: [ScoreLayerTrace; 2],
}

#[derive(Clone, Debug)]
pub struct Tensor {
    pub name: String,
    pub rows: usize,
    pub columns: usize,
    pub range: Range<usize>,
    pub decay: bool,
}
#[derive(Clone, Debug)]
struct Block {
    norm1: Tensor,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    o: Tensor,
    bias: Tensor,
    norm2: Tensor,
    up: Tensor,
    down: Tensor,
}
/// All choices commute with site permutations. They differ in which feature
/// coordinate is removed and in how total per-site channel energy is scaled.
/// The explicit affine scale and bias are present in every mode.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum NormalizationPolicy {
    #[default]
    CenteredVariance,
    CenteredRms,
    UncenteredRms,
}
impl NormalizationPolicy {
    pub fn identity(self) -> u8 {
        match self { Self::CenteredVariance=>0, Self::CenteredRms=>1, Self::UncenteredRms=>2 }
    }
}

#[derive(Clone, Debug)]
pub struct Model {
    pub(crate) config: Config,
    schedule: AttentionSchedule,
    normalization_policy: NormalizationPolicy,
    initialization_seed: u64,
    pub(crate) parameters: Vec<f32>,
    pub(crate) tensors: Vec<Tensor>,
    embedding: Tensor,
    positions: Tensor,
    blocks: Vec<Block>,
    final_norm: Tensor,
    readout: Tensor,
}
fn tensor(
    tensors: &mut Vec<Tensor>,
    name: String,
    rows: usize,
    columns: usize,
    decay: bool,
) -> Tensor {
    let start = tensors.last().map_or(0, |t| t.range.end);
    let value = Tensor {
        name,
        rows,
        columns,
        range: start..start + rows * columns,
        decay,
    };
    tensors.push(value.clone());
    value
}
impl Model {
    pub fn new(config: Config, seed: u64) -> Result<Self, &'static str> {
        Self::new_with_schedule(config, seed, AttentionSchedule::Dense)
    }
    pub fn new_with_schedule(
        config: Config,
        seed: u64,
        schedule: AttentionSchedule,
    ) -> Result<Self, &'static str> {
        Self::new_with_normalization(config,seed,schedule,NormalizationPolicy::CenteredVariance)
    }
    pub fn new_with_normalization(
        config: Config, seed: u64, schedule: AttentionSchedule, normalization_policy: NormalizationPolicy,
    ) -> Result<Self, &'static str> {
        config.validate()?;
        schedule.validate(&config)?;
        let mut tensors = Vec::new();
        let d = config.width;
        let embedding = tensor(&mut tensors, "embedding".into(), 2, d, true);
        let positions = tensor(
            &mut tensors,
            "positions".into(),
            config.position_rows(),
            d,
            false,
        );
        let mut blocks = Vec::new();
        for index in 0..config.layers {
            let mut add = |name: &str, rows, columns, decay| {
                tensor(
                    &mut tensors,
                    format!("block/{index}/{name}"),
                    rows,
                    columns,
                    decay,
                )
            };
            blocks.push(Block {
                norm1: add("norm1", 2, d, false),
                q: add("q", d, d, true),
                k: add("k", d, d, true),
                v: add("v", d, d, true),
                o: add("o", d, d, true),
                bias: add("bias", config.heads, config.slots(), false),
                norm2: add("norm2", 2, d, false),
                up: add("up", d, config.inner, true),
                down: add("down", config.inner, d, true),
            });
        }
        let final_norm = tensor(&mut tensors, "final_norm".into(), 2, d, false);
        let readout = tensor(&mut tensors, "readout".into(), d, 1, true);
        let mut parameters = vec![0.0; readout.range.end];
        for t in &tensors {
            let slice = &mut parameters[t.range.clone()];
            if t.name.contains("norm") {
                slice[..d].fill(1.0);
            } else if t.decay {
                let mut stream = Stream::named(seed, &format!("parameter/{}", t.name));
                let bound = (6.0 / (t.rows + t.columns) as f32).sqrt();
                for value in slice {
                    *value = (2.0 * stream.unit() - 1.0) * bound;
                }
            }
        }
        Ok(Self {
            config,
            schedule,
            normalization_policy,
            initialization_seed: seed,
            parameters,
            tensors,
            embedding,
            positions,
            blocks,
            final_norm,
            readout,
        })
    }
    pub fn normalization_policy(&self) -> NormalizationPolicy { self.normalization_policy }
    pub fn initialization_seed(&self) -> u64 {
        self.initialization_seed
    }
    pub fn config(&self) -> &Config {
        &self.config
    }
    pub fn attention_schedule(&self) -> AttentionSchedule {
        self.schedule
    }
    pub fn parameters(&self) -> &[f32] {
        &self.parameters
    }
    pub fn tensors(&self) -> &[Tensor] {
        &self.tensors
    }
    pub fn replace_parameters(&mut self, values: Vec<f32>) -> Result<(), &'static str> {
        if values.len() != self.parameters.len() || values.iter().any(|v| !v.is_finite()) {
            return Err("invalid parameters");
        }
        self.parameters = values;
        Ok(())
    }
    pub fn active_parameters(&self) -> usize {
        self.parameters.len()
    }
    pub fn raw_ambient_parameters(&self) -> usize {
        let n = self.config.sequence;
        self.active_parameters()
            + if self.config.slots() > 0 {
                self.config.layers * self.config.heads * (n * n - self.config.slots())
            } else {
                0
            }
            + if self.config.position_rows() > 0 {
                (n - self.config.position_rows()) * self.config.width
            } else {
                0
            }
    }
    fn values(&self, tensor: &Tensor) -> &[f32] {
        &self.parameters[tensor.range.clone()]
    }
    pub fn predict(&self, input: &[f32]) -> Result<Vec<f32>, &'static str> {
        Ok(self.forward(input)?.output)
    }
    pub fn loss_gradient(
        &self,
        input: &[f32],
        target: &[f32],
    ) -> Result<(f32, Vec<f32>), &'static str> {
        let tape = self.forward(input)?;
        let n = self.config.sequence;
        if target.len() != n || !target.iter().all(|v| v.is_finite()) {
            return Err("invalid target");
        }
        let residual: Vec<_> = tape.output.iter().zip(target).map(|(p, y)| p - y).collect();
        let loss = residual.iter().map(|v| v * v).sum::<f32>() / n as f32;
        let output_gradient = residual
            .iter()
            .map(|v| 2.0 * v / n as f32)
            .collect::<Vec<_>>();
        let gradient = self.backward(input, &tape, &output_gradient);
        if !loss.is_finite() || gradient.iter().any(|v| !v.is_finite()) {
            return Err("nonfinite loss/gradient");
        }
        Ok((loss, gradient))
    }
    fn forward(&self, input: &[f32]) -> Result<Tape, &'static str> {
        Ok(self.forward_inner(input, None, None, None, None)?.0)
    }

    /// The ordinary forward path and the intervention run the same blocks.
    /// The evaluator may request a routing operation; authorization remains
    /// the execution boundary's responsibility. loss_gradient always
    /// takes the ordinary forward path.
    pub fn routing_prediction(
        &self,
        input: &[f32],
        regime: RoutingRegime,
    ) -> Result<RoutingPrediction, &'static str> {
        if self.schedule != AttentionSchedule::Dense
            || self.config.layers != 2
            || self.config.sequence < 5
        {
            return Err("unsupported two-layer routing profile");
        }
        let (tape, trace, _) = self.forward_inner(input, Some(regime), None, None, None)?;
        Ok(RoutingPrediction {
            output: tape.output,
            layers: trace.try_into().map_err(|_| "routing trace layer shape")?,
        })
    }

    /// Only layer 0 may receive the early score tensors; every other
    /// tensor and downstream computation belongs to the late state.
    pub fn score_prediction(
        &self,
        early: &Model,
        input: &[f32],
        regime: ScoreRegime,
    ) -> Result<ScorePrediction, &'static str> {
        if self.schedule != AttentionSchedule::Dense
            || early.schedule != AttentionSchedule::Dense
            || self.config != early.config
            || self.initialization_seed != early.initialization_seed
            || self.config.sequence != 8
            || self.config.layers != 2
            || self.config.relation != Relation::Ring
            || early.parameters.iter().any(|v| !v.is_finite())
        {
            return Err("invalid score-state profile");
        }
        let base = if regime == ScoreRegime::EarlyIdentity {
            early
        } else {
            self
        };
        let (tape, _, layers) =
            base.forward_inner(input, None, Some((early, regime)), None, None)?;
        Ok(ScorePrediction {
            output: tape.output,
            layers: layers.try_into().map_err(|_| "score trace layer shape")?,
        })
    }

    fn forward_inner(
        &self,
        input: &[f32],
        routing: Option<RoutingRegime>,
        scoring: Option<(&Model, ScoreRegime)>,
        support: Option<FrozenSupport>,
        anchor: Option<&[f32]>,
    ) -> Result<(Tape, Vec<RoutingLayerTrace>, Vec<ScoreLayerTrace>), &'static str> {
        self.forward_inner_schedule(
            input,
            routing,
            scoring,
            support.map(FrozenSupport::schedule),
            anchor,
            false,
        )
    }

    fn forward_inner_schedule(
        &self,
        input: &[f32],
        routing: Option<RoutingRegime>,
        scoring: Option<(&Model, ScoreRegime)>,
        support: Option<AttentionSchedule>,
        anchor: Option<&[f32]>,
        selective: bool,
    ) -> Result<(Tape, Vec<RoutingLayerTrace>, Vec<ScoreLayerTrace>), &'static str> {
        self.forward_inner_schedule_normalization(input,routing,scoring,support,anchor,selective,
            self.normalization_policy,self.normalization_policy)
    }

    /// The historical training/evaluation API above still uses the model's
    /// own policy. Only the immutable paired diagnostic selects independent
    /// internal and final rules; no state or learned weight is changed.
    fn forward_inner_schedule_normalization(
        &self,
        input: &[f32],
        routing: Option<RoutingRegime>,
        scoring: Option<(&Model, ScoreRegime)>,
        support: Option<AttentionSchedule>,
        anchor: Option<&[f32]>,
        selective: bool,
        internal_policy: NormalizationPolicy,
        final_policy: NormalizationPolicy,
    ) -> Result<(Tape, Vec<RoutingLayerTrace>, Vec<ScoreLayerTrace>), &'static str> {
        let n = self.config.sequence;
        let d = self.config.width;
        let m = self.config.inner;
        if anchor.is_some_and(|a| {
            support.is_none()
                || routing.is_some()
                || scoring.is_some()
                || a.len() != self.config.layers * self.config.heads * 3
                || a.iter().any(|v| !v.is_finite())
        }) {
            return Err("unsupported effective bias overlay path");
        }
        if input.len() != n * 2 || input.iter().chain(&self.parameters).any(|v| !v.is_finite()) {
            return Err("invalid model/input");
        }
        let mut hidden = linear(input, self.values(&self.embedding), n, 2, d);
        let position_scale = if self.config.position_rows() == 1 {
            1.0 / (n as f32).sqrt()
        } else {
            1.0
        };
        if self.config.position_rows() > 0 {
            for i in 0..n {
                for f in 0..d {
                    hidden[i * d + f] += position_scale
                        * self.values(&self.positions)[(if self.config.position_rows() == 1 {
                            0
                        } else {
                            i
                        }) * d
                            + f];
                }
            }
        }
        let mut blocks = Vec::new();
        let mut trace = Vec::new();
        let mut score_trace = Vec::new();
        let scales = self.config.relation_scales();
        for (layer, block) in self.blocks.iter().enumerate() {
            let first = normalize_with_policy(&hidden, self.values(&block.norm1), n, d, internal_policy)?;
            let q = linear(&first.output, self.values(&block.q), n, d, d);
            let k = linear(&first.output, self.values(&block.k), n, d, d);
            let v = linear(&first.output, self.values(&block.v), n, d, d);
            let mut attention = attention(
                &self.config,
                support.unwrap_or(self.schedule).layer(layer),
                &q,
                &k,
                &v,
                self.values(&block.bias),
                &scales,
                anchor
                    .filter(|_| {
                        !selective
                            || support.unwrap_or(self.schedule).layer(layer)
                                == AttentionSupport::Global
                    })
                    .map(|a| {
                        &a[layer * self.config.heads * 3..(layer + 1) * self.config.heads * 3]
                    }),
            )?;
            if let Some(regime) = routing {
                let routed =
                    route_local_attention(&self.config, &attention, &v, regime.operation(layer))?;
                // This is the actual contraction consumed by W_O, not
                // a diagnostic forward pass. Later blocks recompute from
                // the new hidden state. Identity retains the original
                // probability and contraction bit patterns.
                attention
                    .probability
                    .clone_from(&routed.probabilities_after);
                attention.output.clone_from(&routed.contraction_after);
                trace.push(routed);
            }
            if let Some((early, regime)) = scoring {
                let b = bias_rows(&self.config, self.values(&block.bias), &scales);
                let s = content_scores(&self.config, &q, &k);
                let (delta_b, delta_s) = if layer == 0 && regime != ScoreRegime::EarlyIdentity {
                    let old = &early.blocks[0];
                    let old_q = linear(&first.output, early.values(&old.q), n, d, d);
                    let old_k = linear(&first.output, early.values(&old.k), n, d, d);
                    (
                        centered_difference(
                            &bias_rows(&self.config, early.values(&old.bias), &scales),
                            &b,
                            n,
                        ),
                        centered_difference(&content_scores(&self.config, &old_q, &old_k), &s, n),
                    )
                } else {
                    (vec![0.0; b.len()], vec![0.0; s.len()])
                };
                let (use_b, use_s, permute) = regime.components();
                let mut delta: Vec<f32> = delta_b
                    .iter()
                    .zip(&delta_s)
                    .map(|(&db, &ds)| {
                        (if use_b { db } else { 0.0 }) + (if use_s { ds } else { 0.0 })
                    })
                    .collect();
                if permute {
                    for (row_index, row) in delta.chunks_exact_mut(n).enumerate() {
                        let query = row_index % n;
                        row.swap((query + 1) % n, (query + 2) % n);
                        row.swap((query + n - 1) % n, (query + n - 2) % n);
                    }
                }
                let after = if delta.iter().all(|&x| x == 0.0) {
                    AttentionTape {
                        probability: attention.probability.clone(),
                        output: attention.output.clone(),
                    }
                } else {
                    displaced_attention(&self.config, &s, &b, &delta, &v)?
                };
                score_trace.push(ScoreLayerTrace {
                    hidden: hidden.clone(),
                    normalized: first.output.clone(),
                    b,
                    s,
                    delta_b,
                    delta_s,
                    delta,
                    probabilities_before: attention.probability.clone(),
                    probabilities_after: after.probability.clone(),
                    local_values: v.clone(),
                    contraction_before: attention.output.clone(),
                    contraction_after: after.output.clone(),
                });
                attention = after;
            }
            let projected = linear(&attention.output, self.values(&block.o), n, d, d);
            let residual = add(&hidden, &projected);
            let second = normalize_with_policy(&residual, self.values(&block.norm2), n, d, internal_policy)?;
            let preactivation = linear(&second.output, self.values(&block.up), n, d, m);
            if preactivation
                .iter()
                .any(|value| !value.is_finite() || !(value * value * value).is_finite())
            {
                return Err("nonfinite GELU input/intermediate");
            }
            let activated = preactivation.iter().map(|&x| gelu(x).0).collect::<Vec<_>>();
            let feedforward = linear(&activated, self.values(&block.down), n, m, d);
            hidden = add(&residual, &feedforward);
            blocks.push(BlockTape {
                first,
                q,
                k,
                v,
                attention,
                second,
                preactivation,
                activated,
            });
        }
        let final_norm = normalize_with_policy(&hidden, self.values(&self.final_norm), n, d, final_policy)?;
        let output = linear(&final_norm.output, self.values(&self.readout), n, d, 1);
        if output.iter().any(|v| !v.is_finite()) {
            return Err("nonfinite prediction");
        }
        Ok((
            Tape {
                blocks,
                final_antecedent: hidden,
                final_norm,
                output,
            },
            trace,
            score_trace,
        ))
    }
    fn backward(&self, input: &[f32], tape: &Tape, output_gradient: &[f32]) -> Vec<f32> {
        let n = self.config.sequence;
        let d = self.config.width;
        let m = self.config.inner;
        let mut gradients = vec![0.0; self.parameters.len()];
        let norm_gradient = linear_backward(
            &tape.final_norm.output,
            self.values(&self.readout),
            output_gradient,
            &mut gradients[self.readout.range.clone()],
            n,
            d,
            1,
        );
        let mut hidden_gradient = normalize_backward(
            &tape.final_norm,
            self.values(&self.final_norm),
            &norm_gradient,
            &mut gradients[self.final_norm.range.clone()],
            n,
            d,
        );
        let scales = self.config.relation_scales();
        for (layer, (block, cache)) in self.blocks.iter().zip(&tape.blocks).enumerate().rev() {
            let activation_gradient = linear_backward(
                &cache.activated,
                self.values(&block.down),
                &hidden_gradient,
                &mut gradients[block.down.range.clone()],
                n,
                m,
                d,
            );
            let preactivation_gradient = activation_gradient
                .iter()
                .zip(&cache.preactivation)
                .map(|(g, x)| g * gelu(*x).1)
                .collect::<Vec<_>>();
            let second_gradient = linear_backward(
                &cache.second.output,
                self.values(&block.up),
                &preactivation_gradient,
                &mut gradients[block.up.range.clone()],
                n,
                d,
                m,
            );
            let residual_gradient = add(
                &hidden_gradient,
                &normalize_backward(
                    &cache.second,
                    self.values(&block.norm2),
                    &second_gradient,
                    &mut gradients[block.norm2.range.clone()],
                    n,
                    d,
                ),
            );
            let joined_gradient = linear_backward(
                &cache.attention.output,
                self.values(&block.o),
                &residual_gradient,
                &mut gradients[block.o.range.clone()],
                n,
                d,
                d,
            );
            let (qg, kg, vg) = attention_backward(
                &self.config,
                self.schedule.layer(layer),
                cache,
                &joined_gradient,
                &mut gradients[block.bias.range.clone()],
                &scales,
            );
            let mut first_gradient = vec![0.0; n * d];
            for (tensor, gradient) in [(&block.q, qg), (&block.k, kg), (&block.v, vg)] {
                first_gradient = add(
                    &first_gradient,
                    &linear_backward(
                        &cache.first.output,
                        self.values(tensor),
                        &gradient,
                        &mut gradients[tensor.range.clone()],
                        n,
                        d,
                        d,
                    ),
                );
            }
            hidden_gradient = add(
                &residual_gradient,
                &normalize_backward(
                    &cache.first,
                    self.values(&block.norm1),
                    &first_gradient,
                    &mut gradients[block.norm1.range.clone()],
                    n,
                    d,
                ),
            );
        }
        let position_rows = self.config.position_rows();
        if position_rows > 0 {
            let scale = if position_rows == 1 {
                1.0 / (n as f32).sqrt()
            } else {
                1.0
            };
            for i in 0..n {
                for f in 0..d {
                    gradients[self.positions.range.start
                        + (if position_rows == 1 { 0 } else { i }) * d
                        + f] += scale * hidden_gradient[i * d + f];
                }
            }
        }
        linear_backward(
            input,
            self.values(&self.embedding),
            &hidden_gradient,
            &mut gradients[self.embedding.range.clone()],
            n,
            2,
            d,
        );
        gradients
    }
}
fn add(a: &[f32], b: &[f32]) -> Vec<f32> {
    a.iter().zip(b).map(|(a, b)| a + b).collect()
}
fn linear(input: &[f32], weight: &[f32], rows: usize, features: usize, outputs: usize) -> Vec<f32> {
    let mut result = vec![0.0; rows * outputs];
    for i in 0..rows {
        for k in 0..features {
            let value = input[i * features + k];
            for j in 0..outputs {
                result[i * outputs + j] += value * weight[k * outputs + j];
            }
        }
    }
    result
}
fn linear_backward(
    input: &[f32],
    weight: &[f32],
    upstream: &[f32],
    gradient: &mut [f32],
    rows: usize,
    features: usize,
    outputs: usize,
) -> Vec<f32> {
    let mut result = vec![0.0; rows * features];
    for i in 0..rows {
        for k in 0..features {
            for j in 0..outputs {
                let delta = upstream[i * outputs + j];
                gradient[k * outputs + j] += input[i * features + k] * delta;
                result[i * features + k] += weight[k * outputs + j] * delta;
            }
        }
    }
    result
}
struct NormTape {
    policy: NormalizationPolicy,
    denominator_direction: Vec<f32>,
    mean_energy: f64,
    total_energy: f64,
    standardized: Vec<f32>,
    inverse_std: Vec<f32>,
    output: Vec<f32>,
}
const EPSILON: f32 = 1e-5;
fn normalize_with_policy(
    input: &[f32],
    weight: &[f32],
    rows: usize,
    d: usize,
    policy: NormalizationPolicy,
) -> Result<NormTape, &'static str> {
    let mut standardized = vec![0.0; rows * d];
    let mut inverse_std = vec![0.0; rows];
    let mut output = vec![0.0; rows * d];
    let mut denominator_direction = if policy==NormalizationPolicy::CenteredRms {vec![0.0; rows*d]} else {Vec::new()};
    let mut mean_energy=0.0;let mut total_energy=0.0;
    for i in 0..rows {
        let row = &input[i * d..(i + 1) * d];
        let mean = row.iter().sum::<f32>() / d as f32;
        let variance = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / d as f32;
        if !mean.is_finite() || !variance.is_finite() {
            return Err("nonfinite normalization statistics");
        }
        let second_moment = if policy==NormalizationPolicy::CenteredVariance {variance} else {row.iter().map(|x|x*x).sum::<f32>() / d as f32};
        if !second_moment.is_finite() {return Err("nonfinite channel second moment");}
        mean_energy+=f64::from(mean).powi(2);total_energy+=f64::from(mean).powi(2)+f64::from(variance);
        inverse_std[i] = 1.0 / (second_moment + EPSILON).sqrt();
        for f in 0..d {
            let value = (if policy==NormalizationPolicy::UncenteredRms {row[f]} else {row[f]-mean}) * inverse_std[i];
            if policy==NormalizationPolicy::CenteredRms {denominator_direction[i*d+f]=row[f]*inverse_std[i];}
            standardized[i * d + f] = value;
            output[i * d + f] = value * weight[f] + weight[d + f];
        }
    }
    if output.iter().any(|value| !value.is_finite()) {
        return Err("nonfinite normalization output");
    }
    Ok(NormTape {
        policy, denominator_direction, mean_energy, total_energy,
        standardized,
        inverse_std,
        output,
    })
}
// For z=(x-mean)/sigma and q=dy*gamma,
// dx=(q - mean(q) - z*mean(q*z))/sigma.
fn normalize_backward(
    cache: &NormTape,
    weight: &[f32],
    upstream: &[f32],
    gradient: &mut [f32],
    rows: usize,
    d: usize,
) -> Vec<f32> {
    let mut result = vec![0.0; rows * d];
    for i in 0..rows {
        let mut mean = 0.0;
        let mut correlation = 0.0;
        for f in 0..d {
            let idx = i * d + f;
            let q = upstream[idx] * weight[f];
            mean += q;
            correlation += q * cache.standardized[idx];
            gradient[f] += upstream[idx] * cache.standardized[idx];
            gradient[d + f] += upstream[idx];
        }
        for f in 0..d {
            let idx = i * d + f;
            // The input derivative for N=x-μ or x and D=sqrt(E[x²]+ε)
            // uses the direction x/D when differentiating D. In the
            // centered-variance branch preserve the historical arithmetic.
            let removed_mean = if cache.policy==NormalizationPolicy::UncenteredRms {0.0} else {mean};
            let denominator_direction = if cache.policy==NormalizationPolicy::CenteredRms {
                cache.denominator_direction[idx]
            } else {cache.standardized[idx]};
            result[idx] = cache.inverse_std[i]
                * (upstream[idx] * weight[f]
                    - (removed_mean + denominator_direction * correlation) / d as f32);
        }
    }
    result
}
fn gelu(x: f32) -> (f32, f32) {
    let a = 0.7978845608_f32;
    let b = 0.044715_f32;
    let tanh = (a * (x + b * x * x * x)).tanh();
    (
        0.5 * x * (1.0 + tanh),
        0.5 * (1.0 + tanh) + 0.5 * x * (1.0 - tanh * tanh) * a * (1.0 + 3.0 * b * x * x),
    )
}
struct AttentionTape {
    probability: Vec<f32>,
    output: Vec<f32>,
}
fn attention(
    config: &Config,
    support: AttentionSupport,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    bias: &[f32],
    scales: &[f32],
    anchored_dormant: Option<&[f32]>,
) -> Result<AttentionTape, &'static str> {
    if q.iter().chain(k).chain(v).any(|value| !value.is_finite()) {
        return Err("nonfinite attention projection");
    }
    let n = config.sequence;
    let d = config.width;
    let h = config.heads;
    let width = d / h;
    let scale = 1.0 / (width as f32).sqrt();
    let mut probability = vec![0.0; h * n * n];
    let mut output = vec![0.0; n * d];
    for head in 0..h {
        for i in 0..n {
            let row = &mut probability[(head * n + i) * n..(head * n + i + 1) * n];
            for j in 0..n {
                if !support.allows(n, i, j) {
                    row[j] = f32::NEG_INFINITY;
                    continue;
                }
                let score = (0..width)
                    .map(|f| q[i * d + head * width + f] * k[j * d + head * width + f])
                    .sum::<f32>()
                    * scale;
                row[j] = score
                    + if config.slots() > 0 {
                        let slot = config.slot(i, j);
                        if let Some(overlay) = anchored_dormant.filter(|_| (3..=5).contains(&slot))
                        {
                            overlay[head * 3 + slot - 3]
                        } else {
                            bias[head * config.slots() + slot] * scales[slot]
                        }
                    } else {
                        0.0
                    };
            }
            if row
                .iter()
                .enumerate()
                .any(|(j, value)| support.allows(n, i, j) && !value.is_finite())
            {
                return Err("nonfinite attention score");
            }
            let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0;
            for (j, value) in row.iter_mut().enumerate() {
                if support.allows(n, i, j) {
                    *value = (*value - max).exp();
                    sum += *value;
                } else {
                    *value = 0.0;
                }
            }
            for (j, p) in row.iter_mut().enumerate() {
                if !support.allows(n, i, j) {
                    continue;
                }
                *p /= sum;
                for f in 0..width {
                    output[i * d + head * width + f] += *p * v[j * d + head * width + f];
                }
            }
        }
    }
    if output.iter().any(|value| !value.is_finite()) {
        return Err("nonfinite attention output");
    }
    Ok(AttentionTape {
        probability,
        output,
    })
}
/// Identical numerical conventions to ordinary attention, but retain
/// the two additive score terms instead of overwriting them in softmax.
fn content_scores(config: &Config, q: &[f32], k: &[f32]) -> Vec<f32> {
    let n = config.sequence;
    let d = config.width;
    let width = d / config.heads;
    let scale = 1.0 / (width as f32).sqrt();
    let mut scores = Vec::with_capacity(config.heads * n * n);
    for head in 0..config.heads {
        for i in 0..n {
            for j in 0..n {
                scores.push(
                    (0..width)
                        .map(|f| q[i * d + head * width + f] * k[j * d + head * width + f])
                        .sum::<f32>()
                        * scale,
                );
            }
        }
    }
    scores
}
fn bias_rows(config: &Config, bias: &[f32], scales: &[f32]) -> Vec<f32> {
    let n = config.sequence;
    let mut rows = Vec::with_capacity(config.heads * n * n);
    for head in 0..config.heads {
        for i in 0..n {
            for j in 0..n {
                let slot = config.slot(i, j);
                rows.push(bias[head * config.slots() + slot] * scales[slot]);
            }
        }
    }
    rows
}
fn centered_difference(early: &[f32], late: &[f32], n: usize) -> Vec<f32> {
    let mut result = early
        .iter()
        .zip(late)
        .map(|(a, b)| a - b)
        .collect::<Vec<_>>();
    for row in result.chunks_exact_mut(n) {
        let mean = row.iter().sum::<f32>() / n as f32;
        for value in row {
            *value -= mean;
        }
    }
    result
}
fn displaced_attention(
    config: &Config,
    s: &[f32],
    b: &[f32],
    delta: &[f32],
    v: &[f32],
) -> Result<AttentionTape, &'static str> {
    let n = config.sequence;
    let d = config.width;
    let width = d / config.heads;
    let mut probability = s
        .iter()
        .zip(b)
        .zip(delta)
        .map(|((&s, &b), &delta)| (s + b) + delta)
        .collect::<Vec<_>>();
    let mut output = vec![0.0; n * d];
    for (row_index, row) in probability.chunks_exact_mut(n).enumerate() {
        let head = row_index / n;
        let query = row_index % n;
        if row.iter().any(|v| !v.is_finite()) {
            return Err("nonfinite displaced score");
        }
        let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0;
        for value in row.iter_mut() {
            *value = (*value - max).exp();
            sum += *value;
        }
        for (key, p) in row.iter_mut().enumerate() {
            *p /= sum;
            for feature in 0..width {
                output[query * d + head * width + feature] +=
                    *p * v[key * d + head * width + feature];
            }
        }
    }
    if output.iter().any(|v| !v.is_finite()) {
        return Err("nonfinite displaced contraction");
    }
    Ok(AttentionTape {
        probability,
        output,
    })
}

/// Operate on a locally computed, normalized probability row. The same
/// original V tensor is used by both contractions. The off-target operation
/// changes only the ±2 slots; compensation transposes both p and the lookup
/// address of V at ±1 while preserving original-key accumulation order.
fn route_local_attention(
    config: &Config,
    ordinary: &AttentionTape,
    values: &[f32],
    operation: LocalRouting,
) -> Result<RoutingLayerTrace, &'static str> {
    let n = config.sequence;
    let d = config.width;
    let h = config.heads;
    let width = d / h;
    if n < 5
        || ordinary.probability.len() != h * n * n
        || ordinary.output.len() != n * d
        || values.len() != n * d
        || ordinary
            .probability
            .iter()
            .chain(&ordinary.output)
            .chain(values)
            .any(|value| !value.is_finite())
    {
        return Err("invalid local routing trace");
    }
    let mut probabilities_after = ordinary.probability.clone();
    let mut value_addresses = (0..n).cycle().take(n * n).collect::<Vec<_>>();
    let mut accumulation_order = value_addresses.clone();

    let delta = match operation {
        LocalRouting::Identity => None,
        LocalRouting::True | LocalRouting::Compensated => Some(1),
        LocalRouting::Off => Some(2),
    };
    if let Some(delta) = delta {
        for query in 0..n {
            let forward = (query + delta) % n;
            let reverse = (query + n - delta) % n;
            if forward == reverse || forward == query || reverse == query {
                return Err("invalid routing transposition");
            }
            for head in 0..h {
                let offset = (head * n + query) * n;
                probabilities_after.swap(offset + forward, offset + reverse);
            }
            if operation == LocalRouting::Compensated {
                let offset = query * n;
                value_addresses.swap(offset + forward, offset + reverse);
                accumulation_order.swap(offset + forward, offset + reverse);
            }
        }
    }

    let contraction_after = if operation == LocalRouting::Identity {
        ordinary.output.clone()
    } else {
        let mut result = vec![0.0; n * d];
        for head in 0..h {
            for query in 0..n {
                for &slot in &accumulation_order[query * n..(query + 1) * n] {
                    let p = probabilities_after[(head * n + query) * n + slot];
                    let value_key = value_addresses[query * n + slot];
                    for f in 0..width {
                        result[query * d + head * width + f] +=
                            p * values[value_key * d + head * width + f];
                    }
                }
            }
        }
        result
    };
    if contraction_after.iter().any(|value| !value.is_finite()) {
        return Err("nonfinite routed attention output");
    }
    if operation == LocalRouting::Compensated
        && contraction_after
            .iter()
            .zip(&ordinary.output)
            .any(|(a, b)| a.to_bits() != b.to_bits())
    {
        return Err("compensated routing contraction changed");
    }
    Ok(RoutingLayerTrace {
        probabilities_before: ordinary.probability.clone(),
        probabilities_after,
        local_values: values.to_vec(),
        contraction_before: ordinary.output.clone(),
        contraction_after,
        value_addresses,
        accumulation_order,
    })
}

// dP=dH V^T; dS=P*(dP-<P,dP>); dQ=dS K/sqrt(dh),
// dK=dS^T Q/sqrt(dh), dV=P^T dH. Bias gradients sum through
// the orthonormal pair-orbit basis, not an arbitrary orbit average.
fn attention_backward(
    config: &Config,
    support: AttentionSupport,
    cache: &BlockTape,
    upstream: &[f32],
    bias_gradient: &mut [f32],
    scales: &[f32],
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let n = config.sequence;
    let d = config.width;
    let h = config.heads;
    let width = d / h;
    let scale = 1.0 / (width as f32).sqrt();
    let mut q = vec![0.0; n * d];
    let mut k = q.clone();
    let mut v = q.clone();
    let mut dp = vec![0.0; n];
    for head in 0..h {
        for i in 0..n {
            let row = &cache.attention.probability[(head * n + i) * n..(head * n + i + 1) * n];
            for j in 0..n {
                dp[j] = 0.0;
                if !support.allows(n, i, j) {
                    continue;
                }
                for f in 0..width {
                    let a = i * d + head * width + f;
                    let b = j * d + head * width + f;
                    dp[j] += upstream[a] * cache.v[b];
                    v[b] += row[j] * upstream[a];
                }
            }
            let dot = row.iter().zip(&dp).map(|(p, g)| p * g).sum::<f32>();
            for j in 0..n {
                if !support.allows(n, i, j) {
                    continue;
                }
                let ds = row[j] * (dp[j] - dot);
                if config.slots() > 0 {
                    let slot = config.slot(i, j);
                    bias_gradient[head * config.slots() + slot] += ds * scales[slot];
                }
                for f in 0..width {
                    let a = i * d + head * width + f;
                    let b = j * d + head * width + f;
                    q[a] += ds * scale * cache.k[b];
                    k[b] += ds * scale * cache.q[a];
                }
            }
        }
    }
    (q, k, v)
}
struct BlockTape {
    first: NormTape,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attention: AttentionTape,
    second: NormTape,
    preactivation: Vec<f32>,
    activated: Vec<f32>,
}
struct Tape {
    blocks: Vec<BlockTape>,
    final_antecedent: Vec<f32>,
    final_norm: NormTape,
    output: Vec<f32>,
}

/// Explicit trace of attention probabilities, in layer/head/query/key order.
/// The independent evaluator owns the scientific reduction of this trace.
#[derive(Clone, Debug)]
pub struct AttentionProbabilities {
    pub layers: usize,
    pub heads: usize,
    pub sequence: usize,
    pub probabilities: Vec<f32>,
}
/// Two exact final-site operators on the SAME retained antecedent.
/// Only one actual internal forward is performed. The centered final readout
/// is taken from that tape; uncentered final norm and linear readout are
/// additional computations on the identical stored hidden rows.
pub struct FinalMeanPair {
    pub centered: Vec<f32>,
    pub uncentered: Vec<f32>,
    pub direct_algebra: Vec<f64>,
    pub mean: Vec<f32>,
    pub inverse: Vec<f32>,
    pub gamma_readout_dot: f64,
    pub maximum_discrepancy: f64,
    pub maximum_guard: f64,
    pub antecedent_digest: [u8;32],
    pub inverse_denominator_digest: [u8;32],
    pub attention: AttentionProbabilities,
}

impl Model {
    /// Initialize only the zero-valued trainable signed circular pair-orbit
    /// coordinates. No new parameter, mask, fixed route, optimizer change,
    /// or content/absolute-value initialization is introduced.
    pub fn initialize_signed_lag_cue(&mut self, lag: usize, beta: f32) -> Result<(), &'static str> {
        let n = self.config.sequence;
        if !matches!(
            self.config.relation,
            Relation::Ring | Relation::Conjugate(_)
        ) || lag == 0
            || lag >= n
            || !beta.is_finite()
            || !(0.0..=4.0).contains(&beta)
            || beta == 0.0
        {
            return Err("unsupported signed-lag cue");
        }
        // Reject accidental post-initialization writes.
        if self
            .blocks
            .iter()
            .any(|block| self.values(&block.bias).iter().any(|&v| v != 0.0))
        {
            return Err("signed-lag cue requires untouched zero-initialized relative biases");
        }
        let coordinates = (0..n)
            .map(|slot| {
                beta * ((if slot == lag { 1.0 } else { 0.0 }) - 1.0 / n as f32) * (n as f32).sqrt()
            })
            .collect::<Vec<_>>();
        for block in &self.blocks {
            for head in 0..self.config.heads {
                let start = block.bias.range.start + head * n;
                self.parameters[start..start + n].copy_from_slice(&coordinates);
            }
        }
        Ok(())
    }
    /// Actual effective logit bias, exposing mapping for independent checks.
    pub fn effective_relative_bias(
        &self,
        layer: usize,
        head: usize,
        query: usize,
        key: usize,
    ) -> Result<f32, &'static str> {
        if layer >= self.config.layers
            || head >= self.config.heads
            || query >= self.config.sequence
            || key >= self.config.sequence
        {
            return Err("relative bias coordinate outside shape");
        }
        if self.config.slots() == 0 {
            return Ok(0.0);
        }
        let slot = self.config.slot(query, key);
        let scales = self.config.relation_scales();
        Ok(self.values(&self.blocks[layer].bias)[head * self.config.slots() + slot] * scales[slot])
    }


    /// Evaluate a frozen B/C-trained model's internal channels using one of
    /// the two RMS-denominator modes, then compare the two final numerators.
    /// This is not a training method and cannot update parameters or moments.
    pub fn predict_with_final_mean_pair(
        &self,input:&[f32],internal:NormalizationPolicy,
    ) -> Result<FinalMeanPair,&'static str>{
        use sha2::{Digest,Sha256};
        use NormalizationPolicy::{CenteredRms,UncenteredRms};
        if !matches!(self.normalization_policy,CenteredRms|UncenteredRms)
            || !matches!(internal,CenteredRms|UncenteredRms)
            || FrozenSupport::from_schedule(self.schedule)?!=FrozenSupport::Ll2 {
            return Err("only source-conditioned LL2 B/C evaluation");
        }
        let (tape,_,_)=self.forward_inner_schedule_normalization(input,None,None,
            None,None,false,internal,CenteredRms)?;
        let n=self.config.sequence;let d=self.config.width;
        let affine=self.values(&self.final_norm);let weight=self.values(&self.readout);
        let alternate=normalize_with_policy(&tape.final_antecedent,affine,n,d,UncenteredRms)?;
        if tape.final_norm.inverse_std.iter().zip(&alternate.inverse_std).any(|(a,b)|a.to_bits()!=b.to_bits()){
            return Err("same antecedent final RMS denominator differed");
        }
        let other=linear(&alternate.output,weight,n,d,1);
        let gamma_weight=affine[..d].iter().zip(weight).map(|(&a,&w)|f64::from(a)*f64::from(w)).sum::<f64>();
        let mut direct=Vec::with_capacity(n);
        let mut means=Vec::with_capacity(n);
        let mut max_error=0.0_f64;let mut max_guard=0.0_f64;
        for i in 0..n {
            let row=&tape.final_antecedent[i*d..(i+1)*d];
            let native_mean=row.iter().sum::<f32>()/d as f32;means.push(native_mean);
            let stored_mean=f64::from(native_mean);
            let inverse=f64::from(tape.final_norm.inverse_std[i]);
            // Exact-real identity evaluated using actual native f32 operands;
            // two f32 affine and dot-product reductions introduce rounding.
            let expected=stored_mean*inverse*gamma_weight;
            let actual=f64::from(other[i])-f64::from(tape.output[i]);
            let scale=row.iter().enumerate().map(|(j,&x)|{
                let gamma=f64::from(affine[j]);let beta=f64::from(affine[d+j]);let w=f64::from(weight[j]);
                ((f64::from(x).abs()+stored_mean.abs())*inverse.abs()*gamma.abs()+beta.abs())*w.abs()
            }).sum::<f64>();
            // Conservative explicit floating-point guard, not a proof of
            // exact f32 equality of the different operation orderings.
            let guard=16.0*f64::from(f32::EPSILON)*(d as f64+8.0)*(scale+1e-12);
            let error=(expected-actual).abs();
            if !expected.is_finite()||!scale.is_finite()||!actual.is_finite()||error>guard{
                return Err("final mean term failed native arithmetic guard");
            }
            max_error=max_error.max(error);max_guard=max_guard.max(guard);direct.push(expected);
        }
        let mut antecedent_hash=Sha256::new();antecedent_hash.update(b"transformer-symmetry:q4-final-antecedent-v1\0");
        for x in tape.final_antecedent {antecedent_hash.update(x.to_bits().to_le_bytes());}
        let mut inverse_hash=Sha256::new();inverse_hash.update(b"transformer-symmetry:q4-final-rms-inverse-v1\0");
        for x in &tape.final_norm.inverse_std {inverse_hash.update(x.to_bits().to_le_bytes());}
        let attention=AttentionProbabilities{layers:self.config.layers,heads:self.config.heads,sequence:n,
            probabilities:tape.blocks.into_iter().flat_map(|b|b.attention.probability).collect()};
        Ok(FinalMeanPair{centered:tape.output,uncentered:other,direct_algebra:direct,mean:means,inverse:tape.final_norm.inverse_std,gamma_readout_dot:gamma_weight,maximum_discrepancy:max_error,maximum_guard:max_guard,
            antecedent_digest:antecedent_hash.finalize().into(),inverse_denominator_digest:inverse_hash.finalize().into(),attention})
    }

    /// The actual ordinary forward, its attention trace, and pre-affine
    /// channel-mean and total energy at each normalization site. The scorer
    /// consumes these together; no second model forward is needed.
    pub fn predict_with_normalization_trace(
        &self, input: &[f32],
    ) -> Result<(Vec<f32>,AttentionProbabilities,Vec<[f64;2]>), &'static str> {
        let tape=self.forward(input)?;
        let mut norm=Vec::with_capacity(self.config.layers*2+1);
        for block in &tape.blocks {
            for site in [&block.first,&block.second] {norm.push([site.mean_energy,site.total_energy]);}
        }
        norm.push([tape.final_norm.mean_energy,tape.final_norm.total_energy]);
        let attention=AttentionProbabilities{
            layers:self.config.layers,heads:self.config.heads,sequence:self.config.sequence,
            probabilities:tape.blocks.into_iter().flat_map(|b|b.attention.probability).collect(),
        };
        Ok((tape.output,attention,norm))
    }

    /// Read the prediction and actual attention probabilities from one
    /// frozen forward execution, without a second model pass. No target or
    /// cue identity is supplied to the inference path.
    pub fn predict_with_attention(
        &self,
        input: &[f32],
    ) -> Result<(Vec<f32>, AttentionProbabilities), &'static str> {
        let tape = self.forward(input)?;
        Ok((
            tape.output,
            AttentionProbabilities {
                layers: self.config.layers,
                heads: self.config.heads,
                sequence: self.config.sequence,
                probabilities: tape
                    .blocks
                    .into_iter()
                    .flat_map(|block| block.attention.probability)
                    .collect(),
            },
        ))
    }

    /// Execute only the selected Boolean support on the frozen model.
    /// No replacement Model or mutable schedule exists here: all named
    /// tensor slices and every other operation are the original source.
    pub fn predict_with_frozen_support(
        &self,
        input: &[f32],
        operator: FrozenSupport,
    ) -> Result<(Vec<f32>, AttentionProbabilities), &'static str> {
        FrozenSupport::from_schedule(self.schedule)?.validate(&self.config)?;
        operator.validate(&self.config)?;
        let tape = self
            .forward_inner(input, None, None, Some(operator), None)?
            .0;
        Ok((
            tape.output,
            AttentionProbabilities {
                layers: self.config.layers,
                heads: self.config.heads,
                sequence: self.config.sequence,
                probabilities: tape
                    .blocks
                    .into_iter()
                    .flat_map(|block| block.attention.probability)
                    .collect(),
            },
        ))
    }

    /// Public correctness fixture only. Inspect the common first-layer raw
    /// score terms over ALL slots, including absent slots; this auxiliary
    /// computation is not part of the ordinary attention or Work counter.
    #[cfg(test)]
    pub(crate) fn first_layer_raw_scores(
        &self,
        input: &[f32],
    ) -> Result<(Vec<f32>, Vec<f32>), &'static str> {
        let tape = self.forward(input)?;
        let block = &tape.blocks[0];
        let score = content_scores(&self.config, &block.q, &block.k);
        let bias = bias_rows(
            &self.config,
            self.values(&self.blocks[0].bias),
            &self.config.relation_scales(),
        );
        Ok((score, bias))
    }
    pub fn attention_probabilities(
        &self,
        input: &[f32],
    ) -> Result<AttentionProbabilities, &'static str> {
        let tape = self.forward(input)?;
        Ok(AttentionProbabilities {
            layers: self.config.layers,
            heads: self.config.heads,
            sequence: self.config.sequence,
            probabilities: tape
                .blocks
                .into_iter()
                .flat_map(|block| block.attention.probability)
                .collect(),
        })
    }
}

/// Measured effective coordinates of one layer/head, in ring lag order
/// [3,4,5]. The arithmetic is an f64 promotion of already-rounded native
/// f32 raw×scale, followed by one f32 RNE conversion for each dormant slot.
#[derive(Clone, Debug, PartialEq)]
pub struct AnchoredBiasHead {
    pub active_mean_shift: f64,
    pub initial_effective_bits: [u32; 3],
    pub anchored_effective_bits: [u32; 3],
}

/// Closed evaluator-only overlay. No caller-supplied array of logits, no
/// mutable model, optimizer, or checkpoint representation. The policy borrows
/// exactly the source model, so it cannot be applied to a different state.
pub struct AnchoredDormantBias<'a> {
    source: &'a Model,
    effective: Vec<f32>,
    witness: Vec<AnchoredBiasHead>,
}
impl<'a> AnchoredDormantBias<'a> {
    pub(crate) fn source(&self) -> &Model {
        self.source
    }
    pub fn witness(&self) -> &[AnchoredBiasHead] {
        &self.witness
    }
    pub fn predict(
        &self,
        input: &[f32],
        operator: FrozenSupport,
    ) -> Result<(Vec<f32>, AttentionProbabilities), &'static str> {
        operator.validate(self.source.config())?;
        let tape = self
            .source
            .forward_inner(input, None, None, Some(operator), Some(&self.effective))?
            .0;
        Ok((
            tape.output,
            AttentionProbabilities {
                layers: self.source.config.layers,
                heads: self.source.config.heads,
                sequence: self.source.config.sequence,
                probabilities: tape
                    .blocks
                    .into_iter()
                    .flat_map(|b| b.attention.probability)
                    .collect(),
            },
        ))
    }
}
impl Model {
    /// Model10 exact local source profile. This is a fixed deterministic
    /// completion of otherwise unobserved coordinates of the LL2 function.
    /// No state is copied into a replacement model, and no new raw parameter
    /// is recovered by division through the native scale.
    pub fn anchored_dormant_bias<'a>(
        &'a self,
        initial: &Model,
    ) -> Result<AnchoredDormantBias<'a>, &'static str> {
        FrozenSupport::Ll2.validate(&self.config)?;
        if self.schedule != FrozenSupport::Ll2.schedule()
            || initial.schedule != self.schedule
            || self.config != initial.config
            || self.initialization_seed != initial.initialization_seed
            || (self.config.width, self.config.heads, self.config.inner) != (32, 4, 64)
        {
            return Err("anchored completion requires exact local source shape and initialization");
        }
        let scales = self.config.relation_scales();
        let native_scale = 1.0 / 8.0_f32.sqrt();
        if scales.len() != 8 || scales.iter().any(|s| s.to_bits() != native_scale.to_bits()) {
            return Err("anchored native ring scale mismatch");
        }
        let mut effective = Vec::new();
        let mut witness = Vec::new();
        for layer in 0..self.config.layers {
            for head in 0..self.config.heads {
                let active_mean = |state: &Model| {
                    [0, 1, 2, 6, 7]
                        .into_iter()
                        .map(|lag| {
                            f64::from(
                                state.values(&state.blocks[layer].bias)[head * 8 + lag]
                                    * native_scale,
                            )
                        })
                        .sum::<f64>()
                        / 5.0
                };
                let active_mean_shift = active_mean(self) - active_mean(initial);
                if !active_mean_shift.is_finite() {
                    return Err("nonfinite anchored bias drift");
                }
                let mut initial_effective_bits = [0; 3];
                let mut anchored_effective_bits = [0; 3];
                for (index, lag) in [3, 4, 5].into_iter().enumerate() {
                    let raw = self.values(&self.blocks[layer].bias)[head * 8 + lag];
                    let raw0 = initial.values(&initial.blocks[layer].bias)[head * 8 + lag];
                    let b0 = raw0 * native_scale;
                    if raw.to_bits() != 0xbf07c3b6
                        || raw0.to_bits() != 0xbf07c3b6
                        || b0.to_bits() != 0xbe3fffff
                    {
                        return Err("anchored dormant source/initial native bits mismatch");
                    }
                    // Ordinary Rust float narrowing is RNE. No f32
                    // intermediate addition and no division by the scale.
                    let anchored = if active_mean_shift == 0.0 {
                        b0
                    } else {
                        (f64::from(b0) + active_mean_shift) as f32
                    };
                    if !anchored.is_finite() {
                        return Err("nonfinite anchored effective coordinate");
                    }
                    initial_effective_bits[index] = b0.to_bits();
                    anchored_effective_bits[index] = anchored.to_bits();
                    effective.push(anchored);
                }
                witness.push(AnchoredBiasHead {
                    active_mean_shift,
                    initial_effective_bits,
                    anchored_effective_bits,
                });
            }
        }
        Ok(AnchoredDormantBias {
            source: self,
            effective,
            witness,
        })
    }
}

#[cfg(test)]
mod anchored_completion_tests {
    use super::*;
    fn source() -> Model {
        let config = Config {
            sequence: 8,
            width: 32,
            heads: 4,
            layers: 2,
            inner: 64,
            relation: Relation::Ring,
            position_values: PositionValues::Shared,
        };
        let mut model =
            Model::new_with_schedule(config, 81, FrozenSupport::Ll2.schedule()).unwrap();
        model.initialize_signed_lag_cue(1, 1.5).unwrap();
        model
    }
    fn bits(values: &[f32]) -> Vec<u32> {
        values.iter().map(|v| v.to_bits()).collect()
    }
    #[test]
    fn exact_t0_and_nonzero_anchor_does_not_change_any_dormant_source_bits() {
        let initial = source();
        let input = (0..16).map(|i| (i as f32 - 7.5) / 8.).collect::<Vec<_>>();
        let zero = initial.anchored_dormant_bias(&initial).unwrap();
        for head in zero.witness() {
            assert_eq!(head.active_mean_shift.to_bits(), 0.0f64.to_bits());
            assert_eq!(head.initial_effective_bits, [0xbe3fffff; 3]);
            assert_eq!(head.anchored_effective_bits, head.initial_effective_bits);
        }
        let (native, trace) = initial
            .predict_with_frozen_support(&input, FrozenSupport::Gg)
            .unwrap();
        let (anchor, anchor_trace) = zero.predict(&input, FrozenSupport::Gg).unwrap();
        assert_eq!(bits(&native), bits(&anchor));
        assert_eq!(
            bits(&trace.probabilities),
            bits(&anchor_trace.probabilities)
        );
        let mut late = initial.clone();
        let start = late.blocks[0].bias.range.start;
        late.parameters[start] += 0.125;
        let immutable = bits(late.parameters());
        let anchor = late.anchored_dormant_bias(&initial).unwrap();
        let shift = (f64::from(late.parameters[start] * (1.0 / 8.0_f32.sqrt()))
            - f64::from(initial.parameters[start] * (1.0 / 8.0_f32.sqrt())))
            / 5.;
        // The fixed ordered means (not a differently associated equivalent
        // sum) are the exact contract; compare the independent single-change
        // arithmetic within only f64 roundoff and then actual output bits.
        assert!((anchor.witness()[0].active_mean_shift - shift).abs() < 1e-15);
        let expected =
            (f64::from(f32::from_bits(0xbe3fffff)) + anchor.witness()[0].active_mean_shift) as f32;
        assert_eq!(
            anchor.witness()[0].anchored_effective_bits,
            [expected.to_bits(); 3]
        );
        assert_ne!(anchor.witness()[0].anchored_effective_bits, [0xbe3fffff; 3]);
        let (native, trace) = late
            .predict_with_frozen_support(&input, FrozenSupport::Ll2)
            .unwrap();
        let (anchored, anchored_trace) = anchor.predict(&input, FrozenSupport::Ll2).unwrap();
        assert_eq!(bits(&native), bits(&anchored));
        assert_eq!(
            bits(&trace.probabilities),
            bits(&anchored_trace.probabilities)
        );
        let (native, _) = late
            .predict_with_frozen_support(&input, FrozenSupport::Gg)
            .unwrap();
        let (anchored, _) = anchor.predict(&input, FrozenSupport::Gg).unwrap();
        assert_ne!(bits(&native), bits(&anchored));
        assert_eq!(bits(late.parameters()), immutable);
        let mut corrupt = late.clone();
        corrupt.parameters[start + 3] += 0.1;
        assert!(corrupt.anchored_dormant_bias(&initial).is_err());
    }
    #[test]
    fn arbitrary_private_dormant_overlay_is_ll_function_invariant() {
        let m = source();
        let input = [0.25; 16];
        let reference = m
            .forward_inner(&input, None, None, Some(FrozenSupport::Ll2), None)
            .unwrap()
            .0;
        // Test the actual private overlay selector, NOT a public arbitrary
        // intervention API. Every dormant slot is unrelated and large.
        let arbitrary = (0..24).map(|i| (i as f32 - 12.) * 7.).collect::<Vec<_>>();
        let altered = m
            .forward_inner(
                &input,
                None,
                None,
                Some(FrozenSupport::Ll2),
                Some(&arbitrary),
            )
            .unwrap()
            .0;
        assert_eq!(bits(&reference.output), bits(&altered.output));
        for (lhs, rhs) in reference.blocks.iter().zip(altered.blocks) {
            assert_eq!(
                bits(&lhs.attention.probability),
                bits(&rhs.attention.probability)
            );
        }
        assert!(
            m.forward_inner(&input, None, None, None, Some(&arbitrary))
                .is_err()
        );
        assert!(
            m.forward_inner(
                &input,
                Some(RoutingRegime::Identity),
                None,
                Some(FrozenSupport::Gg),
                Some(&arbitrary)
            )
            .is_err()
        );
    }
}

/// Model11 evaluator-only ordered layer supports. This type has no
/// training/RunSpec serialization path; FrozenSupport remains exactly GG
/// and LL2. GL and LG differ in first-layer arrival despite equal path
/// counts, and each actual forward recomputes layer 2 from layer 1.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LayerSupport {
    Gg,
    Ll,
    Gl,
    Lg,
}
impl LayerSupport {
    pub const ALL: [Self; 4] = [Self::Gg, Self::Ll, Self::Gl, Self::Lg];
    pub fn schedule(self) -> AttentionSchedule {
        let local = AttentionSupport::CircularWindow { radius: 2 };
        match self {
            Self::Gg => AttentionSchedule::Dense,
            Self::Ll => AttentionSchedule::TwoLayer([local, local]),
            Self::Gl => AttentionSchedule::TwoLayer([AttentionSupport::Global, local]),
            Self::Lg => AttentionSchedule::TwoLayer([local, AttentionSupport::Global]),
        }
    }
    pub fn validate(self, config: &Config) -> Result<(), &'static str> {
        FrozenSupport::Gg.validate(config)?;
        if (config.width, config.heads, config.inner) != (32, 4, 64) {
            return Err("unsupported layer-support intervention shape");
        }
        self.schedule().validate(config)
    }
    pub fn legacy(self) -> Option<FrozenSupport> {
        match self {
            Self::Gg => Some(FrozenSupport::Gg),
            Self::Ll => Some(FrozenSupport::Ll2),
            _ => None,
        }
    }
}
impl Model {
    pub fn predict_with_layer_support(
        &self,
        input: &[f32],
        operator: LayerSupport,
    ) -> Result<(Vec<f32>, AttentionProbabilities), &'static str> {
        FrozenSupport::from_schedule(self.schedule)?.validate(&self.config)?;
        operator.validate(&self.config)?;
        let tape = self
            .forward_inner_schedule(input, None, None, Some(operator.schedule()), None, true)?
            .0;
        Ok((
            tape.output,
            AttentionProbabilities {
                layers: self.config.layers,
                heads: self.config.heads,
                sequence: self.config.sequence,
                probabilities: tape
                    .blocks
                    .into_iter()
                    .flat_map(|b| b.attention.probability)
                    .collect(),
            },
        ))
    }
}
impl AnchoredDormantBias<'_> {
    /// A single fixed completed field is used for every schedule. Only
    /// reopened global layers receive the corresponding borrowed overlay.
    /// Closed layers skip denied pairs before reading their bias, so this
    /// is extensionally identical to a completed full field. No arbitrary
    /// effective array or source mutation is exposed.
    pub fn predict_layer_support(
        &self,
        input: &[f32],
        operator: LayerSupport,
    ) -> Result<(Vec<f32>, AttentionProbabilities), &'static str> {
        operator.validate(self.source.config())?;
        let tape = self
            .source
            .forward_inner_schedule(
                input,
                None,
                None,
                Some(operator.schedule()),
                Some(&self.effective),
                true,
            )?
            .0;
        Ok((
            tape.output,
            AttentionProbabilities {
                layers: self.source.config.layers,
                heads: self.source.config.heads,
                sequence: self.source.config.sequence,
                probabilities: tape
                    .blocks
                    .into_iter()
                    .flat_map(|b| b.attention.probability)
                    .collect(),
            },
        ))
    }
}

#[cfg(test)]
mod layer_support_tests {
    use super::*;
    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }
    fn source(schedule: AttentionSchedule) -> Model {
        let mut m = Model::new_with_schedule(
            Config {
                sequence: 8,
                width: 32,
                heads: 4,
                layers: 2,
                inner: 64,
                position_values: PositionValues::Shared,
                relation: Relation::Ring,
            },
            81,
            schedule,
        )
        .unwrap();
        m.initialize_signed_lag_cue(1, 1.5).unwrap();
        m
    }
    #[test]
    fn exact_ordered_masks_and_direct_restricted_forward() {
        let m = source(AttentionSchedule::Dense);
        let x = (0..16).map(|i| (i as f32 - 5.) / 7.).collect::<Vec<_>>();
        let mut ids = std::collections::BTreeSet::new();
        for op in LayerSupport::ALL {
            let schedule = op.schedule();
            assert!(ids.insert(schedule.mask_identity(m.config()).unwrap()));
            let expected = match op {
                LayerSupport::Gg => [64, 64],
                LayerSupport::Ll => [40, 40],
                LayerSupport::Gl => [64, 40],
                LayerSupport::Lg => [40, 64],
            };
            for layer in 0..2 {
                let pairs = (0..8)
                    .flat_map(|q| (0..8).map(move |k| (q, k)))
                    .filter(|&(q, k)| {
                        let lag = (k + 8 - q) % 8;
                        let admitted = expected[layer] == 64 || matches!(lag, 0 | 1 | 2 | 6 | 7);
                        assert_eq!(schedule.layer(layer).allows(8, q, k), admitted);
                        admitted
                    })
                    .count();
                assert_eq!(pairs, expected[layer]);
            }
            // Independent direct restricted-schedule construction only in
            // this public fixture: recomputes both entire nonlinear layers,
            // same exact named weight bytes, no cached tape or overlay.
            let mut reference = Model::new_with_schedule(m.config().clone(), 81, schedule).unwrap();
            reference
                .replace_parameters(m.parameters().to_vec())
                .unwrap();
            let (prediction, trace) = m.predict_with_layer_support(&x, op).unwrap();
            let (other, other_trace) = reference.predict_with_attention(&x).unwrap();
            assert_eq!(bits(&prediction), bits(&other));
            assert_eq!(bits(&trace.probabilities), bits(&other_trace.probabilities));
            if let Some(old) = op.legacy() {
                let (p, a) = m.predict_with_frozen_support(&x, old).unwrap();
                assert_eq!(bits(&p), bits(&prediction));
                assert_eq!(bits(&a.probabilities), bits(&trace.probabilities));
            } else {
                assert!(FrozenSupport::from_schedule(schedule).is_err());
                assert!(reference.predict_with_layer_support(&x, op).is_err());
            }
        }
        let gl = m
            .predict_with_layer_support(&x, LayerSupport::Gl)
            .unwrap()
            .0;
        let lg = m
            .predict_with_layer_support(&x, LayerSupport::Lg)
            .unwrap()
            .0;
        assert_ne!(bits(&gl), bits(&lg));
    }
    #[test]
    fn full_field_and_selective_layer_anchor_are_extensionally_equal() {
        let initial = source(LayerSupport::Ll.schedule());
        let mut late = initial.clone();
        let x = (0..16).map(|i| (i as f32 - 7.) / 8.).collect::<Vec<_>>();
        let zero = initial.anchored_dormant_bias(&initial).unwrap();
        for op in LayerSupport::ALL {
            let (a, t) = zero.predict_layer_support(&x, op).unwrap();
            let (b, u) = initial.predict_with_layer_support(&x, op).unwrap();
            assert_eq!(bits(&a), bits(&b));
            assert_eq!(bits(&t.probabilities), bits(&u.probabilities));
        }
        for layer in 0..2 {
            let start = late.blocks[layer].bias.range.start;
            late.parameters[start] += (layer + 1) as f32 * 0.9;
        }
        let immutable = bits(late.parameters());
        let anchor = late.anchored_dormant_bias(&initial).unwrap();
        for op in LayerSupport::ALL {
            let full = late
                .forward_inner_schedule(
                    &x,
                    None,
                    None,
                    Some(op.schedule()),
                    Some(&anchor.effective),
                    false,
                )
                .unwrap()
                .0;
            let (selective, trace) = anchor.predict_layer_support(&x, op).unwrap();
            assert_eq!(bits(&full.output), bits(&selective));
            assert_eq!(
                bits(
                    &full
                        .blocks
                        .into_iter()
                        .flat_map(|b| b.attention.probability)
                        .collect::<Vec<_>>()
                ),
                bits(&trace.probabilities)
            );
            if op == LayerSupport::Ll {
                assert_eq!(
                    bits(&selective),
                    bits(&late.predict_with_layer_support(&x, op).unwrap().0)
                );
            }
        }
        // Public API must never accept an anchored field from GG training.
        let global = source(AttentionSchedule::Dense);
        assert!(global.anchored_dormant_bias(&global).is_err());
        assert_eq!(bits(late.parameters()), immutable);
    }
}

#[cfg(test)]
mod normalization_policy_correctness {
    use super::*;
    #[test]
    fn handwritten_normalization_derivatives() {
        let input=[-1.0,0.2,0.8,2.1];
        let weights=[0.8,1.3,1.1,0.6,0.0,0.1,-0.1,0.2];
        let upstream=[0.1,-0.4,0.7,1.2];
        for policy in [NormalizationPolicy::CenteredVariance,NormalizationPolicy::CenteredRms,NormalizationPolicy::UncenteredRms] {
            let tape=normalize_with_policy(&input,&weights,1,4,policy).unwrap();
            let mut parameter_gradient=[0.;8];
            let analytic=normalize_backward(&tape,&weights,&upstream,&mut parameter_gradient,1,4);
            let f=|row:&[f32]| normalize_with_policy(row,&weights,1,4,policy).unwrap().output.iter().zip(upstream).map(|(x,q)|x*q).sum::<f32>();
            for j in 0..4 {
                let mut plus=input;let mut minus=input;plus[j]+=0.001;minus[j]-=0.001;
                let numerical=(f(&plus)-f(&minus))/0.002;
                assert!((analytic[j]-numerical).abs()<0.0005, "{policy:?}, coordinate {j}, {} vs {numerical}",analytic[j]);
            }
        }
        let b=normalize_with_policy(&input,&weights,1,4,NormalizationPolicy::CenteredRms).unwrap();
        let c=normalize_with_policy(&input,&weights,1,4,NormalizationPolicy::UncenteredRms).unwrap();
        assert_eq!(b.inverse_std[0].to_bits(),c.inverse_std[0].to_bits());
        assert_eq!(b.denominator_direction.iter().map(|x|x.to_bits()).collect::<Vec<_>>(),c.standardized.iter().map(|x|x.to_bits()).collect::<Vec<_>>());
    }
}

#[cfg(test)]
mod final_mean_pair_correctness {
    use super::*;
    #[test]
    fn native_policy_parity_and_frozen_pair_identity() {
        for policy in [NormalizationPolicy::CenteredRms,NormalizationPolicy::UncenteredRms] {
            let config=Config{sequence:8,width:32,heads:4,layers:2,inner:64,
                relation:Relation::Ring,position_values:PositionValues::Shared};
            let mut model=Model::new_with_normalization(config,81,FrozenSupport::Ll2.schedule(),policy).unwrap();
            model.initialize_signed_lag_cue(1,1.5).unwrap();
            let input=(0..16).map(|i|(i as f32-7.5)/7.0).collect::<Vec<_>>();
            let before=model.parameters().to_vec();
            let native=model.predict(&input).unwrap();
            let pair=model.predict_with_final_mean_pair(&input,policy).unwrap();
            let same=if policy==NormalizationPolicy::CenteredRms {pair.centered}else{pair.uncentered};
            assert_eq!(native.iter().map(|x|x.to_bits()).collect::<Vec<_>>(),same.iter().map(|x|x.to_bits()).collect::<Vec<_>>());
            assert!(pair.maximum_discrepancy<=pair.maximum_guard);
            assert_eq!(before,model.parameters());
            assert_eq!(model.normalization_policy(),policy);
        }
    }
}
