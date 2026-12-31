//! Scoped evaluation. The independent oracle owns the primary
//! target formula and metric aggregation. The owner-side separate
//! evaluator process enforces partition scope; actual sealed experiments are not yet admitted.
use crate::{
    data::{Content, Partition, Teacher},
    model::Model,
};
use std::collections::BTreeSet;
use symmetry_oracle::{PanelExample, PanelMetrics, score_panel as oracle_score_panel};

pub fn development(
    model: &Model,
    teacher: Teacher,
    panel: &[Content],
) -> Result<PanelMetrics, &'static str> {
    scoped(model, teacher, panel, Partition::Development)
}
pub fn scoped(
    model: &Model,
    teacher: Teacher,
    panel: &[Content],
    partition: Partition,
) -> Result<PanelMetrics, &'static str> {
    if model.attention_schedule() != crate::model::AttentionSchedule::Dense {
        return Err("masked primary evaluator unsupported");
    }
    if !matches!(
        partition,
        Partition::Development | Partition::Discovery | Partition::SealedVerification
    ) {
        return Err("unsupported evaluator partition");
    }
    if panel.is_empty() {
        return Err("empty panel");
    }
    if teacher.lag != 1 {
        return Err("independent development scorer admits primary lag-one teacher only");
    }
    teacher.validate(model.config().sequence)?;
    let mut keys = BTreeSet::new();
    let mut tokens = Vec::with_capacity(panel.len());
    let mut predictions = Vec::with_capacity(panel.len());
    for row in panel {
        if !row.belongs_to(partition)
            || row.len() != model.config().sequence
            || !keys.insert(row.orbit_key())
        {
            return Err("invalid development orbit");
        }
        tokens.push(
            row.codes()
                .iter()
                .map(|code| code.map(|v| (2.0 * v as f64 - 15.0) / 85.0_f64.sqrt()))
                .collect::<Vec<_>>(),
        );
        predictions.push(
            model
                .predict(&row.values())?
                .into_iter()
                .map(f64::from)
                .collect::<Vec<_>>(),
        );
    }
    let inputs = tokens
        .iter()
        .zip(&predictions)
        .map(|(tokens, predictions)| PanelExample {
            tokens,
            predictions,
        })
        .collect::<Vec<_>>();
    oracle_score_panel(&inputs, teacher.power).map_err(|_| "independent development score rejected")
}

/// Independent f64 reduction of the actual attention trace. It measures
/// true-forward directional selectivity, not whether value/output features
/// carry useful signal or whether the measured statistic causes learning.
#[derive(Clone, Debug)]
pub struct DirectionalSelectivity {
    pub grand_mean: f64,
    pub per_layer_head: Vec<f64>,
}
pub fn directional_trace(
    trace: &crate::model::AttentionProbabilities,
) -> Result<DirectionalSelectivity, &'static str> {
    let n = trace.sequence;
    if n < 3
        || trace.layers == 0
        || trace.heads == 0
        || trace.probabilities.len()
            != trace
                .layers
                .checked_mul(trace.heads)
                .and_then(|v| v.checked_mul(n))
                .and_then(|v| v.checked_mul(n))
                .ok_or("attention trace shape overflow")?
    {
        return Err("invalid attention trace shape");
    }
    let mut means = Vec::new();
    for head in trace.probabilities.chunks_exact(n * n) {
        let mut total = 0.0;
        for (i, row) in head.chunks_exact(n).enumerate() {
            if row
                .iter()
                .any(|&v| !v.is_finite() || !(0.0..=1.0).contains(&v))
                || (row.iter().map(|&v| f64::from(v)).sum::<f64>() - 1.0).abs() > 1e-5
            {
                return Err("invalid attention probability row");
            }
            let neighbor = (i + 1) % n;
            let alternatives = row
                .iter()
                .enumerate()
                .filter(|(j, _)| *j != i && *j != neighbor)
                .map(|(_, v)| f64::from(*v))
                .sum::<f64>()
                / (n - 2) as f64;
            total += f64::from(row[neighbor]) - alternatives;
        }
        means.push(total / n as f64);
    }
    let grand_mean = means.iter().sum::<f64>() / means.len() as f64;
    Ok(DirectionalSelectivity {
        grand_mean,
        per_layer_head: means,
    })
}
pub fn directional_panel(
    model: &Model,
    panel: &[Content],
    partition: Partition,
) -> Result<DirectionalSelectivity, &'static str> {
    if model.attention_schedule() != crate::model::AttentionSchedule::Dense {
        return Err("masked standalone directional evaluator unsupported");
    }
    if panel.is_empty()
        || !matches!(
            partition,
            Partition::Discovery | Partition::Development | Partition::SealedVerification
        )
    {
        return Err("invalid selectivity panel scope");
    }
    let mut seen = BTreeSet::new();
    let mut sums = vec![0.0; model.config().layers * model.config().heads];
    for row in panel {
        if !row.belongs_to(partition)
            || row.len() != model.config().sequence
            || !seen.insert(row.orbit_key())
        {
            return Err("invalid selectivity orbit");
        }
        let metric = directional_trace(&model.attention_probabilities(&row.values())?)?;
        for (sum, value) in sums.iter_mut().zip(metric.per_layer_head) {
            *sum += value;
        }
    }
    for value in &mut sums {
        *value /= panel.len() as f64;
    }
    let grand_mean = sums.iter().sum::<f64>() / sums.len() as f64;
    Ok(DirectionalSelectivity {
        grand_mean,
        per_layer_head: sums,
    })
}

/// Measured local effects. All means are on the *current regime's* layer
/// state: selectivity/L1 over head × query rows, contraction MSE over the
/// joined query × value-feature coordinates before the output projection.
#[derive(Clone, Copy, Debug, Default)]
pub struct RoutingLayerReadout {
    pub r_before: f64,
    pub r_after: f64,
    pub l1: f64,
    pub contraction_mse: f64,
}

#[derive(Clone, Debug)]
pub struct RoutingOperatorReadout {
    pub regime: crate::model::RoutingRegime,
    pub mse: f64,
    pub cyclic_inner: f64,
    pub reverse_inner: f64,
    pub layers: [RoutingLayerReadout; 2],
}

#[derive(Clone, Debug)]
pub struct RoutingPanel {
    /// Fixed order: Identity, TrueLayer1, TrueLayer2, TrueBoth, OffBoth,
    /// CompensatedBoth. These are paired co-readouts of one checkpoint.
    pub operators: [RoutingOperatorReadout; 6],
    pub target_power: f64,
    pub target_variance: f64,
    /// [E(h_plus²), E(h_plus h_reverse_residual), E(h_reverse_residual²)]
    /// on the actual finite panel, not an asserted population identity.
    pub reverse_gram: [f64; 3],
    pub compensation_max_abs: f64,
    /// Maximum pointwise absolute difference / max(|identity|, 1e-12).
    pub compensation_max_rel: f64,
}

fn selectivity_of_row(row: &[f32], query: usize) -> f64 {
    let n = row.len();
    let true_key = (query + 1) % n;
    // Alternative mass is summed in a multiset order; an off-target
    // transposition cannot perturb this reduction through rounding alone.
    let mut alternatives = row
        .iter()
        .enumerate()
        .filter(|(j, _)| *j != query && *j != true_key)
        .map(|(_, &value)| value)
        .collect::<Vec<_>>();
    alternatives.sort_unstable_by(f32::total_cmp);
    f64::from(row[true_key]) - alternatives.into_iter().map(f64::from).sum::<f64>() / (n - 2) as f64
}

fn valid_probability_row(row: &[f32]) -> bool {
    row.iter()
        .all(|&value| value.is_finite() && (0.0..=1.0).contains(&value))
        && (row.iter().copied().map(f64::from).sum::<f64>() - 1.0).abs() <= 1e-5
}

/// Independent local trace audit. The expected permutation is defined from
/// the inquiry here, *not* delegated to the trainer's regime mapping.
/// Besides the probability/address contract, recompute both contractions
/// from the original local V with the specified f32 accumulation order.
/// No supplied reduction from the model is trusted.
pub(crate) fn routing_layer_readout(
    trace: &crate::model::RoutingLayerTrace,
    config: &crate::model::Config,
    regime: crate::model::RoutingRegime,
    layer: usize,
) -> Result<RoutingLayerReadout, &'static str> {
    use crate::model::RoutingRegime;
    config.validate()?;
    let n = config.sequence;
    let d = config.width;
    let h = config.heads;
    if config.layers != 2
        || layer >= 2
        || n < 5
        || trace.probabilities_before.len() != h * n * n
        || trace.probabilities_after.len() != h * n * n
        || trace.local_values.len() != n * d
        || trace.contraction_before.len() != n * d
        || trace.contraction_after.len() != n * d
        || trace.value_addresses.len() != n * n
        || trace.accumulation_order.len() != n * n
        || trace
            .local_values
            .iter()
            .chain(&trace.contraction_before)
            .chain(&trace.contraction_after)
            .any(|value| !value.is_finite())
    {
        return Err("invalid routing layer trace shape/value");
    }

    let delta = match regime {
        RoutingRegime::Identity => 0,
        RoutingRegime::TrueLayer1 => {
            if layer == 0 {
                1
            } else {
                0
            }
        }
        RoutingRegime::TrueLayer2 => {
            if layer == 1 {
                1
            } else {
                0
            }
        }
        RoutingRegime::TrueBoth | RoutingRegime::CompensatedBoth => 1,
        RoutingRegime::OffBoth => 2,
    };
    let compensated = regime == RoutingRegime::CompensatedBoth;
    let mapped = |query: usize, slot: usize| {
        if delta != 0 && slot == (query + delta) % n {
            (query + n - delta) % n
        } else if delta != 0 && slot == (query + n - delta) % n {
            (query + delta) % n
        } else {
            slot
        }
    };
    for query in 0..n {
        for slot in 0..n {
            let expected = if compensated {
                mapped(query, slot)
            } else {
                slot
            };
            if trace.value_addresses[query * n + slot] != expected
                || trace.accumulation_order[query * n + slot] != expected
            {
                return Err("unexpected query-relative value address or accumulation order");
            }
        }
    }

    let mut result = RoutingLayerReadout::default();
    let head_width = d / h;
    for head in 0..h {
        for query in 0..n {
            let offset = (head * n + query) * n;
            let before = &trace.probabilities_before[offset..offset + n];
            let after = &trace.probabilities_after[offset..offset + n];
            if !valid_probability_row(before) || !valid_probability_row(after) {
                return Err("invalid routed probability row");
            }
            for slot in 0..n {
                if after[slot].to_bits() != before[mapped(query, slot)].to_bits() {
                    return Err("routed probability row is not the prescribed permutation");
                }
            }

            result.r_before += selectivity_of_row(before, query);
            result.r_after += selectivity_of_row(after, query);
            result.l1 += before
                .iter()
                .zip(after)
                .map(|(&a, &b)| (f64::from(a) - f64::from(b)).abs())
                .sum::<f64>();

            for feature in 0..head_width {
                let value = |key| trace.local_values[key * d + head * head_width + feature];
                let mut expected_before = 0.0_f32;
                let mut expected_after = 0.0_f32;
                for key in 0..n {
                    expected_before += before[key] * value(key);
                    // The sham evaluates the joint rearrangement in the
                    // original key order, not the numerical slot order.
                    let slot = if compensated { mapped(query, key) } else { key };
                    let value_key = if compensated {
                        mapped(query, slot)
                    } else {
                        slot
                    };
                    expected_after += after[slot] * value(value_key);
                }
                let index = query * d + head * head_width + feature;
                let actual_before = trace.contraction_before[index];
                let actual_after = trace.contraction_after[index];
                if expected_before.to_bits() != actual_before.to_bits()
                    || expected_after.to_bits() != actual_after.to_bits()
                {
                    return Err("routed contraction differs from independent local recomputation");
                }
                if (delta == 0 || compensated) && actual_before.to_bits() != actual_after.to_bits()
                {
                    return Err("identity or compensated local contraction changed");
                }
                result.contraction_mse +=
                    (f64::from(actual_before) - f64::from(actual_after)).powi(2);
            }
        }
    }
    let rows = (h * n) as f64;
    result.r_before /= rows;
    result.r_after /= rows;
    result.l1 /= rows;
    result.contraction_mse /= (n * d) as f64;
    if regime == RoutingRegime::OffBoth && result.r_before != result.r_after {
        return Err("off-target operator changed true-neighbor selectivity");
    }
    if [
        result.r_before,
        result.r_after,
        result.l1,
        result.contraction_mse,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err("nonfinite routing readout");
    }
    Ok(result)
}

/// Compute the independently normalized reverse-direction residual on a
/// standardized content sequence. The plus mode is the independent oracle's
/// primary h_C; h_minus reverses only the directed neighbor index.
fn reverse_residual(tokens: &[[f64; 2]]) -> Result<(Vec<f64>, [f64; 3]), &'static str> {
    let modes =
        symmetry_oracle::reference_modes(tokens).map_err(|_| "invalid reverse teacher input")?;
    let n = tokens.len();
    let scale = ((n - 1) as f64 / (n - 2) as f64).sqrt();
    let rho = -1.0 / (n - 2) as f64;
    let residual_scale = (1.0 - rho * rho).sqrt().recip();
    let mut residual = Vec::with_capacity(n);
    let mut gram_sums = [0.0; 3];
    for (i, &[u, _]) in tokens.iter().enumerate() {
        let v_mean_others = tokens
            .iter()
            .enumerate()
            .filter(|(j, _)| i != *j)
            .map(|(_, row)| row[1])
            .sum::<f64>()
            / (n - 1) as f64;
        let h_minus = u * (tokens[(i + n - 1) % n][1] - v_mean_others) * scale;
        let h_plus = modes[i][1];
        let h_reverse = (h_minus - rho * h_plus) * residual_scale;
        if !h_reverse.is_finite() {
            return Err("nonfinite reverse residual");
        }
        gram_sums[0] += h_plus * h_plus;
        gram_sums[1] += h_plus * h_reverse;
        gram_sums[2] += h_reverse * h_reverse;
        residual.push(h_reverse);
    }
    Ok((residual, gram_sums))
}

/// Frozen six-regime evaluation. Uses the independent f64 teacher/loss
/// oracle, audits the actual local traces, and rejects compensation failure.
/// A valid computation is not authorization for a scientific acquisition.
/// Panel ownership and checkpoint binding belong to the separate evaluator.
pub fn routing_panel(
    model: &Model,
    teacher: Teacher,
    panel: &[Content],
    partition: Partition,
) -> Result<RoutingPanel, &'static str> {
    use crate::model::RoutingRegime;
    if panel.is_empty()
        || !matches!(
            partition,
            Partition::Discovery | Partition::Development | Partition::SealedVerification
        )
        || model.config().layers != 2
        || teacher.lag != 1
    {
        return Err("invalid two-layer routing panel scope");
    }
    let n = model.config().sequence;
    teacher.validate(n)?;
    let count = panel.len() as f64;
    let mut keys = BTreeSet::new();
    let mut tokens = Vec::with_capacity(panel.len());
    let mut reverse = Vec::with_capacity(panel.len());
    let mut reverse_gram = [0.0; 3];
    let mut predictions: [Vec<Vec<f64>>; 6] =
        std::array::from_fn(|_| Vec::with_capacity(panel.len()));
    let mut layers = [[RoutingLayerReadout::default(); 2]; 6];
    let mut compensation_max_abs = 0.0_f64;
    let mut compensation_max_rel = 0.0_f64;

    for row in panel {
        if !row.belongs_to(partition) || row.len() != n || !keys.insert(row.orbit_key()) {
            return Err("invalid routing panel orbit");
        }
        let current_tokens = row
            .codes()
            .iter()
            .map(|code| code.map(|v| (2.0 * v as f64 - 15.0) / 85.0_f64.sqrt()))
            .collect::<Vec<_>>();
        let (reverse_row, gram_sums) = reverse_residual(&current_tokens)?;
        for (sum, value) in reverse_gram.iter_mut().zip(gram_sums) {
            *sum += value;
        }
        tokens.push(current_tokens);
        reverse.push(reverse_row);

        let input = row.values();
        let mut identity_output = None;
        for (index, regime) in RoutingRegime::ALL.into_iter().enumerate() {
            let trace = model.routing_prediction(&input, regime)?;
            if trace.output.len() != n || trace.output.iter().any(|value| !value.is_finite()) {
                return Err("invalid routed prediction");
            }
            if regime == RoutingRegime::Identity {
                identity_output = Some(trace.output.clone());
            }
            if regime == RoutingRegime::CompensatedBoth {
                let identity = identity_output.as_ref().ok_or("identity regime missing")?;
                for (&base, &sham) in identity.iter().zip(&trace.output) {
                    let difference = (f64::from(base) - f64::from(sham)).abs();
                    compensation_max_abs = compensation_max_abs.max(difference);
                    compensation_max_rel =
                        compensation_max_rel.max(difference / f64::from(base).abs().max(1e-12));
                    // This numerical profile preserves original key order;
                    // a mismatch is implementation failure, not a result.
                    if base.to_bits() != sham.to_bits() {
                        return Err("compensated endpoint differs from identity");
                    }
                }
            }
            for layer in 0..2 {
                let local =
                    routing_layer_readout(&trace.layers[layer], model.config(), regime, layer)?;
                layers[index][layer].r_before += local.r_before;
                layers[index][layer].r_after += local.r_after;
                layers[index][layer].l1 += local.l1;
                layers[index][layer].contraction_mse += local.contraction_mse;
            }
            predictions[index].push(trace.output.into_iter().map(f64::from).collect());
        }
    }

    let token_count = count * n as f64;
    reverse_gram
        .iter_mut()
        .for_each(|value| *value /= token_count);
    let mut target_stats = None;
    let mut operators = Vec::with_capacity(6);
    for (index, regime) in RoutingRegime::ALL.into_iter().enumerate() {
        let inputs = tokens
            .iter()
            .zip(&predictions[index])
            .map(|(tokens, predictions)| PanelExample {
                tokens,
                predictions,
            })
            .collect::<Vec<_>>();
        let score = oracle_score_panel(&inputs, teacher.power)
            .map_err(|_| "independent routing score rejected")?;
        let stats = (score.target_power, score.target_variance);
        if let Some(expected) = target_stats {
            if stats != expected {
                return Err("routing regimes do not share identical scored targets");
            }
        } else {
            target_stats = Some(stats);
        }
        let reverse_inner = predictions[index]
            .iter()
            .zip(&reverse)
            .flat_map(|(prediction, template)| prediction.iter().zip(template))
            .map(|(value, h)| value * h)
            .sum::<f64>()
            / token_count;
        let mut readouts = layers[index];
        for layer in &mut readouts {
            layer.r_before /= count;
            layer.r_after /= count;
            layer.l1 /= count;
            layer.contraction_mse /= count;
        }
        if !reverse_inner.is_finite() || reverse_gram.iter().any(|value| !value.is_finite()) {
            return Err("nonfinite routing reverse diagnostic");
        }
        operators.push(RoutingOperatorReadout {
            regime,
            mse: score.mse,
            cyclic_inner: score.mode_inner_products[1],
            reverse_inner,
            layers: readouts,
        });
    }
    let (target_power, target_variance) = target_stats.ok_or("no scoped routing score")?;
    Ok(RoutingPanel {
        operators: operators
            .try_into()
            .map_err(|_| "invalid operator profile")?,
        target_power,
        target_variance,
        reverse_gram,
        compensation_max_abs,
        compensation_max_rel,
    })
}

/// Measured R(+1), R(-1) on the same actual frozen attention tensors.
/// The existing forward metric is deliberately reused unchanged. The reverse
/// measure substitutes only the reverse neighbor in the same definition.
pub fn directional_two_way_trace(
    trace: &crate::model::AttentionProbabilities,
) -> Result<(DirectionalSelectivity, DirectionalSelectivity), &'static str> {
    let forward = directional_trace(trace)?;
    // directional_trace already verifies the full tensor shape and all rows.
    let n = trace.sequence;
    let mut reverse_means = Vec::with_capacity(trace.layers * trace.heads);
    for head in trace.probabilities.chunks_exact(n * n) {
        let mut sum = 0.0;
        for (i, row) in head.chunks_exact(n).enumerate() {
            let neighbor = (i + n - 1) % n;
            let alternatives = row
                .iter()
                .enumerate()
                .filter(|(j, _)| *j != i && *j != neighbor)
                .map(|(_, &v)| f64::from(v))
                .sum::<f64>()
                / (n - 2) as f64;
            sum += f64::from(row[neighbor]) - alternatives;
        }
        reverse_means.push(sum / n as f64);
    }
    let grand_mean = reverse_means.iter().sum::<f64>() / reverse_means.len() as f64;
    let reverse = DirectionalSelectivity {
        grand_mean,
        per_layer_head: reverse_means,
    };
    Ok((forward, reverse))
}

/// Distinct revision-003 evaluation profile. Never re-use a historical
/// three-mode PanelMetrics row for these component measurements.
#[derive(Clone, Debug)]
pub struct MixedPanel {
    pub metrics: symmetry_oracle::MixedPanelMetrics,
    pub selectivity_forward: DirectionalSelectivity,
    pub selectivity_reverse: DirectionalSelectivity,
}

/// Score fixed mixed-task predictions from independent content labels and
/// actual finite Gram. If the spectrum gate fails, raw metrics and both
/// actual selectivities remain meaningful, but coefficient/template
/// projection fields are None. No panel redraw is hidden in this function.
pub fn mixed_panel(
    model: &Model,
    panel: &[Content],
    partition: Partition,
) -> Result<MixedPanel, &'static str> {
    mixed_panel_target(
        model,
        crate::data::Target::MixedForwardReverse,
        panel,
        partition,
    )
}

/// Evaluate a registered directional target chart with the
/// same model predictions and independently computed Gram. Historical
/// mixed_panel remains the original .6/.8 target.
pub fn mixed_panel_target(
    model: &Model,
    target: crate::data::Target,
    panel: &[Content],
    partition: Partition,
) -> Result<MixedPanel, &'static str> {
    Ok(mixed_panel_target_inner(model, target, panel, partition, None, None)?.0)
}

/// Public-development-only immutable support readout. Source schedule
/// remains the original training identity; the operator is passed solely
/// to the forward evaluator. No training/checkpoint API accepts it.
pub fn frozen_support_panel(
    model: &Model,
    target: crate::data::Target,
    panel: &[Content],
    partition: Partition,
    operator: crate::model::FrozenSupport,
) -> Result<MixedPanel, &'static str> {
    Ok(frozen_support_panel_checked(model, target, panel, partition, operator)?.measurements)
}

/// Exact pointwise and denied-slot evidence from the same actual forward
/// passes used to compute metrics. It is not a third evaluation.
#[derive(Clone, Debug)]
pub struct CheckedFrozenSupportPanel {
    pub measurements: MixedPanel,
    pub witness: FrozenSupportForwardWitness,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FrozenSupportForwardWitness {
    pub operator: crate::model::FrozenSupport,
    pub prediction_digest: [u8; 32],
    pub denied_slots_checked: u64,
    pub denied_slots_digest: Option<[u8; 32]>,
}
impl FrozenSupportForwardWitness {
    /// Canonical consistency only. Authentic actual evaluation still
    /// requires the separately bound evaluator executable/process receipt.
    pub fn validate(
        self,
        config: &crate::model::Config,
        examples: usize,
    ) -> Result<(), &'static str> {
        use crate::model::FrozenSupport;
        use sha2::Digest;
        self.operator.validate(config)?;
        if self.prediction_digest == [0; 32] || examples == 0 || examples > 512 {
            return Err("invalid actual prediction witness");
        }
        if self.operator == FrozenSupport::Gg {
            if self.denied_slots_checked != 0 || self.denied_slots_digest.is_some() {
                return Err("GG has no denied slots");
            }
            return Ok(());
        }
        let mut hash = denied_header(config, examples, self.operator)?;
        // Canonical traversal in actual check emits one raw f32 bit word
        // per denied coordinate. The mask digest and shape fix their order;
        // every accepted word is +0. Reconstruct in chunks, no second forward.
        let admitted = self.operator.schedule().pair_count(config);
        let all = config.layers * config.sequence * config.sequence;
        let count = ((all - admitted) * config.heads * examples) as u64;
        let mut remaining = count * 4;
        let zero = [0u8; 4096];
        while remaining > 0 {
            let bytes = remaining.min(zero.len() as u64) as usize;
            hash.update(&zero[..bytes]);
            remaining -= bytes as u64;
        }
        let expected: [u8; 32] = hash.finalize().into();
        if self.denied_slots_checked != count || self.denied_slots_digest != Some(expected) {
            return Err("frozen actual denied +0 witness mismatch");
        }
        Ok(())
    }
}
fn denied_header(
    config: &crate::model::Config,
    examples: usize,
    operator: crate::model::FrozenSupport,
) -> Result<sha2::Sha256, &'static str> {
    use sha2::{Digest, Sha256};
    let mut hash = Sha256::new();
    hash.update(b"transformer-symmetry:frozen-denied-slots:v1\0");
    hash.update(operator.schedule().mask_identity(config)?);
    for value in [examples, config.layers, config.heads, config.sequence] {
        hash.update((value as u64).to_le_bytes());
    }
    Ok(hash)
}
/// Inspect actual probabilities, including signed-zero bit identity.
fn check_denied_trace(
    hash: &mut sha2::Sha256,
    operator: crate::model::FrozenSupport,
    trace: &crate::model::AttentionProbabilities,
    config: &crate::model::Config,
) -> Result<u64, &'static str> {
    use sha2::Digest;
    let n = config.sequence;
    if trace.sequence != n
        || trace.layers != config.layers
        || trace.heads != config.heads
        || trace.probabilities.len() != config.layers * config.heads * n * n
    {
        return Err("frozen actual attention trace shape");
    }
    let mut count = 0;
    for layer in 0..config.layers {
        for head in 0..config.heads {
            for query in 0..n {
                for key in 0..n {
                    if !operator.schedule().layer(layer).allows(n, query, key) {
                        let bits = trace.probabilities
                            [((layer * config.heads + head) * n + query) * n + key]
                            .to_bits();
                        if bits != 0 {
                            return Err("frozen actual denied probability is not +0");
                        }
                        hash.update(bits.to_le_bytes());
                        count += 1;
                    }
                }
            }
        }
    }
    Ok(count)
}
pub fn frozen_support_panel_checked(
    model: &Model,
    target: crate::data::Target,
    panel: &[Content],
    partition: Partition,
    operator: crate::model::FrozenSupport,
) -> Result<CheckedFrozenSupportPanel, &'static str> {
    use crate::data::Target;
    if partition != Partition::Development
        || !matches!(
            target,
            Target::MixedForwardReverse | Target::MixedForwardReverseNovel
        )
    {
        return Err("frozen support requires public development O/N");
    }
    operator.validate(model.config())?;
    crate::model::FrozenSupport::from_schedule(model.attention_schedule())?
        .validate(model.config())?;
    let (measurements, witness) =
        mixed_panel_target_inner(model, target, panel, partition, Some(operator), None)?;
    Ok(CheckedFrozenSupportPanel {
        measurements,
        witness: witness.ok_or("missing actual frozen witness")?,
    })
}

fn mixed_panel_target_inner(
    model: &Model,
    target: crate::data::Target,
    panel: &[Content],
    partition: Partition,
    operator: Option<crate::model::FrozenSupport>,
    anchor: Option<&crate::model::AnchoredDormantBias<'_>>,
) -> Result<(MixedPanel, Option<FrozenSupportForwardWitness>), &'static str> {
    use crate::data::Target;
    crate::optimizer::validate_training_schedule(
        model.config(),
        model.attention_schedule(),
        target,
    )?;
    if model.attention_schedule() != crate::model::AttentionSchedule::Dense
        && partition != Partition::Development
    {
        return Err("masked mixed evaluation is public development only");
    }
    let profile = match target {
        Target::MixedForwardReverse => symmetry_oracle::MixedTargetProfile::Original,
        Target::MixedForwardReverseNovel => symmetry_oracle::MixedTargetProfile::Novel,
        Target::MixedForwardReverseRadial => symmetry_oracle::MixedTargetProfile::Radial,
        Target::Primary(_) => return Err("not a mixed target"),
    };
    if panel.is_empty()
        || !matches!(
            partition,
            Partition::Development | Partition::Discovery | Partition::SealedVerification
        )
    {
        return Err("invalid mixed-panel scope");
    }
    let n = model.config().sequence;
    target.validate(n)?;
    let mut keys = BTreeSet::new();
    let mut tokens = Vec::with_capacity(panel.len());
    let mut predictions = Vec::with_capacity(panel.len());
    let head_count = model.config().layers * model.config().heads;
    let mut forward_sums = vec![0.0; head_count];
    let mut reverse_sums = vec![0.0; head_count];
    use sha2::{Digest, Sha256};
    let mut prediction_hash = if let Some(op) = operator {
        let mut hash = Sha256::new();
        hash.update(b"transformer-symmetry:frozen-pointwise-predictions:v1\0");
        hash.update(op.schedule().mask_identity(model.config())?);
        for value in [panel.len(), n] {
            hash.update((value as u64).to_le_bytes());
        }
        Some(hash)
    } else {
        None
    };
    let mut denied_hash = match operator {
        Some(op @ crate::model::FrozenSupport::Ll2) => {
            Some(denied_header(model.config(), panel.len(), op)?)
        }
        _ => None,
    };
    let mut denied_slots_checked = 0u64;

    for row in panel {
        if row.len() != n || !row.belongs_to(partition) || !keys.insert(row.orbit_key()) {
            return Err("invalid mixed-panel orbit");
        }
        tokens.push(
            row.codes()
                .iter()
                .map(|code| code.map(|v| (2.0 * v as f64 - 15.0) / 85.0_f64.sqrt()))
                .collect::<Vec<_>>(),
        );

        // One deterministic frozen forward per row supplies predictions
        // and both directional traces from the same calculation.
        let (prediction, attention) = match operator {
            Some(operator) => {
                if let Some(anchor) = anchor {
                    anchor.predict(&row.values(), operator)?
                } else {
                    model.predict_with_frozen_support(&row.values(), operator)?
                }
            }
            None => model.predict_with_attention(&row.values())?,
        };
        if let Some(hash) = prediction_hash.as_mut() {
            if prediction.len() != n || prediction.iter().any(|v| !v.is_finite()) {
                return Err("invalid actual frozen predictions");
            }
            // Include original ordered content, never target or source spec:
            // the same fixed operator must have matching pointwise digest at
            // t0 across both source schedules and target charts.
            for code in row.codes() {
                hash.update(code);
            }
            for value in &prediction {
                hash.update(value.to_bits().to_le_bytes());
            }
        }
        if let Some(hash) = denied_hash.as_mut() {
            denied_slots_checked += check_denied_trace(
                hash,
                crate::model::FrozenSupport::Ll2,
                &attention,
                model.config(),
            )?;
        }
        let (forward, reverse) = directional_two_way_trace(&attention)?;
        predictions.push(prediction.into_iter().map(f64::from).collect::<Vec<_>>());
        for (sum, value) in forward_sums.iter_mut().zip(forward.per_layer_head) {
            *sum += value;
        }
        for (sum, value) in reverse_sums.iter_mut().zip(reverse.per_layer_head) {
            *sum += value;
        }
    }

    let inputs = tokens
        .iter()
        .zip(&predictions)
        .map(|(tokens, predictions)| PanelExample {
            tokens,
            predictions,
        })
        .collect::<Vec<_>>();
    let metrics = symmetry_oracle::score_mixed_panel_for(&inputs, profile)
        .map_err(|_| "independent mixed-panel score rejected")?;
    let reduce = |mut sums: Vec<f64>| {
        for value in &mut sums {
            *value /= panel.len() as f64;
        }
        DirectionalSelectivity {
            grand_mean: sums.iter().sum::<f64>() / sums.len() as f64,
            per_layer_head: sums,
        }
    };
    let witness = match (operator, prediction_hash) {
        (Some(operator), Some(hash)) => {
            let value = FrozenSupportForwardWitness {
                operator,
                prediction_digest: hash.finalize().into(),
                denied_slots_checked,
                denied_slots_digest: denied_hash.map(|hash| hash.finalize().into()),
            };
            value.validate(model.config(), panel.len())?;
            Some(value)
        }
        (None, None) => None,
        _ => return Err("frozen witness accumulator mismatch"),
    };
    Ok((
        MixedPanel {
            metrics,
            selectivity_forward: reduce(forward_sums),
            selectivity_reverse: reduce(reverse_sums),
        },
        witness,
    ))
}

use crate::model::{ScoreLayerTrace, ScoreRegime};

/// Per-head summaries (layer-major). Scores are signed lag-neighbor minus
/// mean of the six other nonself keys. Delta RMS divides by all eight key
/// slots per row; TV = half L1; contraction MSE divides by head width.
/// Each field is averaged across query rows and examples, except RMS,
/// which is the square root after pooling squared displacement.
#[derive(Clone, Debug, Default)]
pub struct ScoreHeadReadout {
    pub b_forward: f64,
    pub b_reverse: f64,
    pub s_forward: f64,
    pub s_reverse: f64,
    pub delta_b_rms: f64,
    pub delta_s_rms: f64,
    pub delta_rms: f64,
    pub row_tv: f64,
    pub contraction_mse: f64,
    pub r_forward_before: f64,
    pub r_reverse_before: f64,
    pub r_forward_after: f64,
    pub r_reverse_after: f64,
}
impl ScoreHeadReadout {
    fn accumulate(&mut self, other: Self) {
        self.b_forward += other.b_forward;
        self.b_reverse += other.b_reverse;
        self.s_forward += other.s_forward;
        self.s_reverse += other.s_reverse;
        self.delta_b_rms += other.delta_b_rms;
        self.delta_s_rms += other.delta_s_rms;
        self.delta_rms += other.delta_rms;
        self.row_tv += other.row_tv;
        self.contraction_mse += other.contraction_mse;
        self.r_forward_before += other.r_forward_before;
        self.r_reverse_before += other.r_reverse_before;
        self.r_forward_after += other.r_forward_after;
        self.r_reverse_after += other.r_reverse_after;
    }
    fn finish(&mut self, denominator: f64) {
        self.b_forward /= denominator;
        self.b_reverse /= denominator;
        self.s_forward /= denominator;
        self.s_reverse /= denominator;
        self.delta_b_rms = (self.delta_b_rms / denominator).sqrt();
        self.delta_s_rms = (self.delta_s_rms / denominator).sqrt();
        self.delta_rms = (self.delta_rms / denominator).sqrt();
        self.row_tv /= denominator;
        self.contraction_mse /= denominator;
        self.r_forward_before /= denominator;
        self.r_reverse_before /= denominator;
        self.r_forward_after /= denominator;
        self.r_reverse_after /= denominator;
    }
}
#[derive(Clone, Debug)]
pub struct ScoreOperatorReadout {
    pub regime: ScoreRegime,
    pub mixed: MixedPanel,
    pub heads: Vec<ScoreHeadReadout>,
}
#[derive(Clone, Debug)]
pub struct ScorePanel {
    pub operators: [ScoreOperatorReadout; 8],
}

fn score_weights(
    model: &Model,
    layer: usize,
) -> Result<symmetry_oracle::ScoreWeights<'_>, &'static str> {
    let get = |name| {
        let path = format!("block/{layer}/{name}");
        model
            .tensors()
            .iter()
            .find(|t| t.name == path)
            .map(|t| &model.parameters()[t.range.clone()])
            .ok_or("missing score tensor")
    };
    Ok(symmetry_oracle::ScoreWeights {
        norm: get("norm1")?,
        q: get("q")?,
        k: get("k")?,
        v: get("v")?,
        bias: get("bias")?,
    })
}
fn exact_bits(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits())
}
fn check_score_trace(
    base: &Model,
    early: &Model,
    layer: usize,
    regime: ScoreRegime,
    trace: &ScoreLayerTrace,
) -> Result<Vec<ScoreHeadReadout>, &'static str> {
    let n = base.config().sequence;
    let width = base.config().width;
    let heads = base.config().heads;
    let dh = width / heads;
    let use_early = layer == 0 && regime != ScoreRegime::EarlyIdentity;
    let (b, s, control) = if use_early {
        regime.components()
    } else {
        (false, false, false)
    };
    let reference = symmetry_oracle::reference_score_layer(
        &trace.hidden,
        width,
        heads,
        score_weights(base, layer)?,
        score_weights(if use_early { early } else { base }, layer)?,
        b,
        s,
        control,
    )
    .map_err(|_| "independent local score oracle rejected")?;
    // f64 oracle intentionally differs in summation and epsilon rounding;
    // a numerical check is not a bit-identity assertion. Identity and
    // zero-displacement gates below separately require exact f32 bits.
    let check = |actual: &[f32], expected: &[f64]| {
        actual.len() == expected.len()
            && actual.iter().zip(expected).all(|(&a, &e)| {
                a.is_finite() && e.is_finite() && (f64::from(a) - e).abs() <= 2e-4 * (1.0 + e.abs())
            })
    };
    for (a, e) in [
        (&trace.normalized, &reference.normalized),
        (&trace.s, &reference.s),
        (&trace.b, &reference.b),
        (&trace.delta_b, &reference.delta_b),
        (&trace.delta_s, &reference.delta_s),
        (&trace.delta, &reference.delta),
        (&trace.probabilities_before, &reference.before),
        (&trace.probabilities_after, &reference.after),
        (&trace.local_values, &reference.values),
        (&trace.contraction_before, &reference.contraction_before),
        (&trace.contraction_after, &reference.contraction_after),
    ] {
        if !check(a, e) {
            return Err("independent local score trace mismatch");
        }
    }
    if trace.delta.iter().all(|&x| x == 0.)
        && (!exact_bits(&trace.probabilities_before, &trace.probabilities_after)
            || !exact_bits(&trace.contraction_before, &trace.contraction_after))
    {
        return Err("zero score displacement changed attention");
    }
    let mut result = vec![ScoreHeadReadout::default(); heads];
    for head in 0..heads {
        for query in 0..n {
            let start = (head * n + query) * n;
            let row = |x: &[f32]| {
                x[start..start + n]
                    .iter()
                    .map(|&v| f64::from(v))
                    .collect::<Vec<_>>()
            };
            let bias = row(&trace.b);
            let score = row(&trace.s);
            let db = row(&trace.delta_b);
            let ds = row(&trace.delta_s);
            let delta = row(&trace.delta);
            let before = row(&trace.probabilities_before);
            let after = row(&trace.probabilities_after);
            let contrast = |r: &[f64], lag: usize| {
                let key = (query + lag) % n;
                r[key]
                    - r.iter()
                        .enumerate()
                        .filter(|(j, _)| *j != query && *j != key)
                        .map(|(_, x)| *x)
                        .sum::<f64>()
                        / (n - 2) as f64
            };
            // Exact selected displacement: same candidate f32 addition,
            // then the fixed lag permutation. No normalization/tuning.
            for key in 0..n {
                let lag = (key + n - query) % n;
                let source = if control {
                    match lag {
                        1 => 2,
                        2 => 1,
                        6 => 7,
                        7 => 6,
                        _ => lag,
                    }
                } else {
                    lag
                };
                let index = start + (query + source) % n;
                let expected = (if b { trace.delta_b[index] } else { 0. })
                    + (if s { trace.delta_s[index] } else { 0. });
                if expected.to_bits() != trace.delta[start + key].to_bits() {
                    return Err("selected score displacement mismatch");
                }
            }
            if before.iter().chain(&after).any(|&p| p < 0. || p > 1.)
                || (before.iter().sum::<f64>() - 1.).abs() > 1e-5
                || (after.iter().sum::<f64>() - 1.).abs() > 1e-5
            {
                return Err("invalid score probability");
            }
            let value_mse = (0..dh)
                .map(|f| {
                    let index = query * width + head * dh + f;
                    (f64::from(trace.contraction_after[index])
                        - f64::from(trace.contraction_before[index]))
                    .powi(2)
                })
                .sum::<f64>()
                / dh as f64;
            result[head].accumulate(ScoreHeadReadout {
                b_forward: contrast(&bias, 1),
                b_reverse: contrast(&bias, n - 1),
                s_forward: contrast(&score, 1),
                s_reverse: contrast(&score, n - 1),
                delta_b_rms: db.iter().map(|x| x * x).sum::<f64>() / n as f64,
                delta_s_rms: ds.iter().map(|x| x * x).sum::<f64>() / n as f64,
                delta_rms: delta.iter().map(|x| x * x).sum::<f64>() / n as f64,
                row_tv: 0.5
                    * before
                        .iter()
                        .zip(&after)
                        .map(|(a, b)| (a - b).abs())
                        .sum::<f64>(),
                contraction_mse: value_mse,
                r_forward_before: contrast(&before, 1),
                r_reverse_before: contrast(&before, n - 1),
                r_forward_after: contrast(&after, 1),
                r_reverse_after: contrast(&after, n - 1),
            });
        }
    }
    Ok(result)
}

/// A fixed eight-regime panel with the independent mixed teacher and
/// actual per-regime local traces. Caller owns checkpoint lineage, scope,
/// budget and private panel commitments. No training or panel redraw.
pub fn score_panel(
    early: &Model,
    late: &Model,
    panel: &[Content],
    partition: Partition,
) -> Result<ScorePanel, &'static str> {
    if panel.is_empty()
        || early.config() != late.config()
        || !matches!(
            partition,
            Partition::Development | Partition::Discovery | Partition::SealedVerification
        )
    {
        return Err("invalid score panel scope");
    }
    let n = late.config().sequence;
    let heads = late.config().heads;
    let mut keys = BTreeSet::new();
    let mut tokens = Vec::with_capacity(panel.len());
    let mut predictions: [Vec<Vec<f64>>; 8] =
        std::array::from_fn(|_| Vec::with_capacity(panel.len()));
    let mut sums: [Vec<ScoreHeadReadout>; 8] =
        std::array::from_fn(|_| vec![ScoreHeadReadout::default(); 2 * heads]);
    for row in panel {
        if row.len() != n || !row.belongs_to(partition) || !keys.insert(row.orbit_key()) {
            return Err("invalid score-panel orbit");
        }
        tokens.push(
            row.codes()
                .iter()
                .map(|code| code.map(|v| (2. * v as f64 - 15.) / 85_f64.sqrt()))
                .collect::<Vec<_>>(),
        );
        let values = row.values();
        let mut local_identity: Option<ScoreLayerTrace> = None;
        for (index, regime) in ScoreRegime::ALL.into_iter().enumerate() {
            let base = if regime == ScoreRegime::EarlyIdentity {
                early
            } else {
                late
            };
            let result = late.score_prediction(early, &values, regime)?;
            if regime == ScoreRegime::Identity {
                // capture unchanged ordinary path (zero displacement,
                // same forward function) and compare actual H/V across late arms.
                local_identity = Some(result.layers[0].clone());
            } else if regime != ScoreRegime::EarlyIdentity {
                let identity = local_identity.as_ref().ok_or("missing score identity")?;
                let local = &result.layers[0];
                for (a, b) in [
                    (&identity.hidden, &local.hidden),
                    (&identity.normalized, &local.normalized),
                    (&identity.local_values, &local.local_values),
                    (&identity.b, &local.b),
                    (&identity.s, &local.s),
                    (&identity.delta_b, &local.delta_b),
                    (&identity.delta_s, &local.delta_s),
                    (&identity.probabilities_before, &local.probabilities_before),
                    (&identity.contraction_before, &local.contraction_before),
                ] {
                    if !exact_bits(a, b) {
                        return Err("layer-one context changed across score arms");
                    }
                }
            }
            for (layer, trace) in result.layers.iter().enumerate() {
                let local = check_score_trace(base, early, layer, regime, trace)?;
                for (sum, value) in sums[index][layer * heads..(layer + 1) * heads]
                    .iter_mut()
                    .zip(local)
                {
                    sum.accumulate(value);
                }
            }
            predictions[index].push(result.output.into_iter().map(f64::from).collect());
        }
    }
    let mut operators = Vec::new();
    for (index, regime) in ScoreRegime::ALL.into_iter().enumerate() {
        let examples = tokens
            .iter()
            .zip(&predictions[index])
            .map(|(tokens, predictions)| PanelExample {
                tokens,
                predictions,
            })
            .collect::<Vec<_>>();
        let metrics = symmetry_oracle::score_mixed_panel(&examples)
            .map_err(|_| "independent score panel rejected")?;
        for head in &mut sums[index] {
            head.finish((panel.len() * n) as f64);
        }
        let directional = |forward: bool| {
            let per_layer_head = sums[index]
                .iter()
                .map(|h| {
                    if forward {
                        h.r_forward_after
                    } else {
                        h.r_reverse_after
                    }
                })
                .collect::<Vec<_>>();
            DirectionalSelectivity {
                grand_mean: per_layer_head.iter().sum::<f64>() / per_layer_head.len() as f64,
                per_layer_head,
            }
        };
        let mixed = MixedPanel {
            metrics,
            selectivity_forward: directional(true),
            selectivity_reverse: directional(false),
        };
        operators.push(ScoreOperatorReadout {
            regime,
            mixed,
            heads: sums[index].clone(),
        });
    }
    let operators: [ScoreOperatorReadout; 8] =
        operators.try_into().map_err(|_| "score regime shape")?;
    let gram = operators[0].mixed.metrics.gram;
    if operators.iter().any(|op| op.mixed.metrics.gram != gram) {
        return Err("score panel Gram differs");
    }
    Ok(ScorePanel { operators })
}

#[cfg(test)]
mod frozen_witness_tests {
    use super::*;
    use crate::model::{Config, FrozenSupport, PositionValues, Relation};
    #[test]
    fn actual_denied_trace_refuses_nonzero_and_negative_zero() {
        let config = Config {
            sequence: 8,
            width: 4,
            heads: 2,
            layers: 2,
            inner: 6,
            relation: Relation::Ring,
            position_values: PositionValues::Shared,
        };
        let model = Model::new(config.clone(), 111).unwrap();
        let row = Content::new(vec![
            [0, 15],
            [3, 12],
            [4, 2],
            [5, 11],
            [8, 3],
            [15, 7],
            [9, 0],
            [1, 14],
        ])
        .unwrap();
        let (_, mut trace) = model
            .predict_with_frozen_support(&row.values(), FrozenSupport::Ll2)
            .unwrap();
        let mut hash = denied_header(&config, 1, FrozenSupport::Ll2).unwrap();
        assert_eq!(
            check_denied_trace(&mut hash, FrozenSupport::Ll2, &trace, &config).unwrap(),
            96
        );
        // Query0/key3 is denied. Corrupt the captured actual trace only.
        trace.probabilities[3] = 0.001;
        let mut hash = denied_header(&config, 1, FrozenSupport::Ll2).unwrap();
        assert!(check_denied_trace(&mut hash, FrozenSupport::Ll2, &trace, &config).is_err());
        trace.probabilities[3] = -0.0;
        assert!(check_denied_trace(&mut hash, FrozenSupport::Ll2, &trace, &config).is_err());
    }
}

/// Same actual scorer and pointwise witness convention as Model9, with only
/// the closed effective-bias overlay selected. The local mask is unchanged.
pub fn anchored_completion_panel_checked(
    anchor: &crate::model::AnchoredDormantBias<'_>,
    target: crate::data::Target,
    panel: &[Content],
    partition: Partition,
    operator: crate::model::FrozenSupport,
) -> Result<CheckedFrozenSupportPanel, &'static str> {
    use crate::data::Target;
    if partition != Partition::Development
        || !matches!(
            target,
            Target::MixedForwardReverse | Target::MixedForwardReverseNovel
        )
    {
        return Err("anchored completion requires Development O/N");
    }
    let model = anchor.source();
    operator.validate(model.config())?;
    let (measurements, witness) = mixed_panel_target_inner(
        model,
        target,
        panel,
        partition,
        Some(operator),
        Some(anchor),
    )?;
    Ok(CheckedFrozenSupportPanel {
        measurements,
        witness: witness.ok_or("missing actual anchored witness")?,
    })
}

/// Dedicated Model11 same-state support product witness. The aggregate
/// hash deliberately retains Model9's canonical order/domain for endpoint
/// replay, while per-layer hashes distinguish GL/LG and record no denied
/// slot digest on an open layer. Exactly one forward supplies each row.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LayerSupportForwardWitness {
    pub operator: crate::model::LayerSupport,
    pub prediction_digest: [u8; 32],
    pub denied_slots_checked: [u64; 2],
    pub denied_slots_digest: [Option<[u8; 32]>; 2],
    pub aggregate_denied_digest: Option<[u8; 32]>,
}
impl LayerSupportForwardWitness {
    pub fn legacy(self) -> Option<FrozenSupportForwardWitness> {
        self.operator
            .legacy()
            .map(|operator| FrozenSupportForwardWitness {
                operator,
                prediction_digest: self.prediction_digest,
                denied_slots_checked: self.denied_slots_checked.iter().sum(),
                denied_slots_digest: self.aggregate_denied_digest,
            })
    }
    pub fn validate(
        self,
        config: &crate::model::Config,
        examples: usize,
    ) -> Result<(), &'static str> {
        self.operator.validate(config)?;
        if self.prediction_digest == [0; 32] || examples == 0 || examples > 512 {
            return Err("invalid actual layer support prediction witness");
        }
        let mut total = 0;
        for layer in 0..2 {
            let count = (config.sequence * config.sequence
                - self.operator.schedule().layer(layer).pairs(config.sequence))
                * config.heads
                * examples;
            let expected = if count == 0 {
                None
            } else {
                Some(zero_digest(
                    layer_denied_header(config, examples, self.operator, Some(layer))?,
                    count as u64,
                ))
            };
            if self.denied_slots_checked[layer] != count as u64
                || self.denied_slots_digest[layer] != expected
            {
                return Err("layer denied +0 witness mismatch");
            }
            total += count;
        }
        let expected = if total == 0 {
            None
        } else {
            Some(zero_digest(
                layer_denied_header(config, examples, self.operator, None)?,
                total as u64,
            ))
        };
        if self.aggregate_denied_digest != expected {
            return Err("aggregate layer denied +0 witness mismatch");
        }
        if let Some(old) = self.legacy() {
            old.validate(config, examples)?;
        }
        Ok(())
    }
}
fn zero_digest(mut hash: sha2::Sha256, count: u64) -> [u8; 32] {
    use sha2::Digest;
    let zero = [0; 4096];
    let mut bytes = 4 * count;
    while bytes > 0 {
        let take = bytes.min(zero.len() as u64) as usize;
        hash.update(&zero[..take]);
        bytes -= take as u64;
    }
    hash.finalize().into()
}
fn layer_denied_header(
    config: &crate::model::Config,
    examples: usize,
    operator: crate::model::LayerSupport,
    layer: Option<usize>,
) -> Result<sha2::Sha256, &'static str> {
    use sha2::{Digest, Sha256};
    let mut hash = Sha256::new();
    if let Some(layer) = layer {
        hash.update(b"transformer-symmetry:layer-denied-slots:v1\0");
        hash.update((layer as u64).to_le_bytes());
    } else {
        hash.update(b"transformer-symmetry:frozen-denied-slots:v1\0");
    }
    hash.update(operator.schedule().mask_identity(config)?);
    for value in [examples, config.layers, config.heads, config.sequence] {
        hash.update((value as u64).to_le_bytes());
    }
    Ok(hash)
}
#[derive(Clone, Debug)]
pub struct CheckedLayerSupportPanel {
    pub measurements: MixedPanel,
    pub witness: LayerSupportForwardWitness,
}
/// Frozen native or closed borrowed completion field. No arbitrary
/// model replacement, training schedule or panel generation is permitted.
pub fn layer_support_panel_checked(
    model: &Model,
    target: crate::data::Target,
    panel: &[Content],
    partition: Partition,
    operator: crate::model::LayerSupport,
    anchor: Option<&crate::model::AnchoredDormantBias<'_>>,
) -> Result<CheckedLayerSupportPanel, &'static str> {
    use crate::{
        data::Target,
        model::{AttentionSupport, FrozenSupport},
    };
    use sha2::{Digest, Sha256};
    if partition != Partition::Development || panel.is_empty() || panel.len() > 512 {
        return Err("layer support requires exact Development O/N panel");
    }
    let profile = match target {
        Target::MixedForwardReverse => symmetry_oracle::MixedTargetProfile::Original,
        Target::MixedForwardReverseNovel => symmetry_oracle::MixedTargetProfile::Novel,
        _ => return Err("layer support target scope"),
    };
    operator.validate(model.config())?;
    FrozenSupport::from_schedule(model.attention_schedule())?.validate(model.config())?;
    crate::optimizer::validate_training_schedule(
        model.config(),
        model.attention_schedule(),
        target,
    )?;
    if anchor.is_some_and(|a| !std::ptr::eq(a.source(), model)) {
        return Err("foreign borrowed layer anchor");
    }
    let cfg = model.config();
    let n = cfg.sequence;
    let mut keys = BTreeSet::new();
    let mut tokens = Vec::new();
    let mut predictions = Vec::new();
    let mut forward_sums = vec![0.0; cfg.layers * cfg.heads];
    let mut reverse_sums = forward_sums.clone();
    let mut prediction_hash = Sha256::new();
    prediction_hash.update(b"transformer-symmetry:frozen-pointwise-predictions:v1\0");
    prediction_hash.update(operator.schedule().mask_identity(cfg)?);
    for value in [panel.len(), n] {
        prediction_hash.update((value as u64).to_le_bytes());
    }
    let mut denied: [Option<Sha256>; 2] = [None, None];
    for (layer, hash) in denied.iter_mut().enumerate() {
        if operator.schedule().layer(layer) != AttentionSupport::Global {
            *hash = Some(layer_denied_header(
                cfg,
                panel.len(),
                operator,
                Some(layer),
            )?);
        }
    }
    let mut aggregate = if denied.iter().any(Option::is_some) {
        Some(layer_denied_header(cfg, panel.len(), operator, None)?)
    } else {
        None
    };
    let mut counts = [0u64; 2];
    for row in panel {
        if row.len() != n || !row.belongs_to(partition) || !keys.insert(row.orbit_key()) {
            return Err("invalid layer panel orbit");
        }
        tokens.push(
            row.codes()
                .iter()
                .map(|code| code.map(|v| (2.0 * v as f64 - 15.0) / 85.0_f64.sqrt()))
                .collect::<Vec<_>>(),
        );
        let (prediction, trace) = if let Some(anchor) = anchor {
            anchor.predict_layer_support(&row.values(), operator)?
        } else {
            model.predict_with_layer_support(&row.values(), operator)?
        };
        if prediction.len() != n || prediction.iter().any(|v| !v.is_finite()) {
            return Err("invalid actual layer predictions");
        }
        for code in row.codes() {
            prediction_hash.update(code);
        }
        for value in &prediction {
            prediction_hash.update(value.to_bits().to_le_bytes());
        }
        // directional trace validates actual probability shape, finite
        // normalized rows. Denied word verification uses actual bit words.
        let (forward, reverse) = directional_two_way_trace(&trace)?;
        for layer in 0..2 {
            for head in 0..cfg.heads {
                for q in 0..n {
                    for k in 0..n {
                        if !operator.schedule().layer(layer).allows(n, q, k) {
                            let bits = trace.probabilities
                                [((layer * cfg.heads + head) * n + q) * n + k]
                                .to_bits();
                            if bits != 0 {
                                return Err("actual layer denied probability not +0");
                            }
                            denied[layer]
                                .as_mut()
                                .ok_or("missing layer denied hash")?
                                .update(bits.to_le_bytes());
                            aggregate
                                .as_mut()
                                .ok_or("missing aggregate denied hash")?
                                .update(bits.to_le_bytes());
                            counts[layer] += 1;
                        }
                    }
                }
            }
        }
        predictions.push(prediction.into_iter().map(f64::from).collect::<Vec<_>>());
        for (sum, value) in forward_sums.iter_mut().zip(forward.per_layer_head) {
            *sum += value;
        }
        for (sum, value) in reverse_sums.iter_mut().zip(reverse.per_layer_head) {
            *sum += value;
        }
    }
    let inputs = tokens
        .iter()
        .zip(&predictions)
        .map(|(tokens, predictions)| PanelExample {
            tokens,
            predictions,
        })
        .collect::<Vec<_>>();
    let metrics = symmetry_oracle::score_mixed_panel_for(&inputs, profile)
        .map_err(|_| "independent layer support score rejected")?;
    let reduce = |mut sums: Vec<f64>| {
        for value in &mut sums {
            *value /= panel.len() as f64;
        }
        DirectionalSelectivity {
            grand_mean: sums.iter().sum::<f64>() / sums.len() as f64,
            per_layer_head: sums,
        }
    };
    let witness = LayerSupportForwardWitness {
        operator,
        prediction_digest: prediction_hash.finalize().into(),
        denied_slots_checked: counts,
        denied_slots_digest: denied.map(|h| h.map(|h| h.finalize().into())),
        aggregate_denied_digest: aggregate.map(|h| h.finalize().into()),
    };
    witness.validate(cfg, panel.len())?;
    Ok(CheckedLayerSupportPanel {
        measurements: MixedPanel {
            metrics,
            selectivity_forward: reduce(forward_sums),
            selectivity_reverse: reduce(reverse_sums),
        },
        witness,
    })
}
