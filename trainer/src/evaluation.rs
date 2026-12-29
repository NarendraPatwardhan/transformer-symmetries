//! Scoped evaluation. The independent oracle owns the primary
//! target formula and metric aggregation. The owner-side separate
//! evaluator process enforces partition scope; actual sealed experiments are not yet admitted.
use crate::{
    data::{Content, Partition, Teacher},
    model::Model,
};
use std::collections::BTreeSet;
use symmetry_oracle::{PanelExample, PanelMetrics, score_panel};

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
    score_panel(&inputs, teacher.power).map_err(|_| "independent development score rejected")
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
        let score = score_panel(&inputs, teacher.power)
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
    use crate::data::Target;
    if panel.is_empty()
        || !matches!(
            partition,
            Partition::Development | Partition::Discovery | Partition::SealedVerification
        )
    {
        return Err("invalid mixed-panel scope");
    }
    let n = model.config().sequence;
    Target::MixedForwardReverse.validate(n)?;
    let mut keys = BTreeSet::new();
    let mut tokens = Vec::with_capacity(panel.len());
    let mut predictions = Vec::with_capacity(panel.len());
    let head_count = model.config().layers * model.config().heads;
    let mut forward_sums = vec![0.0; head_count];
    let mut reverse_sums = vec![0.0; head_count];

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
        let (prediction, attention) = model.predict_with_attention(&row.values())?;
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
    let metrics = symmetry_oracle::score_mixed_panel(&inputs)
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
    Ok(MixedPanel {
        metrics,
        selectivity_forward: reduce(forward_sums),
        selectivity_reverse: reduce(reverse_sums),
    })
}
