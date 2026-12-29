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
