//! Public development evaluation. The independent oracle owns the primary
//! target formula and metric aggregation. A protected host, separate
//! evaluation executable and sealed panels are not yet present.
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
        if row.partition() != Partition::Development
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
