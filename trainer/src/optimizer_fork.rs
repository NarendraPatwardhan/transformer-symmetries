//! An instantaneous, source-conditional AdamW direction intervention.
//! The native arm literally calls Training::update. Its next moments and cursor
//! are reused by the alternative, so only one real batch gradient is computed.
use super::*;
use crate::model::{FrozenSupport, AttentionSupport};

#[derive(Clone, Debug)]
pub struct TensorBudget {
    pub name: String,
    /// Norms of the actual f32 adaptive increments before decoupled decay/subtraction.
    pub native: f64,
    pub matched: f64,
    /// If rounding the final parameter subtraction gives unequal realized lengths,
    /// keep those lengths visible rather than describing them as exactly matched.
    pub realized_native: f64,
    pub realized_matched: f64,
}

pub struct PairedStep {
    pub native: Training,
    pub matched: Training,
    pub source: [u8; 32],
    pub next_batch: [u8; 32],
    pub tensor_budgets: Vec<TensorBudget>,
}

fn norm(values: &[f32]) -> f64 {
    values.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>().sqrt()
}

/// Native compilation must not enable fast-math reassociation: the native
/// adaptive increment is (rate * mhat) / denom, not rate * (mhat / denom).
pub fn paired_step(source: &Training, initial: &Training) -> Result<PairedStep, &'static str> {
    let source_witness = source.frozen_support_state_witness(initial)?;
    if source_witness.source != FrozenSupport::Ll2 || source_witness.step != 32
        || source.batch != 32 || source.work.unique_orbits != 1024
        || source.model.attention_schedule() != AttentionSchedule::TwoLayer([AttentionSupport::CircularWindow {radius: 2};2]) {
        return Err("only authenticated native LL2 checkpoints at step 32 are admissible");
    }
    let (batch,batch_digest)=committed_batch(source)?;
    let mut native = source.clone();
    native.update()?;
    if native.optimizer.step != 33 || native.data.cursor() != batch.cursor()
        || native.work.processed_examples != source.work.processed_examples + 32 {
        return Err("native step did not consume the committed next batch");
    }
    let mut matched = native.clone();
    let c = native.optimizer.config;
    let c1 = (1.0 - f64::from(c.beta1).powf(33.0)) as f32;
    let c2 = (1.0 - f64::from(c.beta2).powf(33.0)) as f32;
    let mut tensor_budgets = Vec::new();
    for tensor in source.model.tensors() {
        let decay = if tensor.decay {1.0-c.rate*c.decay} else {1.0};
        let mhat: Vec<_> = tensor.range.clone().map(|i| native.optimizer.first[i]/c1).collect();
        let delta: Vec<_> = tensor.range.clone().zip(&mhat).map(|(i,m)| {
            c.rate * *m / ((native.optimizer.second[i] / c2).sqrt() + c.epsilon)
        }).collect();
        let old_norm = norm(&delta);
        let direction_norm = norm(&mhat);
        if !old_norm.is_finite() || !direction_norm.is_finite()
            || (direction_norm == 0.0 && old_norm != 0.0) {
            return Err("nonfinite or degenerate direction");
        }
        let mut candidate = Vec::with_capacity(delta.len());
        let mut r_native_sq = 0.0f64;
        let mut r_matched_sq = 0.0f64;
        for ((i, &m), &dx) in tensor.range.clone().zip(&mhat).zip(&delta) {
            let from = decay * source.model.parameters[i];
            if (from - dx).to_bits() != native.model.parameters[i].to_bits() {
                return Err("native AdamW arithmetic parity failure");
            }
            // Exact sham for scalar or zero native increment; no division by a
            // tiny f32 norm. The scale itself is computed in f64 and rounded once.
            let alt = if delta.len()==1 || old_norm == 0.0 { dx }
                else { (f64::from(m) * (old_norm/direction_norm)) as f32 };
            let parameter = from - alt;
            if !alt.is_finite() || !parameter.is_finite() { return Err("nonfinite alternative"); }
            r_native_sq += (f64::from(native.model.parameters[i])-f64::from(from)).powi(2);
            r_matched_sq += (f64::from(parameter)-f64::from(from)).powi(2);
            matched.model.parameters[i] = parameter;
            candidate.push(alt);
        }
        let new_norm = norm(&candidate);
        // Binary32 rounding: each component's error <= eps * |value| + minsub.
        let error_bound = 2.0 * f64::from(f32::EPSILON)*old_norm
            + (delta.len() as f64).sqrt()*f64::from(f32::from_bits(1));
        if (new_norm-old_norm).abs() > error_bound {
            return Err("f32 per-tensor adaptive norm mismatch");
        }
        tensor_budgets.push(TensorBudget { name:tensor.name.clone(), native:old_norm, matched:new_norm,
            realized_native:r_native_sq.sqrt(), realized_matched:r_matched_sq.sqrt() });
    }
    // Includes dormant (masked) bias coordinates and both moment bits.
    native.frozen_support_state_witness(initial)?;
    matched.frozen_support_state_witness(initial)?;
    Ok(PairedStep { native, matched, source:source_witness.checkpoint, next_batch:batch_digest,tensor_budgets })
}

fn committed_batch(source:&Training)->Result<(Dataset,[u8;32]),&'static str>{
    let mut batch = source.data.clone();
    let mut batch_hash = Sha256::new();
    batch_hash.update(b"transformer-symmetry:q4-ordered-next-batch:v1\0");
    for _ in 0..source.batch {
        for code in batch.next()?.codes() { batch_hash.update(code); }
    }

    Ok((batch,batch_hash.finalize().into()))
}
pub fn next_batch_digest(source:&Training)->Result<[u8;32],&'static str>{Ok(committed_batch(source)?.1)}
