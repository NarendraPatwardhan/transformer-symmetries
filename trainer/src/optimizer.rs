//! AdamW reference and atomic in-memory/serialized checkpoint state. The independent
//! external authorization and capture contract remains a separate obligation.
use crate::{
    data::{Dataset, Partition, Target, Teacher},
    model::{AttentionSchedule, AttentionSupport, Config, Model, PositionValues, Relation},
};
use sha2::{Digest, Sha256};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AdamWConfig {
    pub rate: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub epsilon: f32,
    pub decay: f32,
}
impl AdamWConfig {
    pub fn validate(self) -> Result<(), &'static str> {
        if ![self.rate, self.beta1, self.beta2, self.epsilon, self.decay]
            .iter()
            .all(|v| v.is_finite())
            || self.rate <= 0.0
            || !(0.0..1.0).contains(&self.beta1)
            || !(0.0..1.0).contains(&self.beta2)
            || self.epsilon <= 0.0
            || self.decay < 0.0
            || self.rate * self.decay >= 1.0
        {
            return Err("invalid AdamW");
        }
        Ok(())
    }
}
#[derive(Clone, Debug)]
pub struct AdamW {
    config: AdamWConfig,
    first: Vec<f32>,
    second: Vec<f32>,
    step: u32,
}
impl AdamW {
    pub fn new(model: &Model, config: AdamWConfig) -> Result<Self, &'static str> {
        config.validate()?;
        Ok(Self {
            config,
            first: vec![0.0; model.active_parameters()],
            second: vec![0.0; model.active_parameters()],
            step: 0,
        })
    }
    pub fn step(&self) -> u32 {
        self.step
    }
    /// m_t, v_t are exponential moments; decay is decoupled and applied only
    /// to matrix weights. Epsilon is outside sqrt with bias correction.
    pub fn update(&mut self, model: &mut Model, gradient: &[f32]) -> Result<(), &'static str> {
        if gradient.len() != self.first.len()
            || gradient.len() != model.active_parameters()
            || gradient.iter().any(|v| !v.is_finite())
        {
            return Err("invalid gradient");
        }
        let step = self.step.checked_add(1).ok_or("step overflow")?;
        let mut next_model = model.parameters.clone();
        let mut first = self.first.clone();
        let mut second = self.second.clone();
        let c = self.config;
        let correction1 = (1.0 - (c.beta1 as f64).powf(step as f64)) as f32;
        let correction2 = (1.0 - (c.beta2 as f64).powf(step as f64)) as f32;
        for tensor in &model.tensors {
            for i in tensor.range.clone() {
                let g = gradient[i];
                first[i] = c.beta1 * first[i] + (1.0 - c.beta1) * g;
                second[i] = c.beta2 * second[i] + (1.0 - c.beta2) * g * g;
                let decay = if tensor.decay {
                    1.0 - c.rate * c.decay
                } else {
                    1.0
                };
                next_model[i] = decay * next_model[i]
                    - c.rate * (first[i] / correction1)
                        / ((second[i] / correction2).sqrt() + c.epsilon);
            }
        }
        if next_model
            .iter()
            .chain(&first)
            .chain(&second)
            .any(|v| !v.is_finite())
        {
            return Err("nonfinite optimizer state");
        }
        model.parameters = next_model;
        self.first = first;
        self.second = second;
        self.step = step;
        Ok(())
    }
}
/// Deliberately narrow candidate profile. Dense is the exact historical
/// workload; only two radius-two circular layers at n=8, Ring, Shared,
/// and the original/novel mixed teachers are newly admitted. The native
/// model's other public forward masks remain non-training fixtures.
pub fn validate_training_schedule(
    config: &Config,
    schedule: AttentionSchedule,
    target: Target,
) -> Result<(), &'static str> {
    schedule.validate(config)?;
    if schedule == AttentionSchedule::Dense {
        return Ok(());
    }
    let local = AttentionSupport::CircularWindow { radius: 2 };
    if config.sequence != 8
        || config.layers != 2
        || config.relation != Relation::Ring
        || config.position_values != PositionValues::Shared
        || schedule != AttentionSchedule::TwoLayer([local, local])
        || !matches!(
            target,
            Target::MixedForwardReverse | Target::MixedForwardReverseNovel
        )
    {
        return Err("unsupported masked training profile");
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Work {
    pub updates: u64,
    pub unique_orbits: u64,
    pub processed_examples: u64,
    pub processed_tokens: u64,
    /// Leading matrix and admitted attention-pair MACs, excluding scalar nonlinearities,
    /// normalization, AdamW, target construction and evaluation. Not wall time.
    pub forward_macs: u64,
    pub backward_macs: u64,
}
impl Work {
    /// Compute the same bounded operation counters without running a
    /// model. Used by public resource/wire checks, not measured runtime.
    pub fn expected(
        config: &Config,
        schedule: AttentionSchedule,
        batch: usize,
        updates: u32,
    ) -> Result<Self, &'static str> {
        config.validate()?;
        schedule.validate(config)?;
        if !(1..=64).contains(&batch) || updates > 4096 {
            return Err("invalid work envelope");
        }
        let mut work = Self::default();
        for _ in 0..updates {
            work = work.add_batch(config, schedule, batch)?;
        }
        Ok(work)
    }
    fn add_batch(
        self,
        config: &Config,
        schedule: AttentionSchedule,
        batch: usize,
    ) -> Result<Self, &'static str> {
        let n = config.sequence as u64;
        let d = config.width as u64;
        let inner = config.inner as u64;
        let l = config.layers as u64;
        let b = batch as u64;
        let pairs = schedule.pair_count(config) as u64;
        let forward = b * n * (3 * d + l * (4 * d * d + 2 * d * inner)) + 2 * b * pairs * d;
        // Score/value each have two backward contractions; embedding input
        // gradient calculated even though it is discarded.
        Ok(Self {
            updates: self.updates.checked_add(1).ok_or("counter overflow")?,
            unique_orbits: self
                .unique_orbits
                .checked_add(b)
                .ok_or("counter overflow")?,
            processed_examples: self
                .processed_examples
                .checked_add(b)
                .ok_or("counter overflow")?,
            processed_tokens: self
                .processed_tokens
                .checked_add(b * n)
                .ok_or("counter overflow")?,
            forward_macs: self
                .forward_macs
                .checked_add(forward)
                .ok_or("counter overflow")?,
            backward_macs: self
                .backward_macs
                .checked_add(2 * forward)
                .ok_or("counter overflow")?,
        })
    }
}
#[derive(Clone, Debug)]
pub struct Training {
    model: Model,
    initial_parameters: [u8; 32],
    data_seed: u64,
    optimizer: AdamW,
    data: Dataset,
    target: Target,
    work: Work,
    batch: usize,
    maximum_updates: u32,
}
impl Training {
    pub fn new(
        model: Model,
        optimizer: AdamWConfig,
        teacher: Teacher,
        data_seed: u64,
        batch: usize,
        maximum_updates: u32,
    ) -> Result<Self, &'static str> {
        Self::new_target(
            model,
            optimizer,
            Target::Primary(teacher),
            data_seed,
            batch,
            maximum_updates,
        )
    }

    pub fn new_target(
        model: Model,
        optimizer: AdamWConfig,
        target: Target,
        data_seed: u64,
        batch: usize,
        maximum_updates: u32,
    ) -> Result<Self, &'static str> {
        validate_training_schedule(model.config(), model.attention_schedule(), target)?;
        if !(1..=64).contains(&batch) || maximum_updates == 0 || maximum_updates > 4096 {
            return Err("invalid training envelope");
        }
        target.validate(model.config.sequence)?;
        let data = Dataset::new(model.config.sequence, Partition::Train, data_seed)?;
        let optimizer = AdamW::new(&model, optimizer)?;
        let mut initial = Sha256::new();
        initial.update(b"transformer-symmetry:initial-weights:v1\0");
        for value in model.parameters() {
            initial.update(value.to_bits().to_le_bytes());
        }
        Ok(Self {
            model,
            initial_parameters: initial.finalize().into(),
            data_seed,
            optimizer,
            data,
            target,
            work: Work::default(),
            batch,
            maximum_updates,
        })
    }
    pub fn model(&self) -> &Model {
        &self.model
    }
    pub fn target(&self) -> Target {
        self.target
    }
    pub fn work(&self) -> Work {
        self.work
    }
    pub fn update(&mut self) -> Result<f32, &'static str> {
        if self.optimizer.step >= self.maximum_updates {
            return Err("training envelope exhausted");
        }
        // No partial update is committed after a failed sample, gradient, or
        // optimizer check. The caller must record the failure, not retry blindly.
        let mut data = self.data.clone();
        let mut gradient = vec![0.0; self.model.active_parameters()];
        let mut loss = 0.0;
        for _ in 0..self.batch {
            let content = data.next()?;
            let (value, g) = self
                .model
                .loss_gradient(&content.values(), &self.target.targets(&content)?)?;
            loss += value / self.batch as f32;
            for (dst, src) in gradient.iter_mut().zip(g) {
                *dst += src / self.batch as f32;
            }
        }
        if !loss.is_finite() {
            return Err("nonfinite batch loss");
        }
        let work = self.work.add_batch(
            &self.model.config,
            self.model.attention_schedule(),
            self.batch,
        )?;
        self.optimizer.update(&mut self.model, &gradient)?;
        self.data = data;
        self.work = work;
        Ok(loss)
    }
    pub fn checkpoint(&self) -> Checkpoint {
        Checkpoint {
            state: self.clone(),
            digest: self.fingerprint(),
        }
    }
    pub fn resume(checkpoint: &Checkpoint) -> Result<Self, &'static str> {
        if checkpoint.state.fingerprint() != checkpoint.digest {
            return Err("checkpoint digest mismatch");
        }
        Ok(checkpoint.state.clone())
    }
}
#[derive(Clone)]
pub struct Checkpoint {
    state: Training,
    digest: [u8; 32],
}
impl Checkpoint {
    pub fn digest(&self) -> [u8; 32] {
        self.digest
    }
}

impl Training {
    /// Canonical little-endian wire; no Debug formatting, host endianness or
    /// hash-map order. Resume requires the independent frozen initial spec.
    fn specification(&self) -> Vec<u8> {
        // Preserve the original TSCP1 prefix and every field for old
        // primary targets. MixedForwardReverse has its own typed format.
        let masked = self.model.attention_schedule() != AttentionSchedule::Dense;
        let mut bytes = if masked {
            b"TSCP5:f32-cpu\0".as_slice()
        } else {
            match self.target {
                Target::Primary(_) => b"TSCP1:f32-cpu\0",
                Target::MixedForwardReverse => b"TSCP2:f32-cpu\0",
                Target::MixedForwardReverseNovel => b"TSCP3:f32-cpu\0",
                Target::MixedForwardReverseRadial => b"TSCP4:f32-cpu\0",
            }
        }
        .to_vec();
        let c = &self.model.config;
        for value in [c.sequence, c.width, c.heads, c.layers, c.inner, self.batch] {
            bytes.extend_from_slice(&(value as u64).to_le_bytes());
        }
        use crate::model::{PositionValues, Relation};
        let tag = match &c.relation {
            Relation::None => 0,
            Relation::Set => 1,
            Relation::Ring => 2,
            Relation::Conjugate(_) => 3,
            Relation::Unrestricted => 4,
            Relation::Dihedral => 5,
        };
        bytes.extend_from_slice(&[
            tag,
            match c.position_values {
                PositionValues::None => 0,
                PositionValues::Shared => 1,
                PositionValues::Absolute => 2,
            },
        ]);
        if let Relation::Conjugate(order) = &c.relation {
            for &i in order {
                bytes.extend_from_slice(&(i as u64).to_le_bytes());
            }
        }
        if masked {
            // Fixed tag for exact LL radius2 plus a digest of every
            // allowed predicate; old dense specs have no added bytes.
            bytes.extend_from_slice(b"circular-ll-r2-008\0");
            bytes.extend_from_slice(
                &self
                    .model
                    .attention_schedule()
                    .mask_identity(c)
                    .expect("validated schedule"),
            );
        }
        bytes.extend_from_slice(&self.model.initialization_seed().to_le_bytes());
        bytes.extend_from_slice(&self.initial_parameters);
        bytes.extend_from_slice(&self.data_seed.to_le_bytes());
        match self.target {
            Target::Primary(teacher) => {
                for value in teacher.power {
                    bytes.extend_from_slice(&value.to_bits().to_le_bytes());
                }
                bytes.extend_from_slice(&(teacher.lag as u64).to_le_bytes());
            }
            Target::MixedForwardReverse => {
                bytes.extend_from_slice(b"directional-mixture-003\0");
                for value in Target::MIXED_COEFFICIENTS {
                    bytes.extend_from_slice(&value.to_bits().to_le_bytes());
                }
            }
            Target::MixedForwardReverseNovel => {
                bytes.extend_from_slice(b"directional-mixture-005\0");
                // The exact approved coefficient expression is repeated
                // here to pin the canonical target format.
                for value in [1.0 / 5.0, 24.0_f64.sqrt() / 5.0] {
                    bytes.extend_from_slice(&value.to_bits().to_le_bytes());
                }
            }
            Target::MixedForwardReverseRadial => {
                bytes.extend_from_slice(b"directional-mixture-006\0");
                // Match .8 exactly; scaling the novel off coordinate in
                // floating arithmetic would not necessarily give these bits.
                for value in [(2.0_f64 / 3.0).sqrt() * (1.0 / 5.0), 4.0 / 5.0] {
                    bytes.extend_from_slice(&value.to_bits().to_le_bytes());
                }
            }
        }
        let opt = self.optimizer.config;
        for value in [opt.rate, opt.beta1, opt.beta2, opt.epsilon, opt.decay] {
            bytes.extend_from_slice(&value.to_bits().to_le_bytes());
        }
        bytes.extend_from_slice(&self.maximum_updates.to_le_bytes());
        bytes
    }
    fn state_bytes(&self) -> Vec<u8> {
        let mut bytes = self.specification();
        bytes.extend_from_slice(&self.optimizer.step.to_le_bytes());
        for buffer in [
            &self.model.parameters,
            &self.optimizer.first,
            &self.optimizer.second,
        ] {
            for value in buffer {
                bytes.extend_from_slice(&value.to_bits().to_le_bytes());
            }
        }
        for value in [
            self.work.updates,
            self.work.unique_orbits,
            self.work.processed_examples,
            self.work.processed_tokens,
            self.work.forward_macs,
            self.work.backward_macs,
        ] {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        let (state, keys) = self.data.cursor();
        bytes.extend_from_slice(&state.to_le_bytes());
        bytes.extend_from_slice(&(keys.len() as u64).to_le_bytes());
        for key in keys {
            for row in key {
                bytes.extend_from_slice(&row);
            }
        }
        bytes
    }
    fn digest(bytes: &[u8]) -> [u8; 32] {
        let mut hash = Sha256::new();
        hash.update(b"transformer-symmetry:training-state:v1\0");
        hash.update(bytes);
        hash.finalize().into()
    }
    pub fn fingerprint(&self) -> [u8; 32] {
        Self::digest(&self.state_bytes())
    }
    pub fn encode_checkpoint(&self) -> Vec<u8> {
        let mut bytes = self.state_bytes();
        bytes.extend_from_slice(&Self::digest(&bytes));
        bytes
    }
    /// Reject malformed/cross-spec/corrupt states and inconsistent accounting.
    /// The caller must separately authenticate the expected artifact identity.
    /// Recomputed hash alone is not evidence that these weights were trained.
    pub fn resume_bytes(
        initial: &Self,
        bytes: &[u8],
        expected_digest: [u8; 32],
    ) -> Result<Self, &'static str> {
        if initial.optimizer.step != 0 {
            return Err("resume specification must be initial state");
        }
        let length = bytes.len().checked_sub(32).ok_or("truncated checkpoint")?;
        let (payload, digest) = bytes.split_at(length);
        if digest != expected_digest || Self::digest(payload) != expected_digest {
            return Err("checkpoint digest mismatch");
        }
        let prefix = initial.specification();
        let mut cursor = payload
            .strip_prefix(prefix.as_slice())
            .ok_or("checkpoint spec mismatch")?;
        fn take<const N: usize>(cursor: &mut &[u8]) -> Result<[u8; N], &'static str> {
            let value = cursor
                .get(..N)
                .ok_or("truncated checkpoint")?
                .try_into()
                .unwrap();
            *cursor = &cursor[N..];
            Ok(value)
        }
        let step = u32::from_le_bytes(take(&mut cursor)?);
        if step > initial.maximum_updates {
            return Err("checkpoint exceeds step cap");
        }
        let mut result = initial.clone();
        for buffer in [
            &mut result.model.parameters,
            &mut result.optimizer.first,
            &mut result.optimizer.second,
        ] {
            for value in buffer {
                *value = f32::from_bits(u32::from_le_bytes(take(&mut cursor)?));
                if !value.is_finite() {
                    return Err("nonfinite checkpoint");
                }
            }
        }
        if step == 0
            && (result.model.parameters != initial.model.parameters
                || result
                    .optimizer
                    .first
                    .iter()
                    .chain(&result.optimizer.second)
                    .any(|value| *value != 0.0))
        {
            return Err("invalid zero-step state");
        }
        if result.optimizer.second.iter().any(|&v| v < 0.0) {
            return Err("invalid second moment");
        }
        let mut observed = [0u64; 6];
        for value in &mut observed {
            *value = u64::from_le_bytes(take(&mut cursor)?);
        }
        let mut work = Work::default();
        for _ in 0..step {
            work = work.add_batch(
                &result.model.config,
                result.model.attention_schedule(),
                result.batch,
            )?;
        }
        if observed
            != [
                work.updates,
                work.unique_orbits,
                work.processed_examples,
                work.processed_tokens,
                work.forward_macs,
                work.backward_macs,
            ]
        {
            return Err("checkpoint work mismatch");
        }
        let state = u64::from_le_bytes(take(&mut cursor)?);
        let count = u64::from_le_bytes(take(&mut cursor)?);
        if count != work.unique_orbits {
            return Err("checkpoint orbit count mismatch");
        }
        let n = result.model.config.sequence;
        if cursor.len() != count as usize * n * 2 {
            return Err("checkpoint orbit byte count mismatch");
        }
        let mut keys = Vec::with_capacity(count as usize);
        for _ in 0..count {
            let mut key = Vec::with_capacity(n);
            for _ in 0..n {
                key.push(take(&mut cursor)?);
            }
            keys.push(key);
        }
        // Restore validates actual canonical keys and train partition.
        // Re-run the deterministic bounded stream to establish cursor and
        // accepted orbit provenance, not merely a caller-supplied count.
        let mut replay = initial.data.clone();
        for _ in 0..count {
            replay.next()?;
        }
        if replay.cursor() != (state, keys.clone()) {
            return Err("checkpoint orbit provenance mismatch");
        }
        result.data = Dataset::restore(n, Partition::Train, state, keys)?;
        result.work = work;
        result.optimizer.step = step;
        if result.state_bytes() != payload {
            return Err("noncanonical checkpoint");
        }
        Ok(result)
    }
}
#[cfg(test)]
mod checkpoint_adversaries {
    use super::*;
    use crate::model::{PositionValues, Relation};
    #[test]
    fn checksum_valid_cursor_forgery_is_not_provenance() {
        let model = Model::new(
            Config {
                sequence: 5,
                width: 4,
                heads: 2,
                layers: 1,
                inner: 4,
                relation: Relation::Ring,
                position_values: PositionValues::Absolute,
            },
            1,
        )
        .unwrap();
        let initial = Training::new(
            model,
            AdamWConfig {
                rate: 0.003,
                beta1: 0.9,
                beta2: 0.99,
                epsilon: 1e-8,
                decay: 0.01,
            },
            Teacher {
                power: [1.0, 0.0, 0.0],
                lag: 1,
            },
            2,
            2,
            3,
        )
        .unwrap();
        let mut trained = initial.clone();
        trained.update().unwrap();
        let mut bytes = trained.state_bytes();
        let last = bytes.len() - 1;
        bytes[last] = (bytes[last] + 1) % 16;
        let digest = Training::digest(&bytes);
        bytes.extend_from_slice(&digest);
        assert!(Training::resume_bytes(&initial, &bytes, digest).is_err());
    }
}

/// Exact frozen-state diagnostic. Digest includes named shape/decay metadata
/// and every raw parameter and Adam first/second-moment bit in native order.
#[derive(Clone, Debug, PartialEq)]
pub struct FrozenSupportStateWitness {
    pub source: crate::model::FrozenSupport,
    pub step: u32,
    pub checkpoint: [u8; 32],
    pub named_state_digest: [u8; 32],
    /// LL2-only layer-major/head-major active-lag mean change, in effective logits.
    /// This is a relative-bias gauge diagnostic, not a gauge correction.
    pub active_bias_mean_shift: Vec<f64>,
    /// LL2-only dormant lag3/4/5 raw values in layer/head/lag order.
    /// Moment bits checked against exact zero; no decoupled bias decay.
    pub dormant_raw_bits: Vec<u32>,
}
impl Training {
    pub fn frozen_support_state_witness(
        &self,
        initial: &Training,
    ) -> Result<FrozenSupportStateWitness, &'static str> {
        use crate::model::FrozenSupport;
        let source = FrozenSupport::from_schedule(self.model.attention_schedule())?;
        source.validate(self.model.config())?;
        if initial.optimizer.step != 0
            || initial.specification() != self.specification()
            || !matches!(
                self.target,
                Target::MixedForwardReverse | Target::MixedForwardReverseNovel
            )
        {
            return Err("frozen support exact source specification mismatch");
        }
        let mut hash = Sha256::new();
        hash.update(b"transformer-symmetry:frozen-named-state:v1\0");
        for tensor in self.model.tensors() {
            hash.update((tensor.name.len() as u64).to_le_bytes());
            hash.update(tensor.name.as_bytes());
            for n in [
                tensor.rows,
                tensor.columns,
                tensor.range.start,
                tensor.range.end,
            ] {
                hash.update((n as u64).to_le_bytes());
            }
            hash.update([u8::from(tensor.decay)]);
            for i in tensor.range.clone() {
                for value in [
                    self.model.parameters()[i],
                    self.optimizer.first[i],
                    self.optimizer.second[i],
                ] {
                    hash.update(value.to_bits().to_le_bytes());
                }
            }
        }
        let mut active_bias_mean_shift = Vec::new();
        let mut dormant_raw_bits = Vec::new();
        // Native cue: beta=1.5, lag+1, 8 relative slots, raw coordinate
        // multiplies sqrt(8); bias tensors are not decayed by AdamW.
        let initial_dormant = (-0.1875_f32 * 8.0_f32.sqrt()).to_bits();
        // Native f32 multiplication rounds the mathematically exact -3/16
        // effective bias to 0xbe3fffff (-0.1874999850988388), one ULP
        // toward zero. Keep actual stored bits, never rewrite to ideal.
        let effective_dormant = f32::from_bits(initial_dormant) * (1.0 / 8.0_f32.sqrt());
        if initial_dormant != 0xbf07c3b6 || effective_dormant.to_bits() != 0xbe3fffff {
            return Err("unsupported native cue rounding");
        }
        let scale = 1.0 / 8.0_f32.sqrt();
        for layer in 0..self.model.config().layers {
            let name = format!("block/{layer}/bias");
            let tensor = self
                .model
                .tensors()
                .iter()
                .find(|t| t.name == name)
                .ok_or("missing frozen bias tensor")?;
            if tensor.decay || tensor.columns != 8 || tensor.rows != self.model.config().heads {
                return Err("wrong frozen bias schema");
            }
            for head in 0..tensor.rows {
                let start = tensor.range.start + head * 8;
                let active = [0, 1, 2, 6, 7];
                let mean = |state: &Training| {
                    active
                        .into_iter()
                        .map(|lag| f64::from(state.model.parameters()[start + lag] * scale))
                        .sum::<f64>()
                        / 5.0
                };
                if source == FrozenSupport::Ll2 {
                    active_bias_mean_shift.push(mean(self) - mean(initial));
                }
                for lag in [3, 4, 5] {
                    let i = start + lag;
                    if initial.model.parameters()[i].to_bits() != initial_dormant
                        || (initial.model.parameters()[i] * scale).to_bits()
                            != effective_dormant.to_bits()
                    {
                        return Err("frozen support initial dormant cue mismatch");
                    }
                    if source == FrozenSupport::Ll2 {
                        if self.model.parameters()[i].to_bits() != initial_dormant
                            || self.optimizer.first[i].to_bits() != 0
                            || self.optimizer.second[i].to_bits() != 0
                        {
                            return Err("LL2 dormant raw bits/moments changed");
                        }
                        dormant_raw_bits.push(self.model.parameters()[i].to_bits());
                    }
                }
            }
        }
        Ok(FrozenSupportStateWitness {
            source,
            step: self.optimizer.step,
            checkpoint: self.fingerprint(),
            named_state_digest: hash.finalize().into(),
            active_bias_mean_shift,
            dormant_raw_bits,
        })
    }
}

impl AdamW {
    /// Immutable checkpoint access for the separately versioned selective-training experiment.
    pub fn moment_buffers(&self) -> (&[f32], &[f32]) {
        (&self.first, &self.second)
    }
}

impl AdamW {
    /// Restore the exact optimizer moments as well as weights before a
    /// bounded same-state twin update. The independently bound spec fixes
    /// AdamW's rate, betas, epsilon and decay; the wire fixes the step.
    pub fn restore_moments(
        model: &Model,
        config: AdamWConfig,
        step: u32,
        first: Vec<f32>,
        second: Vec<f32>,
    ) -> Result<Self, &'static str> {
        config.validate()?;
        if step > 512
            || first.len() != model.active_parameters()
            || second.len() != first.len()
            || first.iter().chain(&second).any(|x| !x.is_finite())
            || second.iter().any(|&x| x < 0.0)
        {
            return Err("invalid moment checkpoint");
        }
        Ok(Self {
            config,
            first,
            second,
            step,
        })
    }
}
