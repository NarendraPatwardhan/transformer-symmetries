//! Input identity is the unnormalized paired row multiset, not float bits.
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;

pub const MAX_SEQUENCE: usize = 64;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Partition {
    Train,
    Development,
    Verification,
    Discovery,
    SealedVerification,
}

#[derive(Clone, Debug)]
pub struct Stream {
    state: u64,
}
impl Stream {
    pub fn named(seed: u64, domain: &str) -> Self {
        let mut hash = Sha256::new();
        hash.update(b"transformer-symmetry:stream:v1\0");
        hash.update(seed.to_le_bytes());
        hash.update((domain.len() as u64).to_le_bytes());
        hash.update(domain.as_bytes());
        let digest = hash.finalize();
        Self {
            state: u64::from_le_bytes(digest[..8].try_into().unwrap()),
        }
    }
    pub fn from_state(state: u64) -> Self {
        Self { state }
    }
    pub fn state(&self) -> u64 {
        self.state
    }
    // SplitMix64, fixed wrapping operations independent of host byte order.
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e3779b97f4a7c15);
        let mut value = self.state;
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d049bb133111eb);
        value ^ (value >> 31)
    }
    pub fn unit(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 * (1.0 / 16777216.0)
    }
}
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Content(Vec<[u8; 2]>);
impl Content {
    pub fn new(rows: Vec<[u8; 2]>) -> Result<Self, &'static str> {
        if rows.len() < 5 || rows.len() > MAX_SEQUENCE || rows.iter().flatten().any(|&v| v >= 16) {
            return Err("invalid content shape/code");
        }
        Ok(Self(rows))
    }
    pub fn codes(&self) -> &[[u8; 2]] {
        &self.0
    }
    pub fn len(&self) -> usize {
        self.0.len()
    }
    pub fn values(&self) -> Vec<f32> {
        self.0
            .iter()
            .flatten()
            .map(|&code| (2.0 * code as f32 - 15.0) / 85.0_f32.sqrt())
            .collect()
    }
    pub fn orbit_key(&self) -> Vec<[u8; 2]> {
        let mut key = self.0.clone();
        key.sort_unstable();
        key
    }
    pub fn partition_bucket(&self) -> u8 {
        let mut hash = Sha256::new();
        hash.update(b"transformer-symmetry:orbit-split:v1\0");
        hash.update((self.len() as u64).to_le_bytes());
        for row in self.orbit_key() {
            hash.update(row);
        }
        hash.finalize()[0]
    }
    pub fn partition(&self) -> Partition {
        match self.partition_bucket() {
            0..=191 => Partition::Train,
            192..=223 => Partition::Development,
            _ => Partition::Verification,
        }
    }
    pub fn belongs_to(&self, partition: Partition) -> bool {
        match partition {
            Partition::Discovery => (224..=239).contains(&self.partition_bucket()),
            Partition::SealedVerification => (240..=255).contains(&self.partition_bucket()),
            other => self.partition() == other,
        }
    }
    /// destination-to-source convention; reject non-permutations.
    pub fn permute(&self, order: &[usize]) -> Result<Self, &'static str> {
        if order.len() != self.len()
            || order.iter().any(|&i| i >= self.len())
            || order.iter().copied().collect::<BTreeSet<_>>().len() != self.len()
        {
            return Err("invalid row permutation");
        }
        Self::new(order.iter().map(|&i| self.0[i]).collect())
    }
}
#[derive(Clone, Copy, Debug)]
pub struct Teacher {
    pub power: [f64; 3],
    pub lag: usize,
}
impl Teacher {
    pub fn validate(self, n: usize) -> Result<(), &'static str> {
        if n < 5
            || self.lag == 0
            || self.lag >= n
            || self.power.iter().any(|&v| !v.is_finite() || v < 0.0)
            || (self.power.iter().sum::<f64>() - 1.0).abs() > 1e-12
        {
            return Err("invalid teacher");
        }
        Ok(())
    }
    pub fn components(self, content: &Content) -> Result<Vec<[f64; 3]>, &'static str> {
        let n = content.len();
        self.validate(n)?;
        let values: Vec<f64> = content
            .0
            .iter()
            .flatten()
            .map(|&v| (2.0 * v as f64 - 15.0) / 85.0_f64.sqrt())
            .collect();
        let size = n as f64;
        Ok((0..n)
            .map(|i| {
                let u = values[2 * i];
                let global = (0..n)
                    .filter(|&j| j != i)
                    .map(|j| values[2 * j + 1])
                    .sum::<f64>();
                let neighbor = values[2 * ((i + self.lag) % n) + 1];
                let average = global / (size - 1.0);
                let weight = (12.0 / (size * size - 1.0)).sqrt() * (i as f64 - (size - 1.0) / 2.0);
                [
                    u * global / (size - 1.0).sqrt(),
                    u * (neighbor - average) / (1.0 - 1.0 / (size - 1.0)).sqrt(),
                    weight * u * neighbor,
                ]
            })
            .collect())
    }
    pub fn targets(self, content: &Content) -> Result<Vec<f32>, &'static str> {
        let scale = self.power.map(f64::sqrt);
        Ok(self
            .components(content)?
            .iter()
            .map(|row| row.iter().zip(scale).map(|(v, s)| v * s).sum::<f64>() as f32)
            .collect())
    }
}
/// Typed task identity. Historical Teacher literals, their power-simplex
/// semantics and their checkpoint encoding stay unchanged. Revision 003
/// authorizes one fixed, distinct two-template directional mixture at n=8.
#[derive(Clone, Copy, Debug)]
pub enum Target {
    Primary(Teacher),
    MixedForwardReverse,
    MixedForwardReverseNovel,
    MixedForwardReverseRadial,
}
impl Target {
    pub const MIXED_COEFFICIENTS: [f64; 2] = [3.0 / 5.0, 4.0 / 5.0];

    /// The registered chart, never a caller-selected continuous coefficient.
    /// The radial point is deliberately off the unit sphere: do not normalize it.
    pub fn mixed_coefficients(self) -> Option<[f64; 2]> {
        match self {
            Self::Primary(_) => None,
            Self::MixedForwardReverse => Some(Self::MIXED_COEFFICIENTS),
            Self::MixedForwardReverseNovel => Some([1.0 / 5.0, 24.0_f64.sqrt() / 5.0]),
            Self::MixedForwardReverseRadial => {
                Some([(2.0_f64 / 3.0).sqrt() * (1.0 / 5.0), 4.0 / 5.0])
            }
        }
    }

    pub fn validate(self, n: usize) -> Result<(), &'static str> {
        match self {
            Self::Primary(teacher) => teacher.validate(n),
            Self::MixedForwardReverse
            | Self::MixedForwardReverseNovel
            | Self::MixedForwardReverseRadial
                if n == 8 =>
            {
                Ok(())
            }
            Self::MixedForwardReverse
            | Self::MixedForwardReverseNovel
            | Self::MixedForwardReverseRadial => {
                Err("unsupported fixed mixed target sequence length")
            }
        }
    }

    /// The mixed teacher depends only on the content. Neither model,
    /// initialization cue, routing direction nor predictions are inputs.
    pub fn targets(self, content: &Content) -> Result<Vec<f32>, &'static str> {
        self.validate(content.len())?;
        match self {
            Self::Primary(teacher) => teacher.targets(content),
            Self::MixedForwardReverse
            | Self::MixedForwardReverseNovel
            | Self::MixedForwardReverseRadial => {
                let n = content.len();
                // Reuse the training-side historical normalized neighbor
                // mode at ±1. The scorer independently constructs the
                // ordered-pair coefficient sum rather than calling this.
                let plus = Teacher {
                    power: [0.0, 1.0, 0.0],
                    lag: 1,
                }
                .components(content)?;
                let minus = Teacher {
                    power: [0.0, 1.0, 0.0],
                    lag: n - 1,
                }
                .components(content)?;
                let rho = -1.0 / (n - 2) as f64;
                let scale = (1.0 - rho * rho).sqrt().recip();
                let [a, b] = self
                    .mixed_coefficients()
                    .ok_or("missing mixed coefficients")?;
                let mut target = Vec::with_capacity(n);
                for (p, m) in plus.into_iter().zip(minus) {
                    let h_plus = p[1];
                    let h_perp = (m[1] - rho * h_plus) * scale;
                    let label = (a * h_plus + b * h_perp) as f32;
                    if !label.is_finite() {
                        return Err("nonfinite mixed target");
                    }
                    target.push(label);
                }
                Ok(target)
            }
        }
    }
}

/// Reject duplicates of full permutation orbits, not just identical sequences.
/// Bounded rejection is explicit; no hidden retry after exhaustion.
#[derive(Clone, Debug)]
pub struct Dataset {
    n: usize,
    partition: Partition,
    stream: Stream,
    seen: BTreeSet<Vec<[u8; 2]>>,
}
impl Dataset {
    pub fn new(n: usize, partition: Partition, seed: u64) -> Result<Self, &'static str> {
        if !(5..=MAX_SEQUENCE).contains(&n) {
            return Err("invalid sequence length");
        }
        let domain = match partition {
            Partition::Train => "train-data",
            Partition::Development => "public-development-data",
            Partition::Verification => "verification-data",
            Partition::Discovery => "protected-discovery-data-v1",
            Partition::SealedVerification => "sealed-verification-data-v1",
        };
        Ok(Self {
            n,
            partition,
            stream: Stream::named(seed, domain),
            seen: BTreeSet::new(),
        })
    }
    pub fn next(&mut self) -> Result<Content, &'static str> {
        for _ in 0..4096 {
            let content = Content::new(
                (0..self.n)
                    .map(|_| {
                        let bits = self.stream.next_u64();
                        [(bits & 15) as u8, ((bits >> 4) & 15) as u8]
                    })
                    .collect(),
            )?;
            if content.belongs_to(self.partition) && self.seen.insert(content.orbit_key()) {
                return Ok(content);
            }
        }
        Err("orbit rejection budget exhausted")
    }
    pub fn count(&self) -> usize {
        self.seen.len()
    }
    pub fn cursor(&self) -> (u64, Vec<Vec<[u8; 2]>>) {
        (self.stream.state(), self.seen.iter().cloned().collect())
    }
    pub fn restore(
        n: usize,
        partition: Partition,
        state: u64,
        keys: Vec<Vec<[u8; 2]>>,
    ) -> Result<Self, &'static str> {
        let mut data = Self::new(n, partition, 0)?;
        data.stream = Stream::from_state(state);
        for key in keys {
            let content = Content::new(key.clone())?;
            if content.len() != n
                || content.orbit_key() != key
                || !content.belongs_to(partition)
                || !data.seen.insert(key)
            {
                return Err("invalid orbit cursor");
            }
        }
        Ok(data)
    }
}
