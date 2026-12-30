//! Explicit paired-view loss and analytical backward pass. The projection
//! is computed over the minibatch, not the held-out panel or learned weights.
use super::{Model, Tape};

pub struct Pair {
    pub input: Vec<f32>,
    pub rotated: Vec<f32>,
    pub target: Vec<f32>,
    pub rotated_target: Vec<f32>,
    pub shift: usize,
}

/// Coordinates must be in the same frame. Δ is first view minus second
/// after pulling the latter back to the original cyclic coordinates.
/// Projection onto a known supervised target direction leaves that
/// direction unpenalized. The zero-direction case projects onto {0}.
fn orthogonal_residual(pred: &[f64], truth: &[f64]) -> (f64, Vec<f64>) {
    let numerator: f64 = pred.iter().zip(truth).map(|(f, y)| f * y).sum();
    let denominator: f64 = truth.iter().map(|y| y * y).sum();
    let alpha = if denominator > 0.0 {
        numerator / denominator
    } else {
        0.0
    };
    (
        alpha,
        pred.iter().zip(truth).map(|(f, y)| f - alpha * y).collect(),
    )
}

impl Model {
    /// Both arms execute two forwards and two backwards per base orbit,
    /// including the projection calculation. Only λ differs. One common α
    /// is fitted within each minibatch. With P the projection onto Δy,
    /// d|| (I-P)Δf ||²/dΔf = 2(I-P)Δf; no stop-gradient approximation.
    pub fn selective_pair_gradient(
        &self,
        pairs: &[Pair],
        lambda: f64,
    ) -> Result<(f64, f64, Vec<f32>), &'static str> {
        let n = self.config.sequence;
        if pairs.is_empty() || pairs.len() > 64 || ![0.0, 0.5].contains(&lambda) {
            return Err("invalid selective pair envelope");
        }
        let mut tapes: Vec<(Tape, Tape)> = Vec::with_capacity(pairs.len());
        let mut delta_f = Vec::with_capacity(pairs.len() * n);
        let mut delta_y = Vec::with_capacity(pairs.len() * n);
        let normalization = (pairs.len() * n) as f64;
        let mut supervised = 0.0;
        for pair in pairs {
            if pair.shift == 0
                || pair.shift >= n
                || pair.target.len() != n
                || pair.rotated_target.len() != n
                || pair
                    .target
                    .iter()
                    .chain(&pair.rotated_target)
                    .any(|x| !x.is_finite())
            {
                return Err("invalid paired target");
            }
            let first = self.forward(&pair.input)?;
            let second = self.forward(&pair.rotated)?;
            for i in 0..n {
                let j = (i + pair.shift) % n;
                let (f, g, y, z) = (
                    first.output[i] as f64,
                    second.output[j] as f64,
                    pair.target[i] as f64,
                    pair.rotated_target[j] as f64,
                );
                supervised += (f - y).powi(2) + (g - z).powi(2);
                delta_f.push(f - g);
                delta_y.push(y - z);
            }
            tapes.push((first, second));
        }
        let (_, residual) = orthogonal_residual(&delta_f, &delta_y);
        let penalty = residual.iter().map(|r| r * r).sum::<f64>() / normalization;
        let mut total_gradient = vec![0.0; self.active_parameters()];
        for (index, (pair, (first, second))) in pairs.iter().zip(&tapes).enumerate() {
            let mut first_gradient = vec![0.0; n];
            let mut second_gradient = vec![0.0; n];
            for i in 0..n {
                let j = (i + pair.shift) % n;
                let selective = 2.0 * lambda * residual[index * n + i];
                first_gradient[i] = ((first.output[i] as f64 - pair.target[i] as f64 + selective)
                    / normalization) as f32;
                second_gradient[j] =
                    ((second.output[j] as f64 - pair.rotated_target[j] as f64 - selective)
                        / normalization) as f32;
            }
            let first_back = self.backward(&pair.input, first, &first_gradient);
            let second_back = self.backward(&pair.rotated, second, &second_gradient);
            for ((g, a), b) in total_gradient.iter_mut().zip(first_back).zip(second_back) {
                *g += a + b;
            }
        }
        if !supervised.is_finite()
            || !penalty.is_finite()
            || total_gradient.iter().any(|g| !g.is_finite())
        {
            return Err("nonfinite paired training state");
        }
        Ok((supervised / (2.0 * normalization), penalty, total_gradient))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        data::{Content, Teacher},
        model::{Config, PositionValues, Relation},
    };
    #[test]
    fn projection_preserves_target_direction_and_handles_zero() {
        let (_, residual) = orthogonal_residual(&[1., 2., 3.], &[2., 4., 6.]);
        assert_eq!(residual, vec![0.; 3]);
        let (_, residual) = orthogonal_residual(&[1., 2., 3.], &[0.; 3]);
        assert_eq!(residual, vec![1., 2., 3.]);
    }
    #[test]
    fn paired_gradient_matches_finite_difference_and_sham() {
        let model = Model::new(
            Config {
                sequence: 5,
                width: 4,
                heads: 2,
                layers: 2,
                inner: 4,
                relation: Relation::Ring,
                position_values: PositionValues::Absolute,
            },
            85,
        )
        .unwrap();
        let teacher = Teacher {
            power: [0., 0.75, 0.25],
            lag: 1,
        };
        let make = |offset: u8, shift: usize| {
            let a = Content::new(
                (0..5)
                    .map(|i| [i as u8 + offset, (2 * i) as u8 + offset])
                    .collect(),
            )
            .unwrap();
            let b = a
                .permute(&(0..5).map(|i| (i + 5 - shift) % 5).collect::<Vec<_>>())
                .unwrap();
            Pair {
                input: a.values(),
                rotated: b.values(),
                target: teacher.targets(&a).unwrap(),
                rotated_target: teacher.targets(&b).unwrap(),
                shift,
            }
        };
        let pairs = [make(1, 1), make(2, 3)];
        let (_, _, sham) = model.selective_pair_gradient(&pairs, 0.).unwrap();
        let mut expected = vec![0.; sham.len()];
        for pair in &pairs {
            for (x, y) in [
                (&pair.input, &pair.target),
                (&pair.rotated, &pair.rotated_target),
            ] {
                let (_, g) = model.loss_gradient(x, y).unwrap();
                for (a, b) in expected.iter_mut().zip(g) {
                    *a += b / 4.;
                }
            }
        }
        assert!(
            sham.iter()
                .zip(expected)
                .all(|(a, b)| (a - b).abs() < 2e-6 * (1. + a.abs())),
            "relative sham gradient mismatch"
        );
        let (s, p, g) = model.selective_pair_gradient(&pairs, 0.5).unwrap();
        assert!(s > 0. && p >= 0.);
        let mut probe = model.clone();
        let original = model.parameters().to_vec();
        for i in (0..g.len()).step_by(13) {
            let mut hi = original.clone();
            let mut lo = original.clone();
            let eps = 0.001f32;
            hi[i] += eps;
            lo[i] -= eps;
            let denom = f64::from(hi[i] - lo[i]);
            probe.replace_parameters(hi).unwrap();
            let (h, q, _) = probe.selective_pair_gradient(&pairs, 0.5).unwrap();
            probe.replace_parameters(lo).unwrap();
            let (l, r, _) = probe.selective_pair_gradient(&pairs, 0.5).unwrap();
            let fd = (h + 0.5 * q - l - 0.5 * r) / denom;
            assert!(
                (fd - g[i] as f64).abs() < 0.004 * (1. + fd.abs()),
                "gradient {i}: {fd} vs {}",
                g[i]
            );
        }
    }
}
