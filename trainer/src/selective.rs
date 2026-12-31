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

/// The exact pair chart separates the mean-view error, target-aligned
/// difference error, and orthogonal pair energy. At population level the
/// latter is 16/7 of full C8 U; finite minibatch coefficients differ.
#[derive(Clone, Copy, Debug)]
pub struct PairAudit {
    pub alpha: f64,
    pub mean_error: f64,
    pub aligned_error: f64,
    pub nuisance: f64,
    pub target_pair_power: f64,
}
#[derive(Clone, Debug)]
pub struct TensorCoupling {
    pub name: String,
    pub elements: usize,
    pub aligned_norm2: f64,
    pub nuisance_norm2: f64,
    pub inner: f64,
}
struct PairChart {
    tapes: Vec<(Tape, Tape)>,
    delta_y: Vec<f64>,
    orthogonal: Vec<f64>,
    audit: PairAudit,
}
impl Model {
    fn pair_chart(&self, pairs: &[Pair]) -> Result<PairChart, &'static str> {
        let n = self.config.sequence;
        if pairs.is_empty() || pairs.len() > 64 {
            return Err("invalid pair audit envelope");
        }
        let mut tapes = Vec::new();
        let mut delta_f = Vec::new();
        let mut delta_y = Vec::new();
        let mut mean_error = 0.;
        for p in pairs {
            if p.shift == 0 || p.shift >= n || p.target.len() != n || p.rotated_target.len() != n {
                return Err("invalid pair audit shape");
            }
            let first = self.forward(&p.input)?;
            let second = self.forward(&p.rotated)?;
            for i in 0..n {
                let j = (i + p.shift) % n;
                let (f, g, y, z) = (
                    first.output[i] as f64,
                    second.output[j] as f64,
                    p.target[i] as f64,
                    p.rotated_target[j] as f64,
                );
                delta_f.push(f - g);
                delta_y.push(y - z);
                mean_error += ((f + g - y - z) * 0.5).powi(2);
            }
            tapes.push((first, second));
        }
        let (alpha, orthogonal) = orthogonal_residual(&delta_f, &delta_y);
        let normalization = (pairs.len() * n) as f64;
        let target_pair_power = delta_y.iter().map(|x| x * x).sum::<f64>() / normalization;
        let audit = PairAudit {
            alpha,
            mean_error: mean_error / normalization,
            aligned_error: 0.25 * target_pair_power * (alpha - 1.).powi(2),
            nuisance: orthogonal.iter().map(|x| x * x).sum::<f64>() / normalization,
            target_pair_power,
        };
        if [
            audit.alpha,
            audit.mean_error,
            audit.aligned_error,
            audit.nuisance,
            audit.target_pair_power,
        ]
        .iter()
        .any(|x| !x.is_finite())
        {
            return Err("nonfinite pair chart");
        }
        Ok(PairChart {
            tapes,
            delta_y,
            orthogonal,
            audit,
        })
    }
    pub fn pair_audit(&self, pairs: &[Pair]) -> Result<PairAudit, &'static str> {
        Ok(self.pair_chart(pairs)?.audit)
    }
    /// Independently differentiate the aligned and orthogonal components.
    /// Their output-space directions are orthogonal; parameter-space dot
    /// products test the shared-Jacobian coupling, not an Adam update.
    pub fn pair_parameter_coupling(
        &self,
        pairs: &[Pair],
    ) -> Result<(PairAudit, Vec<TensorCoupling>), &'static str> {
        let chart = self.pair_chart(pairs)?;
        let n = self.config.sequence;
        let normalization = (pairs.len() * n) as f64;
        let mut aligned = vec![0.0f32; self.active_parameters()];
        let mut nuisance = aligned.clone();
        for (index, (p, (first, second))) in pairs.iter().zip(&chart.tapes).enumerate() {
            for which in 0..2 {
                let mut a = vec![0.; n];
                let mut b = vec![0.; n];
                for i in 0..n {
                    let k = index * n + i;
                    let value = if which == 0 {
                        (chart.audit.alpha - 1.) * chart.delta_y[k] / (2. * normalization)
                    } else {
                        2. * chart.orthogonal[k] / normalization
                    };
                    a[i] = value as f32;
                    b[(i + p.shift) % n] = (-value) as f32;
                }
                let ga = self.backward(&p.input, first, &a);
                let gb = self.backward(&p.rotated, second, &b);
                let dst = if which == 0 {
                    &mut aligned
                } else {
                    &mut nuisance
                };
                for ((d, x), y) in dst.iter_mut().zip(ga).zip(gb) {
                    *d += x + y;
                }
            }
        }
        let mut tensors = Vec::new();
        for t in &self.tensors {
            let mut result = TensorCoupling {
                name: t.name.clone(),
                elements: t.range.len(),
                aligned_norm2: 0.,
                nuisance_norm2: 0.,
                inner: 0.,
            };
            for i in t.range.clone() {
                let a = aligned[i] as f64;
                let b = nuisance[i] as f64;
                result.aligned_norm2 += a * a;
                result.nuisance_norm2 += b * b;
                result.inner += a * b;
            }
            if ![result.aligned_norm2, result.nuisance_norm2, result.inner]
                .iter()
                .all(|x| x.is_finite())
            {
                return Err("nonfinite parameter gradient coupling");
            }
            tensors.push(result);
        }
        Ok((chart.audit, tensors))
    }
    /// Aligned pair outputs and labels, useful for an independent audit of
    /// the actual twin one-step readout on the next training-only minibatch.
    pub fn pair_audit_rows(
        &self,
        pairs: &[Pair],
    ) -> Result<(PairAudit, Vec<[f64; 4]>), &'static str> {
        let chart = self.pair_chart(pairs)?;
        let n = self.config.sequence;
        let mut rows = Vec::with_capacity(n * pairs.len());
        for (p, (first, second)) in pairs.iter().zip(&chart.tapes) {
            for i in 0..n {
                let j = (i + p.shift) % n;
                rows.push([
                    first.output[i] as f64,
                    second.output[j] as f64,
                    p.target[i] as f64,
                    p.rotated_target[j] as f64,
                ]);
            }
        }
        Ok((chart.audit, rows))
    }
}
#[cfg(test)]
mod diagnostic_tests {
    use super::*;
    use crate::{
        data::{Content, Teacher},
        model::{Config, PositionValues, Relation},
    };
    #[test]
    fn paired_chart_is_supervised_loss_and_coupling_finite() {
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
            87,
        )
        .unwrap();
        let target = Teacher {
            power: [0., 0.25, 0.75],
            lag: 1,
        };
        let c = Content::new((0..5).map(|i| [i as u8, (2 * i) as u8 + 1]).collect()).unwrap();
        let d = c.permute(&[3, 4, 0, 1, 2]).unwrap();
        let p = Pair {
            input: c.values(),
            rotated: d.values(),
            target: target.targets(&c).unwrap(),
            rotated_target: target.targets(&d).unwrap(),
            shift: 2,
        };
        let pairs = [p];
        let (sup, pen, _) = model.selective_pair_gradient(&pairs, 0.5).unwrap();
        let (a, groups) = model.pair_parameter_coupling(&pairs).unwrap();
        assert!((sup - (a.mean_error + a.aligned_error + 0.25 * a.nuisance)).abs() < 1e-10);
        assert!((pen - a.nuisance).abs() < 1e-10);
        assert_eq!(
            groups.iter().map(|x| x.elements).sum::<usize>(),
            model.active_parameters()
        );
        for g in groups {
            assert!(
                g.inner * g.inner
                    <= g.aligned_norm2 * g.nuisance_norm2
                        + 1e-8 * (1. + g.aligned_norm2 * g.nuisance_norm2)
            );
        }
    }
}

/// The exact native sham and selective gradients plus the aligned-error
/// gradient, sharing the same two forward tapes. The two native candidate
/// vectors are bit-for-bit equal to computing the previously admitted
/// lambda=0 / lambda=.5 functions independently; no new approximation.
pub struct PolicyGradients {
    pub sham: Vec<f32>,
    pub selective: Vec<f32>,
    pub aligned: Vec<f32>,
    pub supervised: f64,
    pub nuisance: f64,
}
impl Model {
    pub fn symmetry_policy_gradients(
        &self,
        pairs: &[Pair],
    ) -> Result<PolicyGradients, &'static str> {
        let chart = self.pair_chart(pairs)?;
        let n = self.config.sequence;
        let normal = (pairs.len() * n) as f64;
        let mut result = PolicyGradients {
            sham: vec![0.; self.active_parameters()],
            selective: vec![0.; self.active_parameters()],
            aligned: vec![0.; self.active_parameters()],
            supervised: 0.,
            nuisance: chart.audit.nuisance,
        };
        let mut mse = 0.;
        for (index, (p, (first, second))) in pairs.iter().zip(&chart.tapes).enumerate() {
            for i in 0..n {
                let j = (i + p.shift) % n;
                let f = first.output[i] as f64;
                let g = second.output[j] as f64;
                let y = p.target[i] as f64;
                let z = p.rotated_target[j] as f64;
                mse += (f - y).powi(2) + (g - z).powi(2);
            }
            for mode in 0..3 {
                let mut ga = vec![0.; n];
                let mut gb = vec![0.; n];
                for i in 0..n {
                    let j = (i + p.shift) % n;
                    let k = index * n + i;
                    let f = first.output[i] as f64;
                    let g = second.output[j] as f64;
                    let y = p.target[i] as f64;
                    let z = p.rotated_target[j] as f64;
                    if mode == 2 {
                        let a = (chart.audit.alpha - 1.) * chart.delta_y[k] / (2. * normal);
                        ga[i] = a as f32;
                        gb[j] = (-a) as f32;
                    } else {
                        let lambda = if mode == 0 { 0. } else { 0.5 };
                        let select = 2. * lambda * chart.orthogonal[k];
                        ga[i] = ((f - y + select) / normal) as f32;
                        gb[j] = ((g - z - select) / normal) as f32;
                    }
                }
                let a = self.backward(&p.input, first, &ga);
                let b = self.backward(&p.rotated, second, &gb);
                let dst = match mode {
                    0 => &mut result.sham,
                    1 => &mut result.selective,
                    _ => &mut result.aligned,
                };
                for ((d, x), y) in dst.iter_mut().zip(a).zip(b) {
                    *d += x + y;
                }
            }
        }
        result.supervised = mse / (2. * normal);
        if !result.supervised.is_finite()
            || result
                .sham
                .iter()
                .chain(&result.selective)
                .chain(&result.aligned)
                .any(|x| !x.is_finite())
        {
            return Err("nonfinite policy gradient bundle");
        }
        Ok(result)
    }
}
#[cfg(test)]
mod policy_bundle_tests {
    use super::*;
    use crate::{
        data::{Content, Teacher},
        model::{Config, PositionValues, Relation},
    };
    #[test]
    fn gradient_bundle_preserves_native_candidates() {
        let m = Model::new(
            Config {
                sequence: 5,
                width: 4,
                heads: 2,
                layers: 2,
                inner: 4,
                relation: Relation::Ring,
                position_values: PositionValues::Absolute,
            },
            99,
        )
        .unwrap();
        let target = Teacher {
            power: [0., 0.25, 0.75],
            lag: 1,
        };
        let c = Content::new((0..5).map(|i| [i as u8, (2 * i) as u8 + 1]).collect()).unwrap();
        let d = c.permute(&[3, 4, 0, 1, 2]).unwrap();
        let p = Pair {
            input: c.values(),
            rotated: d.values(),
            target: target.targets(&c).unwrap(),
            rotated_target: target.targets(&d).unwrap(),
            shift: 2,
        };
        let pairs = [p];
        let bundle = m.symmetry_policy_gradients(&pairs).unwrap();
        let (s0, u0, g0) = m.selective_pair_gradient(&pairs, 0.).unwrap();
        let (s1, u1, g1) = m.selective_pair_gradient(&pairs, 0.5).unwrap();
        assert_eq!(
            bundle.sham.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            g0.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );
        assert_eq!(
            bundle
                .selective
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>(),
            g1.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );
        assert_eq!(s0.to_bits(), bundle.supervised.to_bits());
        assert_eq!(s1.to_bits(), bundle.supervised.to_bits());
        assert_eq!(u0.to_bits(), bundle.nuisance.to_bits());
        assert_eq!(u1.to_bits(), bundle.nuisance.to_bits());
        let mut probe = m.clone();
        let orig = m.parameters().to_vec();
        for i in (0..orig.len()).step_by(13) {
            let mut hi = orig.clone();
            let mut lo = orig.clone();
            hi[i] += 0.001;
            lo[i] -= 0.001;
            let denom = f64::from(hi[i] - lo[i]);
            probe.replace_parameters(hi).unwrap();
            let a = probe.pair_audit(&pairs).unwrap().aligned_error;
            probe.replace_parameters(lo).unwrap();
            let b = probe.pair_audit(&pairs).unwrap().aligned_error;
            let fd = (a - b) / denom;
            assert!(
                (fd - bundle.aligned[i] as f64).abs() < 0.004 * (1. + fd.abs()),
                "aligned gradient {i}: {fd} vs {}",
                bundle.aligned[i]
            );
        }
    }
}
