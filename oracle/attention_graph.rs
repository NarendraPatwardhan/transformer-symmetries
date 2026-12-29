//! Model6 independent fixed eight-site ring geometry. This is a structural
//! and population reference, not a simulator of learned attention.
//! Receiver index is the row, source index the column. Layer order follows
//! execution (first layer then second layer), while matrix multiplication
//! is right-to-left. Residual identity wires are counted separately from
//! attention self-edges only in the explicitly colored path statistic.

use crate::{MixedTargetProfile, OracleError};

pub const N: usize = 8;
pub type Mask = [[bool; N]; N];
pub type Counts = [[u64; N]; N];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LayerSupport {
    Global,
    Local,
    LocalRadiusTwo,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Schedule {
    GG,
    GL,
    LG,
    LL,
    LLRadiusTwo,
}
impl Schedule {
    pub fn layers(self) -> [LayerSupport; 2] {
        use LayerSupport::{Global as G, Local as L};
        match self {
            Self::GG => [G, G],
            Self::GL => [G, L],
            Self::LG => [L, G],
            Self::LL => [L, L],
            Self::LLRadiusTwo => [LayerSupport::LocalRadiusTwo; 2],
        }
    }
}

/// Circular radius-one local support includes self and both adjacent sites.
pub fn mask(support: LayerSupport) -> Mask {
    std::array::from_fn(|receiver| {
        std::array::from_fn(|source| {
            let lag = (source + N - receiver) % N;
            match support {
                LayerSupport::Global => true,
                LayerSupport::Local => matches!(lag, 0 | 1 | 7),
                LayerSupport::LocalRadiusTwo => matches!(lag, 0 | 1 | 2 | 6 | 7),
            }
        })
    })
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ScheduleReport {
    pub allowed_pairs_per_head: usize,
    /// Boolean reach including the residual wires (which add no new
    /// adjacency here since every attention layer already admits self).
    pub reach: Mask,
    /// One attention edge per admitted pair, one head, no residual colors.
    pub attention_paths: Counts,
    /// One attention edge per admitted pair and a separate residual edge
    /// at self. This is not a FLOP count, nor a learned message count.
    pub residual_colored_paths: Counts,
    /// Earliest layer at which a structural path can arrive; 0 for self.
    /// No path means None, not zero influence in a measured experiment.
    pub first_arrival: [[Option<usize>; N]; N],
}
fn integer_product(left: Counts, right: Counts) -> Counts {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..N).map(|k| left[i][k] * right[k][j]).sum()))
}

pub fn schedule_report(schedule: Schedule) -> ScheduleReport {
    let [first, second] = schedule.layers().map(mask);
    let allowed_pairs_per_head = first
        .iter()
        .flatten()
        .chain(second.iter().flatten())
        .filter(|&&included| included)
        .count();
    let counted = |m: Mask, residual: bool| {
        std::array::from_fn(|i| {
            std::array::from_fn(|j| u64::from(m[i][j]) + u64::from(residual && i == j))
        })
    };
    let attention_paths = integer_product(counted(second, false), counted(first, false));
    let residual_colored_paths = integer_product(counted(second, true), counted(first, true));
    let reach = residual_colored_paths.map(|row| row.map(|n| n != 0));
    let first_arrival = std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            if i == j {
                Some(0)
            } else if first[i][j] {
                Some(1)
            } else if reach[i][j] {
                Some(2)
            } else {
                None
            }
        })
    });
    ScheduleReport {
        allowed_pairs_per_head,
        reach,
        attention_paths,
        residual_colored_paths,
        first_arrival,
    }
}

/// Independent canonical Boolean predicate bytes for the trainer mask
/// digest: u64 little endian n, layer count, head count, then one byte per
/// layer/query/key. No cryptographic library dependency here.
pub fn mask_commitment_bytes(schedule: Schedule, heads: usize) -> Vec<u8> {
    let mut bytes = Vec::new();
    for x in [N, 2, heads] {
        bytes.extend_from_slice(&(x as u64).to_le_bytes());
    }
    for support in schedule.layers() {
        for row in mask(support) {
            bytes.extend(row.map(u8::from));
        }
    }
    bytes
}

/// One-layer population missing power, before the second hop.
pub fn one_hop_information_floor(support: LayerSupport, profile: MixedTargetProfile) -> f64 {
    let allowed = mask(support)[0];
    mixed_lag_coefficients(profile)
        .into_iter()
        .zip(allowed)
        .filter(|(_, ok)| !*ok)
        .map(|(x, _)| x * x)
        .sum()
}

/// Coefficients in y_i = u_i sum_s k_s v_(i+s), k_0 = 0.
/// Derived from the directed neighbor-minus-other-nonself-average mode,
/// NOT from assumed locality. Both orthonormal chart points have power 1.
pub fn mixed_lag_coefficients(profile: MixedTargetProfile) -> [f64; N] {
    let [a, b] = profile.coefficients();
    let rho = -1.0 / 6.0;
    let q = (6.0_f64 / 7.0).sqrt();
    let reverse = b / (1.0_f64 - rho * rho).sqrt();
    let forward = a - rho * reverse;
    std::array::from_fn(|lag| {
        if lag == 0 {
            0.0
        } else {
            ((if lag == 1 { forward } else { 0.0 }) + (if lag == N - 1 { reverse } else { 0.0 })
                - (forward + reverse) / 7.0)
                / q
        }
    })
}

/// Population squared-error conditional variance under the explicitly
/// independent centered unit-variance two-channel law. This lower bound
/// does not assert attainability by a finite network. It is not a theorem
/// about empirical panel MSE or correlated/unobserved input laws.
pub fn information_floor(schedule: Schedule, profile: MixedTargetProfile) -> f64 {
    let reach = schedule_report(schedule).reach;
    let coefficients = mixed_lag_coefficients(profile);
    (0..N)
        .map(|i| {
            (0..N)
                .filter(|&j| !reach[i][j])
                .map(|j| coefficients[(j + N - i) % N].powi(2))
                .sum::<f64>()
        })
        .sum::<f64>()
        / N as f64
}

/// Conditional expectation of the exact mixed target given all visible
/// input rows. The permitted local observations include the receiver u_i.
/// Fixed absolute position parameters are not additional sample content.
pub fn conditional_target(
    tokens: &[[f64; 2]; N],
    schedule: Schedule,
    profile: MixedTargetProfile,
) -> [f64; N] {
    let reach = schedule_report(schedule).reach;
    let coefficients = mixed_lag_coefficients(profile);
    std::array::from_fn(|i| {
        tokens[i][0]
            * (0..N)
                .filter(|&j| reach[i][j])
                .map(|j| coefficients[(j + N - i) % N] * tokens[j][1])
                .sum::<f64>()
    })
}

/// Raw single-lag teacher y_i=u_i v_(i+d) has a genuinely local footprint,
/// unlike the centered mixed teacher. Under the same independent law its
/// missing-information floor is the fraction of receiver rows that cannot
/// see the source. Lag 0 is deliberately invalid for this registered
/// cross-site probe.
pub fn raw_lag_floor(schedule: Schedule, lag: usize) -> Result<f64, OracleError> {
    if !(1..N).contains(&lag) {
        return Err(OracleError::InvalidPermutation);
    }
    let reach = schedule_report(schedule).reach;
    Ok((0..N).filter(|&i| !reach[i][(i + lag) % N]).count() as f64 / N as f64)
}

/// Independent stable row softmax over admitted sites. Masked sites
/// contribute exactly +0.0 (even if their stored logits are enormous).
/// Nonfinite admitted logits and empty support are errors.
pub fn masked_softmax(logits: [f64; N], allowed: [bool; N]) -> Result<[f64; N], OracleError> {
    let max = logits
        .iter()
        .zip(allowed)
        .filter(|(_, ok)| *ok)
        .map(|(&x, _)| x)
        .fold(f64::NEG_INFINITY, f64::max);
    if !max.is_finite()
        || logits
            .iter()
            .zip(allowed)
            .any(|(&x, ok)| ok && !x.is_finite())
    {
        return Err(OracleError::NonFiniteInput);
    }
    let mut probabilities = std::array::from_fn(|j| {
        if allowed[j] {
            (logits[j] - max).exp()
        } else {
            0.0
        }
    });
    let total = probabilities.iter().sum::<f64>();
    if !total.is_finite() || total <= 0. {
        return Err(OracleError::NonFiniteMetric);
    }
    for p in &mut probabilities {
        *p /= total;
    }
    Ok(probabilities)
}

/// Flat content-score cue mass for +1. Actual initialized content Q/K
/// logits need not be flat. This is an analytical bias-only reference.
pub fn flat_cue_mass(support: LayerSupport, beta: f64) -> Result<f64, OracleError> {
    let logits = std::array::from_fn(|j| if j == 1 { beta } else { 0.0 });
    Ok(masked_softmax(logits, mask(support)[0])?[1])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reference_mixed_target_for;

    fn close(a: f64, b: f64) {
        assert!((a - b).abs() < 2e-12, "{a} != {b}");
    }

    #[test]
    fn model6_structure_counts_and_first_arrival() {
        let gg = schedule_report(Schedule::GG);
        let gl = schedule_report(Schedule::GL);
        let lg = schedule_report(Schedule::LG);
        let ll = schedule_report(Schedule::LL);
        assert_eq!(
            [
                gg.allowed_pairs_per_head,
                gl.allowed_pairs_per_head,
                lg.allowed_pairs_per_head,
                ll.allowed_pairs_per_head
            ],
            [128, 88, 88, 48]
        );
        assert_eq!(gl.reach, [[true; N]; N]);
        assert_eq!(gl.reach, lg.reach);
        assert_eq!(gl.attention_paths, [[3; N]; N]);
        assert_eq!(gl.attention_paths, lg.attention_paths);
        assert_eq!(gl.residual_colored_paths, lg.residual_colored_paths);
        let w = mask(LayerSupport::Local);
        for i in 0..N {
            for j in 0..N {
                assert_eq!(
                    gl.residual_colored_paths[i][j],
                    4 + u64::from(w[i][j]) + u64::from(i == j)
                );
                let lag = (j + N - i) % N;
                assert_eq!(ll.reach[i][j], matches!(lag, 0 | 1 | 2 | 6 | 7));
                assert_eq!(
                    gl.first_arrival[i][j],
                    if i == j { Some(0) } else { Some(1) }
                );
                assert_eq!(
                    lg.first_arrival[i][j],
                    if i == j {
                        Some(0)
                    } else if w[i][j] {
                        Some(1)
                    } else {
                        Some(2)
                    }
                );
                assert_eq!(
                    ll.first_arrival[i][j],
                    match lag {
                        0 => Some(0),
                        1 | 7 => Some(1),
                        2 | 6 => Some(2),
                        _ => None,
                    }
                );
            }
        }
        assert_eq!(raw_lag_floor(Schedule::LL, 1).unwrap(), 0.);
        assert_eq!(raw_lag_floor(Schedule::LL, 2).unwrap(), 0.);
        assert_eq!(raw_lag_floor(Schedule::LL, 3).unwrap(), 1.);
        assert_eq!(raw_lag_floor(Schedule::LG, 3).unwrap(), 0.);
    }

    #[test]
    fn model6_teacher_coefficients_and_information_floor_by_conditional_resampling() {
        for (profile, expected_floor) in [
            (MixedTargetProfile::Original, 0.170849),
            (MixedTargetProfile::Novel, 0.131980),
        ] {
            let coefficient = mixed_lag_coefficients(profile);
            close(coefficient.iter().map(|k| k * k).sum(), 1.);
            assert_eq!(coefficient[0], 0.);
            // Each of the five other nonself sites has the same nonzero
            // coefficient. This is not a purely local neighbor teacher.
            assert!(coefficient[3] < 0.);
            for lag in 2..=6 {
                close(coefficient[lag], coefficient[3]);
            }
            assert!((information_floor(Schedule::LL, profile) - expected_floor).abs() < 1e-6);
            for schedule in [Schedule::GG, Schedule::GL, Schedule::LG] {
                assert_eq!(information_floor(schedule, profile), 0.);
            }
            // Independent direct oracle basis probes.
            for j in 0..N {
                let x = std::array::from_fn::<_, N, _>(|k| [1., f64::from(u8::from(k == j))]);
                let y = reference_mixed_target_for(&x, profile).unwrap();
                for i in 0..N {
                    close(y[i], coefficient[(j + N - i) % N]);
                }
            }
            // Fix a visible assignment and independently resample the
            // three inaccessible v coordinates, uniformly over all signs.
            // Their u values can also change without influencing this
            // receiver. This is exact conditional expectation on the
            // chosen finite product law, not a training/evaluation run.
            for i in 0..N {
                let x = std::array::from_fn(|j| {
                    [
                        if j % 2 == 0 { 1. } else { -1. },
                        if j % 3 == 0 { -1. } else { 1. },
                    ]
                });
                let expected = conditional_target(&x, Schedule::LL, profile)[i];
                let mut sum = 0.;
                let mut error = 0.;
                let unreachable = [(i + 3) % N, (i + 4) % N, (i + 5) % N];
                for bits in 0..8 {
                    let mut draw = x;
                    for (k, &j) in unreachable.iter().enumerate() {
                        draw[j] = [-x[j][0], if bits & (1 << k) == 0 { -1. } else { 1. }];
                    }
                    close(
                        conditional_target(&draw, Schedule::LL, profile)[i],
                        expected,
                    );
                    let actual = reference_mixed_target_for(&draw, profile).unwrap()[i];
                    sum += actual / 8.;
                    error += (actual - expected).powi(2) / 8.;
                }
                close(sum, expected);
                close(error, information_floor(Schedule::LL, profile));
                close(
                    information_floor(Schedule::LL, profile),
                    coefficient[3].powi(2) + coefficient[4].powi(2) + coefficient[5].powi(2),
                );
            }
        }
    }

    #[test]
    fn model6_masked_cue_mass_and_shift_invariance() {
        let beta = 1.5_f64;
        let global = flat_cue_mass(LayerSupport::Global, beta).unwrap();
        let local = flat_cue_mass(LayerSupport::Local, beta).unwrap();
        close(global, beta.exp() / (beta.exp() + 7.));
        close(local, beta.exp() / (beta.exp() + 2.));
        close(local / global, (beta.exp() + 7.) / (beta.exp() + 2.));
        close((local / (1. - local)) / (global / (1. - global)), 7. / 2.);
        let allowed = mask(LayerSupport::Local)[0];
        let logits = [0., beta, 999., f64::INFINITY, 1e200, f64::NAN, -1e200, 0.];
        let p = masked_softmax(logits, allowed).unwrap();
        let shifted = masked_softmax(logits.map(|x| x + 100.), allowed).unwrap();
        close(p.iter().sum(), 1.);
        for j in 0..N {
            close(p[j], shifted[j]);
            if !allowed[j] {
                assert_eq!(p[j].to_bits(), 0_f64.to_bits());
            }
        }
        assert!(masked_softmax([0.; N], [false; N]).is_err());
        assert!(masked_softmax([f64::NAN; N], [true; N]).is_err());
        // Equal flat-score cue mass would require a *new* bias
        // intervention; the present fixed-beta schedule does not do this.
        let equalizing_global_beta = beta + (7_f64 / 2.).ln();
        close(
            flat_cue_mass(LayerSupport::Global, equalizing_global_beta).unwrap(),
            local,
        );
    }

    #[test]
    fn model6_circular_translation_requires_compatible_position_input() {
        let x = std::array::from_fn::<_, N, _>(|i| [i as f64 - 3., (i * i % 7) as f64 - 2.]);
        let rotation = 3;
        let rotated = std::array::from_fn::<_, N, _>(|i| x[(i + N - rotation) % N]);
        for support in [LayerSupport::Global, LayerSupport::Local] {
            let m = mask(support);
            for i in 0..N {
                for j in 0..N {
                    assert_eq!(m[i][j], m[(i + rotation) % N][(j + rotation) % N]);
                }
            }
        }
        for profile in [MixedTargetProfile::Original, MixedTargetProfile::Novel] {
            let a = reference_mixed_target_for(&x, profile).unwrap();
            let b = reference_mixed_target_for(&rotated, profile).unwrap();
            for i in 0..N {
                close(b[i], a[(i + N - rotation) % N]);
            }
        }
        // A nonconstant fixed absolute position input breaks this
        // equivariance already at the pointwise embedding; no mask can
        // make the architectural family forced-equivariant.
        let position = std::array::from_fn::<_, N, _>(|i| i as f64);
        let features = std::array::from_fn::<_, N, _>(|i| x[i][0] + position[i]);
        let fixed_pos_rotated = std::array::from_fn::<_, N, _>(|i| rotated[i][0] + position[i]);
        let conjugated_pos_rotated =
            std::array::from_fn::<_, N, _>(|i| rotated[i][0] + position[(i + N - rotation) % N]);
        assert_ne!(fixed_pos_rotated, conjugated_pos_rotated);
        for i in 0..N {
            close(conjugated_pos_rotated[i], features[(i + N - rotation) % N]);
        }
    }
}

#[cfg(test)]
mod revision008_tests {
    use super::*;
    #[test]
    fn revision008_radius_two_paths_and_floors_are_distinct_from_dense() {
        let local = schedule_report(Schedule::LLRadiusTwo);
        let dense = schedule_report(Schedule::GG);
        assert_eq!(local.allowed_pairs_per_head, 80);
        assert_eq!(dense.allowed_pairs_per_head, 128);
        assert_eq!(local.reach, [[true; N]; N]);
        assert_eq!(local.reach, dense.reach);
        let path_counts = [5, 4, 3, 2, 2, 2, 3, 4];
        let colored = [8, 6, 5, 2, 2, 2, 5, 6];
        for i in 0..N {
            for j in 0..N {
                let lag = (j + N - i) % N;
                assert_eq!(local.attention_paths[i][j], path_counts[lag]);
                assert_eq!(local.residual_colored_paths[i][j], colored[lag]);
                assert_eq!(dense.attention_paths[i][j], 8);
                assert_eq!(
                    local.first_arrival[i][j],
                    match lag {
                        0 => Some(0),
                        1 | 2 | 6 | 7 => Some(1),
                        _ => Some(2),
                    }
                );
            }
        }
        for (profile, expected) in [
            (MixedTargetProfile::Original, 0.170849094),
            (MixedTargetProfile::Novel, 0.131980290),
        ] {
            assert_eq!(information_floor(Schedule::LLRadiusTwo, profile), 0.);
            assert_eq!(information_floor(Schedule::GG, profile), 0.);
            assert!(
                (one_hop_information_floor(LayerSupport::LocalRadiusTwo, profile) - expected).abs()
                    < 1e-9
            );
            assert_eq!(one_hop_information_floor(LayerSupport::Global, profile), 0.);
        }
        let beta = 1.5_f64;
        let local_mass = flat_cue_mass(LayerSupport::LocalRadiusTwo, beta).unwrap();
        let dense_mass = flat_cue_mass(LayerSupport::Global, beta).unwrap();
        assert!((local_mass - beta.exp() / (beta.exp() + 4.)).abs() < 1e-12);
        assert!((dense_mass - beta.exp() / (beta.exp() + 7.)).abs() < 1e-12);
        assert!(local_mass > dense_mass);
        assert_eq!(
            mask_commitment_bytes(Schedule::LLRadiusTwo, 4).len(),
            24 + 128
        );
        assert_ne!(
            mask_commitment_bytes(Schedule::LLRadiusTwo, 4),
            mask_commitment_bytes(Schedule::GG, 4)
        );
    }
}

#[cfg(test)]
mod frozen_support_gauge_tests {
    use super::*;
    #[test]
    fn admitted_logit_gauge_is_invariant_only_while_dormant_edges_remain_closed() {
        // Independent scalar f64 witness; not a proposed completion or a
        // claim about fitted weights. Constant addition to every admitted
        // score cancels in restricted softmax, but changes the mass when
        // dormant scores are opened without moving their stored values.
        let local = mask(LayerSupport::LocalRadiusTwo)[0];
        let global = [true; N];
        let logits = [0.1, 1.3, -0.2, 0.3, -0.4, 0.7, 0.2, -0.5];
        let shift = 0.75;
        let shifted = std::array::from_fn(|j| logits[j] + if local[j] { shift } else { 0.0 });
        let old_ll = masked_softmax(logits, local).unwrap();
        let new_ll = masked_softmax(shifted, local).unwrap();
        for j in 0..N {
            assert!((old_ll[j] - new_ll[j]).abs() < 1e-14);
        }
        let old_gg = masked_softmax(logits, global).unwrap();
        let new_gg = masked_softmax(shifted, global).unwrap();
        let admitted_mass = |p: [f64; N]| (0..N).filter(|&j| local[j]).map(|j| p[j]).sum::<f64>();
        let m = admitted_mass(old_gg);
        let expected = (shift.exp() * m) / (shift.exp() * m + 1.0 - m);
        assert!(expected > m);
        assert!((admitted_mass(new_gg) - expected).abs() < 1e-14);
        assert_ne!(old_gg, new_gg);
    }
}
