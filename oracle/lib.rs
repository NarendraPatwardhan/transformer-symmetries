#![forbid(unsafe_code)]

//! Independent numerical references for the mathematical teacher in INQUIRY.md §3.
//! This crate has no dependency on the training implementation. The exact finite
//! coefficient oracle is in `exact.rs`; the public f64 evaluator deliberately
//! implements the charter's formula directly, not the trainer's generation path.

use std::{collections::BTreeMap, fmt};
pub mod address;
pub mod attention_graph;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DataSplit {
    Train,
    Validation,
    Test,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OracleError {
    SequenceTooShort,
    MixedSequenceLengths,
    UnsupportedMixedTargetSequence,
    UnsupportedAddressSequence,
    InvalidAddressSign,
    InvalidPowerSimplex,
    EmptyPanel,
    PredictionShape,
    NonFiniteInput,
    NonFinitePrediction,
    NonFiniteMetric,
    InvalidPermutation,
    NegativeMetric,
    OrbitOverlap {
        previous: DataSplit,
        next: DataSplit,
    },
}

impl fmt::Display for OracleError {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(out, "{self:?}")
    }
}

impl std::error::Error for OracleError {}

fn check_sequence_len(n: usize) -> Result<(), OracleError> {
    if n < 5 {
        return Err(OracleError::SequenceTooShort);
    }
    Ok(())
}

fn mixture_amplitudes(powers: [f64; 3]) -> Result<[f64; 3], OracleError> {
    if powers.iter().any(|a| !a.is_finite() || *a < 0.0)
        || (powers.iter().sum::<f64>() - 1.0).abs() > 1e-12
    {
        return Err(OracleError::InvalidPowerSimplex);
    }
    Ok(powers.map(f64::sqrt))
}

/// Primary teacher modes [h_S, h_C, h_A], **not** the diagnostic dihedral
/// increments and **not** the raw single-anchor residual.
///
/// h_S(i) = u_i Σ_{j≠i} v_j / sqrt(n-1).
/// h_C(i) = u_i sqrt((n-1)/(n-2)) (v_{i+1} - Σ_{j≠i} v_j/(n-1)).
/// h_A(i) = sqrt(12/(n²-1)) (i-(n-1)/2) u_i v_{i+1}.
pub fn reference_modes(tokens: &[[f64; 2]]) -> Result<Vec<[f64; 3]>, OracleError> {
    let n = tokens.len();
    check_sequence_len(n)?;
    if tokens.iter().flatten().any(|x| !x.is_finite()) {
        return Err(OracleError::NonFiniteInput);
    }

    let n_f = n as f64;
    let symmetric_scale = (n_f - 1.0).sqrt().recip();
    let cyclic_scale = ((n_f - 1.0) / (n_f - 2.0)).sqrt();
    let absolute_scale = (12.0 / (n_f * n_f - 1.0)).sqrt();
    let mut modes = Vec::with_capacity(n);
    for (i, &[u_i, _]) in tokens.iter().enumerate() {
        // Sum the actual complement directly, avoiding a shared trainer
        // optimization through a full sum and subtraction.
        let complement = tokens
            .iter()
            .enumerate()
            .filter(|(j, _)| *j != i)
            .map(|(_, row)| row[1])
            .sum::<f64>();
        let next = tokens[(i + 1) % n][1];
        let mode = [
            u_i * complement * symmetric_scale,
            u_i * (next - complement / (n_f - 1.0)) * cyclic_scale,
            u_i * next * (i as f64 - (n_f - 1.0) / 2.0) * absolute_scale,
        ];
        if mode.iter().any(|value| !value.is_finite()) {
            return Err(OracleError::NonFiniteMetric);
        }
        modes.push(mode);
    }
    Ok(modes)
}

fn mix(mode: [f64; 3], amplitudes: [f64; 3]) -> Result<f64, OracleError> {
    let target: f64 = mode
        .into_iter()
        .zip(amplitudes)
        .map(|(h, coefficient)| h * coefficient)
        .sum();
    if !target.is_finite() {
        return Err(OracleError::NonFiniteMetric);
    }
    Ok(target)
}

/// Powers are checked, not silently normalized. A tolerance of 1e-12 admits
/// ordinary f64 representations of an exact simplex without changing the label.
pub fn reference_target(tokens: &[[f64; 2]], powers: [f64; 3]) -> Result<Vec<f64>, OracleError> {
    let amplitudes = mixture_amplitudes(powers)?;
    reference_modes(tokens)?
        .into_iter()
        .map(|mode| mix(mode, amplitudes))
        .collect()
}

/// Exact full S_n orbit identity over raw paired integer codes. Sorting each
/// channel separately would conflate distinct multisets of token pairs.
pub fn canonical_orbit_key(rows: &[[i16; 2]]) -> Vec<[i16; 2]> {
    let mut key = rows.to_vec();
    key.sort_unstable();
    key
}

/// An independent content audit for already assigned panels, not a split/hash
/// sampler. Repeated views within a split are allowed; overlap across splits
/// is rejected before any score is used. It does not assert provenance or
/// process isolation, which are separate workload obligations.
pub fn verify_disjoint_orbits(
    train: &[Vec<[i16; 2]>],
    validation: &[Vec<[i16; 2]>],
    test: &[Vec<[i16; 2]>],
) -> Result<(), OracleError> {
    let mut seen: BTreeMap<Vec<[i16; 2]>, DataSplit> = BTreeMap::new();
    let mut sequence_length = None;
    for (split, rows) in [
        (DataSplit::Train, train),
        (DataSplit::Validation, validation),
        (DataSplit::Test, test),
    ] {
        for sequence in rows {
            check_sequence_len(sequence.len())?;
            if sequence_length.is_some_and(|n| n != sequence.len()) {
                return Err(OracleError::MixedSequenceLengths);
            }
            sequence_length = Some(sequence.len());
            let key = canonical_orbit_key(sequence);
            if let Some(previous) = seen.get(&key) {
                if *previous != split {
                    return Err(OracleError::OrbitOverlap {
                        previous: *previous,
                        next: split,
                    });
                }
            } else {
                seen.insert(key, split);
            }
        }
    }
    Ok(())
}

/// One captured prediction vector, in token-site order, for one independent
/// evaluation input. Labels are intentionally absent from this interface.
#[derive(Clone, Copy, Debug)]
pub struct PanelExample<'a> {
    pub tokens: &'a [[f64; 2]],
    pub predictions: &'a [f64],
}

#[derive(Clone, Debug)]
pub struct PanelMetrics {
    pub examples: usize,
    pub token_count: usize,
    pub mse: f64,
    pub prediction_mean: f64,
    pub prediction_power: f64,
    pub prediction_variance: f64,
    pub target_mean: f64,
    pub target_power: f64,
    pub target_variance: f64,
    /// Empirical inner products b_j=<f,h_j>, not coefficients obtained by
    /// inverting a finite-panel Gram matrix.
    pub mode_inner_products: [f64; 3],
    pub gram: [[f64; 3]; 3],
    /// Direct empirical squared distances (b_j - sqrt(a_j))², useful
    /// template diagnostics. Their sum need not equal finite-panel MSE.
    pub mode_errors: [f64; 3],
    /// Direct empirical mean squared residual f - Σ_j b_j h_j. It is an
    /// orthogonal residual only under the population reference Gram=I.
    pub template_residual: f64,
}

fn require_finite(values: impl IntoIterator<Item = f64>) -> Result<(), OracleError> {
    if values.into_iter().any(|value| !value.is_finite()) {
        return Err(OracleError::NonFiniteMetric);
    }
    Ok(())
}

/// Independent finite-panel loss, target power, variance, Gram and readouts.
/// Every example must have the same n so token averaging equals average
/// sequence-site risk. Missing/invalid outputs fail the panel rather than
/// being silently dropped. A finite zero prediction is valid, not missing.
pub fn score_panel(
    panel: &[PanelExample<'_>],
    powers: [f64; 3],
) -> Result<PanelMetrics, OracleError> {
    let amplitudes = mixture_amplitudes(powers)?;
    let n = panel.first().ok_or(OracleError::EmptyPanel)?.tokens.len();
    check_sequence_len(n)?;
    let token_count = panel
        .len()
        .checked_mul(n)
        .ok_or(OracleError::NonFiniteMetric)?;
    let mut all_rows = Vec::with_capacity(token_count);
    let mut prediction_sum = 0.0;
    let mut target_sum = 0.0;
    let mut prediction_power = 0.0;
    let mut target_power = 0.0;
    let mut mse = 0.0;
    let mut inner_products = [0.0; 3];
    let mut gram = [[0.0; 3]; 3];

    for example in panel {
        if example.tokens.len() != n {
            return Err(OracleError::MixedSequenceLengths);
        }
        if example.predictions.len() != n {
            return Err(OracleError::PredictionShape);
        }
        if example.predictions.iter().any(|value| !value.is_finite()) {
            return Err(OracleError::NonFinitePrediction);
        }
        for (&prediction, mode) in example
            .predictions
            .iter()
            .zip(reference_modes(example.tokens)?)
        {
            let target = mix(mode, amplitudes)?;
            prediction_sum += prediction;
            target_sum += target;
            prediction_power += prediction * prediction;
            target_power += target * target;
            mse += (prediction - target).powi(2);
            for j in 0..3 {
                inner_products[j] += prediction * mode[j];
                for k in 0..3 {
                    gram[j][k] += mode[j] * mode[k];
                }
            }
            all_rows.push((prediction, target, mode));
        }
    }

    let inverse_count = (token_count as f64).recip();
    let prediction_mean = prediction_sum * inverse_count;
    let target_mean = target_sum * inverse_count;
    let mode_inner_products = inner_products.map(|v| v * inverse_count);
    let gram = gram.map(|row| row.map(|v| v * inverse_count));
    let mode_errors = std::array::from_fn(|j| (mode_inner_products[j] - amplitudes[j]).powi(2));
    let mut prediction_variance = 0.0;
    let mut target_variance = 0.0;
    let mut residual = 0.0;
    // A centered second pass avoids interpreting cancellation in E[x²]-E[x]²
    // as a negative variance and measures the residual directly for this panel.
    for (prediction, target, mode) in all_rows {
        prediction_variance += (prediction - prediction_mean).powi(2);
        target_variance += (target - target_mean).powi(2);
        residual += (prediction - mix(mode, mode_inner_products)?).powi(2);
    }

    let metrics = PanelMetrics {
        examples: panel.len(),
        token_count,
        mse: mse * inverse_count,
        prediction_mean,
        prediction_power: prediction_power * inverse_count,
        prediction_variance: prediction_variance * inverse_count,
        target_mean,
        target_power: target_power * inverse_count,
        target_variance: target_variance * inverse_count,
        mode_inner_products,
        gram,
        mode_errors,
        template_residual: residual * inverse_count,
    };
    require_finite([
        metrics.mse,
        metrics.prediction_mean,
        metrics.prediction_power,
        metrics.prediction_variance,
        metrics.target_mean,
        metrics.target_power,
        metrics.target_variance,
        metrics.template_residual,
    ])?;
    require_finite(metrics.mode_inner_products)?;
    require_finite(metrics.mode_errors)?;
    require_finite(metrics.gram.into_iter().flatten())?;
    Ok(metrics)
}

/// Absolute single-pair defect between f(P_g x) and P_g f(x). The permutation
/// maps old sites to new sites. A population group defect still requires
/// averaging these observations under the agreed input and group laws.
pub fn equivariance_pair_mse(
    original: &[f64],
    transformed: &[f64],
    old_to_new: &[usize],
) -> Result<f64, OracleError> {
    let n = original.len();
    if n == 0 || transformed.len() != n || old_to_new.len() != n {
        return Err(OracleError::PredictionShape);
    }
    if original
        .iter()
        .chain(transformed)
        .any(|value| !value.is_finite())
    {
        return Err(OracleError::NonFinitePrediction);
    }
    let mut seen = vec![false; n];
    let mut loss = 0.0;
    for (old, &new) in old_to_new.iter().enumerate() {
        if new >= n || seen[new] {
            return Err(OracleError::InvalidPermutation);
        }
        seen[new] = true;
        loss += (transformed[new] - original[old]).powi(2);
    }
    let result = loss / n as f64;
    require_finite([result])?;
    Ok(result)
}

/// Relative population defect D_G/(2 E||f||²). A zero prediction-power
/// denominator makes the ratio undefined rather than a successful score.
/// On finite Monte Carlo samples the result need not lie below one.
pub fn normalized_defect(
    absolute_defect: f64,
    prediction_power: f64,
) -> Result<Option<f64>, OracleError> {
    require_finite([absolute_defect, prediction_power])?;
    if absolute_defect < 0.0 || prediction_power < 0.0 {
        return Err(OracleError::NegativeMetric);
    }
    if prediction_power == 0.0 {
        return Ok(None);
    }
    let ratio = (0.5 * absolute_defect) / prediction_power;
    require_finite([ratio])?;
    Ok(Some(ratio))
}

#[cfg(test)]
mod exact;

#[cfg(test)]
mod validation {
    use super::*;

    fn close(actual: f64, expected: f64) {
        assert!((actual - expected).abs() < 1e-12, "{actual} != {expected}");
    }

    #[test]
    fn ts_sym_07_orbit_audit_uses_paired_codes_and_rejects_all_cross_split_overlap() {
        let base = vec![[-15, 13], [1, 3], [3, 5], [7, 9], [11, -7], [1, 3]];
        let mut rotated = base.clone();
        rotated.rotate_right(2);
        assert_eq!(canonical_orbit_key(&base), canonical_orbit_key(&rotated));

        // Same per-channel marginal multisets, different pairing.
        let mut different = base.clone();
        let other_v = different[1][1];
        different[1][1] = different[0][1];
        different[0][1] = other_v;
        assert_ne!(canonical_orbit_key(&base), canonical_orbit_key(&different));

        verify_disjoint_orbits(&[base.clone(), rotated.clone()], &[different.clone()], &[])
            .unwrap();
        assert_eq!(
            verify_disjoint_orbits(&[base.clone()], &[rotated.clone()], &[]),
            Err(OracleError::OrbitOverlap {
                previous: DataSplit::Train,
                next: DataSplit::Validation
            })
        );
        assert_eq!(
            verify_disjoint_orbits(&[base.clone()], &[], &[rotated.clone()]),
            Err(OracleError::OrbitOverlap {
                previous: DataSplit::Train,
                next: DataSplit::Test
            })
        );
        assert_eq!(
            verify_disjoint_orbits(&[], &[base], &[rotated]),
            Err(OracleError::OrbitOverlap {
                previous: DataSplit::Validation,
                next: DataSplit::Test
            })
        );
    }

    #[test]
    fn ts_sym_07_augmentation_requires_true_teacher_not_permuted_incompatible_labels() {
        // Rotating homogeneous content leaves it unchanged. The dense origin
        // teacher still varies by fixed site, so blindly rotating labels
        // produces an impossible duplicate with contradictory labels.
        let tokens = [[1.0, 1.0]; 6];
        let powers = [0.0, 0.0, 1.0];
        let original = reference_target(&tokens, powers).unwrap();
        let mut rotated_tokens = tokens;
        rotated_tokens.rotate_right(1);
        let true_rotated = reference_target(&rotated_tokens, powers).unwrap();
        assert_eq!(original, true_rotated);
        let mut incorrect_labels = original.clone();
        incorrect_labels.rotate_right(1);
        assert_ne!(true_rotated, incorrect_labels);
        assert!(
            equivariance_pair_mse(&original, &true_rotated, &[1, 2, 3, 4, 5, 0]).unwrap() > 0.0
        );

        // On the cyclic component alone the same rule is valid. Use a
        // nonhomogeneous input to make this a meaningful positive witness.
        let tokens = [
            [1.0, 2.0],
            [-1.0, 1.0],
            [0.5, -2.0],
            [1.5, 3.0],
            [2.0, -0.5],
            [-3.0, 0.0],
        ];
        let first = reference_target(&tokens, [0.5, 0.5, 0.0]).unwrap();
        let mut rotated_tokens = tokens;
        rotated_tokens.rotate_right(1);
        let second = reference_target(&rotated_tokens, [0.5, 0.5, 0.0]).unwrap();
        close(
            equivariance_pair_mse(&first, &second, &[1, 2, 3, 4, 5, 0]).unwrap(),
            0.0,
        );
    }

    #[test]
    fn ts_sym_07_evaluator_reports_zero_and_rejects_missing_nonfinite_invalid_inputs() {
        let tokens = [[1.0, 1.0]; 6];
        let zero = [0.0; 6];
        let powers = [0.0, 0.0, 1.0];
        let example = PanelExample {
            tokens: &tokens,
            predictions: &zero,
        };
        let report = score_panel(&[example], powers).unwrap();
        assert_eq!(report.examples, 1);
        assert_eq!(report.token_count, 6);
        close(report.mse, 1.0);
        close(report.target_mean, 0.0);
        close(report.target_power, 1.0);
        close(report.target_variance, 1.0);
        close(report.prediction_power, 0.0);
        close(report.prediction_variance, 0.0);
        close(report.template_residual, 0.0);
        // The empirical Gram is NOT identity for this single orbit: h_S is
        // constant sqrt(5), h_C is zero, h_A has unit token variance.
        close(report.gram[0][0], 5.0);
        close(report.gram[1][1], 0.0);
        close(report.gram[2][2], 1.0);
        let symmetric_predictions = reference_target(&tokens, [1.0, 0.0, 0.0]).unwrap();
        let empirical = score_panel(
            &[PanelExample {
                tokens: &tokens,
                predictions: &symmetric_predictions,
            }],
            [1.0, 0.0, 0.0],
        )
        .unwrap();
        close(empirical.mse, 0.0);
        close(empirical.mode_inner_products[0], 5.0);
        close(empirical.mode_errors[0], 16.0);
        close(empirical.template_residual, 80.0);
        assert_eq!(normalized_defect(0.0, 0.0), Ok(None));
        assert_eq!(normalized_defect(2.0, 1.0), Ok(Some(1.0)));

        assert_eq!(
            score_panel(&[], powers).unwrap_err(),
            OracleError::EmptyPanel
        );
        assert_eq!(
            score_panel(
                &[PanelExample {
                    predictions: &zero[..5],
                    ..example
                }],
                powers
            )
            .unwrap_err(),
            OracleError::PredictionShape
        );
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut prediction = zero;
            prediction[0] = bad;
            assert_eq!(
                score_panel(
                    &[PanelExample {
                        predictions: &prediction,
                        ..example
                    }],
                    powers
                )
                .unwrap_err(),
                OracleError::NonFinitePrediction
            );
        }
        let mut invalid_tokens = tokens;
        invalid_tokens[0][0] = f64::NAN;
        assert_eq!(
            reference_modes(&invalid_tokens),
            Err(OracleError::NonFiniteInput)
        );
        assert_eq!(
            reference_modes(&tokens[..4]),
            Err(OracleError::SequenceTooShort)
        );
        for bad in [[0.5, 0.5, 0.5], [-0.1, 0.5, 0.6], [f64::NAN, 1.0, 0.0]] {
            assert_eq!(
                reference_target(&tokens, bad),
                Err(OracleError::InvalidPowerSimplex)
            );
        }
        let huge = [f64::MAX; 6];
        assert_eq!(
            score_panel(
                &[PanelExample {
                    predictions: &huge,
                    ..example
                }],
                powers
            )
            .unwrap_err(),
            OracleError::NonFiniteMetric
        );
        assert_eq!(
            equivariance_pair_mse(&zero, &zero, &[1, 1, 2, 3, 4, 5]),
            Err(OracleError::InvalidPermutation)
        );
        assert_eq!(
            equivariance_pair_mse(&zero, &zero, &[0, 1, 2, 3, 4, 6]),
            Err(OracleError::InvalidPermutation)
        );
    }
}

/// Revision-003's **fixed** two-dimensional target profile. This is separate
/// from the historical three-mode power simplex: the second component is
/// the orthogonal reverse residual and is not h_A.
pub const MIXED_FORWARD_REVERSE_COEFFICIENTS: [f64; 2] = [3.0 / 5.0, 4.0 / 5.0];

/// Independently form [h_plus, h_perp] by explicit coefficient sums.
/// h_minus uses the reverse neighbor; h_perp removes its population
/// overlap rho = -1/(n-2) with h_plus and normalizes the residual.
pub fn reference_mixed_modes(tokens: &[[f64; 2]]) -> Result<Vec<[f64; 2]>, OracleError> {
    let n = tokens.len();
    check_sequence_len(n)?;
    if tokens.iter().flatten().any(|value| !value.is_finite()) {
        return Err(OracleError::NonFiniteInput);
    }
    let off = -(1.0 / (n - 1) as f64);
    let scale = ((n - 1) as f64 / (n - 2) as f64).sqrt();
    let rho = -1.0 / (n - 2) as f64;
    let residual_scale = (1.0 - rho * rho).sqrt().recip();

    let mut modes = Vec::with_capacity(n);
    for (i, &[u_i, _]) in tokens.iter().enumerate() {
        let oriented = |neighbor: usize| {
            let weighted_sum = tokens
                .iter()
                .enumerate()
                .filter(|(j, _)| *j != i)
                .map(|(j, row)| {
                    let coefficient = if j == neighbor { 1.0 + off } else { off };
                    coefficient * row[1]
                })
                .sum::<f64>();
            u_i * weighted_sum * scale
        };
        let plus = oriented((i + 1) % n);
        let minus = oriented((i + n - 1) % n);
        modes.push([plus, (minus - rho * plus) * residual_scale]);
    }
    require_finite(modes.iter().flatten().copied())?;
    Ok(modes)
}

/// Independent oracle chart identity. Only registered points are admitted;
/// the trainer never supplies fitted coefficients or labels.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MixedTargetProfile {
    Original,
    Novel,
    Radial,
}
impl MixedTargetProfile {
    pub fn coefficients(self) -> [f64; 2] {
        match self {
            Self::Original => MIXED_FORWARD_REVERSE_COEFFICIENTS,
            Self::Novel => [1.0 / 5.0, 24.0_f64.sqrt() / 5.0],
            Self::Radial => [(2.0_f64 / 3.0).sqrt() * (1.0 / 5.0), 4.0 / 5.0],
        }
    }
}

/// Historical original labels: preserve the exact old public entry point.
pub fn reference_mixed_target(tokens: &[[f64; 2]]) -> Result<Vec<f64>, OracleError> {
    reference_mixed_target_for(tokens, MixedTargetProfile::Original)
}

/// Labels are determined by content and the independent fixed chart, not
/// model initialization, predictions or supplied teacher statistics.
pub fn reference_mixed_target_for(
    tokens: &[[f64; 2]],
    profile: MixedTargetProfile,
) -> Result<Vec<f64>, OracleError> {
    if profile != MixedTargetProfile::Original && tokens.len() != 8 {
        return Err(OracleError::UnsupportedMixedTargetSequence);
    }
    let labels: Vec<_> = reference_mixed_modes(tokens)?
        .into_iter()
        .map(|mode| mixed_target_from_modes(mode, profile))
        .collect();
    require_finite(labels.iter().copied())?;
    Ok(labels)
}

fn mixed_target_from_modes(mode: [f64; 2], profile: MixedTargetProfile) -> f64 {
    let [a, b] = profile.coefficients();
    mode[0] * a + mode[1] * b
}

/// A distinct report for the fixed revision-003 two-template task. The raw
/// inner products are M,N; c = G^-1 (M,N) is reported only when the actual
/// panel satisfies the predeclared spectrum gate.
#[derive(Clone, Debug)]
pub struct MixedPanelMetrics {
    pub examples: usize,
    pub token_count: usize,
    pub mse: f64,
    pub target_mean: f64,
    pub target_power: f64,
    pub target_variance: f64,
    pub prediction_mean: f64,
    pub prediction_power: f64,
    pub prediction_variance: f64,
    pub raw_inner: [f64; 2],
    pub gram: [[f64; 2]; 2],
    /// In increasing order.
    pub gram_eigenvalues: [f64; 2],
    /// Undefined when either eigenvalue violates [.5, 1.5]. Raw metrics
    /// above remain available so failure is an unresolved observation,
    /// not a reason to redraw the panel or fabricate a coefficient.
    pub coefficients: Option<[f64; 2]>,
    /// Direct mean square of f - H c (H = the two evaluated templates).
    pub template_residual: Option<f64>,
    /// Direct mean square of H c - y = H(c-a), on this actual panel.
    pub template_error: Option<f64>,
}

// Symmetric 2x2 spectrum and inverse applied to the observed inner vector.
// Use midpoint + hypot for the eigenvalues and the closed-form inverse only
// after the condition gate. No regularized/pseudoinverse fallback.
fn mixed_gram_coefficients(
    gram: [[f64; 2]; 2],
    inner: [f64; 2],
) -> Result<([f64; 2], Option<[f64; 2]>), OracleError> {
    require_finite(gram.into_iter().flatten())?;
    require_finite(inner)?;
    let midpoint = 0.5 * (gram[0][0] + gram[1][1]);
    let spread = (0.5 * (gram[0][0] - gram[1][1])).hypot(gram[0][1]);
    let eigenvalues = [midpoint - spread, midpoint + spread];
    require_finite(eigenvalues)?;
    if eigenvalues[0] < 0.5 || eigenvalues[1] > 1.5 {
        return Ok((eigenvalues, None));
    }

    let determinant = gram[0][0] * gram[1][1] - gram[0][1] * gram[1][0];
    let coefficients = [
        (gram[1][1] * inner[0] - gram[0][1] * inner[1]) / determinant,
        (gram[0][0] * inner[1] - gram[1][0] * inner[0]) / determinant,
    ];
    require_finite(coefficients)?;
    Ok((eigenvalues, Some(coefficients)))
}

/// Independently evaluate captured predictions on the same labels, and
/// retain actual finite-panel Gram rather than assuming population identity.
/// The panel scorer does not accept supplied labels, coefficients or fitted
/// teacher statistics from the trainer. Empty, malformed or nonfinite data
/// remain errors; a finite but ill-conditioned Gram is explicitly unresolved.
pub fn score_mixed_panel(panel: &[PanelExample<'_>]) -> Result<MixedPanelMetrics, OracleError> {
    score_mixed_panel_for(panel, MixedTargetProfile::Original)
}

/// The Gram and raw coordinate inner products are independent of target
/// chart; label-dependent MSE, target power and template error are not.
pub fn score_mixed_panel_for(
    panel: &[PanelExample<'_>],
    profile: MixedTargetProfile,
) -> Result<MixedPanelMetrics, OracleError> {
    let n = panel.first().ok_or(OracleError::EmptyPanel)?.tokens.len();
    check_sequence_len(n)?;
    if profile != MixedTargetProfile::Original && n != 8 {
        return Err(OracleError::UnsupportedMixedTargetSequence);
    }
    let token_count = panel
        .len()
        .checked_mul(n)
        .ok_or(OracleError::NonFiniteMetric)?;
    let mut rows = Vec::with_capacity(token_count);
    let mut target_sum = 0.0;
    let mut target_power = 0.0;
    let mut prediction_sum = 0.0;
    let mut prediction_power = 0.0;
    let mut mse = 0.0;
    let mut inner = [0.0; 2];
    let mut gram_diagonal = [0.0; 2];
    let mut gram_cross = 0.0;
    for example in panel {
        if example.tokens.len() != n {
            return Err(OracleError::MixedSequenceLengths);
        }
        if example.predictions.len() != n {
            return Err(OracleError::PredictionShape);
        }
        require_finite(example.predictions.iter().copied())
            .map_err(|_| OracleError::NonFinitePrediction)?;
        for (&prediction, mode) in example
            .predictions
            .iter()
            .zip(reference_mixed_modes(example.tokens)?)
        {
            let target = mixed_target_from_modes(mode, profile);
            require_finite([target])?;
            target_sum += target;
            target_power += target * target;
            prediction_sum += prediction;
            prediction_power += prediction * prediction;
            mse += (prediction - target).powi(2);
            for j in 0..2 {
                inner[j] += prediction * mode[j];
                gram_diagonal[j] += mode[j] * mode[j];
            }
            gram_cross += mode[0] * mode[1];
            rows.push((prediction, target, mode));
        }
    }

    let scale = (token_count as f64).recip();
    let target_mean = target_sum * scale;
    let prediction_mean = prediction_sum * scale;
    let raw_inner = inner.map(|value| value * scale);
    let gram = [
        [gram_diagonal[0] * scale, gram_cross * scale],
        [gram_cross * scale, gram_diagonal[1] * scale],
    ];
    let (gram_eigenvalues, coefficients) = mixed_gram_coefficients(gram, raw_inner)?;
    let mut target_variance = 0.0;
    let mut prediction_variance = 0.0;
    let mut residual = 0.0;
    let mut template_error = 0.0;
    for (prediction, target, mode) in rows {
        target_variance += (target - target_mean).powi(2);
        prediction_variance += (prediction - prediction_mean).powi(2);
        if let Some(c) = coefficients {
            let projected = c[0] * mode[0] + c[1] * mode[1];
            residual += (prediction - projected).powi(2);
            template_error += (projected - target).powi(2);
        }
    }

    let report = MixedPanelMetrics {
        examples: panel.len(),
        token_count,
        mse: mse * scale,
        target_mean,
        target_power: target_power * scale,
        target_variance: target_variance * scale,
        prediction_mean,
        prediction_power: prediction_power * scale,
        prediction_variance: prediction_variance * scale,
        raw_inner,
        gram,
        gram_eigenvalues,
        coefficients,
        template_residual: coefficients.map(|_| residual * scale),
        template_error: coefficients.map(|_| template_error * scale),
    };
    require_finite([
        report.mse,
        report.target_mean,
        report.target_power,
        report.target_variance,
        report.prediction_mean,
        report.prediction_power,
        report.prediction_variance,
    ])?;
    require_finite(
        report
            .template_residual
            .into_iter()
            .chain(report.template_error),
    )?;
    Ok(report)
}

/// Independent f64 reference for one local eight-position ring score
/// computation. No trainer dependency; early Q/K are evaluated on the
/// supplied *late* hidden row and late normalization.
pub struct ScoreWeights<'a> {
    pub norm: &'a [f32],
    pub q: &'a [f32],
    pub k: &'a [f32],
    pub v: &'a [f32],
    pub bias: &'a [f32],
}
pub struct LocalScoreReference {
    pub normalized: Vec<f64>,
    pub b: Vec<f64>,
    pub s: Vec<f64>,
    pub delta_b: Vec<f64>,
    pub delta_s: Vec<f64>,
    pub delta: Vec<f64>,
    pub before: Vec<f64>,
    pub after: Vec<f64>,
    pub values: Vec<f64>,
    pub contraction_before: Vec<f64>,
    pub contraction_after: Vec<f64>,
}

/// The controls transport signed lag coordinates, not global token indices.
/// The exact mathematical invariant is a row permutation, including the
/// joint displacement's cancellation before permutation.
pub fn reference_score_layer(
    hidden: &[f32],
    width: usize,
    heads: usize,
    late: ScoreWeights<'_>,
    early: ScoreWeights<'_>,
    restore_b: bool,
    restore_s: bool,
    control: bool,
) -> Result<LocalScoreReference, OracleError> {
    const N: usize = 8;
    if width == 0
        || heads == 0
        || width % heads != 0
        || hidden.len() != N * width
        || [late.norm, early.norm].iter().any(|a| a.len() != 2 * width)
        || [late.q, late.k, late.v, early.q, early.k, early.v]
            .iter()
            .any(|a| a.len() != width * width)
        || [late.bias, early.bias].iter().any(|a| a.len() != heads * N)
    {
        return Err(OracleError::PredictionShape);
    }
    let dh = width / heads;
    let normalized = hidden
        .chunks_exact(width)
        .flat_map(|row| {
            let mean = row.iter().map(|&x| f64::from(x)).sum::<f64>() / width as f64;
            let var = row
                .iter()
                .map(|&x| (f64::from(x) - mean).powi(2))
                .sum::<f64>()
                / width as f64;
            row.iter().enumerate().map(move |(j, &x)| {
                (f64::from(x) - mean) / (var + 1e-5).sqrt() * f64::from(late.norm[j])
                    + f64::from(late.norm[width + j])
            })
        })
        .collect::<Vec<_>>();
    let multiply = |weights: &[f32]| {
        (0..N * width)
            .map(|p| {
                let (row, col) = (p / width, p % width);
                (0..width)
                    .map(|k| normalized[row * width + k] * f64::from(weights[k * width + col]))
                    .sum::<f64>()
            })
            .collect::<Vec<_>>()
    };
    let q = multiply(late.q);
    let k = multiply(late.k);
    let v = multiply(late.v);
    let eq = multiply(early.q);
    let ek = multiply(early.k);
    let mut b = vec![0.; heads * N * N];
    let mut s = b.clone();
    let mut delta_b = b.clone();
    let mut delta_s = b.clone();
    let mut delta = b.clone();
    let mut before = b.clone();
    let mut after = b.clone();
    let mut cb = vec![0.; N * width];
    let mut ca = cb.clone();
    for h in 0..heads {
        for i in 0..N {
            let p = (h * N + i) * N;
            let mut eb = [0.; N];
            let mut es = [0.; N];
            for j in 0..N {
                let slot = (j + N - i) % N;
                b[p + j] = f64::from(late.bias[h * N + slot]) / (N as f64).sqrt();
                eb[j] = f64::from(early.bias[h * N + slot]) / (N as f64).sqrt() - b[p + j];
                s[p + j] = (0..dh)
                    .map(|f| q[i * width + h * dh + f] * k[j * width + h * dh + f])
                    .sum::<f64>()
                    / (dh as f64).sqrt();
                es[j] = (0..dh)
                    .map(|f| eq[i * width + h * dh + f] * ek[j * width + h * dh + f])
                    .sum::<f64>()
                    / (dh as f64).sqrt()
                    - s[p + j];
            }
            let mean_b = eb.iter().sum::<f64>() / N as f64;
            let mean_s = es.iter().sum::<f64>() / N as f64;
            let mut chosen = [0.; N];
            for j in 0..N {
                delta_b[p + j] = eb[j] - mean_b;
                delta_s[p + j] = es[j] - mean_s;
                chosen[j] = (if restore_b { delta_b[p + j] } else { 0. })
                    + (if restore_s { delta_s[p + j] } else { 0. });
            }
            for j in 0..N {
                // Involution in signed circular lag space.
                let lag = (j + N - i) % N;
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
                delta[p + j] = chosen[(i + source) % N];
            }
            let base: Vec<f64> = (0..N).map(|j| s[p + j] + b[p + j]).collect();
            let moved: Vec<f64> = (0..N).map(|j| base[j] + delta[p + j]).collect();
            let softmax = |logits: &[f64]| {
                let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let exps: Vec<f64> = logits.iter().map(|x| (x - max).exp()).collect();
                let sum = exps.iter().sum::<f64>();
                exps.into_iter().map(|a| a / sum).collect::<Vec<_>>()
            };
            let bp = softmax(&base);
            let ap = softmax(&moved);
            before[p..p + N].copy_from_slice(&bp);
            after[p..p + N].copy_from_slice(&ap);
            for f in 0..dh {
                cb[i * width + h * dh + f] =
                    (0..N).map(|j| bp[j] * v[j * width + h * dh + f]).sum();
                ca[i * width + h * dh + f] =
                    (0..N).map(|j| ap[j] * v[j * width + h * dh + f]).sum();
            }
        }
    }
    if [
        &normalized,
        &b,
        &s,
        &delta_b,
        &delta_s,
        &delta,
        &before,
        &after,
        &v,
        &cb,
        &ca,
    ]
    .iter()
    .any(|a| a.iter().any(|v| !v.is_finite()))
    {
        return Err(OracleError::NonFiniteMetric);
    }
    Ok(LocalScoreReference {
        normalized,
        b,
        s,
        delta_b,
        delta_s,
        delta,
        before,
        after,
        values: v,
        contraction_before: cb,
        contraction_after: ca,
    })
}

#[cfg(test)]
mod revision004b_tests {
    use super::*;
    #[test]
    fn revision004b_independent_f64_reference_center_shift_and_joint_control() {
        let width = 2;
        let heads = 1;
        let hidden = (0..16).map(|i| (i % 5) as f32 - 2.).collect::<Vec<_>>();
        let norm = [1., 1., 0., 0.];
        let q = [1., 0., 0., 1.];
        let k = [0.1, 0.2, 0.3, 0.4];
        let old_q = [0.2, -0.5, 0.6, 0.1];
        let old_k = [0.8, 0.1, -0.1, 0.9];
        let value = [0.3, 0.2, 0.8, 0.9];
        let b = [0., 0.1, 0.2, 0., 0., 0., 0.3, 0.4];
        let eb = [0., -0.2, 0.3, 0., 0., 0., 0.4, -0.3];
        let weights = || ScoreWeights {
            norm: &norm,
            q: &q,
            k: &k,
            v: &value,
            bias: &b,
        };
        let early = || ScoreWeights {
            norm: &norm,
            q: &old_q,
            k: &old_k,
            v: &value,
            bias: &eb,
        };
        let back =
            reference_score_layer(&hidden, width, heads, weights(), early(), true, true, false)
                .unwrap();
        let control =
            reference_score_layer(&hidden, width, heads, weights(), early(), true, true, true)
                .unwrap();
        let expected =
            reference_score_layer(&hidden, width, heads, early(), early(), false, false, false)
                .unwrap();
        for (a, e) in back.after.iter().zip(expected.before) {
            assert!((a - e).abs() < 1e-14);
        }
        for (r, (a, c)) in back
            .delta
            .chunks_exact(8)
            .zip(control.delta.chunks_exact(8))
            .enumerate()
        {
            assert!(a.iter().sum::<f64>().abs() < 1e-14);
            assert!(
                (a.iter().map(|x| x * x).sum::<f64>() - c.iter().map(|x| x * x).sum::<f64>()).abs()
                    < 1e-14
            );
            assert_eq!(a[r], c[r]);
            assert_eq!(a[(r + 1) % 8], c[(r + 2) % 8]);
            assert_eq!(a[(r + 7) % 8], c[(r + 6) % 8]);
        }
        let shifted = eb.map(|x| x + 2.);
        let shifted_early = ScoreWeights {
            norm: &norm,
            q: &old_q,
            k: &old_k,
            v: &value,
            bias: &shifted,
        };
        let shifted = reference_score_layer(
            &hidden,
            width,
            heads,
            weights(),
            shifted_early,
            true,
            true,
            false,
        )
        .unwrap();
        for (a, e) in shifted.after.iter().zip(back.after) {
            assert!((a - e).abs() < 1e-7);
        }
    }
}

/// Exact finite cyclic-orbit Reynolds witness (registered n=8). A row g
/// contains f(P_g x) in transformed coordinates, where
/// (P_g x)_i = x_{i-g mod 8}. The inverse output action aligns rows before
/// averaging. This is a public algebraic witness, not an instruction to
/// evaluate additional scientific rotations.
#[derive(Clone, Debug)]
pub struct CyclicReynoldsReport {
    pub projected: [f64; 8],
    /// Mean raw MSE over the full orbit, using transported original label.
    pub orbit_mse: f64,
    pub projected_mse: f64,
    /// Mean squared deviation of aligned predictions from their mean.
    pub orbit_variance: f64,
    /// Mean squared difference over all 8×8 ordered aligned-row pairs,
    /// including zero self-pairs; equals twice orbit_variance.
    pub mean_pairwise_defect: f64,
}
pub fn cyclic_reynolds(
    orbit_predictions: &[[f64; 8]; 8],
    target: &[f64; 8],
) -> Result<CyclicReynoldsReport, OracleError> {
    require_finite(orbit_predictions.iter().flatten().copied())?;
    require_finite(target.iter().copied())?;
    let aligned = std::array::from_fn::<_, 8, _>(|g| {
        std::array::from_fn::<_, 8, _>(|i| orbit_predictions[g][(i + g) % 8])
    });
    let projected = std::array::from_fn(|i| aligned.iter().map(|row| row[i]).sum::<f64>() / 8.);
    let orbit_mse = aligned
        .iter()
        .map(|row| {
            row.iter()
                .zip(target)
                .map(|(a, y)| (a - y).powi(2))
                .sum::<f64>()
        })
        .sum::<f64>()
        / 64.;
    let projected_mse = projected
        .iter()
        .zip(target)
        .map(|(a, y)| (a - y).powi(2))
        .sum::<f64>()
        / 8.;
    let orbit_variance = aligned
        .iter()
        .map(|row| {
            row.iter()
                .zip(projected)
                .map(|(a, m)| (a - m).powi(2))
                .sum::<f64>()
        })
        .sum::<f64>()
        / 64.;
    let mean_pairwise_defect = aligned
        .iter()
        .map(|a| {
            aligned
                .iter()
                .map(|b| a.iter().zip(b).map(|(x, y)| (x - y).powi(2)).sum::<f64>())
                .sum::<f64>()
        })
        .sum::<f64>()
        / 512.;
    require_finite(projected)?;
    require_finite([
        orbit_mse,
        projected_mse,
        orbit_variance,
        mean_pairwise_defect,
    ])?;
    Ok(CyclicReynoldsReport {
        projected,
        orbit_mse,
        projected_mse,
        orbit_variance,
        mean_pairwise_defect,
    })
}

#[cfg(test)]
mod revision007_reynolds_tests {
    use super::*;
    #[test]
    fn revision007_reynolds_exact_orbit_decomposition_and_equivariant_projection() {
        let target = std::array::from_fn(|i| i as f64 - 3.);
        // Construct a deliberately non-equivariant orbit with known mean
        // and variance in aligned coordinates. Offsets sum to zero.
        let orbit = std::array::from_fn(|g| {
            std::array::from_fn(|i| {
                let source = (i + 8 - g) % 8;
                target[source] + 2. + (g as f64 - 3.5) * 0.5
            })
        });
        let report = cyclic_reynolds(&orbit, &target).unwrap();
        assert_eq!(report.projected, target.map(|v| v + 2.));
        assert_eq!(report.projected_mse, 4.);
        assert_eq!(report.orbit_variance, 21. / 16.);
        assert_eq!(report.mean_pairwise_defect, 2. * report.orbit_variance);
        assert_eq!(
            report.orbit_mse,
            report.projected_mse + report.orbit_variance
        );
        let already =
            std::array::from_fn(|g| std::array::from_fn(|i| report.projected[(i + 8 - g) % 8]));
        let fixed = cyclic_reynolds(&already, &target).unwrap();
        assert_eq!(fixed.orbit_variance, 0.);
        assert_eq!(fixed.projected, report.projected);
        // Change the representative x to P_h x. Rotating the input orbit
        // changes row indices; the projected output rotates accordingly.
        for h in 0..8 {
            let shifted = std::array::from_fn(|g| orbit[(g + h) % 8]);
            let shifted_target = std::array::from_fn(|i| target[(i + 8 - h) % 8]);
            let result = cyclic_reynolds(&shifted, &shifted_target).unwrap();
            assert_eq!(
                result.projected,
                std::array::from_fn(|i| report.projected[(i + 8 - h) % 8])
            );
            assert_eq!(result.orbit_mse, report.orbit_mse);
            assert_eq!(result.orbit_variance, report.orbit_variance);
        }
        let mut malformed = orbit;
        malformed[2][4] = f64::NAN;
        assert!(cyclic_reynolds(&malformed, &target).is_err());
    }
}
