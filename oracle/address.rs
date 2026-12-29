//! Independent Model6 address-composition task, distinct from the original
//! directional-mixture teacher. Each row is [exact ±1 sign s, exact ±1
//! sign t, standardized payload]. Input sites/channels are independent in the
//! specified population law; a finite orbit panel need not realize that law.

use crate::{
    OracleError,
    attention_graph::{N, Schedule, schedule_report},
    mixed_gram_coefficients, require_finite,
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AddressProfile {
    Raw,
    Composed,
}
pub const ADDRESS_COEFFICIENTS: [f64; 2] = [std::f64::consts::FRAC_1_SQRT_2; 2];

fn validate(tokens: &[[f64; 3]]) -> Result<(), OracleError> {
    if tokens.len() != N {
        return Err(OracleError::UnsupportedAddressSequence);
    }
    for [sign, second_sign, payload] in tokens {
        if (*sign != -1. && *sign != 1.) || (*second_sign != -1. && *second_sign != 1.) {
            return Err(OracleError::InvalidAddressSign);
        }
        if !payload.is_finite() {
            return Err(OracleError::NonFiniteInput);
        }
    }
    Ok(())
}

pub fn route_signs(tokens: &[[f64; 3]], profile: AddressProfile) -> Result<[f64; N], OracleError> {
    validate(tokens)?;
    Ok(std::array::from_fn(|i| match profile {
        AddressProfile::Raw => tokens[i][0],
        AddressProfile::Composed => tokens[i][0] * tokens[(i + 1) % N][1],
    }))
}

/// Unit-power orthogonal population basis:
/// h_avg=(v_+ + v_-)/sqrt(2), h_route=r_i(v_+ - v_-)/sqrt(2).
/// The finite empirical Gram is measured rather than forced to identity.
pub fn reference_address_modes(
    tokens: &[[f64; 3]],
    profile: AddressProfile,
) -> Result<Vec<[f64; 2]>, OracleError> {
    let sign = route_signs(tokens, profile)?;
    let modes = (0..N)
        .map(|i| {
            let plus = tokens[(i + 3) % N][2];
            let minus = tokens[(i + N - 3) % N][2];
            [
                (plus + minus) * std::f64::consts::FRAC_1_SQRT_2,
                sign[i] * (plus - minus) * std::f64::consts::FRAC_1_SQRT_2,
            ]
        })
        .collect::<Vec<_>>();
    require_finite(modes.iter().flatten().copied())?;
    Ok(modes)
}

/// Deliberately compute the exact selected payload rather than reconstruct
/// from the floating basis. No learned routing or model-dependent labels.
pub fn reference_address_target(
    tokens: &[[f64; 3]],
    profile: AddressProfile,
) -> Result<Vec<f64>, OracleError> {
    let signs = route_signs(tokens, profile)?;
    Ok((0..N)
        .map(|i| {
            let offset = if signs[i] == 1. { 3 } else { N - 3 };
            tokens[(i + offset) % N][2]
        })
        .collect())
}

/// Conditional mean for the known independent sign/payload product law.
/// For the four fixed schedules the route sign is visible and either
/// both far payloads or neither is reachable. Form explicitly as
/// probabilities times conditional payload means to make the assumptions
/// visible even if a future support omits the addressing sign.
pub fn conditional_address_target(
    tokens: &[[f64; 3]; N],
    schedule: Schedule,
    profile: AddressProfile,
) -> Result<[f64; N], OracleError> {
    validate(tokens)?;
    let reach = schedule_report(schedule).reach;
    Ok(std::array::from_fn(|i| {
        let mean_i = if reach[i][i] { tokens[i][0] } else { 0. };
        let mean_route = match profile {
            AddressProfile::Raw => mean_i,
            AddressProfile::Composed => {
                mean_i
                    * if reach[i][(i + 1) % N] {
                        tokens[(i + 1) % N][1]
                    } else {
                        0.
                    }
            }
        };
        let plus = (i + 3) % N;
        let minus = (i + N - 3) % N;
        let mean_plus = if reach[i][plus] { tokens[plus][2] } else { 0. };
        let mean_minus = if reach[i][minus] {
            tokens[minus][2]
        } else {
            0.
        };
        ((1. + mean_route) * mean_plus + (1. - mean_route) * mean_minus) / 2.
    }))
}

/// Population E Var(Y|reachable sites). At both hybrid schedules and GG
/// all dependencies are available. At LL, both far payloads are absent,
/// hence conditional mean zero and variance one, regardless of the known
/// route. This is not a finite-model attainable-risk claim.
pub fn address_information_floor(schedule: Schedule, profile: AddressProfile) -> f64 {
    let reach = schedule_report(schedule).reach;
    (0..N)
        .map(|i| {
            let route_known =
                reach[i][i] && (profile == AddressProfile::Raw || reach[i][(i + 1) % N]);
            let visible =
                usize::from(reach[i][(i + 3) % N]) + usize::from(reach[i][(i + N - 3) % N]);
            // E[Y²]=1. For a known balanced route, E[mean²]=visible/2.
            // For an unknown balanced independent route, E[mean²]=visible/4.
            1. - visible as f64 / if route_known { 2. } else { 4. }
        })
        .sum::<f64>()
        / N as f64
}

/// Separate input shape prevents two-channel historical panels from being
/// accidentally scored as the three-channel address task.
pub struct AddressPanelExample<'a> {
    pub tokens: &'a [[f64; 3]],
    pub predictions: &'a [f64],
}

/// The same mathematical two-coordinate least-squares algebra as the
/// earlier mixed task, but different basis, profile and semantic fields.
#[derive(Clone, Debug)]
pub struct AddressPanelMetrics {
    pub profile: AddressProfile,
    pub examples: usize,
    pub token_count: usize,
    pub mse: f64,
    pub target_mean: f64,
    pub target_power: f64,
    pub target_variance: f64,
    pub prediction_mean: f64,
    pub prediction_power: f64,
    pub prediction_variance: f64,
    /// [mean f*h_avg, mean f*h_route].
    pub raw_inner: [f64; 2],
    pub gram: [[f64; 2]; 2],
    pub gram_eigenvalues: [f64; 2],
    /// [average, route] coordinates; None if empirical spectrum unsupported.
    pub coefficients: Option<[f64; 2]>,
    pub template_residual: Option<f64>,
    pub template_error: Option<f64>,
}
pub fn score_address_panel(
    panel: &[AddressPanelExample<'_>],
    profile: AddressProfile,
) -> Result<AddressPanelMetrics, OracleError> {
    if panel.is_empty() {
        return Err(OracleError::EmptyPanel);
    }
    let token_count = panel
        .len()
        .checked_mul(N)
        .ok_or(OracleError::NonFiniteMetric)?;
    let mut rows = Vec::with_capacity(token_count);
    let mut target_sum = 0.;
    let mut target_power = 0.;
    let mut prediction_sum = 0.;
    let mut prediction_power = 0.;
    let mut mse = 0.;
    let mut inner = [0.; 2];
    let mut gram = [[0.; 2]; 2];
    for example in panel {
        let modes = reference_address_modes(example.tokens, profile)?;
        let targets = reference_address_target(example.tokens, profile)?;
        if example.predictions.len() != N {
            return Err(OracleError::PredictionShape);
        }
        require_finite(example.predictions.iter().copied())
            .map_err(|_| OracleError::NonFinitePrediction)?;
        for ((&prediction, target), mode) in example.predictions.iter().zip(targets).zip(modes) {
            target_sum += target;
            target_power += target * target;
            prediction_sum += prediction;
            prediction_power += prediction * prediction;
            mse += (prediction - target).powi(2);
            for j in 0..2 {
                inner[j] += prediction * mode[j];
                for k in 0..2 {
                    gram[j][k] += mode[j] * mode[k];
                }
            }
            rows.push((prediction, target, mode));
        }
    }
    let scale = (token_count as f64).recip();
    let target_mean = target_sum * scale;
    let prediction_mean = prediction_sum * scale;
    let raw_inner = inner.map(|v| v * scale);
    let gram = gram.map(|r| r.map(|v| v * scale));
    let (gram_eigenvalues, coefficients) = mixed_gram_coefficients(gram, raw_inner)?;
    let mut target_variance = 0.;
    let mut prediction_variance = 0.;
    let mut residual = 0.;
    let mut template_error = 0.;
    for (prediction, target, mode) in rows {
        target_variance += (target - target_mean).powi(2);
        prediction_variance += (prediction - prediction_mean).powi(2);
        if let Some(c) = coefficients {
            let projected = c[0] * mode[0] + c[1] * mode[1];
            residual += (prediction - projected).powi(2);
            template_error += (projected - target).powi(2);
        }
    }
    let report = AddressPanelMetrics {
        profile,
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

#[cfg(test)]
mod tests {
    use super::*;
    fn close(a: f64, b: f64) {
        assert!((a - b).abs() < 2e-12, "{a} != {b}");
    }
    fn signs(bits: usize) -> [f64; N] {
        std::array::from_fn(|i| if bits & (1 << i) == 0 { -1. } else { 1. })
    }
    fn rows(s: [f64; N], t: [f64; N], v: [f64; N]) -> [[f64; 3]; N] {
        std::array::from_fn(|i| [s[i], t[i], v[i]])
    }

    #[test]
    fn model6_address_exact_population_basis_and_equal_payload_law() {
        // For each fixed t-pattern, the map s -> r is a bijection.
        // Conditional on a fixed arbitrary t, use complete independent
        // Rademacher s/v product law; the count is exactly the same for
        // every t by the separate exhaustive bijection witness.
        const ASSIGNMENTS: usize = 1 << (2 * N);
        for profile in [AddressProfile::Raw, AddressProfile::Composed] {
            let mut gram = [[0_i64; 2]; 2];
            let mut moment = 0_i64;
            let mut power = 0_i64;
            let mut frequencies = [[0_usize; 2]; N];
            for bits in 0..ASSIGNMENTS {
                let input = rows(signs(bits), signs(173), signs(bits >> N));
                let route = route_signs(&input, profile).unwrap();
                let target = reference_address_target(&input, profile).unwrap();
                let modes = reference_address_modes(&input, profile).unwrap();
                for i in 0..N {
                    let p = input[(i + 3) % N][2] as i64;
                    let m = input[(i + N - 3) % N][2] as i64;
                    let r = route[i] as i64;
                    let raw = [p + m, r * (p - m)];
                    for j in 0..2 {
                        close(modes[i][j], raw[j] as f64 * std::f64::consts::FRAC_1_SQRT_2);
                        for k in 0..2 {
                            gram[j][k] += raw[j] * raw[k];
                        }
                    }
                    let y = target[i] as i64;
                    assert_eq!(y, (raw[0] + raw[1]) / 2);
                    moment += y;
                    power += y * y;
                    frequencies[i][usize::from(y == 1)] += 1;
                }
            }
            let count = (N * ASSIGNMENTS) as i64;
            assert_eq!(gram, [[2 * count, 0], [0, 2 * count]]);
            assert_eq!(moment, 0);
            assert_eq!(power, count);
            assert_eq!(frequencies, [[ASSIGNMENTS / 2; 2]; N]);
        }
        // Verify the exact one-site marginal and moments under the actual
        // 16-level payload code law (v=(2code−15)/sqrt85). Integer
        // numerator sums establish the basis Gram before normalization.
        for profile in [AddressProfile::Raw, AddressProfile::Composed] {
            let mut labels = [0_usize; 16];
            let mut raw_gram = [[0_i64; 2]; 2];
            for s in [-1., 1.] {
                for t in [-1., 1.] {
                    for plus in 0..16 {
                        for minus in 0..16 {
                            let mut input = [[1., 1., 0.]; N];
                            input[0][0] = s;
                            input[1][1] = t;
                            let p = 2 * plus as i64 - 15;
                            let m = 2 * minus as i64 - 15;
                            input[3][2] = p as f64 / 85_f64.sqrt();
                            input[5][2] = m as f64 / 85_f64.sqrt();
                            let y = reference_address_target(&input, profile).unwrap()[0];
                            let code = ((y * 85_f64.sqrt() + 15.) / 2.).round() as usize;
                            labels[code] += 1;
                            let r = route_signs(&input, profile).unwrap()[0] as i64;
                            let raw = [p + m, r * (p - m)];
                            let mode = reference_address_modes(&input, profile).unwrap()[0];
                            for j in 0..2 {
                                close(mode[j], raw[j] as f64 / (2. * 85_f64).sqrt());
                                for k in 0..2 {
                                    raw_gram[j][k] += raw[j] * raw[k];
                                }
                            }
                        }
                    }
                }
            }
            assert_eq!(labels, [64; 16]);
            assert_eq!(raw_gram, [[1024 * 2 * 85, 0], [0, 1024 * 2 * 85]]);
        }
    }

    #[test]
    fn model6_address_full_route_law_repaired_and_single_sign_counterexample() {
        // For each fixed t vector, every possible route vector appears
        // exactly once as s varies, for both charts. Across all s,t each
        // route occurs 256 times. Independent payload law then implies
        // equality of the complete marginal target-vector distribution.
        for profile in [AddressProfile::Raw, AddressProfile::Composed] {
            let mut total = [0_usize; 1 << N];
            for t in 0..1 << N {
                let mut conditional = [0_usize; 1 << N];
                for s in 0..1 << N {
                    let input = rows(signs(s), signs(t), [0.; N]);
                    let route = route_signs(&input, profile).unwrap();
                    let key = (0..N)
                        .map(|i| usize::from(route[i] == 1.) << i)
                        .sum::<usize>();
                    conditional[key] += 1;
                    total[key] += 1;
                }
                assert_eq!(conditional, [1; 1 << N]);
            }
            assert_eq!(total, [1 << N; 1 << N]);
        }
        // Rejected single-channel r_i=s_i*s_(i+1) is not matched:
        // it has an even parity constraint across all token routes.
        let mut rejected = [0_usize; 1 << N];
        for bits in 0..1 << N {
            let s = signs(bits);
            let route = std::array::from_fn::<_, N, _>(|i| s[i] * s[(i + 1) % N]);
            assert_eq!(route.iter().product::<f64>(), 1.);
            let key = (0..N)
                .map(|i| usize::from(route[i] == 1.) << i)
                .sum::<usize>();
            rejected[key] += 1;
        }
        for (key, count) in rejected.into_iter().enumerate() {
            assert_eq!(count, if key.count_ones() % 2 == 0 { 2 } else { 0 });
        }
    }

    #[test]
    fn model6_address_conditional_information_floor_and_resampling() {
        // LL exposes both route signs but not either candidate payload.
        // Uniform independent completions give conditional mean zero,
        // squared residual one. Both orderings with a global layer expose
        // all relevant inputs, not necessarily a realizable finite model.
        for profile in [AddressProfile::Raw, AddressProfile::Composed] {
            assert_eq!(address_information_floor(Schedule::LL, profile), 1.);
            for schedule in [Schedule::GG, Schedule::GL, Schedule::LG] {
                assert_eq!(address_information_floor(schedule, profile), 0.);
            }
            for i in 0..N {
                let x = rows(signs(i), signs(17 * i), signs(i * 7));
                let mut conditional = 0.;
                let mut residual = 0.;
                for plus in [-1., 1.] {
                    for minus in [-1., 1.] {
                        let mut input = x;
                        input[(i + 3) % N] = [-x[(i + 3) % N][0], -x[(i + 3) % N][1], plus];
                        input[(i + N - 3) % N] =
                            [-x[(i + N - 3) % N][0], -x[(i + N - 3) % N][1], minus];
                        let y = reference_address_target(&input, profile).unwrap()[i];
                        let local =
                            conditional_address_target(&input, Schedule::LL, profile).unwrap()[i];
                        assert_eq!(local, 0.);
                        conditional += y / 4.;
                        residual += (y - local).powi(2) / 4.;
                        for schedule in [Schedule::GG, Schedule::GL, Schedule::LG] {
                            assert_eq!(
                                conditional_address_target(&input, schedule, profile).unwrap()[i],
                                y
                            );
                        }
                    }
                }
                assert_eq!(conditional, 0.);
                assert_eq!(residual, 1.);
            }
        }
        // The extra sign channel is inert in raw task, required in composed.
        let mut x = rows([1.; N], [1.; N], std::array::from_fn(|i| i as f64));
        let raw = reference_address_target(&x, AddressProfile::Raw).unwrap();
        let compose = reference_address_target(&x, AddressProfile::Composed).unwrap();
        assert_eq!(raw, compose);
        x[1][1] = -1.;
        assert_eq!(
            reference_address_target(&x, AddressProfile::Raw).unwrap(),
            raw
        );
        let altered = reference_address_target(&x, AddressProfile::Composed).unwrap();
        assert_eq!(altered[0], x[5][2]);
        assert_eq!(&altered[1..], &compose[1..]);
    }

    #[test]
    fn model6_address_symmetry_and_scoring_gate() {
        fn visit(order: &mut [usize; N], start: usize, apply: &mut impl FnMut(&[usize; N])) {
            if start == N {
                apply(order);
                return;
            }
            for j in start..N {
                order.swap(start, j);
                visit(order, start + 1, apply);
                order.swap(start, j);
            }
        }
        for profile in [AddressProfile::Raw, AddressProfile::Composed] {
            let mut matrix = [[0.; N]; N];
            for j in 0..N {
                let x = rows(
                    [1.; N],
                    [1.; N],
                    std::array::from_fn(|k| if k == j { 1. } else { 0. }),
                );
                let y = reference_address_target(&x, profile).unwrap();
                for i in 0..N {
                    matrix[i][j] = y[i];
                }
            }
            let mut order = std::array::from_fn(|i| i);
            let mut count = 0;
            // All-positive sign slice invariant under arbitrary position
            // permutations; the resulting +3 directed cycle is therefore
            // necessary. Its stabilizer equals rotations (gcd(3,8)=1).
            visit(&mut order, 0, &mut |p| {
                let preserves = (0..N).all(|i| (0..N).all(|j| matrix[i][j] == matrix[p[i]][p[j]]));
                let rotation = (0..N).all(|i| p[i] == (i + p[0]) % N);
                assert_eq!(preserves, rotation);
                count += usize::from(preserves);
            });
            assert_eq!(count, N);
            let x = rows(
                signs(123),
                signs(173),
                std::array::from_fn(|i| i as f64 - 2.),
            );
            let original = reference_address_target(&x, profile).unwrap();
            for shift in 0..N {
                let rotated = std::array::from_fn::<_, N, _>(|i| x[(i + N - shift) % N]);
                let y = reference_address_target(&rotated, profile).unwrap();
                for i in 0..N {
                    assert_eq!(y[i], original[(i + N - shift) % N]);
                }
            }
            // Deterministic public nonidentity Gram fixture with deliberate
            // mildly unequal feature powers. No data redraw.
            let inputs = (0..16)
                .map(|i| {
                    rows(
                        signs(17 * i + 5),
                        signs(13 * i + 7),
                        std::array::from_fn(|j| (((i + j * j) % 9) as f64 / 4. - 1.) * 1.6),
                    )
                })
                .collect::<Vec<_>>();
            let predictions = inputs
                .iter()
                .map(|x| {
                    reference_address_modes(x, profile)
                        .unwrap()
                        .iter()
                        .map(|[a, b]| 0.3 * a + 0.4 * b)
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>();
            let panel = inputs
                .iter()
                .zip(&predictions)
                .map(|(tokens, predictions)| AddressPanelExample {
                    tokens,
                    predictions,
                })
                .collect::<Vec<_>>();
            let scored = score_address_panel(&panel, profile).unwrap();
            assert_eq!(scored.profile, profile);
            let c = scored.coefficients.expect("public supported Gram");
            close(c[0], 0.3);
            close(c[1], 0.4);
            close(
                scored.mse,
                scored.template_residual.unwrap() + scored.template_error.unwrap(),
            );
            assert!(scored.template_residual.unwrap() < 1e-20);
            let zero = [[1., 1., 0.]; N];
            let pred = [0.; N];
            let singular = score_address_panel(
                &[AddressPanelExample {
                    tokens: &zero,
                    predictions: &pred,
                }],
                profile,
            )
            .unwrap();
            assert!(singular.coefficients.is_none());
            assert!(singular.template_error.is_none());
        }
        assert!(reference_address_target(&[[0., 1., 1.]; N], AddressProfile::Raw).is_err());
        assert!(reference_address_target(&[[1., 0., 1.]; N], AddressProfile::Raw).is_err());
        assert!(reference_address_target(&[[1., 1., 0.]; N - 1], AddressProfile::Raw).is_err());
        assert!(
            reference_address_target(&[[1., 1., f64::NAN]; N], AddressProfile::Composed).is_err()
        );
    }
}
