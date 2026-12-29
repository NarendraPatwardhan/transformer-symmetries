//! Exact finite n=6 oracle for TS-SYM-01 and TS-SYM-02.
//!
//! The reference functions here are not the public f64 teacher implementation.
//! We start from one rational ordered-pair coefficient and compute the Reynolds
//! projections through explicitly enumerated permutations. Rational matrices
//! are evaluated on every one of the 4096 independent Rademacher inputs.

use super::{PanelExample, reference_modes, score_panel};
use std::{
    collections::{BTreeSet, VecDeque},
    ops::{Add, Div, Mul, Sub},
};

const N: usize = 6;
const ASSIGNMENTS: usize = 1 << (2 * N);

// Fixed-size fixture arithmetic, not a general arbitrary-precision library.
// All denominators/counters here are small; i128 avoids rounding entirely.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Q {
    numerator: i128,
    denominator: i128,
}

const ZERO: Q = Q {
    numerator: 0,
    denominator: 1,
};
const ONE: Q = Q {
    numerator: 1,
    denominator: 1,
};

fn gcd(mut a: i128, mut b: i128) -> i128 {
    a = a.abs();
    b = b.abs();
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

impl Q {
    fn new(numerator: i128, denominator: i128) -> Self {
        assert_ne!(denominator, 0);
        let divisor = gcd(numerator, denominator);
        let sign = denominator.signum();
        Self {
            numerator: numerator / divisor * sign,
            denominator: denominator.abs() / divisor,
        }
    }

    fn abs(self) -> Self {
        Self::new(self.numerator.abs(), self.denominator)
    }

    fn float(self) -> f64 {
        self.numerator as f64 / self.denominator as f64
    }

    fn sign(self) -> i128 {
        self.numerator.signum()
    }
}

impl From<i128> for Q {
    fn from(value: i128) -> Self {
        Self::new(value, 1)
    }
}

impl Add for Q {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self::new(
            self.numerator * rhs.denominator + rhs.numerator * self.denominator,
            self.denominator * rhs.denominator,
        )
    }
}

impl Sub for Q {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Self::new(
            self.numerator * rhs.denominator - rhs.numerator * self.denominator,
            self.denominator * rhs.denominator,
        )
    }
}

impl Mul for Q {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        Self::new(
            self.numerator * rhs.numerator,
            self.denominator * rhs.denominator,
        )
    }
}

impl Div for Q {
    type Output = Self;
    fn div(self, rhs: Self) -> Self {
        Self::new(
            self.numerator * rhs.denominator,
            self.denominator * rhs.numerator,
        )
    }
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
struct Permutation([usize; N]);

impl Permutation {
    fn identity() -> Self {
        Self(std::array::from_fn(|i| i))
    }

    fn rotation(offset: usize) -> Self {
        Self(std::array::from_fn(|i| (i + offset) % N))
    }

    fn reflection(offset: usize) -> Self {
        Self(std::array::from_fn(|i| (N + offset - i) % N))
    }

    // Composition self ∘ other. Entries map old sites to new sites.
    fn compose(self, other: Self) -> Self {
        Self(std::array::from_fn(|i| self.0[other.0[i]]))
    }

    fn inverse(self) -> Self {
        let mut inverse = [0; N];
        for (old, new) in self.0.into_iter().enumerate() {
            inverse[new] = old;
        }
        Self(inverse)
    }

    fn act<T: Copy>(self, values: [T; N]) -> [T; N] {
        let mut result = values;
        for (old, new) in self.0.into_iter().enumerate() {
            result[new] = values[old];
        }
        result
    }
}

fn all_permutations() -> BTreeSet<Permutation> {
    fn enumerate(start: usize, order: &mut [usize; N], result: &mut BTreeSet<Permutation>) {
        if start == N {
            assert!(result.insert(Permutation(*order)));
        } else {
            for i in start..N {
                order.swap(start, i);
                enumerate(start + 1, order, result);
                order.swap(start, i);
            }
        }
    }
    let mut result = BTreeSet::new();
    enumerate(0, &mut Permutation::identity().0, &mut result);
    result
}

fn generated_group(generators: &[Permutation]) -> BTreeSet<Permutation> {
    let identity = Permutation::identity();
    let mut group = BTreeSet::from([identity]);
    let mut frontier = VecDeque::from([identity]);
    while let Some(element) = frontier.pop_front() {
        for &generator in generators {
            let product = generator.compose(element);
            if group.insert(product) {
                frontier.push_back(product);
            }
        }
    }
    group
}

struct Groups {
    symmetric: BTreeSet<Permutation>,
    dihedral: BTreeSet<Permutation>,
    cyclic: BTreeSet<Permutation>,
    identity: BTreeSet<Permutation>,
}

fn groups() -> Groups {
    Groups {
        symmetric: all_permutations(),
        dihedral: (0..N)
            .flat_map(|i| [Permutation::rotation(i), Permutation::reflection(i)])
            .collect(),
        cyclic: (0..N).map(Permutation::rotation).collect(),
        identity: BTreeSet::from([Permutation::identity()]),
    }
}

type Matrix = [[Q; N]; N];

fn matrix(elements: impl Fn(usize, usize) -> Q) -> Matrix {
    std::array::from_fn(|i| std::array::from_fn(|j| elements(i, j)))
}

fn add(left: &Matrix, right: &Matrix) -> Matrix {
    matrix(|i, j| left[i][j] + right[i][j])
}

fn difference(left: &Matrix, right: &Matrix) -> Matrix {
    matrix(|i, j| left[i][j] - right[i][j])
}

fn scale(coefficient: Q, values: &Matrix) -> Matrix {
    matrix(|i, j| coefficient * values[i][j])
}

fn transpose_action(group_element: Permutation, coefficients: &Matrix) -> Matrix {
    // Conjugation P_g C P_g^-1 simultaneously moves output row and input column.
    let mut result = [[ZERO; N]; N];
    for (i, row) in coefficients.iter().enumerate() {
        for (j, &value) in row.iter().enumerate() {
            result[group_element.0[i]][group_element.0[j]] = value;
        }
    }
    result
}

fn project(group: &BTreeSet<Permutation>, coefficients: &Matrix) -> Matrix {
    let mut sums = [[ZERO; N]; N];
    for &g in group {
        sums = add(&sums, &transpose_action(g, coefficients));
    }
    scale(Q::new(1, group.len() as i128), &sums)
}

fn stabilizer(group: &BTreeSet<Permutation>, coefficients: &Matrix) -> BTreeSet<Permutation> {
    group
        .iter()
        .copied()
        .filter(|&g| transpose_action(g, coefficients) == *coefficients)
        .collect()
}

fn coefficients_inner(left: &Matrix, right: &Matrix) -> Q {
    // For outputs u_i Σ_j C_ij v_j, the μ=(iid ±1) token inner product
    // is Frobenius(C,D)/n. The charter's anchor additionally scales by √n.
    left.iter()
        .flatten()
        .zip(right.iter().flatten())
        .fold(ZERO, |sum, (&a, &b)| sum + a * b)
        / Q::from(N as i128)
}

struct Teachers {
    anchor: Matrix,
    symmetric: Matrix,
    dihedral: Matrix,
    cyclic: Matrix,
    absolute_dense: Matrix,
}

fn teachers(groups: &Groups) -> Teachers {
    // Raw r/√n (r in INQUIRY.md §3.3) to keep coefficients rational.
    let anchor = matrix(|i, j| if i == 0 && j == 1 { ONE } else { ZERO });
    let symmetric = project(&groups.symmetric, &anchor);
    let dihedral = project(&groups.dihedral, &anchor);
    let cyclic = project(&groups.cyclic, &anchor);
    // Dense absolute profile proportional to i - (n-1)/2.
    let absolute_dense = matrix(|i, j| {
        if j == (i + 1) % N {
            Q::from(2 * i as i128 - (N as i128 - 1))
        } else {
            ZERO
        }
    });
    Teachers {
        anchor,
        symmetric,
        dihedral,
        cyclic,
        absolute_dense,
    }
}

fn primary_raw(teachers: &Teachers) -> [Matrix; 3] {
    [
        teachers.symmetric,
        difference(&teachers.cyclic, &teachers.symmetric),
        teachers.absolute_dense,
    ]
}

fn evaluate(coefficients: &Matrix, u: [i128; N], v: [i128; N]) -> [Q; N] {
    std::array::from_fn(|i| {
        coefficients[i]
            .iter()
            .zip(v)
            .fold(ZERO, |sum, (&c, v_j)| sum + c * Q::from(v_j))
            * Q::from(u[i])
    })
}

fn check_non_equivariance_witness(coefficients: &Matrix, g: Permutation) {
    // (C P_g)_ij = C_{i,g(j)}; (P_g C)_ij = C_{g^-1(i),j}.
    let inverse = g.inverse();
    let commutator = matrix(|i, j| coefficients[i][g.0[j]] - coefficients[inverse.0[i]][j]);
    let row_index = commutator
        .iter()
        .position(|row| row.iter().any(|entry| *entry != ZERO))
        .expect("forbidden symmetry must have a nonzero commutator row");
    let row = commutator[row_index];
    let u = [1; N];
    let v = row.map(|entry| if entry.sign() < 0 { -1 } else { 1 });
    let left = evaluate(coefficients, g.act(u), g.act(v));
    let right = g.act(evaluate(coefficients, u, v));
    let magnitude = row
        .into_iter()
        .fold(ZERO, |total, entry| total + entry.abs());
    assert!(magnitude.numerator > 0);
    assert_eq!(left[row_index] - right[row_index], magnitude);
}

fn rademacher_input(bits: usize) -> ([i128; N], [i128; N]) {
    let sign = |i| if bits & (1usize << i) == 0 { -1 } else { 1 };
    (
        std::array::from_fn(sign),
        std::array::from_fn(|i| sign(i + N)),
    )
}

fn exact_population_gram(coefficients: &[Matrix]) -> Vec<Vec<Q>> {
    // Use one integer denominator for every coefficient of this fixture.
    // Evaluate each of the 4096 distinct content assignments, exactly, and
    // divide only after accumulating cross-products. This computation does
    // not use coefficients_inner's Gaussian/Rademacher moment identity.
    let denominator = coefficients
        .iter()
        .flatten()
        .flatten()
        .fold(1, |current, q| {
            current / gcd(current, q.denominator) * q.denominator
        });
    let integer_coefficients: Vec<[[i128; N]; N]> = coefficients
        .iter()
        .map(|table| table.map(|row| row.map(|q| q.numerator * (denominator / q.denominator))))
        .collect();
    let mut sums = vec![vec![0i128; coefficients.len()]; coefficients.len()];
    let mut outputs = vec![[0i128; N]; coefficients.len()];
    for bits in 0..ASSIGNMENTS {
        let (u, v) = rademacher_input(bits);
        for (table, result) in integer_coefficients.iter().zip(&mut outputs) {
            for i in 0..N {
                result[i] = u[i] * table[i].iter().zip(v).map(|(&a, b)| a * b).sum::<i128>();
            }
        }
        for (i, a) in outputs.iter().enumerate() {
            for (j, b) in outputs.iter().enumerate() {
                sums[i][j] += a.iter().zip(b).map(|(x, y)| x * y).sum::<i128>();
            }
        }
    }
    let total_denominator = denominator * denominator * (N * ASSIGNMENTS) as i128;
    sums.into_iter()
        .map(|row| {
            row.into_iter()
                .map(|total| Q::new(total, total_denominator))
                .collect()
        })
        .collect()
}

#[test]
fn ts_sym_01_groups_are_generated_with_the_declared_row_action() {
    let groups = groups();
    let rotation = Permutation::rotation(1);
    let reflection = Permutation::reflection(0);
    let mut swap = Permutation::identity();
    swap.0.swap(0, 1);
    assert_eq!(groups.symmetric.len(), 720);
    assert_eq!(groups.dihedral.len(), 12);
    assert_eq!(groups.cyclic.len(), 6);
    assert_eq!(generated_group(&[rotation, reflection]), groups.dihedral);
    assert_eq!(generated_group(&[rotation]), groups.cyclic);
    assert_eq!(generated_group(&[rotation, swap]), groups.symmetric);
    assert!(groups.identity.is_subset(&groups.cyclic));
    assert!(groups.cyclic.is_subset(&groups.dihedral));
    assert!(groups.dihedral.is_subset(&groups.symmetric));

    let row = [10, 20, 30, 40, 50, 60];
    assert_eq!(rotation.act(row), [60, 10, 20, 30, 40, 50]);
    for &g in &groups.symmetric {
        assert_eq!(g.inverse().act(g.act(row)), row);
        assert_eq!(g.compose(rotation).act(row), g.act(rotation.act(row)));
        assert_eq!(g.compose(reflection).act(row), g.act(reflection.act(row)));
    }
}

#[test]
fn ts_sym_01_exact_stabilizers_and_constructive_negative_witnesses() {
    let groups = groups();
    let t = teachers(&groups);
    let [s, c_residual, dense_absolute] = primary_raw(&t);
    let d_residual = difference(&t.dihedral, &t.symmetric);
    let orientation_residual = difference(&t.cyclic, &t.dihedral);
    let anchor_residual = difference(&t.anchor, &t.cyclic);

    for (coefficients, expected) in [
        (s, &groups.symmetric),
        (d_residual, &groups.dihedral),
        (orientation_residual, &groups.cyclic),
        (c_residual, &groups.cyclic),
        (dense_absolute, &groups.identity),
        (anchor_residual, &groups.identity),
        // Two rational mixtures. Normalizing these by a common scalar does
        // not change the stabilizer: the first is S/C, the second is S/C/A.
        (add(&scale(Q::from(2), &s), &c_residual), &groups.cyclic),
        (
            add(&add(&s, &c_residual), &dense_absolute),
            &groups.identity,
        ),
    ] {
        let actual = stabilizer(&groups.symmetric, &coefficients);
        assert_eq!(actual, *expected);
        for g in groups.symmetric.difference(expected) {
            check_non_equivariance_witness(&coefficients, *g);
        }
    }
}

#[test]
fn ts_sym_02_reynolds_identities_and_nested_raw_norms() {
    let groups = groups();
    let t = teachers(&groups);
    let ordered = [
        &groups.symmetric,
        &groups.dihedral,
        &groups.cyclic,
        &groups.identity,
    ];
    // Independent closed-form coefficient shapes at n=6. The projections
    // above actually used all group elements, not these formulas.
    assert_eq!(
        t.symmetric,
        matrix(|i, j| if i == j { ZERO } else { Q::new(1, 30) })
    );
    assert_eq!(
        t.dihedral,
        matrix(|i, j| {
            if j == (i + 1) % N || j == (i + N - 1) % N {
                Q::new(1, 12)
            } else {
                ZERO
            }
        })
    );
    assert_eq!(
        t.cyclic,
        matrix(|i, j| if j == (i + 1) % N { Q::new(1, 6) } else { ZERO })
    );

    // A non-target matrix exercises linear projection identities beyond
    // the special sparse anchor.
    let arbitrary = matrix(|i, j| Q::new((i as i128 + 1) * (j as i128 - 3), 7));
    let other = matrix(|i, j| Q::from((i + 2 * j) as i128 - 6));
    for (i, group) in ordered.iter().enumerate() {
        let projected = project(group, &arbitrary);
        assert_eq!(project(group, &projected), projected);
        assert_eq!(
            coefficients_inner(&projected, &other),
            coefficients_inner(&arbitrary, &project(group, &other))
        );
        for smaller in ordered.iter().skip(i) {
            assert_eq!(project(smaller, &projected), projected);
            assert_eq!(project(group, &project(smaller, &arbitrary)), projected);
        }
        for &g in *group {
            assert_eq!(transpose_action(g, &projected), projected);
        }
    }

    let increments = [
        t.symmetric,
        difference(&t.dihedral, &t.symmetric),
        difference(&t.cyclic, &t.dihedral),
        difference(&t.anchor, &t.cyclic),
    ];
    assert_eq!(
        increments
            .iter()
            .fold([[ZERO; N]; N], |sum, item| add(&sum, item)),
        t.anchor
    );
    let enumerated = exact_population_gram(&increments);
    let anchored_norms = [Q::new(1, 30), Q::new(1, 20), Q::new(1, 12), Q::new(5, 6)];
    for (i, row) in enumerated.iter().enumerate() {
        for (j, &moment) in row.iter().enumerate() {
            // Multiplying by n restores the squared √n anchor scale.
            assert_eq!(
                moment * Q::from(N as i128),
                if i == j { anchored_norms[i] } else { ZERO }
            );
            assert_eq!(moment, coefficients_inner(&increments[i], &increments[j]));
        }
    }
    assert_eq!(anchored_norms.into_iter().fold(ZERO, |s, q| s + q), ONE);
}

#[test]
fn ts_sym_02_primary_dense_modes_exact_population_floor() {
    let groups = groups();
    let t = teachers(&groups);
    let modes = primary_raw(&t);
    let observed_gram = exact_population_gram(&modes);
    // Unnormalized coefficients carry a factor 1/√n relative to r's
    // scale, while the dense absolute profile uses 2i-(n-1).
    let expected_powers = [Q::new(1, 180), Q::new(1, 45), Q::new(35, 3)];
    for i in 0..3 {
        for j in 0..3 {
            assert_eq!(
                observed_gram[i][j],
                if i == j { expected_powers[i] } else { ZERO }
            );
            assert_eq!(
                observed_gram[i][j],
                coefficients_inner(&modes[i], &modes[j])
            );
        }
        assert!(observed_gram[i][i].numerator > 0);
    }
    assert_eq!(project(&groups.cyclic, &t.absolute_dense), [[ZERO; N]; N]);

    let powers_cases = [
        [ONE, ZERO, ZERO],
        [ZERO, ONE, ZERO],
        [ZERO, ZERO, ONE],
        [Q::new(1, 3); 3],
        [Q::new(1, 2), Q::new(1, 3), Q::new(1, 6)],
    ];
    for (group, retained) in [
        (&groups.symmetric, [true, false, false]),
        (&groups.cyclic, [true, true, false]),
        (&groups.identity, [true, true, true]),
    ] {
        let projected = modes.map(|m| project(group, &m));
        let omitted: [Matrix; 3] = std::array::from_fn(|i| difference(&modes[i], &projected[i]));
        let omitted_gram = exact_population_gram(&omitted);

        for i in 0..3 {
            assert_eq!(
                projected[i],
                if retained[i] {
                    modes[i]
                } else {
                    [[ZERO; N]; N]
                }
            );
            for j in 0..3 {
                assert_eq!(
                    omitted_gram[i][j],
                    if i == j && !retained[i] {
                        expected_powers[i]
                    } else {
                        ZERO
                    }
                );
            }
        }
        for powers in powers_cases {
            // Normalization has algebraic square roots, but exact zero
            // cross-terms mean normalized residual energy is simply the
            // weighted sum of exact rational variance ratios.
            let exact_floor = (0..3).fold(ZERO, |sum, i| {
                sum + powers[i] * omitted_gram[i][i] / observed_gram[i][i]
            });
            assert_eq!(
                exact_floor,
                (0..3)
                    .filter(|&i| !retained[i])
                    .fold(ZERO, |s, i| s + powers[i])
            );
        }

        // Verify the actual Pythagorean risk decomposition by exhaustive
        // inputs, for a rational mixed target and a separate admissible
        // predictor that is deliberately not the optimal projection.
        let target = add(&add(&modes[0], &scale(Q::from(2), &modes[1])), &modes[2]);
        let predictor = project(group, &matrix(|i, j| Q::from((i * j) as i128 - 3)));
        let projected_target = project(group, &target);
        let error = difference(&predictor, &target);
        let reducible = difference(&predictor, &projected_target);
        let obstruction = difference(&target, &projected_target);
        let risk = exact_population_gram(&[error, reducible, obstruction]);
        assert_eq!(risk[1][2], ZERO);
        assert_eq!(risk[0][0], risk[1][1] + risk[2][2]);
    }
}

fn near(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() < 2e-12,
        "{actual:.16} != {expected:.16}"
    );
}

#[test]
fn ts_sym_02_07_algebraic_normalization_and_independent_f64_evaluator() {
    let groups = groups();
    let t = teachers(&groups);
    let mode_matrices = primary_raw(&t);
    let gram = exact_population_gram(&mode_matrices);
    let mode_scales: [f64; 3] = std::array::from_fn(|i| gram[i][i].float().sqrt().recip());
    let powers: [f64; 3] = [0.5, 1.0 / 3.0, 1.0 / 6.0];
    let amplitudes = powers.map(f64::sqrt);

    let mut inputs = Vec::with_capacity(ASSIGNMENTS);
    let mut exact_targets = Vec::with_capacity(ASSIGNMENTS);
    let mut projected_predictions: [Vec<[f64; N]>; 3] =
        std::array::from_fn(|_| Vec::with_capacity(ASSIGNMENTS));
    for bits in 0..ASSIGNMENTS {
        let (u, v) = rademacher_input(bits);
        let tokens: [[f64; 2]; N] = std::array::from_fn(|i| [u[i] as f64, v[i] as f64]);
        // This evaluator comes from group-projected rational coefficients
        // and exact norms, not from reference_modes' direct formulas.
        let raw = mode_matrices.map(|coefficients| evaluate(&coefficients, u, v));
        let exact_modes: [[f64; 3]; N] =
            std::array::from_fn(|i| std::array::from_fn(|j| raw[j][i].float() * mode_scales[j]));
        let reference = reference_modes(&tokens).unwrap();
        for (i, row) in reference.iter().enumerate() {
            for j in 0..3 {
                near(row[j], exact_modes[i][j]);
            }
        }
        let mixed: [f64; N] =
            std::array::from_fn(|i| (0..3).map(|j| amplitudes[j] * exact_modes[i][j]).sum());
        // The optimal projection onto each nested fixed-function space.
        for (k, kept) in [1, 2, 3].into_iter().enumerate() {
            projected_predictions[k].push(std::array::from_fn(|i| {
                (0..kept).map(|j| amplitudes[j] * exact_modes[i][j]).sum()
            }));
        }
        inputs.push(tokens);
        exact_targets.push(mixed);
    }

    let oracle_panel: Vec<_> = inputs
        .iter()
        .zip(&exact_targets)
        .map(|(tokens, predictions)| PanelExample {
            tokens,
            predictions,
        })
        .collect();
    let oracle_report = score_panel(&oracle_panel, powers).unwrap();
    assert_eq!(oracle_report.examples, ASSIGNMENTS);
    assert_eq!(oracle_report.token_count, N * ASSIGNMENTS);
    near(oracle_report.mse, 0.0);
    near(oracle_report.target_mean, 0.0);
    near(oracle_report.target_power, 1.0);
    near(oracle_report.target_variance, 1.0);
    near(oracle_report.prediction_variance, 1.0);
    near(oracle_report.template_residual, 0.0);

    for i in 0..3 {
        near(oracle_report.mode_inner_products[i], amplitudes[i]);
        for j in 0..3 {
            near(oracle_report.gram[i][j], if i == j { 1.0 } else { 0.0 });
        }
    }
    for (k, predictions) in projected_predictions.iter().enumerate() {
        let panel: Vec<_> = inputs
            .iter()
            .zip(predictions)
            .map(|(tokens, predictions)| PanelExample {
                tokens,
                predictions,
            })
            .collect();
        let report = score_panel(&panel, powers).unwrap();
        let floor = powers.iter().skip(k + 1).sum::<f64>();
        near(report.mse, floor);
        near(report.mode_errors.iter().sum(), floor);
        near(report.template_residual, 0.0);
    }
}

#[test]
fn ts_sym_07_candidate_integer_grid_has_the_declared_exact_moments() {
    // INQUIRY.md §6.2: sixteen odd signed codes divided by sqrt(85).
    // Only the pre-normalization integers and their second moments are used
    // here, so standardized mean and variance require no numerical square root.
    let codes: [i128; 16] = std::array::from_fn(|i| 2 * i as i128 - 15);
    assert_eq!(codes.into_iter().sum::<i128>(), 0);
    assert_eq!(
        Q::new(codes.into_iter().map(|value| value * value).sum(), 16),
        Q::from(85)
    );
    let pair_products: i128 = codes
        .into_iter()
        .flat_map(|u| codes.map(move |v| u * v))
        .sum();
    assert_eq!(Q::new(pair_products, 16 * 16), ZERO);
}

#[test]
fn revision003_exact_reverse_residual_and_population_reflection() {
    use super::{MIXED_FORWARD_REVERSE_COEFFICIENTS, reference_mixed_modes, score_mixed_panel};
    let centered = |distance| {
        matrix(|i, j| {
            if i == j {
                ZERO
            } else {
                (if j == (i + distance) % N { ONE } else { ZERO }) - Q::new(1, (N - 1) as i128)
            }
        })
    };
    let plus = centered(1);
    let minus = centered(N - 1);
    let raw = exact_population_gram(&[plus, minus]);
    assert_eq!(raw[0][0], Q::new(4, 5));
    assert_eq!(raw[1][1], raw[0][0]);
    assert_eq!(raw[0][1], Q::new(-1, 5));
    let rho = raw[0][1] / raw[0][0];
    assert_eq!(rho, Q::new(-1, 4));
    let perpendicular = difference(&minus, &scale(rho, &plus));
    let norm = exact_population_gram(&[plus, perpendicular]);
    assert_eq!(norm[0][1], ZERO);
    assert_eq!(norm[1][1], raw[0][0] * (ONE - rho * rho));
    assert_eq!(transpose_action(Permutation::reflection(0), &plus), minus);

    let scale_plus = norm[0][0].float().sqrt().recip();
    let scale_perp = norm[1][1].float().sqrt().recip();
    let r = rho.float();
    let t = (1.0 - r * r).sqrt();
    let [a, b] = MIXED_FORWARD_REVERSE_COEFFICIENTS;
    let mut inputs = Vec::new();
    let mut labels = Vec::new();
    for bits in 0..ASSIGNMENTS {
        let (u, v) = rademacher_input(bits);
        let tokens: [[f64; 2]; N] = std::array::from_fn(|i| [u[i] as f64, v[i] as f64]);
        let raw_plus = evaluate(&plus, u, v);
        let raw_perp = evaluate(&perpendicular, u, v);
        let exact_modes: [[f64; 2]; N] = std::array::from_fn(|i| {
            [
                raw_plus[i].float() * scale_plus,
                raw_perp[i].float() * scale_perp,
            ]
        });
        let actual = reference_mixed_modes(&tokens).unwrap();
        let reflected = reference_mixed_modes(&Permutation::reflection(0).act(tokens)).unwrap();
        for i in 0..N {
            near(actual[i][0], exact_modes[i][0]);
            near(actual[i][1], exact_modes[i][1]);
            let [p, q] = exact_modes[(N - i) % N];
            near(reflected[i][0], r * p + t * q);
            near(reflected[i][1], t * p - r * q);
        }
        let target: [f64; N] = exact_modes.map(|[p, q]| a * p + b * q);
        inputs.push(tokens);
        labels.push(target);
    }
    let panel: Vec<_> = inputs
        .iter()
        .zip(&labels)
        .map(|(tokens, predictions)| PanelExample {
            tokens,
            predictions,
        })
        .collect();
    let score = score_mixed_panel(&panel).unwrap();
    near(score.mse, 0.0);
    near(score.target_mean, 0.0);
    near(score.target_power, 1.0);
    near(score.target_variance, 1.0);
    let c = score.coefficients.unwrap();
    near(c[0], a);
    near(c[1], b);
    near(score.raw_inner[0], a);
    near(score.raw_inner[1], b);
    near(score.gram[0][0], 1.0);
    near(score.gram[0][1], 0.0);
    near(score.gram[1][1], 1.0);
    near(score.template_residual.unwrap(), 0.0);
    near(score.template_error.unwrap(), 0.0);
}

#[test]
fn revision003_finite_nonidentity_gram_recovers_coordinates_and_projection_residual() {
    use super::{reference_mixed_modes, score_mixed_panel};
    // Deliberately nonuniform public fixture, not a held-out set: reweight
    // v0=v1 while preserving all u sign patterns. A constant is orthogonal.
    let mut inputs = Vec::new();
    let mut outputs = Vec::new();
    let expected_coefficients = [0.2, -0.4];
    for bits in 0..ASSIGNMENTS {
        let (u, v) = rademacher_input(bits);
        let tokens: [[f64; 2]; N] = std::array::from_fn(|i| [u[i] as f64, v[i] as f64]);
        let modes = reference_mixed_modes(&tokens).unwrap();
        let prediction: [f64; N] = std::array::from_fn(|i| {
            expected_coefficients[0] * modes[i][0] + expected_coefficients[1] * modes[i][1] + 0.3
        });
        for _ in 0..if v[0] == v[1] { 2 } else { 1 } {
            inputs.push(tokens);
            outputs.push(prediction);
        }
    }
    let panel: Vec<_> = inputs
        .iter()
        .zip(&outputs)
        .map(|(tokens, predictions)| PanelExample {
            tokens,
            predictions,
        })
        .collect();
    let score = score_mixed_panel(&panel).unwrap();
    assert!(score.gram[0][1].abs() > 1e-4);
    let c = score.coefficients.unwrap();
    near(c[0], expected_coefficients[0]);
    near(c[1], expected_coefficients[1]);
    assert!((score.raw_inner[0] - c[0]).abs() > 1e-4);
    for i in 0..2 {
        near(
            score.raw_inner[i],
            score.gram[i][0] * c[0] + score.gram[i][1] * c[1],
        );
    }
    near(score.template_residual.unwrap(), 0.09);
    let delta = [c[0] - 0.6, c[1] - 0.8];
    let expected_template_error = (0..2)
        .map(|i| {
            (0..2)
                .map(|j| delta[i] * score.gram[i][j] * delta[j])
                .sum::<f64>()
        })
        .sum::<f64>();
    near(score.template_error.unwrap(), expected_template_error);
    near(
        score.mse,
        score.template_error.unwrap() + score.template_residual.unwrap(),
    );

    // Verify finite-panel candidate one-direction projection prediction,
    // not a Transformer expressibility floor.
    let rho = -1.0 / (N - 2) as f64;
    let direction = [rho, (1.0 - rho * rho).sqrt()];
    let a = [0.6, 0.8];
    let dot_g = |x: [f64; 2], y: [f64; 2]| {
        (0..2)
            .map(|i| (0..2).map(|j| x[i] * score.gram[i][j] * y[j]).sum::<f64>())
            .sum::<f64>()
    };
    let gain = dot_g(direction, a) / dot_g(direction, direction);
    let expected_loss = dot_g(a, a) - dot_g(direction, a).powi(2) / dot_g(direction, direction);
    let prediction = inputs
        .iter()
        .map(|tokens| {
            reference_mixed_modes(tokens)
                .unwrap()
                .into_iter()
                .map(|[p, q]| gain * (direction[0] * p + direction[1] * q))
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let projection_panel = inputs
        .iter()
        .zip(&prediction)
        .map(|(tokens, predictions)| PanelExample {
            tokens,
            predictions,
        })
        .collect::<Vec<_>>();
    let projected = score_mixed_panel(&projection_panel).unwrap();
    near(projected.mse, expected_loss);
    near(projected.coefficients.unwrap()[0], gain * direction[0]);
    near(projected.coefficients.unwrap()[1], gain * direction[1]);
}

#[test]
fn revision003_gram_gate_reports_finite_raw_data_without_invalid_coordinates() {
    use super::{mixed_gram_coefficients, score_mixed_panel};
    let (e, c) = mixed_gram_coefficients([[0.5, 0.0], [0.0, 1.5]], [0.3, 1.2]).unwrap();
    assert_eq!(e, [0.5, 1.5]);
    let c = c.unwrap();
    near(c[0], 0.6);
    near(c[1], 0.8);
    assert!(
        mixed_gram_coefficients([[0.499, 0.0], [0.0, 1.0]], [0.0, 0.0])
            .unwrap()
            .1
            .is_none()
    );
    assert!(
        mixed_gram_coefficients([[1.0, 0.0], [0.0, 1.501]], [0.0, 0.0])
            .unwrap()
            .1
            .is_none()
    );
    assert!(mixed_gram_coefficients([[f64::NAN, 0.0], [0.0, 1.0]], [0.0, 0.0]).is_err());
    let tokens = [[1.0, 1.0]; N];
    let predictions = [1.0; N];
    let report = score_mixed_panel(&[PanelExample {
        tokens: &tokens,
        predictions: &predictions,
    }])
    .unwrap();
    near(report.mse, 1.0);
    near(report.target_power, 0.0);
    near(report.prediction_power, 1.0);
    for v in report.gram.into_iter().flatten() {
        near(v, 0.0);
    }
    assert!(report.coefficients.is_none());
    assert!(report.template_error.is_none());
    assert!(report.template_residual.is_none());
    assert_eq!(
        score_mixed_panel(&[PanelExample {
            tokens: &tokens,
            predictions: &predictions[..N - 1]
        }])
        .unwrap_err(),
        super::OracleError::PredictionShape
    );
    let nonfinite = [f64::INFINITY; N];
    assert_eq!(
        score_mixed_panel(&[PanelExample {
            tokens: &tokens,
            predictions: &nonfinite
        }])
        .unwrap_err(),
        super::OracleError::NonFinitePrediction
    );
}

/// The population inner product for independent standardized channels is
/// the mean Frobenius inner product of ordered-pair coefficient matrices:
/// E[u_i² v_j v_k]=delta_jk. This is exact under the stated input law.
#[test]
fn revision005_unit_population_power_and_exhaustive_cyclic_stabilizer() {
    use super::{MixedTargetProfile, reference_mixed_target_for};
    const N: usize = 8;
    fn visit_permutations(
        order: &mut [usize; N],
        start: usize,
        visit: &mut impl FnMut(&[usize; N]),
    ) {
        if start == N {
            visit(order);
            return;
        }
        for j in start..N {
            order.swap(start, j);
            visit_permutations(order, start + 1, visit);
            order.swap(start, j);
        }
    }
    for profile in [MixedTargetProfile::Original, MixedTargetProfile::Novel] {
        let [a, b] = profile.coefficients();
        near(a * a + b * b, 1.);
        let rho = -1. / 6.;
        let reverse = b / (1_f64 - rho * rho).sqrt();
        let forward = a - rho * reverse;
        // h+ = u_i (v_{i+1} - mean_{j≠i} v_j) / sqrt(6/7).
        // Both marked edges are distinct, positive, and not the off
        // neighbor or diagonal weight. Thus each permitted permutation
        // preserves the directed +1 cycle, and is a rotation.
        let normalizer = (6_f64 / 7.).sqrt();
        let off = -(forward + reverse) / 7. / normalizer;
        let plus = off + forward / normalizer;
        let minus = off + reverse / normalizer;
        assert!(plus > 0. && minus > 0. && off < 0. && (plus - minus).abs() > 1e-3);
        let mut matrix = [[0.; N]; N];
        // Reconstruct the coefficients from independent oracle evaluations
        // on basis probes, then compare to the closed-form matrix.
        for j in 0..N {
            let inputs = std::array::from_fn::<_, N, _>(|k| [1., if j == k { 1. } else { 0. }]);
            let labels = reference_mixed_target_for(&inputs, profile).unwrap();
            for i in 0..N {
                matrix[i][j] = labels[i];
                let expected = match (j + N - i) % N {
                    0 => 0.,
                    1 => plus,
                    7 => minus,
                    _ => off,
                };
                near(matrix[i][j], expected);
            }
        }
        let power = matrix.iter().flatten().map(|x| x * x).sum::<f64>() / N as f64;
        near(power, 1.);
        let mut order = std::array::from_fn(|i| i);
        let mut count = 0;
        visit_permutations(&mut order, 0, &mut |p| {
            let preserves =
                (0..N).all(|i| (0..N).all(|j| (matrix[i][j] - matrix[p[i]][p[j]]).abs() < 1e-12));
            let rotation = (0..N).all(|i| p[i] == (i + p[0]) % N);
            assert_eq!(preserves, rotation);
            count += usize::from(preserves);
        });
        assert_eq!(count, N);
    }
}

#[test]
fn revision005_common_gram_and_chart_specific_error_on_same_panel() {
    use super::{
        MixedTargetProfile, reference_mixed_modes, reference_mixed_target_for,
        score_mixed_panel_for,
    };
    const N: usize = 8;
    // Deterministic public Rademacher basis moment quadrature, not
    // acquisition. A full grid evaluates the exact independent law.
    let examples = (0..1usize << (2 * N))
        .map(|bits| {
            std::array::from_fn::<_, N, _>(|i| {
                [
                    if bits & (1 << i) == 0 { -1. } else { 1. },
                    if bits & (1 << (N + i)) == 0 { -1. } else { 1. },
                ]
            })
        })
        .collect::<Vec<_>>();
    let predictions = examples
        .iter()
        .map(|tokens| {
            reference_mixed_modes(tokens)
                .unwrap()
                .iter()
                .map(|[a, b]| 0.3 * a + 0.4 * b)
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let panel = examples
        .iter()
        .zip(&predictions)
        .map(|(tokens, predictions)| PanelExample {
            tokens,
            predictions,
        })
        .collect::<Vec<_>>();
    let old = score_mixed_panel_for(&panel, MixedTargetProfile::Original).unwrap();
    let novel = score_mixed_panel_for(&panel, MixedTargetProfile::Novel).unwrap();
    assert_eq!(old.gram, novel.gram);
    assert_eq!(old.raw_inner, novel.raw_inner);
    assert_eq!(old.coefficients, novel.coefficients);
    let [a, b] = novel.coefficients.unwrap();
    assert!((a - 0.3).abs() < 1e-10 && (b - 0.4).abs() < 1e-10);
    for report in [&old, &novel] {
        assert!((report.target_power - 1.).abs() < 1e-10);
        assert!(report.template_residual.unwrap() < 1e-20);
        assert!((report.template_error.unwrap() - report.mse).abs() < 1e-10);
    }
    assert_ne!(old.mse, novel.mse);
    let more = reference_mixed_target_for(&examples[123], MixedTargetProfile::Novel).unwrap();
    assert_eq!(more.len(), N);
    // Singular finite panel remains unresolved in both profiles.
    let constant = [[1., 1.]; N];
    let zero = [0.; N];
    let bad = [PanelExample {
        tokens: &constant,
        predictions: &zero,
    }];
    for profile in [MixedTargetProfile::Original, MixedTargetProfile::Novel] {
        let report = score_mixed_panel_for(&bad, profile).unwrap();
        assert!(report.coefficients.is_none());
        assert!(report.template_error.is_none());
        assert!(report.mse.is_finite());
    }
}

#[test]
fn revision006_radial_triangle_power_coefficients_and_cyclic_stabilizer() {
    use super::{MixedTargetProfile, reference_mixed_target_for};
    const N: usize = 8;
    let [a, b] = MixedTargetProfile::Radial.coefficients();
    let original = MixedTargetProfile::Original.coefficients();
    let novel = MixedTargetProfile::Novel.coefficients();
    let scale = (2_f64 / 3.).sqrt();
    assert_eq!(b.to_bits(), original[1].to_bits());
    near(a, scale * novel[0]);
    near(b, scale * novel[1]);
    near(a * a + b * b, 2. / 3.);
    let rho = -1. / 6.;
    let reverse = b / (1_f64 - rho * rho).sqrt();
    let forward = a - rho * reverse;
    let q = (6_f64 / 7.).sqrt();
    let off = -(forward + reverse) / (7. * q);
    let plus = off + forward / q;
    let minus = off + reverse / q;
    assert!(plus > 0. && minus > 0. && off < 0. && (plus - minus).abs() > 1e-3);
    let mut matrix = [[0.; N]; N];
    for j in 0..N {
        let tokens = std::array::from_fn::<_, N, _>(|k| [1., if j == k { 1. } else { 0. }]);
        let labels = reference_mixed_target_for(&tokens, MixedTargetProfile::Radial).unwrap();
        let labels_novel = reference_mixed_target_for(&tokens, MixedTargetProfile::Novel).unwrap();
        for i in 0..N {
            matrix[i][j] = labels[i];
            near(labels[i], scale * labels_novel[i]);
            near(
                matrix[i][j],
                match (j + N - i) % N {
                    0 => 0.,
                    1 => plus,
                    7 => minus,
                    _ => off,
                },
            );
        }
    }
    // Under independent standardized channels, E[y_i²]=sum_j A_ij².
    near(
        matrix.iter().flatten().map(|x| x * x).sum::<f64>() / N as f64,
        2. / 3.,
    );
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
    let mut count = 0;
    let mut order = std::array::from_fn(|i| i);
    visit(&mut order, 0, &mut |p| {
        let preserves =
            (0..N).all(|i| (0..N).all(|j| (matrix[i][j] - matrix[p[i]][p[j]]).abs() < 1e-12));
        let rotation = (0..N).all(|i| p[i] == (i + p[0]) % N);
        assert_eq!(preserves, rotation);
        count += usize::from(preserves);
    });
    assert_eq!(count, N);
}

#[test]
fn revision006_radial_finite_gram_and_chart_specific_mse() {
    use super::{
        MixedTargetProfile, reference_mixed_modes, reference_mixed_target_for,
        score_mixed_panel_for,
    };
    const N: usize = 8;
    // A public complete Rademacher product quadrature. Its exact law gives
    // identity population Gram, not an assumption about a training panel.
    let inputs = (0..1usize << (2 * N))
        .map(|bits| {
            std::array::from_fn::<_, N, _>(|i| {
                [
                    if bits & (1 << i) == 0 { -1. } else { 1. },
                    if bits & (1 << (N + i)) == 0 { -1. } else { 1. },
                ]
            })
        })
        .collect::<Vec<_>>();
    let predictions = inputs
        .iter()
        .map(|tokens| {
            reference_mixed_modes(tokens)
                .unwrap()
                .iter()
                .map(|[a, b]| 0.3 * a + 0.4 * b)
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let panel = inputs
        .iter()
        .zip(&predictions)
        .map(|(tokens, predictions)| PanelExample {
            tokens,
            predictions,
        })
        .collect::<Vec<_>>();
    let old = score_mixed_panel_for(&panel, MixedTargetProfile::Original).unwrap();
    let novel = score_mixed_panel_for(&panel, MixedTargetProfile::Novel).unwrap();
    let radial = score_mixed_panel_for(&panel, MixedTargetProfile::Radial).unwrap();
    for report in [&old, &novel] {
        assert_eq!(report.gram, radial.gram);
        assert_eq!(report.raw_inner, radial.raw_inner);
        assert_eq!(report.coefficients, radial.coefficients);
        assert_eq!(report.template_residual, radial.template_residual);
    }
    assert!((radial.target_power - 2. / 3.).abs() < 1e-10);
    assert!((radial.target_variance - 2. / 3.).abs() < 1e-10);
    let [a, b] = MixedTargetProfile::Radial.coefficients();
    let expected = (0.3 - a).powi(2) + (0.4 - b).powi(2);
    assert!((radial.mse - expected).abs() < 1e-10);
    assert_ne!(radial.mse, old.mse);
    assert_ne!(radial.mse, novel.mse);
    // Nonidentity finite Gram must remain actual. A deterministic subset
    // with mildly unbalanced moments suffices for the algebraic identity.
    let finite = &panel[..panel.len() - 2048];
    let actual = score_mixed_panel_for(finite, MixedTargetProfile::Radial).unwrap();
    let c = actual.coefficients.expect("public supported Gram");
    // The >500k token scalar sums accumulate roundoff at about 1e-12;
    // use a separate 1e-10 numerical tolerance for this quadrature.
    assert!((c[0] - 0.3).abs() < 1e-10);
    assert!((c[1] - 0.4).abs() < 1e-10);
    assert!(actual.gram != [[1., 0.], [0., 1.]]);
    let quadratic = |v: [f64; 2]| {
        (0..2)
            .map(|i| (0..2).map(|j| v[i] * actual.gram[i][j] * v[j]).sum::<f64>())
            .sum::<f64>()
    };
    assert!((actual.target_power - quadratic([a, b])).abs() < 1e-10);
    assert!((actual.template_error.unwrap() - quadratic([c[0] - a, c[1] - b])).abs() < 1e-10);
    assert!(
        (actual.mse - actual.template_error.unwrap() - actual.template_residual.unwrap()).abs()
            < 1e-10
    );
    let zero = [[1., 1.]; N];
    let pred = [0.; N];
    let unresolved = score_mixed_panel_for(
        &[PanelExample {
            tokens: &zero,
            predictions: &pred,
        }],
        MixedTargetProfile::Radial,
    )
    .unwrap();
    assert!(unresolved.coefficients.is_none());
    assert!(unresolved.template_error.is_none());
    assert!(reference_mixed_target_for(&[[1., 1.]; 6], MixedTargetProfile::Radial).is_err());
}
