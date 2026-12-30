//! Scoped posterior for the sign of a *matched total-effect contrast*, not edge existence.
//! The likelihood is explicitly exchangeable Bernoulli and the common prior is Beta(1,1).
//! This optional descriptive model neither pools endpoints nor certifies exchangeability.

fn choose(n: usize, k: usize) -> f64 {
    let mut coefficient = 1u64;
    for i in 0..k {
        coefficient = coefficient * (n - i) as u64 / (i + 1) as u64;
    }
    coefficient as f64
}

/// The exact integer-shape beta CDF is a finite binomial-tail polynomial.
/// Its floating evaluation and bisection only approximate displayed quantiles.
fn beta_cdf(x: f64, a: usize, b: usize) -> f64 {
    let degree = a + b - 1;
    (a..=degree)
        .map(|j| choose(degree, j) * x.powi(j as i32) * (1.0 - x).powi((degree - j) as i32))
        .sum()
}

fn quantile(probability: f64, a: usize, b: usize) -> f64 {
    let (mut lower, mut upper) = (0.0, 1.0);
    for _ in 0..70 {
        let midpoint = (lower + upper) / 2.0;
        if beta_cdf(midpoint, a, b) < probability {
            lower = midpoint;
        } else {
            upper = midpoint;
        }
    }
    (lower + upper) / 2.0
}

fn main() {
    // These are actual independent-unit sign counts; do not use endpoint/rotation counts.
    let sign_observations = [
        ("Q12", "selective−sham U < 0", 6, 6),
        ("Q12", "selective−sham B < 0", 6, 6),
        ("Q12", "selective−sham calibrated risk > 0", 5, 6),
        ("Q4", "native−norm-matched novel MSE at clock40 < 0", 6, 6),
        ("Q4", "native−norm-matched novel off at clock40 < 0", 3, 6),
        (
            "Q4",
            "native−norm-matched original MSE at clock40 < 0",
            4,
            6,
        ),
    ];
    assert!((beta_cdf(0.5, 1, 1) - 0.5).abs() < 1e-14);
    assert!((quantile(0.5, 4, 4) - 0.5).abs() < 1e-14);
    assert!((quantile(0.025, 7, 1).powi(7) - 0.025).abs() < 1e-14);
    println!(
        "scope\tevent\tk\tn\tposterior\tposterior_mean_exact\t95pct_equal_tail_low\t95pct_equal_tail_high\tmean_beta2_2_prior"
    );
    for (scope, event, count, units) in sign_observations {
        let a = count + 1;
        let b = units - count + 1;
        let alternative_mean = (count + 2) as f64 / (units + 4) as f64;
        println!(
            "{scope}\t{event}\t{count}\t{units}\tBeta({a},{b})\t{a}/{}\t{:.6}\t{:.6}\t{alternative_mean:.6}",
            a + b,
            quantile(0.025, a, b),
            quantile(0.975, a, b),
        );
    }
}
