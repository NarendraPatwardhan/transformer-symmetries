//! Public reproduction of the six fixed training specifications and a C8 output-policy audit.
//! Public development buckets intentionally replace confidential validation panels.
use std::{
    env,
    io::{self, Write},
};
use trainer::{
    data::{Content, Dataset, Partition, Target, Teacher},
    model::{Config, Model, PositionValues, Relation},
    optimizer::{AdamWConfig, Training},
};
const N: usize = 8;
type ErrBox = Box<dyn std::error::Error>;
// Independent scalar implementation of y = sqrt(3/4) h_C + h_A/2. Target generation is not used by the evaluator.
fn reference(c: &Content, site: usize) -> f64 {
    let z = |k: usize, col: usize| (2. * c.codes()[k][col] as f64 - 15.) / 85f64.sqrt();
    let other = (0..N).filter(|k| *k != site).map(|k| z(k, 1)).sum::<f64>() / (N - 1) as f64;
    let neighbor = z((site + 1) % N, 1);
    let u = z(site, 0);
    let cyclic = u * (neighbor - other) / (1. - 1. / (N - 1) as f64).sqrt();
    let weight = (12. / (N * N - 1) as f64).sqrt() * (site as f64 - (N - 1) as f64 / 2.);
    0.75f64.sqrt() * cyclic + 0.5 * weight * u * neighbor
}
#[derive(Default, Clone, Copy)]
struct Moments {
    a: f64,
    b: f64,
    c: f64,
    p: f64,
    r0: f64,
    r1: f64,
    rt: f64,
    rows: usize,
}
impl Moments {
    fn observe(&mut self, f: [f64; N], y: [f64; N], t: f64) {
        let rf = f.iter().sum::<f64>() / N as f64;
        let ry = y.iter().sum::<f64>() / N as f64;
        for (pred, truth) in f.into_iter().zip(y) {
            let q = pred - rf;
            let h = truth - ry;
            self.rows += 1;
            self.a += q * q;
            self.b += q * h;
            self.c += (rf - ry).powi(2);
            self.p += h * h;
            self.r0 += (rf - truth).powi(2);
            self.r1 += (pred - truth).powi(2);
            self.rt += (rf + t * q - truth).powi(2);
        }
    }
    fn choice(self) -> f64 {
        if self.a > 0. {
            (self.b / self.a).clamp(0., 1.)
        } else {
            0.
        }
    }
    fn verify(self, t: f64) -> Result<(), ErrBox> {
        let norm = self.rows as f64;
        if self.rows == 0
            || [self.a, self.b, self.c, self.p, self.r0, self.r1, self.rt]
                .iter()
                .any(|q| !q.is_finite())
            || self.p <= 0.
            || self.b * self.b > self.a * self.p + 1e-8 * norm * norm
            || [(0., self.r0), (1., self.r1), (t, self.rt)]
                .into_iter()
                .any(|(s, d)| {
                    ((d - (self.c + self.p + s * s * self.a - 2. * s * self.b)) / norm).abs()
                        > 1e-10
                })
        {
            return Err("orbit decomposition / finite / Cauchy gate failed".into());
        }
        Ok(())
    }
}
// For original coordinate i, the output at destination (i+k)%n is pulled back from rotated input k.
// Full orbit and every site contribute equal weight; rows and rotations are not independent replicates.
fn panel(
    model: &Model,
    seed: u64,
    which: Partition,
    n: usize,
    t: f64,
    tag: &str,
    out: &mut impl Write,
) -> Result<Moments, ErrBox> {
    let mut ds = Dataset::new(N, which, seed)?;
    let mut stat = Moments::default();
    for index in 0..n {
        let x = loop {
            let candidate = ds.next()?;
            let bucket = candidate.partition_bucket();
            if (tag == "calibration" && (192..208).contains(&bucket))
                || (tag == "heldout" && (208..224).contains(&bucket))
            {
                break candidate;
            }
        };
        let mut f = [[0.; N]; N];
        let mut y = [[0.; N]; N];
        for k in 0..N {
            let order = (0..N).map(|j| (j + N - k) % N).collect::<Vec<_>>();
            let rot = x.permute(&order)?;
            let pred = model.predict(&rot.values())?;
            for i in 0..N {
                let j = (i + k) % N;
                f[i][k] = pred[j] as f64;
                y[i][k] = reference(&rot, j);
            }
        }
        for i in 0..N {
            stat.observe(f[i], y[i], t);
            for k in 0..N {
                writeln!(
                    out,
                    "row\t{tag}\t{index}\t{i}\t{k}\t{:016x}\t{:016x}",
                    f[i][k].to_bits(),
                    y[i][k].to_bits()
                )?;
            }
        }
    }
    stat.verify(t)?;
    let d = stat.rows as f64;
    let u = (stat.a - stat.b * stat.b / stat.p) / d;
    writeln!(
        out,
        "summary\t{tag}\t{}\t{:.15}\t{:.15}\t{:.15}\t{:.15}\t{:.15}\t{:.15}\t{:.15}\t{:.15}\t{:.15}",
        stat.rows,
        t,
        stat.a / d,
        stat.b / d,
        stat.c / d,
        stat.p / d,
        u,
        stat.r0 / d,
        stat.r1 / d,
        stat.rt / d
    )?;
    Ok(stat)
}
fn main() -> Result<(), ErrBox> {
    let args = env::args().skip(1).collect::<Vec<_>>();
    if args.len() != 3 {
        return Err(
            "usage: reproduce ZERO_BASED_BLOCK PUBLIC_CALIBRATION_SEED PUBLIC_ASSESSMENT_SEED"
                .into(),
        );
    }
    let block: usize = args[0].parse()?;
    let cal: u64 = args[1].parse()?;
    let test: u64 = args[2].parse()?;
    if block >= 6 || cal == test {
        return Err("expected block 0..5 and two distinct seeds".into());
    }
    let initialization_seed = 41201 + 10 * block as u64;
    let mut model = Model::new(
        Config {
            sequence: N,
            width: 32,
            heads: 4,
            layers: 2,
            inner: 64,
            relation: Relation::Ring,
            position_values: PositionValues::Absolute,
        },
        initialization_seed,
    )?;
    model.initialize_signed_lag_cue(1, 1.5)?;
    let mut training = Training::new_target(
        model,
        AdamWConfig {
            rate: 0.003,
            beta1: 0.9,
            beta2: 0.99,
            epsilon: 1e-8,
            decay: 0.01,
        },
        Target::Primary(Teacher {
            power: [0., 0.75, 0.25],
            lag: 1,
        }),
        initialization_seed + 1,
        32,
        128,
    )?;
    for _ in 0..128 {
        training.update()?;
    }
    let mut output = io::BufWriter::new(io::stdout().lock());
    writeln!(output, "schema\tpublic-c8-audit\tblock\t{block}")?;
    let calibration = panel(
        training.model(),
        cal,
        Partition::Development,
        64,
        1.,
        "calibration",
        &mut output,
    )?;
    let selected = calibration.choice();
    writeln!(output, "choice\t{selected:.17}")?;
    panel(
        training.model(),
        test,
        Partition::Development,
        128,
        selected,
        "heldout",
        &mut output,
    )?;
    output.flush()?;
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_projection_and_mse() {
        let mut s = Moments::default();
        let z = [-2., 1., 0., 3., 1., -1., 2., -4.];
        let f = z.map(|v| 1. + 2. * v);
        let y = z.map(|v| 2. + v);
        s.observe(f, y, 0.5);
        s.verify(0.5).unwrap();
        assert!((s.choice() - 0.5).abs() < 1e-12);
        assert!((s.rt - 8.).abs() < 1e-12);
    }
    #[test]
    fn independent_teacher_identity() {
        let x = Content::new((0..8).map(|i| [i as u8, (2 * i) as u8]).collect()).unwrap();
        let target = Teacher {
            power: [0., 0.75, 0.25],
            lag: 1,
        }
        .targets(&x)
        .unwrap();
        for i in 0..N {
            assert!((reference(&x, i) - target[i] as f64).abs() < 1e-6);
        }
    }
    #[test]
    fn zero_a_is_valid() {
        let mut m = Moments::default();
        m.observe([1.; 8], [-1., 1., -1., 1., -1., 1., -1., 1.], 0.);
        assert_eq!(m.choice(), 0.);
        m.verify(0.).unwrap();
    }
}
