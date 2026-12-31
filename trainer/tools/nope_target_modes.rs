//! Matched-depth × orthogonal interior target modes. All owner authority,
//! evidence custody and independent scoring are external to this executable.
use sha2::{Digest, Sha256};
use std::{
    env, fs,
    io::{self, Write},
};
use trainer::{
    data::Stream,
    model::{AttentionSchedule, Config, Model, PositionValues, Relation},
    optimizer::{AdamW, AdamWConfig, Work},
};
const WIDTH: usize = 16;
const CLOCKS: [u32; 4] = [0, 32, 128, 256];
const BATCH: usize = 16;
const RAMP: [i32; 8] = [0, -5, -3, -1, 1, 3, 5, 0];
const RESIDUAL: [i32; 8] = [0, 15, -26, 3, -3, 26, -15, 0];
const TRAIN_MAGIC: &[u8] = b"Q3-TARGET-MODES-CHECKPOINTS-v1\0";
const EVAL_MAGIC: &[u8] = b"Q3-TARGET-MODES-EVAL-v1\0";
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Teacher {
    Ramp,
    Residual,
}
impl Teacher {
    fn name(self) -> &'static str {
        match self {
            Self::Ramp => "ramp",
            Self::Residual => "residual",
        }
    }
    fn index(self) -> usize {
        match self {
            Self::Ramp => 1,
            Self::Residual => 2,
        }
    }
}
fn digest(x: &[u8]) -> [u8; 32] {
    Sha256::digest(x).into()
}
fn hex(xs: &[u8]) -> String {
    xs.iter().map(|b| format!("{b:02x}")).collect()
}
#[derive(Clone)]
struct Spec {
    slot: usize,
    block: usize,
    depth: usize,
    teacher: Teacher,
    seed_commitment: String,
    raw: Vec<u8>,
}
impl Spec {
    fn parse(path: &str) -> Self {
        let raw = fs::read(path).unwrap();
        let line = std::str::from_utf8(&raw)
            .unwrap()
            .lines()
            .collect::<Vec<_>>();
        assert_eq!(line.len(), 6);
        assert_eq!(line[0], "Q3-TARGET-MODES-SPEC-v1");
        let slot = line[1]
            .strip_prefix("slot=")
            .unwrap()
            .parse::<usize>()
            .unwrap();
        let block = line[2]
            .strip_prefix("block=")
            .unwrap()
            .parse::<usize>()
            .unwrap();
        let depth = line[3]
            .strip_prefix("depth=")
            .unwrap()
            .parse::<usize>()
            .unwrap();
        let teacher = [Teacher::Ramp, Teacher::Residual]
            .into_iter()
            .find(|&m| line[4] == format!("teacher={}", m.name()))
            .unwrap();
        let commitment = line[5].strip_prefix("seed-sha256=").unwrap();
        assert!(
            slot < 16
                && block == slot / 4
                && depth == 2 + 2 * ((slot % 4) / 2)
                && teacher.index() == 1 + slot % 2
        );
        assert!(
            commitment.len() == 64
                && commitment
                    .as_bytes()
                    .iter()
                    .all(|c| c.is_ascii_digit() || matches!(c, b'a'..=b'f'))
        );
        assert_eq!(raw,format!("Q3-TARGET-MODES-SPEC-v1\nslot={slot}\nblock={block}\ndepth={depth}\nteacher={}\nseed-sha256={commitment}\n",teacher.name()).into_bytes());
        let seed_commitment = commitment.to_owned();
        Self {
            slot,
            block,
            depth,
            teacher,
            seed_commitment,
            raw,
        }
    }
    fn seeds(&self, path: &str) -> (u64, u64) {
        let raw = fs::read(path).unwrap();
        assert_eq!(hex(&digest(&raw)), self.seed_commitment);
        let text = std::str::from_utf8(&raw).unwrap();
        let l = text.lines().collect::<Vec<_>>();
        assert_eq!(l.len(), 3);
        assert_eq!(l[0], "Q3-TARGET-MODES-SEEDS-v1");
        let a = l[1].parse::<u64>().unwrap();
        let b = l[2].parse::<u64>().unwrap();
        assert_ne!(a, b);
        assert_eq!(text, format!("Q3-TARGET-MODES-SEEDS-v1\n{a}\n{b}\n"));
        (a, b)
    }
}
fn setup(depth: usize, seed: u64) -> Model {
    Model::new_with_schedule(
        Config {
            sequence: 9,
            width: WIDTH,
            heads: 2,
            layers: depth,
            inner: 32,
            relation: Relation::None,
            position_values: PositionValues::None,
        },
        seed,
        AttentionSchedule::RepeatedTerminalNope,
    )
    .unwrap()
}
fn datum(bits: u8) -> ([f32; 18], [f64; 3]) {
    let mut x = [0.; 18];
    x[17] = 1.;
    let mut sum = 0;
    let mut ramp = 0;
    let mut residual = 0;
    for j in 0..8 {
        let sign = if bits & (1 << j) != 0 { 1 } else { -1 };
        x[2 * j] = sign as f32;
        sum += sign;
        ramp += sign * RAMP[j];
        residual += sign * RESIDUAL[j];
    }
    (
        x,
        [
            sum as f64 / 4.,
            ramp as f64 / 140f64.sqrt(),
            residual as f64 / 3640f64.sqrt(),
        ],
    )
}
fn reversed_interior(bits: u8) -> u8 {
    let mut result = bits & 129;
    for i in 1..=6 {
        if bits & (1 << i) != 0 {
            result |= 1 << (7 - i)
        }
    }
    result
}
fn canonical(bits: u8) -> u8 {
    let r = reversed_interior(bits);
    [bits, !bits, r, !r].into_iter().min().unwrap()
}
fn calibration(bits: u8) -> bool {
    matches!(canonical(bits) % 4, 0 | 3)
}
fn named_identity(model: &Model, common_only: bool) -> [u8; 32] {
    let mut hash = Sha256::new();
    for t in model.tensors() {
        if common_only && (t.name.starts_with("block/2/") || t.name.starts_with("block/3/")) {
            continue;
        }
        hash.update((t.name.len() as u64).to_be_bytes());
        hash.update(t.name.as_bytes());
        for x in &model.parameters()[t.range.clone()] {
            hash.update(x.to_bits().to_be_bytes());
        }
    }
    hash.finalize().into()
}
fn write_clock(out: &mut Vec<u8>, model: &Model, clock: u32, stream: &Sha256) {
    let w = Work::expected(model.config(), model.attention_schedule(), BATCH, clock).unwrap();
    out.extend(clock.to_be_bytes());
    out.extend(stream.clone().finalize());
    for v in [w.processed_examples, w.forward_macs, w.backward_macs] {
        out.extend(v.to_be_bytes());
    }
    for x in model.parameters() {
        out.extend(x.to_bits().to_be_bytes())
    }
}
fn train(spec: &Spec, seeds: (u64, u64)) -> Vec<u8> {
    let mut model = setup(spec.depth, seeds.0);
    let mut out = TRAIN_MAGIC.to_vec();
    out.extend(digest(&spec.raw));
    out.extend(named_identity(&model, false));
    out.extend(named_identity(&model, true));
    out.extend((spec.slot as u32).to_be_bytes());
    out.extend((model.active_parameters() as u32).to_be_bytes());
    out.extend((CLOCKS.len() as u32).to_be_bytes());
    let mut rng = Stream::named(seeds.1, "q3:target-modes-discovery:v1");
    let mut stream = Sha256::new();
    let mut adam = AdamW::new(
        &model,
        AdamWConfig {
            rate: 0.003,
            beta1: 0.9,
            beta2: 0.99,
            epsilon: 1e-8,
            decay: 0.01,
        },
    )
    .unwrap();
    write_clock(&mut out, &model, 0, &stream);
    for step in 1..=256 {
        let mut average = vec![0.; model.active_parameters()];
        for _ in 0..BATCH {
            let bits = rng.next_u64() as u8;
            stream.update([bits]);
            let (x, m) = datum(bits);
            let (_, g) = model
                .terminal_gradient(&x, (m[0] + m[spec.teacher.index()]) as f32)
                .unwrap();
            for (a, b) in average.iter_mut().zip(g) {
                *a += b / BATCH as f32
            }
        }
        adam.update(&mut model, &average).unwrap();
        assert_eq!(adam.step(), step);
        if CLOCKS.contains(&step) {
            write_clock(&mut out, &model, step, &stream)
        }
    }
    out
}
// Exact row framing allows the independent verifier and derived studies to
// bind each actual immutable weight checkpoint rather than a guessed clock.
fn evaluate(spec: &Spec, seeds: (u64, u64), raw: &[u8]) -> Vec<u8> {
    let b = raw.strip_prefix(TRAIN_MAGIC).unwrap();
    let mut model = setup(spec.depth, seeds.0);
    assert_eq!(&b[..32], digest(&spec.raw).as_slice());
    assert_eq!(&b[32..64], named_identity(&model, false).as_slice());
    assert_eq!(&b[64..96], named_identity(&model, true).as_slice());
    let u32bytes = |x: &[u8]| u32::from_be_bytes(x.try_into().unwrap());
    let count = model.active_parameters();
    assert_eq!(u32bytes(&b[96..100]), spec.slot as u32);
    assert_eq!(u32bytes(&b[100..104]) as usize, count);
    assert_eq!(u32bytes(&b[104..108]) as usize, CLOCKS.len());
    let row_size = 60 + 4 * count;
    assert_eq!(b.len(), 108 + row_size * CLOCKS.len());
    let mut rng = Stream::named(seeds.1, "q3:target-modes-discovery:v1");
    let mut stream = Sha256::new();
    let mut previous = 0;
    let mut out = EVAL_MAGIC.to_vec();
    out.extend(digest(&spec.raw));
    out.extend((spec.slot as u32).to_be_bytes());
    out.extend((spec.block as u32).to_be_bytes());
    out.extend((count as u32).to_be_bytes());
    out.extend((CLOCKS.len() as u32).to_be_bytes());
    for (index, clock) in CLOCKS.into_iter().enumerate() {
        let row = &b[108 + row_size * index..108 + row_size * (index + 1)];
        assert_eq!(u32bytes(&row[..4]), clock);
        for _ in 0..(clock - previous) as usize * BATCH {
            stream.update([rng.next_u64() as u8]);
        }
        previous = clock;
        assert_eq!(&row[4..36], stream.clone().finalize().as_slice());
        let work =
            Work::expected(model.config(), model.attention_schedule(), BATCH, clock).unwrap();
        for (i, q) in [
            work.processed_examples,
            work.forward_macs,
            work.backward_macs,
        ]
        .into_iter()
        .enumerate()
        {
            assert_eq!(
                u64::from_be_bytes(row[36 + 8 * i..44 + 8 * i].try_into().unwrap()),
                q
            )
        }
        model
            .replace_parameters(
                row[60..]
                    .chunks_exact(4)
                    .map(|p| f32::from_bits(u32bytes(p)))
                    .collect(),
            )
            .unwrap();
        out.extend(clock.to_be_bytes());
        out.extend(digest(row));
        let mut mode_gradients = [vec![0f64; count], vec![0f64; count], vec![0f64; count]];
        let norm = [0.5625f64.sqrt(), 0.5f64.sqrt(), 0.5f64.sqrt()];
        let mut cal_count = 0;
        for bits in 0..=u8::MAX {
            let (input, mode) = datum(bits);
            let is_cal = calibration(bits);
            let (prediction, features, vjp) =
                model.terminal_features_and_vjp(&input, is_cal).unwrap();
            assert!(prediction.is_finite() && features.len() == WIDTH);
            out.extend(prediction.to_bits().to_be_bytes());
            for f in features {
                assert!(f.is_finite());
                out.extend(f.to_bits().to_be_bytes());
            }
            if let Some(gradient) = vjp {
                assert!(is_cal && gradient.len() == count);
                cal_count += 1;
                for mode_index in 0..3 {
                    let coefficient = mode[mode_index] / norm[mode_index] / 128.;
                    for (target, g) in mode_gradients[mode_index].iter_mut().zip(&gradient) {
                        *target += coefficient * (*g as f64);
                    }
                }
            }
        }
        assert_eq!(cal_count, 128);
        for g in mode_gradients {
            for x in g {
                assert!(x.is_finite());
                out.extend(x.to_bits().to_be_bytes());
            }
        }
    }
    out
}
fn check() {
    let mut grams = [[[0.; 3]; 3]; 3];
    let mut counts = [0; 3];
    for bits in 0..=u8::MAX {
        let (_, m) = datum(bits);
        let reversed = datum(reversed_interior(bits)).1;
        assert!(
            (m[0] - reversed[0]).abs() < 1e-15
                && (m[1] + reversed[1]).abs() < 1e-15
                && (m[2] + reversed[2]).abs() < 1e-15
        );
        assert_eq!(calibration(bits), calibration(!bits));
        assert_eq!(calibration(bits), calibration(reversed_interior(bits)));
        for k in [0, if calibration(bits) { 1 } else { 2 }] {
            counts[k] += 1;
            for i in 0..3 {
                for j in 0..3 {
                    grams[k][i][j] += m[i] * m[j];
                }
            }
        }
    }
    assert_eq!(counts, [256, 128, 128]);
    for k in 0..3 {
        for i in 0..3 {
            for j in 0..3 {
                let expected = if i != j {
                    0.
                } else if i != 0 || k == 0 {
                    0.5
                } else if k == 1 {
                    0.5625
                } else {
                    0.4375
                };
                assert!((grams[k][i][j] / counts[k] as f64 - expected).abs() < 1e-12);
            }
        }
    }
    let seed = 711109;
    let shallow = setup(2, seed);
    let deep = setup(4, seed);
    assert_eq!(named_identity(&shallow, true), named_identity(&deep, true));
    for depth in [2, 4] {
        let mut model = setup(depth, seed);
        let x = datum(0b01101101).0;
        let (prediction, features, gradient) = model.terminal_features_and_vjp(&x, true).unwrap();
        let g = gradient.unwrap();
        assert_eq!(
            prediction.to_bits(),
            model.predict(&x).unwrap()[8].to_bits()
        );
        let original = model.parameters().to_vec();
        assert_eq!(features.len(), WIDTH);
        // Unit-cotangent derivative, not loss-gradient approximation; check every active named tensor.
        for tensor in model.tensors().to_vec() {
            if tensor.range.is_empty() {
                continue;
            }
            let index = tensor
                .range
                .clone()
                .max_by(|a, b| g[*a].abs().total_cmp(&g[*b].abs()))
                .unwrap();
            let eps = 0.0005;
            let mut p = original.clone();
            p[index] += eps;
            model.replace_parameters(p).unwrap();
            let plus = model.predict(&x).unwrap()[8];
            let mut p = original.clone();
            p[index] -= eps;
            model.replace_parameters(p).unwrap();
            let minus = model.predict(&x).unwrap()[8];
            assert!(
                (g[index] - (plus - minus) / (2. * eps)).abs() < 0.015 + 0.03 * g[index].abs(),
                "{} {} {}",
                depth,
                tensor.name,
                index
            );
            model.replace_parameters(original.clone()).unwrap();
        }
    }
    println!(
        "PASS: full and grouped exact mode Gram, symmetry and endpoint exclusion, matched shared init, actual own-mode features and unit terminal VJP finite difference per active tensor at both depths."
    );
}
fn main() {
    let a = env::args().collect::<Vec<_>>();
    match a.get(1).map(String::as_str) {
        Some("check") if a.len() == 2 => check(),
        Some("train") if a.len() == 4 => {
            let s = Spec::parse(&a[2]);
            let seed = s.seeds(&a[3]);
            io::stdout().write_all(&train(&s, seed)).unwrap();
        }
        Some("evaluate") if a.len() == 5 => {
            let s = Spec::parse(&a[2]);
            let seed = s.seeds(&a[3]);
            io::stdout()
                .write_all(&evaluate(&s, seed, &fs::read(&a[4]).unwrap()))
                .unwrap();
        }
        _ => panic!("expected check, train SPEC SEEDS or evaluate SPEC SEEDS CHECKPOINTS"),
    }
}
