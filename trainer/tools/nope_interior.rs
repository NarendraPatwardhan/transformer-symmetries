//! Calibration of order acquisition with no positional features. The parent
//! host grants and records runs. This executable has no ledger or grant API.
use sha2::{Digest, Sha256};
use std::{
    env, fs,
    io::{self, Write},
    path::Path,
};
use trainer::{
    data::Stream,
    model::{AttentionSchedule, AttentionSupport, Config, Model, PositionValues, Relation},
    optimizer::{AdamW, AdamWConfig},
};
const N: usize = 8;
const STEPS: u32 = 256;
const BATCH: usize = 16;
const METRICS: [(&str, &str, bool); 4] = [
    ("risk", "normalized-target-squared", true),
    ("invariant-amplitude", "fraction-of-teacher", false),
    ("interior-order-amplitude", "fraction-of-teacher", false),
    ("maximum-absolute-swap-response", "normalized-target", true),
];
fn setup(causal: bool, seed: u64) -> Model {
    let mask = AttentionSupport::TerminalNope { causal };
    Model::new_with_schedule(
        Config {
            sequence: 9,
            width: 16,
            heads: 2,
            layers: 2,
            inner: 32,
            relation: Relation::None,
            position_values: PositionValues::None,
        },
        seed,
        AttentionSchedule::TwoLayer([mask; 2]),
    )
    .unwrap()
}
fn datum(bits: u8) -> ([f32; 18], f64, f64) {
    let mut x = [0.; 18];
    for i in 0..N {
        x[2 * i] = if (bits >> i) & 1 == 1 { 1. } else { -1. };
    }
    x[17] = 1.; // A single terminal query; never visible as a key to any data token.
    let invariant = (0..N).map(|i| x[2 * i] as f64).sum::<f64>() / 4.;
    let order = (x[10] - x[4]) as f64 / 2.; // 1-indexed positions 6 vs 3, not endpoints.
    (x, invariant, order)
}
fn swap(x: u8) -> u8 {
    let opposite = ((x >> 2) ^ (x >> 5)) & 1;
    x ^ (opposite << 2) ^ (opposite << 5)
}
fn arm(causal: bool) -> &'static str {
    if causal { "causal" } else { "global" }
}
fn spec(causal: bool) -> String {
    format!(
        "q3-interior-calibration-v1\narm={}\ninit=11301\ntrain=11302\nstream=q3:interior:development:v1\nsteps={}\nbatch={}\n",
        arm(causal),
        STEPS,
        BATCH
    )
}
fn parse_spec(path: &str) -> bool {
    let bytes = fs::read(path).unwrap();
    for c in [false, true] {
        if bytes == spec(c).as_bytes() {
            return c;
        }
    }
    panic!("invalid native plan")
}
fn train(causal: bool) -> Vec<u8> {
    let mut model = setup(causal, 11301);
    let mut rng = Stream::named(11302, "q3:interior:development:v1");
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
    for _ in 0..STEPS {
        let mut mean = vec![0.; model.active_parameters()];
        for _ in 0..BATCH {
            let (x, i, o) = datum(rng.next_u64() as u8);
            let (_, g) = model.terminal_gradient(&x, (i + o) as f32).unwrap();
            for (sum, grad) in mean.iter_mut().zip(g) {
                *sum += grad / BATCH as f32;
            }
        }
        adam.update(&mut model, &mean).unwrap();
    }
    let mut out = b"Q3-NOPE-CKPT-v1\0".to_vec();
    out.push(causal as u8);
    out.extend(STEPS.to_be_bytes());
    out.extend((model.active_parameters() as u32).to_be_bytes());
    for x in model.parameters() {
        out.extend(x.to_bits().to_be_bytes());
    }
    out
}
fn restore(causal: bool, bytes: &[u8]) -> Model {
    let b = bytes.strip_prefix(b"Q3-NOPE-CKPT-v1\0").unwrap();
    let mut model = setup(causal, 11301);
    assert_eq!(b[0], causal as u8);
    assert_eq!(u32::from_be_bytes(b[1..5].try_into().unwrap()), STEPS);
    let count = u32::from_be_bytes(b[5..9].try_into().unwrap()) as usize;
    assert_eq!(count, model.active_parameters());
    assert_eq!(b.len(), 9 + 4 * count);
    let p = b[9..]
        .chunks_exact(4)
        .map(|w| f32::from_bits(u32::from_be_bytes(w.try_into().unwrap())))
        .collect();
    model.replace_parameters(p).unwrap();
    model
}
fn panel(model: &Model) -> Vec<u8> {
    let mut out = b"bits,prediction\n".to_vec();
    for bits in 0..=u8::MAX {
        let (x, _, _) = datum(bits);
        let prediction = model.predict(&x).unwrap()[8];
        assert!(prediction.is_finite());
        writeln!(out, "{bits},{prediction:.12e}").unwrap();
    }
    out
}
fn blob(w: &mut Vec<u8>, bytes: &[u8]) {
    w.extend((bytes.len() as u64).to_be_bytes());
    w.extend(bytes);
}
fn hex(xs: &[u8]) -> String {
    xs.iter().map(|b| format!("{b:02x}")).collect()
}
fn assignment(c: bool) -> String {
    hex(&Sha256::digest(format!(
        "q3-nope-interior-calibration-{}",
        arm(c)
    )))
}
fn registration(dir: &Path, protocol: &[u8], source: &[u8]) {
    let exe = fs::read(env::current_exe().unwrap()).unwrap();
    for c in [false, true] {
        let s = spec(c);
        let root = dir.join(arm(c));
        fs::create_dir_all(&root).unwrap();
        let mut run_plan = protocol.to_vec();
        run_plan.extend(
            format!(
                "\nsource-manifest sha256={}\nself-executable sha256={}\n",
                hex(&Sha256::digest(source)),
                hex(&Sha256::digest(&exe))
            )
            .bytes(),
        );
        run_plan.extend(s.bytes());
        let mut w = b"CAR-DOMAIN-PLAN-v1\0".to_vec();
        for name in [
            "transformer-symmetry",
            &assignment(c),
            "q3-nope-interior-development-block-11301",
        ] {
            blob(&mut w, name.as_bytes());
        }
        w.push(1);
        blob(&mut w, s.as_bytes());
        blob(&mut w, &run_plan);
        blob(&mut w, &exe);
        blob(&mut w, &exe);
        w.extend((METRICS.len() as u64).to_be_bytes());
        for (n, u, k) in METRICS {
            blob(&mut w, n.as_bytes());
            blob(&mut w, u.as_bytes());
            w.push(k as u8);
        }
        w.extend(1u64.to_be_bytes());
        w.extend(STEPS.to_be_bytes());
        fs::write(root.join("spec"), s).unwrap();
        fs::write(root.join("plan.packet"), w).unwrap();
    }
}
fn sanity() {
    let mut gram = [0.; 3];
    for b in 0..=255 {
        let (x, i, o) = datum(b);
        let (y, j, p) = datum(swap(b));
        assert_eq!(i, j);
        assert_eq!(o, -p);
        assert_eq!(x[0], y[0]);
        assert_eq!(x[14], y[14]);
        gram[0] += i * i / 256.;
        gram[1] += o * o / 256.;
        gram[2] += i * o / 256.;
    }
    assert_eq!(gram, [0.5, 0.5, 0.]);
    for causal in [false, true] {
        let mask = AttentionSupport::TerminalNope { causal };
        assert_eq!(mask.pairs(9), if causal { 44 } else { 72 });
        assert!((0..9).all(|i| !mask.allows(9, i, 8)));
        assert!((0..8).all(|i| mask.allows(9, 8, i)));
        // A disjoint correctness seed and three fixed arithmetic test payloads.
        let mut m = setup(causal, 701991);
        let x = datum(0b01101101).0;
        let y = datum(swap(0b01101101)).0;
        if !causal {
            assert!((m.predict(&x).unwrap()[8] - m.predict(&y).unwrap()[8]).abs() < 2e-5);
        } else {
            let a = m.predict(&x).unwrap();
            let mut z = x;
            z[8] = -z[8];
            assert_eq!(&a[..4], &m.predict(&z).unwrap()[..4]);
        }
        let (_, g) = m.terminal_gradient(&x, 0.37).unwrap();
        let old = m.parameters().to_vec();
        for tensor in m.tensors().to_vec() {
            if tensor.range.is_empty() {
                continue;
            }
            let j = tensor
                .range
                .clone()
                .max_by(|a, b| g[*a].abs().total_cmp(&g[*b].abs()))
                .unwrap();
            let eps = 0.0005;
            let mut p = old.clone();
            p[j] += eps;
            m.replace_parameters(p).unwrap();
            let a = (m.predict(&x).unwrap()[8] - 0.37).powi(2);
            let mut p = old.clone();
            p[j] -= eps;
            m.replace_parameters(p).unwrap();
            let b = (m.predict(&x).unwrap()[8] - 0.37).powi(2);
            let numerical = (a - b) / (2. * eps);
            assert!(
                (g[j] - numerical).abs() < 0.015 + 0.03 * g[j].abs(),
                "gradient {:?}, {} vs {}",
                tensor.name,
                g[j],
                numerical
            );
            m.replace_parameters(old.clone()).unwrap();
        }
    }
    println!(
        "PASS: exact full-population floor, swap, terminal access, prefix causality, global exchangeability and every active tensor finite differences under both masks."
    );
}
fn main() {
    let a: Vec<_> = env::args().collect();
    match a.get(1).map(String::as_str) {
        Some("check") if a.len() == 2 => sanity(),
        Some("register") if a.len() == 5 => registration(
            Path::new(&a[2]),
            &fs::read(&a[3]).unwrap(),
            &fs::read(&a[4]).unwrap(),
        ),
        Some("train") if a.len() == 3 => io::stdout().write_all(&train(parse_spec(&a[2]))).unwrap(),
        Some("evaluate") if a.len() == 4 => io::stdout()
            .write_all(&panel(&restore(
                parse_spec(&a[2]),
                &fs::read(&a[3]).unwrap(),
            )))
            .unwrap(),
        _ => panic!(
            "expected check, register DIR PROTOCOL SOURCE_MANIFEST, train SPEC, or evaluate SPEC CHECKPOINT"
        ),
    }
}
