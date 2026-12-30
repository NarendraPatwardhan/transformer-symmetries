//! Matched depth calibration for interior-order acquisition with no positional features. The parent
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
    optimizer::{AdamW, AdamWConfig, Work},
};
const N: usize = 8;
const STEPS: u32 = 256;
const BATCH: usize = 16;
const METRICS: [(&str, &str, bool); 8] = [
    ("risk", "normalized-target-squared", true),
    ("invariant-amplitude", "fraction-of-teacher", false),
    ("interior-order-amplitude", "fraction-of-teacher", false),
    ("maximum-absolute-swap-response", "normalized-target", true),
    ("active-parameters", "count", true),
    ("processed-examples", "count", true),
    ("training-forward-leading-macs", "mac", true),
    ("training-backward-leading-macs", "mac", true),
];
fn setup(depth: usize, seed: u64) -> Model {
    Model::new_with_schedule(
        Config {
            sequence: 9,
            width: 16,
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
fn arm(depth: usize) -> &'static str {
    match depth {
        2 => "depth2",
        4 => "depth4",
        _ => panic!("unsupported depth"),
    }
}
fn spec(depth: usize) -> String {
    format!(
        "q3-nope-depth-calibration-v1\narm={}\ninit=12401\ntrain=12402\nstream=q3:depth:development:v1\nsteps={}\nbatch={}\n",
        arm(depth),
        STEPS,
        BATCH
    )
}
fn parse_spec(path: &str) -> usize {
    let bytes = fs::read(path).unwrap();
    for depth in [2, 4] {
        if bytes == spec(depth).as_bytes() {
            return depth;
        }
    }
    panic!("invalid native plan")
}
fn train(depth: usize) -> Vec<u8> {
    let mut model = setup(depth, 12401);
    let mut rng = Stream::named(12402, "q3:depth:development:v1");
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
    let mut processed = 0u64;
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
        processed += BATCH as u64;
    }
    let work = Work::expected(
        model.config(),
        model.attention_schedule(),
        BATCH,
        adam.step(),
    )
    .unwrap();
    assert_eq!(processed, work.processed_examples);
    let mut out = b"Q3-NOPE-DEPTH-CKPT-v1\0".to_vec();
    out.push(depth as u8);
    out.extend(STEPS.to_be_bytes());
    out.extend((model.active_parameters() as u32).to_be_bytes());
    for counter in [processed, work.forward_macs, work.backward_macs] {
        out.extend(counter.to_be_bytes());
    }
    for x in model.parameters() {
        out.extend(x.to_bits().to_be_bytes());
    }
    out
}
fn restore(depth: usize, bytes: &[u8]) -> Model {
    let b = bytes.strip_prefix(b"Q3-NOPE-DEPTH-CKPT-v1\0").unwrap();
    let mut model = setup(depth, 12401);
    assert_eq!(b[0], depth as u8);
    assert_eq!(u32::from_be_bytes(b[1..5].try_into().unwrap()), STEPS);
    let count = u32::from_be_bytes(b[5..9].try_into().unwrap()) as usize;
    assert_eq!(count, model.active_parameters());
    let work = Work::expected(model.config(), model.attention_schedule(), BATCH, STEPS).unwrap();
    for (index, expected) in [
        work.processed_examples,
        work.forward_macs,
        work.backward_macs,
    ]
    .into_iter()
    .enumerate()
    {
        let start = 9 + 8 * index;
        assert_eq!(
            u64::from_be_bytes(b[start..start + 8].try_into().unwrap()),
            expected
        );
    }
    assert_eq!(b.len(), 33 + 4 * count);
    let p = b[33..]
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
fn assignment(depth: usize) -> String {
    hex(&Sha256::digest(format!(
        "q3-nope-depth-calibration-{}",
        arm(depth)
    )))
}
fn registration(dir: &Path, protocol: &[u8], source: &[u8]) {
    let exe = fs::read(env::current_exe().unwrap()).unwrap();
    for depth in [2, 4] {
        let s = spec(depth);
        let root = dir.join(arm(depth));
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
            &assignment(depth),
            "q3-nope-depth-development-block-12401",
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
    let shallow = setup(2, 701991);
    let deep = setup(4, 701991);
    for a in shallow.tensors() {
        let b = deep.tensors().iter().find(|b| b.name == a.name).unwrap();
        assert_eq!(
            &shallow.parameters()[a.range.clone()],
            &deep.parameters()[b.range.clone()]
        );
    }
    for depth in [2, 4] {
        let mask = AttentionSupport::TerminalNope { causal: true };
        assert_eq!(mask.pairs(9), 44);
        assert!((0..9).all(|i| !mask.allows(9, i, 8)));
        assert!((0..8).all(|i| mask.allows(9, 8, i)));
        // A disjoint correctness seed and three fixed arithmetic test payloads.
        let mut m = setup(depth, 701991);
        let x = datum(0b01101101).0;
        assert_eq!(m.attention_schedule().pair_count(m.config()), 44 * depth);
        let prediction = m.predict(&x).unwrap();
        for pos in 1..8 {
            let mut changed = x;
            changed[2 * pos] = -changed[2 * pos];
            assert_eq!(&prediction[..pos], &m.predict(&changed).unwrap()[..pos]);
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
        "PASS: full-population oracle, matched named initial tensors, both depths, no future leakage, equal terminal coverage, and finite-difference coordinate from each active tensor."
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
