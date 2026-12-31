//! One matched depth × fixed anchor mechanism study. The native worker owns
//! the numerical computation only; the independently reviewed owner owns
//! all admission, one-use authority, caps and custody.
use sha2::{Digest, Sha256};
use std::{
    env, fs,
    io::{self, Write},
};
use trainer::{
    data::Stream,
    model::{
        AttentionSchedule, AttentionSupport, Config, Model, PositionValues, PrefixAnchorMode,
        Relation,
    },
    optimizer::{AdamW, AdamWConfig, Work},
};
const STEPS: u32 = 256;
const BATCH: usize = 16;
const WIDTH: usize = 16;
const MODES: [PrefixAnchorMode; 3] = [
    PrefixAnchorMode::Withheld,
    PrefixAnchorMode::Single,
    PrefixAnchorMode::EqualProportion,
];
const MAGIC: &[u8] = b"Q3-ANCHOR-CHECKPOINT-v1\0";
fn digest(x: &[u8]) -> [u8; 32] {
    Sha256::digest(x).into()
}
fn hex(xs: &[u8]) -> String {
    xs.iter().map(|b| format!("{b:02x}")).collect()
}
fn mode_name(mode: PrefixAnchorMode) -> &'static str {
    match mode {
        PrefixAnchorMode::Withheld => "withheld",
        PrefixAnchorMode::Single => "single",
        PrefixAnchorMode::EqualProportion => "compensated",
    }
}
fn mode_index(mode: PrefixAnchorMode) -> u8 {
    MODES.iter().position(|&x| x == mode).unwrap() as u8
}
#[derive(Clone, Debug)]
struct Spec {
    slot: usize,
    block: usize,
    depth: usize,
    mode: PrefixAnchorMode,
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
        assert_eq!(line[0], "Q3-ANCHOR-SPEC-v1");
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
        let mode = MODES
            .into_iter()
            .find(|&m| line[4] == format!("anchor={}", mode_name(m)))
            .unwrap();
        let commitment = line[5].strip_prefix("seed-sha256=").unwrap();
        assert!(
            slot < 24
                && block == slot / 6
                && depth == 2 + 2 * ((slot % 6) / 3)
                && mode_index(mode) as usize == slot % 3
        );
        assert!(
            commitment.len() == 64
                && commitment
                    .as_bytes()
                    .iter()
                    .all(|c| c.is_ascii_digit() || matches!(c, b'a'..=b'f'))
        );
        assert_eq!(raw,format!("Q3-ANCHOR-SPEC-v1\nslot={slot}\nblock={block}\ndepth={depth}\nanchor={}\nseed-sha256={commitment}\n",mode_name(mode)).into_bytes());
        let seed_commitment = commitment.to_owned();
        Self {
            slot,
            block,
            depth,
            mode,
            seed_commitment,
            raw,
        }
    }
    fn seeds(&self, path: &str) -> (u64, u64) {
        let raw = fs::read(path).unwrap();
        assert_eq!(hex(&digest(&raw)), self.seed_commitment);
        let text = std::str::from_utf8(&raw).unwrap();
        let lines = text.lines().collect::<Vec<_>>();
        assert_eq!(lines.len(), 3);
        assert_eq!(lines[0], "Q3-ANCHOR-SEEDS-v1");
        let initialization = lines[1].parse::<u64>().unwrap();
        let training = lines[2].parse::<u64>().unwrap();
        assert_ne!(initialization, training);
        assert_eq!(
            text,
            format!("Q3-ANCHOR-SEEDS-v1\n{initialization}\n{training}\n")
        );
        (initialization, training)
    }
}
fn setup(depth: usize, mode: PrefixAnchorMode, seed: u64) -> Model {
    Model::new_with_schedule(
        Config {
            sequence: 10,
            width: WIDTH,
            heads: 2,
            layers: depth,
            inner: 32,
            relation: Relation::None,
            position_values: PositionValues::None,
        },
        seed,
        AttentionSchedule::RepeatedAnchoredPrefix(mode),
    )
    .unwrap()
}
fn datum(bits: u8) -> ([f32; 20], f64, f64) {
    let mut x = [0.; 20];
    x[1] = -1.;
    x[19] = 1.;
    for i in 0..8 {
        x[2 * (i + 1)] = if bits & (1 << i) != 0 { 1. } else { -1. }
    }
    let invariant = (1..9).map(|i| x[2 * i] as f64).sum::<f64>() / 4.;
    let order = (x[12] - x[6]) as f64 / 2.;
    (x, invariant, order)
}
fn named_initial_identity(model: &Model, common_only: bool) -> [u8; 32] {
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
fn train(spec: &Spec, seeds: (u64, u64)) -> Vec<u8> {
    let mut model = setup(spec.depth, spec.mode, seeds.0);
    let initialization = named_initial_identity(&model, false);
    let common_initial = named_initial_identity(&model, true);
    let mut rng = Stream::named(seeds.1, "q3:anchor-discovery:v1");
    let mut stream = Sha256::new();
    let mut adam = AdamW::new(
        &model,
        AdamWConfig {
            rate: 0.003_f32,
            beta1: 0.9_f32,
            beta2: 0.99_f32,
            epsilon: 1e-8,
            decay: 0.01_f32,
        },
    )
    .unwrap();
    let mut processed = 0u64;
    for _ in 0..STEPS {
        let mut average = vec![0.; model.active_parameters()];
        for _ in 0..BATCH {
            let bits = rng.next_u64() as u8;
            stream.update([bits]);
            let (x, i, o) = datum(bits);
            let (_, gradient) = model.terminal_gradient(&x, (i + o) as f32).unwrap();
            for (sum, g) in average.iter_mut().zip(gradient) {
                *sum += g / BATCH as f32;
            }
        }
        adam.update(&mut model, &average).unwrap();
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
    let mut checkpoint = MAGIC.to_vec();
    checkpoint.extend(digest(&spec.raw));
    checkpoint.extend(initialization);
    checkpoint.extend(common_initial);
    checkpoint.extend(stream.finalize());
    checkpoint.extend((spec.slot as u32).to_be_bytes());
    checkpoint.extend(STEPS.to_be_bytes());
    checkpoint.extend((model.active_parameters() as u32).to_be_bytes());
    for count in [processed, work.forward_macs, work.backward_macs] {
        checkpoint.extend(count.to_be_bytes());
    }
    for weight in model.parameters() {
        checkpoint.extend(weight.to_bits().to_be_bytes());
    }
    checkpoint
}
fn restore(spec: &Spec, seeds: (u64, u64), raw: &[u8]) -> Model {
    let header = raw.strip_prefix(MAGIC).unwrap();
    let mut model = setup(spec.depth, spec.mode, seeds.0);
    assert_eq!(&header[..32], digest(&spec.raw).as_slice());
    assert_eq!(
        &header[32..64],
        named_initial_identity(&model, false).as_slice()
    );
    assert_eq!(
        &header[64..96],
        named_initial_identity(&model, true).as_slice()
    );
    let mut rng = Stream::named(seeds.1, "q3:anchor-discovery:v1");
    let mut stream = Sha256::new();
    for _ in 0..STEPS as usize * BATCH {
        stream.update([rng.next_u64() as u8]);
    }
    assert_eq!(&header[96..128], stream.finalize().as_slice());
    let u32at = |start: usize| u32::from_be_bytes(header[start..start + 4].try_into().unwrap());
    let u64at = |start: usize| u64::from_be_bytes(header[start..start + 8].try_into().unwrap());
    assert_eq!(u32at(128), spec.slot as u32);
    assert_eq!(u32at(132), STEPS);
    assert_eq!(u32at(136) as usize, model.active_parameters());
    let work = Work::expected(model.config(), model.attention_schedule(), BATCH, STEPS).unwrap();
    assert_eq!(
        [u64at(140), u64at(148), u64at(156)],
        [
            work.processed_examples,
            work.forward_macs,
            work.backward_macs
        ]
    );
    assert_eq!(header.len(), 164 + 4 * model.active_parameters());
    let weights = header[164..]
        .chunks_exact(4)
        .map(|b| f32::from_bits(u32::from_be_bytes(b.try_into().unwrap())))
        .collect();
    model.replace_parameters(weights).unwrap();
    model
}
fn evaluate(spec: &Spec, model: &Model) -> Vec<u8> {
    let mut out = Vec::new();
    writeln!(
        out,
        "schema\tq3-anchor-v1\t{}\t{}\t{}",
        spec.slot,
        spec.block,
        hex(&digest(&spec.raw))
    )
    .unwrap();
    for mode in MODES {
        for bits in 0..=u8::MAX {
            let input = datum(bits).0;
            let (prediction, masses, features) =
                model.evaluate_anchor_mode(&input, mode, false).unwrap();
            assert!(prediction.is_finite() && masses.is_empty() && features.is_empty());
            writeln!(
                out,
                "row\t{}\t{bits}\t{:08x}",
                mode_name(mode),
                prediction.to_bits()
            )
            .unwrap();
        }
        for bits in [0u8, 255] {
            let input = datum(bits).0;
            let (_, masses, features) = model.evaluate_anchor_mode(&input, mode, true).unwrap();
            assert_eq!(masses.len(), 16);
            assert_eq!(features.len(), 8 * WIDTH);
            assert!(masses.iter().chain(&features).all(|x| x.is_finite()));
            for (i, p) in masses.into_iter().enumerate() {
                writeln!(
                    out,
                    "mass\t{}\t{bits}\t{i}\t{:08x}",
                    mode_name(mode),
                    p.to_bits()
                )
                .unwrap();
            }
            for (i, f) in features.into_iter().enumerate() {
                writeln!(
                    out,
                    "feature\t{}\t{bits}\t{i}\t{:08x}",
                    mode_name(mode),
                    f.to_bits()
                )
                .unwrap();
            }
        }
    }
    out
}
fn correctness() {
    // Disjoint, fixed correctness seed. No experimental training or owner seeds.
    let seed = 707101;
    let mut target_moments = [0.; 3];
    for bits in 0..=u8::MAX {
        let (x, i, o) = datum(bits);
        let b = if ((bits >> 2) ^ (bits >> 5)) & 1 != 0 {
            bits ^ 36
        } else {
            bits
        };
        let (z, j, p) = datum(b);
        assert_eq!(i, j);
        assert_eq!(o, -p);
        assert_eq!(x[2], z[2]);
        assert_eq!(x[16], z[16]);
        target_moments[0] += i * i / 256.;
        target_moments[1] += o * o / 256.;
        target_moments[2] += i * o / 256.;
    }
    assert_eq!(target_moments, [0.5, 0.5, 0.]);
    let baseline = setup(2, MODES[0], seed);
    for depth in [2, 4] {
        for mode in MODES {
            let mask = AttentionSupport::AnchoredPrefix { mode };
            assert_eq!(mask.pairs(10), if mode == MODES[0] { 45 } else { 53 });
            for i in 0..10 {
                assert!(!mask.allows(10, i, 9));
                assert_eq!(mask.allows(10, 9, i), (1..9).contains(&i));
            }
            let mut model = setup(depth, mode, seed);
            assert_eq!(
                named_initial_identity(&model, true),
                named_initial_identity(&baseline, true)
            );
            let x = datum(0b01101101).0;
            let predictions = model.predict(&x).unwrap();
            for site in 1..9 {
                let mut changed = x;
                changed[2 * site] = -changed[2 * site];
                assert_eq!(
                    &predictions[..site],
                    &model.predict(&changed).unwrap()[..site]
                );
            }
            assert_eq!(
                predictions[9].to_bits(),
                model
                    .evaluate_anchor_mode(&x, mode, false)
                    .unwrap()
                    .0
                    .to_bits()
            );
            for bits in [0u8, 255] {
                for eval in MODES {
                    let (_, mass, features) = model
                        .evaluate_anchor_mode(&datum(bits).0, eval, true)
                        .unwrap();
                    for row in mass.chunks_exact(8) {
                        if eval == MODES[0] {
                            assert!(row.iter().all(|&x| x == 0.));
                        }
                        if eval == MODES[1] {
                            assert!(row.windows(2).all(|w| w[0] > w[1]));
                        }
                        if eval == MODES[2] {
                            assert!(row.iter().all(|&x| (x - row[0]).abs() < 2e-6));
                        }
                    }
                    if eval != MODES[1] {
                        for row in features.chunks_exact(WIDTH) {
                            for (a, b) in row.iter().zip(&features[..WIDTH]) {
                                assert!((a - b).abs() < 2e-5);
                            }
                        }
                    }
                }
            }
            let (_, g) = model.terminal_gradient(&x, 0.37).unwrap();
            let previous = model.parameters().to_vec();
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
                let mut p = previous.clone();
                p[index] += eps;
                model.replace_parameters(p).unwrap();
                let plus = (model.predict(&x).unwrap()[9] - 0.37).powi(2);
                let mut p = previous.clone();
                p[index] -= eps;
                model.replace_parameters(p).unwrap();
                let minus = (model.predict(&x).unwrap()[9] - 0.37).powi(2);
                assert!(
                    (g[index] - (plus - minus) / (2. * eps)).abs() < 0.02 + 0.04 * g[index].abs(),
                    "{} {:?} {} {}",
                    depth,
                    mode,
                    tensor.name,
                    g[index]
                );
                model.replace_parameters(previous.clone()).unwrap();
            }
        }
    }
    println!(
        "PASS: same target, all six profiles, exact shared named initialization, no future leakage, terminal support, identity replay, homogeneous anchor cardinality and finite-difference coordinate per nonempty tensor."
    );
}
fn main() {
    let args = env::args().collect::<Vec<_>>();
    match args.get(1).map(String::as_str) {
        Some("check") if args.len() == 2 => correctness(),
        Some("train") if args.len() == 4 => {
            let spec = Spec::parse(&args[2]);
            let seeds = spec.seeds(&args[3]);
            io::stdout().write_all(&train(&spec, seeds)).unwrap();
        }
        Some("evaluate") if args.len() == 5 => {
            let spec = Spec::parse(&args[2]);
            let seeds = spec.seeds(&args[3]);
            let model = restore(&spec, seeds, &fs::read(&args[4]).unwrap());
            io::stdout().write_all(&evaluate(&spec, &model)).unwrap();
        }
        _ => panic!("expected check, train SPEC SEEDS, or evaluate SPEC SEEDS CHECKPOINT"),
    }
}
