//! Frozen source-conditioned layer-selective anchor operator. This evaluator
//! does not train, inspect owner seed preimages, or grant its own acquisition.
use sha2::{Digest, Sha256};
use std::{
    env, fs,
    io::{self, Write},
};
use trainer::model::{
    AttentionSchedule, AttentionSupport, Config, Model, PositionValues, PrefixAnchorMode as Mode,
    Relation,
};
const MODES: [Mode; 3] = [Mode::Withheld, Mode::Single, Mode::EqualProportion];
const EVALS: [(&str, Mode, Mode); 4] = [
    ("CC", Mode::EqualProportion, Mode::EqualProportion),
    ("CS", Mode::EqualProportion, Mode::Single),
    ("SC", Mode::Single, Mode::EqualProportion),
    ("SS", Mode::Single, Mode::Single),
];
const MATRIX: &str = "c70cdcf8b80ff521b30861da634c71df8be17920645991255f89ac8003aa7129";
fn hash(x: &[u8]) -> [u8; 32] {
    Sha256::digest(x).into()
}
fn hex(xs: &[u8]) -> String {
    xs.iter().map(|b| format!("{b:02x}")).collect()
}
fn name(x: Mode) -> &'static str {
    match x {
        Mode::Withheld => "withheld",
        Mode::Single => "single",
        Mode::EqualProportion => "compensated",
    }
}
fn setup(depth: usize, mode: Mode, layout_seed: u64) -> Model {
    Model::new_with_schedule(
        Config {
            sequence: 10,
            width: 16,
            heads: 2,
            layers: depth,
            inner: 32,
            relation: Relation::None,
            position_values: PositionValues::None,
        },
        layout_seed,
        AttentionSchedule::RepeatedAnchoredPrefix(mode),
    )
    .unwrap()
}
fn datum(bits: u8) -> [f32; 20] {
    let mut x = [0.; 20];
    x[1] = -1.;
    x[19] = 1.;
    for i in 0..8 {
        x[2 * (i + 1)] = if bits & (1 << i) != 0 { 1. } else { -1. };
    }
    x
}
fn panel_identity() -> String {
    let mut h = Sha256::new();
    for b in 0..=u8::MAX {
        for x in datum(b) {
            h.update(x.to_bits().to_be_bytes());
        }
    }
    hex(&h.finalize())
}
struct Spec {
    slot: usize,
    block: usize,
    depth: usize,
    mode: Mode,
    orig_spec: String,
    checkpoint: String,
    bytes: usize,
    raw: Vec<u8>,
}
impl Spec {
    fn parse(path: &str) -> Self {
        let raw = fs::read(path).unwrap();
        let line = std::str::from_utf8(&raw)
            .unwrap()
            .lines()
            .collect::<Vec<_>>();
        assert_eq!(line.len(), 9);
        assert_eq!(line[0], "Q3-ANCHOR-PATH-SPEC-v1");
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
            .find(|&m| line[4] == format!("training-anchor={}", name(m)))
            .unwrap();
        let orig_spec = line[5]
            .strip_prefix("original-spec-sha256=")
            .unwrap()
            .to_string();
        let checkpoint = line[6]
            .strip_prefix("checkpoint-sha256=")
            .unwrap()
            .to_string();
        let bytes = line[7]
            .strip_prefix("checkpoint-bytes=")
            .unwrap()
            .parse::<usize>()
            .unwrap();
        assert_eq!(line[8], format!("panel-matrix-sha256={MATRIX}"));
        assert_eq!(block, slot / 6);
        assert_eq!(depth, 2 + 2 * ((slot % 6) / 3));
        assert_eq!(mode, MODES[slot % 3]);
        assert!(slot < 24);
        for s in [&orig_spec, &checkpoint] {
            assert!(
                s.len() == 64
                    && s.as_bytes()
                        .iter()
                        .all(|c| c.is_ascii_digit() || matches!(c, b'a'..=b'f'))
            );
        }
        assert_eq!(raw,format!("Q3-ANCHOR-PATH-SPEC-v1\nslot={slot}\nblock={block}\ndepth={depth}\ntraining-anchor={}\noriginal-spec-sha256={orig_spec}\ncheckpoint-sha256={checkpoint}\ncheckpoint-bytes={bytes}\npanel-matrix-sha256={MATRIX}\n",name(mode)).into_bytes());
        Self {
            slot,
            block,
            depth,
            mode,
            orig_spec,
            checkpoint,
            bytes,
            raw,
        }
    }
}
fn restore(spec: &Spec, raw: &[u8]) -> Model {
    assert_eq!(raw.len(), spec.bytes);
    assert_eq!(hex(&hash(raw)), spec.checkpoint);
    let h = raw.strip_prefix(b"Q3-ANCHOR-CHECKPOINT-v1\0").unwrap();
    assert_eq!(hex(&h[..32]), spec.orig_spec);
    let mut m = setup(spec.depth, spec.mode, 0); // Layout allocator only. Every parameter is replaced by the authenticated source.
    let u32at = |start: usize| u32::from_be_bytes(h[start..start + 4].try_into().unwrap());
    let u64at = |start: usize| u64::from_be_bytes(h[start..start + 8].try_into().unwrap());
    assert_eq!(u32at(128), spec.slot as u32);
    assert_eq!(u32at(132), 256);
    let count = m.active_parameters();
    assert_eq!(u32at(136) as usize, count);
    let pairs = if spec.mode == Mode::Withheld { 45 } else { 53 };
    let forward = 4096 * (10 * (48 + 2048 * spec.depth) + 2 * pairs * spec.depth * 16);
    assert_eq!(
        [u64at(140), u64at(148), u64at(156)],
        [4096, forward as u64, 2 * forward as u64]
    );
    assert_eq!(h.len(), 164 + 4 * count);
    m.replace_parameters(
        h[164..]
            .chunks_exact(4)
            .map(|p| f32::from_bits(u32::from_be_bytes(p.try_into().unwrap())))
            .collect(),
    )
    .unwrap();
    m
}
fn evaluate(spec: &Spec, m: &Model) -> Vec<u8> {
    assert_eq!(panel_identity(), MATRIX);
    let mut out = Vec::new();
    writeln!(
        out,
        "schema\tq3-anchor-path-v1\t{}\t{}\t{}\t{}",
        spec.slot,
        spec.block,
        hex(&hash(&spec.raw)),
        spec.checkpoint
    )
    .unwrap();
    for (label, first, later) in EVALS {
        for bits in 0..=u8::MAX {
            let (v, masses) = m
                .evaluate_layerwise_anchor(&datum(bits), first, later, false)
                .unwrap();
            assert!(v.is_finite() && masses.is_empty());
            writeln!(out, "row\t{label}\t{bits}\t{:08x}", v.to_bits()).unwrap();
        }
        for bits in [0u8, 255] {
            let (_, masses) = m
                .evaluate_layerwise_anchor(&datum(bits), first, later, true)
                .unwrap();
            assert_eq!(masses.len(), 16 * spec.depth);
            for (i, v) in masses.iter().enumerate() {
                assert!(v.is_finite());
                writeln!(out, "mass\t{label}\t{bits}\t{i}\t{:08x}", v.to_bits()).unwrap();
            }
        }
    }
    out
}
fn check() {
    assert_eq!(panel_identity(), MATRIX);
    for depth in [2, 4] {
        for source in MODES {
            let m = setup(depth, source, 721121);
            for bits in [0u8, 85, 173, 255] {
                let x = datum(bits);
                for mode in MODES {
                    assert_eq!(
                        m.evaluate_anchor_mode(&x, mode, false).unwrap().0.to_bits(),
                        m.evaluate_layerwise_anchor(&x, mode, mode, false)
                            .unwrap()
                            .0
                            .to_bits()
                    );
                }
                let (_, ss) = m
                    .evaluate_layerwise_anchor(&x, Mode::Single, Mode::Single, true)
                    .unwrap();
                let (_, sc) = m
                    .evaluate_layerwise_anchor(&x, Mode::Single, Mode::EqualProportion, true)
                    .unwrap();
                assert_eq!(&ss[..16], &sc[..16]);
                let (_, cc) = m
                    .evaluate_layerwise_anchor(
                        &x,
                        Mode::EqualProportion,
                        Mode::EqualProportion,
                        true,
                    )
                    .unwrap();
                let (_, cs) = m
                    .evaluate_layerwise_anchor(&x, Mode::EqualProportion, Mode::Single, true)
                    .unwrap();
                assert_eq!(&cc[..16], &cs[..16]);
            }
            for (_, first, later) in EVALS {
                let schedule = AttentionSchedule::LayerwiseAnchoredPrefix { first, later };
                for layer in 0..depth {
                    let mask = schedule.layer(layer);
                    assert_eq!(
                        mask,
                        AttentionSupport::AnchoredPrefix {
                            mode: if layer == 0 { first } else { later }
                        }
                    );
                    for k in 0..10 {
                        assert_eq!(mask.allows(10, 9, k), (1..9).contains(&k));
                    }
                    assert!((0..10).all(|q| !mask.allows(10, q, 9)));
                }
            }
        }
    }
    println!(
        "PASS: exact fixed finite census matrix, all-source profile identity replay, layer-zero S/C equality under later interventions, exact unchanged terminal keys."
    );
}
fn main() {
    let a = env::args().collect::<Vec<_>>();
    match a.get(1).map(String::as_str) {
        Some("check") if a.len() == 2 => check(),
        Some("evaluate") if a.len() == 4 => {
            let s = Spec::parse(&a[2]);
            let model = restore(&s, &fs::read(&a[3]).unwrap());
            io::stdout().write_all(&evaluate(&s, &model)).unwrap();
        }
        _ => panic!("expected check or evaluate SPEC CHECKPOINT"),
    }
}
