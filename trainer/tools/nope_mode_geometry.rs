//! Source-conditioned finite parameter displacement on the actual NoPE mode states.
//! No optimizer state, training, seed material, retries or authority in this binary.
use sha2::{Digest, Sha256};
use std::{
    env, fs,
    io::{self, Write},
};
use trainer::{
    model::{AttentionSchedule, Config, Model, PositionValues, Relation},
    optimizer::Work,
};
const TRAIN: &[u8] = b"Q3-TARGET-MODES-CHECKPOINTS-v1\0";
const OLD_EVAL: &[u8] = b"Q3-TARGET-MODES-EVAL-v1\0";
const OUTPUT: &[u8] = b"Q3-MODE-DISPLACEMENT-EVAL-v1\0";
const ALL_CLOCKS: [u32; 4] = [0, 32, 128, 256];
const SELECTED: [u32; 3] = [0, 32, 256];
const WIDTH: usize = 16;
const R: [i32; 8] = [0, -5, -3, -1, 1, 3, 5, 0];
const L: [i32; 8] = [0, 15, -26, 3, -3, 26, -15, 0];
fn hash(x: &[u8]) -> [u8; 32] {
    Sha256::digest(x).into()
}
fn hex(xs: &[u8]) -> String {
    xs.iter().map(|b| format!("{b:02x}")).collect()
}
fn u32b(x: &[u8]) -> u32 {
    u32::from_be_bytes(x.try_into().unwrap())
}
fn u64b(x: &[u8]) -> u64 {
    u64::from_be_bytes(x.try_into().unwrap())
}
fn f32b(x: &[u8]) -> f32 {
    let v = f32::from_bits(u32b(x));
    assert!(v.is_finite());
    v
}
fn f64b(x: &[u8]) -> f64 {
    let v = f64::from_bits(u64b(x));
    assert!(v.is_finite());
    v
}
fn put_f64(o: &mut Vec<u8>, x: f64) {
    assert!(x.is_finite());
    o.extend(x.to_bits().to_be_bytes());
}
fn put_f32(o: &mut Vec<u8>, x: f32) {
    assert!(x.is_finite());
    o.extend(x.to_bits().to_be_bytes());
}
fn setup(depth: usize) -> Model {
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
        0,
        AttentionSchedule::RepeatedTerminalNope,
    )
    .unwrap()
}
fn input(bits: u8) -> [f32; 18] {
    let mut x = [0.; 18];
    x[17] = 1.;
    for j in 0..8 {
        x[2 * j] = if bits & (1 << j) != 0 { 1. } else { -1. };
    }
    x
}
fn calibration(bits: u8) -> bool {
    let mut r = bits & 129;
    for i in 1..=6 {
        if bits & (1 << i) != 0 {
            r |= 1 << (7 - i);
        }
    }
    matches!([bits, !bits, r, !r].into_iter().min().unwrap() % 4, 0 | 3)
}
fn modes(bits: u8) -> [f64; 2] {
    let x = input(bits);
    [
        R.iter()
            .enumerate()
            .map(|(i, c)| *c as f64 * x[2 * i] as f64)
            .sum::<f64>()
            / 70f64.sqrt(),
        L.iter()
            .enumerate()
            .map(|(i, c)| *c as f64 * x[2 * i] as f64)
            .sum::<f64>()
            / 1820f64.sqrt(),
    ]
}
fn panel_digest() -> [u8; 32] {
    let mut b = Vec::new();
    for bits in 0..=u8::MAX {
        for x in input(bits) {
            put_f32(&mut b, x)
        }
    }
    hash(&b)
}
fn dot(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).fold(0., |s, (&x, &y)| s + x * y)
}
#[derive(Clone, Copy)]
struct Geometry {
    rr: f64,
    ll: f64,
    rl: f64,
    det: f64,
    condition: f64,
    delta: f64,
    epsilon: f64,
}
impl Geometry {
    fn from(g: &[Vec<f64>; 2]) -> Self {
        let rr = dot(&g[0], &g[0]);
        let ll = dot(&g[1], &g[1]);
        let rl = dot(&g[0], &g[1]);
        let det = rr * ll - rl * rl;
        assert!(rr > 0. && ll > 0. && det > 0.);
        let hi = (rr + ll + ((rr - ll) * (rr - ll) + 4. * rl * rl).sqrt()) / 2.;
        let lo = det / hi;
        let condition = hi / lo;
        assert!(lo > 0. && condition.is_finite() && condition <= 1e4);
        // Prospective common desired normalized amplitude, reduced ONLY to enforce
        // the same absolute displacement ceiling in the two minimum-norm branches.
        let unit_r = (ll / det).sqrt();
        let unit_l = (rr / det).sqrt();
        let delta = 0.05f64.min(0.10 / unit_r.max(unit_l));
        let epsilon = 0.05f64.min(delta / rr.sqrt().max(ll.sqrt()));
        assert!(delta > 0. && epsilon > 0.);
        Self {
            rr,
            ll,
            rl,
            det,
            condition,
            delta,
            epsilon,
        }
    }
    fn coefficients(&self, branch: u8) -> [f64; 2] {
        match branch {
            0 => [self.epsilon / self.rr.sqrt(), 0.],
            1 => [0., self.epsilon / self.ll.sqrt()],
            2 => [
                self.delta * self.ll / self.det,
                -self.delta * self.rl / self.det,
            ],
            3 => [
                -self.delta * self.rl / self.det,
                self.delta * self.rr / self.det,
            ],
            _ => unreachable!(),
        }
    }
}
struct Spec {
    raw: Vec<u8>,
    slot: usize,
    block: usize,
    depth: usize,
    source_spec: String,
    training: String,
    prior: String,
    checkpoints: [String; 3],
}
impl Spec {
    fn parse(path: &str) -> Self {
        let raw = fs::read(path).unwrap();
        let s = std::str::from_utf8(&raw)
            .unwrap()
            .lines()
            .collect::<Vec<_>>();
        assert_eq!(s.len(), 10);
        assert_eq!(s[0], "Q3-MODE-DISPLACEMENT-SPEC-v1");
        let slot = s[1]
            .strip_prefix("slot=")
            .unwrap()
            .parse::<usize>()
            .unwrap();
        let block = s[2]
            .strip_prefix("block=")
            .unwrap()
            .parse::<usize>()
            .unwrap();
        let depth = s[3]
            .strip_prefix("depth=")
            .unwrap()
            .parse::<usize>()
            .unwrap();
        assert!(slot < 16 && block == slot / 4 && depth == 2 + 2 * ((slot % 4) / 2));
        let source_spec = s[4].strip_prefix("source-spec=").unwrap().to_owned();
        let training = s[5].strip_prefix("training=").unwrap().to_owned();
        let prior = s[6].strip_prefix("prior-eval=").unwrap().to_owned();
        let checkpoints = std::array::from_fn(|i| {
            s[7 + i]
                .strip_prefix(&format!("clock-{}=", SELECTED[i]))
                .unwrap()
                .to_owned()
        });
        for v in [&source_spec, &training, &prior]
            .into_iter()
            .chain(checkpoints.iter())
        {
            assert!(
                v.len() == 64
                    && v.bytes()
                        .all(|c| c.is_ascii_digit() || matches!(c, b'a'..=b'f'))
            );
        }
        Self {
            raw,
            slot,
            block,
            depth,
            source_spec,
            training,
            prior,
            checkpoints,
        }
    }
}
fn predictions(model: &Model) -> Vec<f32> {
    (0..=u8::MAX)
        .map(|bits| {
            model
                .terminal_features_and_vjp(&input(bits), false)
                .unwrap()
                .0
        })
        .collect()
}
fn params_bytes(x: &[f32]) -> Vec<u8> {
    let mut b = Vec::with_capacity(x.len() * 4);
    for &v in x {
        put_f32(&mut b, v)
    }
    b
}
fn displaced(w: &[f32], g: &[Vec<f64>; 2], coef: [f64; 2]) -> (Vec<f32>, Vec<f64>) {
    let mut p = Vec::with_capacity(w.len());
    let mut d = Vec::with_capacity(w.len());
    for i in 0..w.len() {
        let next = (w[i] as f64 + (coef[0] * g[0][i] + coef[1] * g[1][i])) as f32;
        assert!(next.is_finite());
        p.push(next);
        d.push(next as f64 - w[i] as f64);
    }
    (p, d)
}
fn evaluate(s: &Spec, train: &[u8], prior: &[u8]) -> Vec<u8> {
    assert_eq!(hex(&hash(train)), s.training);
    assert_eq!(hex(&hash(prior)), s.prior);
    assert_eq!(
        hex(&panel_digest()),
        "b84c023d2a42f4b799f7f370af6bf7a087bb31c0242d58426b5672df10db650b"
    );
    let t = train.strip_prefix(TRAIN).unwrap();
    let e = prior.strip_prefix(OLD_EVAL).unwrap();
    let mut model = setup(s.depth);
    let n = model.active_parameters();
    assert_eq!(hex(&t[..32]), s.source_spec);
    assert_eq!(&e[..32], &t[..32]);
    assert_eq!(u32b(&t[96..100]) as usize, s.slot);
    assert_eq!(u32b(&t[100..104]) as usize, n);
    assert_eq!(u32b(&t[104..108]), 4);
    assert_eq!(u32b(&e[32..36]) as usize, s.slot);
    assert_eq!(u32b(&e[36..40]) as usize, s.block);
    assert_eq!(u32b(&e[40..44]) as usize, n);
    assert_eq!(u32b(&e[44..48]), 4);
    let row_t = 60 + 4 * n;
    let row_e = 36 + 256 * (1 + WIDTH) * 4 + 3 * n * 8;
    assert_eq!(t.len(), 108 + 4 * row_t);
    assert_eq!(e.len(), 48 + 4 * row_e);
    let mut out = OUTPUT.to_vec();
    out.extend(hash(&s.raw));
    for v in [s.slot, s.block, n, SELECTED.len()] {
        out.extend((v as u32).to_be_bytes());
    }
    for (i, clock) in SELECTED.into_iter().enumerate() {
        let k = ALL_CLOCKS.iter().position(|&x| x == clock).unwrap();
        let tr = &t[108 + k * row_t..108 + (k + 1) * row_t];
        let er = &e[48 + k * row_e..48 + (k + 1) * row_e];
        assert_eq!(u32b(&tr[..4]), clock);
        assert_eq!(u32b(&er[..4]), clock);
        assert_eq!(hex(&hash(tr)), s.checkpoints[i]);
        assert_eq!(&er[4..36], &hash(tr));
        let work = Work::expected(model.config(), model.attention_schedule(), 16, clock).unwrap();
        for (j, w) in [
            work.processed_examples,
            work.forward_macs,
            work.backward_macs,
        ]
        .into_iter()
        .enumerate()
        {
            assert_eq!(u64b(&tr[36 + 8 * j..44 + 8 * j]), w);
        }
        let w = tr[60..].chunks_exact(4).map(f32b).collect::<Vec<_>>();
        model.replace_parameters(w.clone()).unwrap();
        let base = predictions(&model);
        for (bits, &p) in base.iter().enumerate() {
            let off = 36 + bits * (1 + WIDTH) * 4;
            assert_eq!(p.to_bits(), u32b(&er[off..off + 4]));
        }
        let g_off = 36 + 256 * (1 + WIDTH) * 4;
        let g: [Vec<f64>; 2] = std::array::from_fn(|m| {
            er[g_off + (m + 1) * n * 8..g_off + (m + 2) * n * 8]
                .chunks_exact(8)
                .map(f64b)
                .collect()
        });
        let geo = Geometry::from(&g);
        out.extend(clock.to_be_bytes());
        out.extend(hash(tr));
        for x in [
            geo.rr,
            geo.ll,
            geo.rl,
            geo.condition,
            geo.delta,
            geo.epsilon,
        ] {
            put_f64(&mut out, x)
        }
        for p in base {
            put_f32(&mut out, p)
        }
        for branch in 0u8..4 {
            let (next, d) = displaced(&w, &g, geo.coefficients(branch));
            let norm = dot(&d, &d).sqrt();
            assert!(norm <= 0.100001);
            let pr = dot(&g[0], &d);
            let pl = dot(&g[1], &d);
            // Actual rounded displacements, no approximation in the predictor.
            out.push(branch);
            out.extend(hash(&params_bytes(&next)));
            for x in [norm, pr, pl] {
                put_f64(&mut out, x)
            }
            model.replace_parameters(next).unwrap();
            for p in predictions(&model) {
                put_f32(&mut out, p)
            }
        }
        model.replace_parameters(w).unwrap();
    }
    out
}
fn check() {
    assert_eq!(
        hex(&panel_digest()),
        "b84c023d2a42f4b799f7f370af6bf7a087bb31c0242d58426b5672df10db650b"
    );
    // This native pre-acquisition correctness probe uses a public fixed initial
    // model only; no protected source bytes or acquisition result are inspected.
    for depth in [2, 4] {
        let mut model = setup(depth);
        let n = model.active_parameters();
        let mut g = [vec![0.; n], vec![0.; n]];
        let mut count = 0;
        for bits in 0..=u8::MAX {
            if calibration(bits) {
                count += 1;
                let (_, _, v) = model.terminal_features_and_vjp(&input(bits), true).unwrap();
                let v = v.unwrap();
                let m = modes(bits);
                for j in 0..2 {
                    for (x, &dv) in g[j].iter_mut().zip(&v) {
                        *x += m[j] * dv as f64 / 128.;
                    }
                }
            }
        }
        assert_eq!(count, 128);
        let geo = Geometry::from(&g);
        let original = model.parameters().to_vec();
        let b = predictions(&model);
        for branch in 0..4 {
            let (new, d) = displaced(&original, &g, geo.coefficients(branch));
            assert!(dot(&d, &d).sqrt() <= 0.100001);
            if branch >= 2 {
                let pair = [dot(&g[0], &d), dot(&g[1], &d)];
                let selected = (branch % 2) as usize;
                assert!(
                    (pair[selected] - geo.delta).abs() < 2e-6 && pair[1 - selected].abs() < 2e-6
                );
            }
            model.replace_parameters(new).unwrap();
            assert_eq!(predictions(&model).len(), 256);
        }
        model.replace_parameters(original).unwrap();
        assert!(
            predictions(&model)
                .iter()
                .zip(b)
                .all(|(&x, y)| x.to_bits() == y.to_bits())
        );
    }
    println!(
        "PASS: exact census, real native VJP correction identities, bounded f32 displacement, immutable baseline restore at both depths (correctness only)"
    );
}
fn main() {
    let a = env::args().collect::<Vec<_>>();
    match a.get(1).map(String::as_str) {
        Some("check") if a.len() == 2 => check(),
        Some("evaluate") if a.len() == 5 => {
            let s = Spec::parse(&a[2]);
            io::stdout()
                .write_all(&evaluate(
                    &s,
                    &fs::read(&a[3]).unwrap(),
                    &fs::read(&a[4]).unwrap(),
                ))
                .unwrap();
        }
        _ => panic!("check | evaluate SPEC ACTUAL_TRAIN ACTUAL_PRIOR_EVAL"),
    }
}
