//! Public reproduction of the matched depth × optimizer-policy study. Uses independent public Development panels, never protected samples or private acquisition authority.
mod optimizer_policy;
use optimizer_policy::{Policy, ProjectionAudit, all_candidates, dot_delta, update_policy};
use sha2::{Digest, Sha256};
use std::{
    env,
    io::{self, Write},
};
use trainer::{
    data::{Content, Dataset, Partition, Stream, Teacher},
    model::{AttentionSchedule, Config, Model, Pair, PairAudit, PositionValues, Relation},
    optimizer::{AdamW, AdamWConfig, Work},
};
const N: usize = 8;
const BATCH: usize = 32;
const STEPS: u32 = 128;
const CLOCKS: [u32; 2] = [32, 128];
const OPT: AdamWConfig = AdamWConfig {
    rate: 0.003,
    beta1: 0.9,
    beta2: 0.99,
    epsilon: 1e-8,
    decay: 0.01,
};
type ErrBox = Box<dyn std::error::Error>;
#[derive(Clone, Copy)]
struct Profile {
    slot: usize,
    block: usize,
    power: f64,
    depth: usize,
    policy: Policy,
}
impl Profile {
    fn new(slot: usize) -> Result<Self, ErrBox> {
        if slot >= 48 {
            return Err("invalid slot".into());
        }
        Ok(Self {
            slot,
            block: slot / 8,
            power: 0.75,
            depth: if slot % 8 < 4 { 2 } else { 4 },
            policy: Policy::ALL[slot % 4],
        })
    }
    fn seed(self) -> u64 {
        71201 + 10 * self.block as u64
    }
    fn teacher(self) -> Teacher {
        Teacher {
            power: [0., 1. - self.power, self.power],
            lag: 1,
        }
    }
}
fn hash(bytes: &[u8]) -> [u8; 32] {
    Sha256::digest(bytes).into()
}
fn spec(slot: usize) -> Result<Vec<u8>, ErrBox> {
    let p = Profile::new(slot)?;
    let seed = p.seed();
    Ok(format!("Q12-GUARD-4\nslot={slot}\nblock={}\npower={}\ndepth={}\npolicy={}\ninit={seed}\ndata={}\nrotation={}\nn=8\nwidth=32\nheads=4\ninner=64\nring-absolute-dense\nlag1-beta1.5\nAdamW-.003-.9-.99-1e-8-.01\nupdates=128\nbatch=32\ncheckpoints=32,128\nguard-moments=selective\nlocal-diagnostics=shared-gradient-bundle,same-moment-four-Adam-policies-next-batch\n",p.block,p.power,p.depth,p.policy.name(),seed+1,seed+2).into_bytes())
}
fn model(p: Profile) -> Result<Model, ErrBox> {
    let mut model = Model::new(
        Config {
            sequence: N,
            width: 32,
            heads: 4,
            layers: p.depth,
            inner: 64,
            relation: Relation::Ring,
            position_values: PositionValues::Absolute,
        },
        p.seed(),
    )?;
    model.initialize_signed_lag_cue(1, 1.5)?;
    Ok(model)
}
fn data(p: Profile) -> Result<(Dataset, Stream), ErrBox> {
    Ok((
        Dataset::new(N, Partition::Train, p.seed() + 1)?,
        Stream::named(p.seed() + 2, "q12-guard-rotation-v4"),
    ))
}
fn shift(stream: &mut Stream) -> usize {
    loop {
        let r = stream.next_u64();
        if r < u64::MAX - (u64::MAX % 7) {
            return (r % 7) as usize + 1;
        }
    }
}
fn pair(dataset: &mut Dataset, stream: &mut Stream, p: Profile) -> Result<Pair, ErrBox> {
    let a = dataset.next()?;
    let s = shift(stream);
    let rotated = a.permute(&(0..N).map(|i| (i + N - s) % N).collect::<Vec<_>>())?;
    Ok(Pair {
        input: a.values(),
        rotated: rotated.values(),
        target: p.teacher().targets(&a)?,
        rotated_target: p.teacher().targets(&rotated)?,
        shift: s,
    })
}
fn pairs(ds: &mut Dataset, rs: &mut Stream, p: Profile) -> Result<Vec<Pair>, ErrBox> {
    (0..BATCH).map(|_| pair(ds, rs, p)).collect()
}
fn encode_audit(bytes: &mut Vec<u8>, a: Option<ProjectionAudit>) {
    match a {
        None => bytes.push(0),
        Some(a) => {
            bytes.push(1);
            for x in [
                a.before_dot,
                a.after_dot,
                a.aligned_norm2,
                a.ideal_coefficient,
                a.correction_norm2,
            ] {
                bytes.extend(x.to_le_bytes())
            }
            bytes.push(a.active as u8);
            bytes.extend(a.rounding_repairs.to_le_bytes());
            bytes.push(a.fallback as u8);
        }
    }
}
fn decode_audit(input: &mut &[u8], policy: Policy) -> Result<(), ErrBox> {
    let tag = take(input, 1)?[0];
    let projected = matches!(policy, Policy::GradientProject | Policy::StepGuard);
    if tag == 0 && !projected {
        return Ok(());
    }
    if tag != 1 || !projected {
        return Err("audit tag mismatch".into());
    }
    let mut x = [0.; 5];
    for v in &mut x {
        *v = f64::from_bits(u64r(input)?)
    }
    let active = take(input, 1)?[0];
    let repairs = u32::from_le_bytes(take(input, 4)?.try_into()?);
    let fallback = take(input, 1)?[0];
    let sign = if policy == Policy::StepGuard { 1. } else { -1. };
    if x.iter().any(|v| !v.is_finite())
        || x[2..].iter().any(|&v| v < 0.)
        || sign * x[1] > 0.
        || active > 1
        || fallback > 1
        || repairs > 4
        || ((active == 1) != (x[2] > 0. && sign * x[0] > 0.))
    {
        return Err("projection audit invalid".into());
    }
    if active == 0 && (x[0] != x[1] || x[3] != 0. || x[4] != 0. || repairs != 0 || fallback != 0) {
        return Err("inactive guard changed proposal".into());
    }
    if active == 1 && (x[3] - (sign * x[0] / x[2])).abs() > 1e-10 * (1. + x[3]) {
        return Err("ideal coefficient mismatch".into());
    }
    if fallback == 1 && x[1] != 0. {
        return Err("fallback is not exactly base".into());
    }
    Ok(())
}
fn u64w(bytes: &mut Vec<u8>, x: u64) {
    bytes.extend(x.to_le_bytes())
}
fn shape_work(model: &Model, p: Profile, steps: u32) -> Result<[u64; 8], ErrBox> {
    let w = Work::expected(model.config(), AttentionSchedule::Dense, BATCH, steps)?;
    Ok([
        w.updates,
        w.unique_orbits,
        2 * w.processed_examples,
        2 * w.processed_tokens,
        2 * w.forward_macs,
        p.policy.backward_views() * w.backward_macs,
        p.policy.backward_views() * w.processed_examples,
        p.policy.candidate_updates() * w.updates,
    ])
}
fn parameter_digest(model: &Model, shared_only: bool) -> [u8; 32] {
    let mut h = Sha256::new();
    for t in model.tensors() {
        if shared_only && (t.name.starts_with("block/2/") || t.name.starts_with("block/3/")) {
            continue;
        }
        h.update(t.name.as_bytes());
        h.update([0]);
        for &v in &model.parameters()[t.range.clone()] {
            h.update(v.to_bits().to_le_bytes())
        }
    }
    h.finalize().into()
}
fn state_digest(model: &Model, opt: &AdamW) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(opt.step().to_le_bytes());
    let (a, b) = opt.moment_buffers();
    for x in [model.parameters(), a, b] {
        for v in x {
            h.update(v.to_bits().to_le_bytes())
        }
    }
    h.finalize().into()
}
fn write_snapshot(m: &Model, o: &AdamW, d: &Dataset, r: &Stream) -> Result<Vec<u8>, ErrBox> {
    let mut out = Vec::new();
    u64w(&mut out, o.step() as u64);
    u64w(&mut out, m.active_parameters() as u64);
    let (a, b) = o.moment_buffers();
    for v in [m.parameters(), a, b] {
        for x in v {
            out.extend(x.to_bits().to_le_bytes())
        }
    }
    let (cursor, keys) = d.cursor();
    u64w(&mut out, cursor);
    u64w(&mut out, r.state());
    u64w(&mut out, keys.len() as u64);
    for k in keys {
        for row in k {
            out.extend(row)
        }
    }
    let digest = hash(&out);
    out.extend(digest);
    Ok(out)
}
fn train(slot: usize, expected: &[u8]) -> Result<Vec<u8>, ErrBox> {
    if spec(slot)? != expected {
        return Err("unregistered training spec".into());
    }
    let p = Profile::new(slot)?;
    let mut model = model(p)?;
    let mut optimizer = AdamW::new(&model, OPT)?;
    let (mut dataset, mut rotations) = data(p)?;
    let mut bytes = b"Q12-GUARD-TRAIN-4\0".to_vec();
    bytes.extend(hash(expected));
    bytes.extend(parameter_digest(&model, false));
    bytes.extend(parameter_digest(&model, true));
    u64w(&mut bytes, STEPS as u64);
    let mut snapshots = Vec::new();
    for step in 1..=STEPS {
        let batch = pairs(&mut dataset, &mut rotations, p)?;
        let (s, u, audit) = update_policy(&mut model, &mut optimizer, &batch, p.policy)?;
        bytes.extend(s.to_le_bytes());
        bytes.extend(u.to_le_bytes());
        encode_audit(&mut bytes, audit);
        if CLOCKS.contains(&step) {
            snapshots.push(write_snapshot(&model, &optimizer, &dataset, &rotations)?);
        }
    }
    if dataset.count() != BATCH * STEPS as usize || optimizer.step() != STEPS {
        return Err("training count mismatch".into());
    }
    for w in shape_work(&model, p, STEPS)? {
        u64w(&mut bytes, w)
    }
    u64w(&mut bytes, snapshots.len() as u64);
    for s in snapshots {
        u64w(&mut bytes, s.len() as u64);
        bytes.extend(s)
    }
    Ok(bytes)
}
fn take<'a>(cursor: &mut &'a [u8], len: usize) -> Result<&'a [u8], ErrBox> {
    if len > cursor.len() {
        return Err("truncated training output".into());
    }
    let (front, tail) = cursor.split_at(len);
    *cursor = tail;
    Ok(front)
}
fn u64r(cursor: &mut &[u8]) -> Result<u64, ErrBox> {
    Ok(u64::from_le_bytes(take(cursor, 8)?.try_into()?))
}
struct State {
    model: Model,
    optimizer: AdamW,
    dataset: Dataset,
    rotations: Stream,
}
fn restore_snapshot(p: Profile, step: u32, raw: &[u8]) -> Result<State, ErrBox> {
    let mut s = raw;
    let mut m = model(p)?;
    if u64r(&mut s)? != step as u64 {
        return Err("snapshot clock mismatch".into());
    }
    let n = u64r(&mut s)? as usize;
    if n != m.active_parameters() {
        return Err("parameter size mismatch".into());
    }
    let mut b = [Vec::new(), Vec::new(), Vec::new()];
    for buffer in &mut b {
        for _ in 0..n {
            let v = f32::from_le_bytes(take(&mut s, 4)?.try_into()?);
            if !v.is_finite() {
                return Err("nonfinite checkpoint".into());
            }
            buffer.push(v)
        }
    }
    let [params, first, second] = b;
    m.replace_parameters(params)?;
    let optimizer = AdamW::restore_moments(&m, OPT, step, first, second)?;
    let cursor = u64r(&mut s)?;
    let rotation = u64r(&mut s)?;
    let count = u64r(&mut s)? as usize;
    if count != step as usize * BATCH {
        return Err("orbit count".into());
    }
    let (mut dataset, mut rotations) = data(p)?;
    for _ in 0..count {
        dataset.next()?;
        shift(&mut rotations);
    }
    let (actual, keys) = dataset.cursor();
    if cursor != actual || rotation != rotations.state() {
        return Err("data / rotation cursor".into());
    }
    for k in keys {
        for r in k {
            if take(&mut s, 2)? != r {
                return Err("orbit provenance".into());
            }
        }
    }
    if s.len() != 32 || s != hash(&raw[..raw.len() - 32]) {
        return Err("checkpoint digest or size".into());
    }
    Ok(State {
        model: m,
        optimizer,
        dataset,
        rotations,
    })
}
fn restore(slot: usize, expected: &[u8], raw: &[u8]) -> Result<Vec<State>, ErrBox> {
    if spec(slot)? != expected {
        return Err("registered spec mismatch".into());
    }
    let p = Profile::new(slot)?;
    let m = model(p)?;
    let mut input = raw;
    let magic = b"Q12-GUARD-TRAIN-4\0";
    if take(&mut input, magic.len())? != magic
        || take(&mut input, 32)? != hash(expected)
        || take(&mut input, 32)? != parameter_digest(&m, false)
        || take(&mut input, 32)? != parameter_digest(&m, true)
        || u64r(&mut input)? != STEPS as u64
    {
        return Err("initial/step mismatch".into());
    }
    for _ in 0..STEPS {
        for _ in 0..2 {
            let x = f64::from_bits(u64r(&mut input)?);
            if !x.is_finite() || x < 0. {
                return Err("invalid loss".into());
            }
        }
        decode_audit(&mut input, p.policy)?;
    }
    for w in shape_work(&m, p, STEPS)? {
        if u64r(&mut input)? != w {
            return Err("work mismatch".into());
        }
    }
    if u64r(&mut input)? != CLOCKS.len() as u64 {
        return Err("checkpoint count".into());
    }
    let mut result = Vec::new();
    for step in CLOCKS {
        let len = u64r(&mut input)? as usize;
        result.push(restore_snapshot(p, step, take(&mut input, len)?)?)
    }
    if !input.is_empty() {
        return Err("trailing bytes".into());
    }
    Ok(result)
}
fn audit_text(
    out: &mut impl Write,
    tag: &str,
    clock: u32,
    arm: &str,
    a: PairAudit,
) -> Result<(), ErrBox> {
    writeln!(
        out,
        "{tag}\t{clock}\t{arm}\t{:.17}\t{:.17}\t{:.17}\t{:.17}\t{:.17}",
        a.alpha, a.mean_error, a.aligned_error, a.nuisance, a.target_pair_power
    )?;
    Ok(())
}
fn moments_digest(opt: &AdamW) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(opt.step().to_le_bytes());
    let (a, b) = opt.moment_buffers();
    for x in [a, b] {
        for v in x {
            h.update(v.to_bits().to_le_bytes())
        }
    }
    h.finalize().into()
}
fn local_twin(mut state: State, p: Profile, out: &mut impl Write) -> Result<Model, ErrBox> {
    let clock = state.optimizer.step();
    let first = pairs(&mut state.dataset, &mut state.rotations, p)?;
    let next = pairs(&mut state.dataset, &mut state.rotations, p)?;
    let gradients = state.model.symmetry_policy_gradients(&first)?;
    let aligned_norm2 = gradients
        .aligned
        .iter()
        .map(|&x| (x as f64).powi(2))
        .sum::<f64>();
    let extra_norm2 = gradients
        .selective
        .iter()
        .zip(&gradients.sham)
        .map(|(&a, &b)| (a as f64 - b as f64).powi(2))
        .sum::<f64>();
    let inner = dot_delta(&gradients.aligned, &gradients.sham, &gradients.selective)?;
    writeln!(
        out,
        "geometry\t{clock}\t{aligned_norm2:.17e}\t{extra_norm2:.17e}\t{inner:.17e}"
    )?;
    let prior = state_digest(&state.model, &state.optimizer);
    let candidates = all_candidates(&state.model, &state.optimizer, &gradients)?;
    if moments_digest(&candidates[1].optimizer) != moments_digest(&candidates[3].optimizer) {
        return Err("guard moments not selective".into());
    }
    for (policy, candidate) in Policy::ALL.into_iter().zip(candidates) {
        let arm = policy.name();
        writeln!(
            out,
            "twin\t{clock}\t{arm}\t{}\t{}\t{}\t{}\t{:.17e}",
            digest_hex(prior),
            digest_hex(state_digest(&candidate.model, &candidate.optimizer)),
            digest_hex(moments_digest(&candidate.optimizer)),
            candidate.optimizer.step(),
            candidate.displacement_dot
        )?;
        if let Some(a) = candidate.audit {
            writeln!(
                out,
                "projection\t{clock}\t{arm}\t1\t{:.17e}\t{:.17e}\t{:.17e}\t{:.17e}\t{:.17e}\t{}\t{}\t{}",
                a.before_dot,
                a.after_dot,
                a.aligned_norm2,
                a.ideal_coefficient,
                a.correction_norm2,
                u8::from(a.active),
                a.rounding_repairs,
                u8::from(a.fallback)
            )?
        } else {
            writeln!(out, "projection\t{clock}\t{arm}\t0")?
        }
        let (audit, rows) = candidate.model.pair_audit_rows(&next)?;
        for (i, row) in rows.iter().enumerate() {
            writeln!(
                out,
                "twinrow\t{clock}\t{arm}\t{i}\t{:016x}\t{:016x}\t{:016x}\t{:016x}",
                row[0].to_bits(),
                row[1].to_bits(),
                row[2].to_bits(),
                row[3].to_bits()
            )?;
        }
        audit_text(out, "twinsummary", clock, arm, audit)?;
    }
    if prior != state_digest(&state.model, &state.optimizer) {
        return Err("diagnostic modified training checkpoint".into());
    }
    Ok(state.model)
}
fn digest_hex(d: [u8; 32]) -> String {
    d.iter().map(|b| format!("{b:02x}")).collect()
}
// Independent reference for y = sqrt(1-p) h_C + sqrt(p) h_A.
// The evaluator does not call the training teacher.
fn reference(c: &Content, site: usize, power: f64) -> f64 {
    let z = |k: usize, col: usize| (2. * c.codes()[k][col] as f64 - 15.) / 85f64.sqrt();
    let other = (0..N).filter(|k| *k != site).map(|k| z(k, 1)).sum::<f64>() / (N - 1) as f64;
    let neighbor = z((site + 1) % N, 1);
    let u = z(site, 0);
    let cyclic = u * (neighbor - other) / (1. - 1. / (N - 1) as f64).sqrt();
    let weight = (12. / (N * N - 1) as f64).sqrt() * (site as f64 - (N - 1) as f64 / 2.);
    (1. - power).sqrt() * cyclic + power.sqrt() * weight * u * neighbor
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
    power: f64,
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
        let x = ds.next()?;
        let mut f = [[0.; N]; N];
        let mut y = [[0.; N]; N];
        for k in 0..N {
            let order = (0..N).map(|j| (j + N - k) % N).collect::<Vec<_>>();
            let rot = x.permute(&order)?;
            let pred = model.predict(&rot.values())?;
            for i in 0..N {
                let j = (i + k) % N;
                f[i][k] = pred[j] as f64;
                y[i][k] = reference(&rot, j, power);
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
// Public panel disjointness is enforced before running any training or evaluation.
fn independent_public_panels(ca: u64, te: u64) -> Result<(), ErrBox> {
    if ca == te {
        return Err("expected distinct public panel seeds".into());
    }
    let mut calibration = Dataset::new(N, Partition::Development, ca)?;
    for _ in 0..64 {
        calibration.next()?;
    }
    let (_, calibration_keys) = calibration.cursor();
    let mut assessment = Dataset::new(N, Partition::Development, te)?;
    for _ in 0..128 {
        assessment.next()?;
    }
    let (_, assessment_keys) = assessment.cursor();
    if calibration_keys
        .iter()
        .any(|key| assessment_keys.contains(key))
    {
        return Err("public calibration and assessment share an orbit; choose new seeds".into());
    }
    Ok(())
}
fn main() -> Result<(), ErrBox> {
    let args = env::args().skip(1).collect::<Vec<_>>();
    if args.len() != 3 {
        return Err(
            "usage: reproduce ZERO_BASED_SLOT PUBLIC_CALIBRATION_SEED PUBLIC_ASSESSMENT_SEED"
                .into(),
        );
    }
    let slot: usize = args[0].parse()?;
    let profile = Profile::new(slot)?;
    let ca: u64 = args[1].parse()?;
    let te: u64 = args[2].parse()?;
    independent_public_panels(ca, te)?;
    let specification = spec(slot)?;
    let trained = train(slot, &specification)?;
    let states = restore(slot, &specification, &trained)?;
    let mut out = io::BufWriter::new(io::stdout().lock());
    writeln!(out, "schema\tpublic-q12-guard-v4\tslot\t{}", profile.slot)?;
    let mut last = None;
    for state in states {
        last = Some(local_twin(state, profile, &mut out)?);
    }
    let model = last.ok_or("no endpoint")?;
    let cal = panel(
        &model, profile.power, ca, Partition::Development, 64, 1.,
        "calibration", &mut out,
    )?;
    let t = cal.choice();
    writeln!(
        out,
        "choice\t{:.17}\tpredicted_raw_minus_hard\t{:.17}",
        t,
        (cal.r1 - cal.r0) / cal.rows as f64
    )?;
    panel(
        &model, profile.power, te, Partition::Development, 128, t,
        "heldout", &mut out,
    )?;
    out.flush()?;
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn across_depth_shared_weights() -> Result<(), ErrBox> {
        for block in 0..6 {
            let a = model(Profile::new(block * 8)?).unwrap();
            let b = model(Profile::new(block * 8 + 4)?).unwrap();
            assert_eq!(parameter_digest(&a, true), parameter_digest(&b, true));
        }
        Ok::<(), ErrBox>(())
    }
    #[test]
    fn teacher_across_powers() {
        let c = Content::new((0..8).map(|i| [i as u8, (2 * i) as u8]).collect()).unwrap();
        for power in [0.25, 0.75] {
            let target = Teacher {
                power: [0., 1. - power, power],
                lag: 1,
            }
            .targets(&c)
            .unwrap();
            for i in 0..N {
                assert!((reference(&c, i, power) - target[i] as f64).abs() < 1e-6)
            }
        }
    }
    #[test]
    fn two_view_controls() {
        let p = Profile::new(0).unwrap();
        let q = Profile::new(7).unwrap();
        let (mut a, mut ar) = data(p).unwrap();
        let (mut b, mut br) = data(q).unwrap();
        let u = pair(&mut a, &mut ar, p).unwrap();
        let v = pair(&mut b, &mut br, q).unwrap();
        assert_eq!(u.input, v.input);
        assert_eq!(u.rotated, v.rotated);
        assert_eq!(u.shift, v.shift);
        assert_eq!(u.target, v.target);
        assert_eq!(u.rotated_target, v.rotated_target);
    }
    #[test]
    fn optimizer_snapshot_identity() {
        let p = Profile::new(0).unwrap();
        let m = model(p).unwrap();
        let o = AdamW::new(&m, OPT).unwrap();
        let (d, r) = data(p).unwrap();
        let bytes = write_snapshot(&m, &o, &d, &r).unwrap();
        let state = restore_snapshot(p, 0, &bytes).unwrap();
        assert_eq!(
            state_digest(&m, &o),
            state_digest(&state.model, &state.optimizer)
        );
    }
}
