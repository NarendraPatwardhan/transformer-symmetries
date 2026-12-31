//! Independent numerical verifier: works from the compact physical capture,
//! not native evaluator metrics, and never invokes the trainer/model.
mod wire;
use sha2::{Digest, Sha256};
use std::{collections::BTreeSet, env, fs};
use wire::*;
type Codes = [[u8; 2]; 8];
fn orbit_key(mut codes: Codes) -> Vec<u8> {
    codes.sort_unstable();
    codes.into_iter().flatten().collect()
}
fn discovery(codes: Codes) -> bool {
    let key = orbit_key(codes);
    let mut h = Sha256::new();
    h.update(b"transformer-symmetry:orbit-split:v1\0");
    h.update((8u64).to_le_bytes());
    h.update(key);
    (224..=239).contains(&h.finalize()[0])
}
fn value(code: u8) -> f64 {
    (2.0 * f64::from(code) - 15.0) / 85.0_f64.sqrt()
}
/// Independent physical target basis; the input to this helper is always the
/// base orientation and the output is explicitly aligned to that base site.
fn basis(codes: &Codes, base_site: usize, shift: usize) -> (f64, f64) {
    let u = value(codes[base_site][0]);
    let neighbor = value(codes[(base_site + 1) % N][1]);
    let others = (0..N)
        .filter(|&j| j != base_site)
        .map(|j| value(codes[j][1]))
        .sum::<f64>();
    let cyclic = u * (neighbor - others / 7.0) / (1.0_f64 - 1.0 / 7.0).sqrt();
    let j = (base_site + shift) % N;
    let ramp = (2.0 * j as f64 - 7.0) / 21.0_f64.sqrt();
    (cyclic, ramp * u * neighbor)
}
#[derive(Default, Debug)]
struct Moments {
    pc: f64,
    p: f64,
    a: f64,
    b: f64,
    c: f64,
    bc: f64,
    raw: f64,
    projected: f64,
    f_power: f64,
    fbar_power: f64,
    gram_cc: f64,
    gram_ca: f64,
    gram_aa: f64,
    max_deviation: f64,
    max_prediction: f64,
    uc: f64,
    u: f64,
    invariant_fit: f64,
    aligned_fit: f64,
}
#[derive(Clone, Copy)]
struct Row {
    mean: f64,
    f: f64,
    yc: f64,
    w: f64,
}
fn score(codes: &[Codes], pred: &[f32], p: f64) -> Result<Moments> {
    if pred.len() != codes.len() * N * N
        || ![0.0, 0.25, 0.75].contains(&p)
        || pred.iter().any(|x| !x.is_finite())
    {
        return Err("actual panel shape/power/finite check failed".into());
    }
    let mut m = Moments::default();
    let mut terms = Vec::with_capacity(pred.len());
    let count = pred.len() as f64;
    for (sample, content) in codes.iter().enumerate() {
        for site in 0..N {
            let aligned: [f64; N] = std::array::from_fn(|shift| {
                f64::from(pred[(sample * N + shift) * N + (site + shift) % N])
            });
            let mean = aligned.iter().sum::<f64>() / N as f64;
            let mut w_sum = 0.0;
            for (shift, &f) in aligned.iter().enumerate() {
                let (hc, ha) = basis(content, site, shift);
                let yc = (1.0 - p).sqrt() * hc;
                let w = p.sqrt() * ha;
                w_sum += w;
                let breaking = f - mean;
                let residual = mean - yc;
                let target = yc + w;
                m.pc += yc * yc;
                m.p += w * w;
                m.a += breaking * breaking;
                m.b += breaking * w;
                m.c += residual * residual;
                m.bc += mean * yc;
                m.raw += (f - target).powi(2);
                m.projected += (mean - target).powi(2);
                m.f_power += f * f;
                m.fbar_power += mean * mean;
                m.gram_cc += hc * hc;
                m.gram_ca += hc * ha;
                m.gram_aa += ha * ha;
                m.max_deviation = m.max_deviation.max(breaking.abs());
                m.max_prediction = m.max_prediction.max(f.abs());
                terms.push(Row { mean, f, yc, w });
            }
            if w_sum.abs() > 1e-11 {
                return Err("teacher breaking component not orbit-orthogonal".into());
            }
        }
    }
    for v in [
        &mut m.pc,
        &mut m.p,
        &mut m.a,
        &mut m.b,
        &mut m.c,
        &mut m.bc,
        &mut m.raw,
        &mut m.projected,
        &mut m.f_power,
        &mut m.fbar_power,
        &mut m.gram_cc,
        &mut m.gram_ca,
        &mut m.gram_aa,
    ] {
        *v /= count;
    }
    let disc = ((m.gram_cc - m.gram_aa).powi(2) + 4.0 * m.gram_ca.powi(2)).sqrt();
    let eig_lo = (m.gram_cc + m.gram_aa - disc) / 2.0;
    let eig_hi = (m.gram_cc + m.gram_aa + disc) / 2.0;
    if !(0.5..=1.5).contains(&eig_lo)
        || !(0.5..=1.5).contains(&eig_hi)
        || m.pc <= 0.0
        || m.gram_ca.abs() > 1e-11
    {
        return Err("finite target Gram gate failed".into());
    }
    if p == 0.0 {
        if m.p != 0.0 || m.b != 0.0 {
            return Err("degenerate target is not exactly pure".into());
        }
    } else if m.p <= 0.0 {
        return Err("nondegenerate target has no finite breaking power".into());
    }
    let alpha_c = m.bc / m.pc;
    let alpha = if p == 0.0 { None } else { Some(m.b / m.p) };
    for row in terms {
        m.uc += (row.mean - alpha_c * row.yc).powi(2) / count;
        m.u += (row.f - row.mean - alpha.map_or(0.0, |x| x * row.w)).powi(2) / count;
    }
    m.invariant_fit = m.pc * (1.0 - alpha_c).powi(2);
    m.aligned_fit = alpha.map_or(0.0, |x| m.p * (1.0 - x).powi(2));
    let tol = 1e-10 * f64::max(1.0, m.raw + m.projected + m.f_power);
    for (direct, identity) in [
        (m.raw, m.c + m.p + m.a - 2.0 * m.b),
        (m.raw, m.invariant_fit + m.uc + m.aligned_fit + m.u),
        (m.projected, m.c + m.p),
        (m.c, m.invariant_fit + m.uc),
        (m.u, m.a - alpha.map_or(0.0, |x| x * m.b)),
    ] {
        if (direct - identity).abs() > tol {
            return Err("independent finite orbit/risk decomposition failed".into());
        }
    }
    Ok(m)
}
fn check_training(spec_raw: &[u8], raw: &[u8]) -> Result<([u8; 32], [u8; 32], [[u8; 32]; 4])> {
    let mut c = raw;
    if take(&mut c, TRAIN_MAGIC.len())? != TRAIN_MAGIC || take(&mut c, 32)? != sha(spec_raw) {
        return Err("training header/source mismatch".into());
    }
    let named = take(&mut c, 32)?.try_into()?;
    let order = take(&mut c, 32)?.try_into()?;
    if read_u64(&mut c)? != 4 {
        return Err("training checkpoint count".into());
    }
    let mut digests = [[0u8; 32]; 4];
    for (i, clock) in CLOCKS.into_iter().enumerate() {
        if read_u64(&mut c)? != u64::from(clock) {
            return Err("training clock".into());
        }
        let cp = read_blob(&mut c)?;
        let (payload, digest) = cp
            .split_at_checked(cp.len().checked_sub(32).ok_or("short checkpoint")?)
            .ok_or("short checkpoint")?;
        // The native Training::digest deliberately domain-separates checkpoint
        // payloads. Validate this exact source-anchored identity, not bare SHA.
        let mut checkpoint_hasher = Sha256::new();
        checkpoint_hasher.update(b"transformer-symmetry:training-state:v1\0");
        checkpoint_hasher.update(payload);
        if checkpoint_hasher.finalize().as_slice() != digest {
            return Err("checkpoint digest invalid".into());
        }
        digests[i] = digest.try_into()?;
    }
    if !c.is_empty() {
        return Err("trailing training capture".into());
    }
    Ok((named, order, digests))
}
fn verify(spec_raw: &[u8], exclusion: &[u8], training: &[u8], capture: &[u8]) -> Result<String> {
    let s = Spec::parse(spec_raw)?;
    let prior = s.exclusion(exclusion)?;
    let (named, order, checkpoints) = check_training(spec_raw, training)?;
    let mut c = capture;
    if take(&mut c, EVAL_MAGIC.len())? != EVAL_MAGIC
        || take(&mut c, 32)? != sha(spec_raw)
        || take(&mut c, 32)? != sha(training)
        || take(&mut c, 32)? != named
        || take(&mut c, 32)? != order
    {
        return Err("capture source identity differs".into());
    }
    let panel_hash: [u8; 32] = take(&mut c, 32)?.try_into()?;
    if read_u64(&mut c)? != 16896 || read_u64(&mut c)? != PANEL as u64 {
        return Err("active parameter/panel count differs".into());
    }
    let mut codes = Vec::with_capacity(PANEL);
    let mut seen = BTreeSet::new();
    let mut hash = Sha256::new();
    hash.update(b"transformer-symmetry:q1-iso-profile-discovery-panel-v1\0");
    for _ in 0..PANEL {
        let bytes = take(&mut c, 16)?;
        if bytes.iter().any(|b| *b >= 16) {
            return Err("invalid content code".into());
        }
        hash.update(bytes);
        let row: Codes = std::array::from_fn(|i| [bytes[2 * i], bytes[2 * i + 1]]);
        let key = orbit_key(row);
        if !discovery(row) || prior.contains(&key) || !seen.insert(key) {
            return Err("invalid Discovery panel/exclusion/orbit uniqueness".into());
        }
        codes.push(row);
    }
    if hash.finalize().as_slice() != panel_hash {
        return Err("panel code digest mismatch".into());
    }
    if read_u64(&mut c)? != 4 {
        return Err("evaluation checkpoint count".into());
    }
    let mut out = String::from(
        "slot\tblock\tprofile\tbroken_power\tclock\tP\tP_C\tA\tB\tC\tAlpha\tU\tAlpha_C\tInvariantTemplateError\tInvariantResidual\tAlignedError\tRawRisk\tProjectedRisk\tRawMinusHard\tNormalizedC\tNormalizedAlignedError\tGramCC\tGramCA\tGramAA\tMaxGroupDeviation\n",
    );
    let mut values = Vec::new();
    let mut initial_prediction_digest: Option<[u8; 32]> = None;
    for (i, clock) in CLOCKS.into_iter().enumerate() {
        if read_u64(&mut c)? != u64::from(clock) || take(&mut c, 32)? != checkpoints[i] {
            return Err("evaluation source checkpoint mismatch".into());
        }
        let examples = u64::from(clock) * BATCH as u64;
        let expected = [
            u64::from(clock),
            examples,
            examples,
            examples * N as u64,
            examples * 140032,
            examples * 280064,
        ];
        for v in expected {
            if read_u64(&mut c)? != v {
                return Err("actual work receipt differs from iso profile".into());
            }
        }
        if read_u64(&mut c)? != (PANEL * N) as u64 {
            return Err("full C8 forward example count".into());
        }
        if clock == 0 {
            initial_prediction_digest=Some(sha(c.get(..PANEL*N*N*4).ok_or("short initial prediction block")?));
        }
        let mut prediction = Vec::with_capacity(PANEL * N * N);
        for _ in 0..PANEL * N * N {
            prediction.push(f32::from_le_bytes(take(&mut c, 4)?.try_into()?));
        }
        let m = score(&codes, &prediction, s.power())?;
        if s.profile() == 0
            && (m.a > 1e-8 * f64::max(1.0, m.f_power)
                || m.max_deviation > 1e-3 * f64::max(1.0, m.max_prediction))
        {
            return Err("actual hard profile C8 numerical output gate failed".into());
        }
        let alpha = if s.power() == 0.0 {
            "inapplicable-P0".into()
        } else {
            format!("{:.17}", m.b / m.p)
        };
        let aligned_norm = if s.power() == 0.0 {
            "inapplicable-P0".into()
        } else {
            format!("{:.17}", m.aligned_fit / m.p)
        };
        let cn = m.c / m.pc;
        values.push((
            cn,
            m.raw,
            m.aligned_fit,
            if s.power() > 0.0 {
                Some(m.aligned_fit / m.p)
            } else {
                None
            },
        ));
        use std::fmt::Write;
        writeln!(&mut out,"{}\t{}\t{}\t{}\t{}\t{:.17}\t{:.17}\t{:.17}\t{:.17}\t{:.17}\t{}\t{:.17}\t{:.17}\t{:.17}\t{:.17}\t{:.17}\t{:.17}\t{:.17}\t{:.17}\t{:.17}\t{}\t{:.17}\t{:.17}\t{:.17}\t{:.17}",s.slot,s.block(),s.profile_name(),s.power(),clock,m.p,m.pc,m.a,m.b,m.c,alpha,m.u,m.bc/m.pc,m.invariant_fit,m.uc,m.aligned_fit,m.raw,m.projected,m.a-2.0*m.b,cn,aligned_norm,m.gram_cc,m.gram_ca,m.gram_aa,m.max_deviation).unwrap();
    }
    if !c.is_empty() {
        return Err("trailing evaluator capture".into());
    }
    let auc_c = (values[1].0 + 2.0 * values[2].0 + values[3].0) / 4.0;
    let auc_r = (values[1].1 + 2.0 * values[2].1 + values[3].1) / 4.0;
    let auc_ae = (values[1].2 + 2.0 * values[2].2 + values[3].2) / 4.0;
    let auc_a = if s.power() == 0.0 {
        "inapplicable-P0".into()
    } else {
        format!(
            "{:.17}",
            (values[1].3.unwrap() + 2.0 * values[2].3.unwrap() + values[3].3.unwrap()) / 4.0
        )
    };
    use std::fmt::Write;
    writeln!(
        &mut out,
        "summary\t{}\t{}\t{}\t{}\t{:.17}\t{:.17}\t{:.17}\t{}\t{}",
        s.slot,
        s.block(),
        s.profile_name(),
        s.power(),
        auc_c,
        auc_r,
        auc_ae,
        auc_a,
        hex(&initial_prediction_digest.ok_or("no initial prediction block")?)
    )
    .unwrap();
    Ok(out)
}
fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    if args.len() != 4 {
        return Err("usage: score_capture SPEC EXCLUSION TRAIN_CAPTURE EVAL_CAPTURE".into());
    }
    let out = verify(
        &fs::read(&args[0])?,
        &fs::read(&args[1])?,
        &fs::read(&args[2])?,
        &fs::read(&args[3])?,
    )?;
    print!("{out}");
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn target_orbit_projection_fixture() {
        let row = [
            [0, 15],
            [1, 14],
            [2, 13],
            [3, 12],
            [4, 11],
            [5, 10],
            [6, 9],
            [7, 8],
        ];
        for site in 0..N {
            let mut breaking = 0.0;
            let c = basis(&row, site, 0).0;
            for shift in 0..N {
                let (hc, ha) = basis(&row, site, shift);
                assert_eq!(hc, c);
                breaking += ha;
            }
            assert!(breaking.abs() < 1e-12);
        }
    }
}
