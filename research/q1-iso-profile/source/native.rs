//! Actual ordinary Transformer worker and frozen evaluator. The independent
//! score_capture binary recomputes scientific metrics from this raw capture.
mod wire;
use sha2::{Digest, Sha256};
use std::{
    env, fs,
    io::{self, Write},
};
use trainer::{
    data::{Content, Dataset, Partition, Target, Teacher},
    model::{AttentionSchedule, Config, Model, PositionValues, Relation},
    optimizer::{AdamWConfig, Training, Work},
};
use wire::*;
const OPT: AdamWConfig = AdamWConfig {
    rate: 0.003,
    beta1: 0.9,
    beta2: 0.99,
    epsilon: 1e-8,
    decay: 0.01,
};
fn initial(spec: Spec) -> Result<Training> {
    let mut model = Model::new(
        Config {
            sequence: N,
            width: 32,
            heads: 4,
            layers: 2,
            inner: 64,
            relation: Relation::Ring,
            position_values: [
                PositionValues::RankOneConstant,
                PositionValues::RankOneRampAligned,
                PositionValues::RankOneQuarterShifted,
            ][spec.profile()],
        },
        spec.init,
    )?;
    model.initialize_signed_lag_cue(1, 1.5)?;
    let target = Target::Primary(Teacher {
        power: [0.0, 1.0 - spec.power(), spec.power()],
        lag: 1,
    });
    Ok(Training::new_target(
        model, OPT, target, spec.train, BATCH, STEPS,
    )?)
}
fn named_digest(state: &Training) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"transformer-symmetry:q1-iso-profile-init-v1\0");
    for tensor in state.model().tensors() {
        h.update((tensor.name.len() as u64).to_le_bytes());
        h.update(tensor.name.as_bytes());
        for x in [
            tensor.rows,
            tensor.columns,
            tensor.range.start,
            tensor.range.end,
        ] {
            h.update((x as u64).to_le_bytes());
        }
        h.update([u8::from(tensor.decay)]);
        for &v in &state.model().parameters()[tensor.range.clone()] {
            h.update(v.to_bits().to_le_bytes());
        }
    }
    h.finalize().into()
}
fn codes(content: &Content) -> Vec<u8> {
    content.codes().iter().flatten().copied().collect()
}
fn order(spec: Spec) -> Result<(Vec<Dataset>, [u8; 32])> {
    let mut ds = Dataset::new(N, Partition::Train, spec.train)?;
    let mut cuts = vec![ds.clone()];
    let mut h = Sha256::new();
    h.update(b"transformer-symmetry:q1-iso-profile-training-order-v1\0");
    for clock in 1..=STEPS {
        for _ in 0..BATCH {
            h.update(codes(&ds.next()?));
        }
        if CLOCKS.contains(&clock) {
            cuts.push(ds.clone());
        }
    }
    Ok((cuts, h.finalize().into()))
}
fn panel(spec: Spec, exclusion: &[u8]) -> Result<(Vec<Content>, [u8; 32])> {
    let excluded = spec.exclusion(exclusion)?;
    let mut ds = Dataset::new(N, Partition::Discovery, spec.panel)?;
    let mut rows = Vec::new();
    let mut h = Sha256::new();
    h.update(b"transformer-symmetry:q1-iso-profile-discovery-panel-v1\0");
    for _ in 0..8192 {
        let row = ds.next()?;
        let orbit: Vec<u8> = row.orbit_key().into_iter().flatten().collect();
        if !excluded.contains(&orbit) {
            // Metadata-only and actual evaluation use the identical native
            // permutation-orbit key. All eight real cyclic input views must
            // preserve that exact 16-byte representation.
            for shift in 0..N {
                let rotated =
                    row.permute(&(0..N).map(|i| (i + N - shift) % N).collect::<Vec<_>>())?;
                let rotated_key: Vec<u8> = rotated.orbit_key().into_iter().flatten().collect();
                if rotated_key != orbit {
                    return Err("cyclic rotation changes the registered base orbit".into());
                }
            }
            h.update(codes(&row));
            rows.push(row);
            if rows.len() == PANEL {
                return Ok((rows, h.finalize().into()));
            }
        }
    }
    Err("fresh assessment panel exclusion exhausted".into())
}
fn check_work(state: &Training, clock: u32, cursor: &Dataset) -> Result<Work> {
    let expected = Work::expected(
        state.model().config(),
        AttentionSchedule::Dense,
        BATCH,
        clock,
    )?;
    let actual = state.work();
    if actual != expected
        || !state.verify_data_cursor(cursor)
        || state.model().active_parameters() != 16896
    {
        return Err("actual work or data cursor differs from exact profile".into());
    }
    Ok(actual)
}
fn work_columns(out: &mut Vec<u8>, w: Work) {
    for n in [
        w.updates,
        w.unique_orbits,
        w.processed_examples,
        w.processed_tokens,
        w.forward_macs,
        w.backward_macs,
    ] {
        put_u64(out, n)
    }
}
fn train(spec: Spec, raw: &[u8]) -> Result<Vec<u8>> {
    let init = initial(spec)?;
    let mut state = init.clone();
    let (cursors, order_hash) = order(spec)?;
    let mut out = TRAIN_MAGIC.to_vec();
    out.extend(sha(raw));
    out.extend(named_digest(&init));
    out.extend(order_hash);
    put_u64(&mut out, CLOCKS.len() as u64);
    let mut index = 0;
    for clock in 0..=STEPS {
        if clock > 0 {
            state.update()?;
        }
        if CLOCKS.contains(&clock) {
            check_work(&state, clock, &cursors[index])?;
            put_u64(&mut out, u64::from(clock));
            blob(&mut out, &state.encode_checkpoint());
            index += 1;
        }
    }
    if index != CLOCKS.len() {
        return Err("checkpoint count".into());
    }
    Ok(out)
}
fn evaluate(spec: Spec, raw: &[u8], exclusion: &[u8], training: &[u8]) -> Result<Vec<u8>> {
    let init = initial(spec)?;
    let (cursors, order_hash) = order(spec)?;
    let (rows, panel_hash) = panel(spec, exclusion)?;
    let mut cursor = training;
    let mut expected = TRAIN_MAGIC.to_vec();
    expected.extend(sha(raw));
    expected.extend(named_digest(&init));
    expected.extend(order_hash);
    cursor = cursor
        .strip_prefix(expected.as_slice())
        .ok_or("training capture identity differs")?;
    if read_u64(&mut cursor)? != CLOCKS.len() as u64 {
        return Err("checkpoint count".into());
    }
    let mut out = EVAL_MAGIC.to_vec();
    out.extend(sha(raw));
    out.extend(sha(training));
    out.extend(named_digest(&init));
    out.extend(order_hash);
    out.extend(panel_hash);
    put_u64(&mut out, 16896);
    put_u64(&mut out, PANEL as u64);
    for content in &rows {
        out.extend(codes(content));
    }
    put_u64(&mut out, CLOCKS.len() as u64);
    for (index, clock) in CLOCKS.into_iter().enumerate() {
        if read_u64(&mut cursor)? != u64::from(clock) {
            return Err("checkpoint clock".into());
        }
        let checkpoint = read_blob(&mut cursor)?;
        if clock == 0 && checkpoint != init.encode_checkpoint() {
            return Err("initial checkpoint identity".into());
        }
        let digest = checkpoint
            .get(checkpoint.len().checked_sub(32).ok_or("short checkpoint")?..)
            .ok_or("checkpoint digest")?
            .try_into()?;
        let state = Training::resume_bytes(&init, checkpoint, digest)?;
        let work = check_work(&state, clock, &cursors[index])?;
        put_u64(&mut out, u64::from(clock));
        out.extend(digest);
        work_columns(&mut out, work);
        put_u64(&mut out, (PANEL * N) as u64);
        for content in &rows {
            for shift in 0..N {
                let rotated =
                    content.permute(&(0..N).map(|i| (i + N - shift) % N).collect::<Vec<_>>())?;
                let prediction = state.model().predict(&rotated.values())?;
                if prediction.len() != N || prediction.iter().any(|x| !x.is_finite()) {
                    return Err("native prediction invalid".into());
                }
                for value in prediction {
                    out.extend(value.to_le_bytes());
                }
            }
        }
    }
    if !cursor.is_empty() {
        return Err("unbound trailing training data".into());
    }
    Ok(out)
}
fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    if args.len() < 2 {
        return Err(
            "usage: native describe|panel-keys|train|evaluate SPEC [EXCLUSION] [TRAIN_CAPTURE]"
                .into(),
        );
    }
    let raw = fs::read(&args[1])?;
    let spec = Spec::parse(&raw)?;
    match (args[0].as_str(), args.len()) {
        ("describe", 3) => {
            let init = initial(spec)?;
            let (_, order_hash) = order(spec)?;
            let (_, panel_hash) = panel(spec, &fs::read(&args[2])?)?;
            println!(
                "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                spec.slot,
                spec.block(),
                spec.profile_name(),
                spec.power_index(),
                hex(&sha(&raw)),
                hex(&named_digest(&init)),
                hex(&order_hash),
                hex(&panel_hash)
            );
        }
        ("panel-keys", 3) => {
            let (rows, _) = panel(spec, &fs::read(&args[2])?)?;
            let orbit_keys: std::collections::BTreeSet<_> = rows
                .iter()
                .map(|r| r.orbit_key().into_iter().flatten().collect::<Vec<u8>>())
                .collect();
            io::stdout().write_all(&orbit_keys.into_iter().flatten().collect::<Vec<u8>>())?;
        }
        ("train", 2) => io::stdout().write_all(&train(spec, &raw)?)?,
        ("evaluate", 4) => io::stdout().write_all(&evaluate(
            spec,
            &raw,
            &fs::read(&args[2])?,
            &fs::read(&args[3])?,
        )?)?,
        _ => return Err("unsupported native entrypoint envelope".into()),
    }
    Ok(())
}
