use crate::{
    data::{Content, Dataset, Partition, Stream, Teacher},
    model::{Config, Model, PositionValues, Relation},
    optimizer::{AdamW, AdamWConfig, Training},
};
fn config(relation: Relation, position_values: PositionValues) -> Config {
    Config {
        sequence: 5,
        width: 4,
        heads: 2,
        layers: 2,
        inner: 6,
        relation,
        position_values,
    }
}
fn input() -> Vec<f32> {
    vec![0.4, -0.8, 1.3, 0.2, -0.7, 0.9, 0.6, -1.2, -0.3, 1.1]
}
fn optimizer() -> AdamWConfig {
    AdamWConfig {
        rate: 0.003,
        beta1: 0.9,
        beta2: 0.99,
        epsilon: 1e-8,
        decay: 0.01,
    }
}
fn teacher() -> Teacher {
    Teacher {
        power: [0.25, 0.25, 0.5],
        lag: 1,
    }
}
fn close(a: f64, b: f64, tolerance: f64) {
    assert!(
        (a - b).abs() <= tolerance,
        "{a} != {b} (tolerance {tolerance})"
    );
}
// Independent scalar f64 expression. Names locate parameters, but all
// contractions, row normalization, relations and GELU are independently
// formulated here. No reuse of main forward or its derivative.
fn oracle(model: &Model, params: &[f64], input: &[f32]) -> Vec<f64> {
    let c = model.config();
    let n = c.sequence;
    let d = c.width;
    let m = c.inner;
    let dh = d / c.heads;
    let get = |name: &str| {
        let tensor = model.tensors().iter().find(|t| t.name == name).unwrap();
        &params[tensor.range.clone()]
    };
    let multiply = |x: &[f64], w: &[f64], columns: usize| {
        let features = x.len() / n;
        (0..n * columns)
            .map(|p| {
                let i = p / columns;
                let j = p % columns;
                (0..features)
                    .map(|k| x[i * features + k] * w[k * columns + j])
                    .sum::<f64>()
            })
            .collect::<Vec<_>>()
    };
    let norm = |x: &[f64], w: &[f64]| {
        x.chunks_exact(d)
            .flat_map(|row| {
                let average = row.iter().sum::<f64>() / d as f64;
                let variance = row.iter().map(|x| (x - average).powi(2)).sum::<f64>() / d as f64;
                row.iter()
                    .enumerate()
                    .map(move |(j, x)| w[j] * (x - average) / (variance + 1e-5).sqrt() + w[d + j])
            })
            .collect::<Vec<_>>()
    };
    let mut x = multiply(
        &input.iter().map(|&v| v as f64).collect::<Vec<_>>(),
        get("embedding"),
        d,
    );
    for i in 0..n {
        for f in 0..d {
            x[i * d + f] += match c.position_values {
                PositionValues::None => 0.0,
                PositionValues::Shared => get("positions")[f] / (n as f64).sqrt(),
                PositionValues::Absolute => get("positions")[i * d + f],
            };
        }
    }
    for layer in 0..c.layers {
        let weight = |name: &str| get(&format!("block/{layer}/{name}"));
        let u = norm(&x, weight("norm1"));
        let q = multiply(&u, weight("q"), d);
        let k = multiply(&u, weight("k"), d);
        let v = multiply(&u, weight("v"), d);
        let mut h = vec![0.0; n * d];
        let category = |i: usize, j: usize| match &c.relation {
            Relation::None => 0,
            Relation::Set => usize::from(i != j),
            Relation::Ring => (j + n - i) % n,
            Relation::Conjugate(order) => (order[j] + n - order[i]) % n,
            Relation::Unrestricted => n * i + j,
            Relation::Dihedral => ((j + n - i) % n).min((i + n - j) % n),
        };
        let categories = if matches!(c.relation, Relation::None) {
            0
        } else {
            (0..n)
                .flat_map(|i| (0..n).map(move |j| category(i, j)))
                .max()
                .unwrap()
                + 1
        };
        for head in 0..c.heads {
            for i in 0..n {
                let scores = (0..n)
                    .map(|j| {
                        let mut score = (0..dh)
                            .map(|f| q[i * d + head * dh + f] * k[j * d + head * dh + f])
                            .sum::<f64>()
                            / (dh as f64).sqrt();
                        if categories > 0 {
                            let slot = category(i, j);
                            let count = (0..n)
                                .flat_map(|i| (0..n).map(move |j| category(i, j)))
                                .filter(|&v| v == slot)
                                .count();
                            score +=
                                weight("bias")[head * categories + slot] / (count as f64).sqrt();
                        }
                        score
                    })
                    .collect::<Vec<_>>();
                let offset = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let e = scores
                    .iter()
                    .map(|s| (s - offset).exp())
                    .collect::<Vec<_>>();
                let total = e.iter().sum::<f64>();
                for f in 0..dh {
                    h[i * d + head * dh + f] =
                        (0..n).map(|j| e[j] * v[j * d + head * dh + f]).sum::<f64>() / total;
                }
            }
        }
        let attention = multiply(&h, weight("o"), d);
        for (x, a) in x.iter_mut().zip(attention) {
            *x += a;
        }
        let u = norm(&x, weight("norm2"));
        let h = multiply(&u, weight("up"), m)
            .iter()
            .map(|&x| {
                x * (1.0
                    + ((2.0 / std::f64::consts::PI).sqrt() * (x + 0.044715 * x.powi(3))).tanh())
                    / 2.0
            })
            .collect::<Vec<_>>();
        let output = multiply(&h, weight("down"), d);
        for (x, y) in x.iter_mut().zip(output) {
            *x += y;
        }
    }
    multiply(&norm(&x, get("final_norm")), get("readout"), 1)
}
#[test]
fn forward_and_every_gradient_match_independent_f64_reference() {
    for relation in [
        Relation::Set,
        Relation::Ring,
        Relation::Conjugate(vec![1, 0, 2, 3, 4]),
        Relation::Unrestricted,
        Relation::Dihedral,
    ] {
        let positions = if relation == Relation::Set {
            PositionValues::Shared
        } else {
            PositionValues::Absolute
        };
        let mut model = Model::new(config(relation, positions), 23).unwrap();
        let mut random = Stream::named(4, "nonzero position/control");
        for t in model.tensors.clone() {
            if t.name == "positions" || t.name.ends_with("/bias") {
                for i in t.range {
                    model.parameters[i] = (random.unit() - 0.5) * 0.2;
                }
            }
        }
        let input = input();
        let target = [0.6, -0.2, 0.0, 0.8, -1.1];
        let mut p = model
            .parameters()
            .iter()
            .map(|&v| v as f64)
            .collect::<Vec<_>>();
        let prediction = oracle(&model, &p, &input);
        for (a, b) in model.predict(&input).unwrap().iter().zip(prediction) {
            close(*a as f64, b, 2e-5);
        }
        let (_, gradient) = model.loss_gradient(&input, &target).unwrap();
        let objective = |p: &[f64]| {
            oracle(&model, p, &input)
                .iter()
                .zip(target)
                .map(|(a, b)| (a - b as f64).powi(2))
                .sum::<f64>()
                / 5.0
        };
        for i in 0..p.len() {
            let value = p[i];
            let epsilon = 1e-5;
            p[i] = value + epsilon;
            let positive = objective(&p);
            p[i] = value - epsilon;
            let negative = objective(&p);
            p[i] = value;
            let expected = (positive - negative) / (2.0 * epsilon);
            close(gradient[i] as f64, expected, 3e-4 + 2e-4 * expected.abs());
        }
    }
}
#[test]
fn group_actions_match_forward_and_parameter_gradient() {
    let x = input();
    let y = vec![0.1, -0.3, 0.2, 0.4, -0.6];
    for (relation, order) in [
        (Relation::Set, vec![2, 4, 0, 3, 1]),
        (Relation::Ring, vec![4, 0, 1, 2, 3]),
        (Relation::Dihedral, vec![0, 4, 3, 2, 1]),
        (
            Relation::Conjugate(vec![1, 0, 2, 3, 4]),
            vec![1, 4, 0, 2, 3],
        ),
    ] {
        let mut model = Model::new(config(relation, PositionValues::Shared), 11).unwrap();
        let mut stream = Stream::named(8, "nonzero slots");
        for t in model.tensors.clone() {
            if t.name.ends_with("/bias") {
                for i in t.range {
                    model.parameters[i] = stream.unit();
                }
            }
        }
        let transformed = order
            .iter()
            .flat_map(|&i| [x[2 * i], x[2 * i + 1]])
            .collect::<Vec<_>>();
        let labels = order.iter().map(|&i| y[i]).collect::<Vec<_>>();
        let p = model.predict(&x).unwrap();
        let q = model.predict(&transformed).unwrap();
        for (j, &i) in order.iter().enumerate() {
            close(p[i] as f64, q[j] as f64, 1e-5);
        }
        let (l, g) = model.loss_gradient(&x, &y).unwrap();
        let (r, h) = model.loss_gradient(&transformed, &labels).unwrap();
        close(l as f64, r as f64, 1e-5);
        for (a, b) in g.iter().zip(h) {
            close(*a as f64, b as f64, 5e-5);
        }
    }
}
#[test]
fn matched_ring_parameterization_and_initialization() {
    let left = Model::new(config(Relation::Ring, PositionValues::Absolute), 9).unwrap();
    let right = Model::new(
        config(
            Relation::Conjugate(vec![1, 0, 2, 3, 4]),
            PositionValues::Absolute,
        ),
        9,
    )
    .unwrap();
    assert_eq!(left.active_parameters(), right.active_parameters());
    assert_eq!(
        left.raw_ambient_parameters(),
        right.raw_ambient_parameters()
    );
    assert_eq!(left.parameters(), right.parameters());
    assert_eq!(
        left.predict(&input()).unwrap(),
        right.predict(&input()).unwrap()
    );
    for model in [&left, &right] {
        let mut counts = [0; 5];
        for i in 0..5 {
            for j in 0..5 {
                counts[model.config().slot(i, j)] += 1;
            }
        }
        assert_eq!(counts, [5; 5]);
    }
    assert!(
        Model::new(
            config(
                Relation::Conjugate(vec![1, 2, 3, 4, 0]),
                PositionValues::None
            ),
            0
        )
        .is_err()
    );
    assert!(
        Model::new(
            config(
                Relation::Conjugate(vec![1, 1, 2, 3, 4]),
                PositionValues::None
            ),
            0
        )
        .is_err()
    );
}
#[test]
fn homogeneous_content_bias_only_and_position_value_rescue() {
    let x = [0.7; 10];
    let mut bias = Model::new(config(Relation::Unrestricted, PositionValues::None), 5).unwrap();
    for t in bias.tensors.clone() {
        if t.name.ends_with("/bias") {
            for (i, j) in t.range.enumerate() {
                bias.parameters[j] = (i as f32 * 0.19).sin() * 3.0;
            }
        }
    }
    let y = bias.predict(&x).unwrap();
    for &v in &y {
        close(v as f64, y[0] as f64, 1e-5);
    }
    let mut pos = Model::new(config(Relation::Unrestricted, PositionValues::Absolute), 5).unwrap();
    let tensor = pos
        .tensors()
        .iter()
        .find(|t| t.name == "positions")
        .unwrap();
    let start = tensor.range.start;
    pos.parameters[start] = 2.0;
    let y = pos.predict(&x).unwrap();
    assert!((y[0] - y[1]).abs() > 0.01);
}
#[test]
fn independent_small_fit_witness_each_mode() {
    // Development-only fixed example; overfit demonstrates nonzero
    // representational access, not population generalization or sample rank.
    let mut c = config(Relation::Unrestricted, PositionValues::Absolute);
    c.width = 12;
    c.inner = 20;
    c.heads = 3;
    let content = Content::new(vec![[0, 15], [3, 12], [6, 9], [8, 7], [15, 0]]).unwrap();
    let x = content.values();
    for mode in 0..3 {
        let mut power = [0.0; 3];
        power[mode] = 1.0;
        let y = Teacher { power, lag: 1 }.targets(&content).unwrap();
        let mut model = Model::new(c.clone(), 12).unwrap();
        let mut optimizer = AdamW::new(&model, optimizer()).unwrap();
        let initial = model.loss_gradient(&x, &y).unwrap().0;
        for _ in 0..100 {
            let (_, g) = model.loss_gradient(&x, &y).unwrap();
            optimizer.update(&mut model, &g).unwrap();
        }
        let final_loss = model.loss_gradient(&x, &y).unwrap().0;
        assert!(
            final_loss < 0.015 && final_loss < initial * 0.05,
            "mode {mode}: {initial} -> {final_loss}"
        );
    }
}
#[test]
fn optimizer_first_step_and_atomic_rejection() {
    let mut model = Model::new(config(Relation::None, PositionValues::None), 17).unwrap();
    let initial = model.parameters().to_vec();
    let c = optimizer();
    let mut opt = AdamW::new(&model, c).unwrap();
    let gradient = vec![0.4; initial.len()];
    opt.update(&mut model, &gradient).unwrap();
    for t in model.tensors() {
        for i in t.range.clone() {
            let decay = if t.decay {
                1.0 - c.rate as f64 * c.decay as f64
            } else {
                1.0
            };
            close(
                model.parameters()[i] as f64,
                initial[i] as f64 * decay - c.rate as f64 * 0.4 / (0.4 + c.epsilon as f64),
                2e-7,
            );
        }
    }
    let p = model.parameters().to_vec();
    let mut bad = gradient;
    bad[0] = f32::NAN;
    assert!(opt.update(&mut model, &bad).is_err());
    assert_eq!(p, model.parameters());
    assert_eq!(opt.step(), 1);
}
#[test]
fn named_rng_orbit_partition_and_training_checkpoint_resume() {
    let mut a = Stream::named(11, "same");
    let mut b = Stream::named(11, "same");
    let mut other = Stream::named(11, "different");
    for _ in 0..10 {
        let v = a.next_u64();
        assert_eq!(v, b.next_u64());
        assert_ne!(v, other.next_u64());
    }
    let row = Content::new(vec![[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]]).unwrap();
    let permuted = row.permute(&[3, 2, 4, 0, 1]).unwrap();
    assert_eq!(row.partition(), permuted.partition());
    assert_eq!(row.orbit_key(), permuted.orbit_key());
    let mut data = Dataset::new(5, Partition::Train, 1).unwrap();
    for _ in 0..10 {
        assert_eq!(data.next().unwrap().partition(), Partition::Train);
    }
    let (state, keys) = data.cursor();
    let mut restored = Dataset::restore(5, Partition::Train, state, keys).unwrap();
    assert_eq!(data.next().unwrap(), restored.next().unwrap());
    let model = Model::new(config(Relation::Ring, PositionValues::Absolute), 4).unwrap();
    let mut trainer = Training::new(model, optimizer(), teacher(), 44, 2, 4).unwrap();
    trainer.update().unwrap();
    let cp = trainer.checkpoint();
    let mut replay = Training::resume(&cp).unwrap();
    assert_eq!(trainer.fingerprint(), cp.digest());
    for _ in 0..3 {
        assert_eq!(
            trainer.update().unwrap().to_bits(),
            replay.update().unwrap().to_bits()
        );
    }
    assert_eq!(trainer.fingerprint(), replay.fingerprint());
    assert_eq!(trainer.work().unique_orbits, 8);
    assert_eq!(trainer.work().processed_tokens, 40);
    let digest = trainer.fingerprint();
    assert!(trainer.update().is_err());
    assert_eq!(trainer.fingerprint(), digest);
}
#[test]
fn development_metrics_validate_panel() {
    let model = Model::new(config(Relation::Ring, PositionValues::Shared), 6).unwrap();
    let mut ds = Dataset::new(5, Partition::Development, 2).unwrap();
    let panel = (0..8).map(|_| ds.next().unwrap()).collect::<Vec<_>>();
    let scores = crate::evaluation::development(&model, teacher(), &panel).unwrap();
    assert_eq!(scores.token_count, 40);
    assert!(scores.mse >= 0.0 && scores.template_residual >= -1e-12);
    assert!(crate::evaluation::development(&model, teacher(), &[]).is_err());
    assert!(
        crate::evaluation::development(&model, teacher(), &[panel[0].clone(), panel[0].clone()])
            .is_err()
    );
    let mut train = Dataset::new(5, Partition::Train, 2).unwrap();
    assert!(crate::evaluation::development(&model, teacher(), &[train.next().unwrap()]).is_err());
}
#[test]
fn checkpoint_wire_replays_and_rejects_mismatched_artifact() {
    let initial = Training::new(
        Model::new(config(Relation::Ring, PositionValues::Absolute), 4).unwrap(),
        optimizer(),
        teacher(),
        44,
        2,
        4,
    )
    .unwrap();
    let mut trained = initial.clone();
    trained.update().unwrap();
    let bytes = trained.encode_checkpoint();
    let digest = trained.fingerprint();
    let mut replay = Training::resume_bytes(&initial, &bytes, digest).unwrap();
    assert_eq!(
        trained.update().unwrap().to_bits(),
        replay.update().unwrap().to_bits()
    );
    assert_eq!(trained.fingerprint(), replay.fingerprint());
    let mut changed = bytes.clone();
    changed[200] ^= 1;
    assert!(Training::resume_bytes(&initial, &changed, digest).is_err());
    assert!(Training::resume_bytes(&initial, &bytes[..bytes.len() - 1], digest).is_err());
    let wrong = Training::new(
        Model::new(config(Relation::Ring, PositionValues::Absolute), 4).unwrap(),
        optimizer(),
        teacher(),
        45,
        2,
        4,
    )
    .unwrap();
    assert!(Training::resume_bytes(&wrong, &bytes, digest).is_err());
}
#[test]
fn production_teacher_matches_independent_formula_and_orbit_action() {
    let mut data = Dataset::new(8, Partition::Train, 77).unwrap();
    for _ in 0..20 {
        let row = data.next().unwrap();
        let target = teacher().targets(&row).unwrap();
        let independent = row
            .codes()
            .iter()
            .map(|code| code.map(|v| (2.0 * v as f64 - 15.0) / 85.0_f64.sqrt()))
            .collect::<Vec<_>>();
        let reference = symmetry_oracle::reference_target(&independent, teacher().power).unwrap();
        for (a, b) in target.iter().zip(reference) {
            close(*a as f64, b, 2e-6);
        }
        let key = row
            .codes()
            .iter()
            .map(|code| code.map(i16::from))
            .collect::<Vec<_>>();
        let oracle_key = symmetry_oracle::canonical_orbit_key(&key);
        assert_eq!(
            oracle_key,
            row.orbit_key()
                .iter()
                .map(|code| code.map(i16::from))
                .collect::<Vec<_>>()
        );
        let permuted = row.permute(&[7, 0, 1, 2, 3, 4, 5, 6]).unwrap();
        let rotation = teacher().targets(&permuted).unwrap();
        let non_equivariant = (0..8).any(|i| (rotation[i] - target[(i + 7) % 8]).abs() > 1e-4);
        assert!(
            non_equivariant,
            "dense absolute component must regenerate target under rotation"
        );
    }
}
#[test]
fn rejects_invalid_shape_and_nonfinite_work() {
    let mut invalid = config(Relation::None, PositionValues::None);
    invalid.heads = 3;
    assert!(Model::new(invalid, 0).is_err());
    let mut model = Model::new(config(Relation::Ring, PositionValues::Absolute), 12).unwrap();
    assert!(model.predict(&[0.0; 9]).is_err());
    assert!(model.predict(&[f32::NAN; 10]).is_err());
    assert!(model.predict(&[f32::MAX; 10]).is_err());
    assert!(model.loss_gradient(&input(), &[0.0; 4]).is_err());
    assert!(model.loss_gradient(&input(), &[f32::INFINITY; 5]).is_err());
    assert!(model.replace_parameters(vec![0.0; 1]).is_err());
}
#[test]
fn science_partition_is_disjoint_and_historical_codes_unchanged() {
    use std::collections::BTreeSet;
    let mut keys = BTreeSet::new();
    for partition in [
        Partition::Train,
        Partition::Development,
        Partition::Discovery,
        Partition::SealedVerification,
    ] {
        let mut data = Dataset::new(8, partition, 901).unwrap();
        for _ in 0..32 {
            let row = data.next().unwrap();
            assert!(row.belongs_to(partition));
            assert!(keys.insert(row.orbit_key()));
            let rotated = row.permute(&[7, 0, 1, 2, 3, 4, 5, 6]).unwrap();
            assert!(rotated.belongs_to(partition));
            match partition {
                Partition::Train => assert_eq!(row.partition(), Partition::Train),
                Partition::Development => assert_eq!(row.partition(), Partition::Development),
                Partition::Discovery | Partition::SealedVerification => {
                    assert_eq!(row.partition(), Partition::Verification)
                }
                _ => unreachable!(),
            }
            assert_eq!(
                [
                    Partition::Train,
                    Partition::Development,
                    Partition::Discovery,
                    Partition::SealedVerification
                ]
                .into_iter()
                .filter(|&p| row.belongs_to(p))
                .count(),
                1
            );
        }
    }
}
#[test]
fn discovery_scope_evaluator_rejects_public_and_legacy_mixture() {
    let model = Model::new(
        Config {
            sequence: 8,
            width: 4,
            heads: 2,
            layers: 1,
            inner: 4,
            relation: Relation::Ring,
            position_values: PositionValues::Absolute,
        },
        91,
    )
    .unwrap();
    // Public test fixture seed, not the protected actual study assignment.
    let mut data = Dataset::new(8, Partition::Discovery, 902).unwrap();
    let panel = (0..4).map(|_| data.next().unwrap()).collect::<Vec<_>>();
    assert!(crate::evaluation::scoped(&model, teacher(), &panel, Partition::Discovery).is_ok());
    assert!(crate::evaluation::development(&model, teacher(), &panel).is_err());
    assert!(crate::evaluation::scoped(&model, teacher(), &panel, Partition::Verification).is_err());
    assert!(
        crate::evaluation::scoped(&model, teacher(), &panel, Partition::SealedVerification)
            .is_err()
    );
}
#[test]
fn signed_lag_cue_exact_mapping_equal_norm_and_selectivity() {
    use crate::evaluation::directional_trace;
    let n = 8;
    let pi = vec![1, 0, 2, 3, 4, 5, 6, 7];
    let cfg = |relation| Config {
        sequence: n,
        width: 4,
        heads: 2,
        layers: 2,
        inner: 6,
        relation,
        position_values: PositionValues::Absolute,
    };
    let mut zero = Model::new(cfg(Relation::Ring), 51).unwrap();
    let mut aligned = zero.clone();
    let mut conjugate = Model::new(cfg(Relation::Conjugate(pi.clone())), 51).unwrap();
    aligned.initialize_signed_lag_cue(1, 1.5).unwrap();
    conjugate.initialize_signed_lag_cue(1, 1.5).unwrap();
    assert!(aligned.initialize_signed_lag_cue(1, 1.5).is_err());
    assert_eq!(aligned.active_parameters(), zero.active_parameters());
    assert_eq!(aligned.parameters(), conjugate.parameters());
    for tensor in zero.tensors() {
        if !tensor.name.ends_with("/bias") {
            assert_eq!(
                zero.parameters()[tensor.range.clone()],
                aligned.parameters()[tensor.range.clone()]
            );
        }
    }
    for layer in 0..2 {
        for head in 0..2 {
            let mut norm = 0.0;
            let mut norm_conj = 0.0;
            let mut row_count = 0;
            for i in 0..n {
                let mut rowsum = 0.0;
                for j in 0..n {
                    let a = aligned.effective_relative_bias(layer, head, i, j).unwrap() as f64;
                    let b = conjugate
                        .effective_relative_bias(layer, head, i, j)
                        .unwrap() as f64;
                    let expected =
                        1.5 * (if (j + n - i) % n == 1 { 1.0 } else { 0.0 } - 1.0 / n as f64);
                    close(a, expected, 3e-7);
                    close(
                        b,
                        aligned
                            .effective_relative_bias(layer, head, pi[i], pi[j])
                            .unwrap() as f64,
                        1e-7,
                    );
                    rowsum += a;
                    norm += a * a;
                    norm_conj += b * b;
                    if j == (i + 1) % n && b > 0.0 {
                        row_count += 1;
                    }
                }
                close(rowsum, 0.0, 1e-6);
            }
            close(norm, n as f64 * 1.5 * 1.5 * (1.0 - 1.0 / n as f64), 2e-6);
            close(norm, norm_conj, 1e-9);
            assert_eq!(row_count, 5);
        }
    }
    // Zero Q and K so independent analytic softmax oracle applies exactly,
    // without assuming real trained content scores vanish.
    for model in [&mut zero, &mut aligned, &mut conjugate] {
        let tensors = model.tensors().to_vec();
        let mut values = model.parameters().to_vec();
        for tensor in tensors {
            if tensor.name.ends_with("/q") || tensor.name.ends_with("/k") {
                values[tensor.range].fill(0.0);
            }
        }
        model.replace_parameters(values).unwrap();
    }
    let input = vec![0.2; n * 2];
    let base = directional_trace(&zero.attention_probabilities(&input).unwrap()).unwrap();
    let a = directional_trace(&aligned.attention_probabilities(&input).unwrap()).unwrap();
    let c = directional_trace(&conjugate.attention_probabilities(&input).unwrap()).unwrap();
    let exp = 1.5_f64.exp();
    let d = (exp - 1.0) / (exp + 7.0);
    close(base.grand_mean, 0.0, 1e-7);
    close(a.grand_mean, d, 2e-7);
    close(c.grand_mean, 4.5 * d / 8.0, 2e-7);
}
