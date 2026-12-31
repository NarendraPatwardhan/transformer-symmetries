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
    oracle_routed(model, params, input, crate::model::RoutingRegime::Identity)
}

fn oracle_routed(
    model: &Model,
    params: &[f64],
    input: &[f32],
    regime: crate::model::RoutingRegime,
) -> Vec<f64> {
    use crate::model::RoutingRegime;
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
                PositionValues::RankOneConstant => get("positions")[f] / 8.0_f64.sqrt(),
                PositionValues::RankOneRampAligned => {
                    let sign = if i < 4 { -1.0 } else { 1.0 };
                    sign * get("positions")[f] / 8.0_f64.sqrt()
                }
                PositionValues::RankOneQuarterShifted => {
                    let sign = if (2..6).contains(&i) { -1.0 } else { 1.0 };
                    sign * get("positions")[f] / 8.0_f64.sqrt()
                }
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
                        if let crate::model::AttentionSupport::CircularWindow { radius } =
                            model.attention_schedule().layer(layer)
                        {
                            let lag = i.abs_diff(j);
                            if lag.min(n - lag) > radius {
                                return f64::NEG_INFINITY;
                            }
                        }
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
                // The independent oracle recomputes Q/K/V and scores from
                // its own preceding hidden states, then explicitly changes
                // the source address in the weighted sum for this regime.
                let distance = match (regime, layer) {
                    (RoutingRegime::TrueLayer1, 0)
                    | (RoutingRegime::TrueLayer2, 1)
                    | (RoutingRegime::TrueBoth, _)
                    | (RoutingRegime::CompensatedBoth, _) => 1,
                    (RoutingRegime::OffBoth, _) => 2,
                    _ => 0,
                };
                let forward = (i + distance) % n;
                let reverse = (i + n - distance) % n;
                let transposed = |j| {
                    if j == forward {
                        reverse
                    } else if j == reverse {
                        forward
                    } else {
                        j
                    }
                };
                for f in 0..dh {
                    h[i * d + head * dh + f] = (0..n)
                        .map(|j| {
                            // For compensation, both arguments are permuted
                            // and the sum is indexed by the original key.
                            let (probability_key, value_key) =
                                if regime == RoutingRegime::CompensatedBoth {
                                    let slot = transposed(j);
                                    (transposed(slot), transposed(slot))
                                } else {
                                    (transposed(j), j)
                                };
                            e[probability_key] * v[value_key * d + head * dh + f]
                        })
                        .sum::<f64>()
                        / total;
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

fn public_routing_fixture() -> (Model, Vec<f32>) {
    let n = 8;
    let mut model = Model::new(
        Config {
            sequence: n,
            width: 4,
            heads: 2,
            layers: 2,
            inner: 6,
            relation: Relation::Ring,
            position_values: PositionValues::Absolute,
        },
        320,
    )
    .unwrap();
    model.initialize_signed_lag_cue(1, 1.5).unwrap();
    let mut parameters = model.parameters().to_vec();
    for tensor in model.tensors() {
        // First layer probabilities have known analytic scores, but
        // second-layer Q/K remain nonzero and depend on changed hidden states.
        if tensor.name == "block/0/q" || tensor.name == "block/0/k" {
            parameters[tensor.range.clone()].fill(0.0);
        }
        if tensor.name == "positions" {
            for (i, parameter) in parameters[tensor.range.clone()].iter_mut().enumerate() {
                *parameter = ((i * 3 % 17) as f32 - 8.0) * 0.03;
            }
        }
    }
    model.replace_parameters(parameters).unwrap();
    (
        model,
        vec![
            0.4, -0.8, 1.3, 0.2, -0.7, 0.9, 0.6, -1.2, -0.3, 1.1, 0.9, 0.8, -0.5, 0.1, 0.7, -0.6,
        ],
    )
}

fn same_f32_bits(left: &[f32], right: &[f32]) {
    assert_eq!(left.len(), right.len());
    assert!(
        left.iter()
            .zip(right)
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );
}

#[test]
fn routing_revision_002_local_contraction_and_full_forward_match_independent_reference() {
    use crate::{evaluation::routing_layer_readout, model::RoutingRegime};
    let (model, input) = public_routing_fixture();
    let parameters = model.parameters().to_vec();
    let params64 = parameters
        .iter()
        .copied()
        .map(f64::from)
        .collect::<Vec<_>>();
    let runs = RoutingRegime::ALL.map(|regime| model.routing_prediction(&input, regime).unwrap());
    let identity = &runs[0];
    let true_layer1 = &runs[1];
    let true_layer2 = &runs[2];
    let true_both = &runs[3];
    let off_both = &runs[4];
    let compensated = &runs[5];
    same_f32_bits(&identity.output, &model.predict(&input).unwrap());
    same_f32_bits(&compensated.output, &identity.output);
    same_f32_bits(&parameters, model.parameters());

    let n = model.config().sequence;
    let d = model.config().width;
    let heads = model.config().heads;
    let head_width = d / heads;
    let exp = 1.5_f64.exp();
    let normalizer = exp + (n - 1) as f64;
    let p_forward = exp / normalizer;
    let p_other = 1.0 / normalizer;
    let delta_r = p_forward - p_other;
    let first = &identity.layers[0];
    let swapped = &true_both.layers[0];
    same_f32_bits(&first.local_values, &swapped.local_values);
    same_f32_bits(&first.probabilities_before, &swapped.probabilities_before);
    same_f32_bits(&first.contraction_before, &swapped.contraction_before);

    for query in 0..n {
        let forward = (query + 1) % n;
        let reverse = (query + n - 1) % n;
        for head in 0..heads {
            let offset = (head * n + query) * n;
            for key in 0..n {
                close(
                    first.probabilities_before[offset + key] as f64,
                    if key == forward { p_forward } else { p_other },
                    2e-7,
                );
                let source = if key == forward {
                    reverse
                } else if key == reverse {
                    forward
                } else {
                    key
                };
                assert_eq!(
                    swapped.probabilities_after[offset + key].to_bits(),
                    first.probabilities_before[offset + source].to_bits(),
                );
            }
            // Independent analytic f64 contraction from the known softmax
            // distribution: reverse key receives former forward mass.
            for f in 0..head_width {
                let expected = (0..n)
                    .map(|key| {
                        let p = if key == reverse { p_forward } else { p_other };
                        p * f64::from(first.local_values[key * d + head * head_width + f])
                    })
                    .sum::<f64>();
                let actual = swapped.contraction_after[query * d + head * head_width + f];
                close(f64::from(actual), expected, 2e-6);
            }
        }
    }

    let readout =
        routing_layer_readout(swapped, model.config(), RoutingRegime::TrueBoth, 0).unwrap();
    close(readout.r_before, delta_r, 2e-7);
    close(readout.r_after, -delta_r / (n - 2) as f64, 2e-7);
    close(readout.l1, 2.0 * delta_r, 4e-7);
    assert!(readout.contraction_mse > 1e-5);

    // Every nonoperated row and value projection is bit-for-bit unchanged
    // relative to its own locally computed baseline. Layer-2-only has an
    // unchanged first hidden state. Layer-1-only and both have the same
    // newly derived layer-2 local tensors before their distinct operation.
    same_f32_bits(
        &true_layer2.layers[0].probabilities_before,
        &identity.layers[0].probabilities_before,
    );
    same_f32_bits(
        &true_layer2.layers[0].contraction_after,
        &identity.layers[0].contraction_after,
    );
    same_f32_bits(
        &true_layer2.layers[1].local_values,
        &identity.layers[1].local_values,
    );
    same_f32_bits(
        &true_layer1.layers[1].local_values,
        &true_both.layers[1].local_values,
    );
    same_f32_bits(
        &true_layer1.layers[1].probabilities_before,
        &true_both.layers[1].probabilities_before,
    );
    assert_ne!(
        true_both.layers[1].local_values,
        identity.layers[1].local_values
    );
    assert_ne!(
        true_both.layers[1].probabilities_before,
        identity.layers[1].probabilities_before
    );

    for (index, regime) in RoutingRegime::ALL.into_iter().enumerate() {
        let run = &runs[index];
        let reference = oracle_routed(&model, &params64, &input, regime);
        for (&actual, expected) in run.output.iter().zip(reference) {
            close(f64::from(actual), expected, 4e-5);
        }
        for layer in 0..2 {
            routing_layer_readout(&run.layers[layer], model.config(), regime, layer).unwrap();
        }
    }
    for layer in 0..2 {
        let local = routing_layer_readout(
            &off_both.layers[layer],
            model.config(),
            RoutingRegime::OffBoth,
            layer,
        )
        .unwrap();
        assert_eq!(local.r_before, local.r_after);
        let sham = &compensated.layers[layer];
        same_f32_bits(&sham.local_values, &identity.layers[layer].local_values);
        same_f32_bits(&sham.contraction_before, &sham.contraction_after);
        same_f32_bits(
            &sham.contraction_after,
            &identity.layers[layer].contraction_after,
        );
    }
    // Here ±2 have equal mass in layer 1 (zero Q/K) but not necessarily
    // in the actual second layer: equal operation size is not equal L1.
    let small_off = routing_layer_readout(
        &off_both.layers[0],
        model.config(),
        RoutingRegime::OffBoth,
        0,
    )
    .unwrap();
    assert_eq!(small_off.l1, 0.0);
    assert_eq!(small_off.contraction_mse, 0.0);
}

#[test]
fn routing_revision_002_independent_audit_rejects_malformed_operator_trace() {
    use crate::{evaluation::routing_layer_readout, model::RoutingRegime};
    let (model, input) = public_routing_fixture();
    let true_run = model
        .routing_prediction(&input, RoutingRegime::TrueBoth)
        .unwrap();
    let check_true =
        |trace| routing_layer_readout(trace, model.config(), RoutingRegime::TrueBoth, 0);
    let valid = &true_run.layers[0];
    check_true(valid).unwrap();

    let mut wrong = valid.clone();
    wrong.probabilities_after.swap(1, 7);
    assert!(check_true(&wrong).is_err()); // Same row mass/multiset, wrong operation.
    let mut wrong = valid.clone();
    wrong.probabilities_before[0] = f32::NAN;
    assert!(check_true(&wrong).is_err());
    let mut wrong = valid.clone();
    wrong.local_values[0] += 1.0;
    assert!(check_true(&wrong).is_err());
    let mut wrong = valid.clone();
    wrong.contraction_after[0] += 1.0;
    assert!(check_true(&wrong).is_err());
    let mut wrong = valid.clone();
    wrong.probabilities_after.pop();
    assert!(check_true(&wrong).is_err());
    let mut wrong = valid.clone();
    wrong.value_addresses.swap(1, 7);
    assert!(check_true(&wrong).is_err());
    let mut wrong = valid.clone();
    wrong.accumulation_order.swap(1, 7);
    assert!(check_true(&wrong).is_err());

    let compensated = model
        .routing_prediction(&input, RoutingRegime::CompensatedBoth)
        .unwrap();
    let mut wrong = compensated.layers[0].clone();
    wrong.value_addresses.swap(1, 7);
    assert!(
        routing_layer_readout(&wrong, model.config(), RoutingRegime::CompensatedBoth, 0).is_err()
    );
}

#[test]
fn routing_revision_002_public_panel_matches_existing_score_and_independent_reverse_template() {
    use crate::{
        evaluation::{routing_panel, scoped},
        model::RoutingRegime,
    };
    let (model, _) = public_routing_fixture();
    // Public development fixture only. No private seeds or raw observations.
    let mut data = Dataset::new(8, Partition::Development, 932).unwrap();
    let panel = (0..4).map(|_| data.next().unwrap()).collect::<Vec<_>>();
    let pure = Teacher {
        power: [0.0, 1.0, 0.0],
        lag: 1,
    };
    let scored = routing_panel(&model, pure, &panel, Partition::Development).unwrap();
    let ordinary = scoped(&model, pure, &panel, Partition::Development).unwrap();
    assert_eq!(
        scored.operators.each_ref().map(|op| op.regime),
        RoutingRegime::ALL
    );
    assert_eq!(scored.operators[0].mse, ordinary.mse);
    assert_eq!(
        scored.operators[0].cyclic_inner,
        ordinary.mode_inner_products[1]
    );
    assert_eq!(scored.target_power, ordinary.target_power);
    assert_eq!(scored.target_variance, ordinary.target_variance);
    assert_eq!(scored.compensation_max_abs, 0.0);
    assert_eq!(scored.compensation_max_rel, 0.0);
    assert_eq!(scored.operators[0].mse, scored.operators[5].mse);
    assert_eq!(
        scored.operators[0].reverse_inner,
        scored.operators[5].reverse_inner
    );

    // Independent coefficient expression for the reverse residual: fill
    // all off-diagonal entries with a negative constant, then add a single
    // neighbor coefficient in each direction and residualize.
    let n = 8;
    let root = ((n - 1) as f64 / (n - 2) as f64).sqrt();
    let rho = -1.0 / (n - 2) as f64;
    let norm = (1.0 - rho * rho).sqrt();
    let mut gram = [0.0; 3];
    let mut inner = 0.0;
    for row in &panel {
        let content = row
            .codes()
            .iter()
            .map(|code| code.map(|v| (2.0 * v as f64 - 15.0) / 85.0_f64.sqrt()))
            .collect::<Vec<_>>();
        let output = model.predict(&row.values()).unwrap();
        for i in 0..n {
            let directed = |key| {
                content[i][0]
                    * root
                    * (0..n)
                        .filter(|&j| j != i)
                        .map(|j| {
                            ((if j == key { 1.0 } else { 0.0 }) - 1.0 / (n - 1) as f64)
                                * content[j][1]
                        })
                        .sum::<f64>()
            };
            let plus = directed((i + 1) % n);
            let reverse = (directed((i + n - 1) % n) - rho * plus) / norm;
            gram[0] += plus * plus;
            gram[1] += plus * reverse;
            gram[2] += reverse * reverse;
            inner += f64::from(output[i]) * reverse;
        }
    }
    let count = (n * panel.len()) as f64;
    for (actual, expected) in scored.reverse_gram.into_iter().zip(gram.map(|v| v / count)) {
        close(actual, expected, 2e-12);
    }
    close(scored.operators[0].reverse_inner, inner / count, 2e-12);
    for layer in 0..2 {
        let off = scored.operators[4].layers[layer];
        assert_eq!(off.r_before, off.r_after);
        assert_eq!(scored.operators[5].layers[layer].contraction_mse, 0.0);
    }

    assert!(routing_panel(&model, pure, &panel, Partition::Train).is_err());
    assert!(routing_panel(&model, pure, &panel, Partition::Discovery).is_err());
    assert!(
        routing_panel(
            &model,
            pure,
            &[panel[0].clone(), panel[0].clone()],
            Partition::Development
        )
        .is_err()
    );
    assert!(
        routing_panel(
            &model,
            Teacher { lag: 2, ..pure },
            &panel,
            Partition::Development
        )
        .is_err()
    );
    let single_layer = Model::new(
        Config {
            layers: 1,
            ..model.config().clone()
        },
        321,
    )
    .unwrap();
    assert!(routing_panel(&single_layer, pure, &panel, Partition::Development).is_err());
}

#[test]
fn revision003_fixed_mixed_teacher_matches_independent_content_oracle() {
    use crate::data::Target;
    let row = Content::new(vec![
        [0, 15],
        [3, 12],
        [4, 2],
        [5, 11],
        [8, 3],
        [15, 7],
        [9, 0],
        [1, 14],
    ])
    .unwrap();
    let target = Target::MixedForwardReverse;
    let values = row
        .codes()
        .iter()
        .map(|code| code.map(|v| (2.0 * v as f64 - 15.0) / 85.0_f64.sqrt()))
        .collect::<Vec<_>>();
    let expected = symmetry_oracle::reference_mixed_target(&values).unwrap();
    let actual = target.targets(&row).unwrap();
    for (&a, b) in actual.iter().zip(expected) {
        close(f64::from(a), b, 3e-7);
    }
    let reflected = row.permute(&[0, 7, 6, 5, 4, 3, 2, 1]).unwrap();
    let reflected_values = reflected
        .codes()
        .iter()
        .map(|code| code.map(|v| (2.0 * v as f64 - 15.0) / 85.0_f64.sqrt()))
        .collect::<Vec<_>>();
    let expected = symmetry_oracle::reference_mixed_target(&reflected_values).unwrap();
    for (&a, b) in target.targets(&reflected).unwrap().iter().zip(expected) {
        close(f64::from(a), b, 3e-7);
    }
    let mut incorrectly_reflected = actual.clone();
    incorrectly_reflected[1..].reverse();
    assert_ne!(target.targets(&reflected).unwrap(), incorrectly_reflected);
    assert!(target.validate(6).is_err());
    let short = Content::new(vec![[0, 0]; 6]).unwrap();
    assert!(target.targets(&short).is_err());
}

#[test]
fn revision003_legacy_checkpoint_unchanged_and_mixed_replay_is_typed() {
    use crate::data::Target;
    use sha2::{Digest, Sha256};
    let model = Model::new(
        Config {
            sequence: 8,
            width: 4,
            heads: 2,
            layers: 2,
            inner: 6,
            relation: Relation::Ring,
            position_values: PositionValues::Absolute,
        },
        723,
    )
    .unwrap();
    let primary = Teacher {
        power: [0.0, 1.0, 0.0],
        lag: 1,
    };
    let opt = optimizer();
    let old = Training::new(model.clone(), opt, primary, 724, 2, 3).unwrap();
    assert_eq!(old.encode_checkpoint().len(), 4348);
    let digest = old
        .fingerprint()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect::<String>();
    // Witness independently captured before editing from the original TSCP1
    // compiled library, not from this new compatibility branch.
    assert_eq!(
        digest,
        "2ef97a0ffff01d20396bfb43b28acef502204e96330d04645e675c67931281f1"
    );
    assert_eq!(
        old.encode_checkpoint(),
        Training::new_target(model.clone(), opt, Target::Primary(primary), 724, 2, 3)
            .unwrap()
            .encode_checkpoint()
    );

    let initial =
        Training::new_target(model.clone(), opt, Target::MixedForwardReverse, 724, 2, 3).unwrap();
    assert!(initial.encode_checkpoint().starts_with(b"TSCP2:f32-cpu\0"));
    assert_ne!(initial.fingerprint(), old.fingerprint());
    assert!(Training::resume_bytes(&initial, &old.encode_checkpoint(), old.fingerprint()).is_err());
    assert!(
        Training::resume_bytes(&old, &initial.encode_checkpoint(), initial.fingerprint()).is_err()
    );
    // An attacker may recompute the integrity hash; the independently fixed
    // target specification still rejects a changed coefficient.
    let mut forged = initial.encode_checkpoint();
    forged.truncate(forged.len() - 32);
    let tag = b"directional-mixture-003\0";
    let offset = forged.windows(tag.len()).position(|v| v == tag).unwrap() + tag.len();
    forged[offset..offset + 8].copy_from_slice(&0.5_f64.to_bits().to_le_bytes());
    let mut hash = Sha256::new();
    hash.update(b"transformer-symmetry:training-state:v1\0");
    hash.update(&forged);
    let forged_digest: [u8; 32] = hash.finalize().into();
    forged.extend_from_slice(&forged_digest);
    assert!(Training::resume_bytes(&initial, &forged, forged_digest).is_err());

    // One small deterministic public optimizer correctness update, not a
    // scientific training run. Compare an explicit manual supervised update.
    let mut direct_model = model;
    let mut direct_adam = AdamW::new(&direct_model, opt).unwrap();
    let mut dataset = Dataset::new(8, Partition::Train, 724).unwrap();
    let mut gradient = vec![0.0; direct_model.active_parameters()];
    let mut direct_loss = 0.0;
    for _ in 0..2 {
        let row = dataset.next().unwrap();
        let label = Target::MixedForwardReverse.targets(&row).unwrap();
        let (loss, g) = direct_model.loss_gradient(&row.values(), &label).unwrap();
        direct_loss += loss / 2.0;
        for (sum, value) in gradient.iter_mut().zip(g) {
            *sum += value / 2.0;
        }
    }
    direct_adam.update(&mut direct_model, &gradient).unwrap();
    let mut trained = initial.clone();
    assert_eq!(trained.update().unwrap().to_bits(), direct_loss.to_bits());
    same_f32_bits(trained.model().parameters(), direct_model.parameters());
    assert!(matches!(trained.target(), Target::MixedForwardReverse));
    let bytes = trained.encode_checkpoint();
    let resumed = Training::resume_bytes(&initial, &bytes, trained.fingerprint()).unwrap();
    assert_eq!(resumed.encode_checkpoint(), bytes);
    assert!(matches!(resumed.target(), Target::MixedForwardReverse));
}

#[test]
fn revision003_signed_cues_equal_norm_and_actual_both_direction_selectivity() {
    use crate::evaluation::directional_two_way_trace;
    let n = 8;
    let mut zero = Model::new(
        Config {
            sequence: n,
            width: 4,
            heads: 2,
            layers: 2,
            inner: 6,
            relation: Relation::Ring,
            position_values: PositionValues::Absolute,
        },
        726,
    )
    .unwrap();
    let mut plus = zero.clone();
    let mut minus = zero.clone();
    plus.initialize_signed_lag_cue(1, 1.5).unwrap();
    minus.initialize_signed_lag_cue(n - 1, 1.5).unwrap();
    for tensor in zero.tensors() {
        let z = &zero.parameters()[tensor.range.clone()];
        let p = &plus.parameters()[tensor.range.clone()];
        let m = &minus.parameters()[tensor.range.clone()];
        if tensor.name.ends_with("/bias") {
            assert!(z.iter().all(|v| *v == 0.0));
            for (p, m) in p.chunks_exact(n).zip(m.chunks_exact(n)) {
                for slot in 0..n {
                    assert_eq!(p[slot].to_bits(), m[(n - slot) % n].to_bits());
                }
                let pn = p.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>();
                let mn = m.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>();
                close(pn, mn, 1e-10);
                close(pn, n as f64 * 1.5 * 1.5 * (1.0 - 1.0 / n as f64), 2e-6);
            }
        } else {
            same_f32_bits(z, p);
            same_f32_bits(z, m);
        }
    }

    // Analytic probability witness from zero score content, in both layers.
    for model in [&mut zero, &mut plus, &mut minus] {
        let mut params = model.parameters().to_vec();
        for tensor in model.tensors() {
            if tensor.name.ends_with("/q") || tensor.name.ends_with("/k") {
                params[tensor.range.clone()].fill(0.0);
            }
        }
        model.replace_parameters(params).unwrap();
    }
    let input = vec![0.2; n * 2];
    let (z_f, z_r) =
        directional_two_way_trace(&zero.attention_probabilities(&input).unwrap()).unwrap();
    let (p_f, p_r) =
        directional_two_way_trace(&plus.attention_probabilities(&input).unwrap()).unwrap();
    let (m_f, m_r) =
        directional_two_way_trace(&minus.attention_probabilities(&input).unwrap()).unwrap();
    let exp = 1.5_f64.exp();
    let delta = (exp - 1.0) / (exp + 7.0);
    for value in z_f.per_layer_head.into_iter().chain(z_r.per_layer_head) {
        close(value, 0.0, 1e-7);
    }
    for value in p_f.per_layer_head.into_iter().chain(m_r.per_layer_head) {
        close(value, delta, 2e-7);
    }
    for value in p_r.per_layer_head.into_iter().chain(m_f.per_layer_head) {
        close(value, -delta / (n - 2) as f64, 2e-7);
    }
}

#[test]
fn revision003_mixed_panel_public_scope_and_distinct_readouts() {
    use crate::evaluation::{directional_two_way_trace, mixed_panel};
    use symmetry_oracle::{PanelExample, score_mixed_panel};
    let (model, _) = public_routing_fixture();
    let mut data = Dataset::new(8, Partition::Development, 728).unwrap();
    let panel = (0..12).map(|_| data.next().unwrap()).collect::<Vec<_>>();
    let actual = mixed_panel(&model, &panel, Partition::Development).unwrap();
    let tokens = panel
        .iter()
        .map(|row| {
            row.codes()
                .iter()
                .map(|code| code.map(|v| (2.0 * v as f64 - 15.0) / 85.0_f64.sqrt()))
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let mut predictions = Vec::new();
    let mut forward = 0.0;
    let mut reverse = 0.0;
    for row in &panel {
        let input = row.values();
        let (prediction, trace) = model.predict_with_attention(&input).unwrap();
        same_f32_bits(&prediction, &model.predict(&input).unwrap());
        same_f32_bits(
            &trace.probabilities,
            &model.attention_probabilities(&input).unwrap().probabilities,
        );
        let (p, m) = directional_two_way_trace(&trace).unwrap();
        forward += p.grand_mean;
        reverse += m.grand_mean;
        predictions.push(prediction.into_iter().map(f64::from).collect::<Vec<_>>());
    }
    let inputs = tokens
        .iter()
        .zip(&predictions)
        .map(|(tokens, predictions)| PanelExample {
            tokens,
            predictions,
        })
        .collect::<Vec<_>>();
    let expected = score_mixed_panel(&inputs).unwrap();
    assert_eq!(actual.metrics.mse, expected.mse);
    assert_eq!(actual.metrics.raw_inner, expected.raw_inner);
    assert_eq!(actual.metrics.gram, expected.gram);
    assert_eq!(actual.metrics.gram_eigenvalues, expected.gram_eigenvalues);
    assert_eq!(actual.metrics.coefficients, expected.coefficients);
    assert_eq!(actual.metrics.template_error, expected.template_error);
    assert_eq!(actual.metrics.template_residual, expected.template_residual);
    close(
        actual.selectivity_forward.grand_mean,
        forward / panel.len() as f64,
        1e-12,
    );
    close(
        actual.selectivity_reverse.grand_mean,
        reverse / panel.len() as f64,
        1e-12,
    );
    assert!(mixed_panel(&model, &panel, Partition::Train).is_err());
    assert!(mixed_panel(&model, &panel, Partition::Discovery).is_err());
    assert!(
        mixed_panel(
            &model,
            &[panel[0].clone(), panel[0].clone()],
            Partition::Development
        )
        .is_err()
    );
}

#[test]
fn revision004b_score_interventions_restore_only_named_layer_one_tensors() {
    use crate::model::ScoreRegime;
    let (early, input) = public_routing_fixture();
    let mut late = early.clone();
    let mut parameters = early.parameters().to_vec();
    for tensor in early.tensors() {
        for (index, value) in parameters[tensor.range.clone()].iter_mut().enumerate() {
            *value += 0.13 * ((index % 7) as f32 - 3.);
        }
    }
    late.replace_parameters(parameters).unwrap();

    let id = late
        .score_prediction(&early, &input, ScoreRegime::Identity)
        .unwrap();
    same_f32_bits(&id.output, &late.predict(&input).unwrap());
    let old = late
        .score_prediction(&early, &input, ScoreRegime::EarlyIdentity)
        .unwrap();
    same_f32_bits(&old.output, &early.predict(&input).unwrap());
    let mut actuals = Vec::new();
    for regime in ScoreRegime::ALL {
        let actual = late.score_prediction(&early, &input, regime).unwrap();
        if regime != ScoreRegime::EarlyIdentity {
            same_f32_bits(&actual.layers[0].hidden, &id.layers[0].hidden);
            same_f32_bits(&actual.layers[0].local_values, &id.layers[0].local_values);
            same_f32_bits(&actual.layers[0].normalized, &id.layers[0].normalized);
        }
        assert!(actual.layers[1].delta.iter().all(|&x| x == 0.));
        same_f32_bits(
            &actual.layers[1].probabilities_before,
            &actual.layers[1].probabilities_after,
        );
        actuals.push(actual);
    }
    for (index, names) in [
        (1, vec!["block/0/bias"]),
        (2, vec!["block/0/q", "block/0/k"]),
        (3, vec!["block/0/q", "block/0/k", "block/0/bias"]),
    ] {
        let mut direct = late.clone();
        let mut parameters = late.parameters().to_vec();
        for tensor in late
            .tensors()
            .iter()
            .filter(|t| names.contains(&t.name.as_str()))
        {
            parameters[tensor.range.clone()]
                .copy_from_slice(&early.parameters()[tensor.range.clone()]);
        }
        direct.replace_parameters(parameters).unwrap();
        let expected = direct.predict(&input).unwrap();
        for (&actual, &expected) in actuals[index].output.iter().zip(&expected) {
            close(f64::from(actual), f64::from(expected), 2e-5);
        }
    }
    assert!(actuals[3].layers[1].hidden != id.layers[1].hidden);
    for (back, control) in [(1, 4), (2, 5), (3, 6)] {
        for (row_index, (a, b)) in actuals[back].layers[0]
            .delta
            .chunks_exact(8)
            .zip(actuals[control].layers[0].delta.chunks_exact(8))
            .enumerate()
        {
            let query = row_index % 8;
            let mut expected = a.to_vec();
            expected.swap((query + 1) % 8, (query + 2) % 8);
            expected.swap((query + 7) % 8, (query + 6) % 8);
            same_f32_bits(&expected, b);
            let mut x = a.to_vec();
            let mut y = b.to_vec();
            x.sort_by(f32::total_cmp);
            y.sort_by(f32::total_cmp);
            same_f32_bits(&x, &y);
        }
    }
    for regime in ScoreRegime::ALL {
        let zero = early.score_prediction(&early, &input, regime).unwrap();
        same_f32_bits(&zero.output, &early.predict(&input).unwrap());
    }
}

#[test]
fn revision004b_public_score_panel_matches_ordinary_metrics_and_rejects_bad_scope() {
    use crate::evaluation::{mixed_panel, score_panel};
    use crate::model::ScoreRegime;
    let (early, _) = public_routing_fixture();
    let mut late = early.clone();
    let mut params = late.parameters().to_vec();
    for tensor in late
        .tensors()
        .iter()
        .filter(|t| t.name == "block/0/q" || t.name == "block/0/bias")
    {
        for (j, p) in params[tensor.range.clone()].iter_mut().enumerate() {
            *p += 0.1 * (j % 5) as f32;
        }
    }
    late.replace_parameters(params).unwrap();
    let mut dataset = Dataset::new(8, Partition::Development, 736).unwrap();
    let panel = (0..12).map(|_| dataset.next().unwrap()).collect::<Vec<_>>();
    let result = score_panel(&early, &late, &panel, Partition::Development).unwrap();
    let ordinary = mixed_panel(&late, &panel, Partition::Development).unwrap();
    let old = mixed_panel(&early, &panel, Partition::Development).unwrap();
    assert_eq!(result.operators[0].mixed.metrics.mse, ordinary.metrics.mse);
    assert_eq!(
        result.operators[7].mixed.metrics.raw_inner,
        old.metrics.raw_inner
    );
    for (operator, regime) in result.operators.iter().zip(ScoreRegime::ALL) {
        assert_eq!(operator.regime, regime);
        assert_eq!(operator.mixed.metrics.gram, ordinary.metrics.gram);
        assert_eq!(operator.heads.len(), 4);
        for head in &operator.heads[2..] {
            assert_eq!(head.delta_rms, 0.);
            assert_eq!(head.row_tv, 0.);
            assert_eq!(head.contraction_mse, 0.);
        }
    }
    for (back, control) in [(1, 4), (2, 5), (3, 6)] {
        for (a, b) in result.operators[back]
            .heads
            .iter()
            .zip(&result.operators[control].heads)
        {
            close(a.delta_rms, b.delta_rms, 1e-12);
        }
    }
    assert!(result.operators[1].heads[0].delta_rms > 0.);
    assert!(score_panel(&early, &late, &panel, Partition::Train).is_err());
    assert!(
        score_panel(
            &early,
            &late,
            &[panel[0].clone(), panel[0].clone()],
            Partition::Development
        )
        .is_err()
    );
}

#[test]
fn revision005_novel_teacher_labels_and_same_init_mixed_projection() {
    use crate::{data::Target, evaluation::mixed_panel_target};
    use symmetry_oracle::{MixedTargetProfile, reference_mixed_target_for};
    let (model, _) = public_routing_fixture();
    let old = Target::MixedForwardReverse;
    let new = Target::MixedForwardReverseNovel;
    assert_eq!(
        new.mixed_coefficients().unwrap(),
        MixedTargetProfile::Novel.coefficients()
    );
    let mut dataset = Dataset::new(8, Partition::Development, 818).unwrap();
    let panel = (0..16).map(|_| dataset.next().unwrap()).collect::<Vec<_>>();
    for row in &panel {
        let tokens = row
            .codes()
            .iter()
            .map(|code| code.map(|v| (2. * v as f64 - 15.) / 85_f64.sqrt()))
            .collect::<Vec<_>>();
        let expected = reference_mixed_target_for(&tokens, MixedTargetProfile::Novel).unwrap();
        let actual = new.targets(row).unwrap();
        for (&a, b) in actual.iter().zip(expected) {
            close(f64::from(a), b, 3e-7);
        }
        assert_ne!(actual, old.targets(row).unwrap());
    }
    assert!(new.validate(6).is_err());
    let before = Training::new_target(model.clone(), optimizer(), old, 818, 2, 3).unwrap();
    let after = Training::new_target(model.clone(), optimizer(), new, 818, 2, 3).unwrap();
    same_f32_bits(before.model().parameters(), after.model().parameters());
    for row in &panel {
        same_f32_bits(
            &before.model().predict(&row.values()).unwrap(),
            &after.model().predict(&row.values()).unwrap(),
        );
    }
    let old_metrics =
        mixed_panel_target(before.model(), old, &panel, Partition::Development).unwrap();
    let new_metrics =
        mixed_panel_target(after.model(), new, &panel, Partition::Development).unwrap();
    assert_eq!(old_metrics.metrics.gram, new_metrics.metrics.gram);
    assert_eq!(old_metrics.metrics.raw_inner, new_metrics.metrics.raw_inner);
    assert_eq!(
        old_metrics.metrics.coefficients,
        new_metrics.metrics.coefficients
    );
    assert_eq!(
        old_metrics.metrics.prediction_power,
        new_metrics.metrics.prediction_power
    );
    assert_ne!(old_metrics.metrics.mse, new_metrics.metrics.mse);
}

#[test]
fn revision005_checkpoint_profiles_isolated_and_historical_bytes_unchanged() {
    use crate::data::Target;
    use sha2::{Digest, Sha256};
    let model = Model::new(
        Config {
            sequence: 8,
            width: 4,
            heads: 2,
            layers: 2,
            inner: 6,
            relation: Relation::Ring,
            position_values: PositionValues::Absolute,
        },
        723,
    )
    .unwrap();
    let opt = optimizer();
    let old =
        Training::new_target(model.clone(), opt, Target::MixedForwardReverse, 724, 2, 3).unwrap();
    let new =
        Training::new_target(model, opt, Target::MixedForwardReverseNovel, 724, 2, 3).unwrap();
    assert_eq!(old.encode_checkpoint().len(), 4356);
    // Independently compiled pre-edit zero-step TSCP2 witness.
    assert_eq!(
        old.fingerprint()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>(),
        "99b35f02fed9008f6ef29cdb330668de6f4fbe7d12d99222894bfdcd56d36ac8"
    );
    assert!(new.encode_checkpoint().starts_with(b"TSCP3:f32-cpu\0"));
    assert!(Training::resume_bytes(&old, &new.encode_checkpoint(), new.fingerprint()).is_err());
    assert!(Training::resume_bytes(&new, &old.encode_checkpoint(), old.fingerprint()).is_err());
    assert_eq!(
        Training::resume_bytes(&new, &new.encode_checkpoint(), new.fingerprint())
            .unwrap()
            .encode_checkpoint(),
        new.encode_checkpoint()
    );
    let mut forged = new.encode_checkpoint();
    forged.truncate(forged.len() - 32);
    let tag = b"directional-mixture-005\0";
    let offset = forged.windows(tag.len()).position(|v| v == tag).unwrap() + tag.len();
    let coefficients = Target::MixedForwardReverseNovel
        .mixed_coefficients()
        .unwrap();
    for (i, c) in coefficients.iter().enumerate() {
        assert_eq!(
            &forged[offset + 8 * i..offset + 8 * (i + 1)],
            &c.to_bits().to_le_bytes()
        );
    }
    forged[offset..offset + 8].copy_from_slice(&0.6_f64.to_bits().to_le_bytes());
    let mut hash = Sha256::new();
    hash.update(b"transformer-symmetry:training-state:v1\0");
    hash.update(&forged);
    let digest: [u8; 32] = hash.finalize().into();
    forged.extend_from_slice(&digest);
    assert!(Training::resume_bytes(&new, &forged, digest).is_err());
}

#[test]
fn revision006_static_supports_match_independent_f64_and_forbidden_gradients() {
    use crate::model::{AttentionSchedule, AttentionSupport};
    use AttentionSupport::{CircularWindow, Global};
    let c = Config {
        sequence: 8,
        width: 4,
        heads: 2,
        layers: 2,
        inner: 6,
        relation: Relation::Ring,
        position_values: PositionValues::None,
    };
    let local = CircularWindow { radius: 1 };
    let input = (0..16)
        .map(|i| ((i * 7 % 23) as f32 - 11.) / 9.)
        .collect::<Vec<_>>();
    let labels = [0.1, -0.2, 0.3, 0.4, -0.5, 0.6, 0.7, -0.8];
    let mut dense = Model::new(c.clone(), 6173).unwrap();
    dense.initialize_signed_lag_cue(1, 1.5).unwrap();
    let mut explicit = Model::new_with_schedule(
        c.clone(),
        6173,
        AttentionSchedule::TwoLayer([Global, Global]),
    )
    .unwrap();
    explicit.initialize_signed_lag_cue(1, 1.5).unwrap();
    assert_eq!(
        dense.predict(&input).unwrap(),
        explicit.predict(&input).unwrap()
    );
    assert_eq!(
        dense.loss_gradient(&input, &labels).unwrap(),
        explicit.loss_gradient(&input, &labels).unwrap()
    );
    for supports in [[Global, local], [local, Global], [local, local]] {
        let mut model =
            Model::new_with_schedule(c.clone(), 6173, AttentionSchedule::TwoLayer(supports))
                .unwrap();
        model.initialize_signed_lag_cue(1, 1.5).unwrap();
        assert_eq!(model.parameters(), dense.parameters());
        assert_eq!(
            model.attention_schedule().pair_count(&c),
            if supports == [local, local] { 48 } else { 88 }
        );
        let (actual, trace) = model.predict_with_attention(&input).unwrap();
        let parameters = model
            .parameters()
            .iter()
            .map(|&x| x as f64)
            .collect::<Vec<_>>();
        let reference = oracle(&model, &parameters, &input);
        for (&x, y) in actual.iter().zip(reference) {
            close(x as f64, y, 4e-5);
        }
        let (_, gradient) = model.loss_gradient(&input, &labels).unwrap();
        for layer in 0..2 {
            for head in 0..2 {
                for query in 0..8 {
                    let row = &trace.probabilities[((layer * 2 + head) * 8 + query) * 8
                        ..((layer * 2 + head) * 8 + query + 1) * 8];
                    close(row.iter().map(|&x| x as f64).sum(), 1., 1e-6);
                    for (key, &p) in row.iter().enumerate() {
                        let j = query.abs_diff(key);
                        if supports[layer] == local && j.min(8 - j) > 1 {
                            assert_eq!(p.to_bits(), 0);
                        }
                    }
                }
            }
            if supports[layer] == local {
                let bias = model
                    .tensors()
                    .iter()
                    .find(|t| t.name == format!("block/{layer}/bias"))
                    .unwrap();
                for head in 0..2 {
                    for lag in 2..7 {
                        assert_eq!(gradient[bias.range.start + head * 8 + lag], 0.);
                    }
                }
                // A forbidden slot has no effect even under a huge finite bias.
                let mut changed = model.clone();
                let mut w = changed.parameters().to_vec();
                w[bias.range.start + 3] = 1000.;
                changed.replace_parameters(w).unwrap();
                assert_eq!(actual, changed.predict(&input).unwrap());
                // Finite differences of one allowed bias and Q/V parameter.
                let q = model
                    .tensors()
                    .iter()
                    .find(|t| t.name == format!("block/{layer}/q"))
                    .unwrap();
                let v = model
                    .tensors()
                    .iter()
                    .find(|t| t.name == format!("block/{layer}/v"))
                    .unwrap();
                for idx in [bias.range.start + 1, q.range.start + 3, v.range.start + 3] {
                    let mut above = parameters.clone();
                    let mut below = parameters.clone();
                    let delta = 1e-5;
                    above[idx] += delta;
                    below[idx] -= delta;
                    let loss = |p: &[f64]| {
                        oracle(&model, p, &input)
                            .iter()
                            .zip(labels)
                            .map(|(x, y)| (x - y as f64).powi(2))
                            .sum::<f64>()
                            / 8.
                    };
                    let expected = (loss(&above) - loss(&below)) / (2. * delta);
                    close(gradient[idx] as f64, expected, 1e-4 + expected.abs() * 5e-4);
                }
            }
        }
        assert!(
            Training::new_target(
                model.clone(),
                optimizer(),
                crate::data::Target::MixedForwardReverse,
                6174,
                2,
                1
            )
            .is_err()
        );
    }
}

#[test]
fn revision006_two_local_forbidden_source_and_ring_translation_witness() {
    use crate::model::{AttentionSchedule, AttentionSupport};
    let local = AttentionSupport::CircularWindow { radius: 1 };
    let c = Config {
        sequence: 8,
        width: 4,
        heads: 2,
        layers: 2,
        inner: 6,
        relation: Relation::Ring,
        position_values: PositionValues::None,
    };
    let mut model =
        Model::new_with_schedule(c.clone(), 6175, AttentionSchedule::TwoLayer([local, local]))
            .unwrap();
    model.initialize_signed_lag_cue(1, 1.5).unwrap();
    let input = (0..16)
        .map(|i| ((i * 3 % 17) as f32 - 8.) / 6.)
        .collect::<Vec<_>>();
    let prediction = model.predict(&input).unwrap();
    let mut changed = input.clone();
    for site in [3, 4, 5] {
        changed[2 * site] += 2.3;
        changed[2 * site + 1] -= 1.1;
    }
    assert_eq!(
        prediction[0].to_bits(),
        model.predict(&changed).unwrap()[0].to_bits()
    );
    let rotate = |x: &[f32]| {
        (0..8)
            .flat_map(|i| [x[2 * ((i + 7) % 8)], x[2 * ((i + 7) % 8) + 1]])
            .collect::<Vec<_>>()
    };
    let rotated = model.predict(&rotate(&input)).unwrap();
    for i in 0..8 {
        close(rotated[i] as f64, prediction[(i + 7) % 8] as f64, 2e-5);
    }
    // The mask itself remains circulant even if absolute coordinate values
    // are free. The network class then has no forced rotation equivariance.
    let mut absolute = Model::new_with_schedule(
        Config {
            position_values: PositionValues::Absolute,
            ..c
        },
        6175,
        AttentionSchedule::TwoLayer([local, local]),
    )
    .unwrap();
    absolute.initialize_signed_lag_cue(1, 1.5).unwrap();
    let mut weights = absolute.parameters().to_vec();
    let pos = absolute
        .tensors()
        .iter()
        .find(|t| t.name == "positions")
        .unwrap();
    weights[pos.range.start] = 2.;
    absolute.replace_parameters(weights).unwrap();
    let p = absolute.predict(&input).unwrap();
    let q = absolute.predict(&rotate(&input)).unwrap();
    assert!((0..8).any(|i| (q[i] - p[(i + 7) % 8]).abs() > 1e-3));
}

#[test]
fn revision006_radial_label_parity_and_three_arm_initial_prediction_identity() {
    use crate::{data::Target, evaluation::mixed_panel_target};
    use symmetry_oracle::{MixedTargetProfile, reference_mixed_target_for};
    let (model, _) = public_routing_fixture();
    let profiles = [
        (Target::MixedForwardReverse, MixedTargetProfile::Original),
        (Target::MixedForwardReverseNovel, MixedTargetProfile::Novel),
        (
            Target::MixedForwardReverseRadial,
            MixedTargetProfile::Radial,
        ),
    ];
    let mut dataset = Dataset::new(8, Partition::Development, 919).unwrap();
    let panel = (0..16).map(|_| dataset.next().unwrap()).collect::<Vec<_>>();
    let states = profiles.map(|(target, _)| {
        Training::new_target(model.clone(), optimizer(), target, 919, 2, 3).unwrap()
    });
    for row in &panel {
        let tokens = row
            .codes()
            .iter()
            .map(|code| code.map(|v| (2. * v as f64 - 15.) / 85_f64.sqrt()))
            .collect::<Vec<_>>();
        let mut labels = Vec::new();
        for ((target, profile), state) in profiles.iter().zip(&states) {
            assert_eq!(target.mixed_coefficients().unwrap(), profile.coefficients());
            let expected = reference_mixed_target_for(&tokens, *profile).unwrap();
            let actual = target.targets(row).unwrap();
            for (&a, b) in actual.iter().zip(expected) {
                close(f64::from(a), b, 3e-7);
            }
            labels.push(actual);
            same_f32_bits(states[0].model().parameters(), state.model().parameters());
            same_f32_bits(
                &states[0].model().predict(&row.values()).unwrap(),
                &state.model().predict(&row.values()).unwrap(),
            );
        }
        let scale = (2_f64 / 3.).sqrt();
        for (&radial, &novel) in labels[2].iter().zip(&labels[1]) {
            close(f64::from(radial), scale * f64::from(novel), 3e-7);
        }
    }
    let metrics = profiles
        .iter()
        .zip(&states)
        .map(|((target, _), state)| {
            mixed_panel_target(state.model(), *target, &panel, Partition::Development).unwrap()
        })
        .collect::<Vec<_>>();
    for report in &metrics[1..] {
        assert_eq!(report.metrics.gram, metrics[0].metrics.gram);
        assert_eq!(report.metrics.raw_inner, metrics[0].metrics.raw_inner);
        assert_eq!(report.metrics.coefficients, metrics[0].metrics.coefficients);
        assert_eq!(
            report.metrics.prediction_power,
            metrics[0].metrics.prediction_power
        );
    }
    assert_ne!(metrics[0].metrics.mse, metrics[2].metrics.mse);
    assert_ne!(metrics[1].metrics.mse, metrics[2].metrics.mse);
    let scale = (2_f64 / 3.).sqrt();
    close(
        metrics[2].metrics.target_power,
        scale * scale * metrics[1].metrics.target_power,
        1e-12,
    );
    assert!(Target::MixedForwardReverseRadial.validate(6).is_err());
}

#[test]
fn revision006_checkpoint_profiles_distinct_and_tscp3_golden_unchanged() {
    use crate::data::Target;
    use sha2::{Digest, Sha256};
    let model = Model::new(
        Config {
            sequence: 8,
            width: 4,
            heads: 2,
            layers: 2,
            inner: 6,
            relation: Relation::Ring,
            position_values: PositionValues::Absolute,
        },
        723,
    )
    .unwrap();
    let opt = optimizer();
    let states = [
        Target::Primary(Teacher {
            power: [0., 1., 0.],
            lag: 1,
        }),
        Target::MixedForwardReverse,
        Target::MixedForwardReverseNovel,
        Target::MixedForwardReverseRadial,
    ]
    .map(|target| Training::new_target(model.clone(), opt, target, 724, 2, 3).unwrap());
    assert_eq!(states[2].encode_checkpoint().len(), 4356);
    // Independent pre-edit TSCP3 golden bytes.
    assert_eq!(
        states[2]
            .fingerprint()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>(),
        "b263dde89ce7a0d53c59ac3b35ca91e778ac17adb0ab0e20cbe5d080873e99ad"
    );
    assert!(
        states[3]
            .encode_checkpoint()
            .starts_with(b"TSCP4:f32-cpu\0")
    );
    for (i, a) in states.iter().enumerate() {
        for (j, b) in states.iter().enumerate() {
            let resumed = Training::resume_bytes(a, &b.encode_checkpoint(), b.fingerprint());
            assert_eq!(resumed.is_ok(), i == j);
        }
    }
    let radial = &states[3];
    let mut forged = radial.encode_checkpoint();
    forged.truncate(forged.len() - 32);
    let tag = b"directional-mixture-006\0";
    let offset = forged.windows(tag.len()).position(|v| v == tag).unwrap() + tag.len();
    let coefficients = Target::MixedForwardReverseRadial
        .mixed_coefficients()
        .unwrap();
    for (i, c) in coefficients.iter().enumerate() {
        assert_eq!(
            &forged[offset + 8 * i..offset + 8 * (i + 1)],
            &c.to_bits().to_le_bytes()
        );
    }
    forged[offset..offset + 8].copy_from_slice(&0.2_f64.to_bits().to_le_bytes());
    let mut hash = Sha256::new();
    hash.update(b"transformer-symmetry:training-state:v1\0");
    hash.update(&forged);
    let digest: [u8; 32] = hash.finalize().into();
    forged.extend_from_slice(&digest);
    assert!(Training::resume_bytes(radial, &forged, digest).is_err());
}

#[test]
fn revision007_shared_nonzero_native_rotation_and_reynolds_orbit_witness() {
    use crate::data::Target;
    use symmetry_oracle::{MixedTargetProfile, cyclic_reynolds, reference_mixed_target_for};
    let c = Config {
        sequence: 8,
        width: 4,
        heads: 2,
        layers: 2,
        inner: 6,
        relation: Relation::Ring,
        position_values: PositionValues::Shared,
    };
    let mut shared = Model::new(c.clone(), 723).unwrap();
    let mut absolute = Model::new(
        Config {
            position_values: PositionValues::Absolute,
            ..c
        },
        723,
    )
    .unwrap();
    shared.initialize_signed_lag_cue(1, 1.5).unwrap();
    absolute.initialize_signed_lag_cue(1, 1.5).unwrap();
    let shared_pos = shared
        .tensors()
        .iter()
        .find(|t| t.name == "positions")
        .unwrap()
        .range
        .clone();
    let absolute_pos = absolute
        .tensors()
        .iter()
        .find(|t| t.name == "positions")
        .unwrap()
        .range
        .clone();
    let values = [0.6_f32, -0.4, 0.3, -0.2];
    let mut shared_weights = shared.parameters().to_vec();
    shared_weights[shared_pos].copy_from_slice(&values);
    shared.replace_parameters(shared_weights).unwrap();
    let mut tied_weights = absolute.parameters().to_vec();
    let position_scale = 1.0 / (8_f32).sqrt();
    for row in tied_weights[absolute_pos.clone()].chunks_exact_mut(4) {
        for (v, w) in row.iter_mut().zip(values) {
            *v = position_scale * w;
        }
    }
    absolute.replace_parameters(tied_weights.clone()).unwrap();
    let row = Content::new(vec![
        [0, 15],
        [3, 12],
        [4, 2],
        [5, 11],
        [8, 3],
        [15, 7],
        [9, 0],
        [1, 14],
    ])
    .unwrap();
    let input = row.values();
    // Shared = tied absolute subspace under the orthonormal scale;
    // a nonzero shared parameter does not introduce a fixed site marker.
    same_f32_bits(
        &shared.predict(&input).unwrap(),
        &absolute.predict(&input).unwrap(),
    );
    // The map from the shared coordinate to the tied absolute subspace
    // is an isometry. Its ordinary gradient pullback sums absolute rows
    // with 1/sqrt(n); this is not a claim that AdamW projects trajectories.
    let target = Target::MixedForwardReverse.targets(&row).unwrap();
    let (shared_loss, shared_gradient) = shared.loss_gradient(&input, &target).unwrap();
    let (absolute_loss, absolute_gradient) = absolute.loss_gradient(&input, &target).unwrap();
    assert_eq!(shared_loss.to_bits(), absolute_loss.to_bits());
    let shared_position = shared
        .tensors()
        .iter()
        .find(|t| t.name == "positions")
        .unwrap();
    let abs_position = absolute
        .tensors()
        .iter()
        .find(|t| t.name == "positions")
        .unwrap();
    for feature in 0..4 {
        let expected = (0..8)
            .map(|i| f64::from(absolute_gradient[abs_position.range.start + i * 4 + feature]))
            .sum::<f64>()
            * f64::from(position_scale);
        close(
            f64::from(shared_gradient[shared_position.range.start + feature]),
            expected,
            2e-5,
        );
    }
    // Untying a single absolute position creates a concrete counterexample
    // to forced equivariance of that model family, rather than a theorem
    // that every Absolute model must be non-equivariant.
    tied_weights[absolute_pos.start] += 2.;
    absolute.replace_parameters(tied_weights).unwrap();
    let sp = shared
        .parameters()
        .iter()
        .map(|&v| f64::from(v))
        .collect::<Vec<_>>();
    let ap = absolute
        .parameters()
        .iter()
        .map(|&v| f64::from(v))
        .collect::<Vec<_>>();
    let mut shared_orbit = [[0.; 8]; 8];
    let mut abs_orbit = [[0.; 8]; 8];
    let mut shared_native = [[0.; 8]; 8];
    for g in 0..8 {
        let rotated = row
            .permute(&(0..8).map(|i| (i + 8 - g) % 8).collect::<Vec<_>>())
            .unwrap();
        let x = rotated.values();
        let native = shared.predict(&x).unwrap();
        let native_abs = absolute.predict(&x).unwrap();
        let reference = oracle(&shared, &sp, &x);
        let reference_abs = oracle(&absolute, &ap, &x);
        for i in 0..8 {
            close(f64::from(native[i]), reference[i], 2e-5);
            close(f64::from(native_abs[i]), reference_abs[i], 2e-5);
            shared_orbit[g][i] = reference[i];
            shared_native[g][i] = f64::from(native[i]);
            abs_orbit[g][i] = reference_abs[i];
        }
    }
    let tokens = row
        .codes()
        .iter()
        .map(|c| c.map(|v| (2. * v as f64 - 15.) / 85_f64.sqrt()))
        .collect::<Vec<_>>();
    for (profile, training_target) in [
        (MixedTargetProfile::Original, Target::MixedForwardReverse),
        (MixedTargetProfile::Novel, Target::MixedForwardReverseNovel),
    ] {
        let label: [f64; 8] = reference_mixed_target_for(&tokens, profile)
            .unwrap()
            .try_into()
            .unwrap();
        let train = training_target.targets(&row).unwrap();
        for (a, b) in train.iter().zip(label) {
            close(f64::from(*a), b, 3e-7);
        }
        for g in 0..8 {
            let rotate = (0..8).map(|i| (i + 8 - g) % 8).collect::<Vec<_>>();
            let rotated = row.permute(&rotate).unwrap();
            let rotated_tokens = rotate.iter().map(|&i| tokens[i]).collect::<Vec<_>>();
            let y = reference_mixed_target_for(&rotated_tokens, profile).unwrap();
            let y_train = training_target.targets(&rotated).unwrap();
            for i in 0..8 {
                close(y[i], label[rotate[i]], 2e-12);
                close(f64::from(y_train[i]), label[rotate[i]], 3e-7);
                close(shared_orbit[g][i], shared_orbit[0][rotate[i]], 2e-12);
                close(shared_native[g][i], shared_native[0][rotate[i]], 2e-5);
            }
        }
        let sr = cyclic_reynolds(&shared_orbit, &label).unwrap();
        let native = cyclic_reynolds(&shared_native, &label).unwrap();
        let unequal = cyclic_reynolds(&abs_orbit, &label).unwrap();
        assert!(sr.orbit_variance < 1e-24);
        assert!(native.orbit_variance < 1e-10);
        assert!(unequal.orbit_variance > 1e-5);
        close(
            unequal.orbit_mse,
            unequal.projected_mse + unequal.orbit_variance,
            2e-12,
        );
        close(
            unequal.mean_pairwise_defect,
            2. * unequal.orbit_variance,
            2e-12,
        );
    }
}

#[test]
fn revision007_matched_init_only_position_shape_and_checkpoint_compatibility() {
    use crate::data::Target;
    let c = Config {
        sequence: 8,
        width: 4,
        heads: 2,
        layers: 2,
        inner: 6,
        relation: Relation::Ring,
        position_values: PositionValues::Shared,
    };
    let mut shared = Model::new(c.clone(), 723).unwrap();
    let mut absolute = Model::new(
        Config {
            position_values: PositionValues::Absolute,
            ..c
        },
        723,
    )
    .unwrap();
    shared.initialize_signed_lag_cue(1, 1.5).unwrap();
    absolute.initialize_signed_lag_cue(1, 1.5).unwrap();
    // Named streams do not consume parameters by flat array order.
    // The intervention changes only the native position parameterization.
    for (a, b) in shared.tensors().iter().zip(absolute.tensors()) {
        assert_eq!(a.name, b.name);
        assert_eq!(a.decay, b.decay);
        if a.name == "positions" {
            assert_eq!((a.rows, a.columns), (1, 4));
            assert_eq!((b.rows, b.columns), (8, 4));
            assert!(
                shared.parameters()[a.range.clone()]
                    .iter()
                    .all(|&x| x == 0.)
            );
            assert!(
                absolute.parameters()[b.range.clone()]
                    .iter()
                    .all(|&x| x == 0.)
            );
        } else {
            assert_eq!((a.rows, a.columns), (b.rows, b.columns));
            same_f32_bits(
                &shared.parameters()[a.range.clone()],
                &absolute.parameters()[b.range.clone()],
            );
        }
    }
    assert_eq!(
        absolute.active_parameters() - shared.active_parameters(),
        7 * 4
    );
    let opt = optimizer();
    let states = [
        Training::new_target(shared.clone(), opt, Target::MixedForwardReverse, 724, 2, 3).unwrap(),
        Training::new_target(shared, opt, Target::MixedForwardReverseNovel, 724, 2, 3).unwrap(),
        Training::new_target(
            absolute.clone(),
            opt,
            Target::MixedForwardReverse,
            724,
            2,
            3,
        )
        .unwrap(),
        Training::new_target(absolute, opt, Target::MixedForwardReverseNovel, 724, 2, 3).unwrap(),
    ];
    // These are independently captured from the pre-edit executable, not
    // hashes invented by the new encoding. The existing position tag and
    // target tag distinguish all four pairs without a protocol rewrite.
    let golden = [
        (
            4020,
            "46b69c532b60fc61a1088d5ce9aacccddee291ee90401e4518d2ff05de2eb18d",
        ),
        (
            4020,
            "164f47bc104ea2616d1aaaf068d572608df272fd194b8bdcd0f2521a62ce9ee6",
        ),
        (
            4356,
            "38ce7db5d599be6c611cba462aa922a23b4d4fd0bba5cf1c919c74b53eca077f",
        ),
        (
            4356,
            "4c70774bf29789541233e3dcf29b6cfcb6b90060b3027538460085f936f22367",
        ),
    ];
    let mut dataset = Dataset::new(8, Partition::Development, 8181).unwrap();
    for state in &states[1..] {
        let row = dataset.next().unwrap();
        same_f32_bits(
            &states[0].model().predict(&row.values()).unwrap(),
            &state.model().predict(&row.values()).unwrap(),
        );
    }
    for (index, state) in states.iter().enumerate() {
        assert_eq!(state.encode_checkpoint().len(), golden[index].0);
        assert_eq!(
            state
                .fingerprint()
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect::<String>(),
            golden[index].1
        );
        assert!(state.encode_checkpoint().starts_with(if index % 2 == 0 {
            b"TSCP2:f32-cpu\0"
        } else {
            b"TSCP3:f32-cpu\0"
        }));
        for (j, other) in states.iter().enumerate() {
            assert_eq!(
                Training::resume_bytes(state, &other.encode_checkpoint(), other.fingerprint())
                    .is_ok(),
                index == j
            );
        }
    }
}

#[test]
fn revision008_radius_two_forward_gradient_support_and_initial_softmax_restriction() {
    use crate::data::Target;
    use crate::model::{AttentionSchedule, AttentionSupport, RoutingRegime, ScoreRegime};
    use symmetry_oracle::attention_graph::{LayerSupport, mask, masked_softmax};
    let config = Config {
        sequence: 8,
        width: 4,
        heads: 2,
        layers: 2,
        inner: 6,
        relation: Relation::Ring,
        position_values: PositionValues::Shared,
    };
    let local = AttentionSupport::CircularWindow { radius: 2 };
    let schedule = AttentionSchedule::TwoLayer([local, local]);
    let mut dense = Model::new(config.clone(), 819).unwrap();
    let mut sparse = Model::new_with_schedule(config, 819, schedule).unwrap();
    dense.initialize_signed_lag_cue(1, 1.5).unwrap();
    sparse.initialize_signed_lag_cue(1, 1.5).unwrap();
    same_f32_bits(dense.parameters(), sparse.parameters());
    let row = Content::new(vec![
        [0, 15],
        [3, 12],
        [4, 2],
        [5, 11],
        [8, 3],
        [15, 7],
        [9, 0],
        [1, 14],
    ])
    .unwrap();
    let input = row.values();
    let (dscore, dbias) = dense.first_layer_raw_scores(&input).unwrap();
    let (lscore, lbias) = sparse.first_layer_raw_scores(&input).unwrap();
    same_f32_bits(&dscore, &lscore);
    same_f32_bits(&dbias, &lbias);
    let (_, dprob) = dense.predict_with_attention(&input).unwrap();
    let (actual, lprob) = sparse.predict_with_attention(&input).unwrap();
    let allowed = mask(LayerSupport::LocalRadiusTwo);
    for layer in 0..2 {
        for head in 0..2 {
            for query in 0..8 {
                let start = ((layer * 2 + head) * 8 + query) * 8;
                let restricted = &lprob.probabilities[start..start + 8];
                close(restricted.iter().map(|&x| f64::from(x)).sum(), 1., 1e-6);
                for key in 0..8 {
                    if !allowed[query][key] {
                        assert_eq!(restricted[key].to_bits(), 0);
                    }
                }
                if layer == 0 {
                    let full = &dprob.probabilities[start..start + 8];
                    let logits = std::array::from_fn(|j| {
                        f64::from(dscore[start + j]) + f64::from(dbias[start + j])
                    });
                    let expected = masked_softmax(logits, allowed[query]).unwrap();
                    let visible_mass = full
                        .iter()
                        .enumerate()
                        .filter(|(j, _)| allowed[query][*j])
                        .map(|(_, x)| f64::from(*x))
                        .sum::<f64>();
                    assert!(visible_mass > 0. && visible_mass < 1.);
                    assert!(restricted[(query + 1) % 8] > full[(query + 1) % 8]);
                    for j in 0..8 {
                        close(f64::from(restricted[j]), expected[j], 2e-6);
                        if allowed[query][j] {
                            close(
                                f64::from(restricted[j]),
                                f64::from(full[j]) / visible_mass,
                                2e-6,
                            );
                        }
                    }
                }
            }
        }
    }
    let params = sparse
        .parameters()
        .iter()
        .map(|&x| f64::from(x))
        .collect::<Vec<_>>();
    for (&a, b) in actual.iter().zip(oracle(&sparse, &params, &input)) {
        close(f64::from(a), b, 4e-5);
    }
    for g in 0..8 {
        let rotated = row
            .permute(&(0..8).map(|i| (i + 8 - g) % 8).collect::<Vec<_>>())
            .unwrap();
        let output = sparse.predict(&rotated.values()).unwrap();
        for i in 0..8 {
            close(
                f64::from(output[i]),
                f64::from(actual[(i + 8 - g) % 8]),
                2e-5,
            );
        }
    }
    // The full two-hop graph is reachable; this check does NOT assert
    // absent end-to-end remote-token influence. Only masked pair slots
    // are invariant, and each denied bias gradient is exactly zero.
    for target in [
        Target::MixedForwardReverse,
        Target::MixedForwardReverseNovel,
    ] {
        let labels = target.targets(&row).unwrap();
        let (_, gradient) = sparse.loss_gradient(&input, &labels).unwrap();
        let objective = |p: &[f64]| {
            oracle(&sparse, p, &input)
                .iter()
                .zip(&labels)
                .map(|(x, y)| (x - f64::from(*y)).powi(2))
                .sum::<f64>()
                / 8.
        };
        for idx in 0..params.len() {
            let mut plus = params.clone();
            let mut minus = params.clone();
            plus[idx] += 1e-5;
            minus[idx] -= 1e-5;
            let expected = (objective(&plus) - objective(&minus)) / (2e-5);
            close(
                f64::from(gradient[idx]),
                expected,
                3e-4 + expected.abs() * 2e-4,
            );
        }
        for layer in 0..2 {
            let bias = sparse
                .tensors()
                .iter()
                .find(|t| t.name == format!("block/{layer}/bias"))
                .unwrap();
            for head in 0..2 {
                for lag in [3, 4, 5] {
                    assert_eq!(gradient[bias.range.start + head * 8 + lag], 0.);
                }
            }
        }
    }
    let mut changed = sparse.clone();
    let mut w = changed.parameters().to_vec();
    for t in changed
        .tensors()
        .iter()
        .filter(|t| t.name.ends_with("/bias"))
    {
        for h in 0..2 {
            for lag in [3, 4, 5] {
                w[t.range.start + h * 8 + lag] = 1000.;
            }
        }
    }
    changed.replace_parameters(w).unwrap();
    same_f32_bits(&actual, &changed.predict(&input).unwrap());
    assert!(
        sparse
            .routing_prediction(&input, RoutingRegime::Identity)
            .is_err()
    );
    assert!(
        sparse
            .score_prediction(&dense, &input, ScoreRegime::Identity)
            .is_err()
    );
}

#[test]
fn revision008_mask_checkpoint_work_resume_and_denied_bias_unchanged() {
    use crate::{
        data::Target,
        model::{AttentionSchedule, AttentionSupport},
        optimizer::Work,
    };
    use sha2::{Digest, Sha256};
    let config = Config {
        sequence: 8,
        width: 4,
        heads: 2,
        layers: 2,
        inner: 6,
        relation: Relation::Ring,
        position_values: PositionValues::Shared,
    };
    let local = AttentionSupport::CircularWindow { radius: 2 };
    let schedule = AttentionSchedule::TwoLayer([local, local]);
    let mut dense = Model::new(config.clone(), 723).unwrap();
    let mut sparse = Model::new_with_schedule(config.clone(), 723, schedule).unwrap();
    dense.initialize_signed_lag_cue(1, 1.5).unwrap();
    sparse.initialize_signed_lag_cue(1, 1.5).unwrap();
    let mut mask_hash = Sha256::new();
    mask_hash.update(b"transformer-symmetry:attention-mask:v1\0");
    mask_hash.update(symmetry_oracle::attention_graph::mask_commitment_bytes(
        symmetry_oracle::attention_graph::Schedule::LLRadiusTwo,
        2,
    ));
    let expected_mask: [u8; 32] = mask_hash.finalize().into();
    assert_eq!(schedule.mask_identity(&config).unwrap(), expected_mask);
    let exact = Config {
        width: 32,
        heads: 4,
        inner: 64,
        ..config.clone()
    };
    let gg = Work::expected(&exact, AttentionSchedule::Dense, 32, 128).unwrap();
    let ll = Work::expected(&exact, schedule, 32, 128).unwrap();
    assert_eq!(gg.forward_macs, 573571072);
    assert_eq!(ll.forward_macs, 560988160);
    assert_eq!(gg.backward_macs, 2 * gg.forward_macs);
    assert_eq!(ll.backward_macs, 2 * ll.forward_macs);
    assert_eq!(ll.processed_examples, 4096);
    assert_eq!(ll.unique_orbits, 4096);
    assert!(Work::expected(&exact, schedule, 65, 128).is_err());
    assert!(Work::expected(&exact, schedule, 32, 4097).is_err());
    let mut states = Vec::new();
    for target in [
        Target::MixedForwardReverse,
        Target::MixedForwardReverseNovel,
    ] {
        let old = Training::new_target(dense.clone(), optimizer(), target, 724, 2, 3).unwrap();
        let initial = Training::new_target(sparse.clone(), optimizer(), target, 724, 2, 3).unwrap();
        assert!(initial.encode_checkpoint().starts_with(b"TSCP5:f32-cpu\0"));
        assert_ne!(initial.fingerprint(), old.fingerprint());
        assert!(
            Training::resume_bytes(&old, &initial.encode_checkpoint(), initial.fingerprint())
                .is_err()
        );
        assert!(
            Training::resume_bytes(&initial, &old.encode_checkpoint(), old.fingerprint()).is_err()
        );
        let mut forged = initial.encode_checkpoint();
        forged.truncate(forged.len() - 32);
        let tag = b"circular-ll-r2-008\0";
        let offset = forged.windows(tag.len()).position(|v| v == tag).unwrap() + tag.len();
        assert_eq!(&forged[offset..offset + 32], &expected_mask);
        forged[offset] ^= 1;
        let mut hash = Sha256::new();
        hash.update(b"transformer-symmetry:training-state:v1\0");
        hash.update(&forged);
        let digest: [u8; 32] = hash.finalize().into();
        forged.extend_from_slice(&digest);
        assert!(Training::resume_bytes(&initial, &forged, digest).is_err());
        // Tiny public synthetic correctness update, not scientific run.
        let mut trained = initial.clone();
        trained.update().unwrap();
        assert_eq!(
            trained.work(),
            Work::expected(&config, schedule, 2, 1).unwrap()
        );
        for t in sparse
            .tensors()
            .iter()
            .filter(|t| t.name.ends_with("/bias"))
        {
            for h in 0..2 {
                for lag in [3, 4, 5] {
                    let idx = t.range.start + h * 8 + lag;
                    assert_eq!(
                        sparse.parameters()[idx].to_bits(),
                        trained.model().parameters()[idx].to_bits()
                    );
                }
            }
        }
        let restored = Training::resume_bytes(
            &initial,
            &trained.encode_checkpoint(),
            trained.fingerprint(),
        )
        .unwrap();
        assert_eq!(restored.encode_checkpoint(), trained.encode_checkpoint());
        let mut resumed = restored;
        assert_eq!(
            resumed.update().unwrap().to_bits(),
            trained.update().unwrap().to_bits()
        );
        assert_eq!(resumed.encode_checkpoint(), trained.encode_checkpoint());
        states.push(initial);
    }
    assert!(
        Training::resume_bytes(
            &states[0],
            &states[1].encode_checkpoint(),
            states[1].fingerprint()
        )
        .is_err()
    );
    let wrong = Model::new_with_schedule(
        config.clone(),
        723,
        AttentionSchedule::TwoLayer([local, AttentionSupport::Global]),
    )
    .unwrap();
    assert!(
        Training::new_target(wrong, optimizer(), Target::MixedForwardReverse, 724, 2, 3).is_err()
    );
    assert!(
        Training::new_target(
            sparse,
            optimizer(),
            Target::MixedForwardReverseRadial,
            724,
            2,
            3
        )
        .is_err()
    );
}

#[test]
fn revision009_frozen_cross_support_preserves_exact_source_and_matches_independent_math() {
    use crate::{data::Target, evaluation::frozen_support_panel, model::FrozenSupport};
    let config = Config {
        sequence: 8,
        width: 4,
        heads: 2,
        layers: 2,
        inner: 6,
        relation: Relation::Ring,
        position_values: PositionValues::Shared,
    };
    let mut trained = Vec::new();
    let mut panel = Dataset::new(8, Partition::Development, 17000).unwrap();
    let panel = (0..128).map(|_| panel.next().unwrap()).collect::<Vec<_>>();
    let input = panel[0].values();
    for source in FrozenSupport::ALL {
        let mut model = Model::new_with_schedule(config.clone(), 17001, source.schedule()).unwrap();
        model.initialize_signed_lag_cue(1, 1.5).unwrap();
        for target in [
            Target::MixedForwardReverse,
            Target::MixedForwardReverseNovel,
        ] {
            let initial =
                Training::new_target(model.clone(), optimizer(), target, 17002, 2, 3).unwrap();
            let witness = initial.frozen_support_state_witness(&initial).unwrap();
            assert!(
                witness
                    .active_bias_mean_shift
                    .iter()
                    .all(|v| v.to_bits() == 0)
            );
            let mut state = initial.clone();
            for _ in 0..3 {
                state.update().unwrap();
            }
            let before = state.encode_checkpoint();
            let before_digest = state.fingerprint();
            let witness_after = state.frozen_support_state_witness(&initial).unwrap();
            assert_ne!(witness.named_state_digest, witness_after.named_state_digest);
            assert_eq!(witness_after.checkpoint, before_digest);
            assert_eq!(witness_after.dormant_raw_bits, witness.dormant_raw_bits);
            assert_eq!(
                witness.dormant_raw_bits.len(),
                if source == FrozenSupport::Ll2 { 12 } else { 0 }
            );
            for operator in FrozenSupport::ALL {
                let (actual, attention) = state
                    .model()
                    .predict_with_frozen_support(&input, operator)
                    .unwrap();
                // Test-only independently constructed model: reference receives
                // the same raw coordinates, not a rescaled/retargeted fit.
                let mut reference =
                    Model::new_with_schedule(config.clone(), 17001, operator.schedule()).unwrap();
                reference
                    .replace_parameters(state.model().parameters().to_vec())
                    .unwrap();
                let (expected, probs) = reference.predict_with_attention(&input).unwrap();
                same_f32_bits(&actual, &expected);
                same_f32_bits(&attention.probabilities, &probs.probabilities);
                let params = state
                    .model()
                    .parameters()
                    .iter()
                    .map(|&v| f64::from(v))
                    .collect::<Vec<_>>();
                for (&a, b) in actual.iter().zip(oracle(&reference, &params, &input)) {
                    close(f64::from(a), b, 4e-5);
                }
                if operator == source {
                    let (ordinary, ordinary_attention) =
                        state.model().predict_with_attention(&input).unwrap();
                    same_f32_bits(&actual, &ordinary);
                    same_f32_bits(&attention.probabilities, &ordinary_attention.probabilities);
                    let ordinary_panel = crate::evaluation::mixed_panel_target(
                        state.model(),
                        target,
                        &panel,
                        Partition::Development,
                    )
                    .unwrap();
                    let actual_panel = frozen_support_panel(
                        state.model(),
                        target,
                        &panel,
                        Partition::Development,
                        operator,
                    )
                    .unwrap();
                    assert_eq!(
                        ordinary_panel.metrics.mse.to_bits(),
                        actual_panel.metrics.mse.to_bits()
                    );
                    assert_eq!(
                        ordinary_panel.metrics.raw_inner,
                        actual_panel.metrics.raw_inner
                    );
                }
                assert!(
                    frozen_support_panel(
                        state.model(),
                        target,
                        &panel,
                        Partition::Discovery,
                        operator
                    )
                    .is_err()
                );
                assert_eq!(state.encode_checkpoint(), before);
                assert_eq!(state.fingerprint(), before_digest);
                assert_eq!(state.model().attention_schedule(), source.schedule());
                assert_eq!(
                    state.frozen_support_state_witness(&initial).unwrap(),
                    witness_after
                );
            }
            trained.push(initial);
        }
    }
    // Common t0 same operator predicts identically across training identity
    // and chart. Chart targets do not enter inference.
    for op in FrozenSupport::ALL {
        let reference = trained[0]
            .model()
            .predict_with_frozen_support(&input, op)
            .unwrap();
        for source in &trained[1..] {
            let actual = source
                .model()
                .predict_with_frozen_support(&input, op)
                .unwrap();
            same_f32_bits(&reference.0, &actual.0);
            same_f32_bits(&reference.1.probabilities, &actual.1.probabilities);
        }
    }
}

/// These are deterministic instrument-correctness checks, not acquisitions or
/// measurements of sample efficiency. They exercise the actual native model
/// and independent scalar reference at the registered architecture.
fn rank_one_q1_model(profile: PositionValues) -> Model {
    let mut model = Model::new(
        Config {
            sequence: 8,
            width: 32,
            heads: 4,
            layers: 2,
            inner: 64,
            relation: Relation::Ring,
            position_values: profile,
        },
        17,
    )
    .unwrap();
    model.initialize_signed_lag_cue(1, 1.5).unwrap();
    model
}

#[test]
fn q1_iso_profile_resource_initial_parity_and_checkpoint_identity() {
    use crate::{data::Target, model::AttentionSchedule, optimizer::Work};
    let profiles = [
        PositionValues::RankOneConstant,
        PositionValues::RankOneRampAligned,
        PositionValues::RankOneQuarterShifted,
    ];
    let models = profiles.map(rank_one_q1_model);
    let row = Content::new(vec![
        [0, 15],
        [1, 14],
        [2, 13],
        [3, 12],
        [4, 11],
        [5, 10],
        [6, 9],
        [7, 8],
    ])
    .unwrap();
    let reference = models[0].clone();
    for model in &models {
        assert_eq!(model.active_parameters(), 16896);
        assert_eq!(model.raw_ambient_parameters(), 17568);
        let position = model
            .tensors()
            .iter()
            .find(|t| t.name == "positions")
            .unwrap();
        assert_eq!((position.rows, position.columns), (1, 32));
        assert_eq!(
            model
                .tensors()
                .iter()
                .filter(|t| t.decay)
                .map(|t| t.range.len())
                .sum::<usize>(),
            16480
        );
        for (a, b) in model.tensors().iter().zip(reference.tensors()) {
            assert_eq!(
                (&a.name, a.rows, a.columns, &a.range, a.decay),
                (&b.name, b.rows, b.columns, &b.range, b.decay)
            );
        }
        same_f32_bits(model.parameters(), reference.parameters());
        same_f32_bits(
            &model.predict(&row.values()).unwrap(),
            &reference.predict(&row.values()).unwrap(),
        );
        let work = Work::expected(model.config(), AttentionSchedule::Dense, 32, 128).unwrap();
        assert_eq!(
            (
                work.processed_examples,
                work.processed_tokens,
                work.forward_macs,
                work.backward_macs
            ),
            (4096, 32768, 573571072, 1147142144)
        );
    }
    let teacher = Target::Primary(Teacher {
        power: [0., 0.75, 0.25],
        lag: 1,
    });
    let states =
        models.map(|model| Training::new_target(model, optimizer(), teacher, 19, 32, 128).unwrap());
    for i in 0..3 {
        let bytes = states[i].encode_checkpoint();
        let digest = bytes[bytes.len() - 32..].try_into().unwrap();
        assert!(Training::resume_bytes(&states[i], &bytes, digest).is_ok());
        for j in 0..3 {
            if i != j {
                assert!(Training::resume_bytes(&states[j], &bytes, digest).is_err());
            }
        }
    }
    // New constant profile is the actual historical normalized Shared forward
    // map, but has a distinct checkpoint identity for this instrument.
    let shared = rank_one_q1_model(PositionValues::Shared);
    same_f32_bits(
        &shared.predict(&row.values()).unwrap(),
        &reference.predict(&row.values()).unwrap(),
    );
}

fn q1_rotate<T: Copy>(rows: &[T], width: usize, shift: usize) -> Vec<T> {
    let n = rows.len() / width;
    (0..n)
        .flat_map(|i| {
            let old = (i + n - shift) % n;
            rows[old * width..(old + 1) * width].iter().copied()
        })
        .collect()
}

#[test]
fn q1_iso_profile_forward_gradient_and_rotated_family_checks() {
    let mut models = [
        PositionValues::RankOneConstant,
        PositionValues::RankOneRampAligned,
        PositionValues::RankOneQuarterShifted,
    ]
    .map(rank_one_q1_model);
    let row = Content::new(vec![
        [2, 3],
        [11, 4],
        [8, 1],
        [9, 15],
        [14, 2],
        [5, 8],
        [6, 12],
        [9, 3],
    ])
    .unwrap();
    let input = row.values();
    let target = Teacher {
        power: [0., 0.25, 0.75],
        lag: 1,
    }
    .targets(&row)
    .unwrap();
    for model in &mut models {
        let position = model
            .tensors()
            .iter()
            .find(|t| t.name == "positions")
            .unwrap()
            .range
            .clone();
        let mut values = model.parameters().to_vec();
        for (j, index) in position.clone().enumerate() {
            values[index] = (j as f32 - 15.5) / 31.0;
        }
        model.replace_parameters(values).unwrap();
        let p: Vec<f64> = model.parameters().iter().map(|&v| v as f64).collect();
        let actual = model.predict(&input).unwrap();
        let expected = oracle(model, &p, &input);
        for (a, b) in actual.iter().zip(expected) {
            close(*a as f64, b, 2e-5);
        }
        let (_, gradient) = model.loss_gradient(&input, &target).unwrap();
        // Independent f64 finite difference of each active position coordinate.
        let loss = |w: &[f64]| {
            oracle(model, w, &input)
                .iter()
                .zip(&target)
                .map(|(f, y)| (f - *y as f64).powi(2))
                .sum::<f64>()
                / 8.0
        };
        let mut probe = p.clone();
        for i in position {
            let h = 1e-5;
            probe[i] = p[i] + h;
            let plus = loss(&probe);
            probe[i] = p[i] - h;
            let minus = loss(&probe);
            probe[i] = p[i];
            let fd = (plus - minus) / (2.0 * h);
            close(gradient[i] as f64, fd, 2e-4 * (1.0 + fd.abs()));
        }
    }
    // Hard C8 at arbitrary nonzero positional values, and A/G rotate together
    // at fixed identical trainable tensors (not an extra learned arm).
    let hard = models[0].predict(&input).unwrap();
    let aligned = models[1].predict(&input).unwrap();
    for shift in 0..8 {
        for (a, b) in models[0]
            .predict(&q1_rotate(&input, 2, shift))
            .unwrap()
            .iter()
            .zip(q1_rotate(&hard, 1, shift))
        {
            close(*a as f64, b as f64, 2e-5);
        }
    }
    for (a, b) in models[2]
        .predict(&q1_rotate(&input, 2, 2))
        .unwrap()
        .iter()
        .zip(q1_rotate(&aligned, 1, 2))
    {
        close(*a as f64, b as f64, 2e-5);
    }
    // The soft profiles genuinely admit non-C8 functions at the actual shape:
    // kill the embedding and both residual branches, use a nonconstant channel
    // position vector and linear readout. Constant content is rotation invariant.
    // No training or data acquisition is performed by this witness.
    let constant_input = vec![0.4f32; 16];
    for model in &mut models {
        let mut values = model.parameters().to_vec();
        for t in model.tensors() {
            if t.name == "embedding" || t.name.ends_with("/o") || t.name.ends_with("/down") {
                values[t.range.clone()].fill(0.0);
            }
            if t.name == "positions" {
                values[t.range.clone()].fill(0.0);
                values[t.range.start] = 1.0;
                values[t.range.start + 1] = -1.0;
            }
            if t.name == "readout" {
                values[t.range.clone()].fill(0.0);
                values[t.range.start] = 1.0;
            }
        }
        model.replace_parameters(values).unwrap();
        let output = model.predict(&constant_input).unwrap();
        if model.config().position_values == PositionValues::RankOneConstant {
            assert!(output.iter().all(|v| (*v - output[0]).abs() < 1e-5));
        } else {
            for shift in 1..8 {
                let rotated = q1_rotate(&output, 1, shift);
                assert!(
                    output
                        .iter()
                        .zip(rotated)
                        .any(|(a, b)| (*a - b).abs() > 0.1)
                );
            }
        }
    }
}
