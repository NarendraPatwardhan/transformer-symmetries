//! Fixed public correctness fixture, not an experiment or calibration trial.
use trainer::{
    data::{Dataset, Partition, Teacher},
    evaluation::development,
    model::{Config, Model, PositionValues, Relation},
    optimizer::{AdamWConfig, Training},
};
fn main() -> Result<(), &'static str> {
    let model = Model::new(
        Config {
            sequence: 8,
            width: 16,
            heads: 4,
            layers: 2,
            inner: 32,
            relation: Relation::Ring,
            position_values: PositionValues::Absolute,
        },
        1701,
    )?;
    let teacher = Teacher {
        power: [0.25, 0.25, 0.5],
        lag: 1,
    };
    let initial = Training::new(
        model,
        AdamWConfig {
            rate: 0.003,
            beta1: 0.9,
            beta2: 0.99,
            epsilon: 1e-8,
            decay: 0.01,
        },
        teacher,
        1702,
        4,
        8,
    )?;
    let mut train = initial.clone();
    let mut data = Dataset::new(8, Partition::Development, 1703)?;
    let panel = (0..16)
        .map(|_| data.next())
        .collect::<Result<Vec<_>, _>>()?;
    let before = development(train.model(), teacher, &panel)?;
    println!("PUBLIC DEVELOPMENT CORRECTNESS ONLY");
    println!(
        "active={} ambient={} initial_panel_mse={:.8}",
        train.model().active_parameters(),
        train.model().raw_ambient_parameters(),
        before.mse
    );
    for _ in 0..4 {
        train.update()?;
    }
    let bytes = train.encode_checkpoint();
    let mut resumed = Training::resume_bytes(&initial, &bytes, train.fingerprint())?;
    for _ in 0..4 {
        if train.update()?.to_bits() != resumed.update()?.to_bits() {
            return Err("resume loss mismatch");
        }
    }
    if train.fingerprint() != resumed.fingerprint() {
        return Err("resume state mismatch");
    }
    let after = development(train.model(), teacher, &panel)?;
    println!(
        "final_panel_mse={:.8} target_power={:.8} mode_inner_products={:?}",
        after.mse, after.target_power, after.mode_inner_products
    );
    println!("training_work={:?}", train.work());
    println!(
        "checkpoint_sha256={}",
        train
            .fingerprint()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>()
    );
    Ok(())
}
