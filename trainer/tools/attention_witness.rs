//! Public-only, frozen-state gradient diagnostic. No optimizer is invoked,
//! no Training is constructed, and no scientific assignment is read.
use symmetry_oracle::reference_mixed_modes;
use trainer::{
    data::{Content, Dataset, Partition, Target},
    evaluation::mixed_panel,
    model::{AttentionSchedule, AttentionSupport, Config, Model, PositionValues, Relation},
};

type Result<T> = std::result::Result<T, &'static str>;
fn panel(partition: Partition, seed: u64, count: usize) -> Result<Vec<Content>> {
    let mut data = Dataset::new(8, partition, seed)?;
    (0..count).map(|_| data.next()).collect()
}
fn features(panel: &[Content]) -> Result<Vec<Vec<[f64; 2]>>> {
    panel
        .iter()
        .map(|item| {
            let tokens = item
                .codes()
                .iter()
                .map(|row| row.map(|x| (2. * x as f64 - 15.) / 85_f64.sqrt()))
                .collect::<Vec<_>>();
            reference_mixed_modes(&tokens).map_err(|_| "public independent basis")
        })
        .collect()
}
fn gradient(model: &Model, inputs: &[Content], labels: &[Vec<f32>]) -> Result<Vec<f32>> {
    if inputs.len() != labels.len() || inputs.is_empty() {
        return Err("gradient panel shape");
    }
    let mut out = vec![0.; model.active_parameters()];
    for (x, y) in inputs.iter().zip(labels) {
        let (_, g) = model.loss_gradient(&x.values(), y)?;
        for (sum, value) in out.iter_mut().zip(g) {
            *sum += value / inputs.len() as f32;
        }
    }
    Ok(out)
}
fn gram(basis: &[Vec<[f64; 2]>]) -> [[f64; 2]; 2] {
    let mut g = [[0.; 2]; 2];
    let count = basis.iter().map(Vec::len).sum::<usize>() as f64;
    for x in basis.iter().flatten() {
        for i in 0..2 {
            for j in 0..2 {
                g[i][j] += x[i] * x[j] / count;
            }
        }
    }
    g
}
fn coordinate_gradient(
    model: &Model,
    panel: &[Content],
    basis: &[Vec<[f64; 2]>],
    coordinate: usize,
) -> Result<Vec<f64>> {
    let g = gram(basis);
    let det = g[0][0] * g[1][1] - g[0][1] * g[1][0];
    if det <= 0.25 {
        return Err("public Gram gate");
    }
    let inverse = [
        [g[1][1] / det, -g[0][1] / det],
        [-g[1][0] / det, g[0][0] / det],
    ];
    let positive = basis
        .iter()
        .map(|x| {
            x.iter()
                .map(|row| {
                    (row[0] * inverse[0][coordinate] + row[1] * inverse[1][coordinate]) as f32
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let negative = positive
        .iter()
        .map(|v| v.iter().map(|x| -x).collect())
        .collect::<Vec<_>>();
    let a = gradient(model, panel, &negative)?;
    let b = gradient(model, panel, &positive)?;
    Ok(a.iter()
        .zip(b)
        .map(|(&a, b)| (a as f64 - b as f64) / 4.)
        .collect())
}
/// Proposed first AdamW update vector, evaluated algebraically only.
/// Includes actual f32 moment/correction convention and named decay mask.
fn proposed_delta(model: &Model, gradient: &[f32]) -> Vec<f64> {
    let rate = 0.003_f32;
    let b1 = 0.9_f32;
    let b2 = 0.99_f32;
    let c1 = (1.0 - b1 as f64) as f32;
    let c2 = (1.0 - b2 as f64) as f32;
    let mut delta = vec![0.; gradient.len()];
    for t in model.tensors() {
        let decay = if t.decay { 1. - rate * 0.01 } else { 1. };
        for i in t.range.clone() {
            let g = gradient[i];
            let next = decay * model.parameters()[i]
                - rate * ((1. - b1) * g / c1) / (((1. - b2) * g * g / c2).sqrt() + 1e-8);
            delta[i] = next as f64 - model.parameters()[i] as f64;
        }
    }
    delta
}
fn projected(model: &Model, panel: &[Content]) -> Result<[f64; 2]> {
    mixed_panel(model, panel, Partition::Development)?
        .metrics
        .coefficients
        .ok_or("public panel Gram gate")
}
fn directional_difference(
    model: &Model,
    panel: &[Content],
    delta: &[f64],
    scale: f64,
) -> Result<[f64; 2]> {
    let eval = |sign: f64| {
        let mut trial = model.clone();
        let p = model
            .parameters()
            .iter()
            .zip(delta)
            .map(|(&w, &d)| (w as f64 + sign * scale * d) as f32)
            .collect();
        trial.replace_parameters(p)?;
        projected(&trial, panel)
    };
    let a = eval(1.)?;
    let b = eval(-1.)?;
    Ok(std::array::from_fn(|i| (a[i] - b[i]) / (2. * scale)))
}
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
fn main() -> Result<()> {
    use AttentionSupport::{CircularWindow, Global};
    let local = CircularWindow { radius: 1 };
    let config = Config {
        sequence: 8,
        width: 32,
        heads: 4,
        layers: 2,
        inner: 64,
        relation: Relation::Ring,
        position_values: PositionValues::Absolute,
    };
    println!(
        "PUBLIC FROZEN GRADIENT WITNESS ONLY; no optimizer update, no training or acquisition"
    );
    for block in 0..4 {
        let train = panel(Partition::Train, 6402 + 10 * block, 32)?;
        let evaluation = panel(Partition::Development, 6403 + 10 * block, 64)?;
        let eval_basis = features(&evaluation)?;
        let a = Target::MixedForwardReverse;
        let b = Target::MixedForwardReverseNovel;
        let old = train
            .iter()
            .map(|x| a.targets(x))
            .collect::<Result<Vec<_>>>()?;
        let novel = train
            .iter()
            .map(|x| b.targets(x))
            .collect::<Result<Vec<_>>>()?;
        let differ = old
            .iter()
            .zip(&novel)
            .map(|(a, b)| a.iter().zip(b).map(|(a, b)| b - a).collect())
            .collect::<Vec<_>>();
        let zeros = vec![vec![0.; 8]; train.len()];
        for (name, order) in [("GL", [Global, local]), ("LG", [local, Global])] {
            let mut model = Model::new_with_schedule(
                config.clone(),
                6401 + 10 * block,
                AttentionSchedule::TwoLayer(order),
            )?;
            model.initialize_signed_lag_cue(1, 1.5)?;
            let g = gradient(&model, &train, &old)?;
            let gn = gradient(&model, &train, &novel)?;
            let gd = gradient(&model, &train, &differ)?;
            let gz = gradient(&model, &train, &zeros)?;
            let affine_error = g
                .iter()
                .zip(&gn)
                .zip(gd.iter().zip(&gz))
                .map(|((&a, &b), (&c, &d))| ((b - a) - (c - d)).abs())
                .fold(0., f32::max);
            let d = proposed_delta(&model, &g);
            let dn = proposed_delta(&model, &gn);
            let gradients = [
                coordinate_gradient(&model, &evaluation, &eval_basis, 0)?,
                coordinate_gradient(&model, &evaluation, &eval_basis, 1)?,
            ];
            let tangent = gradients.each_ref().map(|g| dot(g, &d));
            let tangent_novel = gradients.each_ref().map(|g| dot(g, &dn));
            let fd = directional_difference(&model, &evaluation, &d, 0.125)?;
            let fd_half = directional_difference(&model, &evaluation, &d, 0.0625)?;
            let err = (0..2)
                .map(|i| (tangent[i] - fd_half[i]).abs())
                .fold(0., f64::max);
            if affine_error > 5e-5 || err > 5e-4 {
                return Err("frozen affine/tangent public gate");
            }
            let initial = projected(&model, &evaluation)?;
            println!(
                "block={block} schedule={name} c0={initial:?} derivative_old={tangent:?} derivative_novel={tangent_novel:?} fd_1_8={fd:?} fd_1_16={fd_half:?} affine_error={affine_error:.3e} tangent_error={err:.3e}"
            );
        }
    }
    Ok(())
}
