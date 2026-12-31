//! Target-aligned loss protection at two distinct causal locations:
//! pre-optimizer extra-gradient projection and post-Adam displacement guard.
use trainer::{
    model::{Model, Pair, PolicyGradients},
    optimizer::AdamW,
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Policy {
    Sham,
    Selective,
    GradientProject,
    StepGuard,
}
impl Policy {
    pub const ALL: [Self; 4] = [
        Self::Sham,
        Self::Selective,
        Self::GradientProject,
        Self::StepGuard,
    ];
    pub fn name(self) -> &'static str {
        match self {
            Self::Sham => "sham",
            Self::Selective => "selective",
            Self::GradientProject => "grad-project",
            Self::StepGuard => "step-guard",
        }
    }
    pub fn backward_views(self) -> u64 {
        match self {
            Self::Sham | Self::Selective => 2,
            _ => 6,
        }
    }
    pub fn candidate_updates(self) -> u64 {
        if self == Self::StepGuard { 2 } else { 1 }
    }
}
#[derive(Clone, Copy, Debug)]
pub enum Side {
    NonPositive,
    NonNegative,
}
impl Side {
    fn sign(self) -> f64 {
        match self {
            Self::NonPositive => 1.,
            Self::NonNegative => -1.,
        }
    }
}
#[derive(Clone, Copy, Debug, Default)]
pub struct ProjectionAudit {
    pub before_dot: f64,
    pub after_dot: f64,
    pub aligned_norm2: f64,
    pub ideal_coefficient: f64,
    pub correction_norm2: f64,
    pub active: bool,
    pub rounding_repairs: u32,
    pub fallback: bool,
}
fn finite(values: &[f32]) -> bool {
    values.iter().all(|v| v.is_finite())
}
/// Compensated f64 summation on exact f32 coordinates. The ideal guard is
/// proved in real arithmetic; the realized finite sign is separately audited.
pub fn dot_delta(normal: &[f32], base: &[f32], proposed: &[f32]) -> Result<f64, &'static str> {
    if normal.len() != base.len()
        || base.len() != proposed.len()
        || !finite(normal)
        || !finite(base)
        || !finite(proposed)
    {
        return Err("invalid displacement geometry");
    }
    let (mut sum, mut error) = (0., 0.);
    for ((&g, &b), &p) in normal.iter().zip(base).zip(proposed) {
        let term = g as f64 * (p as f64 - b as f64);
        let adjusted = term - error;
        let next = sum + adjusted;
        error = (next - sum) - adjusted;
        sum = next;
    }
    if !sum.is_finite() {
        return Err("nonfinite displacement dot");
    };
    Ok(sum)
}
fn squared_norm(v: &[f32]) -> f64 {
    v.iter().map(|&x| (x as f64).powi(2)).sum()
}
fn correction2(proposed: &[f32], actual: &[f32]) -> f64 {
    proposed
        .iter()
        .zip(actual)
        .map(|(&a, &b)| (a as f64 - b as f64).powi(2))
        .sum()
}
fn next_finite(value: f32, increasing: bool) -> f32 {
    if value == 0. {
        return f32::from_bits(if increasing { 1 } else { 0x80000001 });
    }
    let bits = value.to_bits();
    if (value > 0.) == increasing {
        f32::from_bits(bits + 1)
    } else {
        f32::from_bits(bits - 1)
    }
}
/// Minimal ideal Euclidean projection onto a halfspace relative to a base.
/// If the realized f32 representation lies on the wrong side, repair in the
/// largest normal coordinate by the minimal residual or one ULP. Bounded
/// four repairs, then adopt base exactly; neither rounding nor fallback is hidden.
pub fn project_relative(
    base: &[f32],
    proposed: &[f32],
    normal: &[f32],
    side: Side,
) -> Result<(Vec<f32>, ProjectionAudit), &'static str> {
    let before = dot_delta(normal, base, proposed)?;
    let norm = squared_norm(normal);
    let sign = side.sign();
    let mut audit = ProjectionAudit {
        before_dot: before,
        after_dot: before,
        aligned_norm2: norm,
        ..Default::default()
    };
    if norm == 0. || sign * before <= 0. {
        return Ok((proposed.to_vec(), audit));
    }
    if !norm.is_finite() {
        return Err("nonfinite normal norm");
    };
    audit.active = true;
    let coefficient = sign * before / norm;
    audit.ideal_coefficient = coefficient;
    let mut actual = proposed
        .iter()
        .zip(normal)
        .map(|(&p, &g)| (p as f64 - sign * coefficient * g as f64) as f32)
        .collect::<Vec<_>>();
    let coordinate = normal
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.abs().total_cmp(&b.abs()))
        .ok_or("missing normal")?
        .0;
    if finite(&actual) {
        for _ in 0..4 {
            let after = dot_delta(normal, base, &actual)?;
            if sign * after <= 0. {
                audit.after_dot = after;
                audit.correction_norm2 = correction2(proposed, &actual);
                return Ok((actual, audit));
            }
            let old = actual[coordinate];
            let g = normal[coordinate] as f64;
            let mut replacement = (old as f64 - after / g) as f32;
            let increasing = (after / g) < 0.;
            if replacement == old || ((replacement > old) != increasing) {
                replacement = next_finite(old, increasing)
            }
            if !replacement.is_finite() {
                break;
            }
            actual[coordinate] = replacement;
            audit.rounding_repairs += 1;
        }
    }
    if finite(&actual) {
        let after = dot_delta(normal, base, &actual)?;
        if sign * after <= 0. {
            audit.after_dot = after;
            audit.correction_norm2 = correction2(proposed, &actual);
            return Ok((actual, audit));
        }
    }
    audit.fallback = true;
    audit.after_dot = 0.;
    audit.correction_norm2 = correction2(proposed, base);
    Ok((base.to_vec(), audit))
}
#[derive(Clone)]
pub struct Candidate {
    pub model: Model,
    pub optimizer: AdamW,
    pub audit: Option<ProjectionAudit>,
    pub displacement_dot: f64,
}
fn updated(model: &Model, optimizer: &AdamW, gradient: &[f32]) -> Result<Candidate, &'static str> {
    let mut model = model.clone();
    let mut optimizer = optimizer.clone();
    optimizer.update(&mut model, gradient)?;
    Ok(Candidate {
        model,
        optimizer,
        audit: None,
        displacement_dot: 0.,
    })
}
/// Diagnostic alternatives from one exact state and moments. Compute both
/// native candidate displacements and the PC-like candidate only once;
/// guarded weights retain *selective* candidate moments (not sham/PC moments).
pub fn all_candidates(
    model: &Model,
    optimizer: &AdamW,
    grad: &PolicyGradients,
) -> Result<[Candidate; 4], &'static str> {
    let sham = updated(model, optimizer, &grad.sham)?;
    let mut selective = updated(model, optimizer, &grad.selective)?;
    selective.displacement_dot = dot_delta(
        &grad.aligned,
        sham.model.parameters(),
        selective.model.parameters(),
    )?;
    let (projected, pc_audit) = project_relative(
        &grad.sham,
        &grad.selective,
        &grad.aligned,
        Side::NonNegative,
    )?;
    let mut pc = updated(model, optimizer, &projected)?;
    pc.audit = Some(pc_audit);
    pc.displacement_dot = dot_delta(
        &grad.aligned,
        sham.model.parameters(),
        pc.model.parameters(),
    )?;
    let (guarded_weights, step_audit) = project_relative(
        sham.model.parameters(),
        selective.model.parameters(),
        &grad.aligned,
        Side::NonPositive,
    )?;
    let mut guard = selective.clone();
    guard.model.replace_parameters(guarded_weights)?;
    guard.audit = Some(step_audit);
    guard.displacement_dot = dot_delta(
        &grad.aligned,
        sham.model.parameters(),
        guard.model.parameters(),
    )?;
    if guard.displacement_dot > 0. {
        return Err("realized step guard violated");
    };
    Ok([sham, selective, pc, guard])
}
/// Advance the actually assigned training policy. Baselines perform just
/// their native pair-gradient/update. Extra methods share two forward tapes
/// but differentiate all three channels; only StepGuard requires two Adam
/// candidates. The candidate moments are selected explicitly.
pub fn update_policy(
    model: &mut Model,
    optimizer: &mut AdamW,
    pairs: &[Pair],
    policy: Policy,
) -> Result<(f64, f64, Option<ProjectionAudit>), &'static str> {
    match policy {
        Policy::Sham | Policy::Selective => {
            let lambda = if policy == Policy::Sham { 0. } else { 0.5 };
            let (s, u, g) = model.selective_pair_gradient(pairs, lambda)?;
            optimizer.update(model, &g)?;
            Ok((s, u, None))
        }
        Policy::GradientProject => {
            let g = model.symmetry_policy_gradients(pairs)?;
            let (projected, audit) =
                project_relative(&g.sham, &g.selective, &g.aligned, Side::NonNegative)?;
            optimizer.update(model, &projected)?;
            Ok((g.supervised, g.nuisance, Some(audit)))
        }
        Policy::StepGuard => {
            let g = model.symmetry_policy_gradients(pairs)?;
            let sham = updated(model, optimizer, &g.sham)?;
            let mut selective = updated(model, optimizer, &g.selective)?;
            let (weights, audit) = project_relative(
                sham.model.parameters(),
                selective.model.parameters(),
                &g.aligned,
                Side::NonPositive,
            )?;
            selective.model.replace_parameters(weights)?;
            if dot_delta(
                &g.aligned,
                sham.model.parameters(),
                selective.model.parameters(),
            )? > 0.
            {
                return Err("step guard violated");
            };
            *model = selective.model;
            *optimizer = selective.optimizer;
            Ok((g.supervised, g.nuisance, Some(audit)))
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use trainer::{
        data::{Content, Teacher},
        model::{Config, PositionValues, Relation},
        optimizer::AdamWConfig,
    };
    #[test]
    fn projection_geometry_and_vacuous_zero() {
        let (x, a) = project_relative(&[0., 0.], &[2., 3.], &[1., 0.], Side::NonPositive).unwrap();
        assert_eq!(x, [0., 3.]);
        assert!(a.active && a.after_dot == 0. && a.ideal_coefficient == 2.);
        let (y, b) = project_relative(&[0., 0.], &[-2., 3.], &[1., 0.], Side::NonNegative).unwrap();
        assert_eq!(y, [0., 3.]);
        assert!(b.after_dot == 0.);
        let (z, c) = project_relative(&[1., 2.], &[3., 4.], &[0., 0.], Side::NonPositive).unwrap();
        assert_eq!(z, [3., 4.]);
        assert!(!c.active && c.aligned_norm2 == 0.);
    }
    #[test]
    fn actual_float_guard_and_candidate_moment_policy() {
        let model = Model::new(
            Config {
                sequence: 5,
                width: 4,
                heads: 2,
                layers: 2,
                inner: 4,
                relation: Relation::Ring,
                position_values: PositionValues::Absolute,
            },
            77,
        )
        .unwrap();
        let opt = AdamW::new(
            &model,
            AdamWConfig {
                rate: 0.003,
                beta1: 0.9,
                beta2: 0.99,
                epsilon: 1e-8,
                decay: 0.01,
            },
        )
        .unwrap();
        let c = Content::new((0..5).map(|i| [i as u8, (i * 2 + 1) as u8]).collect()).unwrap();
        let d = c.permute(&[3, 4, 0, 1, 2]).unwrap();
        let t = Teacher {
            power: [0., 0.25, 0.75],
            lag: 1,
        };
        let pairs = [Pair {
            input: c.values(),
            rotated: d.values(),
            target: t.targets(&c).unwrap(),
            rotated_target: t.targets(&d).unwrap(),
            shift: 2,
        }];
        let g = model.symmetry_policy_gradients(&pairs).unwrap();
        let [s, u, p, v] = all_candidates(&model, &opt, &g).unwrap();
        assert!(p.audit.unwrap().after_dot >= 0.);
        assert!(v.displacement_dot <= 0. && v.audit.unwrap().after_dot <= 0.);
        assert_eq!(v.optimizer.moment_buffers(), u.optimizer.moment_buffers());
        assert_eq!(v.optimizer.step(), u.optimizer.step());
        assert_eq!(opt.step(), 0);
        assert_eq!(s.optimizer.step(), 1);
        let mut m = model.clone();
        let mut o = opt.clone();
        update_policy(&mut m, &mut o, &pairs, Policy::StepGuard).unwrap();
        assert_eq!(m.parameters(), v.model.parameters());
        assert_eq!(o.moment_buffers(), v.optimizer.moment_buffers());
    }
    #[test]
    fn adversarial_rounding_sign() {
        for i in 1..100 {
            let b = [1.0, 0.4, -3.9];
            let p = [1.0 + i as f32 * 1e-6, 0.4 - 0.1e-6, -3.9 + 0.2e-6];
            let g = [0.0001 * i as f32, 0.3, -1.7];
            for side in [Side::NonPositive, Side::NonNegative] {
                let (x, a) = project_relative(&b, &p, &g, side).unwrap();
                assert!(side.sign() * dot_delta(&g, &b, &x).unwrap() <= 0.);
                assert!(a.rounding_repairs <= 4);
            }
        }
    }
}
